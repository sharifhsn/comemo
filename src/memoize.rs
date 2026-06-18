use std::sync::LazyLock;
#[cfg(feature = "eviction")]
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::RwLock;
use siphasher::sip128::{Hasher128, SipHasher13};

use crate::accelerate;
use crate::constraint::Constraint;
use crate::input::Input;
use crate::track::Call;
use crate::tree::{CallTree, InsertError};

/// The global list of eviction functions.
static EVICTORS: RwLock<Vec<fn(usize)>> = RwLock::new(Vec::new());

/// Executes a function, trying to use a cached result for it.
#[allow(clippy::type_complexity)]
pub fn memoize<'a, In, Out, F>(
    cache: &Cache<In::Call, Out>,
    mut input: In,
    // These values must come from outside so that they have a lifetime that
    // allows them to be attached to the `input`. On the call site, they are
    // simply initialized as `&mut Default::default()`.
    (storage, constraint): &'a mut (
        In::Storage<&'a Constraint<In::Call>>,
        Constraint<In::Call>,
    ),
    enabled: bool,
    func: F,
) -> Out
where
    In: Input<'a>,
    Out: Clone + 'static,
    F: FnOnce(In) -> Out,
{
    // Early bypass if memoization is disabled.
    if !enabled {
        let output = func(input);

        // Ensure that the last call was a miss during testing.
        #[cfg(feature = "testing")]
        crate::testing::register_miss();

        return output;
    }

    // Compute the hash of the input's key part.
    let key = {
        let mut state = SipHasher13::new();
        input.key(&mut state);
        state.finish128().as_u128()
    };

    // Select the shard that owns this key. Distinct keys are spread across
    // shards, so threads working on different keys rarely contend on a lock.
    let shard = &cache.0.shards[(key as usize) & (SHARDS - 1)];

    // Check if there is a cached output.
    if let Some(entry) = shard.read().lookup(key, &input) {
        // Replay mutations.
        for call in &entry.mutable {
            input.call_mut(call);
        }

        #[cfg(feature = "testing")]
        crate::testing::register_hit();

        return entry.output.clone();
    }

    // Attach the constraint.
    input.attach(storage, constraint);

    // Execute the function with the constraint attached.
    let output = func(input);

    // Insert the result into the cache.
    {
        let mut data = shard.write();
        match data.insert(key, constraint, output.clone()) {
            Ok(()) => {}
            Err(InsertError::AlreadyExists) => {
                // A concurrent call with the same arguments may have inserted
                // a value in the meantime. That's okay.
            }
            Err(InsertError::MissingCall) => {
                // A missing call indicates a bug from a comemo user. See the
                // documentation for `InsertError::MissingCall` for more details.
                #[cfg(debug_assertions)]
                panic!("comemo: memoized function is non-deterministic");
            }
        }

        // Enforce the size budget for this shard, while we already hold its
        // write lock. Eviction never reaches across shards or takes another
        // lock, so it cannot deadlock.
        #[cfg(feature = "eviction")]
        data.evict_over_budget();
    }

    #[cfg(feature = "testing")]
    crate::testing::register_miss();

    output
}

/// Evict the global cache.
///
/// This removes all memoized results from the cache whose age is larger than or
/// equal to `max_age`. The age of a result grows by one during each eviction
/// and is reset to zero when the result produces a cache hit. Set `max_age` to
/// zero to completely clear the cache.
pub fn evict(max_age: usize) {
    for subevict in EVICTORS.read().iter() {
        subevict(max_age);
    }

    accelerate::evict();
}

/// Register an eviction function in the global list.
pub fn register_evictor(evict: fn(usize)) {
    EVICTORS.write().push(evict);
    // Count memoized functions so the per-shard budget can be divided by the
    // true total shard count (`SHARDS * functions`), not just `SHARDS`.
    #[cfg(feature = "eviction")]
    NUM_FUNCTIONS.fetch_add(1, Ordering::Relaxed);
}

/// The number of memoized functions whose caches have been initialized.
#[cfg(feature = "eviction")]
static NUM_FUNCTIONS: AtomicUsize = AtomicUsize::new(0);

/// The global cache budget (total entries across all memoized functions).
/// `usize::MAX` means unbounded (the default), so eviction is inert until the
/// embedder opts in via [`set_capacity`].
#[cfg(feature = "eviction")]
static CAPACITY: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Set the total number of cached entries kept across all memoized functions.
///
/// Once the global cache exceeds this, **never-hit** entries are evicted *during*
/// memoized calls (not just between, like [`evict`]), oldest first. Entries that
/// have produced a hit are protected, so a heavily-reused working set is never
/// shed just for being large — only keys that never recur (bloat) are reclaimed,
/// wherever they live. Because memoization is pure, eviction only ever forces a
/// later recompute, never a different result. Pass `usize::MAX` to disable.
#[cfg(feature = "eviction")]
pub fn set_capacity(max_entries: usize) {
    CAPACITY.store(max_entries, Ordering::Relaxed);
}

/// Deprecated alias for [`set_capacity`]. The budget is now a global total
/// (across all functions), not per-function.
#[cfg(feature = "eviction")]
pub fn set_max_entries(max_entries: usize) {
    set_capacity(max_entries);
}

/// The total number of live cached entries across all memoized functions.
#[cfg(feature = "eviction")]
static LIVE_ENTRIES: AtomicUsize = AtomicUsize::new(0);

/// The current number of live cached entries across all memoized functions.
///
/// Useful for choosing or monitoring a budget (see [`set_capacity`]).
#[cfg(feature = "eviction")]
pub fn entry_count() -> usize {
    LIVE_ENTRIES.load(Ordering::Relaxed)
}

/// Cumulative number of entries ever inserted (never decremented).
#[cfg(feature = "eviction")]
static TOTAL_INSERTED: AtomicUsize = AtomicUsize::new(0);

/// Cumulative number of distinct entries that ever produced a cache hit.
#[cfg(feature = "eviction")]
static EVER_HIT: AtomicUsize = AtomicUsize::new(0);

/// Total entries ever inserted this process (live or since-evicted).
///
/// Together with [`ever_hit_count`], quantifies how much of a workload is true
/// bloat (`total_inserted - ever_hit_count`, never reused → reclaimable for free)
/// versus genuine working set (reclaimable only at a recompute cost).
#[cfg(feature = "eviction")]
pub fn total_inserted() -> usize {
    TOTAL_INSERTED.load(Ordering::Relaxed)
}

/// Number of entries that produced at least one cache hit before eviction.
#[cfg(feature = "eviction")]
pub fn ever_hit_count() -> usize {
    EVER_HIT.load(Ordering::Relaxed)
}

/// The number of shards each memoized function's cache is split into.
///
/// Must be a power of two so that `key & (SHARDS - 1)` selects a shard. A single
/// memoized function called from many threads would otherwise serialize on one
/// lock; sharding by key spreads that contention `SHARDS`-ways.
///
/// WebAssembly is single-threaded, so there is never any contention to spread
/// there: it uses a single shard to avoid the empty-shard memory overhead.
#[cfg(not(target_family = "wasm"))]
const SHARDS: usize = 32;
#[cfg(target_family = "wasm")]
const SHARDS: usize = 1;

/// A cache for a single memoized function, split into independently locked
/// shards keyed on the low bits of the input hash.
pub struct Cache<C, Out>(LazyLock<Sharded<C, Out>>);

/// A sharded set of cache partitions.
pub struct Sharded<C, Out> {
    shards: [RwLock<CacheData<C, Out>>; SHARDS],
}

impl<C, Out> Default for Sharded<C, Out> {
    fn default() -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(CacheData::default())),
        }
    }
}

impl<C: 'static, Out: 'static> Cache<C, Out> {
    /// Create an empty cache.
    ///
    /// It must take an initialization function because the `evict` fn
    /// pointer cannot be passed as an argument otherwise the function
    /// passed to `Lazy::new` is a closure and not a function pointer.
    pub const fn new(init: fn() -> Sharded<C, Out>) -> Self {
        Self(LazyLock::new(init))
    }

    /// Evict all entries whose age is larger than or equal to `max_age`.
    pub fn evict(&self, max_age: usize) {
        for shard in &self.0.shards {
            shard.write().evict(max_age);
        }
    }
}

/// The internal data for a cache.
pub struct CacheData<C, Out> {
    /// Maps from hashes to memoized results.
    tree: CallTree<C, CacheEntry<C, Out>>,
    /// A per-shard logical clock, incremented on each insert. Stamped onto an
    /// entry's `tick` when it is inserted or hit, giving a cheap recency order
    /// for size eviction without a per-hit shared counter. Read under the shard
    /// read lock, written only under the write lock, so a plain field suffices.
    #[cfg(feature = "eviction")]
    tick: u32,
    /// Inserts to skip before the next eviction scan, rate-limiting the O(n)
    /// sweep so an all-hot shard (nothing to reclaim) costs almost nothing.
    /// Touched only under the write lock.
    #[cfg(feature = "eviction")]
    backoff: u32,
}

/// A memoized result.
struct CacheEntry<C, Out> {
    /// The memoized function's output.
    output: Out,
    /// Mutable tracked calls that must be replayed.
    mutable: Vec<C>,
    /// How many evictions have passed since the entry has last been used.
    age: AtomicUsize,
    /// The `tick` at the entry's most recent insert or hit (recency for size
    /// eviction). Atomic because hits refresh it under the shared read lock.
    #[cfg(feature = "eviction")]
    tick: AtomicU32,
    /// Whether this entry has ever produced a cache hit. Reuse signal for
    /// eviction: never-hit entries are reclaimed first, hit entries are kept.
    /// Set under the shared read lock, so atomic.
    #[cfg(feature = "eviction")]
    referenced: AtomicBool,
    /// Second-chance (CLOCK) bit: an old never-hit entry selected for eviction is
    /// marked instead of dropped the first time, giving it one eviction cycle of
    /// grace to receive a distant (e.g. cross-pass) first hit. Touched only under
    /// the write lock, so a plain bool suffices.
    #[cfg(feature = "eviction")]
    examined: bool,
}

impl<C, Out: 'static> CacheData<C, Out> {
    /// Evict all entries whose age is larger than or equal to `max_age`.
    fn evict(&mut self, max_age: usize) {
        #[cfg(feature = "eviction")]
        let before = self.tree.len();
        self.tree.retain(|entry| {
            let age = entry.age.get_mut();
            *age += 1;
            *age <= max_age
        });
        #[cfg(feature = "eviction")]
        LIVE_ENTRIES.fetch_sub(before - self.tree.len(), Ordering::Relaxed);
    }

    /// Look for a matching entry in the cache.
    fn lookup<'a, In>(&self, key: u128, input: &In) -> Option<&CacheEntry<C, Out>>
    where
        C: Call,
        In: Input<'a, Call = C>,
    {
        self.tree.get(key, |c| input.call(c)).inspect(|entry| {
            entry.age.store(0, Ordering::SeqCst);
            // Refresh recency and mark the entry as reused, for size eviction.
            // `self.tick` is read-only here (the shard read lock excludes a
            // concurrent insert that writes it).
            #[cfg(feature = "eviction")]
            {
                entry.tick.store(self.tick, Ordering::Relaxed);
                // Mark as reused on the first hit, and count it once (the thread
                // that flips the bit wins the race, so the count is exact).
                if !entry.referenced.load(Ordering::Relaxed)
                    && !entry.referenced.swap(true, Ordering::Relaxed)
                {
                    EVER_HIT.fetch_add(1, Ordering::Relaxed);
                }
            }
        })
    }

    /// Insert an entry into the cache.
    fn insert(
        &mut self,
        key: u128,
        constraint: &Constraint<C>,
        output: Out,
    ) -> Result<(), InsertError>
    where
        C: Call,
    {
        let (immutable, mutable) = constraint.take();
        #[cfg(feature = "eviction")]
        {
            self.tick = self.tick.wrapping_add(1);
        }
        let result = self.tree.insert(
            key,
            immutable,
            CacheEntry {
                output,
                mutable,
                age: AtomicUsize::new(0),
                #[cfg(feature = "eviction")]
                tick: AtomicU32::new(self.tick),
                // New entries are unproven: never-hit until they produce a hit.
                #[cfg(feature = "eviction")]
                referenced: AtomicBool::new(false),
                #[cfg(feature = "eviction")]
                examined: false,
            },
        );
        #[cfg(feature = "eviction")]
        if result.is_ok() {
            LIVE_ENTRIES.fetch_add(1, Ordering::Relaxed);
            TOTAL_INSERTED.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    /// Reclaim never-hit ("cold") entries from this shard when the global cache
    /// is over budget. Entries that have produced a hit are protected, so a
    /// heavily-reused working set is never evicted just for being large — only
    /// bloat (keys that never recur) is reclaimed.
    ///
    /// Called under the shard's write lock during `insert`; it touches only this
    /// shard and takes no other lock, so it cannot deadlock. The O(n) scan is
    /// rate-limited by `backoff` (reset to the shard's fair share after a scan),
    /// so an all-hot shard with nothing to reclaim costs almost nothing.
    #[cfg(feature = "eviction")]
    fn evict_over_budget(&mut self) {
        let cap = CAPACITY.load(Ordering::Relaxed);
        if cap == usize::MAX || LIVE_ENTRIES.load(Ordering::Relaxed) <= cap {
            return;
        }

        if self.backoff > 0 {
            self.backoff -= 1;
            return;
        }
        let len = self.tree.len();
        // Rate-limit the O(n) scan relative to shard size, so an all-hot shard
        // (nothing to reclaim) is amortized O(1). Decoupled from the cold cap.
        self.backoff = (len / 8).max(1) as u32;

        // Fair share of the GLOBAL budget for *this* shard: divide by the true
        // total shard count (`SHARDS * functions`), so the budget binds to the
        // nominal value instead of ~`cap * functions`.
        let nfuncs = NUM_FUNCTIONS.load(Ordering::Relaxed).max(1);
        let share = (cap / (SHARDS * nfuncs)).max(1);
        let low = share - share / 8;

        // Ages of this shard's never-hit ("cold") entries.
        let now = self.tick;
        let mut cold_ages: Vec<u32> = self
            .tree
            .values()
            .filter(|e| !e.referenced.load(Ordering::Relaxed))
            .map(|e| now.wrapping_sub(e.tick.load(Ordering::Relaxed)))
            .collect();
        if cold_ages.len() <= low {
            return; // little cold here (e.g. an all-hot shard): leave it alone
        }

        // Threshold separating the `low` newest cold entries (kept) from older
        // ones (eviction candidates).
        cold_ages.select_nth_unstable(low);
        let threshold = cold_ages[low];

        let before = len;
        self.tree.retain(|e| {
            if e.referenced.load(Ordering::Relaxed) {
                return true; // hit -> protected
            }
            if now.wrapping_sub(e.tick.load(Ordering::Relaxed)) < threshold {
                return true; // young cold -> spared (probationary LRU)
            }
            // Old cold: give it one cycle of grace (second chance) so a distant
            // first hit can still rescue it; evict only if already examined.
            if e.examined {
                false
            } else {
                e.examined = true;
                true
            }
        });
        LIVE_ENTRIES.fetch_sub(before - self.tree.len(), Ordering::Relaxed);
    }
}

impl<C, Out> Default for CacheData<C, Out> {
    fn default() -> Self {
        Self {
            tree: CallTree::new(),
            #[cfg(feature = "eviction")]
            tick: 0,
            #[cfg(feature = "eviction")]
            backoff: 0,
        }
    }
}
