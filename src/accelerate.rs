use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

use rustc_hash::FxHashMap;

/// Source of unique ids for tracked instances.
///
/// Ids are globally unique and monotonic. They are used as keys into the
/// (thread-local) accelerator tables, so they must never collide across threads.
static ID: AtomicUsize = AtomicUsize::new(0);

/// Global generation counter, bumped on every [`evict`].
///
/// Thread-local accelerator tables record the generation they were built for and
/// discard their contents lazily when they observe a newer generation. This lets
/// eviction bound memory without any cross-thread coordination on the hot path.
static GENERATION: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Per-thread accelerator.
    ///
    /// Caches the return hash of a call on a tracked instance so that repeated
    /// constraint validations don't need to re-invoke the tracked method. This
    /// is purely an optimization: a miss simply recomputes.
    static ACCELERATOR: RefCell<Local> = RefCell::new(Local::default());
}

/// A single thread's accelerator table.
#[derive(Default)]
struct Local {
    /// The generation this table was last refreshed for.
    generation: usize,
    /// Maps `(instance id, call hash)` to a return hash.
    map: FxHashMap<(usize, u128), u128>,
}

/// Generate a new unique id for a tracked instance.
#[inline]
pub fn id() -> usize {
    ID.fetch_add(1, Ordering::Relaxed)
}

/// Evict the accelerators.
///
/// Advances the generation; thread-local tables clear themselves lazily on their
/// next access.
pub fn evict() {
    GENERATION.fetch_add(1, Ordering::Relaxed);
}

/// Look up the return hash of `call_hash` on the tracked instance `id`,
/// computing and caching it on a miss.
///
/// The `compute` closure is invoked **without** the thread-local borrow held, so
/// it may itself perform nested tracked or memoized calls.
#[inline]
pub fn lookup(id: usize, call_hash: u128, compute: impl FnOnce() -> u128) -> u128 {
    let key = (id, call_hash);

    // Fast path: probe the table, refreshing it if the generation advanced.
    let hit = ACCELERATOR.with(|cell| {
        let mut local = cell.borrow_mut();
        let generation = GENERATION.load(Ordering::Relaxed);
        if local.generation != generation {
            local.map.clear();
            local.generation = generation;
        }
        local.map.get(&key).copied()
    });

    if let Some(ret) = hit {
        return ret;
    }

    // Compute outside the borrow so nested calls can re-enter the accelerator.
    let ret = compute();

    ACCELERATOR.with(|cell| {
        let mut local = cell.borrow_mut();
        let generation = GENERATION.load(Ordering::Relaxed);
        if local.generation != generation {
            local.map.clear();
            local.generation = generation;
        }
        local.map.insert(key, ret);
    });

    ret
}
