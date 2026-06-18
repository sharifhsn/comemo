//! Tests for the `eviction` feature. Run with:
//! `cargo test --features eviction,testing --test eviction`

use comemo::memoize;
use serial_test::serial;

macro_rules! check {
    (miss: $call:expr, $expected:expr) => {{
        assert_eq!($call, $expected);
        assert!(!comemo::testing::last_was_hit(), "expected a miss");
    }};
    (hit: $call:expr, $expected:expr) => {{
        assert_eq!($call, $expected);
        assert!(comemo::testing::last_was_hit(), "expected a hit");
    }};
}

#[memoize]
fn double(x: u32) -> u32 {
    2 * x
}

/// A flood of never-hit keys is reclaimed, keeping the cache near the budget.
#[test]
#[serial]
fn cold_flood_stays_bounded() {
    comemo::evict(0); // reset cache + entry counter
    assert_eq!(comemo::entry_count(), 0);

    let cap = 320;
    comemo::set_capacity(cap);

    // 8000 distinct, never-reused keys — without eviction this caches all 8000.
    for x in 0..8000u32 {
        assert_eq!(double(x), 2 * x); // output always correct
        assert!(comemo::entry_count() <= 4 * cap, "cache exceeded budget");
    }
    assert!(comemo::entry_count() < 2000, "cache not bounded near budget");

    comemo::set_capacity(usize::MAX); // disable for other tests
}

/// The discriminator: a reused (hit) entry survives a flood of cold keys, while
/// the cold keys are reclaimed. A count-only policy would evict the hot entry
/// too (it is old); reuse-awareness protects it.
#[test]
#[serial]
fn hot_entry_survives_cold_flood() {
    comemo::evict(0);
    comemo::set_capacity(200);

    #[memoize]
    fn f(x: u32) -> u32 {
        x.wrapping_mul(7)
    }

    check!(miss: f(0), 0); // inserted, still never-hit
    check!(hit: f(0), 0); // now referenced -> protected from cold-first eviction

    // Flood with far more cold keys than the budget.
    for x in 1..5000u32 {
        let _ = f(x);
    }

    // The hot key is still cached despite being old; the cold flood was reclaimed.
    check!(hit: f(0), 0);
    assert!(comemo::entry_count() < 1000);

    comemo::set_capacity(usize::MAX);
}

/// Under budget, nothing is evicted, so genuine reuse always hits.
#[test]
#[serial]
fn under_budget_keeps_reuse() {
    comemo::evict(0);
    comemo::set_capacity(100_000);

    #[memoize]
    fn g(x: u32) -> u32 {
        x.wrapping_mul(3)
    }

    check!(miss: g(5), 15);
    check!(hit: g(5), 15);
    for x in 100..1000u32 {
        let _ = g(x);
    }
    check!(hit: g(5), 15);

    comemo::set_capacity(usize::MAX);
}

/// Fix 1: the global budget actually binds. With many memoized functions all
/// flooded with cold keys, `entry_count()` settles near `set_capacity(N)` — not
/// `N * functions` (the old per-function-share bug).
#[test]
#[serial]
fn capacity_binds_across_many_functions() {
    comemo::evict(0);

    // Eight distinct memoized functions, each flooded with distinct cold keys.
    macro_rules! flood {
        ($($f:ident),*) => {$(
            #[memoize] fn $f(x: u32) -> u32 { x.wrapping_mul(0x9E37) }
            for x in 0..20_000u32 { let _ = $f(x); }
        )*};
    }

    let cap = 8_000;
    comemo::set_capacity(cap);
    flood!(a, b, c, d, e, f2, g2, h2);

    // Without the fix this settled at ~cap * functions; now it binds near cap.
    let n = comemo::entry_count();
    assert!(n <= 2 * cap, "did not bind to capacity: {n}");
    assert!(n < 40_000, "no eviction happened: {n}");

    comemo::set_capacity(usize::MAX);
}

/// Fix 2: a never-hit entry whose first hit is distant (a later "pass") survives
/// the eviction that fires between its insert and that hit. The grace scales with
/// shard size, so it is meaningful when a protected hot working set keeps the
/// shards large (the real cross-pass case), which this models.
#[test]
#[serial]
fn distant_first_hit_survives_eviction() {
    comemo::evict(0);
    let cap = 10_000;
    comemo::set_capacity(cap);

    #[memoize]
    fn p(x: u32) -> u32 {
        x.wrapping_add(1)
    }

    // A large hot working set (hit twice -> protected), keeping shards large.
    for k in 0..9_800u32 {
        let _ = p(k);
        let _ = p(k);
    }

    // Pass 1: a "pending" key, computed but not yet hit.
    check!(miss: p(999_999), 1_000_000);

    // A cold flood that pushes over budget and drives eviction, but stays within
    // the (large) grace window of these shards.
    for x in 100_000..100_600u32 {
        let _ = p(x);
    }

    // Pass 2: the pending key's first hit — it survived eviction.
    check!(hit: p(999_999), 1_000_000);

    comemo::set_capacity(usize::MAX);
}

/// Instrumentation: cold (never-hit) entries are counted as bloat.
#[test]
#[serial]
fn never_hit_fraction_is_observable() {
    comemo::evict(0);
    comemo::set_capacity(usize::MAX); // no eviction: count the natural population

    #[memoize]
    fn q(x: u32) -> u32 {
        x
    }

    let base = comemo::total_inserted();
    let base_hit = comemo::ever_hit_count();
    // 500 reused (hot) keys + 5000 unique (cold) keys.
    for _ in 0..3 {
        for k in 0..500u32 {
            let _ = q(k);
        }
    }
    for x in 10_000..15_000u32 {
        let _ = q(x);
    }

    let inserted = comemo::total_inserted() - base;
    let hit = comemo::ever_hit_count() - base_hit;
    assert_eq!(inserted, 5500); // 500 hot + 5000 cold
    assert_eq!(hit, 500); // only the reused 500 ever hit -> 5000 are bloat
}

/// Eviction is output-transparent: an evicted key just recomputes, correctly.
#[test]
#[serial]
fn evicted_entries_recompute_correctly() {
    comemo::evict(0);
    comemo::set_capacity(64);

    #[memoize]
    fn h(x: u32) -> u32 {
        x.wrapping_mul(x)
    }

    for x in 0..4000u32 {
        assert_eq!(h(x), x.wrapping_mul(x)); // every result correct
    }
    check!(miss: h(0), 0); // long-evicted -> recompute, still correct

    comemo::set_capacity(usize::MAX);
}
