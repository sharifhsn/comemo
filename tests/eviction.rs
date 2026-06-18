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
