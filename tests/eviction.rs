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

/// Peak entry count stays near the budget even under a flood of unique keys.
#[test]
#[serial]
fn peak_entries_stay_under_budget() {
    comemo::evict(0); // reset cache + entry counter
    assert_eq!(comemo::entry_count(), 0);

    let cap = 320;
    comemo::set_max_entries(cap);

    // 8000 distinct keys — without eviction this would cache all 8000.
    for x in 0..8000u32 {
        assert_eq!(double(x), 2 * x); // output always correct
        assert!(comemo::entry_count() <= 2 * cap, "cache exceeded budget");
    }
    assert!(comemo::entry_count() < 1000, "cache not bounded near budget");

    comemo::set_max_entries(usize::MAX); // disable for other tests
}

/// While under budget, nothing is evicted, so genuine reuse always hits.
#[test]
#[serial]
fn under_budget_keeps_reuse() {
    comemo::evict(0);
    comemo::set_max_entries(100_000); // far above the working set below

    #[memoize]
    fn g(x: u32) -> u32 {
        x.wrapping_mul(3)
    }

    check!(miss: g(5), 15);
    check!(hit: g(5), 15);

    // Lots of other distinct entries, but total stays under budget.
    for x in 100..1000u32 {
        let _ = g(x);
    }

    // The reused key is untouched by eviction.
    check!(hit: g(5), 15);

    comemo::set_max_entries(usize::MAX);
}

/// Eviction is output-transparent: an evicted key just recomputes, correctly,
/// and is reported as a miss.
#[test]
#[serial]
fn evicted_entries_recompute_correctly() {
    comemo::evict(0);
    comemo::set_max_entries(32); // tiny: keys 0.. get evicted as we go

    #[memoize]
    fn h(x: u32) -> u32 {
        x.wrapping_mul(x)
    }

    for x in 0..4000u32 {
        assert_eq!(h(x), x.wrapping_mul(x)); // every result correct
    }

    // The earliest key is long gone -> recompute (a miss), still correct.
    check!(miss: h(0), 0);

    comemo::set_max_entries(usize::MAX);
}
