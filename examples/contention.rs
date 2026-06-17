//! Microbenchmark for lock contention in comemo's memoization machinery.
//!
//! Measures aggregate throughput (ops/sec across all threads) as a function of
//! thread count, for three workloads that each stress a different lock:
//!
//! - `shared-hit`: many threads hit the cache for one memoized fn, all sharing
//!   ONE `Tracked` argument (same accelerator id). Stresses the per-function
//!   cache read-lock, the global `ACCELERATORS` read-lock, AND the shared
//!   per-instance accelerator `Mutex`.
//! - `distinct-hit`: same, but each thread tracks its OWN value (distinct
//!   accelerator ids). Isolates the two RwLocks (no shared Mutex).
//! - `miss`: each thread inserts a disjoint key range (all misses). Stresses
//!   the per-function cache WRITE-lock.
//!
//! Run with: `cargo run --release --example contention`

use std::time::Instant;

use comemo::{Track, Tracked, memoize, track};

/// A trivially cheap trackable value, so that lock/hash overhead dominates over
/// the "recompute" cost (the regime the investigation cares about).
struct Db {
    data: Vec<u32>,
}

#[track]
impl Db {
    fn get(&self, i: u32) -> u32 {
        self.data[(i as usize) & 1023]
    }
}

/// A cheap memoized function with a hashed key (`seed`) and a tracked argument.
/// It performs three tracked calls, so each cache entry carries a 3-call
/// constraint (exercising the call-tree walk + accelerator on every lookup).
#[memoize]
fn query(seed: u32, db: Tracked<Db>) -> u32 {
    let a = db.get(seed & 63);
    let b = db.get((seed >> 3) & 63);
    let c = db.get((seed >> 6) & 63);
    a.wrapping_add(b).wrapping_add(c).wrapping_add(seed)
}

const THREAD_COUNTS: &[usize] = &[1, 2, 4, 8, 16, 18];
const KEYS: u32 = 512;
const HIT_OPS_PER_THREAD: u64 = 3_000_000;
const MISS_KEYS_PER_THREAD: u32 = 300_000;

fn main() {
    let data: Vec<u32> = (0..1024).collect();

    println!("cores = {}", std::thread::available_parallelism().unwrap());
    println!();

    // ---- shared-hit ----------------------------------------------------------
    println!("workload: shared-hit  (1 Tracked shared by all threads, cache hits)");
    print_header();
    let base_db = Db { data: data.clone() };
    let shared = base_db.track();
    for k in 0..KEYS {
        std::hint::black_box(query(k, shared)); // warm the cache
    }
    let mut baseline = 0.0;
    for (i, &n) in THREAD_COUNTS.iter().enumerate() {
        let start = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..n {
                s.spawn(move || {
                    for j in 0..HIT_OPS_PER_THREAD {
                        let k = (j as u32) % KEYS;
                        std::hint::black_box(query(k, shared));
                    }
                });
            }
        });
        let secs = start.elapsed().as_secs_f64();
        let ops = n as f64 * HIT_OPS_PER_THREAD as f64;
        let mops = ops / secs / 1e6;
        if i == 0 {
            baseline = mops;
        }
        print_row(n, mops, baseline);
    }
    println!();

    // ---- distinct-hit --------------------------------------------------------
    comemo::evict(0);
    println!("workload: distinct-hit  (each thread tracks its own value, cache hits)");
    print_header();
    {
        // warm with a separate instance; entries are keyed by `seed` only.
        let warm_db = Db { data: data.clone() };
        let warm = warm_db.track();
        for k in 0..KEYS {
            std::hint::black_box(query(k, warm));
        }
    }
    let mut baseline = 0.0;
    for (i, &n) in THREAD_COUNTS.iter().enumerate() {
        let start = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..n {
                let data = &data;
                s.spawn(move || {
                    let db = Db { data: data.clone() };
                    let tracked = db.track();
                    for j in 0..HIT_OPS_PER_THREAD {
                        let k = (j as u32) % KEYS;
                        std::hint::black_box(query(k, tracked));
                    }
                });
            }
        });
        let secs = start.elapsed().as_secs_f64();
        let ops = n as f64 * HIT_OPS_PER_THREAD as f64;
        let mops = ops / secs / 1e6;
        if i == 0 {
            baseline = mops;
        }
        print_row(n, mops, baseline);
    }
    println!();

    // ---- miss ----------------------------------------------------------------
    println!("workload: miss  (each thread inserts a disjoint key range, all misses)");
    print_header();
    let mut baseline = 0.0;
    for (i, &n) in THREAD_COUNTS.iter().enumerate() {
        comemo::evict(0); // clear cache so every call is a fresh miss
        let start = Instant::now();
        std::thread::scope(|s| {
            for t in 0..n {
                let data = &data;
                s.spawn(move || {
                    let db = Db { data: data.clone() };
                    let tracked = db.track();
                    let base = (t as u32).wrapping_mul(MISS_KEYS_PER_THREAD);
                    for k in 0..MISS_KEYS_PER_THREAD {
                        std::hint::black_box(query(base.wrapping_add(k), tracked));
                    }
                });
            }
        });
        let secs = start.elapsed().as_secs_f64();
        let ops = n as f64 * MISS_KEYS_PER_THREAD as f64;
        let mops = ops / secs / 1e6;
        if i == 0 {
            baseline = mops;
        }
        print_row(n, mops, baseline);
    }
}

fn print_header() {
    println!(
        "  {:>7}  {:>12}  {:>8}  {:>10}",
        "threads", "Mops/s", "speedup", "efficiency"
    );
}

fn print_row(n: usize, mops: f64, baseline: f64) {
    let speedup = mops / baseline;
    let eff = speedup / n as f64;
    println!("  {:>7}  {:>12.2}  {:>7.2}x  {:>9.0}%", n, mops, speedup, eff * 100.0);
}
