//! Single-threaded hit-path microbenchmark.
//!
//! Isolates the per-tracked-call cost on the cache-hit path (the accelerator
//! path), which is paid on *every* compile, contended or not. Reports ns/op for
//! a memoized fn with 1 vs 8 tracked calls; the difference divided by 7 is the
//! marginal cost of one tracked call through the accelerator.
//!
//! Run the same binary against unpatched (global lock) and patched (thread-local)
//! comemo to A/B the uncontended accelerator cost.
//!
//! Run with: `cargo run --release --example bench_single`

use std::time::Instant;

use comemo::{Track, Tracked, memoize, track};

struct Db {
    data: Vec<u32>,
}

#[track]
impl Db {
    fn get(&self, i: u32) -> u32 {
        self.data[(i as usize) & 1023]
    }
}

#[memoize]
fn q1(seed: u32, db: Tracked<Db>) -> u32 {
    db.get(seed & 63).wrapping_add(seed)
}

#[memoize]
fn q8(seed: u32, db: Tracked<Db>) -> u32 {
    let mut a = seed;
    a = a.wrapping_add(db.get(seed & 63));
    a = a.wrapping_add(db.get((seed >> 2) & 63));
    a = a.wrapping_add(db.get((seed >> 4) & 63));
    a = a.wrapping_add(db.get((seed >> 6) & 63));
    a = a.wrapping_add(db.get((seed >> 8) & 63));
    a = a.wrapping_add(db.get((seed >> 10) & 63));
    a = a.wrapping_add(db.get((seed >> 12) & 63));
    a = a.wrapping_add(db.get((seed >> 14) & 63));
    a
}

const KEYS: u32 = 256;
const ITERS: u64 = 20_000_000;
const TRIALS: usize = 5;

fn bench(f: impl Fn(u32, Tracked<Db>) -> u32, db: Tracked<Db>) -> f64 {
    // Warm the cache for all keys.
    for k in 0..KEYS {
        std::hint::black_box(f(k, db));
    }
    let mut best = f64::INFINITY;
    for _ in 0..TRIALS {
        let start = Instant::now();
        for j in 0..ITERS {
            let k = (j as u32) & (KEYS - 1);
            std::hint::black_box(f(k, db));
        }
        let ns = start.elapsed().as_nanos() as f64 / ITERS as f64;
        best = best.min(ns);
    }
    best
}

fn main() {
    let db = Db { data: (0..1024).collect() };
    let tracked = db.track();

    let t1 = bench(q1, tracked);
    let t8 = bench(q8, tracked);
    let per_call = (t8 - t1) / 7.0;

    println!("single-threaded hit path (min of {TRIALS} trials, {ITERS} iters each)");
    println!("  q1 (1 tracked call):  {t1:6.1} ns/op");
    println!("  q8 (8 tracked calls): {t8:6.1} ns/op");
    println!("  marginal per tracked call: {per_call:5.1} ns");
}
