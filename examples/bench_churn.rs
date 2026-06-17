//! Single-threaded microbench under tracked-instance id churn.
//!
//! Real users (e.g. Typst) mint a fresh tracked-instance id on every
//! `.track()`/`reborrow()`/`downgrade()`. With the old global accelerator, each
//! new id streams into a shared `Vec` behind a lock and triggers `resize`
//! (write-lock + grow); the thread-local accelerator just inserts into a local
//! map. This bench mints a fresh instance per memoized call to expose that cost,
//! evicting periodically like a real compile loop.
//!
//! Run with: `cargo run --release --example bench_churn`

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
fn query(seed: u32, db: Tracked<Db>) -> u32 {
    let a = db.get(seed & 63);
    let b = db.get((seed >> 3) & 63);
    let c = db.get((seed >> 6) & 63);
    a.wrapping_add(b).wrapping_add(c).wrapping_add(seed)
}

const KEYS: u32 = 256;
const FRAMES: u64 = 2000;
const PER_FRAME: u64 = 5000;
const EVICT_EVERY: u64 = 100;
const TRIALS: usize = 5;

fn main() {
    let db = Db { data: (0..1024).collect() };

    // Warm the cache once.
    let warm = db.track();
    for k in 0..KEYS {
        std::hint::black_box(query(k, warm));
    }

    let mut best = f64::INFINITY;
    for _ in 0..TRIALS {
        let start = Instant::now();
        for f in 0..FRAMES {
            for j in 0..PER_FRAME {
                // Fresh tracked instance (new id) on every call, like a real
                // workload that re-tracks constantly.
                let tracked = db.track();
                let k = (j as u32) & (KEYS - 1);
                std::hint::black_box(query(k, tracked));
            }
            // Evict periodically (not every frame), so instance ids climb
            // between evictions as they do in a real compile.
            if f % EVICT_EVERY == EVICT_EVERY - 1 {
                comemo::evict(10);
            }
        }
        let ops = (FRAMES * PER_FRAME) as f64;
        let ns = start.elapsed().as_nanos() as f64 / ops;
        best = best.min(ns);
    }

    println!("single-threaded, fresh instance id per call (min of {TRIALS} trials)");
    println!("  {best:6.1} ns per memoized call (3 tracked calls each)");
}
