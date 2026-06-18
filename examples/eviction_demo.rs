//! Demo for size-bounded eviction. Build with the feature, toggle the cap by arg:
//!
//!   cargo build --release --example eviction_demo --features eviction
//!   /usr/bin/time -l ./eviction_demo unique          # no cap (baseline)
//!   /usr/bin/time -l ./eviction_demo unique 50000    # capped -> bounded RSS
//!   /usr/bin/time -l ./eviction_demo reuse  100000   # reuse under budget -> flat
//!
//! `unique` is the colormesh gap (1M unique keys); `reuse` is genuine reuse.

use std::time::Instant;

use comemo::memoize;

#[memoize]
fn cell(x: u32, y: u32) -> Box<[u8]> {
    let mut acc = x.wrapping_mul(2_654_435_761).wrapping_add(y);
    let mut v = vec![0u8; 256];
    for slot in v.iter_mut() {
        acc = acc.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *slot = (acc >> 24) as u8;
    }
    v.into_boxed_slice()
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "unique".into());
    let cap: Option<usize> = std::env::args().nth(2).and_then(|s| s.parse().ok());
    if let Some(c) = cap {
        comemo::set_capacity(c); // global budget (total entries)
    }

    let start = Instant::now();
    let mut checksum = 0u64;
    match mode.as_str() {
        "unique" => {
            for x in 0..1000u32 {
                for y in 0..1000u32 {
                    checksum = checksum.wrapping_add(cell(x, y)[0] as u64);
                }
            }
        }
        "reuse" => {
            for _ in 0..1000u32 {
                for k in 0..1000u32 {
                    checksum = checksum.wrapping_add(cell(k, 0)[0] as u64);
                }
            }
        }
        // Mixed: a hot reused set interleaved with a cold unique grid — the case
        // count cannot handle. Reuse-aware eviction should reclaim the cold grid
        // and keep the hot set (so the hot set keeps hitting).
        "mixed" => {
            for round in 0..200u32 {
                for k in 0..500u32 {
                    checksum = checksum.wrapping_add(cell(k, 0)[0] as u64); // hot
                }
                for c in 0..2000u32 {
                    checksum = checksum.wrapping_add(cell(1000 + c, round)[0] as u64); // cold
                }
            }
        }
        other => {
            eprintln!("unknown mode {other:?}");
            return;
        }
    }

    let inserted = comemo::total_inserted();
    let hit = comemo::ever_hit_count();
    let never_hit_pct = 100.0 * (inserted - hit) as f64 / inserted.max(1) as f64;
    println!(
        "mode={mode:<7} cap={:<8} wall={:.3}s entries={} inserted={inserted} \
         never_hit={never_hit_pct:.0}% checksum={checksum}",
        cap.map(|c| c.to_string()).unwrap_or_else(|| "none".into()),
        start.elapsed().as_secs_f64(),
        comemo::entry_count(),
    );
}
