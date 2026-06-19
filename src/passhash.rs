//! A hasher for map keys that are already high-quality 128-bit hashes.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// A [`Hasher`] for map keys that are already high-quality `u128` hashes (i.e.
/// comemo's own SipHash-derived keys). Instead of re-hashing the key — which is
/// redundant, since its bits are already uniformly distributed — it passes the
/// low 64-bit word straight through.
///
/// A 64-bit slice of a uniform 128-bit hash is itself uniform, which is exactly
/// what hashbrown needs (it uses the top 7 bits as SIMD control bytes and the
/// rest for the bucket index). Distinct keys colliding on their low word stay
/// correct — they are still compared by full `u128` equality, costing only an
/// extra probe — and are vanishingly rare for a good hash.
///
/// This is valid *only* for maps keyed purely on such a `u128`. For a compound
/// key (e.g. `(NodeId, u128)`) the other fields would be dropped, so those maps
/// must keep a regular hasher.
#[derive(Default)]
pub struct PassThroughU128(u64);

impl Hasher for PassThroughU128 {
    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.0 = i as u64;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // `u128` keys hash exclusively via `write_u128`, so this is never hit in
        // practice. Keep a correct (if unremarkable) fallback rather than panic,
        // so the hasher stays sound if ever used with another key shape.
        let mut h = self.0;
        for &b in bytes {
            h = h.rotate_left(8) ^ u64::from(b);
        }
        self.0 = h;
    }
}

/// A [`HashMap`] keyed on a `u128` that is already a good hash.
pub type U128Map<V> = HashMap<u128, V, BuildHasherDefault<PassThroughU128>>;
