//! A small, seedable pseudo-random number generator, written by hand.
//!
//! Training draws random numbers billions of times (subsampling, window sizes,
//! negative samples), so the generator must be fast. It must also be
//! **deterministic**: the same seed gives the same numbers, so a run can be repeated.
//!
//! We use **SplitMix64** (Steele, Lea & Flood 2014; the seeder of Java's
//! `SplittableRandom`). Each step adds a constant to a 64-bit state and then
//! scrambles it with shifts and multiplies. It passes standard statistical test
//! suites and is a few instructions long.
//!
//! word2vec.c uses a plain linear congruential step (`r = r * 25214903917 + 11`),
//! whose low bits are weak; SplitMix64 avoids that at no real cost.
//!
//! Python comparison: like `random.Random(seed)`, but one object you pass around
//! by `&mut` instead of hidden global state.

/// SplitMix64 generator. 8 bytes of state; `Clone` so a test can replay a stream.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// A generator that always produces the same stream for the same `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 random bits.
    ///
    /// `&mut self`: drawing a number changes the state, so the caller must hold
    /// the generator mutably. Rust allows one mutable borrow at a time, which
    /// rules out two parts of the code advancing the same stream unknowingly.
    pub fn next_u64(&mut self) -> u64 {
        // `wrapping_add` / `wrapping_mul`: overflow is intended here (arithmetic
        // mod 2^64). Plain `+` would panic on overflow in debug builds.
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform float in `[0, 1)`, like Python's `random.random()`.
    pub fn next_f64(&mut self) -> f64 {
        // Keep the top 53 bits (an f64 mantissa holds 53) and scale by 2^-53.
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// A uniform float in `[0, 1)` as `f32`, for initialising vectors.
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits fill an f32 mantissa exactly.
        (self.next_u64() >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
    }

    /// A uniform integer in `[0, n)`, like `random.randrange(n)`. `n` must be > 0.
    ///
    /// Lemire's multiply-shift: take the high 64 bits of `random × n`. The bias
    /// is at most n / 2^64, which is far below anything training could notice.
    pub fn below(&mut self, n: u64) -> u64 {
        debug_assert!(n > 0, "below(0) has no valid result");
        // `u128` holds the full 128-bit product without overflow.
        ((u128::from(self.next_u64()) * u128::from(n)) >> 64) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_stream() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        assert_ne!(Rng::new(1).next_u64(), Rng::new(2).next_u64());
    }

    #[test]
    fn known_first_values() {
        // Reference values of SplitMix64 with seed 0 (from the published algorithm).
        let mut r = Rng::new(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(r.next_u64(), 0x6E78_9E6A_A1B9_65F4);
    }

    #[test]
    fn ranges_and_rough_uniformity() {
        let mut r = Rng::new(7);
        let n = 100_000;
        let mut buckets = [0u32; 10];
        let mut sum = 0.0;
        for _ in 0..n {
            let x = r.next_f64();
            assert!((0.0..1.0).contains(&x));
            sum += x;
            buckets[r.below(10) as usize] += 1;
            let f = r.next_f32();
            assert!((0.0..1.0).contains(&f));
        }
        assert!((sum / f64::from(n) - 0.5).abs() < 0.01);
        // Each bucket expects 10,000 (standard deviation about 95); ±500 is over 5 of them.
        assert!(buckets.iter().all(|&b| (9_500..=10_500).contains(&b)));
    }
}
