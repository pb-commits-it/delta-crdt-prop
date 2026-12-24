//! Deterministic `SplitMix64`-seeded `Xoshiro256**` PRNG for reproducible simulation.

/// Deterministic pseudo-random number generator (`Xoshiro256**`).
#[derive(Clone, Debug)]
pub struct SimRng {
    state: [u64; 4],
}

impl SimRng {
    /// Seeds a new generator from `seed` via `SplitMix64`.
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut state = [next_sm(), next_sm(), next_sm(), next_sm()];
        if state == [0, 0, 0, 0] {
            state[0] = 1;
        }
        Self { state }
    }

    /// Generates the next uniform `u64`.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Generates a uniform integer in `0..bound` (returns `0` if `bound == 0`).
    pub fn range_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        usize::try_from(self.next_u64() % (bound as u64)).unwrap_or(0)
    }

    /// Generates a uniform `u64` in `0..bound` (returns `0` if `bound == 0`).
    pub fn range_u64(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        self.next_u64() % bound
    }

    /// Returns `true` with probability `pct / 100`.
    pub fn chance_pct(&mut self, pct: u8) -> bool {
        if pct == 0 {
            return false;
        }
        if pct >= 100 {
            return true;
        }
        (self.next_u64() % 100) < u64::from(pct)
    }

    /// Generates a lowercase ASCII character in `'a'..='z'`.
    pub fn ascii_lower(&mut self) -> char {
        let offset = u8::try_from(self.next_u64() % 26).unwrap_or(0);
        char::from(b'a' + offset)
    }
}
