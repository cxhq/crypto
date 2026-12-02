//! FIPS 180-4 SHA-512 compression with the AArch64 SHA-512 instructions.

use super::{BLOCK, K512};
use crate::consts::ROUNDS_512;
use core::arch::aarch64::*;

// SHA512H works on the second round in lane 0 and the first in lane 1.
// Put the constants in that order so the message swap can run independently
// of adding the constants to the chaining state.
static ROUND_CONSTANTS: [u64; ROUNDS_512] = {
    let mut constants = [0; ROUNDS_512];
    let mut i = 0;
    while i < constants.len() {
        constants[i] = K512[i ^ 1];
        i += 1;
    }
    constants
};

#[inline]
pub(crate) fn detected() -> bool {
    if cfg!(target_feature = "sha3") {
        return true;
    }
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("sha3")
    }
    #[cfg(not(feature = "std"))]
    {
        false
    }
}

// Work holds AB, CD, EF, GH as adjacent word pairs. A two-round step leaves
// the old AB and EF pairs intact as the next CD and GH. The next AB and EF
// go in the old GH and CD slots, so the logical starting slot moves back one.
macro_rules! round_pair {
    ($work:ident, $group:literal, $message:expr, $constant:expr) => {{
        let ab = (4 - ($group & 3)) & 3;
        let cd = (ab + 1) & 3;
        let ef = (ab + 2) & 3;
        let gh = (ab + 3) & 3;

        let msg = $message;
        let words = vextq_u64(msg, msg, 1);
        let sum = vaddq_u64(vaddq_u64($work[gh], $constant), words);
        let de = vextq_u64($work[cd], $work[ef], 1);
        let fg = vextq_u64($work[ef], $work[gh], 1);
        let delta = vsha512hq_u64(sum, fg, de);
        $work[gh] = vsha512h2q_u64(delta, $work[cd], $work[ab]);
        $work[cd] = vaddq_u64($work[cd], delta);
    }};
}

macro_rules! sixteen_rounds {
    ($pair:ident) => {{
        $pair!(0);
        $pair!(1);
        $pair!(2);
        $pair!(3);
        $pair!(4);
        $pair!(5);
        $pair!(6);
        $pair!(7);
    }};
}

/// Compress every complete block into the chaining state.
///
/// # Safety
/// The CPU must support NEON and Rust's AArch64 `sha3` target feature,
/// which includes the SHA-512 instructions.
#[target_feature(enable = "neon,sha3")]
pub(crate) unsafe fn compress(state: &mut [u64; 8], data: &[u8]) {
    // SAFETY: all vector accesses are inside the state, a complete input
    // block, or the constants table. Input loads use the byte element type.
    unsafe {
        let mut work: [uint64x2_t; 4] =
            core::array::from_fn(|i| vld1q_u64(state.as_ptr().add(2 * i)));
        let constants = ROUND_CONSTANTS.as_ptr();

        for block in data.chunks_exact(BLOCK) {
            let saved = work;
            let input = block.as_ptr();
            let mut schedule: [uint64x2_t; 8] = core::array::from_fn(|i| {
                let bytes = vld1q_u8(input.add(16 * i));
                vreinterpretq_u64_u8(vrev64q_u8(bytes))
            });

            macro_rules! first_pair {
                ($group:literal) => {
                    round_pair!(
                        work,
                        $group,
                        schedule[$group],
                        vld1q_u64(constants.add(2 * $group))
                    );
                };
            }
            sixteen_rounds!(first_pair);

            for first_round in (16..80).step_by(16) {
                macro_rules! extend_and_round {
                    ($group:literal) => {{
                        let i = $group;
                        // SU0 accumulates W[t-16] and sigma0; SU1 adds
                        // W[t-7] and sigma1. EXT supplies the unaligned W pair.
                        let partial = vsha512su0q_u64(schedule[i], schedule[(i + 1) & 7]);
                        let w7 = vextq_u64(schedule[(i + 4) & 7], schedule[(i + 5) & 7], 1);
                        let next = vsha512su1q_u64(partial, schedule[(i + 7) & 7], w7);
                        schedule[i] = next;
                        round_pair!(
                            work,
                            $group,
                            next,
                            vld1q_u64(constants.add(first_round + 2 * i))
                        );
                    }};
                }
                sixteen_rounds!(extend_and_round);
            }

            for (pair, previous) in work.iter_mut().zip(saved) {
                *pair = vaddq_u64(*pair, previous);
            }
        }

        for (i, pair) in work.into_iter().enumerate() {
            vst1q_u64(state.as_mut_ptr().add(2 * i), pair);
        }
    }
}
