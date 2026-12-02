//! FIPS 180-4 SHA-256 compression with the AArch64 SHA-256 instructions.

use super::{BLOCK, K256};
use core::arch::aarch64::*;

#[inline]
pub(crate) fn detected() -> bool {
    if cfg!(target_feature = "sha2") {
        return true;
    }
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("sha2")
    }
    #[cfg(not(feature = "std"))]
    {
        false
    }
}

/// Compress every complete block into the chaining state.
///
/// # Safety
/// The CPU must support NEON and the SHA-256 instructions.
#[target_feature(enable = "neon,sha2")]
pub(crate) unsafe fn compress(state: &mut [u32; 8], data: &[u8]) {
    // SAFETY: each vector load and store is within the state, a complete input
    // block, or the constants table. Input loads use the byte element type.
    unsafe {
        let mut abcd = vld1q_u32(state.as_ptr());
        let mut efgh = vld1q_u32(state.as_ptr().add(4));
        let constants = K256.as_ptr();

        for block in data.chunks_exact(BLOCK) {
            let saved = (abcd, efgh);
            let input = block.as_ptr();
            let mut words = [vdupq_n_u32(0); 4];

            macro_rules! four_rounds {
                ($message:expr, $index:expr) => {{
                    let k = vld1q_u32(constants.add($index));
                    let sum = vaddq_u32($message, k);
                    // SHA256H overwrites ABCD. Keep its destination and pass a
                    // copy of the old ABCD to SHA256H2.
                    core::arch::asm!(
                        "mov {saved:v}.16b, {abcd:v}.16b",
                        "sha256h {abcd:q}, {efgh:q}, {sum:v}.4s",
                        "sha256h2 {efgh:q}, {saved:q}, {sum:v}.4s",
                        abcd = inout(vreg) abcd, efgh = inout(vreg) efgh,
                        saved = out(vreg) _, sum = in(vreg) sum,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }};
            }

            for (group, word) in words.iter_mut().enumerate() {
                let input = vld1q_u8(input.add(16 * group));
                *word = vreinterpretq_u32_u8(vrev32q_u8(input));
                four_rounds!(*word, 4 * group);
            }

            for first_round in (16..64).step_by(16) {
                macro_rules! extend_and_round {
                    ($group:literal) => {{
                        let i = $group;
                        let partial = vsha256su0q_u32(words[i], words[(i + 1) & 3]);
                        words[i] = vsha256su1q_u32(partial, words[(i + 2) & 3], words[(i + 3) & 3]);
                        four_rounds!(words[i], first_round + 4 * i);
                    }};
                }
                extend_and_round!(0);
                extend_and_round!(1);
                extend_and_round!(2);
                extend_and_round!(3);
            }
            abcd = vaddq_u32(abcd, saved.0);
            efgh = vaddq_u32(efgh, saved.1);
        }

        vst1q_u32(state.as_mut_ptr(), abcd);
        vst1q_u32(state.as_mut_ptr().add(4), efgh);
    }
}
