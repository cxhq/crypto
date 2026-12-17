//! FIPS 180-4 SHA-512 compression with the AArch64 SHA-512 instructions.
//!
//! Two rounds take seven cycles on Apple M4 and Qualcomm Oryon: the new EF goes through
//! EXT, SHA512H and an add before the next pair can start. Six registers rotate through
//! AB, CD, EF and GH, so no state is copied, and the saved EF is added before the last
//! pair so the block boundary adds nothing to that chain. The instruction order is
//! measured, not derived.

#[cfg(all(feature = "std", target_os = "linux"))]
mod neoverse;

use super::{BLOCK, K512};
use core::arch::aarch64::{vld1q_u64, vst1q_u64};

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

/// Compress the whole blocks of `first` and then of `second` in one call.
///
/// # Safety
/// The CPU must support NEON and Rust's AArch64 `sha3` target feature,
/// which includes the SHA-512 instructions.
#[target_feature(enable = "neon,sha3")]
pub(crate) unsafe fn compress(state: &mut [u64; 8], first: &[u8], second: &[u8]) {
    let (first, second) = if first.len() < BLOCK {
        (second, first)
    } else {
        (first, second)
    };
    let blocks = first.len() / BLOCK;
    if blocks == 0 {
        return;
    }
    #[cfg(all(feature = "std", target_os = "linux"))]
    if neoverse::detected() {
        // SAFETY: the caller checked the CPU features and first has a whole block.
        return unsafe { neoverse::compress(state, first, second) };
    }
    // SAFETY: the loop reads the whole blocks of both spans and the round constants. The
    // state passes in registers, so the compiler loads and stores it as the target's
    // alignment rules allow. Pointers and counts are widened for targets with 32-bit
    // pointers.
    unsafe {
        let mut ab = vld1q_u64(state.as_ptr());
        let mut cd = vld1q_u64(state.as_ptr().add(2));
        let mut ef = vld1q_u64(state.as_ptr().add(4));
        let mut gh = vld1q_u64(state.as_ptr().add(6));
        core::arch::asm!(
            // Rounds 2p and 2p+1. \s gets K + W + GH, then the delta, and after SHA512H2
            // the new AB; \t gets the new EF, \x + delta (\x is CD except in the last pair).
            ".macro cx_pair cd, ef, gh, s, t, w, off, x",
            r"    ldr q\s, [{k}, #\off]",
            r"    add v\s\().2d, v\s\().2d, \w\().2d",
            r"    ext v\s\().16b, v\s\().16b, v\s\().16b, #8",
            r"    add v\s\().2d, v\s\().2d, v\gh\().2d",
            r"    ext v6.16b, v\ef\().16b, v\gh\().16b, #8",
            r"    ext v7.16b, v\cd\().16b, v\ef\().16b, #8",
            r"    sha512h q\s, q6, v7.2d",
            r"    add v\t\().2d, v\x\().2d, v\s\().2d",
            ".endm",
            // The message words for the next pair.
            ".macro cx_schedule w, w1, w7, w9, w10",
            r"    sha512su0 \w\().2d, \w1\().2d",
            r"    ext v31.16b, \w9\().16b, \w10\().16b, #8",
            r"    sha512su1 \w\().2d, \w7\().2d, v31.2d",
            ".endm",
            // The loop's speed depends on its alignment.
            ".p2align 6",
            "2:",
            "mov v24.16b, v0.16b",
            "mov v25.16b, v1.16b",
            "mov v26.16b, v2.16b",
            "mov v27.16b, v3.16b",
            "ld1 {{v16.16b, v17.16b, v18.16b, v19.16b}}, [{data}], #64",
            "ld1 {{v20.16b, v21.16b, v22.16b, v23.16b}}, [{data}], #64",
            "rev64 v16.16b, v16.16b",
            "rev64 v17.16b, v17.16b",
            "cx_pair 1, 2, 3, 4, 5, v16, 0, 1",
            "sha512h2 q4, q1, v0.2d",
            "rev64 v18.16b, v18.16b",
            "cx_pair 0, 5, 2, 1, 3, v17, 16, 0",
            "sha512h2 q1, q0, v4.2d",
            "rev64 v19.16b, v19.16b",
            "cx_pair 4, 3, 5, 0, 2, v18, 32, 4",
            "sha512h2 q0, q4, v1.2d",
            "rev64 v20.16b, v20.16b",
            "cx_pair 1, 2, 3, 4, 5, v19, 48, 1",
            "sha512h2 q4, q1, v0.2d",
            "rev64 v21.16b, v21.16b",
            "cx_pair 0, 5, 2, 1, 3, v20, 64, 0",
            "sha512h2 q1, q0, v4.2d",
            "rev64 v22.16b, v22.16b",
            "cx_pair 4, 3, 5, 0, 2, v21, 80, 4",
            "sha512h2 q0, q4, v1.2d",
            "rev64 v23.16b, v23.16b",
            "cx_pair 1, 2, 3, 4, 5, v22, 96, 1",
            "sha512h2 q4, q1, v0.2d",
            "cx_pair 0, 5, 2, 1, 3, v23, 112, 0",
            "cx_schedule v16, v17, v23, v20, v21",
            "sha512h2 q1, q0, v4.2d",
            "cx_pair 4, 3, 5, 0, 2, v16, 128, 4",
            "cx_schedule v17, v18, v16, v21, v22",
            "sha512h2 q0, q4, v1.2d",
            "cx_pair 1, 2, 3, 4, 5, v17, 144, 1",
            "cx_schedule v18, v19, v17, v22, v23",
            "sha512h2 q4, q1, v0.2d",
            "cx_pair 0, 5, 2, 1, 3, v18, 160, 0",
            "cx_schedule v19, v20, v18, v23, v16",
            "sha512h2 q1, q0, v4.2d",
            "cx_pair 4, 3, 5, 0, 2, v19, 176, 4",
            "cx_schedule v20, v21, v19, v16, v17",
            "sha512h2 q0, q4, v1.2d",
            "cx_pair 1, 2, 3, 4, 5, v20, 192, 1",
            "cx_schedule v21, v22, v20, v17, v18",
            "sha512h2 q4, q1, v0.2d",
            "cx_pair 0, 5, 2, 1, 3, v21, 208, 0",
            "cx_schedule v22, v23, v21, v18, v19",
            "sha512h2 q1, q0, v4.2d",
            "cx_pair 4, 3, 5, 0, 2, v22, 224, 4",
            "cx_schedule v23, v16, v22, v19, v20",
            "sha512h2 q0, q4, v1.2d",
            "cx_pair 1, 2, 3, 4, 5, v23, 240, 1",
            "cx_schedule v16, v17, v23, v20, v21",
            "sha512h2 q4, q1, v0.2d",
            "cx_pair 0, 5, 2, 1, 3, v16, 256, 0",
            "cx_schedule v17, v18, v16, v21, v22",
            "sha512h2 q1, q0, v4.2d",
            "cx_pair 4, 3, 5, 0, 2, v17, 272, 4",
            "cx_schedule v18, v19, v17, v22, v23",
            "sha512h2 q0, q4, v1.2d",
            "cx_pair 1, 2, 3, 4, 5, v18, 288, 1",
            "cx_schedule v19, v20, v18, v23, v16",
            "sha512h2 q4, q1, v0.2d",
            "cx_pair 0, 5, 2, 1, 3, v19, 304, 0",
            "cx_schedule v20, v21, v19, v16, v17",
            "sha512h2 q1, q0, v4.2d",
            "cx_pair 4, 3, 5, 0, 2, v20, 320, 4",
            "cx_schedule v21, v22, v20, v17, v18",
            "sha512h2 q0, q4, v1.2d",
            "cx_pair 1, 2, 3, 4, 5, v21, 336, 1",
            "cx_schedule v22, v23, v21, v18, v19",
            "sha512h2 q4, q1, v0.2d",
            "cx_pair 0, 5, 2, 1, 3, v22, 352, 0",
            "cx_schedule v23, v16, v22, v19, v20",
            "sha512h2 q1, q0, v4.2d",
            "cx_pair 4, 3, 5, 0, 2, v23, 368, 4",
            "cx_schedule v16, v17, v23, v20, v21",
            "sha512h2 q0, q4, v1.2d",
            "cx_pair 1, 2, 3, 4, 5, v16, 384, 1",
            "cx_schedule v17, v18, v16, v21, v22",
            "sha512h2 q4, q1, v0.2d",
            "cx_pair 0, 5, 2, 1, 3, v17, 400, 0",
            "cx_schedule v18, v19, v17, v22, v23",
            "sha512h2 q1, q0, v4.2d",
            "cx_pair 4, 3, 5, 0, 2, v18, 416, 4",
            "cx_schedule v19, v20, v18, v23, v16",
            "sha512h2 q0, q4, v1.2d",
            "cx_pair 1, 2, 3, 4, 5, v19, 432, 1",
            "cx_schedule v20, v21, v19, v16, v17",
            "sha512h2 q4, q1, v0.2d",
            "cx_pair 0, 5, 2, 1, 3, v20, 448, 0",
            "cx_schedule v21, v22, v20, v17, v18",
            "sha512h2 q1, q0, v4.2d",
            "cx_pair 4, 3, 5, 0, 2, v21, 464, 4",
            "cx_schedule v22, v23, v21, v18, v19",
            "sha512h2 q0, q4, v1.2d",
            "cx_pair 1, 2, 3, 4, 5, v22, 480, 1",
            "cx_schedule v23, v16, v22, v19, v20",
            "sha512h2 q4, q1, v0.2d",
            "cx_pair 0, 5, 2, 1, 3, v23, 496, 0",
            "cx_schedule v16, v17, v23, v20, v21",
            "sha512h2 q1, q0, v4.2d",
            "cx_pair 4, 3, 5, 0, 2, v16, 512, 4",
            "cx_schedule v17, v18, v16, v21, v22",
            "sha512h2 q0, q4, v1.2d",
            "cx_pair 1, 2, 3, 4, 5, v17, 528, 1",
            "cx_schedule v18, v19, v17, v22, v23",
            "sha512h2 q4, q1, v0.2d",
            "cx_pair 0, 5, 2, 1, 3, v18, 544, 0",
            "cx_schedule v19, v20, v18, v23, v16",
            "sha512h2 q1, q0, v4.2d",
            "cx_pair 4, 3, 5, 0, 2, v19, 560, 4",
            "cx_schedule v20, v21, v19, v16, v17",
            "sha512h2 q0, q4, v1.2d",
            "cx_pair 1, 2, 3, 4, 5, v20, 576, 1",
            "cx_schedule v21, v22, v20, v17, v18",
            "sha512h2 q4, q1, v0.2d",
            "cx_pair 0, 5, 2, 1, 3, v21, 592, 0",
            "cx_schedule v22, v23, v21, v18, v19",
            "sha512h2 q1, q0, v4.2d",
            "cx_pair 4, 3, 5, 0, 2, v22, 608, 4",
            "cx_schedule v23, v16, v22, v19, v20",
            "sha512h2 q0, q4, v1.2d",
            // Add the saved EF early: the last EF then needs one add on the chain.
            "add v5.2d, v1.2d, v26.2d",
            "cx_pair 1, 2, 3, 4, 5, v23, 624, 5",
            "sha512h2 q4, q1, v0.2d",
            "add v1.2d, v0.2d, v25.2d",
            "add v0.2d, v4.2d, v24.2d",
            "add v3.2d, v2.2d, v27.2d",
            "mov v2.16b, v5.16b",
            "subs {blocks}, {blocks}, #1",
            "b.ne 2b",
            "cbz {second_blocks}, 3f",
            "mov {data}, {second}",
            "mov {blocks}, {second_blocks}",
            "mov {second_blocks}, #0",
            "b 2b",
            "3:",
            ".purgem cx_pair",
            ".purgem cx_schedule",
            data = inout(reg) first.as_ptr() as usize as u64 => _,
            blocks = inout(reg) blocks as u64 => _,
            second = in(reg) second.as_ptr() as usize as u64,
            second_blocks = inout(reg) (second.len() / BLOCK) as u64 => _,
            k = in(reg) K512.0.as_ptr() as usize as u64,
            inout("v0") ab,
            inout("v1") cd,
            inout("v2") ef,
            inout("v3") gh,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v16") _, out("v17") _,
            out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v31") _,
            options(nostack),
        );
        vst1q_u64(state.as_mut_ptr(), ab);
        vst1q_u64(state.as_mut_ptr().add(2), cd);
        vst1q_u64(state.as_mut_ptr().add(4), ef);
        vst1q_u64(state.as_mut_ptr().add(6), gh);
    }
}
