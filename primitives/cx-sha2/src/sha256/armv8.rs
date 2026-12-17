//! FIPS 180-4 SHA-256 compression with the AArch64 SHA-256 instructions.
//!
//! SHA256H and SHA256H2 set the speed: each reads the other's result through a
//! five-cycle operand, so four rounds take five cycles on Apple M4 and Qualcomm Oryon.
//! On macOS (M4) SHA256SU0 keeps the P-core clock higher in bulk hashing. Elsewhere NEON
//! computes sigma0: Oryon issues SHA256SU0 on the rounds' pipe (NEON is 6% faster there),
//! and the A17 Pro showed no bulk gain and lost at one-block messages.

use super::{BLOCK, K256};
use core::arch::aarch64::{vld1q_u32, vst1q_u32};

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

#[cfg(target_os = "macos")]
macro_rules! sigma0 {
    () => {
        r"sha256su0 \w\().4s, \next\().4s"
    };
}

#[cfg(not(target_os = "macos"))]
macro_rules! sigma0 {
    () => {
        r"ext v24.16b, \w\().16b, \next\().16b, #4
          ushr v25.4s, v24.4s, #7
          sli v25.4s, v24.4s, #25
          ushr v26.4s, v24.4s, #18
          sli v26.4s, v24.4s, #14
          ushr v24.4s, v24.4s, #3
          eor v25.16b, v25.16b, v26.16b
          eor v25.16b, v25.16b, v24.16b
          add \w\().4s, \w\().4s, v25.4s"
    };
}

/// Compress the whole blocks of `first` and then of `second` in one call.
///
/// # Safety
/// The CPU must support NEON and the SHA-256 instructions.
#[target_feature(enable = "neon,sha2")]
pub(crate) unsafe fn compress(state: &mut [u32; 8], first: &[u8], second: &[u8]) {
    let (first, second) = if first.len() < BLOCK {
        (second, first)
    } else {
        (first, second)
    };
    let blocks = first.len() / BLOCK;
    if blocks == 0 {
        return;
    }
    // SAFETY: the loop reads the whole blocks of both spans and the round constants. The
    // state passes in registers, so the compiler loads and stores it as the target's
    // alignment rules allow. Pointers and counts are widened for targets with 32-bit
    // pointers.
    unsafe {
        let mut abcd = vld1q_u32(state.as_ptr());
        let mut efgh = vld1q_u32(state.as_ptr().add(4));
        core::arch::asm!(
            // Four rounds. SHA256H overwrites ABCD, which SHA256H2 still reads.
            ".macro cx_rounds wk",
            "    mov v2.16b, v0.16b",
            r"    sha256h q0, q1, \wk\().4s",
            r"    sha256h2 q1, q2, \wk\().4s",
            ".endm",
            ".macro cx_sigma0 w, next",
            sigma0!(),
            ".endm",
            // The loop's speed depends on its alignment.
            ".p2align 6",
            "2:",
            "mov v18.16b, v0.16b",
            "mov v19.16b, v1.16b",
            "ld1 {{v4.16b, v5.16b, v6.16b, v7.16b}}, [{data}], #64",
            "rev32 v4.16b, v4.16b",
            "rev32 v5.16b, v5.16b",
            "rev32 v6.16b, v6.16b",
            "rev32 v7.16b, v7.16b",
            "ldr q16, [{k}]",
            "add v16.4s, v16.4s, v4.4s",
            "ldr q17, [{k}, #16]",
            "cx_sigma0 v4, v5",
            "cx_rounds v16",
            "add v17.4s, v17.4s, v5.4s",
            "ldr q16, [{k}, #32]",
            "cx_sigma0 v5, v6",
            "cx_rounds v17",
            "sha256su1 v4.4s, v6.4s, v7.4s",
            "add v16.4s, v16.4s, v6.4s",
            "ldr q17, [{k}, #48]",
            "cx_sigma0 v6, v7",
            "cx_rounds v16",
            "sha256su1 v5.4s, v7.4s, v4.4s",
            "add v17.4s, v17.4s, v7.4s",
            "ldr q16, [{k}, #64]",
            "cx_sigma0 v7, v4",
            "cx_rounds v17",
            "sha256su1 v6.4s, v4.4s, v5.4s",
            "add v16.4s, v16.4s, v4.4s",
            "ldr q17, [{k}, #80]",
            "cx_sigma0 v4, v5",
            "cx_rounds v16",
            "sha256su1 v7.4s, v5.4s, v6.4s",
            "add v17.4s, v17.4s, v5.4s",
            "ldr q16, [{k}, #96]",
            "cx_sigma0 v5, v6",
            "cx_rounds v17",
            "sha256su1 v4.4s, v6.4s, v7.4s",
            "add v16.4s, v16.4s, v6.4s",
            "ldr q17, [{k}, #112]",
            "cx_sigma0 v6, v7",
            "cx_rounds v16",
            "sha256su1 v5.4s, v7.4s, v4.4s",
            "add v17.4s, v17.4s, v7.4s",
            "ldr q16, [{k}, #128]",
            "cx_sigma0 v7, v4",
            "cx_rounds v17",
            "sha256su1 v6.4s, v4.4s, v5.4s",
            "add v16.4s, v16.4s, v4.4s",
            "ldr q17, [{k}, #144]",
            "cx_sigma0 v4, v5",
            "cx_rounds v16",
            "sha256su1 v7.4s, v5.4s, v6.4s",
            "add v17.4s, v17.4s, v5.4s",
            "ldr q16, [{k}, #160]",
            "cx_sigma0 v5, v6",
            "cx_rounds v17",
            "sha256su1 v4.4s, v6.4s, v7.4s",
            "add v16.4s, v16.4s, v6.4s",
            "ldr q17, [{k}, #176]",
            "cx_sigma0 v6, v7",
            "cx_rounds v16",
            "sha256su1 v5.4s, v7.4s, v4.4s",
            "add v17.4s, v17.4s, v7.4s",
            "ldr q16, [{k}, #192]",
            "cx_sigma0 v7, v4",
            "cx_rounds v17",
            "sha256su1 v6.4s, v4.4s, v5.4s",
            "add v16.4s, v16.4s, v4.4s",
            "ldr q17, [{k}, #208]",
            "cx_rounds v16",
            "sha256su1 v7.4s, v5.4s, v6.4s",
            "add v17.4s, v17.4s, v5.4s",
            "ldr q16, [{k}, #224]",
            "cx_rounds v17",
            "add v16.4s, v16.4s, v6.4s",
            "ldr q17, [{k}, #240]",
            "cx_rounds v16",
            "add v17.4s, v17.4s, v7.4s",
            "cx_rounds v17",
            "add v0.4s, v0.4s, v18.4s",
            "add v1.4s, v1.4s, v19.4s",
            "subs {blocks}, {blocks}, #1",
            "b.ne 2b",
            "cbz {second_blocks}, 3f",
            "mov {data}, {second}",
            "mov {blocks}, {second_blocks}",
            "mov {second_blocks}, #0",
            "b 2b",
            "3:",
            ".purgem cx_rounds",
            ".purgem cx_sigma0",
            data = inout(reg) first.as_ptr() as usize as u64 => _,
            blocks = inout(reg) blocks as u64 => _,
            second = in(reg) second.as_ptr() as usize as u64,
            second_blocks = inout(reg) (second.len() / BLOCK) as u64 => _,
            k = in(reg) K256.0.as_ptr() as usize as u64,
            inout("v0") abcd,
            inout("v1") efgh,
            out("v2") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v16") _,
            out("v17") _, out("v18") _, out("v19") _, out("v24") _, out("v25") _, out("v26") _,
            options(nostack),
        );
        vst1q_u32(state.as_mut_ptr(), abcd);
        vst1q_u32(state.as_mut_ptr().add(4), efgh);
    }
}
