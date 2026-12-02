//! Keccak-f[1600] using the Arm SHA-3 extension.

use super::RC;
use core::arch::asm;

#[inline]
pub(crate) fn detected() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("sha3")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "sha3")
    }
}

/// Permute once if `blocks` is empty. Otherwise absorb and permute each block.
///
/// # Safety
/// The CPU must support NEON and SHA-3. Nonempty input must consist of
/// entire blocks of `rate` bytes (72, 136, or 168).
#[target_feature(enable = "neon,sha3")]
pub(crate) unsafe fn permute(state: &mut [u64; 25], blocks: &[u8], rate: usize) {
    debug_assert!(
        blocks.is_empty() || (matches!(rate, 72 | 136 | 168) && blocks.len() % rate == 0)
    );
    // At round entry v(5*y+x) holds A[x,y] in its low 64 bits.
    // SAFETY: the caller checked the CPU features. The loads and stores cover
    // the state exactly. The caller supplies complete blocks of the given rate.
    // The inner loop traverses RC once per permutation.
    unsafe {
        asm!(
            "ldp d0, d1, [{state}, #0]",
            "ldp d2, d3, [{state}, #16]",
            "ldp d4, d5, [{state}, #32]",
            "ldp d6, d7, [{state}, #48]",
            "ldp d8, d9, [{state}, #64]",
            "ldp d10, d11, [{state}, #80]",
            "ldp d12, d13, [{state}, #96]",
            "ldp d14, d15, [{state}, #112]",
            "ldp d16, d17, [{state}, #128]",
            "ldp d18, d19, [{state}, #144]",
            "ldp d20, d21, [{state}, #160]",
            "ldp d22, d23, [{state}, #176]",
            "ldr d24, [{state}, #192]",
            "cmp {input}, {limit}",
            "b.eq 4f",
            "3:",
            // Byte-element loads accept any input alignment, even with alignment checking enabled.
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v0.16b, v0.16b, v25.16b",
            "eor v1.16b, v1.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v2.16b, v2.16b, v25.16b",
            "eor v3.16b, v3.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v4.16b, v4.16b, v25.16b",
            "eor v5.16b, v5.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v6.16b, v6.16b, v25.16b",
            "eor v7.16b, v7.16b, v26.16b",
            "ld1 {{v25.8b}}, [{input}], #8",
            "eor v8.16b, v8.16b, v25.16b",
            "cmp {rate}, #72",
            "b.eq 4f",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v9.16b, v9.16b, v25.16b",
            "eor v10.16b, v10.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v11.16b, v11.16b, v25.16b",
            "eor v12.16b, v12.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v13.16b, v13.16b, v25.16b",
            "eor v14.16b, v14.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v15.16b, v15.16b, v25.16b",
            "eor v16.16b, v16.16b, v26.16b",
            "cmp {rate}, #136",
            "b.eq 4f",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v17.16b, v17.16b, v25.16b",
            "eor v18.16b, v18.16b, v26.16b",
            "ld1 {{v25.8b, v26.8b}}, [{input}], #16",
            "eor v19.16b, v19.16b, v25.16b",
            "eor v20.16b, v20.16b, v26.16b",
            "4:",
            "mov {rc}, {base}",
            "2:",
            // θ leaves the five column corrections in v27 through v31.
            "eor3 v28.16b, v0.16b, v5.16b, v10.16b",
            "eor3 v29.16b, v1.16b, v6.16b, v11.16b",
            "eor3 v30.16b, v2.16b, v7.16b, v12.16b",
            "eor3 v31.16b, v3.16b, v8.16b, v13.16b",
            "eor3 v25.16b, v4.16b, v9.16b, v14.16b",
            "eor3 v28.16b, v28.16b, v15.16b, v20.16b",
            "eor3 v29.16b, v29.16b, v16.16b, v21.16b",
            "eor3 v30.16b, v30.16b, v17.16b, v22.16b",
            "eor3 v31.16b, v31.16b, v18.16b, v23.16b",
            "eor3 v25.16b, v25.16b, v19.16b, v24.16b",
            "rax1 v27.2d, v25.2d, v29.2d",
            "rax1 v29.2d, v29.2d, v31.2d",
            "rax1 v31.2d, v31.2d, v28.2d",
            "rax1 v28.2d, v28.2d, v30.2d",
            "rax1 v30.2d, v30.2d, v25.2d",

            // ρ and π. Shift the first two lanes of each output row into the next
            // row's registers so χ can write its five results directly.
            "xar v6.2d, v6.2d, v28.2d, #20",
            "xar v25.2d, v2.2d, v29.2d, #2",
            "xar v2.2d, v12.2d, v29.2d, #21",
            "xar v12.2d, v13.2d, v30.2d, #39",
            "xar v13.2d, v19.2d, v31.2d, #56",
            "xar v19.2d, v23.2d, v30.2d, #8",
            "xar v23.2d, v15.2d, v27.2d, #23",
            "xar v15.2d, v1.2d, v28.2d, #63",
            "xar v26.2d, v8.2d, v30.2d, #9",
            "xar v8.2d, v16.2d, v28.2d, #19",
            "xar v16.2d, v7.2d, v29.2d, #58",
            "xar v7.2d, v10.2d, v27.2d, #61",
            "xar v10.2d, v3.2d, v30.2d, #36",
            "xar v3.2d, v18.2d, v30.2d, #43",
            "xar v18.2d, v17.2d, v29.2d, #49",
            "xar v17.2d, v11.2d, v28.2d, #54",
            "xar v11.2d, v9.2d, v31.2d, #44",
            "xar v9.2d, v22.2d, v29.2d, #3",
            "xar v22.2d, v14.2d, v31.2d, #25",
            "xar v14.2d, v20.2d, v27.2d, #46",
            "xar v20.2d, v4.2d, v31.2d, #37",
            "xar v4.2d, v24.2d, v31.2d, #50",
            "xar v24.2d, v21.2d, v28.2d, #62",
            "xar v21.2d, v5.2d, v27.2d, #28",
            "xar v5.2d, v0.2d, v27.2d, #0",

            "bcax v0.16b, v5.16b, v2.16b, v6.16b",
            "bcax v1.16b, v6.16b, v3.16b, v2.16b",
            "bcax v2.16b, v2.16b, v4.16b, v3.16b",
            "bcax v3.16b, v3.16b, v5.16b, v4.16b",
            "bcax v4.16b, v4.16b, v6.16b, v5.16b",
            "bcax v5.16b, v10.16b, v7.16b, v11.16b",
            "bcax v6.16b, v11.16b, v8.16b, v7.16b",
            "bcax v7.16b, v7.16b, v9.16b, v8.16b",
            "bcax v8.16b, v8.16b, v10.16b, v9.16b",
            "bcax v9.16b, v9.16b, v11.16b, v10.16b",
            "bcax v10.16b, v15.16b, v12.16b, v16.16b",
            "bcax v11.16b, v16.16b, v13.16b, v12.16b",
            "bcax v12.16b, v12.16b, v14.16b, v13.16b",
            "bcax v13.16b, v13.16b, v15.16b, v14.16b",
            "bcax v14.16b, v14.16b, v16.16b, v15.16b",
            "bcax v15.16b, v20.16b, v17.16b, v21.16b",
            "bcax v16.16b, v21.16b, v18.16b, v17.16b",
            "bcax v17.16b, v17.16b, v19.16b, v18.16b",
            "bcax v18.16b, v18.16b, v20.16b, v19.16b",
            "bcax v19.16b, v19.16b, v21.16b, v20.16b",
            "bcax v20.16b, v25.16b, v22.16b, v26.16b",
            "bcax v21.16b, v26.16b, v23.16b, v22.16b",
            "bcax v22.16b, v22.16b, v24.16b, v23.16b",
            "bcax v23.16b, v23.16b, v25.16b, v24.16b",
            "bcax v24.16b, v24.16b, v26.16b, v25.16b",
            "ldr d25, [{rc}], #8",
            "eor v0.16b, v0.16b, v25.16b",
            "cmp {rc}, {end}",
            "b.ne 2b",
            "cmp {input}, {limit}",
            "b.ne 3b",
            "stp d0, d1, [{state}, #0]",
            "stp d2, d3, [{state}, #16]",
            "stp d4, d5, [{state}, #32]",
            "stp d6, d7, [{state}, #48]",
            "stp d8, d9, [{state}, #64]",
            "stp d10, d11, [{state}, #80]",
            "stp d12, d13, [{state}, #96]",
            "stp d14, d15, [{state}, #112]",
            "stp d16, d17, [{state}, #128]",
            "stp d18, d19, [{state}, #144]",
            "stp d20, d21, [{state}, #160]",
            "stp d22, d23, [{state}, #176]",
            "str d24, [{state}, #192]",
            state = in(reg) state.as_mut_ptr(),
            rc = out(reg) _,
            base = in(reg) RC.as_ptr(),
            input = inout(reg) blocks.as_ptr() => _,
            limit = in(reg) blocks.as_ptr().add(blocks.len()),
            rate = in(reg) rate,
            end = in(reg) RC.as_ptr().add(RC.len()),
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _,
            out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(nostack)
        );
    }
}
