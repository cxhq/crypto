//! SHA-512 compression for Neoverse V1 and V2.
//!
//! SHA512H normally returns the two T1 words. Adding C and D to its input
//! makes it return the new E and F directly. Its internal addition of D must
//! then take zero, since the first round has already added D. Subtracting the
//! original C and D recovers T1 for SHA512H2. This removes a vector add from
//! the dependency between successive SHA512H instructions. On Graviton 3 and 4
//! compression drops from about 358 to 284 cycles per block.

use super::{BLOCK, K512};
use core::arch::aarch64::{vld1q_u64, vst1q_u64};
use core::arch::asm;
use core::ffi::c_ulong;
use core::sync::atomic::{AtomicU8, Ordering::Relaxed};

#[inline]
pub(super) fn detected() -> bool {
    static NEOVERSE: AtomicU8 = AtomicU8::new(0);
    match NEOVERSE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = is_v1_or_v2();
            NEOVERSE.store(if yes { 2 } else { 1 }, Relaxed);
            yes
        }
    }
}

fn is_v1_or_v2() -> bool {
    extern "C" {
        fn getauxval(kind: c_ulong) -> c_ulong;
    }
    const AT_HWCAP: c_ulong = 16;
    const HWCAP_CPUID: c_ulong = 1 << 11;
    // SAFETY: getauxval accepts any auxiliary vector key.
    if unsafe { getauxval(AT_HWCAP) } & HWCAP_CPUID == 0 {
        return false;
    }
    let midr: u64;
    // SAFETY: HWCAP_CPUID permits user-space reads of MIDR_EL1.
    unsafe { asm!("mrs {}, midr_el1", out(reg) midr, options(nomem, nostack, preserves_flags)) };
    let implementer = (midr >> 24) & 0xff;
    let part = (midr >> 4) & 0xfff;
    implementer == 0x41 && matches!(part, 0xd40 | 0xd4f)
}

/// # Safety
/// The CPU must support NEON and SHA-512. `first` must contain at least one block.
#[target_feature(enable = "neon,sha3")]
pub(super) unsafe fn compress(state: &mut [u64; 8], first: &[u8], second: &[u8]) {
    // SAFETY: the loop reads only complete blocks and 80 aligned round constants.
    // The four vector inputs and outputs cover the eight words of state.
    unsafe {
        let mut ab = vld1q_u64(state.as_ptr());
        let mut cd = vld1q_u64(state.as_ptr().add(2));
        let mut ef = vld1q_u64(state.as_ptr().add(4));
        let mut gh = vld1q_u64(state.as_ptr().add(6));
        asm!(
            ".macro cx_nv_pair off, ab, cd, ef, gh, t, w, next, fourth, fifth, prev",
            r"    ldr q28, [{k}, #(\off)]",
            r"    add v28.2d, v28.2d, v\w\().2d",
            "     ext v28.16b, v28.16b, v28.16b, #8",
            r"    ext v6.16b, v\ef\().16b, v\gh\().16b, #8",
            r"    ext v7.16b, v5.16b, v\ef\().16b, #8",
            r"    add v\t\().2d, v28.2d, v\gh\().2d",
            r"    add v\t\().2d, v\t\().2d, v\cd\().2d",
            r"    sha512h q\t, q6, v7.2d",
            r"    sub v\gh\().2d, v\t\().2d, v\cd\().2d",
            r"    sha512h2 q\gh, q\cd, v\ab\().2d",
            // Expand the two message words needed 16 rounds from now.
            r"    .if (\off) < 512",
            r"        sha512su0 v\w\().2d, v\next\().2d",
            r"        ext v31.16b, v\fourth\().16b, v\fifth\().16b, #8",
            r"        sha512su1 v\w\().2d, v\prev\().2d, v31.2d",
            "     .endif",
            ".endm",
            // State registers rotate every five pairs, message registers every eight.
            ".macro cx_nv_eight off, a, b, c, d, e",
            r"    cx_nv_pair \off+0,   \a, \b, \c, \d, \e, 16, 17, 20, 21, 23",
            r"    cx_nv_pair \off+16,  \d, \a, \e, \c, \b, 17, 18, 21, 22, 16",
            r"    cx_nv_pair \off+32,  \c, \d, \b, \e, \a, 18, 19, 22, 23, 17",
            r"    cx_nv_pair \off+48,  \e, \c, \a, \b, \d, 19, 20, 23, 16, 18",
            r"    cx_nv_pair \off+64,  \b, \e, \d, \a, \c, 20, 21, 16, 17, 19",
            r"    cx_nv_pair \off+80,  \a, \b, \c, \d, \e, 21, 22, 17, 18, 20",
            r"    cx_nv_pair \off+96,  \d, \a, \e, \c, \b, 22, 23, 18, 19, 21",
            r"    cx_nv_pair \off+112, \c, \d, \b, \e, \a, 23, 16, 19, 20, 22",
            ".endm",
            "movi v5.2d, #0",
            ".p2align 6",
            "2:",
            "mov v24.16b, v0.16b",
            "mov v25.16b, v1.16b",
            "mov v26.16b, v2.16b",
            "mov v27.16b, v3.16b",
            "ld1 {{v16.16b, v17.16b, v18.16b, v19.16b}}, [{data}], #64",
            "ld1 {{v20.16b, v21.16b, v22.16b, v23.16b}}, [{data}], #64",
            ".irp w, 16, 17, 18, 19, 20, 21, 22, 23",
            r"    rev64 v\w\().16b, v\w\().16b",
            ".endr",
            "cx_nv_eight 0,   0, 1, 2, 3, 4",
            "cx_nv_eight 128, 4, 2, 0, 1, 3",
            "cx_nv_eight 256, 3, 0, 4, 2, 1",
            "cx_nv_eight 384, 1, 4, 3, 0, 2",
            "cx_nv_eight 512, 2, 3, 1, 4, 0",
            "add v0.2d, v0.2d, v24.2d",
            "add v1.2d, v1.2d, v25.2d",
            "add v2.2d, v2.2d, v26.2d",
            "add v3.2d, v3.2d, v27.2d",
            "subs {blocks}, {blocks}, #1",
            "b.ne 2b",
            "cbz {second_blocks}, 3f",
            "mov {data}, {second}",
            "mov {blocks}, {second_blocks}",
            "mov {second_blocks}, #0",
            "b 2b",
            "3:",
            ".purgem cx_nv_pair",
            ".purgem cx_nv_eight",
            data = inout(reg) first.as_ptr() as usize as u64 => _,
            blocks = inout(reg) (first.len() / BLOCK) as u64 => _,
            second = in(reg) second.as_ptr() as usize as u64,
            second_blocks = inout(reg) (second.len() / BLOCK) as u64 => _,
            k = in(reg) K512.0.as_ptr() as usize as u64,
            inout("v0") ab, inout("v1") cd, inout("v2") ef, inout("v3") gh,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v16") _, out("v17") _,
            out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v31") _,
            options(nostack),
        );
        vst1q_u64(state.as_mut_ptr(), ab);
        vst1q_u64(state.as_mut_ptr().add(2), cd);
        vst1q_u64(state.as_mut_ptr().add(4), ef);
        vst1q_u64(state.as_mut_ptr().add(6), gh);
    }
}
