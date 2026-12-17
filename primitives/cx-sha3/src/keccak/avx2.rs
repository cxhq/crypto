//! `Keccak-f[1600]` on six 256-bit registers and one general register (AVX2 with BMI1).
//!
//! The lanes are grouped by the lines through the origin of the 5 by 5 state: row 0 (X),
//! column 0 (Y) and the four slopes (S1 to S4, lane (x, s*x) for x = 1..4), each without the
//! origin. π maps these six lines onto each other lane for lane (X to Y to S3 to S2 to S4 to S1
//! to X), so it is a renaming of registers plus the in-register permutes that restore the lane
//! orders: by column for θ, by row for χ.
//!
//! χ on rows 1 to 4 goes through column form. With `K[k] = S[1/k]`, the lane of `K[k]` in row y
//! belongs to column k*y, so moving every lane to the register of its column is, row by row,
//! a multiplication of the register index in GF(5)*: by 4 in two of the rows, then by 2 in
//! two, one blend per register each time. There χ is five `vpandn` between whole registers;
//! the same two steps backwards return the products to their lines.
//!
//! The origin lane is kept in a general register. θ, χ and ι on it are then scalar
//! instructions, which have a port the vector rounds leave idle, and the vector side takes
//! its two uses of the lane as broadcasts from memory. Every load from the scratch block in a
//! round is eight bytes out of one earlier store, so it is forwarded.
//!
//! Input reaches the registers without gathers, which compete for the vector ports and are
//! slow under the gather mitigation microcode. Lanes 5 and up of a block are copied by scalar
//! moves into the scratch block, in the order of the registers, while the block before it is
//! permuted; absorbing them is then five 32-byte loads from stores long retired.
//!
//! The order of the instructions in a round was tuned on a Coffee Lake core, which binds an
//! instruction to an execution port about forty cycles before it runs.

use super::RC;
use core::arch::asm;
use core::ptr;

/// Without `std`, the target features alone select the kernel.
#[inline]
pub(crate) fn detected() -> bool {
    #[cfg(feature = "std")]
    {
        supported() && skylake()
    }
    #[cfg(not(feature = "std"))]
    {
        supported()
    }
}

/// Whether the CPU can run this kernel (AVX2 and BMI1).
#[inline]
pub(crate) fn supported() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi1")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(target_feature = "avx2", target_feature = "bmi1"))
    }
}

/// Whether the core is Skylake or one of its derivatives (Intel Core 6th to 10th generation).
///
/// This schedule is slower than the scalar rounds on Zen 2 and Zen 3 and on Golden Cove (Intel
/// 12th generation and later, whose AVX-512 parts take the AVX-512 kernel instead), so it is used
/// only on the family it was measured on.
#[cfg(feature = "std")]
fn skylake() -> bool {
    use core::arch::x86_64::__cpuid;
    use core::sync::atomic::{AtomicU8, Ordering};
    // SGX enclaves cannot issue CPUID.
    if cfg!(target_env = "sgx") {
        return false;
    }
    // 0: not yet known, 1: no, 2: yes.
    static CACHE: AtomicU8 = AtomicU8::new(0);
    match CACHE.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    // SAFETY: CPUID exists on every x86-64 processor; leaf 1 is always implemented.
    #[allow(unused_unsafe)]
    let (vendor, signature) = unsafe { (__cpuid(0), __cpuid(1).eax) };
    let intel = (vendor.ebx, vendor.edx, vendor.ecx) == (0x756e_6547, 0x4965_6e69, 0x6c65_746e);
    let family = (signature >> 8) & 0xf;
    let model = ((signature >> 4) & 0xf) | ((signature >> 12) & 0xf0);
    // Skylake client 0x4E and 0x5E; Kaby, Coffee, Whiskey and Amber Lake 0x8E and 0x9E;
    // Comet Lake 0xA5 and 0xA6.
    let yes = intel && family == 6 && matches!(model, 0x4e | 0x5e | 0x8e | 0x9e | 0xa5 | 0xa6);
    CACHE.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
    yes
}

/// The left and right shift counts of the six ρ rotations.
#[repr(C, align(32))]
struct Tables([[u64; 4]; 12]);

static TABLES: Tables = Tables([
    [44, 43, 21, 14],
    [20, 21, 43, 50],
    [10, 61, 55, 8],
    [54, 3, 9, 56],
    [45, 6, 56, 39],
    [19, 58, 8, 25],
    [2, 15, 25, 20],
    [62, 49, 39, 44],
    [1, 62, 28, 27],
    [63, 2, 36, 37],
    [36, 3, 41, 18],
    [28, 61, 23, 46],
]);

/// Scratch for the rounds (the θ effect on column 0, row 0 of the χ input, and the origin lane
/// before and after θ), then lanes 5 to 20 of the next block in the order of the registers.
#[repr(C, align(32))]
struct Scratch([u64; 32]);

/// Permute once if `blocks` is empty. Otherwise absorb and permute each block.
///
/// # Safety
/// The CPU must support AVX2 and BMI1. Nonempty input must consist of entire blocks of `rate`
/// bytes (72, 136, or 168).
#[inline]
#[target_feature(enable = "avx2,bmi1")]
pub(crate) unsafe fn permute(state: &mut [u64; 25], blocks: &[u8], rate: usize) {
    debug_assert!(
        blocks.is_empty() || (matches!(rate, 72 | 136 | 168) && blocks.len() % rate == 0)
    );
    // SAFETY: the caller checked the CPU features and supplies complete blocks. With a state
    // and no last block, `sponge` reads and writes the state only.
    unsafe {
        sponge(
            state.as_mut_ptr(),
            blocks,
            rate,
            ptr::null(),
            ptr::null_mut(),
            0,
        )
    }
}

/// One-shot sponge: absorb `data` padded with `domain`, write the first `out.len()` bytes.
///
/// # Safety
/// The CPU must support AVX2 and BMI1. `rate` is 72, 136, or 168 and `out.len()` is 32 or 64.
#[inline]
#[target_feature(enable = "avx2,bmi1")]
pub(crate) unsafe fn digest(data: &[u8], rate: usize, domain: u8, out: &mut [u8]) {
    debug_assert!(matches!(rate, 72 | 136 | 168) && matches!(out.len(), 32 | 64));
    let (blocks, tail) = data.split_at(data.len() - data.len() % rate);
    // Build the padded last block from whole lanes, so each lane load in `sponge` forwards
    // from a single store, and extend it with zeros to a whole state.
    let mut last = [0u64; 25];
    let mut words = tail.chunks_exact(8);
    for (lane, word) in last.iter_mut().zip(words.by_ref()) {
        *lane = u64::from_le_bytes(word.try_into().unwrap());
    }
    let mut partial = u64::from(domain);
    for &byte in words.remainder().iter().rev() {
        partial = (partial << 8) | u64::from(byte);
    }
    last[tail.len() / 8] = partial;
    last[rate / 8 - 1] ^= 1 << 63;
    // SAFETY: the caller checked the CPU features. `blocks` holds complete blocks, `last` holds
    // one more block, zero from `rate` bytes up to 25 lanes, and `out` has room for `out.len()`
    // (32 or 64) bytes.
    unsafe {
        sponge(
            ptr::null_mut(),
            blocks,
            rate,
            last.as_ptr().cast(),
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

/// Absorb `blocks`, then the block at `last` unless it is null, permuting after each. With no
/// input at all, permute once. A null `state` starts from zero and writes `outlen` bytes of the
/// result to `out`; otherwise the state is read and written back.
///
/// # Safety
/// The CPU must support AVX2 and BMI1. `blocks` consists of entire blocks of `rate` bytes (72,
/// 136, or 168). `last`, if not null, points to 25 lanes: one more block, then zeros. Either
/// `state` points to 25 lanes, or it is null, `last` is not, and `out` points to `outlen` (32 or
/// 64) writable bytes.
#[target_feature(enable = "avx2,bmi1")]
#[inline(never)]
unsafe fn sponge(
    state: *mut u64,
    blocks: &[u8],
    rate: usize,
    last: *const u8,
    out: *mut u8,
    outlen: usize,
) {
    let mut scratch = Scratch([0; 32]);
    // In the rounds `o` holds A[0,0] and ymm1 to ymm6 hold X, Y, S1, S2, S3 and S4.
    // SAFETY: the caller checked the CPU features. Loads cover the state or the 25 lanes at
    // `last`, the lanes of a block below `rate / 8`, the tables and the scratch block; stores
    // cover the state or `outlen` bytes of `out`, and the scratch block. `vzeroupper` leaves no
    // upper half dirty.
    unsafe {
        asm!(
            // Load the state. Without one, a last block that follows no other is the state after
            // its absorption, being zero-extended; else start from zero.
            "mov {t}, {state}",
            "test {t}, {t}",
            "jnz 13f",
            "cmp {input}, {limit}",
            "jne 7f",
            "mov {t}, {last}",
            "xor {last:e}, {last:e}",
            "13:",
            "mov {o}, qword ptr [{t}]",
            "vmovdqu ymm1, ymmword ptr [{t} + 8]",
            "vmovq xmm2, qword ptr [{t} + 40]",
            "vpinsrq xmm2, xmm2, qword ptr [{t} + 80], 1",
            "vmovq xmm7, qword ptr [{t} + 120]",
            "vpinsrq xmm7, xmm7, qword ptr [{t} + 160], 1",
            "vinserti128 ymm2, ymm2, xmm7, 1",
            "vmovq xmm3, qword ptr [{t} + 48]",
            "vpinsrq xmm3, xmm3, qword ptr [{t} + 96], 1",
            "vmovq xmm7, qword ptr [{t} + 144]",
            "vpinsrq xmm7, xmm7, qword ptr [{t} + 192], 1",
            "vinserti128 ymm3, ymm3, xmm7, 1",
            "vmovq xmm4, qword ptr [{t} + 88]",
            "vpinsrq xmm4, xmm4, qword ptr [{t} + 176], 1",
            "vmovq xmm7, qword ptr [{t} + 64]",
            "vpinsrq xmm7, xmm7, qword ptr [{t} + 152], 1",
            "vinserti128 ymm4, ymm4, xmm7, 1",
            "vmovq xmm5, qword ptr [{t} + 128]",
            "vpinsrq xmm5, xmm5, qword ptr [{t} + 56], 1",
            "vmovq xmm7, qword ptr [{t} + 184]",
            "vpinsrq xmm7, xmm7, qword ptr [{t} + 112], 1",
            "vinserti128 ymm5, ymm5, xmm7, 1",
            "vmovq xmm6, qword ptr [{t} + 168]",
            "vpinsrq xmm6, xmm6, qword ptr [{t} + 136], 1",
            "vmovq xmm7, qword ptr [{t} + 104]",
            "vpinsrq xmm7, xmm7, qword ptr [{t} + 72], 1",
            "vinserti128 ymm6, ymm6, xmm7, 1",
            "jmp 9f",
            "7:",
            "xor {o:e}, {o:e}",
            "vpxor ymm1, ymm1, ymm1",
            "vpxor ymm2, ymm2, ymm2",
            "vpxor ymm3, ymm3, ymm3",
            "vpxor ymm4, ymm4, ymm4",
            "vpxor ymm5, ymm5, ymm5",
            "vpxor ymm6, ymm6, ymm6",
            "9:",
            // The first block is copied by a pass that skips the rounds, marked by the end of RC.
            "cmp {input}, {limit}",
            "jne 3f",
            "test {last}, {last}",
            "jz 6f",
            "mov {input}, {last}",
            "lea {limit}, [{last} + {rate}]",
            "xor {last:e}, {last:e}",
            "3:",
            "add {rc}, 192",
            "jmp 8f",
            // Absorb a block: lanes 0 to 4 from the block, the others from their copy.
            "5:",
            "xor {o}, qword ptr [{input}]",
            "vpxor ymm1, ymm1, ymmword ptr [{input} + 8]",
            "vpxor ymm2, ymm2, ymmword ptr [{mem} + 96]",
            "vpxor ymm3, ymm3, ymmword ptr [{mem} + 128]",
            "vpxor ymm4, ymm4, ymmword ptr [{mem} + 160]",
            "vpxor ymm5, ymm5, ymmword ptr [{mem} + 192]",
            "vpxor ymm6, ymm6, ymmword ptr [{mem} + 224]",
            "add {input}, {rate}",
            "6:",
            "mov qword ptr [{mem} + 64], {o}",
            // Copy lanes 5 and up of the block after this one, if any, to where ymm2 to ymm6 want
            // them. A permutation later the stores have long retired, so the 32-byte loads above
            // do not wait for them. Lanes at or above the rate stay zero.
            "cmp {input}, {limit}",
            "jne 8f",
            "test {last}, {last}",
            "jz 2f",
            "mov {input}, {last}",
            "lea {limit}, [{last} + {rate}]",
            "xor {last:e}, {last:e}",
            "8:",
            "mov {t}, qword ptr [{input} + 40]",
            "mov qword ptr [{mem} + 96], {t}",
            "mov {t}, qword ptr [{input} + 48]",
            "mov qword ptr [{mem} + 128], {t}",
            "mov {t}, qword ptr [{input} + 56]",
            "mov qword ptr [{mem} + 200], {t}",
            "mov {t}, qword ptr [{input} + 64]",
            "mov qword ptr [{mem} + 176], {t}",
            "cmp {rate}, 72",
            "je 2f",
            "mov {t}, qword ptr [{input} + 72]",
            "mov qword ptr [{mem} + 248], {t}",
            "mov {t}, qword ptr [{input} + 80]",
            "mov qword ptr [{mem} + 104], {t}",
            "mov {t}, qword ptr [{input} + 88]",
            "mov qword ptr [{mem} + 160], {t}",
            "mov {t}, qword ptr [{input} + 96]",
            "mov qword ptr [{mem} + 136], {t}",
            "mov {t}, qword ptr [{input} + 104]",
            "mov qword ptr [{mem} + 240], {t}",
            "mov {t}, qword ptr [{input} + 112]",
            "mov qword ptr [{mem} + 216], {t}",
            "mov {t}, qword ptr [{input} + 120]",
            "mov qword ptr [{mem} + 112], {t}",
            "mov {t}, qword ptr [{input} + 128]",
            "mov qword ptr [{mem} + 192], {t}",
            "cmp {rate}, 136",
            "je 2f",
            "mov {t}, qword ptr [{input} + 136]",
            "mov qword ptr [{mem} + 232], {t}",
            "mov {t}, qword ptr [{input} + 144]",
            "mov qword ptr [{mem} + 144], {t}",
            "mov {t}, qword ptr [{input} + 152]",
            "mov qword ptr [{mem} + 184], {t}",
            "mov {t}, qword ptr [{input} + 160]",
            "mov qword ptr [{mem} + 120], {t}",
            "2:",
            "cmp {rc}, {end}",
            "je 12f",
            ".p2align 5",
            "4:",
            // Two rounds per pass.
            "vpxor ymm0, ymm4, ymm5",
            "vpermilpd ymm7, ymm2, 5",
            "vpbroadcastq ymm8, qword ptr [{mem} + 64]",
            "vpxor ymm9, ymm1, ymm3",
            "vpxor ymm7, ymm2, ymm7",
            "vpxor ymm9, ymm9, ymm6",
            "vpermq ymm10, ymm7, 78",
            "vpxor ymm0, ymm9, ymm0",
            "vpaddq ymm9, ymm0, ymm0",
            "vpsrlq ymm11, ymm0, 63",
            "vpxor ymm7, ymm7, ymm10",
            "vpermq ymm0, ymm0, 147",
            "vpor ymm9, ymm9, ymm11",
            "vpxor ymm7, ymm7, ymm8",
            "vpermq ymm8, ymm9, 249",
            "vpsrlq ymm10, ymm7, 63",
            "vpaddq ymm11, ymm7, ymm7",
            "vpor ymm10, ymm11, ymm10",
            "vpblendd ymm7, ymm0, ymm7, 3",
            "vpblendd ymm8, ymm8, ymm10, 192",
            "vpxor ymm7, ymm7, ymm8",
            "vpxor ymm0, ymm0, ymm9",
            "vpermq ymm0, ymm0, 0",
            "vpxor ymm3, ymm3, ymm7",
            "vpsllvq ymm8, ymm3, ymmword ptr [{tab} + 0]",
            "vpsrlvq ymm3, ymm3, ymmword ptr [{tab} + 32]",
            "vmovdqa ymmword ptr [{mem} + 0], ymm0",
            "vpor ymm3, ymm8, ymm3",
            "xor {o}, qword ptr [{mem} + 0]",
            "vpxor ymm0, ymm2, ymm0",
            "vpxor ymm2, ymm4, ymm7",
            "vpxor ymm4, ymm6, ymm7",
            "vmovdqa ymmword ptr [{mem} + 32], ymm3",
            "vpsrlvq ymm6, ymm0, ymmword ptr [{tab} + 352]",
            "vpsllvq ymm0, ymm0, ymmword ptr [{tab} + 320]",
            "vpsrlvq ymm8, ymm2, ymmword ptr [{tab} + 96]",
            "vpsllvq ymm2, ymm2, ymmword ptr [{tab} + 64]",
            "vpsllvq ymm9, ymm4, ymmword ptr [{tab} + 192]",
            "vpsrlvq ymm4, ymm4, ymmword ptr [{tab} + 224]",
            "mov {t}, qword ptr [{mem} + 32]",
            "vpxor ymm1, ymm1, ymm7",
            "vpor ymm0, ymm0, ymm6",
            "vpor ymm2, ymm2, ymm8",
            "vpor ymm4, ymm9, ymm4",
            "vpxor ymm5, ymm5, ymm7",
            "vpsllvq ymm6, ymm1, ymmword ptr [{tab} + 256]",
            "vpsrlvq ymm1, ymm1, ymmword ptr [{tab} + 288]",
            "vpermq ymm0, ymm0, 141",
            "vpermq ymm7, ymm2, 141",
            "vpermq ymm8, ymm4, 27",
            "vpermq ymm4, ymm3, 46",
            "vpor ymm1, ymm6, ymm1",
            "vpsllvq ymm2, ymm5, ymmword ptr [{tab} + 128]",
            "vpsrlvq ymm5, ymm5, ymmword ptr [{tab} + 160]",
            "vpor ymm5, ymm2, ymm5",
            "vpermq ymm1, ymm1, 114",
            "mov qword ptr [{mem} + 72], {o}",
            "andn {t}, {t}, qword ptr [{mem} + 40]",
            "vpblendd ymm2, ymm8, ymm7, 204",
            "vpblendd ymm6, ymm0, ymm5, 204",
            "vpblendd ymm9, ymm5, ymm0, 204",
            "vpblendd ymm10, ymm7, ymm8, 204",
            "vpbroadcastq ymm11, qword ptr [{mem} + 72]",
            "vpblendd ymm12, ymm9, ymm2, 60",
            "vpblendd ymm2, ymm2, ymm6, 60",
            "vpblendd ymm6, ymm6, ymm10, 60",
            "vpblendd ymm9, ymm10, ymm9, 60",
            "vpermq ymm10, ymm3, 249",
            "vpandn ymm13, ymm2, ymm6",
            "vpandn ymm6, ymm6, ymm12",
            "vpandn ymm12, ymm12, ymm9",
            "vpandn ymm14, ymm1, ymm2",
            "vpblendd ymm10, ymm10, ymm11, 192",
            "vpxor ymm2, ymm1, ymm13",
            "vpblendd ymm11, ymm4, ymm11, 48",
            "vpandn ymm1, ymm9, ymm1",
            "vpblendd ymm4, ymm12, ymm6, 60",
            "vpblendd ymm9, ymm1, ymm14, 60",
            "vpblendd ymm12, ymm14, ymm12, 60",
            "vpblendd ymm13, ymm4, ymm9, 204",
            "vpblendd ymm4, ymm9, ymm4, 204",
            "vpblendd ymm1, ymm6, ymm1, 60",
            "vpblendd ymm6, ymm12, ymm1, 204",
            "vpxor ymm0, ymm0, ymm13",
            "vpxor ymm4, ymm5, ymm4",
            "vpxor ymm6, ymm7, ymm6",
            "xor {o}, {t}",
            "vpermq ymm5, ymm0, 114",
            "vpermq ymm4, ymm4, 141",
            "vpermq ymm6, ymm6, 27",
            "vpandn ymm0, ymm10, ymm11",
            "xor {o}, qword ptr [{rc}]",
            "vpblendd ymm7, ymm1, ymm12, 204",
            "vpxor ymm1, ymm3, ymm0",
            "mov qword ptr [{mem} + 64], {o}",
            "vpxor ymm3, ymm8, ymm7",
            "vpxor ymm0, ymm4, ymm5",
            "vpermilpd ymm7, ymm2, 5",
            "vpbroadcastq ymm8, qword ptr [{mem} + 64]",
            "vpxor ymm9, ymm1, ymm3",
            "vpxor ymm7, ymm2, ymm7",
            "vpxor ymm9, ymm9, ymm6",
            "vpermq ymm10, ymm7, 78",
            "vpxor ymm0, ymm9, ymm0",
            "vpaddq ymm9, ymm0, ymm0",
            "vpsrlq ymm11, ymm0, 63",
            "vpxor ymm7, ymm7, ymm10",
            "vpermq ymm0, ymm0, 147",
            "vpor ymm9, ymm9, ymm11",
            "vpxor ymm7, ymm7, ymm8",
            "vpermq ymm8, ymm9, 249",
            "vpsrlq ymm10, ymm7, 63",
            "vpaddq ymm11, ymm7, ymm7",
            "vpor ymm10, ymm11, ymm10",
            "vpblendd ymm7, ymm0, ymm7, 3",
            "vpblendd ymm8, ymm8, ymm10, 192",
            "vpxor ymm7, ymm7, ymm8",
            "vpxor ymm0, ymm0, ymm9",
            "vpermq ymm0, ymm0, 0",
            "vpxor ymm3, ymm3, ymm7",
            "vpsllvq ymm8, ymm3, ymmword ptr [{tab} + 0]",
            "vpsrlvq ymm3, ymm3, ymmword ptr [{tab} + 32]",
            "vmovdqa ymmword ptr [{mem} + 0], ymm0",
            "vpor ymm3, ymm8, ymm3",
            "xor {o}, qword ptr [{mem} + 0]",
            "vpxor ymm0, ymm2, ymm0",
            "vpxor ymm2, ymm4, ymm7",
            "vpxor ymm4, ymm6, ymm7",
            "vmovdqa ymmword ptr [{mem} + 32], ymm3",
            "vpsrlvq ymm6, ymm0, ymmword ptr [{tab} + 352]",
            "vpsllvq ymm0, ymm0, ymmword ptr [{tab} + 320]",
            "vpsrlvq ymm8, ymm2, ymmword ptr [{tab} + 96]",
            "vpsllvq ymm2, ymm2, ymmword ptr [{tab} + 64]",
            "vpsllvq ymm9, ymm4, ymmword ptr [{tab} + 192]",
            "vpsrlvq ymm4, ymm4, ymmword ptr [{tab} + 224]",
            "mov {t}, qword ptr [{mem} + 32]",
            "vpxor ymm1, ymm1, ymm7",
            "vpor ymm0, ymm0, ymm6",
            "vpor ymm2, ymm2, ymm8",
            "vpor ymm4, ymm9, ymm4",
            "vpxor ymm5, ymm5, ymm7",
            "vpsllvq ymm6, ymm1, ymmword ptr [{tab} + 256]",
            "vpsrlvq ymm1, ymm1, ymmword ptr [{tab} + 288]",
            "vpermq ymm0, ymm0, 141",
            "vpermq ymm7, ymm2, 141",
            "vpermq ymm8, ymm4, 27",
            "vpermq ymm4, ymm3, 46",
            "vpor ymm1, ymm6, ymm1",
            "vpsllvq ymm2, ymm5, ymmword ptr [{tab} + 128]",
            "vpsrlvq ymm5, ymm5, ymmword ptr [{tab} + 160]",
            "vpor ymm5, ymm2, ymm5",
            "vpermq ymm1, ymm1, 114",
            "mov qword ptr [{mem} + 72], {o}",
            "andn {t}, {t}, qword ptr [{mem} + 40]",
            "vpblendd ymm2, ymm8, ymm7, 204",
            "vpblendd ymm6, ymm0, ymm5, 204",
            "vpblendd ymm9, ymm5, ymm0, 204",
            "vpblendd ymm10, ymm7, ymm8, 204",
            "vpbroadcastq ymm11, qword ptr [{mem} + 72]",
            "vpblendd ymm12, ymm9, ymm2, 60",
            "vpblendd ymm2, ymm2, ymm6, 60",
            "vpblendd ymm6, ymm6, ymm10, 60",
            "vpblendd ymm9, ymm10, ymm9, 60",
            "vpermq ymm10, ymm3, 249",
            "vpandn ymm13, ymm2, ymm6",
            "vpandn ymm6, ymm6, ymm12",
            "vpandn ymm12, ymm12, ymm9",
            "vpandn ymm14, ymm1, ymm2",
            "vpblendd ymm10, ymm10, ymm11, 192",
            "vpxor ymm2, ymm1, ymm13",
            "vpblendd ymm11, ymm4, ymm11, 48",
            "vpandn ymm1, ymm9, ymm1",
            "vpblendd ymm4, ymm12, ymm6, 60",
            "vpblendd ymm9, ymm1, ymm14, 60",
            "vpblendd ymm12, ymm14, ymm12, 60",
            "vpblendd ymm13, ymm4, ymm9, 204",
            "vpblendd ymm4, ymm9, ymm4, 204",
            "vpblendd ymm1, ymm6, ymm1, 60",
            "vpblendd ymm6, ymm12, ymm1, 204",
            "vpxor ymm0, ymm0, ymm13",
            "vpxor ymm4, ymm5, ymm4",
            "vpxor ymm6, ymm7, ymm6",
            "xor {o}, {t}",
            "vpermq ymm5, ymm0, 114",
            "vpermq ymm4, ymm4, 141",
            "vpermq ymm6, ymm6, 27",
            "vpandn ymm0, ymm10, ymm11",
            "xor {o}, qword ptr [{rc} + 8]",
            "vpblendd ymm7, ymm1, ymm12, 204",
            "vpxor ymm1, ymm3, ymm0",
            "mov qword ptr [{mem} + 64], {o}",
            "vpxor ymm3, ymm8, ymm7",
            "add {rc}, 16",
            "cmp {rc}, {end}",
            "jne 4b",
            "12:",
            "sub {rc}, 192",
            // A block is waiting unless the input is used up.
            "cmp {input}, {limit}",
            "jne 5b",
            "test {state}, {state}",
            "jz 20f",
            "mov qword ptr [{state} + 0], {o}",
            "vmovq qword ptr [{state} + 8], xmm1",
            "vpextrq qword ptr [{state} + 16], xmm1, 1",
            "vextracti128 xmm7, ymm1, 1",
            "vmovq qword ptr [{state} + 24], xmm7",
            "vpextrq qword ptr [{state} + 32], xmm7, 1",
            "vmovq qword ptr [{state} + 40], xmm2",
            "vmovq qword ptr [{state} + 48], xmm3",
            "vpextrq qword ptr [{state} + 56], xmm5, 1",
            "vextracti128 xmm7, ymm4, 1",
            "vmovq qword ptr [{state} + 64], xmm7",
            "vextracti128 xmm7, ymm6, 1",
            "vpextrq qword ptr [{state} + 72], xmm7, 1",
            "vpextrq qword ptr [{state} + 80], xmm2, 1",
            "vmovq qword ptr [{state} + 88], xmm4",
            "vpextrq qword ptr [{state} + 96], xmm3, 1",
            "vextracti128 xmm7, ymm6, 1",
            "vmovq qword ptr [{state} + 104], xmm7",
            "vextracti128 xmm7, ymm5, 1",
            "vpextrq qword ptr [{state} + 112], xmm7, 1",
            "vextracti128 xmm7, ymm2, 1",
            "vmovq qword ptr [{state} + 120], xmm7",
            "vmovq qword ptr [{state} + 128], xmm5",
            "vpextrq qword ptr [{state} + 136], xmm6, 1",
            "vextracti128 xmm7, ymm3, 1",
            "vmovq qword ptr [{state} + 144], xmm7",
            "vextracti128 xmm7, ymm4, 1",
            "vpextrq qword ptr [{state} + 152], xmm7, 1",
            "vextracti128 xmm7, ymm2, 1",
            "vpextrq qword ptr [{state} + 160], xmm7, 1",
            "vmovq qword ptr [{state} + 168], xmm6",
            "vpextrq qword ptr [{state} + 176], xmm4, 1",
            "vextracti128 xmm7, ymm5, 1",
            "vmovq qword ptr [{state} + 184], xmm7",
            "vextracti128 xmm7, ymm3, 1",
            "vpextrq qword ptr [{state} + 192], xmm7, 1",
            "jmp 30f",
            "20:",
            "mov qword ptr [{out} + 0], {o}",
            "vmovq qword ptr [{out} + 8], xmm1",
            "vpextrq qword ptr [{out} + 16], xmm1, 1",
            "vextracti128 xmm7, ymm1, 1",
            "vmovq qword ptr [{out} + 24], xmm7",
            "cmp {outlen}, 32",
            "je 30f",
            "vpextrq qword ptr [{out} + 32], xmm7, 1",
            "vmovq qword ptr [{out} + 40], xmm2",
            "vmovq qword ptr [{out} + 48], xmm3",
            "vpextrq qword ptr [{out} + 56], xmm5, 1",
            "30:",
            "vzeroupper",
            state = in(reg) state,
            input = inout(reg) blocks.as_ptr() => _,
            limit = inout(reg) blocks.as_ptr().add(blocks.len()) => _,
            rate = in(reg) rate,
            last = inout(reg) last => _,
            out = in(reg) out,
            outlen = in(reg) outlen,
            rc = inout(reg) RC.as_ptr() => _,
            end = in(reg) RC.as_ptr().add(RC.len()),
            tab = in(reg) TABLES.0.as_ptr(),
            mem = in(reg) scratch.0.as_mut_ptr(),
            o = out(reg) _,
            t = out(reg) _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack)
        );
    }
}
