//! SHA-512 for x86-64 with AVX2 and BMI2.
//!
//! Two blocks share one message schedule: each 128-bit lane of a vector holds two
//! words of one block. The schedule is extended while the first block's rounds run.
//! The second block's rounds read the stored `W + K` words. AMD family 1Ah runs four
//! blocks per AVX-512 schedule instead (`quad`).
//!
//! The order of instructions inside a round is measured, not derived. Reordering needs
//! a new measurement.

use super::BLOCK;
use crate::consts::K512;
use core::mem::MaybeUninit;

mod quad;

#[inline]
pub(super) fn detected() -> bool {
    if cfg!(all(target_feature = "avx2", target_feature = "bmi2")) {
        return true;
    }
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(feature = "std"))]
    false
}

// The assembly addresses these fields RIP-relative, at offsets 0, 1280 and 1312, so
// TABLES must lie within 2 GiB of the code, as OpenSSL's tables must.
#[repr(C, align(64))]
struct Tables {
    // Each pair of round constants appears once per lane.
    k: [u64; 160],
    // Rotate each word right by eight bits.
    rotate8: [u8; 32],
    big_endian: [u8; 32],
}

// Rust 1.79 lets a static initializer read K512, but not a const fn.
static TABLES: Tables = {
    let mut k = [0; 160];
    let mut i = 0;
    while i < 160 {
        k[i] = K512.0[i / 4 * 2 + i % 2];
        i += 1;
    }
    let mut rotate8 = [0; 32];
    let mut big_endian = [0; 32];
    let mut i = 0;
    while i < 32 {
        rotate8[i] = (i / 8 * 8 + (i + 1) % 8) as u8;
        big_endian[i] = (i / 8 * 8 + 7 - i % 8) as u8;
        i += 1;
    }
    Tables {
        k,
        rotate8,
        big_endian,
    }
};

/// # Safety
/// The CPU must support AVX2 and BMI2. `data` holds whole blocks.
#[target_feature(enable = "avx,avx2,bmi2")]
pub(super) unsafe fn compress(h: &mut [u64; 8], data: &[u8]) {
    // SAFETY: the caller established the features.
    unsafe { blocks(h, data, &[]) }
}

/// One-shot digest from the initial value `h`. Whole pairs of blocks are read in place;
/// the rest is padded in a buffer and follows in the same call, so a leftover block
/// shares a schedule with the padding.
///
/// # Safety
/// The CPU must support AVX2 and BMI2.
#[target_feature(enable = "avx,avx2,bmi2")]
pub(super) unsafe fn digest(mut h: [u64; 8], data: &[u8]) -> [u64; 8] {
    if data.len() < BLOCK - 16 && quad::detected() {
        // SAFETY: the caller established AVX2 and BMI2, detection the rest.
        unsafe { quad::short(&mut h, data) };
        return h;
    }
    let mut tail = [0; 3 * BLOCK];
    let (pairs, end) = pad(data, &mut tail);
    // SAFETY: the caller established the features.
    unsafe { blocks(&mut h, pairs, &tail[..end]) };
    h
}

/// Split off the whole pairs of blocks of `data` and pad the rest into the zeroed
/// `tail`, returning the pairs and the padded length.
#[inline(always)]
fn pad<'a>(data: &'a [u8], tail: &mut [u8; 3 * BLOCK]) -> (&'a [u8], usize) {
    let (pairs, rest) = data.split_at(data.len() / (2 * BLOCK) * (2 * BLOCK));
    let end = (rest.len() + 17).div_ceil(BLOCK) * BLOCK;
    // Every 16 bytes the kernel loads come from one store, so the loads are forwarded
    // from the stores instead of waiting until the pieces of the padding reach the cache.
    // A copy of a multiple of 16 bytes stores at multiples of 16.
    let whole = rest.len() / 16 * 16;
    tail[..whole].copy_from_slice(&rest[..whole]);
    let t = tail.as_mut_ptr();
    let last = &rest[whole..];
    let n = last.len();
    // The final partial piece, from reads that stay inside `data`.
    let bytes = if n == 0 {
        0
    } else if data.len() >= 16 {
        u128::from_le_bytes(data[data.len() - 16..].try_into().unwrap()) >> (8 * (16 - n))
    } else if n >= 8 {
        let lo = u64::from_le_bytes(last[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(last[n - 8..].try_into().unwrap());
        u128::from(lo) | u128::from(hi) << (8 * (n - 8))
    } else if n >= 4 {
        let lo = u32::from_le_bytes(last[..4].try_into().unwrap());
        let hi = u32::from_le_bytes(last[n - 4..].try_into().unwrap());
        u128::from(lo) | u128::from(hi) << (8 * (n - 4))
    } else {
        u128::from(last[0])
            | u128::from(last[n / 2]) << (8 * (n / 2))
            | u128::from(last[n - 1]) << (8 * (n - 1))
    };
    let piece = bytes | 0x80 << (8 * n);
    let bits = (data.len() as u128).wrapping_mul(8);
    // SAFETY: both pieces end at or before `end`; the padding needs at least 17 bytes,
    // so they do not overlap.
    unsafe {
        put16(t.add(whole), piece as u64, (piece >> 64) as u64);
        put16(
            t.add(end - 16),
            ((bits >> 64) as u64).swap_bytes(),
            (bits as u64).swap_bytes(),
        );
    }
    (pairs, end)
}

/// Write two little-endian words with one 16-byte store.
///
/// # Safety
/// `dst` addresses 16 writable bytes.
#[inline(always)]
unsafe fn put16(dst: *mut u8, lo: u64, hi: u64) {
    use core::arch::x86_64::{_mm_set_epi64x, _mm_storeu_si128};
    // SAFETY: the caller guarantees the range; unaligned stores are allowed.
    unsafe { _mm_storeu_si128(dst.cast(), _mm_set_epi64x(hi as i64, lo as i64)) }
}

/// Compress `first` and then `second` as one sequence of blocks.
///
/// # Safety
/// The CPU must support AVX2 and BMI2. Both spans hold whole blocks.
#[inline]
#[target_feature(enable = "avx,avx2,bmi2")]
unsafe fn blocks(state: &mut [u64; 8], first: &[u8], second: &[u8]) {
    debug_assert!(first.len() % BLOCK == 0 && second.len() % BLOCK == 0);
    // SAFETY: the caller's guarantees are passed on unchanged; detection adds AVX-512.
    unsafe {
        if quad::detected() {
            quad::blocks(state, first, second);
        } else {
            pair(state, first, second);
        }
    }
}

// 40 rows of W + K, block A in the low half of each row, then the state pointer, data
// pointer, blocks left and the second span.
#[repr(C, align(64))]
struct Frame([MaybeUninit<u64>; 165]);

/// # Safety
/// As for `blocks`.
#[inline(never)]
#[target_feature(enable = "avx,avx2,bmi2")]
unsafe fn pair(state: &mut [u64; 8], first: &[u8], second: &[u8]) {
    let mut frame = Frame([MaybeUninit::uninit(); 165]);
    // SAFETY: the assembly reads the counted blocks and TABLES and writes the state and
    // the frame. Between blocks rsi points at the block count, with the other fields
    // beside it. The pointers are widened because x32 passes them in 32 bits.
    unsafe {
        core::arch::asm!(
            ".macro cx_round a,b,c,d,e,f,g,h,x,y,off",
            r"    add \h, [rsi + \off]",
            r"    mov \y, \f",
            r"    lea \a, [\a + r12]",
            r"    xor \y, \g",
            r"    and \y, \e",
            r"    xor \y, \g",
            r"    lea \h, [\h + \y]",
            r"    rorx \y, \e, 14",
            r"    rorx r13, \e, 18",
            r"    xor \y, r13",
            r"    rorx r13, \e, 41",
            r"    xor \y, r13",
            r"    lea \h, [\h + \y]",
            r"    add \d, \h",
            r"    mov \y, \a",
            r"    xor \y, \b",
            r"    and \x, \y",
            r"    xor \x, \b",
            r"    rorx r12, \a, 28",
            r"    rorx r13, \a, 34",
            r"    lea \h, [\h + \x]",
            "    xor r12, r13",
            r"    rorx r13, \a, 39",
            "    xor r12, r13",
            ".endm",
            ".macro cx_quad a,b,c,d,e,f,g,h,x0,x1,x2,x3,x4,x5,x6,x7,row",
            r"    add \h, [rsi + \row]",
            r"    add \a, r12",
            r"    mov r15, \f",
            r"    xor r15, \g",
            r"    and r15, \e",
            r"    xor r15, \g",
            r"    vpalignr ymm8, \x1, \x0, 8",
            r"    vpalignr ymm9, \x5, \x4, 8",
            r"    rorx r12, \a, 28",
            r"    lea \h, [\h + r15]",
            r"    rorx r15, \e, 14",
            r"    rorx r13, \e, 18",
            r"    vpaddq \x0, \x0, ymm9",
            "    xor r15, r13",
            r"    rorx r13, \e, 41",
            "    vpsrlq ymm9, ymm8, 1",
            "    xor r15, r13",
            r"    lea \h, [\h + r15]",
            "    vpsllq ymm10, ymm8, 63",
            r"    mov r15, \a",
            r"    add \d, \h",
            "    vpxor ymm9, ymm9, ymm10",
            r"    xor r15, \b",
            "    and r14, r15",
            r"    rorx r13, \a, 34",
            "    vpsrlq ymm10, ymm8, 7",
            "    vpxor ymm9, ymm9, ymm10",
            "    vpshufb ymm10, ymm8, ymm12",
            "    vpxor ymm9, ymm9, ymm10",
            r"    vpaddq \x0, \x0, ymm9",
            r"    xor r14, \b",
            "    xor r12, r13",
            r"    rorx r13, \a, 39",
            r"    vpsrlq ymm9, \x7, 6",
            r"    vpsrlq ymm10, \x7, 19",
            "    vpxor ymm9, ymm9, ymm10",
            r"    vpsllq ymm10, \x7, 45",
            "    xor r12, r13",
            r"    lea \h, [\h + r14]",
            r"    add \g, [rsi + \row + 8]",
            r"    add \h, r12",
            "    vpxor ymm9, ymm9, ymm10",
            r"    mov r14, \e",
            r"    xor r14, \f",
            r"    and r14, \d",
            r"    xor r14, \f",
            r"    rorx r12, \h, 28",
            r"    vpsrlq ymm10, \x7, 61",
            r"    lea \g, [\g + r14]",
            "    vpxor ymm9, ymm9, ymm10",
            r"    rorx r14, \d, 14",
            r"    rorx r13, \d, 18",
            "    xor r14, r13",
            r"    rorx r13, \d, 41",
            r"    vpsllq ymm10, \x7, 3",
            "    xor r14, r13",
            r"    lea \g, [\g + r14]",
            "    vpxor ymm9, ymm9, ymm10",
            r"    mov r14, \h",
            r"    add \c, \g",
            r"    vpaddq \x0, \x0, ymm9",
            r"    xor r14, \a",
            "    and r15, r14",
            r"    vpaddq ymm9, \x0, [rdi + \row]",
            r"    rorx r13, \h, 34",
            r"    xor r15, \a",
            r"    vmovdqa [rsi + \row + 256], ymm9",
            "    xor r12, r13",
            r"    rorx r13, \h, 39",
            r"    vpalignr ymm11, \x2, \x1, 8",
            "    xor r12, r13",
            r"    lea \g, [\g + r15]",
            r"    add \f, [rsi + \row + 32]",
            r"    add \g, r12",
            r"    mov r15, \d",
            r"    xor r15, \e",
            r"    and r15, \c",
            r"    xor r15, \e",
            r"    vpalignr ymm13, \x6, \x5, 8",
            r"    vpaddq \x1, \x1, ymm13",
            "    vpsrlq ymm13, ymm11, 1",
            r"    rorx r12, \g, 28",
            r"    lea \f, [\f + r15]",
            r"    rorx r15, \c, 14",
            r"    rorx r13, \c, 18",
            "    vpsllq ymm14, ymm11, 63",
            "    vpxor ymm13, ymm13, ymm14",
            "    xor r15, r13",
            r"    rorx r13, \c, 41",
            "    xor r15, r13",
            r"    lea \f, [\f + r15]",
            r"    mov r15, \g",
            r"    add \b, \f",
            r"    xor r15, \h",
            "    and r14, r15",
            r"    rorx r13, \g, 34",
            r"    xor r14, \h",
            "    xor r12, r13",
            r"    rorx r13, \g, 39",
            "    xor r12, r13",
            "    vpsrlq ymm14, ymm11, 7",
            r"    lea \f, [\f + r14]",
            r"    add \e, [rsi + \row + 40]",
            "    vpxor ymm13, ymm13, ymm14",
            "    vpshufb ymm14, ymm11, ymm12",
            "    vpxor ymm13, ymm13, ymm14",
            r"    add \f, r12",
            r"    mov r14, \c",
            r"    vpaddq \x1, \x1, ymm13",
            r"    vpsrlq ymm13, \x0, 6",
            r"    vpsrlq ymm14, \x0, 19",
            "    vpxor ymm13, ymm13, ymm14",
            r"    xor r14, \d",
            r"    and r14, \b",
            r"    vpsllq ymm14, \x0, 45",
            "    vpxor ymm13, ymm13, ymm14",
            r"    xor r14, \d",
            r"    rorx r12, \f, 28",
            r"    lea \e, [\e + r14]",
            r"    vpsrlq ymm14, \x0, 61",
            "    vpxor ymm13, ymm13, ymm14",
            r"    rorx r14, \b, 14",
            r"    rorx r13, \b, 18",
            "    xor r14, r13",
            r"    rorx r13, \b, 41",
            r"    vpsllq ymm14, \x0, 3",
            "    vpxor ymm13, ymm13, ymm14",
            r"    vpaddq \x1, \x1, ymm13",
            r"    vpaddq ymm13, \x1, [rdi + \row + 32]",
            r"    vmovdqa [rsi + \row + 288], ymm13",
            "    xor r14, r13",
            r"    lea \e, [\e + r14]",
            r"    mov r14, \f",
            r"    add \a, \e",
            r"    xor r14, \g",
            "    and r15, r14",
            r"    rorx r13, \f, 34",
            r"    xor r15, \g",
            "    xor r12, r13",
            r"    rorx r13, \f, 39",
            "    xor r12, r13",
            r"    lea \e, [\e + r15]",
            ".endm",
            "mov [r9 + 1280], rdi",
            "mov [r9 + 1288], rsi",
            "mov [r9 + 1296], rdx",
            "mov [r9 + 1304], rcx",
            "mov [r9 + 1312], r8",
            "lea rsi, [r9 + 1296]",
            "vmovdqa ymm12, [rip + {tables} + 1280]",
            "vmovdqa ymm15, [rip + {tables} + 1312]",
            "mov rax, [rdi + 0]",
            "mov {s1}, [rdi + 8]",
            "mov rcx, [rdi + 16]",
            "mov rdx, [rdi + 24]",
            "mov r8, [rdi + 32]",
            "mov r9, [rdi + 40]",
            "mov r10, [rdi + 48]",
            "mov r11, [rdi + 56]",
            "cmp qword ptr [rsi], 0",
            "je 29f",
            // Next pair: load both blocks (a lone last block twice) and store W + K rows 0 to 7.
            ".p2align 5",
            "20:",
            "mov r12, [rsi - 8]",
            "lea r13, [r12 + 128]",
            "cmp qword ptr [rsi], 1",
            "cmove r13, r12",
            "lea r14, [r12 + 256]",
            "mov [rsi - 8], r14",
            "lea rdi, [rip + {tables}]",
            "vmovdqu xmm0, [r12 + 0]",
            "vinserti128 ymm0, ymm0, [r13 + 0], 1",
            "vpshufb ymm0, ymm0, ymm15",
            "vmovdqu xmm1, [r12 + 16]",
            "vinserti128 ymm1, ymm1, [r13 + 16], 1",
            "vpshufb ymm1, ymm1, ymm15",
            "vmovdqu xmm2, [r12 + 32]",
            "vinserti128 ymm2, ymm2, [r13 + 32], 1",
            "vpshufb ymm2, ymm2, ymm15",
            "vmovdqu xmm3, [r12 + 48]",
            "vinserti128 ymm3, ymm3, [r13 + 48], 1",
            "vpshufb ymm3, ymm3, ymm15",
            "vmovdqu xmm4, [r12 + 64]",
            "vinserti128 ymm4, ymm4, [r13 + 64], 1",
            "vpshufb ymm4, ymm4, ymm15",
            "vmovdqu xmm5, [r12 + 80]",
            "vinserti128 ymm5, ymm5, [r13 + 80], 1",
            "vpshufb ymm5, ymm5, ymm15",
            "vmovdqu xmm6, [r12 + 96]",
            "vinserti128 ymm6, ymm6, [r13 + 96], 1",
            "vpshufb ymm6, ymm6, ymm15",
            "vmovdqu xmm7, [r12 + 112]",
            "vinserti128 ymm7, ymm7, [r13 + 112], 1",
            "vpshufb ymm7, ymm7, ymm15",
            "vpaddq ymm8, ymm0, [rdi + 0]",
            "vmovdqa [rsi - 1296], ymm8",
            "vpaddq ymm8, ymm1, [rdi + 32]",
            "vmovdqa [rsi - 1264], ymm8",
            "vpaddq ymm8, ymm2, [rdi + 64]",
            "vmovdqa [rsi - 1232], ymm8",
            "vpaddq ymm8, ymm3, [rdi + 96]",
            "vmovdqa [rsi - 1200], ymm8",
            "vpaddq ymm8, ymm4, [rdi + 128]",
            "vmovdqa [rsi - 1168], ymm8",
            "vpaddq ymm8, ymm5, [rdi + 160]",
            "vmovdqa [rsi - 1136], ymm8",
            "vpaddq ymm8, ymm6, [rdi + 192]",
            "vmovdqa [rsi - 1104], ymm8",
            "vpaddq ymm8, ymm7, [rdi + 224]",
            "vmovdqa [rsi - 1072], ymm8",
            "add rdi, 256",
            "sub rsi, 1296",
            "xor r12, r12",
            "mov r14, {s1}",
            "xor r14, rcx",
            // Rounds 0 to 63 of block A. The loop ends when rdi has passed the last scheduled K row.
            ".p2align 5",
            "21:",
            "cx_quad rax,{s1},rcx,rdx,r8,r9,r10,r11,ymm0,ymm1,ymm2,ymm3,ymm4,ymm5,ymm6,ymm7,0",
            "cx_quad r8,r9,r10,r11,rax,{s1},rcx,rdx,ymm2,ymm3,ymm4,ymm5,ymm6,ymm7,ymm0,ymm1,64",
            "cx_quad rax,{s1},rcx,rdx,r8,r9,r10,r11,ymm4,ymm5,ymm6,ymm7,ymm0,ymm1,ymm2,ymm3,128",
            "cx_quad r8,r9,r10,r11,rax,{s1},rcx,rdx,ymm6,ymm7,ymm0,ymm1,ymm2,ymm3,ymm4,ymm5,192",
            "nop",
            "lea r13, [rip + {tables} + 1280]",
            "add rsi, 256",
            "add rdi, 256",
            "cmp rdi, r13",
            "jne 21b",
            "lea rdi, [rsi + 256]",
            // Rounds 64 to 79 of block A, then its feed-forward.
            ".p2align 5",
            "22:",
            "cx_round rax,{s1},rcx,rdx,r8,r9,r10,r11,r14,r15,0",
            "cx_round r11,rax,{s1},rcx,rdx,r8,r9,r10,r15,r14,8",
            "cx_round r10,r11,rax,{s1},rcx,rdx,r8,r9,r14,r15,32",
            "cx_round r9,r10,r11,rax,{s1},rcx,rdx,r8,r15,r14,40",
            "cx_round r8,r9,r10,r11,rax,{s1},rcx,rdx,r14,r15,64",
            "cx_round rdx,r8,r9,r10,r11,rax,{s1},rcx,r15,r14,72",
            "cx_round rcx,rdx,r8,r9,r10,r11,rax,{s1},r14,r15,96",
            "cx_round {s1},rcx,rdx,r8,r9,r10,r11,rax,r15,r14,104",
            "nop",
            "add rsi, 128",
            "cmp rsi, rdi",
            "jne 22b",
            "add rax, r12",
            "mov rdi, [rsi]",
            "add rax, [rdi + 0]",
            "mov [rdi + 0], rax",
            "add {s1}, [rdi + 8]",
            "mov [rdi + 8], {s1}",
            "add rcx, [rdi + 16]",
            "mov [rdi + 16], rcx",
            "add rdx, [rdi + 24]",
            "mov [rdi + 24], rdx",
            "add r8, [rdi + 32]",
            "mov [rdi + 32], r8",
            "add r9, [rdi + 40]",
            "mov [rdi + 40], r9",
            "add r10, [rdi + 48]",
            "mov [rdi + 48], r10",
            "add r11, [rdi + 56]",
            "mov [rdi + 56], r11",
            "add rsi, 16",
            "sub qword ptr [rsi], 1",
            "jz 29f",
            "mov rdi, rsi",
            "sub rsi, 1280",
            "xor r12, r12",
            "mov r14, {s1}",
            "xor r14, rcx",
            "nop",
            "nop",
            // All rounds of block B, read from the high half of each row.
            ".p2align 5",
            "23:",
            "cx_round rax,{s1},rcx,rdx,r8,r9,r10,r11,r14,r15,0",
            "cx_round r11,rax,{s1},rcx,rdx,r8,r9,r10,r15,r14,8",
            "cx_round r10,r11,rax,{s1},rcx,rdx,r8,r9,r14,r15,32",
            "cx_round r9,r10,r11,rax,{s1},rcx,rdx,r8,r15,r14,40",
            "cx_round r8,r9,r10,r11,rax,{s1},rcx,rdx,r14,r15,64",
            "cx_round rdx,r8,r9,r10,r11,rax,{s1},rcx,r15,r14,72",
            "cx_round rcx,rdx,r8,r9,r10,r11,rax,{s1},r14,r15,96",
            "cx_round {s1},rcx,rdx,r8,r9,r10,r11,rax,r15,r14,104",
            "nop",
            "add rsi, 128",
            "cmp rsi, rdi",
            "jne 23b",
            "add rax, r12",
            "mov rdi, [rsi - 16]",
            "add rax, [rdi + 0]",
            "mov [rdi + 0], rax",
            "add {s1}, [rdi + 8]",
            "mov [rdi + 8], {s1}",
            "add rcx, [rdi + 16]",
            "mov [rdi + 16], rcx",
            "add rdx, [rdi + 24]",
            "mov [rdi + 24], rdx",
            "add r8, [rdi + 32]",
            "mov [rdi + 32], r8",
            "add r9, [rdi + 40]",
            "mov [rdi + 40], r9",
            "add r10, [rdi + 48]",
            "mov [rdi + 48], r10",
            "add r11, [rdi + 56]",
            "mov [rdi + 56], r11",
            "sub qword ptr [rsi], 1",
            "jnz 20b",
            // Continue with the second span, if any.
            "29:",
            "mov r12, [rsi + 16]",
            "test r12, r12",
            "jz 30f",
            "mov [rsi], r12",
            "mov qword ptr [rsi + 16], 0",
            "mov r12, [rsi + 8]",
            "mov [rsi - 8], r12",
            "jmp 20b",
            "30:",
            "vzeroupper",
            ".purgem cx_round",
            ".purgem cx_quad",
            tables = sym TABLES,
            s1 = out(reg) _,
            inout("rdi") state.as_mut_ptr() as usize as u64 => _,
            inout("rsi") first.as_ptr() as usize as u64 => _,
            inout("rdx") (first.len() / BLOCK) as u64 => _,
            inout("rcx") second.as_ptr() as usize as u64 => _,
            inout("r8") (second.len() / BLOCK) as u64 => _,
            inout("r9") frame.0.as_mut_ptr() as usize as u64 => _,
            out("rax") _, out("r10") _, out("r11") _,
            out("r12") _, out("r13") _, out("r14") _, out("r15") _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _,
            out("ymm6") _, out("ymm7") _, out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::H512;

    type Kernel = unsafe fn(&mut [u64; 8], &[u8], &[u8]);

    fn message() -> [u8; 70 * BLOCK + 40] {
        core::array::from_fn(|i| (i * 43 + i / 17) as u8)
    }

    // Dispatch picks the four-block kernel on AMD family 1Ah with `std` only, but it runs
    // on any CPU with AVX-512F and BW.
    fn avx512() -> bool {
        #[cfg(feature = "std")]
        {
            std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
        }
        #[cfg(not(feature = "std"))]
        cfg!(all(target_feature = "avx512f", target_feature = "avx512bw"))
    }

    fn kernels() -> &'static [Kernel] {
        if avx512() {
            &[pair, quad::blocks]
        } else {
            &[pair]
        }
    }

    #[test]
    fn blocks_match_portable() {
        if !detected() {
            return;
        }
        let data = message();
        for &kernel in kernels() {
            for count in (0..=9).chain(14..=20).chain(62..=68) {
                for offset in [0, 1, 31] {
                    let input = &data[offset..offset + count * BLOCK];
                    let mut expected = H512.map(|word| word ^ offset as u64);
                    let mut actual = expected;
                    super::super::compress_soft(&mut expected, input);
                    // SAFETY: detection passed and the input holds whole blocks.
                    unsafe { kernel(&mut actual, input, &[]) };
                    assert_eq!(actual, expected);
                    // The same blocks split over both spans.
                    for second in 1..=count.min(3) {
                        let (head, tail) = input.split_at((count - second) * BLOCK);
                        let mut split = H512.map(|word| word ^ offset as u64);
                        // SAFETY: as above.
                        unsafe { kernel(&mut split, head, tail) };
                        assert_eq!(split, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn one_shot_matches_streaming_padding() {
        if !detected() {
            return;
        }
        let data = message();
        for length in (0..=800).chain([2047, 2048, 2049, 4095, 4096, 4097, 8800]) {
            for offset in [0, 1, 31] {
                let input = &data[offset..offset + length];
                let mut padded = [0u8; 71 * BLOCK + 40];
                padded[..length].copy_from_slice(input);
                padded[length] = 0x80;
                let end = (length + 17).div_ceil(BLOCK) * BLOCK;
                padded[end - 16..end].copy_from_slice(&(length as u128 * 8).to_be_bytes());
                let mut expected = H512;
                super::super::compress_soft(&mut expected, &padded[..end]);
                // SAFETY: detection passed.
                assert_eq!(unsafe { digest(H512, input) }, expected, "length {length}");
                // Each kernel on its own, whatever dispatch picks here.
                let mut tail = [0; 3 * BLOCK];
                let (pairs, end) = pad(input, &mut tail);
                for &kernel in kernels() {
                    let mut actual = H512;
                    // SAFETY: detection passed and both spans hold whole blocks.
                    unsafe { kernel(&mut actual, pairs, &tail[..end]) };
                    assert_eq!(actual, expected, "length {length}");
                }
                if length < BLOCK - 16 && avx512() {
                    let mut actual = H512;
                    // SAFETY: as above, and the CPU has AVX-512F and BW.
                    unsafe { quad::short(&mut actual, input) };
                    assert_eq!(actual, expected, "length {length}");
                }
            }
        }
    }
}
