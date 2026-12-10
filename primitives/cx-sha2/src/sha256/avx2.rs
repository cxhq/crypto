//! SHA-256 for x86-64 with AVX2 and BMI2, used on CPUs without the SHA extension.
//!
//! Two blocks share one message schedule: each 128-bit lane of a vector holds four
//! words of one block. The schedule is extended while the first block's rounds run.
//! The second block's rounds read the stored `W + K` words. Long runs go four blocks
//! at a time through `wide`, which schedules the next four during the current rounds.
//!
//! The order of instructions inside a round is measured, not derived. On Skylake-class
//! cores the rounds are limited by how rotates and the other integer operations are
//! assigned to execution ports, and that assignment follows the position of each
//! instruction in the four-wide rename groups. Reordering needs a new measurement.

use super::{BLOCK, H256};
use crate::consts::K256;
use core::mem::MaybeUninit;

mod wide;

// From this many blocks the four-block path is faster (measured on Coffee Lake).
const WIDE: usize = 32;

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

// The assembly addresses these fields RIP-relative, at offsets 0, 512, 544 and 576, so
// TABLES must lie within 2 GiB of the code, as OpenSSL's tables must.
#[repr(C, align(64))]
struct Tables {
    // Each row of four round constants appears once per lane.
    k: [u32; 128],
    // Gather the sigma1 results of two words into the low or the high half of a lane.
    gather_low: [u8; 32],
    gather_high: [u8; 32],
    big_endian: [u8; 16],
}

const fn both_lanes(half: [u8; 16]) -> [u8; 32] {
    let mut out = [0; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = half[i % 16];
        i += 1;
    }
    out
}

// Rust 1.79 lets a static initializer read K256, but not a const fn.
static TABLES: Tables = {
    let mut k = [0; 128];
    let mut i = 0;
    while i < 128 {
        k[i] = K256.0[i / 8 * 4 + i % 4];
        i += 1;
    }
    Tables {
        k,
        gather_low: both_lanes([
            0, 1, 2, 3, 8, 9, 10, 11, 255, 255, 255, 255, 255, 255, 255, 255,
        ]),
        gather_high: both_lanes([
            255, 255, 255, 255, 255, 255, 255, 255, 0, 1, 2, 3, 8, 9, 10, 11,
        ]),
        big_endian: [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12],
    }
};

/// # Safety
/// The CPU must support AVX2 and BMI2. `data` holds whole blocks.
#[target_feature(enable = "avx,avx2,bmi2")]
pub(super) unsafe fn compress(h: &mut [u32; 8], data: &[u8]) {
    // SAFETY: the caller established the features.
    unsafe {
        let rest = if data.len() >= WIDE * BLOCK {
            wide::compress(h, data)
        } else {
            data
        };
        blocks(h, rest, &[]);
    }
}

/// One-shot digest. The padding follows the last unpaired block through the same
/// call, so the two share a schedule.
///
/// # Safety
/// The CPU must support AVX2 and BMI2.
#[target_feature(enable = "avx,avx2,bmi2")]
pub(super) unsafe fn digest(data: &[u8]) -> [u32; 8] {
    let mut h = H256;
    let (pairs, rest) = data.split_at(data.len() / (2 * BLOCK) * (2 * BLOCK));
    let mut tail = [0; 3 * BLOCK];
    tail[..rest.len()].copy_from_slice(rest);
    tail[rest.len()] = 0x80;
    let end = (rest.len() + 9).div_ceil(BLOCK) * BLOCK;
    let bits = (data.len() as u64).wrapping_mul(8);
    tail[end - 8..end].copy_from_slice(&bits.to_be_bytes());
    // SAFETY: the caller established the features. The four-block path leaves an
    // even number of blocks, so the padding still follows the last unpaired block.
    unsafe {
        let rest = if pairs.len() >= WIDE * BLOCK {
            wide::compress(&mut h, pairs)
        } else {
            pairs
        };
        blocks(&mut h, rest, &tail[..end]);
    }
    h
}

// 16 rows of W + K, block A in the low half of each row, then the state pointer, data
// pointer, blocks left, the second span and the lane flag.
#[repr(C, align(64))]
struct Frame([MaybeUninit<u64>; 70]);

/// Compress `first` and then `second` as one sequence of blocks.
///
/// # Safety
/// The CPU must support AVX2 and BMI2. Both spans hold whole blocks.
#[inline(never)]
#[target_feature(enable = "avx,avx2,bmi2")]
unsafe fn blocks(state: &mut [u32; 8], first: &[u8], second: &[u8]) {
    debug_assert!(first.len() % BLOCK == 0 && second.len() % BLOCK == 0);
    let mut frame = Frame([MaybeUninit::uninit(); 70]);
    // SAFETY: the assembly reads the counted blocks and TABLES and writes the state and
    // the frame. Between blocks rsi points at the state pointer, with the other fields
    // after it; rounded down to 64 bytes it gets there from the end of either block's
    // rows. The pointers are widened because x32 passes them in 32 bits.
    unsafe {
        core::arch::asm!(
            // One round. off is the offset of its W + K word.
            ".macro cx_round a,b,c,d,e,f,g,h,x,y,off",
            r"    add \h, [rsi + \off]",
            r"    add \a, r12d",
            r"    mov \y, \f",
            r"    xor \y, \g",
            r"    and \y, \e",
            r"    xor \y, \g",
            r"    lea \h, [\h + \y]",
            r"    rorx \y, \e, 6",
            r"    rorx r13d, \e, 11",
            r"    xor \y, r13d",
            r"    rorx r13d, \e, 25",
            r"    xor \y, r13d",
            r"    lea \h, [\h + \y]",
            r"    add \d, \h",
            r"    mov \y, \a",
            r"    xor \y, \b",
            r"    and \x, \y",
            r"    xor \x, \b",
            r"    rorx r12d, \a, 2",
            r"    rorx r13d, \a, 13",
            r"    lea \h, [\h + \x]",
            "    xor r12d, r13d",
            r"    rorx r13d, \a, 22",
            "    xor r12d, r13d",
            ".endm",
            // Four rounds of block A and, woven in, the schedule row sixteen rounds ahead for both blocks.
            ".macro cx_quad a,b,c,d,e,f,g,h,x0,x1,x2,x3,row",
            r"    vpalignr ymm4, \x1, \x0, 4",
            r"    add \h, [rsi + \row]",
            r"    mov r15d, \f",
            r"    lea \a, [\a + r12d]",
            r"    vpalignr ymm7, \x3, \x2, 4",
            r"    xor r15d, \g",
            r"    and r15d, \e",
            r"    xor r15d, \g",
            "    vpsrld ymm6, ymm4, 7",
            r"    lea \h, [\h + r15d]",
            r"    rorx r15d, \e, 6",
            r"    rorx r13d, \e, 11",
            r"    vpaddd \x0, \x0, ymm7",
            "    xor r15d, r13d",
            r"    rorx r13d, \e, 25",
            "    xor r15d, r13d",
            "    vpsrld ymm7, ymm4, 3",
            r"    lea \h, [\h + r15d]",
            r"    add \d, \h",
            "    vpslld ymm5, ymm4, 14",
            r"    mov r15d, \a",
            r"    rorx r13d, \a, 13",
            r"    xor r15d, \b",
            "    and r14d, r15d",
            "    vpxor ymm4, ymm7, ymm6",
            r"    vpshufd ymm7, \x3, 0xfa",
            r"    xor r14d, \b",
            r"    rorx r12d, \a, 2",
            "    vpsrld ymm6, ymm6, 11",
            r"    lea \h, [\h + r14d]",
            "    xor r12d, r13d",
            r"    rorx r13d, \a, 22",
            "    vpxor ymm4, ymm4, ymm5",
            "    xor r12d, r13d",
            r"    add \g, [rsi + \row + 4]",
            r"    mov r14d, \e",
            r"    lea \h, [\h + r12d]",
            r"    xor r14d, \f",
            r"    and r14d, \d",
            r"    xor r14d, \f",
            r"    lea \g, [\g + r14d]",
            r"    rorx r14d, \d, 6",
            r"    rorx r13d, \d, 11",
            "    vpslld ymm5, ymm5, 11",
            "    xor r14d, r13d",
            r"    rorx r13d, \d, 25",
            "    xor r14d, r13d",
            r"    lea \g, [\g + r14d]",
            r"    add \c, \g",
            r"    mov r14d, \h",
            r"    rorx r13d, \h, 13",
            "    vpxor ymm4, ymm4, ymm6",
            r"    xor r14d, \a",
            "    and r15d, r14d",
            r"    xor r15d, \a",
            "    vpsrld ymm6, ymm7, 10",
            "    vpxor ymm4, ymm4, ymm5",
            r"    rorx r12d, \h, 2",
            r"    lea \g, [\g + r15d]",
            "    xor r12d, r13d",
            r"    rorx r13d, \h, 22",
            "    vpsrlq ymm7, ymm7, 17",
            "    xor r12d, r13d",
            r"    add \f, [rsi + \row + 8]",
            r"    mov r15d, \d",
            r"    lea \g, [\g + r12d]",
            r"    xor r15d, \e",
            r"    and r15d, \c",
            r"    xor r15d, \e",
            r"    lea \f, [\f + r15d]",
            r"    vpaddd \x0, \x0, ymm4",
            "    vpxor ymm6, ymm6, ymm7",
            "    vpsrlq ymm7, ymm7, 2",
            "    vpxor ymm6, ymm6, ymm7",
            r"    rorx r15d, \c, 6",
            r"    rorx r13d, \c, 11",
            "    vpshufb ymm6, ymm6, ymm8",
            "    xor r15d, r13d",
            r"    rorx r13d, \c, 25",
            "    xor r15d, r13d",
            r"    lea \f, [\f + r15d]",
            r"    add \b, \f",
            r"    mov r15d, \g",
            r"    vpaddd \x0, \x0, ymm6",
            r"    vpshufd ymm7, \x0, 0x50",
            r"    rorx r13d, \g, 13",
            r"    xor r15d, \h",
            "    and r14d, r15d",
            r"    xor r14d, \h",
            r"    rorx r12d, \g, 2",
            r"    lea \f, [\f + r14d]",
            "    xor r12d, r13d",
            r"    rorx r13d, \g, 22",
            "    xor r12d, r13d",
            r"    add \e, [rsi + \row + 12]",
            r"    mov r14d, \c",
            r"    lea \f, [\f + r12d]",
            r"    xor r14d, \d",
            "    vpsrld ymm6, ymm7, 10",
            "    vpsrlq ymm7, ymm7, 17",
            r"    and r14d, \b",
            r"    xor r14d, \d",
            r"    lea \e, [\e + r14d]",
            "    vpxor ymm6, ymm6, ymm7",
            "    vpsrlq ymm7, ymm7, 2",
            r"    rorx r14d, \b, 6",
            r"    rorx r13d, \b, 11",
            "    xor r14d, r13d",
            r"    rorx r13d, \b, 25",
            "    xor r14d, r13d",
            "    vpxor ymm6, ymm6, ymm7",
            r"    lea \e, [\e + r14d]",
            r"    add \a, \e",
            r"    mov r14d, \f",
            r"    rorx r13d, \f, 13",
            r"    xor r14d, \g",
            "    and r15d, r14d",
            "    vpshufb ymm6, ymm6, ymm9",
            r"    xor r15d, \g",
            r"    rorx r12d, \f, 2",
            r"    lea \e, [\e + r15d]",
            "    xor r12d, r13d",
            r"    rorx r13d, \f, 22",
            "    xor r12d, r13d",
            r"    vpaddd \x0, \x0, ymm6",
            r"    vpaddd ymm6, \x0, [rdi + \row]",
            r"    vmovdqa [rsi + \row + 128], ymm6",
            ".endm",
            "mov [r9 + 512], rdi",
            "mov [r9 + 520], rsi",
            "mov [r9 + 528], rdx",
            "mov [r9 + 536], rcx",
            "mov [r9 + 544], r8",
            "mov dword ptr [r9 + 552], 0",
            "lea rsi, [r9 + 512]",
            "vbroadcasti128 ymm10, [rip + {tables} + 576]",
            "vmovdqa ymm8, [rip + {tables} + 512]",
            "vmovdqa ymm9, [rip + {tables} + 544]",
            "mov eax, [rdi + 0]",
            "mov {s1:e}, [rdi + 4]",
            "mov ecx, [rdi + 8]",
            "mov edx, [rdi + 12]",
            "mov r8d, [rdi + 16]",
            "mov r9d, [rdi + 20]",
            "mov r10d, [rdi + 24]",
            "mov r11d, [rdi + 28]",
            "cmp qword ptr [rsi + 16], 0",
            "je 29f",
            // Next pair: load both blocks (a lone last block twice) and store W + K rows 0 to 3.
            ".p2align 5",
            "20:",
            "mov r12, [rsi + 8]",
            "lea r13, [r12 + 64]",
            "cmp qword ptr [rsi + 16], 1",
            "cmove r13, r12",
            "lea r14, [r12 + 128]",
            "mov [rsi + 8], r14",
            "prefetcht0 [r12 + 128]",
            "prefetcht0 [r12 + 192]",
            "lea rdi, [rip + {tables}]",
            "vmovdqu xmm0, [r12 + 0]",
            "vinserti128 ymm0, ymm0, [r13 + 0], 1",
            "vpshufb ymm0, ymm0, ymm10",
            "vmovdqu xmm1, [r12 + 16]",
            "vinserti128 ymm1, ymm1, [r13 + 16], 1",
            "vpshufb ymm1, ymm1, ymm10",
            "vmovdqu xmm2, [r12 + 32]",
            "vinserti128 ymm2, ymm2, [r13 + 32], 1",
            "vpshufb ymm2, ymm2, ymm10",
            "vmovdqu xmm3, [r12 + 48]",
            "vinserti128 ymm3, ymm3, [r13 + 48], 1",
            "vpshufb ymm3, ymm3, ymm10",
            "vpaddd ymm4, ymm0, [rdi + 0]",
            "vmovdqa [rsi - 512], ymm4",
            "vpaddd ymm4, ymm1, [rdi + 32]",
            "vmovdqa [rsi - 480], ymm4",
            "vpaddd ymm4, ymm2, [rdi + 64]",
            "vmovdqa [rsi - 448], ymm4",
            "vpaddd ymm4, ymm3, [rdi + 96]",
            "vmovdqa [rsi - 416], ymm4",
            "add rdi, 128",
            "sub rsi, 512",
            "xor r12d, r12d",
            "mov r14d, {s1:e}",
            "xor r14d, ecx",
            "nop",
            // Rounds 0 to 47 of block A.
            ".p2align 5",
            "21:",
            "cx_quad eax,{s1:e},ecx,edx,r8d,r9d,r10d,r11d,ymm0,ymm1,ymm2,ymm3,0",
            "cx_quad r8d,r9d,r10d,r11d,eax,{s1:e},ecx,edx,ymm1,ymm2,ymm3,ymm0,32",
            "cx_quad eax,{s1:e},ecx,edx,r8d,r9d,r10d,r11d,ymm2,ymm3,ymm0,ymm1,64",
            "cx_quad r8d,r9d,r10d,r11d,eax,{s1:e},ecx,edx,ymm3,ymm0,ymm1,ymm2,96",
            "lea r13, [rip + {tables} + 512]",
            "add rsi, 128",
            "add rdi, 128",
            "cmp rdi, r13",
            "jne 21b",
            "lea rdi, [rsi + 128]",
            // Rounds without scheduling: the rest of block A, later all of block B (the high half of each row).
            ".p2align 5",
            "22:",
            "cx_round eax,{s1:e},ecx,edx,r8d,r9d,r10d,r11d,r14d,r15d,0",
            "cx_round r11d,eax,{s1:e},ecx,edx,r8d,r9d,r10d,r15d,r14d,4",
            "cx_round r10d,r11d,eax,{s1:e},ecx,edx,r8d,r9d,r14d,r15d,8",
            "cx_round r9d,r10d,r11d,eax,{s1:e},ecx,edx,r8d,r15d,r14d,12",
            "cx_round r8d,r9d,r10d,r11d,eax,{s1:e},ecx,edx,r14d,r15d,32",
            "cx_round edx,r8d,r9d,r10d,r11d,eax,{s1:e},ecx,r15d,r14d,36",
            "cx_round ecx,edx,r8d,r9d,r10d,r11d,eax,{s1:e},r14d,r15d,40",
            "cx_round {s1:e},ecx,edx,r8d,r9d,r10d,r11d,eax,r15d,r14d,44",
            "nop",
            "nop",
            "add rsi, 64",
            "cmp rsi, rdi",
            "jne 22b",
            "and rsi, -64",
            // Feed-forward, then block B, the next pair, or the end.
            "add eax, r12d",
            "mov rdi, [rsi]",
            "add eax, [rdi + 0]",
            "mov [rdi + 0], eax",
            "add {s1:e}, [rdi + 4]",
            "mov [rdi + 4], {s1:e}",
            "add ecx, [rdi + 8]",
            "mov [rdi + 8], ecx",
            "add edx, [rdi + 12]",
            "mov [rdi + 12], edx",
            "add r8d, [rdi + 16]",
            "mov [rdi + 16], r8d",
            "add r9d, [rdi + 20]",
            "mov [rdi + 20], r9d",
            "add r10d, [rdi + 24]",
            "mov [rdi + 24], r10d",
            "add r11d, [rdi + 28]",
            "mov [rdi + 28], r11d",
            "sub qword ptr [rsi + 16], 1",
            "jz 29f",
            "xor dword ptr [rsi + 40], 1",
            "jz 20b",
            "lea rdi, [rsi + 16]",
            "sub rsi, 496",
            "xor r12d, r12d",
            "mov r14d, {s1:e}",
            "xor r14d, ecx",
            "jmp 22b",
            // Continue with the second span, if any.
            "29:",
            "mov r12, [rsi + 32]",
            "test r12, r12",
            "jz 30f",
            "mov [rsi + 16], r12",
            "mov qword ptr [rsi + 32], 0",
            "mov r12, [rsi + 24]",
            "mov [rsi + 8], r12",
            "mov dword ptr [rsi + 40], 0",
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
            out("ymm6") _, out("ymm7") _, out("ymm8") _, out("ymm9") _, out("ymm10") _,
            // vzeroupper clears the upper halves of the rest.
            out("ymm11") _, out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message() -> [u8; 100 * BLOCK + 40] {
        core::array::from_fn(|i| (i * 43 + i / 17) as u8)
    }

    #[test]
    fn blocks_match_portable() {
        if !detected() {
            return;
        }
        let data = message();
        let counts = (0..=9).chain(14..=20).chain(31..=33).chain(62..=68);
        for count in counts.chain([95, 96, 97]) {
            for offset in [0, 1, 31] {
                let input = &data[offset..offset + count * BLOCK];
                let mut expected = H256.map(|word| word ^ offset as u32);
                let mut actual = expected;
                super::super::compress_soft(&mut expected, input);
                // SAFETY: detection passed and the input holds whole blocks.
                unsafe { compress(&mut actual, input) };
                assert_eq!(actual, expected);
                // The same blocks split over both spans.
                for second in 1..=count.min(3) {
                    let (head, tail) = input.split_at((count - second) * BLOCK);
                    let mut split = H256.map(|word| word ^ offset as u32);
                    // SAFETY: as above.
                    unsafe { blocks(&mut split, head, tail) };
                    assert_eq!(split, expected);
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
        let lengths = [1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 6400];
        for length in (0..=520).chain(lengths) {
            let input = &data[..length];
            let mut padded = [0u8; 101 * BLOCK + 40];
            padded[..length].copy_from_slice(input);
            padded[length] = 0x80;
            let end = (length + 9).div_ceil(BLOCK) * BLOCK;
            padded[end - 8..end].copy_from_slice(&(length as u64 * 8).to_be_bytes());
            let mut expected = H256;
            super::super::compress_soft(&mut expected, &padded[..end]);
            // SAFETY: detection passed.
            assert_eq!(unsafe { digest(input) }, expected, "length {length}");
        }
    }
}
