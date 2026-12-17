//! `Keccak-f[1600]` with two lanes per vector register (AVX-512F with AVX-512VL).
//!
//! π maps the pair of lanes (x, y) and (-x, -y) to another such pair, so each of twelve xmm
//! registers holds one pair for the whole permutation and a thirteenth holds the origin lane
//! in its low half (its high half is scratch). θ and ρ then cost 13 operations where one lane
//! per register costs 25, and χ builds each pair of partner lanes with one `vshufpd`; the
//! origin reads its two partners from the low halves as ρ left them. Three pairs take χ as two
//! merge-masked `vpternlogq` instead, one per lane, which saves two operations and costs Zen 5
//! nothing (with all pairs masked it is 79 operations and 5% slower there). Nothing crosses a
//! 128-bit boundary. A round is 82 operations, and on Golden Cove and Zen 4 their number is
//! what bounds it.

use super::RC;
use core::arch::asm;
use core::ptr;

#[inline]
pub(crate) fn detected() -> bool {
    #[cfg(feature = "std")]
    {
        // The assembler uses the VEX encoding of VPBROADCASTQ for the origin lane.
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx512vl",
            target_feature = "avx2"
        ))
    }
}

/// ρ rotation counts of the two lanes of each pair.
static ROT: [[u64; 2]; 12] = [
    [1, 27],
    [44, 14],
    [10, 8],
    [45, 39],
    [2, 20],
    [62, 28],
    [6, 56],
    [43, 21],
    [15, 25],
    [61, 55],
    [36, 18],
    [3, 41],
];

/// Permute once if `blocks` is empty. Otherwise absorb and permute each block.
///
/// # Safety
/// The CPU must support AVX2, AVX-512F and AVX-512VL. Nonempty input must consist of entire blocks
/// of `rate` bytes (72, 136, or 168).
#[inline]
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
/// The CPU must support AVX2, AVX-512F and AVX-512VL. `rate` is 72, 136, or 168 and `out.len()` is
/// 32 or 64.
#[inline]
pub(crate) unsafe fn digest(data: &[u8], rate: usize, domain: u8, out: &mut [u8]) {
    debug_assert!(matches!(rate, 72 | 136 | 168) && matches!(out.len(), 32 | 64));
    let (blocks, tail) = data.split_at(data.len() - data.len() % rate);
    // Build the padded last block from whole lanes, so each lane load in `sponge` forwards
    // from a single store.
    let mut last = [0u64; 21];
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
    // one more block of `rate` bytes, and `out` has room for `out.len()` (32 or 64) bytes.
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
/// The CPU must support AVX2, AVX-512F and AVX-512VL. `blocks` consists of entire blocks of `rate`
/// bytes (72, 136, or 168) and `last`, if not null, points to one more. Either `state` points to
/// 25 lanes, or it is null, `last` is not, and `out` points to `outlen` (32 or 64) writable bytes.
// One copy of the rounds serves every caller.
#[inline(never)]
unsafe fn sponge(
    state: *mut u64,
    blocks: &[u8],
    rate: usize,
    last: *const u8,
    out: *mut u8,
    outlen: usize,
) {
    // At the top of each round xmm0 to xmm9 hold the pairs of columns 1 and 4, then 2 and 3, by
    // row; xmm10 and xmm11 hold column 0; xmm12 holds the origin twice.
    // SAFETY: the caller checked the CPU features. Loads cover the state, the blocks, the last
    // block, RC and ROT exactly; stores cover the state or `outlen` bytes of `out`. Every
    // instruction is 128 bits wide, so no upper half is left dirty. Every register the template
    // names is an operand or a declared clobber. That includes xmm16 to xmm31, k1 and k2: the
    // compiler takes them as clobbers whether or not the crate is built with AVX-512F, and it
    // can hold a value in them only where it is.
    unsafe {
        asm!(
            // k1 and k2 select the first and the second lane of a pair.
            "mov {t:e}, 1",
            "kmovw k1, {t:e}",
            "mov {t:e}, 2",
            "kmovw k2, {t:e}",
            // Load the state, or start from zero.
            "test {state}, {state}",
            "jz 7f",
            "vmovq xmm0, qword ptr [{state} + 8]",
            "vpinsrq xmm0, xmm0, qword ptr [{state} + 32], 1",
            "vmovq xmm1, qword ptr [{state} + 48]",
            "vpinsrq xmm1, xmm1, qword ptr [{state} + 192], 1",
            "vmovq xmm2, qword ptr [{state} + 88]",
            "vpinsrq xmm2, xmm2, qword ptr [{state} + 152], 1",
            "vmovq xmm3, qword ptr [{state} + 128]",
            "vpinsrq xmm3, xmm3, qword ptr [{state} + 112], 1",
            "vmovq xmm4, qword ptr [{state} + 168]",
            "vpinsrq xmm4, xmm4, qword ptr [{state} + 72], 1",
            "vmovq xmm5, qword ptr [{state} + 16]",
            "vpinsrq xmm5, xmm5, qword ptr [{state} + 24], 1",
            "vmovq xmm6, qword ptr [{state} + 56]",
            "vpinsrq xmm6, xmm6, qword ptr [{state} + 184], 1",
            "vmovq xmm7, qword ptr [{state} + 96]",
            "vpinsrq xmm7, xmm7, qword ptr [{state} + 144], 1",
            "vmovq xmm8, qword ptr [{state} + 136]",
            "vpinsrq xmm8, xmm8, qword ptr [{state} + 104], 1",
            "vmovq xmm9, qword ptr [{state} + 176]",
            "vpinsrq xmm9, xmm9, qword ptr [{state} + 64], 1",
            "vmovq xmm10, qword ptr [{state} + 40]",
            "vpinsrq xmm10, xmm10, qword ptr [{state} + 160], 1",
            "vmovq xmm11, qword ptr [{state} + 80]",
            "vpinsrq xmm11, xmm11, qword ptr [{state} + 120], 1",
            "vpbroadcastq xmm12, qword ptr [{state}]",
            "jmp 9f",
            "7:",
            "vpxor xmm0, xmm0, xmm0",
            "vpxor xmm1, xmm1, xmm1",
            "vpxor xmm2, xmm2, xmm2",
            "vpxor xmm3, xmm3, xmm3",
            "vpxor xmm4, xmm4, xmm4",
            "vpxor xmm5, xmm5, xmm5",
            "vpxor xmm6, xmm6, xmm6",
            "vpxor xmm7, xmm7, xmm7",
            "vpxor xmm8, xmm8, xmm8",
            "vpxor xmm9, xmm9, xmm9",
            "vpxor xmm10, xmm10, xmm10",
            "vpxor xmm11, xmm11, xmm11",
            "vpxor xmm12, xmm12, xmm12",
            "9:",
            // With no block at all, permute once.
            "cmp {input}, {limit}",
            "jne 3f",
            "test {last}, {last}",
            "jz 2f",
            "mov {input}, {last}",
            "lea {limit}, [{last} + {rate}]",
            "xor {last:e}, {last:e}",
            "3:",
            // Absorb a block, lane by lane up to the rate.
            "vpxorq xmm12, xmm12, qword ptr [{input} + 0]{{1to2}}",
            "vpxorq xmm0{{k1}}, xmm0, qword ptr [{input} + 8]{{1to2}}",
            "vpxorq xmm5{{k1}}, xmm5, qword ptr [{input} + 16]{{1to2}}",
            "vpxorq xmm5{{k2}}, xmm5, qword ptr [{input} + 24]{{1to2}}",
            "vpxorq xmm0{{k2}}, xmm0, qword ptr [{input} + 32]{{1to2}}",
            "vpxorq xmm10{{k1}}, xmm10, qword ptr [{input} + 40]{{1to2}}",
            "vpxorq xmm1{{k1}}, xmm1, qword ptr [{input} + 48]{{1to2}}",
            "vpxorq xmm6{{k1}}, xmm6, qword ptr [{input} + 56]{{1to2}}",
            "vpxorq xmm9{{k2}}, xmm9, qword ptr [{input} + 64]{{1to2}}",
            "cmp {rate}, 72",
            "je 4f",
            "vpxorq xmm4{{k2}}, xmm4, qword ptr [{input} + 72]{{1to2}}",
            "vpxorq xmm11{{k1}}, xmm11, qword ptr [{input} + 80]{{1to2}}",
            "vpxorq xmm2{{k1}}, xmm2, qword ptr [{input} + 88]{{1to2}}",
            "vpxorq xmm7{{k1}}, xmm7, qword ptr [{input} + 96]{{1to2}}",
            "vpxorq xmm8{{k2}}, xmm8, qword ptr [{input} + 104]{{1to2}}",
            "vpxorq xmm3{{k2}}, xmm3, qword ptr [{input} + 112]{{1to2}}",
            "vpxorq xmm11{{k2}}, xmm11, qword ptr [{input} + 120]{{1to2}}",
            "vpxorq xmm3{{k1}}, xmm3, qword ptr [{input} + 128]{{1to2}}",
            "cmp {rate}, 136",
            "je 4f",
            "vpxorq xmm8{{k1}}, xmm8, qword ptr [{input} + 136]{{1to2}}",
            "vpxorq xmm7{{k2}}, xmm7, qword ptr [{input} + 144]{{1to2}}",
            "vpxorq xmm2{{k2}}, xmm2, qword ptr [{input} + 152]{{1to2}}",
            "vpxorq xmm10{{k2}}, xmm10, qword ptr [{input} + 160]{{1to2}}",
            "4:",
            "add {input}, {rate}",
            ".p2align 5",
            "2:",
            // Two rounds per pass.
            "vmovdqa64 xmm13, xmm0",
            "vpternlogq xmm13, xmm1, xmm2, 0x96",
            "vpternlogq xmm13, xmm3, xmm4, 0x96",
            "vmovdqa64 xmm14, xmm5",
            "vpternlogq xmm14, xmm6, xmm7, 0x96",
            "vpternlogq xmm14, xmm8, xmm9, 0x96",
            "vpxorq xmm15, xmm10, xmm11",
            "vshufpd xmm16, xmm15, xmm15, 1",
            "vpternlogq xmm16, xmm12, xmm15, 0x96",
            "vprolq xmm15, xmm13, 1",
            "vprolq xmm17, xmm14, 1",
            "vprolq xmm18, xmm16, 1",
            "vshufpd xmm16, xmm16, xmm14, 2",
            "vshufpd xmm14, xmm13, xmm14, 0",
            "vshufpd xmm13, xmm13, xmm13, 3",
            "vshufpd xmm18, xmm17, xmm18, 0",
            "vshufpd xmm17, xmm17, xmm15, 3",
            "vshufpd xmm15, xmm15, xmm15, 0",
            "vmovdqa64 xmm19, xmm18",
            "vpternlogq xmm19, xmm0, xmm16, 0x96",
            "vprolvq xmm19, xmm19, xmmword ptr [{tab} + 0]",
            "vmovdqa64 xmm20, xmm18",
            "vpternlogq xmm20, xmm1, xmm16, 0x96",
            "vprolvq xmm20, xmm20, xmmword ptr [{tab} + 16]",
            "vmovdqa64 xmm21, xmm18",
            "vpternlogq xmm21, xmm2, xmm16, 0x96",
            "vprolvq xmm21, xmm21, xmmword ptr [{tab} + 32]",
            "vmovdqa64 xmm22, xmm18",
            "vpternlogq xmm22, xmm3, xmm16, 0x96",
            "vprolvq xmm22, xmm22, xmmword ptr [{tab} + 48]",
            "vpternlogq xmm18, xmm4, xmm16, 0x96",
            "vprolvq xmm16, xmm18, xmmword ptr [{tab} + 64]",
            "vmovdqa64 xmm18, xmm17",
            "vpternlogq xmm18, xmm5, xmm14, 0x96",
            "vprolvq xmm18, xmm18, xmmword ptr [{tab} + 80]",
            "vmovdqa64 xmm23, xmm17",
            "vpternlogq xmm23, xmm6, xmm14, 0x96",
            "vprolvq xmm23, xmm23, xmmword ptr [{tab} + 96]",
            "vmovdqa64 xmm24, xmm17",
            "vpternlogq xmm24, xmm7, xmm14, 0x96",
            "vprolvq xmm24, xmm24, xmmword ptr [{tab} + 112]",
            "vmovdqa64 xmm25, xmm17",
            "vpternlogq xmm25, xmm8, xmm14, 0x96",
            "vprolvq xmm25, xmm25, xmmword ptr [{tab} + 128]",
            "vpternlogq xmm17, xmm9, xmm14, 0x96",
            "vprolvq xmm14, xmm17, xmmword ptr [{tab} + 144]",
            "vmovdqa64 xmm17, xmm15",
            "vpternlogq xmm17, xmm10, xmm13, 0x96",
            "vprolvq xmm17, xmm17, xmmword ptr [{tab} + 160]",
            "vmovdqa64 xmm26, xmm15",
            "vpternlogq xmm26, xmm11, xmm13, 0x96",
            "vprolvq xmm26, xmm26, xmmword ptr [{tab} + 176]",
            "vpternlogq xmm15, xmm12, xmm13, 0x96",
            "vshufpd xmm1, xmm16, xmm16, 1",
            "vshufpd xmm10, xmm18, xmm18, 1",
            "vshufpd xmm4, xmm14, xmm14, 1",
            "vshufpd xmm9, xmm22, xmm22, 1",
            "vshufpd xmm13, xmm26, xmm26, 1",
            "vshufpd xmm0, xmm24, xmm15, 0",
            "vshufpd xmm27, xmm24, xmm20, 1",
            "vpternlogq xmm0, xmm20, xmm27, 0xc6",
            "vpternlogq xmm1{{k1}}, xmm26, xmm22, 0xd2",
            "vpternlogq xmm1{{k2}}, xmm10, xmm14, 0xd2",
            "vshufpd xmm2, xmm25, xmm19, 3",
            "vshufpd xmm27, xmm21, xmm17, 1",
            "vpternlogq xmm2, xmm23, xmm27, 0xc6",
            "vshufpd xmm3, xmm21, xmm19, 0",
            "vshufpd xmm27, xmm25, xmm23, 0",
            "vpternlogq xmm3, xmm17, xmm27, 0xc6",
            "vpternlogq xmm4{{k1}}, xmm9, xmm13, 0xd2",
            "vshufpd xmm5, xmm24, xmm20, 3",
            "vshufpd xmm27, xmm20, xmm15, 1",
            "vpternlogq xmm5, xmm24, xmm27, 0xc6",
            "vshufpd xmm6, xmm22, xmm16, 0",
            "vshufpd xmm27, xmm14, xmm18, 0",
            "vpternlogq xmm6, xmm26, xmm27, 0xc6",
            "vshufpd xmm7, xmm25, xmm25, 1",
            "vshufpd xmm27, xmm21, xmm23, 3",
            "vshufpd xmm28, xmm17, xmm19, 3",
            "vpternlogq xmm7, xmm27, xmm28, 0xd2",
            "vshufpd xmm8, xmm25, xmm17, 2",
            "vshufpd xmm27, xmm23, xmm19, 1",
            "vpternlogq xmm8, xmm21, xmm27, 0xc6",
            "vpternlogq xmm9{{k1}}, xmm13, xmm16, 0xd2",
            "vpternlogq xmm9{{k2}}, xmm4, xmm18, 0xd2",
            "vpternlogq xmm4{{k2}}, xmm18, xmm16, 0xd2",
            "vshufpd xmm13, xmm16, xmm14, 3",
            "vshufpd xmm14, xmm26, xmm22, 2",
            "vpternlogq xmm10, xmm13, xmm14, 0xd2",
            "vshufpd xmm11, xmm23, xmm17, 0",
            "vshufpd xmm13, xmm25, xmm21, 1",
            "vpternlogq xmm11, xmm19, xmm13, 0xc6",
            "vpternlogq xmm15, xmm20, xmm24, 0xd2",
            "vmovdqa64 xmm12, xmm15",
            "vpxorq xmm12, xmm12, qword ptr [{rc} + 0]{{1to2}}",
            "vmovdqa64 xmm13, xmm0",
            "vpternlogq xmm13, xmm1, xmm2, 0x96",
            "vpternlogq xmm13, xmm3, xmm4, 0x96",
            "vmovdqa64 xmm14, xmm5",
            "vpternlogq xmm14, xmm6, xmm7, 0x96",
            "vpternlogq xmm14, xmm8, xmm9, 0x96",
            "vpxorq xmm15, xmm10, xmm11",
            "vshufpd xmm16, xmm15, xmm15, 1",
            "vpternlogq xmm16, xmm12, xmm15, 0x96",
            "vprolq xmm15, xmm13, 1",
            "vprolq xmm17, xmm14, 1",
            "vprolq xmm18, xmm16, 1",
            "vshufpd xmm16, xmm16, xmm14, 2",
            "vshufpd xmm14, xmm13, xmm14, 0",
            "vshufpd xmm13, xmm13, xmm13, 3",
            "vshufpd xmm18, xmm17, xmm18, 0",
            "vshufpd xmm17, xmm17, xmm15, 3",
            "vshufpd xmm15, xmm15, xmm15, 0",
            "vmovdqa64 xmm19, xmm18",
            "vpternlogq xmm19, xmm0, xmm16, 0x96",
            "vprolvq xmm19, xmm19, xmmword ptr [{tab} + 0]",
            "vmovdqa64 xmm20, xmm18",
            "vpternlogq xmm20, xmm1, xmm16, 0x96",
            "vprolvq xmm20, xmm20, xmmword ptr [{tab} + 16]",
            "vmovdqa64 xmm21, xmm18",
            "vpternlogq xmm21, xmm2, xmm16, 0x96",
            "vprolvq xmm21, xmm21, xmmword ptr [{tab} + 32]",
            "vmovdqa64 xmm22, xmm18",
            "vpternlogq xmm22, xmm3, xmm16, 0x96",
            "vprolvq xmm22, xmm22, xmmword ptr [{tab} + 48]",
            "vpternlogq xmm18, xmm4, xmm16, 0x96",
            "vprolvq xmm16, xmm18, xmmword ptr [{tab} + 64]",
            "vmovdqa64 xmm18, xmm17",
            "vpternlogq xmm18, xmm5, xmm14, 0x96",
            "vprolvq xmm18, xmm18, xmmword ptr [{tab} + 80]",
            "vmovdqa64 xmm23, xmm17",
            "vpternlogq xmm23, xmm6, xmm14, 0x96",
            "vprolvq xmm23, xmm23, xmmword ptr [{tab} + 96]",
            "vmovdqa64 xmm24, xmm17",
            "vpternlogq xmm24, xmm7, xmm14, 0x96",
            "vprolvq xmm24, xmm24, xmmword ptr [{tab} + 112]",
            "vmovdqa64 xmm25, xmm17",
            "vpternlogq xmm25, xmm8, xmm14, 0x96",
            "vprolvq xmm25, xmm25, xmmword ptr [{tab} + 128]",
            "vpternlogq xmm17, xmm9, xmm14, 0x96",
            "vprolvq xmm14, xmm17, xmmword ptr [{tab} + 144]",
            "vmovdqa64 xmm17, xmm15",
            "vpternlogq xmm17, xmm10, xmm13, 0x96",
            "vprolvq xmm17, xmm17, xmmword ptr [{tab} + 160]",
            "vmovdqa64 xmm26, xmm15",
            "vpternlogq xmm26, xmm11, xmm13, 0x96",
            "vprolvq xmm26, xmm26, xmmword ptr [{tab} + 176]",
            "vpternlogq xmm15, xmm12, xmm13, 0x96",
            "vshufpd xmm1, xmm16, xmm16, 1",
            "vshufpd xmm10, xmm18, xmm18, 1",
            "vshufpd xmm4, xmm14, xmm14, 1",
            "vshufpd xmm9, xmm22, xmm22, 1",
            "vshufpd xmm13, xmm26, xmm26, 1",
            "vshufpd xmm0, xmm24, xmm15, 0",
            "vshufpd xmm27, xmm24, xmm20, 1",
            "vpternlogq xmm0, xmm20, xmm27, 0xc6",
            "vpternlogq xmm1{{k1}}, xmm26, xmm22, 0xd2",
            "vpternlogq xmm1{{k2}}, xmm10, xmm14, 0xd2",
            "vshufpd xmm2, xmm25, xmm19, 3",
            "vshufpd xmm27, xmm21, xmm17, 1",
            "vpternlogq xmm2, xmm23, xmm27, 0xc6",
            "vshufpd xmm3, xmm21, xmm19, 0",
            "vshufpd xmm27, xmm25, xmm23, 0",
            "vpternlogq xmm3, xmm17, xmm27, 0xc6",
            "vpternlogq xmm4{{k1}}, xmm9, xmm13, 0xd2",
            "vshufpd xmm5, xmm24, xmm20, 3",
            "vshufpd xmm27, xmm20, xmm15, 1",
            "vpternlogq xmm5, xmm24, xmm27, 0xc6",
            "vshufpd xmm6, xmm22, xmm16, 0",
            "vshufpd xmm27, xmm14, xmm18, 0",
            "vpternlogq xmm6, xmm26, xmm27, 0xc6",
            "vshufpd xmm7, xmm25, xmm25, 1",
            "vshufpd xmm27, xmm21, xmm23, 3",
            "vshufpd xmm28, xmm17, xmm19, 3",
            "vpternlogq xmm7, xmm27, xmm28, 0xd2",
            "vshufpd xmm8, xmm25, xmm17, 2",
            "vshufpd xmm27, xmm23, xmm19, 1",
            "vpternlogq xmm8, xmm21, xmm27, 0xc6",
            "vpternlogq xmm9{{k1}}, xmm13, xmm16, 0xd2",
            "vpternlogq xmm9{{k2}}, xmm4, xmm18, 0xd2",
            "vpternlogq xmm4{{k2}}, xmm18, xmm16, 0xd2",
            "vshufpd xmm13, xmm16, xmm14, 3",
            "vshufpd xmm14, xmm26, xmm22, 2",
            "vpternlogq xmm10, xmm13, xmm14, 0xd2",
            "vshufpd xmm11, xmm23, xmm17, 0",
            "vshufpd xmm13, xmm25, xmm21, 1",
            "vpternlogq xmm11, xmm19, xmm13, 0xc6",
            "vpternlogq xmm15, xmm20, xmm24, 0xd2",
            "vmovdqa64 xmm12, xmm15",
            "vpxorq xmm12, xmm12, qword ptr [{rc} + 8]{{1to2}}",
            "add {rc}, 16",
            "cmp {rc}, {end}",
            "jne 2b",
            "sub {rc}, 192",
            // The next block, then the last block, then the result.
            "cmp {input}, {limit}",
            "jne 3b",
            "test {last}, {last}",
            "jz 5f",
            "mov {input}, {last}",
            "lea {limit}, [{last} + {rate}]",
            "xor {last:e}, {last:e}",
            "jmp 3b",
            "5:",
            "test {state}, {state}",
            "jz 20f",
            "vmovq qword ptr [{state} + 0], xmm12",
            "vmovq qword ptr [{state} + 8], xmm0",
            "vmovq qword ptr [{state} + 16], xmm5",
            "vpextrq qword ptr [{state} + 24], xmm5, 1",
            "vpextrq qword ptr [{state} + 32], xmm0, 1",
            "vmovq qword ptr [{state} + 40], xmm10",
            "vmovq qword ptr [{state} + 48], xmm1",
            "vmovq qword ptr [{state} + 56], xmm6",
            "vpextrq qword ptr [{state} + 64], xmm9, 1",
            "vpextrq qword ptr [{state} + 72], xmm4, 1",
            "vmovq qword ptr [{state} + 80], xmm11",
            "vmovq qword ptr [{state} + 88], xmm2",
            "vmovq qword ptr [{state} + 96], xmm7",
            "vpextrq qword ptr [{state} + 104], xmm8, 1",
            "vpextrq qword ptr [{state} + 112], xmm3, 1",
            "vpextrq qword ptr [{state} + 120], xmm11, 1",
            "vmovq qword ptr [{state} + 128], xmm3",
            "vmovq qword ptr [{state} + 136], xmm8",
            "vpextrq qword ptr [{state} + 144], xmm7, 1",
            "vpextrq qword ptr [{state} + 152], xmm2, 1",
            "vpextrq qword ptr [{state} + 160], xmm10, 1",
            "vmovq qword ptr [{state} + 168], xmm4",
            "vmovq qword ptr [{state} + 176], xmm9",
            "vpextrq qword ptr [{state} + 184], xmm6, 1",
            "vpextrq qword ptr [{state} + 192], xmm1, 1",
            "jmp 30f",
            "20:",
            "vmovq qword ptr [{out} + 0], xmm12",
            "vmovq qword ptr [{out} + 8], xmm0",
            "vmovq qword ptr [{out} + 16], xmm5",
            "vpextrq qword ptr [{out} + 24], xmm5, 1",
            "cmp {outlen}, 32",
            "je 30f",
            "vpextrq qword ptr [{out} + 32], xmm0, 1",
            "vmovq qword ptr [{out} + 40], xmm10",
            "vmovq qword ptr [{out} + 48], xmm1",
            "vmovq qword ptr [{out} + 56], xmm6",
            "30:",
            state = in(reg) state,
            input = inout(reg) blocks.as_ptr() => _,
            limit = inout(reg) blocks.as_ptr().add(blocks.len()) => _,
            rate = in(reg) rate,
            last = inout(reg) last => _,
            out = in(reg) out,
            outlen = in(reg) outlen,
            rc = inout(reg) RC.as_ptr() => _,
            end = in(reg) RC.as_ptr().add(RC.len()),
            tab = in(reg) ROT.as_ptr(),
            t = out(reg) _,
            out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
            out("xmm4") _, out("xmm5") _, out("xmm6") _, out("xmm7") _,
            out("xmm8") _, out("xmm9") _, out("xmm10") _, out("xmm11") _,
            out("xmm12") _, out("xmm13") _, out("xmm14") _, out("xmm15") _,
            out("xmm16") _, out("xmm17") _, out("xmm18") _, out("xmm19") _,
            out("xmm20") _, out("xmm21") _, out("xmm22") _, out("xmm23") _,
            out("xmm24") _, out("xmm25") _, out("xmm26") _, out("xmm27") _,
            out("xmm28") _, out("xmm29") _, out("xmm30") _, out("xmm31") _,
            out("k1") _, out("k2") _,
            options(nostack)
        );
    }
}
