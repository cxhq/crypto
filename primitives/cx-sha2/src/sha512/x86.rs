//! SHA-512 compression with AVX2 message scheduling, from FIPS 180-4 §6.4.
//!
//! The schedule advances two words at a time in each 128-bit lane. For two
//! blocks, the lower lane supplies the first block's rounds and the upper
//! lane prepares the second block's round inputs. The chaining state still
//! visits the blocks in order.

use super::BLOCK;
use crate::consts::K512;

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const PAIRS: usize = crate::consts::ROUNDS_512 / 2;
type RoundPairs = [[u64; 2]; PAIRS];

static REVERSE_WORD_BYTES: [i8; 16] = [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8];

/// Whether the AVX2 path is available at compile time or through runtime detection.
#[inline]
pub(crate) fn detected() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        false
    }
}

// Keep the big sigmas in integer registers. On AVX-512 targets LLVM can
// combine the A and E rotations into vectors that cross register files every round.
macro_rules! scalar_rotate {
    ($name:ident, $bits:literal) => {
        #[inline(always)]
        fn $name(word: u64) -> u64 {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "bmi2"))]
            {
                let result;
                // SAFETY: this build requires BMI2. RORX only reads a register.
                unsafe {
                    core::arch::asm!(
                        concat!("rorx {result}, {word}, ", stringify!($bits)),
                        result = lateout(reg) result, word = in(reg) word,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }
                result
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "bmi2")))]
            { word.rotate_right($bits) }
        }
    };
}

scalar_rotate!(ror14, 14);
scalar_rotate!(ror28, 28);

// The arguments rotate at each call. The two updates become the next round's
// a and e. Eight rounds restore the initial variable order.
macro_rules! round {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $word:expr) => {{
        let sum_e = ror14($e) ^ $e.rotate_right(18) ^ $e.rotate_right(41);
        let choose = $g ^ ($e & ($f ^ $g));
        let temp = $h
            .wrapping_add($word)
            .wrapping_add(sum_e)
            .wrapping_add(choose);
        let sum_a = ror28($a) ^ $a.rotate_right(34) ^ $a.rotate_right(39);
        let majority = ($a & $b) | ($c & ($a | $b));
        $d = $d.wrapping_add(temp);
        $h = temp.wrapping_add(sum_a).wrapping_add(majority);
    }};
}

macro_rules! round_pair {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $words:expr) => {{
        let words = $words;
        round!($a, $b, $c, $d, $e, $f, $g, $h, words[0]);
        round!($h, $a, $b, $c, $d, $e, $f, $g, words[1]);
    }};
}

macro_rules! sixteen_rounds {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $pair:ident) => {{
        round_pair!($a, $b, $c, $d, $e, $f, $g, $h, $pair!(0));
        round_pair!($g, $h, $a, $b, $c, $d, $e, $f, $pair!(1));
        round_pair!($e, $f, $g, $h, $a, $b, $c, $d, $pair!(2));
        round_pair!($c, $d, $e, $f, $g, $h, $a, $b, $pair!(3));
        round_pair!($a, $b, $c, $d, $e, $f, $g, $h, $pair!(4));
        round_pair!($g, $h, $a, $b, $c, $d, $e, $f, $pair!(5));
        round_pair!($e, $f, $g, $h, $a, $b, $c, $d, $pair!(6));
        round_pair!($c, $d, $e, $f, $g, $h, $a, $b, $pair!(7));
    }};
}

macro_rules! small_sigma0 {
    ($x:expr,$left:ident,$right:ident,$or:ident,$xor:ident) => {{
        let w15 = $x;
        $xor(
            $xor(
                $or($right(w15, 1), $left(w15, 63)),
                $or($right(w15, 8), $left(w15, 56)),
            ),
            $right(w15, 7),
        )
    }};
}

macro_rules! extend_pair {
    ($schedule:ident, $index:expr, $add:ident, $align:ident, $right:ident, $left:ident, $or:ident, $xor:ident) => {{
        let w16 = $schedule[$index];
        let w15 = $align($schedule[($index + 1) & 7], w16, 8);
        let w7 = $align($schedule[($index + 5) & 7], $schedule[($index + 4) & 7], 8);
        let w2 = $schedule[($index + 7) & 7];
        let sigma0 = small_sigma0!(w15, $left, $right, $or, $xor);
        let sigma1 = $xor(
            $xor(
                $or($right(w2, 19), $left(w2, 45)),
                $or($right(w2, 61), $left(w2, 3)),
            ),
            $right(w2, 6),
        );
        $add($add(w16, w7), $add(sigma0, sigma1))
    }};
}

// Both vector widths use the same FIPS recurrence. Each alignment is within
// a 128-bit lane, so the 256-bit version schedules two independent blocks.
macro_rules! scheduled_compression {
    ($name:ident($($saved:ident)?), $vector:ty, $zero:ident, $load:ident, $round_words:ident,
     $add:ident, $align:ident, $right:ident, $left:ident, $or:ident, $xor:ident) => {
        /// # Safety
        /// AVX2 is enabled. `input` points to the complete block(s) for this vector width.
        #[inline(always)]
        unsafe fn $name(state: &mut [u64; 8], input: *const u8, $($saved: &mut RoundPairs)?) {
            // SAFETY: the loads are in the specified block(s). Each constant
            // index stays within K512, and each vector store targets a local array.
            unsafe {
                let mut schedule: [$vector; 8] = [$zero(); 8];
                let mut initial = [[0; 2]; 8];
                for (index, (pair, words)) in schedule.iter_mut().zip(&mut initial).enumerate() {
                    *pair = $load(input.add(index * 16));
                    *words = $round_words(*pair, index $(, $saved)?);
                }

                let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

                macro_rules! initial_pair {
                    ($index:literal) => { initial[$index] };
                }
                sixteen_rounds!(a, b, c, d, e, f, g, h, initial_pair);

                for base in (8..PAIRS).step_by(8) {
                    macro_rules! next_pair {
                        ($index:literal) => {{
                            // For the next words t and t+1, each vector holds
                            // the corresponding pair of W terms from the recurrence.
                            let next = extend_pair!(schedule, $index, $add, $align, $right, $left, $or, $xor);
                            schedule[$index] = next;
                            $round_words(next, base + $index $(, $saved)?)
                        }};
                    }
                    sixteen_rounds!(a, b, c, d, e, f, g, h, next_pair);
                }
                feed_forward(state, [a, b, c, d, e, f, g, h]);
            }
        }
    };
}

// Inline these helpers into the AVX2 caller even with debug assertions on.
/// # Safety
/// AVX2 is enabled and `input` points to 16 readable bytes in each block.
#[inline(always)]
unsafe fn load_pair(input: *const u8) -> __m256i {
    // SAFETY: the two message loads and the fixed mask match the vector width.
    unsafe {
        let mask = _mm_loadu_si128(REVERSE_WORD_BYTES.as_ptr().cast());
        let low = _mm_loadu_si128(input.cast());
        let high = _mm_loadu_si128(input.add(BLOCK).cast());
        _mm256_shuffle_epi8(
            _mm256_set_m128i(high, low),
            _mm256_broadcastsi128_si256(mask),
        )
    }
}

/// # Safety
/// AVX2 is enabled and `index` is less than `PAIRS`.
#[inline(always)]
unsafe fn round_words_pair(pair: __m256i, index: usize, saved: &mut RoundPairs) -> [u64; 2] {
    // SAFETY: the index selects two constants and the local store fits 32 bytes.
    unsafe {
        let k = _mm_loadu_si128(K512.as_ptr().add(index * 2).cast());
        let sums = _mm256_add_epi64(pair, _mm256_broadcastsi128_si256(k));
        let mut words = [[0u64; 2]; 2];
        _mm256_storeu_si256(words.as_mut_ptr().cast(), sums);
        saved[index] = words[1];
        words[0]
    }
}

/// # Safety
/// AVX2 is enabled and `input` points to 16 readable bytes.
#[inline(always)]
unsafe fn load_one(input: *const u8) -> __m128i {
    // SAFETY: the message and fixed mask loads each read 16 bytes.
    unsafe {
        let mask = _mm_loadu_si128(REVERSE_WORD_BYTES.as_ptr().cast());
        _mm_shuffle_epi8(_mm_loadu_si128(input.cast()), mask)
    }
}

/// # Safety
/// AVX2 is enabled and `index` is less than `PAIRS`.
#[inline(always)]
unsafe fn round_words_one(pair: __m128i, index: usize) -> [u64; 2] {
    // SAFETY: the index selects two constants and the local store fits 16 bytes.
    unsafe {
        let k = _mm_loadu_si128(K512.as_ptr().add(index * 2).cast());
        let mut words = [0u64; 2];
        _mm_storeu_si128(words.as_mut_ptr().cast(), _mm_add_epi64(pair, k));
        words
    }
}

scheduled_compression!(
    first_of_pair(saved),
    __m256i,
    _mm256_setzero_si256,
    load_pair,
    round_words_pair,
    _mm256_add_epi64,
    _mm256_alignr_epi8,
    _mm256_srli_epi64,
    _mm256_slli_epi64,
    _mm256_or_si256,
    _mm256_xor_si256
);

scheduled_compression!(
    one(),
    __m128i,
    _mm_setzero_si128,
    load_one,
    round_words_one,
    _mm_add_epi64,
    _mm_alignr_epi8,
    _mm_srli_epi64,
    _mm_slli_epi64,
    _mm_or_si128,
    _mm_xor_si128
);

#[inline(always)]
fn feed_forward(state: &mut [u64; 8], result: [u64; 8]) {
    for (word, result) in state.iter_mut().zip(result) {
        *word = word.wrapping_add(result);
    }
}

#[inline(always)]
fn finish_pair(state: &mut [u64; 8], words: &RoundPairs) {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for steps in words.chunks_exact(4) {
        round_pair!(a, b, c, d, e, f, g, h, steps[0]);
        round_pair!(g, h, a, b, c, d, e, f, steps[1]);
        round_pair!(e, f, g, h, a, b, c, d, steps[2]);
        round_pair!(c, d, e, f, g, h, a, b, steps[3]);
    }
    feed_forward(state, [a, b, c, d, e, f, g, h]);
}

// Round inputs for the SHA-512-family padding block after 128 message bytes.
#[cfg(target_arch = "x86_64")]
static PAD128: RoundPairs = {
    let mut w = [0u64; 80];
    w[0] = 1 << 63;
    w[15] = 1024;
    let mut t = 16;
    while t < 80 {
        let x = w[t - 15];
        let y = w[t - 2];
        let s0 = x.rotate_right(1) ^ x.rotate_right(8) ^ (x >> 7);
        let s1 = y.rotate_right(19) ^ y.rotate_right(61) ^ (y >> 6);
        w[t] = w[t - 16]
            .wrapping_add(w[t - 7])
            .wrapping_add(s0)
            .wrapping_add(s1);
        t += 1;
    }
    let mut pairs = [[0; 2]; PAIRS];
    let mut t = 0;
    while t < 80 {
        pairs[t / 2][t % 2] = w[t].wrapping_add(K512[t]);
        t += 1;
    }
    pairs
};

/// # Safety
/// The CPU must support AVX2 and BMI2. The input is at most 111 bytes or exactly 128 bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
pub(super) unsafe fn short_bmi2(h: &mut [u64; 8], data: &[u8]) {
    if data.len() == BLOCK {
        // SAFETY: data contains exactly one complete block.
        unsafe {
            one(h, data.as_ptr());
        }
        finish_pair(h, &PAD128);
    } else {
        let mut block = [0; BLOCK];
        block[..data.len()].copy_from_slice(data);
        block[data.len()] = 0x80;
        block[BLOCK - 16..].copy_from_slice(&((data.len() as u128) * 8).to_be_bytes());
        // SAFETY: the local array contains the entire padded message.
        unsafe {
            one(h, block.as_ptr());
        }
    }
}

/// # Safety
/// The CPU must support AVX2 and BMI2. The message ends at a block boundary.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
pub(super) unsafe fn finish_aligned(h: &mut [u64; 8], bits: u128) {
    let mut pad = [0; BLOCK];
    pad[0] = 0x80;
    pad[BLOCK - 16..].copy_from_slice(&bits.to_be_bytes());
    // SAFETY: pad contains one complete block.
    unsafe { one(h, pad.as_ptr()) };
}

/// Compress each complete block in `data` into the chaining state.
///
/// # Safety
/// The CPU must support AVX2.
#[inline]
pub(crate) unsafe fn compress(state: &mut [u64; 8], data: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    if bmi2_available() {
        // SAFETY: detection established AVX2 and BMI2 for both compressors.
        let data = unsafe { bulk::compress(state, data) };
        if data.is_empty() {
            return;
        }
        // SAFETY: the caller established AVX2 and detection established BMI2.
        unsafe { compress_bmi2(state, data) };
        return;
    }

    // SAFETY: the caller established AVX2.
    unsafe { compress_avx2(state, data) };
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn bmi2_available() -> bool {
    #[cfg(target_feature = "bmi2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "bmi2"), feature = "std"))]
    {
        std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(all(not(target_feature = "bmi2"), not(feature = "std")))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn bulk_base<const I: usize>(ring: &[__m256i; 8]) -> __m256i {
    // SAFETY: the caller enables AVX2 and I selects one of the eight rows.
    unsafe {
        let w15 = _mm256_alignr_epi8::<8>(ring[(I + 1) & 7], ring[I]);
        let w7 = _mm256_alignr_epi8::<8>(ring[(I + 5) & 7], ring[(I + 4) & 7]);
        let sigma = small_sigma0!(
            w15,
            _mm256_slli_epi64,
            _mm256_srli_epi64,
            _mm256_or_si256,
            _mm256_xor_si256
        );
        _mm256_add_epi64(_mm256_add_epi64(ring[I], w7), sigma)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn bulk_words<const I: usize>(ring: &[__m256i; 8]) -> __m256i {
    // SAFETY: the bulk caller enables AVX2. All eight ring indices are fixed.
    unsafe {
        extend_pair!(
            ring,
            I,
            _mm256_add_epi64,
            _mm256_alignr_epi8,
            _mm256_srli_epi64,
            _mm256_slli_epi64,
            _mm256_or_si256,
            _mm256_xor_si256
        )
    }
}

#[cfg(target_arch = "x86_64")]
crate::x86_bulk::backend!(
    u64,
    80,
    2,
    4096,
    K512,
    REVERSE_WORD_BYTES,
    _mm256_add_epi64,
    "14",
    "18",
    "41",
    "28",
    "34",
    "39",
    "0,8,32,40,64,72,96,104",
    "cx_eight {a},{b},{c},{d},{e},{f},{g},{h},{t},{v},{x},{y}",
);

/// # Safety
/// The CPU must support AVX2 and BMI2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn compress_bmi2(state: &mut [u64; 8], data: &[u8]) {
    // SAFETY: the target features include AVX2. BMI2 lets the compiler use
    // non-destructive scalar rotates in the rounds.
    unsafe { compress_blocks(state, data) };
}

/// # Safety
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
unsafe fn compress_avx2(state: &mut [u64; 8], data: &[u8]) {
    // SAFETY: the target features include AVX2.
    unsafe { compress_blocks(state, data) };
}

/// # Safety
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn compress_blocks(state: &mut [u64; 8], mut data: &[u8]) {
    if (data.len() / BLOCK) & 1 != 0 {
        // SAFETY: an odd block count means there is a complete first block.
        unsafe { one(state, data.as_ptr()) };
        data = &data[BLOCK..];
    }
    let mut words = [[0u64; 2]; PAIRS];
    for pair in data.chunks_exact(2 * BLOCK) {
        // SAFETY: chunks_exact supplies two full blocks and AVX2 is enabled.
        unsafe { first_of_pair(state, pair.as_ptr(), &mut words) };
        finish_pair(state, &words);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha512::compress_soft;

    #[test]
    fn avx2_matches_portable_for_block_counts_and_alignments() {
        if !detected() {
            return;
        }

        const MAX_BLOCKS: usize = 97;
        let mut input = [0; MAX_BLOCKS * BLOCK + 31];
        let mut generator = 0x2127_2ed6_60fc_a97du64;
        for byte in &mut input {
            generator ^= generator << 13;
            generator ^= generator >> 7;
            generator ^= generator << 17;
            *byte = generator as u8;
        }

        for offset in 0..32 {
            for blocks in (0..=9)
                .chain(14..=20)
                .chain(30..=35)
                .chain([63, 64, 65, 66, 95, 96, MAX_BLOCKS])
            {
                let data = &input[offset..offset + blocks * BLOCK];
                let initial = crate::consts::H512.map(|word| word ^ offset as u64);
                let mut expected = initial;
                compress_soft(&mut expected, data);

                let mut avx2 = initial;
                // SAFETY: the test only runs when AVX2 is available.
                unsafe { compress_avx2(&mut avx2, data) };
                assert_eq!(avx2, expected, "AVX2, offset {offset}, blocks {blocks}");

                let mut dispatched = initial;
                // SAFETY: the test only runs when AVX2 is available.
                unsafe { compress(&mut dispatched, data) };
                assert_eq!(
                    dispatched, expected,
                    "dispatch, offset {offset}, blocks {blocks}"
                );
            }
        }
    }
}
