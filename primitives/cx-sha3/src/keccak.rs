//! `Keccak-f[1600]`, FIPS 202 §3.2. Lane (x, y) is stored at 5*y + x.

#[cfg(all(
    target_arch = "aarch64",
    target_pointer_width = "64",
    target_endian = "little",
    target_feature = "neon"
))]
pub(crate) mod armv8;
#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", target_feature = "avx2")
))]
pub(crate) mod avx2;
#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", target_feature = "avx2")
))]
pub(crate) mod avx512;

/// ι round constants (FIPS 202 §3.2.5).
static RC: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

pub(crate) fn f1600(state: &mut [u64; 25]) {
    #[cfg(all(
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    if armv8::detected() {
        // SAFETY: NEON is enabled and detection established SHA-3 support.
        return unsafe { armv8::permute(state, &[], 0) };
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_pointer_width = "64",
        any(feature = "std", target_feature = "avx2")
    ))]
    if absorb_blocks(state, &[], 0) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if bmi_detected() {
        // SAFETY: detection established both BMI features.
        return unsafe { f1600_bmi(state) };
    }
    f1600_fallback(state);
}

/// Absorb and permute whole `rate`-byte blocks, or permute once if there are none, with a
/// vector kernel. Returns `false`, having done nothing, if this CPU has none.
#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", target_feature = "avx2")
))]
#[inline]
#[must_use]
pub(crate) fn absorb_blocks(state: &mut [u64; 25], blocks: &[u8], rate: usize) -> bool {
    if avx512::detected() {
        // SAFETY: detection established AVX2, AVX-512F and AVX-512VL; callers pass whole blocks.
        unsafe { avx512::permute(state, blocks, rate) };
    } else if avx2::detected() {
        // SAFETY: detection established AVX2 and BMI1; callers pass whole blocks.
        unsafe { avx2::permute(state, blocks, rate) };
    } else {
        return false;
    }
    true
}

/// One-shot sponge with a vector kernel: `out` (32 or 64 bytes) from `data` padded with
/// `domain`. Returns `false`, having done nothing, if this CPU has none.
#[cfg(all(
    target_arch = "x86_64",
    target_pointer_width = "64",
    any(feature = "std", target_feature = "avx2")
))]
#[inline]
pub(crate) fn digest(data: &[u8], rate: usize, domain: u8, out: &mut [u8]) -> bool {
    debug_assert!(matches!(out.len(), 32 | 64));
    if avx512::detected() {
        // SAFETY: detection established AVX2, AVX-512F and AVX-512VL; the lengths are valid.
        unsafe { avx512::digest(data, rate, domain, out) };
    } else if avx2::detected() {
        // SAFETY: detection established AVX2 and BMI1; the lengths are valid.
        unsafe { avx2::digest(data, rate, domain, out) };
    } else {
        return false;
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn bmi_detected() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(target_feature = "bmi1", target_feature = "bmi2"))
    }
}

// The scalar round compiles to ANDN and RORX with BMI enabled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2")]
unsafe fn f1600_bmi(state: &mut [u64; 25]) {
    f1600_soft(state);
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
fn f1600_soft(state: &mut [u64; 25]) {
    for pair in RC.chunks_exact(2) {
        round(state, pair[0]);
        round(state, pair[1]);
    }
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
fn round(a: &mut [u64; 25], rc: u64) {
    let c: [u64; 5] = core::array::from_fn(|x| a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20]);
    let d: [u64; 5] = core::array::from_fn(|x| c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1));
    let input = *a;
    // Each χ row takes (source lane, left rotation) pairs from ρ and π.
    macro_rules! row {
        ($start:literal, $(($src:literal, $rot:literal)),+) => {{
            let b = [$((input[$src] ^ d[$src % 5]).rotate_left($rot)),+];
            for x in 0..5 {
                a[$start + x] = b[x] ^ (!b[(x+1)%5] & b[(x+2)%5]);
            }
        }};
    }
    row!(0, (0, 0), (6, 44), (12, 43), (18, 21), (24, 14));
    row!(5, (3, 28), (9, 20), (10, 3), (16, 45), (22, 61));
    row!(10, (1, 1), (7, 6), (13, 25), (19, 8), (20, 18));
    row!(15, (4, 27), (5, 36), (11, 10), (17, 15), (23, 56));
    row!(20, (2, 62), (8, 55), (14, 39), (15, 41), (21, 2));
    a[0] ^= rc;
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod aarch64;
#[cfg(target_arch = "aarch64")]
use aarch64::permute as f1600_fallback;
#[cfg(not(target_arch = "aarch64"))]
use f1600_soft as f1600_fallback;

#[cfg(test)]
mod tests {
    use super::f1600;

    // Coordinate form of FIPS 202 §3.2, independent of the two lane schedules.
    #[test]
    fn permutation_matches_coordinates() {
        let mut seed = 0x9e3779b97f4a7c15u64;
        for _ in 0..64 {
            let input = core::array::from_fn(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            });
            let mut reference = input;
            for &rc in &super::RC {
                let c: [u64; 5] =
                    core::array::from_fn(|x| (0..5).fold(0, |p, y| p ^ reference[5 * y + x]));
                for (i, lane) in reference.iter_mut().enumerate() {
                    *lane ^= c[(i + 4) % 5] ^ c[(i + 1) % 5].rotate_left(1);
                }
                let mut b = [0; 25];
                b[0] = reference[0];
                let (mut x, mut y) = (1, 0);
                for t in 0..24 {
                    let lane = reference[5 * y + x];
                    (x, y) = (y, (2 * x + 3 * y) % 5);
                    b[5 * y + x] = lane.rotate_left((t + 1) * (t + 2) / 2);
                }
                for (row, old) in reference.chunks_exact_mut(5).zip(b.chunks_exact(5)) {
                    for x in 0..5 {
                        row[x] = old[x] ^ (!old[(x + 1) % 5] & old[(x + 2) % 5]);
                    }
                }
                reference[0] ^= rc;
            }
            let mut soft = input;
            super::f1600_soft(&mut soft);
            assert_eq!(soft, reference);
            #[cfg(target_arch = "aarch64")]
            {
                let mut scalar = input;
                super::aarch64::permute(&mut scalar);
                assert_eq!(scalar, reference);
            }
            let mut dispatched = input;
            f1600(&mut dispatched);
            assert_eq!(dispatched, reference);
        }
    }

    // Every kernel this CPU can run against the portable rounds: one permutation, then whole
    // blocks at each rate and the one-shot sponge against a plain lane-wise sponge. Kernels are
    // tested wherever they run, whether or not this core selects them.
    #[cfg(any(
        all(
            target_arch = "x86_64",
            target_pointer_width = "64",
            any(feature = "std", target_feature = "avx2")
        ),
        all(
            target_arch = "aarch64",
            target_pointer_width = "64",
            target_endian = "little",
            target_feature = "neon"
        )
    ))]
    #[test]
    fn kernels_match_portable() {
        type Permute = unsafe fn(&mut [u64; 25], &[u8], usize);
        type Digest = unsafe fn(&[u8], usize, u8, &mut [u8]);
        let mut kernels: [Option<(Permute, Digest)>; 2] = [None, None];
        #[cfg(target_arch = "aarch64")]
        if super::armv8::supported() {
            kernels[0] = Some((super::armv8::permute, super::armv8::digest));
        }
        #[cfg(target_arch = "x86_64")]
        if super::avx2::supported() {
            kernels[0] = Some((super::avx2::permute, super::avx2::digest));
        }
        #[cfg(target_arch = "x86_64")]
        if super::avx512::detected() {
            kernels[1] = Some((super::avx512::permute, super::avx512::digest));
        }
        let mut seed = 0x243f6a8885a308d3u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let data: [u8; 700] = core::array::from_fn(|_| next() as u8);
        fn absorb(state: &mut [u64; 25], block: &[u8]) {
            for (lane, word) in state.iter_mut().zip(block.chunks_exact(8)) {
                *lane ^= u64::from_le_bytes(word.try_into().unwrap());
            }
            super::f1600_soft(state);
        }
        for (permute, digest) in kernels.into_iter().flatten() {
            let input: [u64; 25] = core::array::from_fn(|_| next());
            let (mut expected, mut actual) = (input, input);
            super::f1600_soft(&mut expected);
            // SAFETY: the CPU supports the kernel.
            unsafe { permute(&mut actual, &[], 0) };
            assert_eq!(actual, expected);
            for rate in [72, 136, 168] {
                for blocks in 1..=3 {
                    let (mut expected, mut actual) = (input, input);
                    for block in data[..blocks * rate].chunks_exact(rate) {
                        absorb(&mut expected, block);
                    }
                    // SAFETY: the CPU supports the kernel and the input is whole blocks.
                    unsafe { permute(&mut actual, &data[..blocks * rate], rate) };
                    assert_eq!(actual, expected, "rate {rate}, {blocks} blocks");
                }
                for len in (0..=data.len())
                    .step_by(7)
                    .chain([rate - 1, rate, rate + 1, 2 * rate])
                {
                    for domain in [0x06, 0x1f] {
                        let mut state = [0u64; 25];
                        let tail = len - len % rate;
                        for block in data[..tail].chunks_exact(rate) {
                            absorb(&mut state, block);
                        }
                        let mut last = [0u8; 168];
                        last[..len - tail].copy_from_slice(&data[tail..len]);
                        last[len - tail] ^= domain;
                        last[rate - 1] ^= 0x80;
                        absorb(&mut state, &last[..rate]);
                        let mut expected = [0u8; 64];
                        for (bytes, lane) in expected.chunks_exact_mut(8).zip(&state) {
                            bytes.copy_from_slice(&lane.to_le_bytes());
                        }
                        for outlen in [32, 64] {
                            let mut actual = [0xa5; 80];
                            let start = len % 16;
                            let end = start + outlen;
                            // SAFETY: the CPU supports the kernel; rate and output length are valid.
                            unsafe { digest(&data[..len], rate, domain, &mut actual[start..end]) };
                            assert_eq!(
                                actual[start..end],
                                expected[..outlen],
                                "rate {rate}, {len} bytes, output offset {start}"
                            );
                            assert!(actual[..start]
                                .iter()
                                .chain(&actual[end..])
                                .all(|&b| b == 0xa5));
                        }
                    }
                }
            }
        }
    }

    // KeccakCodePackage KAT: f1600 applied to the all-zero state, once and twice.
    #[test]
    fn f1600_zero_state() {
        let mut s = [0u64; 25];
        f1600(&mut s);
        assert_eq!(
            s,
            [
                0xF1258F7940E1DDE7,
                0x84D5CCF933C0478A,
                0xD598261EA65AA9EE,
                0xBD1547306F80494D,
                0x8B284E056253D057,
                0xFF97A42D7F8E6FD4,
                0x90FEE5A0A44647C4,
                0x8C5BDA0CD6192E76,
                0xAD30A6F71B19059C,
                0x30935AB7D08FFC64,
                0xEB5AA93F2317D635,
                0xA9A6E6260D712103,
                0x81A57C16DBCF555F,
                0x43B831CD0347C826,
                0x01F22F1A11A5569F,
                0x05E5635A21D9AE61,
                0x64BEFEF28CC970F2,
                0x613670957BC46611,
                0xB87C5A554FD00ECB,
                0x8C3EE88A1CCF32C8,
                0x940C7922AE3A2614,
                0x1841F924A2C509E4,
                0x16F53526E70465C2,
                0x75F644E97F30A13B,
                0xEAF1FF7B5CECA249,
            ]
        );
        f1600(&mut s);
        assert_eq!(
            s,
            [
                0x2D5C954DF96ECB3C,
                0x6A332CD07057B56D,
                0x093D8D1270D76B6C,
                0x8A20D9B25569D094,
                0x4F9C4F99E5E7F156,
                0xF957B9A2DA65FB38,
                0x85773DAE1275AF0D,
                0xFAF4F247C3D810F7,
                0x1F1B9EE6F79A8759,
                0xE4FECC0FEE98B425,
                0x68CE61B6B9CE68A1,
                0xDEEA66C4BA8F974F,
                0x33C43D836EAFB1F5,
                0xE00654042719DBD9,
                0x7CF8A9F009831265,
                0xFD5449A6BF174743,
                0x97DDAD33D8994B40,
                0x48EAD5FC5D0BE774,
                0xE3B8C8EE55B7B03C,
                0x91A0226E649E42E9,
                0x900E3129E7BADD7B,
                0x202A9EC5FAA3CCE8,
                0x5B3402464E1C3DB6,
                0x609F4E62A44C1059,
                0x20D06CD26A8FBF5C,
            ]
        );
    }
}
