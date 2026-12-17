use super::*;

fn matches_scalar(group_size: usize, kernel: unsafe fn(&mut [u64; 3], [u64; 2], &[u8])) {
    #[repr(align(16))]
    struct Aligned([u8; 131 * 128 + 19]);

    let key = core::array::from_fn(|i| (93 * i + 19) as u8);
    let data = Aligned(core::array::from_fn(|i| (i * 181 + i / 13) as u8));

    for offset in 0..4 {
        let (prefix, rest) = data.0[offset..].split_at(16);
        // AVX2 starts batching at 128 groups. Cover every remainder after the first group.
        for groups in [1, 2, 3, 5, 17, 31, 32, 33, 64, 65, 127, 128, 129, 130, 131] {
            let blocks = &rest[..groups * group_size];
            let mut mac = Poly1305::new(&key);
            mac.update(prefix);
            // SAFETY: the caller checked CPU features, and blocks contains whole groups.
            unsafe { kernel(&mut mac.h, mac.r, blocks) };
            mac.update(&data.0[..3]);

            let mut scalar = Poly1305::new(&key);
            scalar.blocks_scalar(prefix, false);
            scalar.blocks_scalar(blocks, false);
            scalar.update(&data.0[..3]);
            assert_eq!(
                mac.finalize(),
                scalar.finalize(),
                "offset {offset}, {groups} groups"
            );
        }
    }
}

#[test]
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn avx2_groups() {
    if avx2::is_available() {
        matches_scalar(avx2::BLOCK_BYTES, avx2::full_blocks);
    }
}

#[test]
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
fn neon_groups() {
    matches_scalar(neon::BLOCK_BYTES, neon::full_blocks);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx512_groups() {
    if avx512::is_available() {
        matches_scalar(avx512::BLOCK_BYTES, avx512::full_blocks);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn ifma_groups() {
    if ifma::available() {
        matches_scalar(ifma::BLOCK_BYTES, ifma::full_blocks);
    }
}
