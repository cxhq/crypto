const BITS: u32 = 26;
pub(crate) const MASK: u64 = (1 << BITS) - 1;

pub(crate) fn split([lo, hi, top]: [u64; 3]) -> [u64; 5] {
    [
        lo & MASK,
        (lo >> 26) & MASK,
        ((lo >> 52) | (hi << 12)) & MASK,
        (hi >> 14) & MASK,
        (hi >> 40) | (top << 24),
    ]
}

fn carry(mut limbs: [u64; 5]) -> [u64; 5] {
    // At entry each limb is smaller than 43 * 2^52. After the first pass
    // only limb zero can be wider than 26 bits, and it is below 221 * 2^26.
    // The second pass can send at most one carry past limb one, leaving
    // limb zero at most MASK + 5. If the third pass wraps again, limb
    // zero is at most four before that final addition.
    for _ in 0..3 {
        for i in 0..4 {
            limbs[i + 1] += limbs[i] >> BITS;
            limbs[i] &= MASK;
        }
        let top = limbs[4] >> BITS;
        limbs[4] &= MASK;
        limbs[0] += 5 * top;
    }
    limbs
}

pub(crate) fn join(limbs: [u64; 5]) -> [u64; 3] {
    let [a, b, c, d, e] = carry(limbs);
    [
        a | (b << 26) | (c << 52),
        (c >> 12) | (d << 14) | (e << 40),
        e >> 24,
    ]
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
pub(crate) fn square([a, b, c, d, e]: [u64; 5]) -> [u64; 5] {
    // Collect the symmetric terms and fold at x^5 = 5, where x = 2^26.
    carry([
        a * a + 10 * (b * e + c * d),
        2 * a * b + 10 * c * e + 5 * d * d,
        2 * a * c + b * b + 10 * d * e,
        2 * (a * d + b * c) + 5 * e * e,
        2 * (a * e + b * d) + c * c,
    ])
}

// The vector recurrence uses r^N. The last multiply instead weights lane i
// by r^(N-i), so a horizontal sum recovers the sequential block recurrence.
pub(crate) fn powers<const N: usize>(r: [u64; 2]) -> [[u64; 5]; N] {
    let r = split([r[0], r[1], 0]);
    let mut powers = [r; N];
    for n in 1..N {
        let a = powers[n - 1];
        let mut d = [0; 5];
        for i in 0..5 {
            for j in 0..=i {
                d[i] += a[j] * r[i - j];
            }
            for j in i + 1..5 {
                d[i] += a[j] * (5 * r[5 + i - j]);
            }
        }
        powers[n] = carry(d);
    }
    powers
}
