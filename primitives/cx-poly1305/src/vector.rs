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
    // The four-lane horizontal sum is below 172 * 2^52 per limb. After the first pass
    // only limb zero can be wider than 26 bits, and it is below 866 * 2^26.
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

#[cfg(any(target_pointer_width = "64", target_arch = "aarch64"))]
pub(crate) fn square_columns([a, b, c, d, e]: [u64; 5]) -> [u64; 5] {
    // Collect the symmetric terms and fold at x^5 = 5, where x = 2^26.
    [
        a * a + 10 * (b * e + c * d),
        2 * a * b + 10 * c * e + 5 * d * d,
        2 * a * c + b * b + 10 * d * e,
        2 * (a * d + b * c) + 5 * e * e,
        2 * (a * e + b * d) + c * c,
    ]
}

/// Product in radix 2^26, with x^5 = 5.
// Outlining the seven products in AVX-512 key setup costs 60 ns on the 8275CL.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn product(a: [u64; 5], b: [u64; 5]) -> [u64; 5] {
    let mut d = [0; 5];
    for i in 0..5 {
        for j in 0..=i {
            d[i] += a[j] * b[i - j];
        }
        for j in i + 1..5 {
            d[i] += a[j] * (5 * b[5 + i - j]);
        }
    }
    carry(d)
}

// Since the clamped high word is divisible by four, its product above
// bit 128 folds into the low word with the integer multiplier 5*r1/4.
pub(crate) fn powers4(r: [u64; 2]) -> [[u64; 5]; 4] {
    let [r0, r1] = r;
    let scaled = r1 + (r1 >> 2);
    let advance = |[lo, hi, top]: [u64; 3]| {
        // r0,r1 < 2^60 and top <= 4, so both columns fit u128.
        let a = u128::from(lo) * u128::from(r0) + u128::from(hi) * u128::from(scaled);
        let b = u128::from(lo) * u128::from(r1)
            + u128::from(hi) * u128::from(r0)
            + (a >> 64)
            + u128::from(top * scaled);
        let c = top * r0 + (b >> 64) as u64;
        let low = u128::from(a as u64) | (b << 64);
        let (low, carry) = low.overflowing_add(u128::from(5 * (c >> 2)));
        [low as u64, (low >> 64) as u64, (c & 3) + u64::from(carry)]
    };

    let mut words = [[r0, r1, 0]; 4];
    for i in 1..4 {
        words[i] = advance(words[i - 1]);
    }
    // If top reaches four, the preceding u128 wrap left less than 2^64 - 5.
    words.map(|[lo, hi, top]| split([lo + 5 * (top >> 2), hi, top & 3]))
}

// Powers of r^4 for a batch, using the symmetry of the even powers.
#[cfg(any(target_pointer_width = "64", target_arch = "aarch64"))]
pub(crate) fn strides<const N: usize>(r4: [u64; 5]) -> [[u64; 5]; N] {
    let mut result = [r4; N];
    for n in 2..=N {
        result[n - 1] = if n % 2 == 0 {
            square(result[n / 2 - 1])
        } else {
            product(result[n - 2], r4)
        };
    }
    result
}

#[cfg(target_arch = "x86_64")]
// The vector recurrence uses r^N. The last multiply instead weights lane i
// by r^(N-i), so a horizontal sum recovers the sequential block recurrence.
pub(crate) fn powers<const N: usize>(r: [u64; 2]) -> [[u64; 5]; N] {
    let r = split([r[0], r[1], 0]);
    let mut powers = [r; N];
    for n in 1..N {
        powers[n] = product(powers[n - 1], r);
    }
    powers
}

#[cfg(any(target_pointer_width = "64", target_arch = "aarch64"))]
fn square(a: [u64; 5]) -> [u64; 5] {
    carry(square_columns(a))
}
