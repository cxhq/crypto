//! HMAC-SHA256 (RFC 2104) and HKDF-SHA256 (RFC 5869).
//!
//! The optional `erase` feature wipes key buffers, keyed hash states and
//! intermediate keys on drop. The caller owns the inputs and outputs.

#![cfg_attr(not(feature = "std"), no_std)]

use cx_sha2::{Sha256, Sha256Midstate};

const B: usize = 64; // SHA-256 block size
const HLEN: usize = 32;
const MAX_OUTPUT_LEN: usize = 255 * HLEN;

#[cfg(feature = "erase")]
#[inline]
fn secret<const N: usize>(bytes: [u8; N]) -> cx_erase::Erasing<[u8; N]> {
    cx_erase::Erasing::new(bytes)
}

#[cfg(not(feature = "erase"))]
#[inline]
fn secret<const N: usize>(bytes: [u8; N]) -> [u8; N] {
    bytes
}

/// An HKDF PRK or output buffer has an invalid length.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InvalidLength;

/// SHA-256 states after absorbing HMAC's keyed inner and outer blocks.
///
/// Keeping these two states avoids rebuilding and compressing `ipad` and `opad` for
/// every HKDF output block.  A MAC operation clones the prepared states, so the keyed
/// context can be reused without carrying any message-dependent state between calls.
struct HmacSha256 {
    inner: Sha256Midstate,
    outer: Sha256Midstate,
}

impl HmacSha256 {
    fn new(key: &[u8]) -> Self {
        let mut k = secret([0u8; B]);
        if key.len() > B {
            k[..HLEN].copy_from_slice(&secret(Sha256::digest(key))[..]);
        } else {
            k[..key.len()].copy_from_slice(key);
        }
        let mut ipad = secret([0x36u8; B]);
        let mut opad = secret([0x5cu8; B]);
        for i in 0..B {
            ipad[i] ^= k[i];
            opad[i] ^= k[i];
        }

        let mut inner = Sha256::new();
        inner.update(&ipad[..]);
        let mut outer = Sha256::new();
        outer.update(&opad[..]);
        Self {
            inner: inner.midstate().unwrap(),
            outer: outer.midstate().unwrap(),
        }
    }

    /// Authenticate a message supplied as slices without joining them in a temporary
    /// allocation. HKDF uses this for `T(i-1) || info || i`.
    #[inline]
    fn mac(&self, parts: &[&[u8]]) -> [u8; HLEN] {
        if let Some(inner_hash) = self.inner.finalize_short_parts(parts) {
            return self
                .outer
                .finalize_short_parts(&[&secret(inner_hash)[..]])
                .expect("SHA-256 digest plus padding fits one block");
        }

        let mut inner = self.inner.hasher();
        for part in parts {
            inner.update(part);
        }
        let inner_hash = secret(inner.finalize());

        let mut outer = self.outer.hasher();
        outer.update(&inner_hash[..]);
        outer.finalize()
    }
}

/// HMAC-SHA256 of `msg` under `key`.
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; HLEN] {
    HmacSha256::new(key).mac(&[msg])
}

/// HKDF-Extract: condense `ikm` (with optional `salt`) into a pseudorandom key.
pub fn hkdf_extract(salt: &[u8], ikm: &[u8]) -> [u8; HLEN] {
    let zero = [0u8; HLEN];
    let salt = if salt.is_empty() { &zero[..] } else { salt };
    hmac_sha256(salt, ikm)
}

/// Fill `out` with key material bound to `info` from a strong pseudorandom key.
/// Use the output of [`hkdf_extract`] or another PRK of at least 32 bytes.
///
/// # Errors
///
/// Returns [`InvalidLength`] if `prk` is shorter than 32 bytes or `out` exceeds 8,160 bytes.
#[inline(never)] // ThinLTO inlining slows short expansions on Apple M4.
pub fn hkdf_expand(prk: &[u8], info: &[u8], out: &mut [u8]) -> Result<(), InvalidLength> {
    if prk.len() < HLEN || out.len() > MAX_OUTPUT_LEN {
        return Err(InvalidLength);
    }
    let hmac = HmacSha256::new(prk);
    let mut t = secret([0; HLEN]);

    for (block_index, block) in out.chunks_mut(HLEN).enumerate() {
        let counter = [(block_index + 1) as u8];
        t = secret(if block_index == 0 {
            // RFC 5869 defines T(0) as the empty string.
            hmac.mac(&[info, &counter])
        } else {
            hmac.mac(&[&t[..], info, &counter])
        });
        block.copy_from_slice(&t[..block.len()]);
    }
    Ok(())
}

/// HKDF (extract then expand): fill `out` using `salt`, `ikm`, and `info`.
///
/// # Errors
///
/// Returns [`InvalidLength`] if `out` exceeds 8,160 bytes.
pub fn hkdf(salt: &[u8], ikm: &[u8], info: &[u8], out: &mut [u8]) -> Result<(), InvalidLength> {
    if out.len() > MAX_OUTPUT_LEN {
        return Err(InvalidLength);
    }
    let prk = secret(hkdf_extract(salt, ikm));
    hkdf_expand(&prk[..], info, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    // RFC 4231 test case 2.
    #[test]
    fn hmac_rfc4231() {
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        let want = [
            0x5b, 0xdc, 0xc1, 0x46, 0xbf, 0x60, 0x75, 0x4e, 0x6a, 0x04, 0x24, 0x26, 0x08, 0x95,
            0x75, 0xc7, 0x5a, 0x00, 0x3f, 0x08, 0x9d, 0x27, 0x39, 0x83, 0x9d, 0xec, 0x58, 0xb9,
            0x64, 0xec, 0x38, 0x43,
        ];
        assert_eq!(mac, want);
    }

    // RFC 5869 test case 1.
    #[test]
    fn hkdf_rfc5869() {
        let ikm = [0x0b; 22];
        let salt: [u8; 13] = core::array::from_fn(|i| i as u8);
        let info: [u8; 10] = core::array::from_fn(|i| 0xf0 + i as u8);
        let prk = hkdf_extract(&salt, &ikm);
        assert_eq!(
            prk,
            [
                0x07, 0x77, 0x09, 0x36, 0x2c, 0x2e, 0x32, 0xdf, 0x0d, 0xdc, 0x3f, 0x0d, 0xc4, 0x7b,
                0xba, 0x63, 0x90, 0xb6, 0xc7, 0x3b, 0xb5, 0x0f, 0x9c, 0x31, 0x22, 0xec, 0x84, 0x4a,
                0xd7, 0xc2, 0xb3, 0xe5
            ]
        );
        let mut okm = [0; 42];
        hkdf_expand(&prk, &info, &mut okm).unwrap();
        let want = [
            0x3c, 0xb2, 0x5f, 0x25, 0xfa, 0xac, 0xd5, 0x7a, 0x90, 0x43, 0x4f, 0x64, 0xd0, 0x36,
            0x2f, 0x2a, 0x2d, 0x2d, 0x0a, 0x90, 0xcf, 0x1a, 0x5a, 0x4c, 0x5d, 0xb0, 0x2d, 0x56,
            0xec, 0xc4, 0xc5, 0xbf, 0x34, 0x00, 0x72, 0x08, 0xd5, 0xb8, 0x87, 0x18, 0x58, 0x65,
        ];
        assert_eq!(okm, want);
    }

    // RFC 4231 test case 6: key longer than the block size, so `hmac_sha256` takes the
    // hash-the-key branch (previously untested).
    #[test]
    fn hmac_rfc4231_long_key() {
        let mac = hmac_sha256(
            &[0xaa; 131],
            b"Test Using Larger Than Block-Size Key - Hash Key First",
        );
        let want = [
            0x60, 0xe4, 0x31, 0x59, 0x1e, 0xe0, 0xb6, 0x7f, 0x0d, 0x8a, 0x26, 0xaa, 0xcb, 0xf5,
            0xb7, 0x7f, 0x8e, 0x0b, 0xc6, 0x21, 0x37, 0x28, 0xc5, 0x14, 0x05, 0x46, 0x04, 0x0f,
            0x0e, 0xe3, 0x7f, 0x54,
        ];
        assert_eq!(mac, want);
    }

    // RFC 5869 test case 3: empty salt and empty info, exercising the zero-salt path.
    #[test]
    fn hkdf_rfc5869_empty_salt_and_info() {
        let ikm = [0x0b; 22];
        let prk = hkdf_extract(&[], &ikm);
        assert_eq!(
            prk,
            [
                0x19, 0xef, 0x24, 0xa3, 0x2c, 0x71, 0x7b, 0x16, 0x7f, 0x33, 0xa9, 0x1d, 0x6f, 0x64,
                0x8b, 0xdf, 0x96, 0x59, 0x67, 0x76, 0xaf, 0xdb, 0x63, 0x77, 0xac, 0x43, 0x4c, 0x1c,
                0x29, 0x3c, 0xcb, 0x04
            ]
        );
        let mut okm = [0; 42];
        hkdf(&[], &ikm, &[], &mut okm).unwrap();
        let want = [
            0x8d, 0xa4, 0xe7, 0x75, 0xa5, 0x63, 0xc1, 0x8f, 0x71, 0x5f, 0x80, 0x2a, 0x06, 0x3c,
            0x5a, 0x31, 0xb8, 0xa1, 0x1f, 0x5c, 0x5e, 0xe1, 0x87, 0x9e, 0xc3, 0x45, 0x4e, 0x5f,
            0x3c, 0x73, 0x8d, 0x2d, 0x9d, 0x20, 0x13, 0x95, 0xfa, 0xa4, 0xb6, 0x1a, 0x96, 0xc8,
        ];
        assert_eq!(okm, want);
    }

    // Known answers generated independently with Python's hmac.digest.
    #[test]
    fn hmac_key_and_padding_boundaries() {
        let cases = [
            (
                64,
                55,
                [
                    0xa1, 0x6e, 0xd0, 0x22, 0x3f, 0x9d, 0x2d, 0x80, 0x8b, 0x8a, 0x00, 0x51, 0x3e,
                    0x76, 0x8a, 0xe1, 0xd5, 0x59, 0xb3, 0x7c, 0xd1, 0xa2, 0xc8, 0xb5, 0x6e, 0x7e,
                    0x2c, 0xca, 0x70, 0x50, 0xd2, 0x3c,
                ],
            ),
            (
                64,
                56,
                [
                    0xd9, 0xcc, 0x50, 0x2e, 0x8a, 0x5e, 0x37, 0xec, 0xe8, 0xd6, 0x15, 0x51, 0x3e,
                    0xe7, 0x44, 0xb6, 0x9f, 0xcd, 0x81, 0x3a, 0x4d, 0x1e, 0x74, 0xab, 0x29, 0xdc,
                    0x68, 0xe7, 0x01, 0x75, 0xe8, 0x85,
                ],
            ),
            (
                65,
                55,
                [
                    0xb5, 0x86, 0x57, 0x77, 0x7b, 0xb7, 0x24, 0xd1, 0xc5, 0x19, 0x3d, 0xab, 0x31,
                    0xca, 0xa1, 0x56, 0x06, 0x60, 0x64, 0x70, 0xed, 0xd4, 0xe4, 0xc1, 0x3a, 0x01,
                    0xe9, 0x05, 0xfd, 0x24, 0x7e, 0x9f,
                ],
            ),
            (
                65,
                56,
                [
                    0x07, 0x1b, 0xd0, 0x8e, 0x4a, 0xf8, 0x13, 0x6a, 0xc6, 0xa2, 0x0f, 0x70, 0x9b,
                    0x8d, 0x2a, 0x5e, 0x61, 0x9d, 0x57, 0x1b, 0x59, 0xfd, 0x43, 0x64, 0x91, 0xa0,
                    0x67, 0x11, 0x1f, 0x6a, 0x01, 0x32,
                ],
            ),
        ];
        for (key_len, msg_len, want) in cases {
            let key = [0xaa; 65];
            let msg = [0xcd; 56];
            assert_eq!(hmac_sha256(&key[..key_len], &msg[..msg_len]), want);
        }
    }

    // The first block absorbs info and a counter. The second also absorbs the first block.
    // The expected second blocks were derived with Python's hmac.digest.
    #[test]
    fn hkdf_info_padding_boundaries() {
        let cases = [
            (
                22,
                [
                    0x11, 0x11, 0x86, 0x4c, 0x1b, 0x39, 0xfb, 0x67, 0xa8, 0x40, 0x56, 0x6f, 0x2d,
                    0x14, 0xa4, 0xcc, 0x59, 0x25, 0xec, 0x2b, 0x25, 0x2a, 0x68, 0x71, 0x21, 0x3a,
                    0x5c, 0xe7, 0xdb, 0x34, 0x9c, 0x4c,
                ],
            ),
            (
                23,
                [
                    0x27, 0xdb, 0xd3, 0xd0, 0x8e, 0x74, 0xc8, 0x90, 0x41, 0x23, 0x92, 0xde, 0xdf,
                    0x91, 0xa4, 0xf2, 0x8e, 0x17, 0x7f, 0xff, 0x5c, 0x1f, 0x85, 0xf3, 0x23, 0x44,
                    0xd4, 0xcd, 0x1d, 0x36, 0x5c, 0xeb,
                ],
            ),
            (
                54,
                [
                    0x75, 0xff, 0x80, 0xc1, 0x8e, 0x24, 0x77, 0xcc, 0xac, 0x3b, 0x8b, 0x64, 0x51,
                    0x33, 0xd1, 0x27, 0xab, 0xa3, 0x18, 0xfe, 0x1b, 0x49, 0x73, 0xc2, 0x57, 0x7f,
                    0x03, 0x57, 0x6b, 0x49, 0x49, 0xde,
                ],
            ),
            (
                55,
                [
                    0x5a, 0x1d, 0x55, 0x4c, 0x48, 0xb1, 0xdf, 0x8a, 0xe9, 0x3c, 0x8b, 0x2e, 0x0a,
                    0x1f, 0xcb, 0x14, 0xe9, 0x9d, 0x95, 0xba, 0xc9, 0xad, 0x24, 0xdc, 0xb6, 0x8c,
                    0x37, 0xac, 0xb4, 0xbb, 0x6f, 0x17,
                ],
            ),
        ];
        for (info_len, want) in cases {
            let mut okm = [0; 2 * HLEN];
            hkdf_expand(&[0x0b; HLEN], &[0x55; 55][..info_len], &mut okm).unwrap();
            assert_eq!(okm[HLEN..], want, "info={info_len}");
        }
    }

    #[test]
    fn hkdf_expand_at_documented_maximum() {
        let prk = hkdf_extract(b"salt", b"ikm");
        let mut okm = [0; MAX_OUTPUT_LEN];
        hkdf_expand(&prk, b"info", &mut okm).unwrap();
        // Block 255 from the same Python HMAC reference.
        let want = [
            0xf1, 0x0b, 0xe4, 0xd8, 0x13, 0xd4, 0x64, 0x70, 0x01, 0x09, 0x6e, 0x6c, 0x6e, 0xfc,
            0xa3, 0x6a, 0x7e, 0xc4, 0x9a, 0x08, 0x91, 0x5e, 0x6f, 0x50, 0xd1, 0x6f, 0xec, 0xad,
            0x12, 0xb8, 0xe8, 0xb9,
        ];
        assert_eq!(okm[254 * HLEN..], want);
    }

    // Expected outputs generated independently with Python's hmac.digest.
    #[test]
    fn hkdf_expand_with_longer_prks() {
        let prk: [u8; 80] = core::array::from_fn(|i| i as u8);
        let cases = [
            (
                48,
                [
                    0x45, 0x48, 0x0c, 0x34, 0xa7, 0xe0, 0x6a, 0x2e, 0x5f, 0xb9, 0x35, 0xb1, 0xb6,
                    0xa5, 0x3e, 0x1e, 0xc7, 0x18, 0xda, 0xc2, 0x66, 0xd9, 0xa2, 0xb7, 0x89, 0x4f,
                    0x23, 0x9b, 0x13, 0x4c, 0xd1, 0x4c, 0xc6, 0xcd, 0x4a, 0xa3, 0x6c, 0x9b, 0x72,
                    0x1f, 0x7c, 0x4a,
                ],
            ),
            (
                80,
                [
                    0x11, 0x2c, 0xbf, 0x0a, 0x83, 0x2a, 0x38, 0x77, 0xf7, 0x0a, 0x26, 0x5e, 0xb2,
                    0x8f, 0xf3, 0xa9, 0x86, 0xd6, 0x04, 0x2b, 0x6b, 0x5e, 0x58, 0xf8, 0x8e, 0x55,
                    0x59, 0x92, 0x9c, 0x8a, 0xeb, 0x8b, 0xbd, 0x22, 0xdf, 0x41, 0x40, 0xc3, 0x04,
                    0x19, 0x45, 0x71,
                ],
            ),
        ];
        for (len, want) in cases {
            let mut okm = [0; 42];
            hkdf_expand(&prk[..len], b"context", &mut okm).unwrap();
            assert_eq!(okm, want, "prk length {len}");
        }
    }

    #[test]
    fn hkdf_rejects_invalid_lengths_without_writing() {
        let mut small_out = [0xa5; HLEN];
        assert_eq!(
            hkdf_expand(&[0; HLEN - 1], &[], &mut small_out),
            Err(InvalidLength)
        );
        assert_eq!(small_out, [0xa5; HLEN]);

        let mut out = [0xa5; MAX_OUTPUT_LEN + 1];
        assert_eq!(hkdf_expand(&[0; HLEN], &[], &mut out), Err(InvalidLength));
        assert!(out.iter().all(|&byte| byte == 0xa5));
        assert_eq!(hkdf(&[], &[], &[], &mut out), Err(InvalidLength));
        assert!(out.iter().all(|&byte| byte == 0xa5));
    }

    #[test]
    fn hkdf_expand_stack_and_segmented_paths_match_concatenation() {
        const MAX_INFO_LEN: usize = 129;

        fn reference(prk: &[u8; HLEN], info: &[u8], out: &mut [u8]) {
            let mut message = [0; HLEN + MAX_INFO_LEN + 1];
            let mut previous_len = 0;
            for (index, block) in out.chunks_mut(HLEN).enumerate() {
                let end = previous_len + info.len();
                message[previous_len..end].copy_from_slice(info);
                message[end] = (index + 1) as u8;
                let tag = hmac_sha256(prk, &message[..=end]);
                block.copy_from_slice(&tag[..block.len()]);
                message[..HLEN].copy_from_slice(&tag);
                previous_len = HLEN;
            }
        }

        let prk = hkdf_extract(b"path-test-salt", b"path-test-ikm");
        let info: [u8; MAX_INFO_LEN] = core::array::from_fn(|i| (i * 37 + 11) as u8);
        for info_len in [0, 16, 31, 32, 33, 63, 64, 65, MAX_INFO_LEN] {
            let info = &info[..info_len];
            for len in [0, 1, 32, 33, 96] {
                let mut output = [0xa5; 3 * HLEN];
                let mut expected = [0; 3 * HLEN];
                reference(&prk, info, &mut expected[..len]);
                hkdf_expand(&prk, info, &mut output[..len]).unwrap();
                assert_eq!(output[..len], expected[..len], "info={info_len}, len={len}",);
                assert!(output[len..].iter().all(|&byte| byte == 0xa5));
            }
        }
    }
}
