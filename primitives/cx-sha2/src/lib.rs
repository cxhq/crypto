#![cfg_attr(not(feature = "std"), no_std)]
//! SHA-256, SHA-384, and SHA-512 from FIPS 180-4.
//!
//! Compression uses no message-dependent table lookups or branches. SHA-256
//! uses SHA-NI or, on x86-64, AVX2/BMI2. SHA-384/512 use AVX2/BMI2 on x86-64,
//! and with `std` AVX-512 on AMD family 1Ah (measured on Zen 5).
//! On little-endian AArch64 with NEON, the hardware paths use the corresponding
//! SHA instructions.
//! The `std` feature enables runtime CPU detection. Without it, target features
//! select the backends and no CPUID is read.
//!
//! SHA-256 accepts messages shorter than 2⁶¹ bytes. SHA-384 and SHA-512
//! accept messages shorter than 2¹²⁵ bytes (FIPS 180-4 §5.1). Longer input is
//! not rejected: the length in the padding wraps.
//!
//! The optional `erase` feature wipes buffered input, chaining values and
//! midstates on drop. It cannot cover registers or temporary copies.
//!
//! ```
//! use cx_sha2::Sha256;
//!
//! let mut hash = Sha256::new();
//! hash.update(b"ab");
//! hash.update(b"c");
//! assert_eq!(hash.finalize(), Sha256::digest(b"abc"));
//! ```

mod consts;
mod sha256;
mod sha512;
mod soft;

use consts::{H384, H512};
use sha256::State256;
use sha512::State512;

/// SHA-256 → 32 bytes.
#[derive(Clone)]
pub struct Sha256 {
    state: State256,
}

/// Compact SHA-256 state after a whole number of compression blocks.
///
/// Reuse this snapshot to hash several suffixes after the same prefix, such as
/// HMAC's padded keys. A snapshot of a secret prefix is as secret as the prefix.
#[derive(Clone)]
pub struct Sha256Midstate {
    h: [u32; 8],
    total: u64,
}

#[cfg(feature = "erase")]
impl Drop for Sha256Midstate {
    fn drop(&mut self) {
        use cx_erase::Erase;
        self.h.erase();
        self.total.erase();
    }
}

impl Sha256Midstate {
    /// Resume ordinary streaming from this block boundary.
    #[inline]
    pub fn hasher(&self) -> Sha256 {
        Sha256 {
            state: State256::from_midstate(self.h, self.total),
        }
    }

    /// Hash a segmented suffix. Returns `None` if its total length exceeds 55 bytes.
    #[inline]
    pub fn finalize_short_parts(&self, parts: &[&[u8]]) -> Option<[u8; 32]> {
        State256::finalize_midstate_parts(&self.h, self.total, parts)
    }
}

impl Default for Sha256 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// A fresh hasher.
    #[inline]
    pub fn new() -> Self {
        Self {
            state: State256::new(),
        }
    }

    /// Absorb more input.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        self.state.update(data);
    }

    /// Consume the hasher and produce the digest.
    #[inline]
    pub fn finalize(self) -> [u8; 32] {
        self.state.finalize()
    }

    /// Capture the chaining state. Returns `None` unless the input ends on a 64-byte boundary.
    #[inline]
    pub fn midstate(&self) -> Option<Sha256Midstate> {
        self.state
            .midstate()
            .map(|(h, total)| Sha256Midstate { h, total })
    }

    /// One-shot digest of `data`.
    #[inline]
    pub fn digest(data: &[u8]) -> [u8; 32] {
        State256::digest(data)
    }
}

// SHA-384 and SHA-512 share compression and use different initial states.
macro_rules! sha512_hash {
    ($(#[$m:meta])* $name:ident, $iv:expr, $len:literal) => {
        $(#[$m])*
        #[derive(Clone)]
        pub struct $name {
            state: State512,
        }

        impl Default for $name {
            #[inline]
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// A fresh hasher.
            #[inline]
            pub fn new() -> Self {
                Self { state: State512::new($iv) }
            }

            /// Absorb more input.
            #[inline]
            pub fn update(&mut self, data: &[u8]) {
                self.state.update(data);
            }

            /// Consume the hasher and produce the digest.
            #[inline]
            pub fn finalize(self) -> [u8; $len] {
                let full = self.state.finalize();
                let mut out = [0u8; $len];
                out.copy_from_slice(&full[..$len]);
                out
            }

            /// One-shot digest of `data`.
            #[inline]
            pub fn digest(data: &[u8]) -> [u8; $len] {
                let full = State512::digest($iv, data);
                let mut out = [0u8; $len];
                out.copy_from_slice(&full[..$len]);
                out
            }
        }
    };
}

sha512_hash!(/// SHA-384 → 48 bytes.
    Sha384, H384, 48);
sha512_hash!(/// SHA-512 → 64 bytes.
    Sha512, H512, 64);

// The state may hold key material, so `Debug` shows only the type.
macro_rules! redacted_debug {
    ($($name:ident),*) => {$(
        impl core::fmt::Debug for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct(stringify!($name)).finish_non_exhaustive()
            }
        }
    )*};
}

redacted_debug!(Sha256, Sha256Midstate, Sha384, Sha512);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_shows_no_state() {
        extern crate std;
        let mut hash = Sha256::new();
        hash.update(&[0x5a; 64]);
        let midstate = hash.midstate().unwrap();
        assert_eq!(std::format!("{hash:?}"), "Sha256 { .. }");
        assert_eq!(std::format!("{midstate:?}"), "Sha256Midstate { .. }");
        assert_eq!(std::format!("{:?}", Sha384::new()), "Sha384 { .. }");
        assert_eq!(std::format!("{:?}", Sha512::new()), "Sha512 { .. }");
    }

    // Test vectors: NIST FIPS 180-4 (Secure Hash Standard) + NIST CSRC example values.
    // https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.180-4.pdf
    // https://csrc.nist.gov/projects/cryptographic-standards-and-guidelines/example-values

    #[test]
    fn sha256_abc() {
        assert_eq!(
            Sha256::digest(b"abc"),
            hex(b"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        );
    }

    #[test]
    fn empty_string() {
        assert_eq!(
            Sha256::digest(b""),
            hex(b"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        );
        assert_eq!(
            Sha384::digest(b"").as_slice(),
            hex::<48>(b"38b060a751ac96384cd9327eb1b1e36a21fdb71114be07434c0cc7bf63f6e1da274edebfe76f65fbd51ad2f14898b95b").as_slice(),
        );
        assert_eq!(
            Sha512::digest(b"").as_slice(),
            hex::<64>(b"cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e").as_slice(),
        );
    }

    #[test]
    fn sha384_abc() {
        assert_eq!(
            Sha384::digest(b"abc").as_slice(),
            hex::<48>(b"cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"),
        );
    }

    #[test]
    fn sha512_abc() {
        assert_eq!(
            Sha512::digest(b"abc").as_slice(),
            hex::<64>(b"ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"),
        );
    }

    // This 448-bit message requires a second block for its padding.
    #[test]
    fn sha256_two_block() {
        assert_eq!(
            Sha256::digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            hex(b"248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
        );
    }

    #[test]
    fn sha512_two_block() {
        assert_eq!(
            Sha512::digest(b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu").as_slice(),
            hex::<64>(b"8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909").as_slice(),
        );
    }

    #[test]
    fn streaming_across_blocks_and_padding_boundaries() {
        use sha2::Digest;
        let msg = core::array::from_fn::<_, 517, _>(|i| (i * 43 + i / 17) as u8);
        for len in [55, 56, 63, 64, 111, 112, 127, 128, 191, 192, 255, 256, 517] {
            let input = &msg[..len];
            let expected256 = sha2::Sha256::digest(input);
            let expected384 = sha2::Sha384::digest(input);
            let expected512 = sha2::Sha512::digest(input);
            for first in [1, 7, 63, 64, 127, 128].into_iter().filter(|&n| n <= len) {
                let (mut h256, mut h384, mut h512) = (Sha256::new(), Sha384::new(), Sha512::new());
                for part in [&input[..first], &[], &input[first..], &[]] {
                    h256.update(part);
                    h384.update(part);
                    h512.update(part);
                }
                assert_eq!(h256.finalize().as_slice(), expected256.as_slice());
                assert_eq!(h384.finalize().as_slice(), expected384.as_slice());
                assert_eq!(h512.finalize().as_slice(), expected512.as_slice());
            }
        }
    }

    #[test]
    fn midstate_requires_a_block_boundary() {
        let data = [0x93; 128];
        let mut h = Sha256::new();
        assert!(h.midstate().is_some());
        h.update(&data[..1]);
        assert!(h.midstate().is_none());
        h.update(&data[1..64]);
        let boundary = h.midstate().unwrap();
        h.update(&data[64..65]);
        assert!(h.midstate().is_none());
        h.update(&data[65..]);
        let mut resumed = boundary.hasher();
        resumed.update(&data[64..]);
        assert_eq!(resumed.finalize(), h.finalize());
    }

    #[test]
    fn sha256_midstate_short_finalize_and_resume_match_streaming() {
        let prefix = [0x5au8; 64];
        let data = core::array::from_fn::<_, 130, _>(|i| (i as u8).wrapping_mul(37));
        let mut base = Sha256::new();
        base.update(&prefix);
        let midstate = base.midstate().unwrap();

        for len in 0..=55 {
            for split in [0, len / 2, len] {
                let parts = [&data[..split], &data[split..len]];
                let mut reference = base.clone();
                for part in parts {
                    reference.update(part);
                }
                assert_eq!(
                    midstate.finalize_short_parts(&parts).unwrap(),
                    reference.finalize(),
                    "len={len} split={split}"
                );
            }
        }
        assert!(midstate.finalize_short_parts(&[&data[..56]]).is_none());

        let mut resumed = midstate.hasher();
        resumed.update(&data);
        let mut reference = base;
        reference.update(&data);
        assert_eq!(resumed.finalize(), reference.finalize());
    }

    // Differential test against the `sha2` crate (dev-dep oracle) over every length
    // through 260 bytes: exercising both the 64- and 128-byte block boundaries and
    // both length-padding overflow cases.
    #[test]
    fn differential_vs_sha2_crate() {
        use sha2::Digest;
        let mut msg = [0u8; 260];
        for (i, b) in msg.iter_mut().enumerate() {
            *b = (i * 31 + 7) as u8;
        }
        for len in 0..=msg.len() {
            let m = &msg[..len];
            assert_eq!(
                Sha256::digest(m).as_slice(),
                sha2::Sha256::digest(m).as_slice(),
                "sha256 len={len}"
            );
            assert_eq!(
                Sha384::digest(m).as_slice(),
                sha2::Sha384::digest(m).as_slice(),
                "sha384 len={len}"
            );
            assert_eq!(
                Sha512::digest(m).as_slice(),
                sha2::Sha512::digest(m).as_slice(),
                "sha512 len={len}"
            );
        }
    }

    // Decode a hex literal into `[u8; N]`.
    fn hex<const N: usize>(s: &[u8]) -> [u8; N] {
        let mut out = [0u8; N];
        for (i, byte) in out.iter_mut().enumerate() {
            let hi = (s[2 * i] as char).to_digit(16).unwrap() as u8;
            let lo = (s[2 * i + 1] as char).to_digit(16).unwrap() as u8;
            *byte = (hi << 4) | lo;
        }
        out
    }
}
