#![cfg_attr(not(feature = "std"), no_std)]
//! SHA3-256, SHA3-512, SHAKE128, and SHAKE256 from FIPS 202.
//!
//! The optional `erase` feature wipes the sponge on drop. It cannot cover
//! registers, backend scratch space or temporary copies.

// M-profile cores with Thumb-2 (thumbv7m, thumbv7em, thumbv8m.main, selected by build.rs)
// keep the state bit-interleaved.
#[cfg(any(test, cx_sha3_thumb2))]
mod armv7m;
#[cfg(not(cx_sha3_thumb2))]
mod keccak;

#[cfg(cx_sha3_thumb2)]
use armv7m::Sponge;
#[cfg(not(cx_sha3_thumb2))]
use keccak::f1600;

/// Domain-separation byte appended before the pad10*1 padding (FIPS 202 §B.2).
const DOMAIN_SHA3: u8 = 0x06;
const DOMAIN_SHAKE: u8 = 0x1f;

/// The first RATE bytes of the state hold the input and output lanes.
#[cfg(not(cx_sha3_thumb2))]
#[derive(Clone)]
struct Sponge<const RATE: usize> {
    state: [u64; 25],
    pos: usize,
}

#[cfg(all(feature = "erase", not(cx_sha3_thumb2)))]
impl<const RATE: usize> Drop for Sponge<RATE> {
    fn drop(&mut self) {
        use cx_erase::Erase;
        self.state.erase();
        self.pos.erase();
    }
}

#[cfg(not(cx_sha3_thumb2))]
impl<const RATE: usize> Sponge<RATE> {
    #[inline]
    fn new() -> Self {
        Self {
            state: [0; 25],
            pos: 0,
        }
    }

    #[inline]
    fn absorb(&mut self, mut data: &[u8]) {
        if self.pos != 0 {
            let take = data.len().min(RATE - self.pos);
            xor_bytes(&mut self.state, self.pos, &data[..take]);
            self.pos += take;
            if self.pos < RATE {
                return;
            }
            f1600(&mut self.state);
            data = &data[take..];
        }

        let (blocks, tail) = data.split_at(data.len() / RATE * RATE);
        // An empty slice requests a permutation from the x86 vector kernels.
        if !blocks.is_empty() {
            self.absorb_blocks(blocks);
        }
        xor_bytes(&mut self.state, 0, tail);
        self.pos = tail.len();
    }

    #[inline]
    fn absorb_blocks(&mut self, blocks: &[u8]) {
        #[cfg(all(
            target_arch = "x86_64",
            target_pointer_width = "64",
            any(feature = "std", target_feature = "avx2")
        ))]
        if keccak::absorb_blocks(&mut self.state, blocks, RATE) {
            return;
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_pointer_width = "64",
            target_endian = "little",
            target_feature = "neon"
        ))]
        if !blocks.is_empty() {
            keccak::aarch64::absorb_blocks(&mut self.state, blocks, RATE);
            return;
        }
        for block in blocks.chunks_exact(RATE) {
            xor_bytes(&mut self.state, 0, block);
            f1600(&mut self.state);
        }
    }

    #[inline]
    fn pad(&mut self, domain: u8) {
        self.state[self.pos / 8] ^= u64::from(domain) << (8 * (self.pos % 8));
        self.state[RATE / 8 - 1] ^= 1 << 63;
        f1600(&mut self.state);
    }

    #[inline]
    fn squeeze(&mut self, out: &mut [u8]) {
        for (i, block) in out.chunks_mut(RATE).enumerate() {
            if i != 0 {
                f1600(&mut self.state);
            }
            for (dst, lane) in block.chunks_mut(8).zip(&self.state) {
                dst.copy_from_slice(&lane.to_le_bytes()[..dst.len()]);
            }
        }
    }
}

#[cfg(not(cx_sha3_thumb2))]
#[inline]
fn xor_bytes(state: &mut [u64; 25], mut pos: usize, mut data: &[u8]) {
    while pos % 8 != 0 && !data.is_empty() {
        state[pos / 8] ^= u64::from(data[0]) << (8 * (pos % 8));
        pos += 1;
        data = &data[1..];
    }
    let mut words = data.chunks_exact(8);
    for (lane, word) in state[pos / 8..].iter_mut().zip(words.by_ref()) {
        *lane ^= u64::from_le_bytes(word.try_into().unwrap());
    }
    let tail = words.remainder();
    if !tail.is_empty() {
        let mut bytes = [0; 8];
        bytes[..tail.len()].copy_from_slice(tail);
        state[(pos + data.len()) / 8] ^= u64::from_le_bytes(bytes);
    }
}

/// Fixed-output SHA-3 hash: `rate`-byte sponge, `$len`-byte digest.
macro_rules! fixed_hash {
    ($(#[$m:meta])* $name:ident, $rate:literal, $len:literal) => {
        $(#[$m])*
        #[derive(Clone)]
        pub struct $name {
            sponge: Sponge<$rate>,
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
                Self { sponge: Sponge::new() }
            }

            /// Absorb more input.
            #[inline]
            pub fn update(&mut self, data: &[u8]) {
                self.sponge.absorb(data);
            }

            /// Consume the hasher and produce the digest.
            #[inline]
            pub fn finalize(mut self) -> [u8; $len] {
                self.sponge.pad(DOMAIN_SHA3);
                let mut out = [0u8; $len];
                self.sponge.squeeze(&mut out);
                out
            }

            /// One-shot digest of `data`.
            #[inline]
            pub fn digest(data: &[u8]) -> [u8; $len] {
                // The one-shot assembly kernels keep their own padded tails.
                if cfg!(feature = "erase") {
                    let mut h = Self::new();
                    h.update(data);
                    return h.finalize();
                }
                #[cfg(all(
                    target_arch = "aarch64",
                    target_pointer_width = "64",
                    target_endian = "little",
                    target_feature = "neon"
                ))]
                if keccak::armv8::detected() {
                    let mut out = [0u8; $len];
                    // SAFETY: NEON is enabled and detection established SHA-3 support.
                    unsafe { keccak::armv8::digest(data, $rate, DOMAIN_SHA3, &mut out) };
                    return out;
                }
                #[cfg(all(
                    target_arch = "x86_64",
                    target_pointer_width = "64",
                    any(feature = "std", target_feature = "avx2")
                ))]
                {
                    let mut out = [0u8; $len];
                    if keccak::digest(data, $rate, DOMAIN_SHA3, &mut out) {
                        return out;
                    }
                }
                let mut h = Self::new();
                h.update(data);
                h.finalize()
            }
        }
    };
}

/// Extendable-output (XOF) function: squeeze an arbitrary number of bytes.
macro_rules! xof {
    ($(#[$m:meta])* $name:ident, $rate:literal) => {
        $(#[$m])*
        #[derive(Clone)]
        pub struct $name {
            sponge: Sponge<$rate>,
        }

        impl Default for $name {
            #[inline]
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// A fresh XOF.
            #[inline]
            pub fn new() -> Self {
                Self { sponge: Sponge::new() }
            }

            /// Absorb more input.
            #[inline]
            pub fn update(&mut self, data: &[u8]) {
                self.sponge.absorb(data);
            }

            /// Consume and squeeze `out.len()` bytes.
            #[inline]
            pub fn finalize_xof(mut self, out: &mut [u8]) {
                self.sponge.pad(DOMAIN_SHAKE);
                self.sponge.squeeze(out);
            }

            /// One-shot: squeeze `out.len()` bytes from `data`.
            #[inline]
            pub fn digest_xof(data: &[u8], out: &mut [u8]) {
                if cfg!(feature = "erase") {
                    let mut h = Self::new();
                    h.update(data);
                    return h.finalize_xof(out);
                }
                #[cfg(all(
                    target_arch = "aarch64",
                    target_pointer_width = "64",
                    target_endian = "little",
                    target_feature = "neon"
                ))]
                if matches!(out.len(), 32 | 64) && keccak::armv8::detected() {
                    // SAFETY: NEON is enabled and detection established SHA-3 support.
                    return unsafe { keccak::armv8::digest(data, $rate, DOMAIN_SHAKE, out) };
                }
                #[cfg(all(
                    target_arch = "x86_64",
                    target_pointer_width = "64",
                    any(feature = "std", target_feature = "avx2")
                ))]
                if matches!(out.len(), 32 | 64) && keccak::digest(data, $rate, DOMAIN_SHAKE, out) {
                    return;
                }
                let mut h = Self::new();
                h.update(data);
                h.finalize_xof(out);
            }
        }
    };
}

// FIPS 202 rates in bytes.
fixed_hash!(/// SHA3-256 → 32 bytes.
    Sha3_256, 136, 32);
fixed_hash!(/// SHA3-512 → 64 bytes.
    Sha3_512, 72, 64);
xof!(/// SHAKE128 extendable-output function.
    Shake128, 168);
xof!(/// SHAKE256 extendable-output function.
    Shake256, 136);

#[cfg(test)]
mod tests {
    use super::*;

    // Test vectors: NIST FIPS 202 (SHA-3 Standard) + NIST CSRC example values.
    // https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.202.pdf
    // https://csrc.nist.gov/projects/cryptographic-standards-and-guidelines/example-values

    #[test]
    fn sha3_256_abc() {
        assert_eq!(
            Sha3_256::digest(b"abc"),
            hex(b"3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532"),
        );
    }

    #[test]
    fn sha3_256_empty() {
        assert_eq!(
            Sha3_256::digest(b""),
            hex(b"a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"),
        );
    }

    #[test]
    fn sha3_512_abc() {
        assert_eq!(
            Sha3_512::digest(b"abc").as_slice(),
            hex::<64>(b"b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0").as_slice(),
        );
    }

    // A message longer than the 136-byte rate: forces multiple absorb permutations.
    #[test]
    fn sha3_256_multi_block() {
        let msg = [0xa3u8; 200];
        assert_eq!(
            Sha3_256::digest(&msg),
            hex(b"79f38adec5c20307a98ef76e8324afbfd46cfd81b22e3973c65fa1bd9de31787"),
        );
    }

    // Empty-message SHAKE KATs (first 32 squeezed bytes).
    #[test]
    fn shake128_empty() {
        let mut out = [0u8; 32];
        Shake128::digest_xof(b"", &mut out);
        assert_eq!(
            out,
            hex(b"7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26")
        );
    }

    #[test]
    fn shake256_empty() {
        let mut out = [0u8; 32];
        Shake256::digest_xof(b"", &mut out);
        assert_eq!(
            out,
            hex(b"46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f")
        );
    }

    // Squeezing across the rate boundary must be seamless: a long squeeze's prefix
    // equals a short squeeze of the same input.
    #[test]
    fn shake_squeeze_length_independent_prefix() {
        let mut long = [0u8; 512];
        Shake128::digest_xof(b"abc", &mut long);
        let mut short = [0u8; 16];
        Shake128::digest_xof(b"abc", &mut short);
        assert_eq!(&long[..16], &short);
    }

    // Streaming with awkward chunk boundaries equals the one-shot digest.
    #[test]
    fn streaming_matches_one_shot() {
        let big = [0x5au8; 1000];
        let mut h = Sha3_256::new();
        for chunk in big.chunks(7) {
            h.update(chunk);
        }
        assert_eq!(h.finalize(), Sha3_256::digest(&big));
    }

    // Differential test against the `sha3` crate (dev-dep oracle) over every length
    // through 350 bytes, spanning the 72-, 136-, and 168-byte rate boundaries, for
    // both fixed hashes and both XOFs (64-byte squeeze).
    #[test]
    fn differential_vs_sha3_crate() {
        use sha3::digest::{ExtendableOutput, Update, XofReader};
        use sha3::Digest;

        let mut msg = [0u8; 350];
        for (i, b) in msg.iter_mut().enumerate() {
            *b = (i * 37 + 11) as u8;
        }
        for len in 0..=msg.len() {
            let m = &msg[..len];

            assert_eq!(
                Sha3_256::digest(m).as_slice(),
                sha3::Sha3_256::digest(m).as_slice(),
                "sha3-256 len={len}"
            );
            assert_eq!(
                Sha3_512::digest(m).as_slice(),
                sha3::Sha3_512::digest(m).as_slice(),
                "sha3-512 len={len}"
            );

            let mut ours = [0u8; 64];
            Shake128::digest_xof(m, &mut ours);
            let mut theirs = [0u8; 64];
            let mut x = sha3::Shake128::default();
            x.update(m);
            x.finalize_xof().read(&mut theirs);
            assert_eq!(ours, theirs, "shake128 len={len}");

            Shake256::digest_xof(m, &mut ours);
            let mut x = sha3::Shake256::default();
            x.update(m);
            x.finalize_xof().read(&mut theirs);
            assert_eq!(ours, theirs, "shake256 len={len}");
        }
    }

    #[test]
    fn split_updates_and_multiblock_squeeze() {
        use sha3::digest::{ExtendableOutput, Update, XofReader};
        use sha3::Digest;

        #[repr(align(8))]
        struct Aligned([u8; 513]);
        let bytes = Aligned(core::array::from_fn(|i| (i * 13 + i / 7) as u8));
        let input = &bytes.0[1..];
        let sha256 = sha3::Sha3_256::digest(input);
        let sha512 = sha3::Sha3_512::digest(input);
        let mut shake128 = sha3::Shake128::default();
        let mut shake256 = sha3::Shake256::default();
        shake128.update(input);
        shake256.update(input);
        let mut expected128 = [0; 337];
        let mut expected256 = [0; 337];
        shake128.finalize_xof().read(&mut expected128);
        shake256.finalize_xof().read(&mut expected256);

        for split in 0..=input.len() {
            let (left, right) = input.split_at(split);
            let (mut h256, mut h512) = (Sha3_256::new(), Sha3_512::new());
            let (mut x128, mut x256) = (Shake128::new(), Shake256::new());
            for part in [left, &[], right] {
                h256.update(part);
                h512.update(part);
                x128.update(part);
                x256.update(part);
            }
            assert_eq!(h256.finalize().as_slice(), sha256.as_slice());
            assert_eq!(h512.finalize().as_slice(), sha512.as_slice());
            let mut out = [0; 337];
            x128.finalize_xof(&mut out);
            assert_eq!(out, expected128);
            x256.finalize_xof(&mut out);
            assert_eq!(out, expected256);
        }
    }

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
