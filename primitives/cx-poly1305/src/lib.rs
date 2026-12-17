#![cfg_attr(not(feature = "std"), no_std)]

//! The Poly1305 one-time authenticator from RFC 8439.
//!
//! Constant-time use requires operand-independent multiplication. RV32 targets
//! without the M extension use a fixed-iteration software multiply. On Armv7-M,
//! use a `thumbv7m-*` target to select the fixed-latency multiply path.
//!
//! The optional `erase` feature wipes the stored key, accumulator and buffer
//! on drop. It cannot cover caller buffers, registers or temporary copies.

mod scalar;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "x86_64")]
mod ifma;
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod neon;
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )
))]
mod vector;

const BLOCK_LEN: usize = 16;
const VECTOR_MIN: usize = 384;
#[cfg(target_arch = "x86_64")]
const IFMA_MIN: usize = 256;
// On the Xeon Platinum 8275CL, AVX2 wins from 512 bytes through 5 KiB.
// AVX-512F without IFMA breaks even around 6 KiB and saves about 7% at 1 MiB.
#[cfg(target_arch = "x86_64")]
const AVX512_MIN: usize = 6 * 1024;
const CLAMP: u128 = 0x0fff_fffc_0fff_fffc_0fff_fffc_0fff_ffff;

#[cfg_attr(target_arch = "x86_64", inline(always))]
#[cfg_attr(not(target_arch = "x86_64"), inline)]
fn vector_worthwhile(len: usize) -> bool {
    if len < VECTOR_MIN {
        #[cfg(target_arch = "x86_64")]
        if len >= IFMA_MIN {
            return ifma::available();
        }
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // On the 8275CL scalar wins at 384 bytes and AVX2 wins at 512.
        if len >= 512 {
            return cfg!(any(feature = "std", target_feature = "avx2"));
        }
        ifma::available() || (avx2::is_available() && !avx512::is_available())
    }
    #[cfg(target_arch = "x86")]
    {
        len >= 1024 && cfg!(any(feature = "std", target_feature = "avx2"))
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        cfg!(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))
    }
}

/// A streaming Poly1305 authenticator. Use a fresh 32-byte key for each message.
pub struct Poly1305 {
    h: [u64; 3],
    r: [u64; 2],
    s: u128,
    buffer: [u8; BLOCK_LEN],
    buffered: usize,
}

#[cfg(feature = "erase")]
impl Drop for Poly1305 {
    fn drop(&mut self) {
        use cx_erase::Erase;
        self.r.erase();
        self.s.erase();
        self.h.erase();
        self.buffer.erase();
        self.buffered.erase();
    }
}

#[inline]
fn key_parts(key: &[u8; 32]) -> ([u64; 2], u128) {
    let r = u128::from_le_bytes(key[..16].try_into().unwrap()) & CLAMP;
    let s = u128::from_le_bytes(key[16..].try_into().unwrap());
    ([r as u64, (r >> 64) as u64], s)
}

impl Poly1305 {
    /// Starts authenticating a message with the given one-time key.
    pub fn new(key: &[u8; 32]) -> Self {
        let (r, s) = key_parts(key);
        Self {
            h: [0; 3],
            r,
            s,
            buffer: [0; BLOCK_LEN],
            buffered: 0,
        }
    }

    /// Adds message bytes. The message may be split across calls at any byte.
    #[inline]
    pub fn update(&mut self, mut data: &[u8]) {
        if self.buffered != 0 {
            let take = data.len().min(BLOCK_LEN - self.buffered);
            self.buffer[self.buffered..self.buffered + take].copy_from_slice(&data[..take]);
            self.buffered += take;
            data = &data[take..];

            if self.buffered < BLOCK_LEN {
                return;
            }

            scalar::blocks(&mut self.h, self.r, &self.buffer, false);
            #[cfg(feature = "erase")]
            cx_erase::Erase::erase(&mut self.buffer);
            self.buffered = 0;
        }

        self.update_blocks_and_tail(data);
    }

    #[inline]
    fn update_blocks_and_tail(&mut self, data: &[u8]) {
        let (blocks, tail) = data.split_at(data.len() & !(BLOCK_LEN - 1));
        if !blocks.is_empty() {
            let consumed = self.accelerate(blocks);
            if consumed < blocks.len() {
                self.blocks_scalar(&blocks[consumed..], false);
            }
        }
        self.buffer[..tail.len()].copy_from_slice(tail);
        self.buffered = tail.len();
    }

    /// Consumes the authenticator and returns the message tag.
    #[inline]
    pub fn finalize(mut self) -> [u8; 16] {
        self.finish()
    }

    #[inline]
    fn finish(&mut self) -> [u8; 16] {
        if self.buffered != 0 {
            self.buffer[self.buffered] = 1;
            self.buffer[self.buffered + 1..].fill(0);
            scalar::blocks(&mut self.h, self.r, &self.buffer, true);
        }
        scalar::tag(self.h, self.s)
    }

    fn accelerate(&mut self, _bytes: &[u8]) -> usize {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let bytes = _bytes;
            #[cfg(target_arch = "x86_64")]
            {
                if bytes.len() >= IFMA_MIN && ifma::available() {
                    let (head, groups) = bytes.split_at(bytes.len() % ifma::BLOCK_BYTES);
                    if !head.is_empty() {
                        scalar::blocks(&mut self.h, self.r, head, false);
                    }
                    // SAFETY: detection passed and groups contains whole groups.
                    unsafe { ifma::full_blocks(&mut self.h, self.r, groups) };
                    return bytes.len();
                }
                if bytes.len() >= AVX512_MIN && avx512::is_available() {
                    let end = bytes.len() / avx512::BLOCK_BYTES * avx512::BLOCK_BYTES;
                    // SAFETY: detection passed and the prefix contains whole groups.
                    unsafe { avx512::full_blocks(&mut self.h, self.r, &bytes[..end]) };
                    return end;
                }
            }
            if (cfg!(target_pointer_width = "64") || bytes.len() >= 1024)
                && vector_worthwhile(bytes.len())
                && avx2::is_available()
            {
                let end = bytes.len() / avx2::BLOCK_BYTES * avx2::BLOCK_BYTES;
                // SAFETY: detection passed and the prefix contains whole groups.
                unsafe { avx2::full_blocks(&mut self.h, self.r, &bytes[..end]) };
                return end;
            }
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        if _bytes.len() >= VECTOR_MIN {
            // Absorb a partial group first so scalar multiplication can overlap
            // key-power setup and the vector loop finishes the full-block prefix.
            let (head, groups) = _bytes.split_at(_bytes.len() % neon::BLOCK_BYTES);
            if !head.is_empty() {
                scalar::blocks(&mut self.h, self.r, head, false);
            }
            // SAFETY: NEON is enabled and groups is a nonempty multiple of 64 bytes.
            unsafe { neon::full_blocks(&mut self.h, self.r, groups) };
            return _bytes.len();
        }
        0
    }

    fn blocks_scalar(&mut self, data: &[u8], final_block: bool) {
        scalar::blocks(&mut self.h, self.r, data, final_block);
    }
}

// With erasure enabled, inlining the scalar wipes slows the x86-64 vector path.
#[cfg_attr(all(feature = "erase", target_arch = "x86_64"), inline(never))]
#[cfg_attr(not(all(feature = "erase", target_arch = "x86_64")), inline(always))]
fn scalar_tag(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    #[cfg_attr(not(feature = "erase"), allow(unused_mut))]
    let (mut r, mut s) = key_parts(key);
    let mut h = [0; 3];
    let (blocks, tail) = msg.split_at(msg.len() & !(BLOCK_LEN - 1));
    if !blocks.is_empty() {
        scalar::blocks(&mut h, r, blocks, false);
    }
    if !tail.is_empty() {
        let mut last = [0; BLOCK_LEN];
        last[..tail.len()].copy_from_slice(tail);
        last[tail.len()] = 1;
        scalar::blocks(&mut h, r, &last, true);
        #[cfg(feature = "erase")]
        cx_erase::Erase::erase(&mut last);
    }
    let tag = scalar::tag(h, s);
    #[cfg(feature = "erase")]
    {
        use cx_erase::Erase;
        r.erase();
        s.erase();
        h.erase();
    }
    tag
}

/// Authenticates a message with a 32-byte one-time key.
pub fn poly1305(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    if !vector_worthwhile(msg.len()) {
        return scalar_tag(key, msg);
    }

    let mut mac = Poly1305::new(key);
    #[cfg(target_arch = "x86_64")]
    if msg.len().is_multiple_of(BLOCK_LEN) {
        let used = mac.accelerate(msg);
        if used < msg.len() {
            mac.blocks_scalar(&msg[used..], false);
        }
        return scalar::tag(mac.h, mac.s);
    }
    mac.update_blocks_and_tail(msg);
    mac.finish()
}

#[cfg(feature = "erase")]
#[test]
fn erase_consumed_buffer() {
    let mut mac = Poly1305::new(&[7; 32]);
    mac.update(&[3; BLOCK_LEN - 1]);
    mac.update(&[4, 5]);
    assert_eq!(mac.buffer[0], 5);
    assert_eq!(mac.buffer[1..], [0; BLOCK_LEN - 1]);
}

#[cfg(all(
    test,
    any(
        target_arch = "x86",
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    )
))]
mod tests;
