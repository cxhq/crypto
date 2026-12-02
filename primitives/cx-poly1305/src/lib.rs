#![cfg_attr(not(feature = "std"), no_std)]

//! The Poly1305 one-time authenticator from RFC 8439.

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
const VECTOR_MIN: usize = if cfg!(target_arch = "aarch64") {
    1024
} else {
    512
};
const CLAMP: u128 = 0x0fff_fffc_0fff_fffc_0fff_fffc_0fff_ffff;

/// A streaming Poly1305 authenticator. Use a fresh 32-byte key for each message.
pub struct Poly1305 {
    h: [u64; 3],
    r: [u64; 2],
    s: u128,
    buffer: [u8; BLOCK_LEN],
    buffered: usize,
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
                if bytes.len() >= VECTOR_MIN && ifma::available() {
                    let end = bytes.len() / ifma::BLOCK_BYTES * ifma::BLOCK_BYTES;
                    // SAFETY: detection passed and the prefix contains whole groups.
                    unsafe { ifma::full_blocks(&mut self.h, self.r, &bytes[..end]) };
                    return end;
                }
                if bytes.len() >= VECTOR_MIN && avx512::is_available() {
                    let end = bytes.len() / avx512::BLOCK_BYTES * avx512::BLOCK_BYTES;
                    // SAFETY: detection passed and the prefix contains whole groups.
                    unsafe { avx512::full_blocks(&mut self.h, self.r, &bytes[..end]) };
                    return end;
                }
            }
            if bytes.len() >= 1024 && avx2::is_available() {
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
            let end = _bytes.len() / neon::BLOCK_BYTES * neon::BLOCK_BYTES;
            // SAFETY: NEON is enabled and the prefix contains whole groups.
            unsafe { neon::full_blocks(&mut self.h, self.r, &_bytes[..end]) };
            return end;
        }
        0
    }

    fn blocks_scalar(&mut self, data: &[u8], final_block: bool) {
        scalar::blocks(&mut self.h, self.r, data, final_block);
    }
}

/// Authenticates a message with a 32-byte one-time key.
pub fn poly1305(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    if msg.len() < VECTOR_MIN {
        let (r, s) = key_parts(key);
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
        }
        return scalar::tag(h, s);
    }

    let mut mac = Poly1305::new(key);
    mac.update_blocks_and_tail(msg);
    mac.finalize()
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
