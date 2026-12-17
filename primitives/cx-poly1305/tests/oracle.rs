use cx_poly1305::{poly1305, Poly1305};
use poly1305::{universal_hash::KeyInit, Poly1305 as Oracle};

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let bits = (*state ^ (*state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    bits ^ (bits >> 31)
}

fn fill(bytes: &mut [u8], state: &mut u64) {
    for chunk in bytes.chunks_mut(8) {
        chunk.copy_from_slice(&next(state).to_le_bytes()[..chunk.len()]);
    }
}

#[test]
fn matches_oracle_with_arbitrary_chunking() {
    let mut random = 0;
    let lengths = (0..=256).chain([
        511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 6143, 6144, 6145, 8191, 8192, 8193,
        65535, 65536, 65537,
    ]);

    for len in lengths {
        let mut message = vec![0; len];
        let mut key = [0; 32];
        for case in 0..4 {
            match case {
                0 => {
                    key.fill(0);
                    message.fill(255);
                }
                1 => key.fill(255),
                2 => fill(&mut message, &mut random),
                _ => {
                    fill(&mut key, &mut random);
                    fill(&mut message, &mut random);
                }
            }

            let expected: [u8; 16] = Oracle::new((&key).into()).compute_unpadded(&message).into();
            assert_eq!(poly1305(&key, &message), expected, "len {len}, case {case}");

            let mut mac = Poly1305::new(&key);
            mac.update(&[]);
            let mut rest = message.as_slice();
            while !rest.is_empty() {
                let take = rest.len().min(1 + next(&mut random) as usize % 63);
                let (chunk, tail) = rest.split_at(take);
                mac.update(chunk);
                mac.update(&[]);
                rest = tail;
            }
            assert_eq!(mac.finalize(), expected, "streamed len {len}, case {case}");
        }
    }
}

#[test]
fn buffered_prefix_and_large_updates() {
    let key = core::array::from_fn(|i| i as u8);
    let mut buffer = [0; 4104];
    let message = &mut buffer[1..];
    for (i, byte) in message.iter_mut().enumerate() {
        *byte = (83 * i + i / 17) as u8;
    }
    let expected = [
        0x65, 0x0c, 0xae, 0x4c, 0x57, 0xf9, 0x6f, 0xb8, 0xcd, 0xfe, 0x9a, 0x47, 0x09, 0x3d, 0x32,
        0xa3,
    ];

    let mut mac = Poly1305::new(&key);
    mac.update(&message[..7]);
    mac.update(&message[7..2063]);
    mac.update(&[]);
    mac.update(&message[2063..]);
    assert_eq!(mac.finalize(), expected);
    assert_eq!(poly1305(&key, message), expected);
}

#[test]
fn bulk_updates_across_batch_boundaries() {
    let mut random = 0xc346_9017;
    let mut data = vec![0xff; 12424];
    for key in [
        [0xff; 32],
        core::array::from_fn(|_| next(&mut random) as u8),
    ] {
        for size in [384, 3072, 6144, 8192, 12288] {
            for len in [size - 1, size, size + 1, size + 64] {
                let input = &data[1..17 + len];
                let expected: [u8; 16] = Oracle::new((&key).into()).compute_unpadded(input).into();
                let mut mac = Poly1305::new(&key);
                mac.update(&input[..16]);
                mac.update(&input[16..]);
                assert_eq!(mac.finalize(), expected);
            }
        }
        fill(&mut data, &mut random);
    }
}
