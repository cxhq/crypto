//! Portable SHA-2 compression using a sixteen-word rolling schedule.

macro_rules! choose {
    ($e:expr, $f:expr, $g:expr) => {
        if cfg!(target_arch = "arm") {
            ($e & $f) ^ (!$e & $g)
        } else {
            $g ^ ($e & ($f ^ $g))
        }
    };
}

macro_rules! majority {
    ($a:expr, $b:expr, $c:expr) => {
        if cfg!(target_arch = "arm") {
            ($b & $c) ^ ($a & ($b ^ $c))
        } else {
            $b ^ (($a ^ $b) & ($b ^ $c))
        }
    };
}

macro_rules! compression {
    ($word:ty, $constants:ident, $s0a:literal, $s0b:literal, $s0c:literal,
     $s1a:literal, $s1b:literal, $s1c:literal) => {
        fn compress_soft(state: &mut [$word; 8], data: &[u8]) {
            for block in data.chunks_exact(BLOCK) {
                let mut words: [$word; 16] = [0; 16];
                const WIDTH: usize = core::mem::size_of::<$word>();
                // Decoding SHA-256 words as needed reduces spills on 32-bit Arm.
                const LOAD_IN_ROUND: bool = cfg!(target_arch = "arm") && WIDTH == 4;
                if !LOAD_IN_ROUND {
                    for (word, bytes) in words.iter_mut().zip(block.chunks_exact(WIDTH)) {
                        *word = <$word>::from_be_bytes(bytes.try_into().unwrap());
                    }
                }
                let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
                macro_rules! load {
                    ($i:expr) => {{
                        if LOAD_IN_ROUND {
                            let bytes = &block[$i * WIDTH..($i + 1) * WIDTH];
                            words[$i] = <$word>::from_be_bytes(bytes.try_into().unwrap());
                        }
                        words[$i]
                    }};
                }
                macro_rules! extend {
                    ($i:expr) => {{
                        let x = words[($i + 1) & 15];
                        let y = words[($i + 14) & 15];
                        let s0 = x.rotate_right($s0a) ^ x.rotate_right($s0b) ^ (x >> $s0c);
                        let s1 = y.rotate_right($s1a) ^ y.rotate_right($s1b) ^ (y >> $s1c);
                        words[$i] = words[$i]
                            .wrapping_add(words[($i + 9) & 15])
                            .wrapping_add(s0)
                            .wrapping_add(s1);
                        words[$i]
                    }};
                }

                // Eight rounds return the state variables to their original order.
                macro_rules! eight {
                    ($next:ident, $i:expr, $base:expr) => {{
                        macro_rules! input {
                            ($j:literal) => { $next!($i + $j).wrapping_add($constants[$base + $i + $j]) };
                        }
                        round!(a, b, c, d, e, f, g, h, input!(0));
                        round!(h, a, b, c, d, e, f, g, input!(1));
                        round!(g, h, a, b, c, d, e, f, input!(2));
                        round!(f, g, h, a, b, c, d, e, input!(3));
                        round!(e, f, g, h, a, b, c, d, input!(4));
                        round!(d, e, f, g, h, a, b, c, input!(5));
                        round!(c, d, e, f, g, h, a, b, input!(6));
                        round!(b, c, d, e, f, g, h, a, input!(7));
                    }};
                }
                eight!(load, 0, 0);
                eight!(load, 8, 0);
                for base in (16..$constants.len()).step_by(16) {
                    eight!(extend, 0, base);
                    eight!(extend, 8, base);
                }
                for (word, result) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
                    *word = word.wrapping_add(result);
                }
            }
        }
    };
}

pub(crate) use {choose, compression, majority};
