# cx-sha3

SHA3-256, SHA3-512, SHAKE128, and SHAKE256 from [FIPS 202].
Supports `no_std` with zero runtime dependencies.

## Usage

```rust
use cx_sha3::{Sha3_256, Shake128};

let hash = Sha3_256::digest(b"abc");

// SHAKE is an extendable-output function: squeeze any number of bytes.
let mut out = [0u8; 64];
Shake128::digest_xof(b"abc", &mut out);
```

## Features

The default `std` feature detects Arm SHA-3 on little-endian AArch64 with 64-bit pointers
and BMI1/BMI2 on x86-64. Other CPUs use the portable permutation. For `no_std`, disable default
features. Targets built with `-C target-feature=+sha3` (64-bit little-endian AArch64 with NEON) or
`-C target-feature=+bmi1,+bmi2` (x86-64) select those instructions at compile time.

## License

Apache-2.0

[FIPS 202]: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.202.pdf
