# Changelog

## 1.0.0-rc.2

- SHA-256 on x86-64 without SHA-NI: a new AVX2 and BMI2 backend runs two blocks
  per message schedule, and four from 32 blocks.
- SHA-384/512 on x86-64: a new AVX2 and BMI2 backend replaces the AVX2 message
  scheduler. With `std`, AMD family 1Ah (measured on Zen 5) uses an AVX-512F/BW
  backend instead.
- Without `std`, the SHA-384/512 backend needs `+avx2,+bmi2`; `+avx2` alone now
  selects the portable code.
- 32-bit x86 uses the portable code for SHA-384/512.
- AArch64: SHA-256 and SHA-384/512 each run one assembly loop per call. SHA-256
  computes sigma0 of the message schedule with NEON; SHA-384/512 copies no state.
  A one-shot digest compresses its blocks and its padding in that one call.
- The hashers and `Sha256Midstate` implement `Debug`, which prints no state.
- x86 targets without SSE2 use the portable code. This fixes the build on
  soft-float targets such as `x86_64-unknown-none` and the UEFI targets; on i586
  it drops runtime SHA-NI detection.

## 1.0.0-rc.1

- First release candidate for SHA-256, SHA-384, and SHA-512.
- Portable implementations, SHA-NI and AVX2 backends on x86, and SHA instruction
  backends on AArch64.
- The default `std` feature enables runtime CPU detection. Disabling it supports
  `no_std` with compile-time backend selection.
- Requires Rust 1.79 or newer. Licensed under Apache-2.0.
