# Changelog

## 1.0.0-rc.1

- First release candidate for SHA-256, SHA-384, and SHA-512.
- Portable implementations, SHA-NI and AVX2 backends on x86, and SHA instruction
  backends on AArch64.
- The default `std` feature enables runtime CPU detection. Disabling it supports
  `no_std` with compile-time backend selection.
- Requires Rust 1.79 or newer. Licensed under Apache-2.0.
