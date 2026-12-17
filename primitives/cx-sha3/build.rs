// Stable Rust exposes no cfg that tells the Thumb-2 M-profile cores from thumbv8m.base, which
// cannot run the bit-interleaved kernel, so select it by target name. A custom target spec is
// named by its file stem: one named otherwise keeps the portable code.
use std::{env, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Cargo before 1.80 warns about this directive instead of ignoring it.
    if rustc_minor().map_or(false, |minor| minor >= 80) {
        println!("cargo:rustc-check-cfg=cfg(cx_sha3_thumb2)");
    }
    let target = env::var("TARGET").unwrap_or_default();
    let arm = env::var("CARGO_CFG_TARGET_ARCH").map_or(false, |arch| arch == "arm");
    let little = env::var("CARGO_CFG_TARGET_ENDIAN").map_or(false, |endian| endian == "little");
    let thumb2 = ["thumbv7m-", "thumbv7em-", "thumbv8m.main-"]
        .iter()
        .any(|prefix| target.starts_with(prefix));
    if arm && little && thumb2 {
        println!("cargo:rustc-cfg=cx_sha3_thumb2");
    }
}

fn rustc_minor() -> Option<u32> {
    let rustc = env::var_os("RUSTC")?;
    let version = Command::new(rustc).arg("--version").output().ok()?.stdout;
    // "rustc 1.97.1 (...)"
    let version = String::from_utf8(version).ok()?;
    version
        .split_whitespace()
        .nth(1)?
        .split('.')
        .nth(1)?
        .parse()
        .ok()
}
