use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(cx_poly1305_thumbv7m)");
    // Rust exposes no target feature for operand-independent long multiplies.
    if env::var("TARGET").is_ok_and(|t| t.starts_with("thumbv7m-"))
        && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("arm")
    {
        println!("cargo::rustc-cfg=cx_poly1305_thumbv7m");
    }
}
