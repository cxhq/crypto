# cx-erase

Erase a value explicitly or wrap it to erase it on drop. `no_std`, no dependencies by default.

```rust
use cx_erase::{Erase, Erasing};

let mut key = [7u8; 32];
key.erase();
assert_eq!(key, [0; 32]);

let mut scratch = Erasing::new([0u8; 64]);
scratch[..4].copy_from_slice(b"data");
```

Integers, `f32`, `f64`, `bool`, `()`, slices, arrays and `Option` work without an
allocator. The `alloc` feature adds `Box`, `Vec` and `String`. Erasing a vector or
string wipes its full capacity and sets its length to zero, keeping the allocation.

Enable `derive` for `#[derive(Erase)]` on structs and enums. It requires Rust 1.71
and works without `alloc`. Wrap the value in `Erasing` to erase it on drop.

Erasure covers the current storage. Moves, compiler temporaries, registers and
previous allocations may retain copies. Drop guards require destructors to run.

## License

Apache-2.0
