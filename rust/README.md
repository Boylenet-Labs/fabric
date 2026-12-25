# Rust Wire Compatibility (`MAGKV01\0` / `MAGKV02\0`)

`kv_v2_compat.rs` defines the exact Rust constants, enum discriminants, flags
bit-layout, and slab sizing formula matching `fabric/kv_codec.py` and the
upstream `mag-roce-kv` RC-QP `RDMA_WRITE_WITH_IMM` transport prototype.

Key upgrade from `MAGKV01\0` -> `MAGKV02\0`:
- Keeps offsets `0..128` and `160..192` identical (zero-friction migration).
- Replaces synchronous double software SHA-256 on the hot path with hardware
  Castagnoli CRC32C (`0x82F63B78`, SSE4.2 `_mm_crc32_u64`), with optional
  off-path async BLAKE3 or SHA-256 verification.
- Adds encoding `3 = RotatedK4V4_L01Fp16` with `fp16_k_layers` carried in
  header flags bits `2..10`.
- Adds v2-only encodings `4 = RotatedUnbiasedK3V2`, `5 = RotatedUnbiasedK2V3`
  and `6 = RotatedUnbiasedK2V2`, whose metadata slab carries per-vector FP16
  K/V scales (`4 * vecs` bytes) plus per-`(layer, kv_head)` FP16 key means
  `mu_k` (`2 * num_layers * num_kv_heads * head_dim` bytes) (slab sizing only;
  no Rust encoder/decoder).

Slab sizing unit tests: `rustc --test --edition 2021 rust/kv_v2_compat.rs -o /tmp/kv_v2 && /tmp/kv_v2`.

To run the live Python <-> Rust `MAGKV01\0` binary interoperability test against
a compiled `mag-roce-kv-bench` binary:

```sh
FABRIC_MAG_ROCE_BIN=/path/to/mag-roce-kv-bench pytest -v tests/test_rust_interop.py
```
