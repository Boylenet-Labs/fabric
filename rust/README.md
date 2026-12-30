# Rust Wire Compatibility (`MAGKV01\0` / `MAGKV02\0`)

`kv_v2_compat.rs` defines the exact zero-dependency Rust constants, enum
discriminants, flags bit-layout, slab sizing formula, Castagnoli CRC32C
(`0x82F63B78`), FIPS 180-4 SHA-256, and strict header/frame verification
matching `fabric/kv_codec.py`.

`mag_roce_kv_interop.rs` wraps `kv_v2_compat.rs` into a std-only CLI harness
used by CI to run `tests/test_rust_interop.py` un-skipped against a compiled
Rust binary:
- `--mode server --transport tcp`: accepts cleartext loopback `MAGTCP01`
  frames carrying `MAGKV01\0` payloads and returns length-prefixed JSON receipts.
- `--mode verify --input <path|->`: strictly verifies `MAGKV01\0` and
  `MAGKV02\0` frames (encodings `0..=6`, 64-byte alignment, zero padding,
  SHA-256 / CRC32C, and policy flags).
- `--mode crc32c --input <path|->`: streaming Castagnoli CRC32C cross-check.
- `--mode self-test`: built-in positive and negative control checks.
- `--mode probe`: fails closed (`UNAVAILABLE`, exit `2`) because this harness
  does **not** implement RC-QP RoCEv2 RDMA transport (zero silent TCP fallback).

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
  `mu_k` (`2 * num_layers * num_kv_heads * head_dim` bytes) (slab sizing and
  header verification only; no Rust encoder/decoder).

Unit tests and CLI build:

```sh
rustc --test --edition 2021 -D warnings rust/kv_v2_compat.rs -o /tmp/kv_v2_compat_test && /tmp/kv_v2_compat_test
rustc --test --edition 2021 -D warnings rust/mag_roce_kv_interop.rs -o /tmp/mag_roce_kv_interop_test && /tmp/mag_roce_kv_interop_test
rustc --edition 2021 -O -D warnings rust/mag_roce_kv_interop.rs -o /tmp/mag-roce-kv-interop
/tmp/mag-roce-kv-interop --mode self-test
```

To run the live Python <-> Rust `MAGKV01\0`, `MAGKV02\0`, and `CRC32C`
interoperability tests:

```sh
FABRIC_MAG_ROCE_BIN=/tmp/mag-roce-kv-interop pytest -v tests/test_rust_interop.py
```
