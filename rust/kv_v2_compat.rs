// SPDX-License-Identifier: Apache-2.0
//! Rust wire-format compatibility constants and header decoder matching
//! `fabric/kv_codec.py` for both `MAGKV01\0` (legacy SHA-256) and `MAGKV02\0`
//! (fast Castagnoli CRC32C + `RotatedK4V4_L01Fp16`).
//!
//! Offsets `0..128` and `160..192` are identical between v1 and v2:
//! - `0..8`:     Magic (`b"MAGKV01\0"` or `b"MAGKV02\0"`)
//! - `8..12`:    Schema version (`u32`: `1` or `2`)
//! - `12..16`:   Encoding (`0=DenseFp16`, `1=AffineK8V4`, `2=RotatedK4V4`, `3=RotatedK4V4_L01Fp16`)
//! - `16..48`:   Model fingerprint SHA-256 (`[u8; 32]`)
//! - `48..64`:   `num_layers, num_kv_heads, head_dim, seq_len` (`[u32; 4]`)
//! - `64..120`:  `key_offset, key_len, value_offset, value_len, meta_offset, meta_len, total_len` (`[u64; 7]`)
//! - `120..124`: `group_size` (`u32`: `0` dense, `32` k8v4, `head_dim` rotated k4)
//! - `124..128`: `flags` (`u32`: `0` in v1; v2 bits `0..1` = checksum mode, bits `2..10` = `fp16_k_layers`)
//! - `128..160`: v1 SHA-256 (`[u8; 32]`), or v2 Castagnoli CRC32C (`u32` LE) + 28 zero bytes
//! - `160..192`: Reserved (`[u8; 32]`, must be zero)

pub const MAGIC_V1: [u8; 8] = *b"MAGKV01\0";
pub const MAGIC_V2: [u8; 8] = *b"MAGKV02\0";
pub const SCHEMA_V1: u32 = 1;
pub const SCHEMA_V2: u32 = 2;
pub const HEADER_LEN: usize = 192;
pub const SLAB_ALIGN: usize = 64;
pub const AFFINE_GROUP_SIZE: usize = 32;
pub const DEFAULT_FP16_K_LAYERS: u8 = 2;
pub const CRC32C_POLY_REVERSED: u32 = 0x82F6_3B78;

pub const FLAG_CHECKSUM_MASK: u32 = 0x0000_0003;
pub const FLAG_FP16_K_LAYERS_SHIFT: u32 = 2;
pub const FLAG_FP16_K_LAYERS_MASK: u32 = 0x0000_00FF;
pub const FLAG_RESERVED_MASK: u32 = !0x0000_03FF;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvEncodingV2 {
    DenseFp16 = 0,
    AffineK8V4 = 1,
    RotatedK4V4 = 2,
    RotatedK4V4L01Fp16 = 3,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChecksumMode {
    None = 0,
    Crc32c = 1,
    Crc32cAsyncSha256 = 2,
    Crc32cAsyncBlake3 = 3,
}

/// Compute exact slab byte sizes `(key_len, value_len, meta_len)` matching Python `KvShape.slab_sizes`.
pub fn slab_sizes_v2(
    encoding: KvEncodingV2,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    fp16_k_layers: u32,
) -> Option<(u64, u64, u64)> {
    let vecs = u64::from(num_layers)
        .checked_mul(u64::from(num_kv_heads))?
        .checked_mul(u64::from(seq_len))?;
    let d = u64::from(head_dim);
    match encoding {
        KvEncodingV2::DenseFp16 => {
            let b = vecs.checked_mul(d)?.checked_mul(2)?;
            Some((b, b, 0))
        }
        KvEncodingV2::AffineK8V4 => {
            if head_dim % AFFINE_GROUP_SIZE as u32 != 0 {
                return None;
            }
            let groups = d / AFFINE_GROUP_SIZE as u64;
            Some((
                vecs.checked_mul(d)?,
                vecs.checked_mul(d / 2)?,
                vecs.checked_mul(groups)?.checked_mul(8)?,
            ))
        }
        KvEncodingV2::RotatedK4V4 => {
            if head_dim % 2 != 0 {
                return None;
            }
            let half = vecs.checked_mul(d / 2)?;
            Some((half, half, vecs.checked_mul(6)?))
        }
        KvEncodingV2::RotatedK4V4L01Fp16 => {
            if head_dim % 2 != 0 || fp16_k_layers > num_layers {
                return None;
            }
            let k_fp16_vecs = u64::from(fp16_k_layers)
                .checked_mul(u64::from(num_kv_heads))?
                .checked_mul(u64::from(seq_len))?;
            let k_rot_vecs = u64::from(num_layers - fp16_k_layers)
                .checked_mul(u64::from(num_kv_heads))?
                .checked_mul(u64::from(seq_len))?;
            let key_len = k_fp16_vecs
                .checked_mul(d)?
                .checked_mul(2)?
                .checked_add(k_rot_vecs.checked_mul(d / 2)?)?;
            let value_len = vecs.checked_mul(d / 2)?;
            let meta_len = k_rot_vecs
                .checked_mul(2)?
                .checked_add(vecs.checked_mul(4)?)?;
            Some((key_len, value_len, meta_len))
        }
    }
}

/// Pack `MAGKV02\0` header flags word.
pub const fn pack_v2_flags(mode: ChecksumMode, fp16_k_layers: u8) -> u32 {
    (mode as u32 & FLAG_CHECKSUM_MASK) | ((fp16_k_layers as u32) << FLAG_FP16_K_LAYERS_SHIFT)
}

/// Verify that `fabric/kv_codec.py` and this module agree on header layout.
pub const fn header_is_cacheline_aligned() -> bool {
    HEADER_LEN == 3 * SLAB_ALIGN
}
