// SPDX-License-Identifier: Apache-2.0
//! Rust wire-format compatibility constants, CRC32C/SHA-256 verification, and
//! header decoder matching `fabric/kv_codec.py` for both `MAGKV01\0` (legacy
//! SHA-256) and `MAGKV02\0` (fast Castagnoli CRC32C + `RotatedK4V4_L01Fp16` +
//! sub-3-bit Unbiased-IP codecs).
//!
//! Offsets `0..128` and `160..192` are identical between v1 and v2:
//! - `0..8`:     Magic (`b"MAGKV01\0"` or `b"MAGKV02\0"`)
//! - `8..12`:    Schema version (`u32`: `1` or `2`)
//! - `12..16`:   Encoding (`0=DenseFp16`, `1=AffineK8V4`, `2=RotatedK4V4`, `3=RotatedK4V4_L01Fp16`,
//!   v2 only: `4=RotatedUnbiasedK3V2`, `5=RotatedUnbiasedK2V3`, `6=RotatedUnbiasedK2V2`)
//! - `16..48`:   Model fingerprint SHA-256 (`[u8; 32]`)
//! - `48..64`:   `num_layers, num_kv_heads, head_dim, seq_len` (`[u32; 4]`)
//! - `64..120`:  `key_offset, key_len, value_offset, value_len, meta_offset, meta_len, total_len` (`[u64; 7]`)
//! - `120..124`: `group_size` (`u32`: `0` dense, `32` k8v4, `head_dim` for every rotated encoding)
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
pub const MAX_NUM_LAYERS: u32 = 256;
pub const MAX_NUM_KV_HEADS: u32 = 256;
pub const MAX_SEQ_LEN: u32 = 1_048_576;
pub const MAX_HEAD_DIM: u32 = 1024;
pub const MIN_SUB3BIT_HEAD_DIM: u32 = 8;
pub const MAX_ROTATED_HEAD_DIM: u32 = 512;
pub const DEFAULT_MAX_FRAME_BYTES: u64 = 256 * 1024 * 1024;
pub const HARD_MAX_FRAME_BYTES: u64 = 1024 * 1024 * 1024;

pub const OFF_MAGIC: usize = 0;
pub const OFF_VERSION: usize = 8;
pub const OFF_ENCODING: usize = 12;
pub const OFF_MODEL_HASH: usize = 16;
pub const OFF_NUM_LAYERS: usize = 48;
pub const OFF_NUM_KV_HEADS: usize = 52;
pub const OFF_HEAD_DIM: usize = 56;
pub const OFF_SEQ_LEN: usize = 60;
pub const OFF_KEY_OFFSET: usize = 64;
pub const OFF_KEY_LEN: usize = 72;
pub const OFF_VALUE_OFFSET: usize = 80;
pub const OFF_VALUE_LEN: usize = 88;
pub const OFF_META_OFFSET: usize = 96;
pub const OFF_META_LEN: usize = 104;
pub const OFF_TOTAL_LEN: usize = 112;
pub const OFF_GROUP_SIZE: usize = 120;
pub const OFF_FLAGS: usize = 124;
pub const OFF_DIGEST: usize = 128;
pub const OFF_RESERVED: usize = 160;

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
    RotatedUnbiasedK3V2 = 4,
    RotatedUnbiasedK2V3 = 5,
    RotatedUnbiasedK2V2 = 6,
}

impl KvEncodingV2 {
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::DenseFp16),
            1 => Some(Self::AffineK8V4),
            2 => Some(Self::RotatedK4V4),
            3 => Some(Self::RotatedK4V4L01Fp16),
            4 => Some(Self::RotatedUnbiasedK3V2),
            5 => Some(Self::RotatedUnbiasedK2V3),
            6 => Some(Self::RotatedUnbiasedK2V2),
            _ => None,
        }
    }

    pub fn from_cli_name(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "fp16" | "dense" | "dense_fp16" => Some(Self::DenseFp16),
            "k8v4" | "affine_k8v4" => Some(Self::AffineK8V4),
            "k4v4" | "rotated_k4v4" => Some(Self::RotatedK4V4),
            "k4v4_l01" | "k4v4_l01_fp16" | "rotated_k4v4_l01" | "rotated_k4v4_l01_fp16" => {
                Some(Self::RotatedK4V4L01Fp16)
            }
            "k3v2" | "rotated_unbiased_k3v2" => Some(Self::RotatedUnbiasedK3V2),
            "k2v3" | "rotated_unbiased_k2v3" => Some(Self::RotatedUnbiasedK2V3),
            "k2v2" | "rotated_unbiased_k2v2" => Some(Self::RotatedUnbiasedK2V2),
            _ => None,
        }
    }

    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::DenseFp16 => "fp16",
            Self::AffineK8V4 => "k8v4",
            Self::RotatedK4V4 => "k4v4",
            Self::RotatedK4V4L01Fp16 => "k4v4_l01",
            Self::RotatedUnbiasedK3V2 => "k3v2",
            Self::RotatedUnbiasedK2V3 => "k2v3",
            Self::RotatedUnbiasedK2V2 => "k2v2",
        }
    }

    pub const fn requires_schema_v2(self) -> bool {
        matches!(
            self,
            Self::RotatedK4V4L01Fp16
                | Self::RotatedUnbiasedK3V2
                | Self::RotatedUnbiasedK2V3
                | Self::RotatedUnbiasedK2V2
        )
    }

    pub const fn group_size_for(self, head_dim: u32) -> u32 {
        match self {
            Self::DenseFp16 => 0,
            Self::AffineK8V4 => AFFINE_GROUP_SIZE as u32,
            Self::RotatedK4V4
            | Self::RotatedK4V4L01Fp16
            | Self::RotatedUnbiasedK3V2
            | Self::RotatedUnbiasedK2V3
            | Self::RotatedUnbiasedK2V2 => head_dim,
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChecksumMode {
    None = 0,
    Crc32c = 1,
    Crc32cAsyncSha256 = 2,
    Crc32cAsyncBlake3 = 3,
}

impl ChecksumMode {
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::None),
            1 => Some(Self::Crc32c),
            2 => Some(Self::Crc32cAsyncSha256),
            3 => Some(Self::Crc32cAsyncBlake3),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Crc32c => "crc32c",
            Self::Crc32cAsyncSha256 => "crc32c+async_sha256",
            Self::Crc32cAsyncBlake3 => "crc32c+async_blake3",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlabLayout {
    pub key_offset: u64,
    pub key_len: u64,
    pub value_offset: u64,
    pub value_len: u64,
    pub meta_offset: u64,
    pub meta_len: u64,
    pub total_len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub magic: [u8; 8],
    pub schema_version: u32,
    pub encoding: KvEncodingV2,
    pub model_hash: [u8; 32],
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
    pub layout: SlabLayout,
    pub group_size: u32,
    pub flags: u32,
    pub checksum_mode: ChecksumMode,
    pub fp16_k_layers: u8,
    pub crc32c: u32,
    pub sha256: [u8; 32],
}

#[derive(Clone, Debug, Default)]
pub struct VerifyOptions {
    pub max_frame_bytes: u64,
    pub allow_unverified: bool,
    pub allow_unverified_async_digest: bool,
    pub expected_digest_hex: Option<String>,
}

impl VerifyOptions {
    pub fn strict() -> Self {
        Self {
            max_frame_bytes: DEFAULT_MAX_FRAME_BYTES,
            allow_unverified: false,
            allow_unverified_async_digest: false,
            expected_digest_hex: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedFrameInfo {
    pub header: FrameHeader,
    pub computed_crc32c: Option<u32>,
    pub computed_sha256: Option<[u8; 32]>,
}

/// Align `value` upward to `SLAB_ALIGN` (64 bytes) using checked arithmetic.
pub const fn align_up_64(value: u64) -> Option<u64> {
    let align = SLAB_ALIGN as u64;
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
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
    if num_layers == 0
        || num_kv_heads == 0
        || head_dim == 0
        || seq_len == 0
        || num_layers > MAX_NUM_LAYERS
        || num_kv_heads > MAX_NUM_KV_HEADS
        || head_dim > MAX_HEAD_DIM
        || seq_len > MAX_SEQ_LEN
    {
        return None;
    }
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
            if head_dim % 2 != 0 || !head_dim.is_power_of_two() || head_dim > MAX_ROTATED_HEAD_DIM
            {
                return None;
            }
            let half = vecs.checked_mul(d / 2)?;
            Some((half, half, vecs.checked_mul(6)?))
        }
        KvEncodingV2::RotatedK4V4L01Fp16 => {
            if head_dim % 2 != 0
                || !head_dim.is_power_of_two()
                || head_dim > MAX_ROTATED_HEAD_DIM
                || fp16_k_layers > u32::from(u8::MAX)
                || fp16_k_layers > num_layers
            {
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
        KvEncodingV2::RotatedUnbiasedK3V2 => {
            sub3bit_sizes(vecs, num_layers, num_kv_heads, head_dim, 3, 2)
        }
        KvEncodingV2::RotatedUnbiasedK2V3 => {
            sub3bit_sizes(vecs, num_layers, num_kv_heads, head_dim, 2, 3)
        }
        KvEncodingV2::RotatedUnbiasedK2V2 => {
            sub3bit_sizes(vecs, num_layers, num_kv_heads, head_dim, 2, 2)
        }
    }
}

/// Compute canonical 64-byte-aligned offsets and total frame length matching `KvShape.layout`.
pub fn slab_layout_v2(
    encoding: KvEncodingV2,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    fp16_k_layers: u32,
) -> Option<SlabLayout> {
    let (key_len, value_len, meta_len) = slab_sizes_v2(
        encoding,
        num_layers,
        num_kv_heads,
        head_dim,
        seq_len,
        fp16_k_layers,
    )?;
    let key_offset = HEADER_LEN as u64;
    let value_offset = align_up_64(key_offset.checked_add(key_len)?)?;
    let meta_offset = align_up_64(value_offset.checked_add(value_len)?)?;
    let total_len = align_up_64(meta_offset.checked_add(meta_len)?)?;
    Some(SlabLayout {
        key_offset,
        key_len,
        value_offset,
        value_len,
        meta_offset,
        meta_len,
        total_len,
    })
}

/// Sub-3-bit slabs: bit-packed codes per vector plus FP16 K/V scales (`4 * vecs`)
/// and FP16 per-`(layer, kv_head)` key mean `mu_k` (`2 * num_layers * num_kv_heads * head_dim`).
fn sub3bit_sizes(
    vecs: u64,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    k_bits: u64,
    v_bits: u64,
) -> Option<(u64, u64, u64)> {
    if !head_dim.is_power_of_two()
        || !(MIN_SUB3BIT_HEAD_DIM..=MAX_ROTATED_HEAD_DIM).contains(&head_dim)
    {
        return None;
    }
    let d = u64::from(head_dim);
    let scales_len = vecs.checked_mul(4)?;
    let mu_k_len = u64::from(num_layers)
        .checked_mul(u64::from(num_kv_heads))?
        .checked_mul(d)?
        .checked_mul(2)?;
    Some((
        vecs.checked_mul(d * k_bits / 8)?,
        vecs.checked_mul(d * v_bits / 8)?,
        scales_len.checked_add(mu_k_len)?,
    ))
}

/// Pack `MAGKV02\0` header flags word.
pub const fn pack_v2_flags(mode: ChecksumMode, fp16_k_layers: u8) -> u32 {
    (mode as u32 & FLAG_CHECKSUM_MASK) | ((fp16_k_layers as u32) << FLAG_FP16_K_LAYERS_SHIFT)
}

/// Verify that `fabric/kv_codec.py` and this module agree on header layout.
pub const fn header_is_cacheline_aligned() -> bool {
    HEADER_LEN == 3 * SLAB_ALIGN
}

const fn build_crc32c_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0usize;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY_REVERSED;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32C_TABLE: [u32; 256] = build_crc32c_table();

/// Update Castagnoli CRC32C over `data` starting from `seed`.
pub fn crc32c_update(seed: u32, data: &[u8]) -> u32 {
    let mut crc = !seed;
    for &byte in data {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

/// Compute Castagnoli CRC32C over a single buffer.
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}

/// Compute streaming Castagnoli CRC32C across multiple slices.
pub fn crc32c_parts(parts: &[&[u8]]) -> u32 {
    let mut acc = 0u32;
    for part in parts {
        acc = crc32c_update(acc, part);
    }
    acc
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const fn new() -> Self {
        Self {
            state: [
                0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
                0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let off = i * 4;
            w[i] = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = need.min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Compute FIPS 180-4 SHA-256 across multiple slices without external crates.
pub fn sha256_parts(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    hasher.finalize()
}

/// Compute FIPS 180-4 SHA-256 over a single buffer.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    sha256_parts(&[data])
}

/// Deterministic SHA-256 model fingerprint matching Python `model_hash_for`.
pub fn model_hash_for(model_name: &str) -> [u8; 32] {
    sha256_parts(&[b"magnitude-kv-model-v1:", model_name.as_bytes()])
}

/// Constant-time byte-slice comparison for digest checks.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

pub fn decode_hex32(input: &str) -> Option<[u8; 32]> {
    let norm = input.trim();
    if norm.len() != 64 || !norm.is_ascii() {
        return None;
    }
    let bytes = norm.as_bytes();
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn read_u32_le(buf: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([buf[offset], buf[offset + 1], buf[offset + 2], buf[offset + 3]])
}

fn read_u64_le(buf: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
        buf[offset + 4],
        buf[offset + 5],
        buf[offset + 6],
        buf[offset + 7],
    ])
}

fn all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

/// Parse and strictly validate a `MAGKV01\0` or `MAGKV02\0` header matching `fabric/kv_codec.py`.
pub fn parse_header(
    frame: &[u8],
    max_frame_bytes: u64,
    allow_unverified: bool,
) -> Result<FrameHeader, String> {
    if max_frame_bytes == 0 || max_frame_bytes > HARD_MAX_FRAME_BYTES {
        return Err(format!(
            "max_frame_bytes must be in 1..={HARD_MAX_FRAME_BYTES}, got {max_frame_bytes}"
        ));
    }
    if frame.len() < HEADER_LEN {
        return Err(format!(
            "frame too short: got {} bytes, need at least {HEADER_LEN}",
            frame.len()
        ));
    }

    let mut magic = [0u8; 8];
    magic.copy_from_slice(&frame[OFF_MAGIC..OFF_MAGIC + 8]);
    if magic != MAGIC_V1 && magic != MAGIC_V2 {
        return Err(format!("bad MAGKV magic bytes: {magic:?}"));
    }

    let schema_version = read_u32_le(frame, OFF_VERSION);
    if magic == MAGIC_V1 && schema_version != SCHEMA_V1 {
        return Err(format!("MAGKV01 magic with unsupported version {schema_version}"));
    }
    if magic == MAGIC_V2 && schema_version != SCHEMA_V2 {
        return Err(format!("MAGKV02 magic with unsupported version {schema_version}"));
    }

    let raw_enc = read_u32_le(frame, OFF_ENCODING);
    let encoding =
        KvEncodingV2::from_u32(raw_enc).ok_or_else(|| format!("unknown KV encoding id: {raw_enc}"))?;
    if schema_version == SCHEMA_V1 && encoding.requires_schema_v2() {
        return Err(format!(
            "MAGKV01 does not permit encoding id {raw_enc} ({})",
            encoding.cli_name()
        ));
    }

    let mut model_hash = [0u8; 32];
    model_hash.copy_from_slice(&frame[OFF_MODEL_HASH..OFF_MODEL_HASH + 32]);

    let num_layers = read_u32_le(frame, OFF_NUM_LAYERS);
    let num_kv_heads = read_u32_le(frame, OFF_NUM_KV_HEADS);
    let head_dim = read_u32_le(frame, OFF_HEAD_DIM);
    let seq_len = read_u32_le(frame, OFF_SEQ_LEN);

    let key_offset = read_u64_le(frame, OFF_KEY_OFFSET);
    let key_len = read_u64_le(frame, OFF_KEY_LEN);
    let value_offset = read_u64_le(frame, OFF_VALUE_OFFSET);
    let value_len = read_u64_le(frame, OFF_VALUE_LEN);
    let meta_offset = read_u64_le(frame, OFF_META_OFFSET);
    let meta_len = read_u64_le(frame, OFF_META_LEN);
    let total_len = read_u64_le(frame, OFF_TOTAL_LEN);

    let group_size = read_u32_le(frame, OFF_GROUP_SIZE);
    let flags = read_u32_le(frame, OFF_FLAGS);

    if !all_zero(&frame[OFF_RESERVED..HEADER_LEN]) {
        return Err("header reserved bytes are non-zero".to_string());
    }

    let (checksum_mode, fp16_k_layers, crc32c_val, sha256_val) = if schema_version == SCHEMA_V1 {
        if flags != 0 {
            return Err(format!(
                "invalid MAGKV01 header flags: 0x{flags:08x} (expected 0)"
            ));
        }
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&frame[OFF_DIGEST..OFF_DIGEST + 32]);
        (ChecksumMode::None, 0u8, 0u32, digest)
    } else {
        if (flags & FLAG_RESERVED_MASK) != 0 {
            return Err(format!(
                "invalid MAGKV02 reserved flag bits set: 0x{flags:08x}"
            ));
        }
        let mode = ChecksumMode::from_u32(flags & FLAG_CHECKSUM_MASK)
            .ok_or_else(|| format!("invalid MAGKV02 checksum mode in flags: 0x{flags:08x}"))?;
        let layers = ((flags >> FLAG_FP16_K_LAYERS_SHIFT) & FLAG_FP16_K_LAYERS_MASK) as u8;
        if encoding != KvEncodingV2::RotatedK4V4L01Fp16 && layers != 0 {
            return Err(format!(
                "fp16_k_layers must be 0 for {}, got {layers}",
                encoding.cli_name()
            ));
        }
        if !all_zero(&frame[OFF_DIGEST + 4..OFF_RESERVED]) {
            return Err("MAGKV02 header digest padding bytes [132..160) must be zero".to_string());
        }
        let crc = read_u32_le(frame, OFF_DIGEST);
        if mode == ChecksumMode::None {
            if crc != 0 {
                return Err(format!(
                    "MAGKV02 checksum bytes [128..132) must be zero when checksum_mode=NONE (got 0x{crc:08x})"
                ));
            }
            if !allow_unverified {
                return Err(
                    "MAGKV02 ChecksumMode.NONE is disallowed by default; pass --allow-unverified to opt in"
                        .to_string(),
                );
            }
        }
        (mode, layers, crc, [0u8; 32])
    };

    let expected_layout = slab_layout_v2(
        encoding,
        num_layers,
        num_kv_heads,
        head_dim,
        seq_len,
        u32::from(fp16_k_layers),
    )
    .ok_or_else(|| "invalid KV geometry or encoding dimensions".to_string())?;

    if expected_layout.total_len > max_frame_bytes {
        return Err(format!(
            "frame size {} exceeds max_frame_bytes ({max_frame_bytes})",
            expected_layout.total_len
        ));
    }

    let expected_group = encoding.group_size_for(head_dim);
    if group_size != expected_group {
        return Err(format!(
            "invalid group_size {group_size} for {} (expected {expected_group})",
            encoding.cli_name()
        ));
    }

    let actual_layout = SlabLayout {
        key_offset,
        key_len,
        value_offset,
        value_len,
        meta_offset,
        meta_len,
        total_len,
    };
    if actual_layout != expected_layout {
        return Err("header slab layout does not match canonical 64-byte aligned geometry".to_string());
    }

    Ok(FrameHeader {
        magic,
        schema_version,
        encoding,
        model_hash,
        num_layers,
        num_kv_heads,
        head_dim,
        seq_len,
        layout: actual_layout,
        group_size,
        flags,
        checksum_mode,
        fp16_k_layers,
        crc32c: crc32c_val,
        sha256: sha256_val,
    })
}

/// Strictly validate a full `MAGKV01\0` or `MAGKV02\0` frame, including alignment padding and digests.
pub fn verify_frame(frame: &[u8], opts: &VerifyOptions) -> Result<VerifiedFrameInfo, String> {
    let header = parse_header(frame, opts.max_frame_bytes, opts.allow_unverified)?;
    if (frame.len() as u64) != header.layout.total_len {
        return Err(format!(
            "frame length mismatch: header declares {} bytes, buffer has {}",
            header.layout.total_len,
            frame.len()
        ));
    }

    let k1 = (header.layout.key_offset + header.layout.key_len) as usize;
    let v0 = header.layout.value_offset as usize;
    let v1 = (header.layout.value_offset + header.layout.value_len) as usize;
    let m0 = header.layout.meta_offset as usize;
    let m1 = (header.layout.meta_offset + header.layout.meta_len) as usize;
    if !all_zero(&frame[k1..v0]) {
        return Err(format!("non-zero padding byte in range [{k1}, {v0})"));
    }
    if !all_zero(&frame[v1..m0]) {
        return Err(format!("non-zero padding byte in range [{v1}, {m0})"));
    }
    if !all_zero(&frame[m1..frame.len()]) {
        return Err(format!("non-zero padding byte in range [{m1}, {})", frame.len()));
    }

    let digest_parts = [&frame[..OFF_DIGEST], &frame[OFF_RESERVED..HEADER_LEN], &frame[HEADER_LEN..]];

    if header.schema_version == SCHEMA_V1 {
        if opts.expected_digest_hex.is_some() {
            return Err("expected_digest_hex is only supported for MAGKV02 async digest modes".to_string());
        }
        let computed = sha256_parts(&digest_parts);
        if !ct_eq(&computed, &header.sha256) {
            return Err(format!(
                "MAGKV01 SHA-256 mismatch: header={}, computed={}",
                hex_encode(&header.sha256),
                hex_encode(&computed)
            ));
        }
        return Ok(VerifiedFrameInfo {
            header,
            computed_crc32c: None,
            computed_sha256: Some(computed),
        });
    }

    match header.checksum_mode {
        ChecksumMode::None => {
            if opts.expected_digest_hex.is_some() {
                return Err(
                    "expected_digest_hex is only supported for MAGKV02 async digest modes"
                        .to_string(),
                );
            }
            if !opts.allow_unverified {
                return Err(
                    "MAGKV02 ChecksumMode.NONE is disallowed by default; pass --allow-unverified to opt in"
                        .to_string(),
                );
            }
            Ok(VerifiedFrameInfo {
                header,
                computed_crc32c: None,
                computed_sha256: None,
            })
        }
        ChecksumMode::Crc32c => {
            if opts.expected_digest_hex.is_some() {
                return Err(
                    "expected_digest_hex is only supported for MAGKV02 async digest modes"
                        .to_string(),
                );
            }
            let computed = crc32c_parts(&digest_parts);
            if computed != header.crc32c {
                return Err(format!(
                    "MAGKV02 CRC32C mismatch: header=0x{:08x}, computed=0x{computed:08x}",
                    header.crc32c
                ));
            }
            Ok(VerifiedFrameInfo {
                header,
                computed_crc32c: Some(computed),
                computed_sha256: None,
            })
        }
        ChecksumMode::Crc32cAsyncSha256 => {
            let computed_crc = crc32c_parts(&digest_parts);
            if computed_crc != header.crc32c {
                return Err(format!(
                    "MAGKV02 CRC32C mismatch: header=0x{:08x}, computed=0x{computed_crc:08x}",
                    header.crc32c
                ));
            }
            let computed_sha = if let Some(ref expected_hex) = opts.expected_digest_hex {
                let expected = decode_hex32(expected_hex)
                    .ok_or_else(|| "expected_digest_hex must be 64 valid hex chars".to_string())?;
                let actual = sha256(frame);
                if !ct_eq(&actual, &expected) {
                    return Err(format!(
                        "MAGKV02 async sha256 digest mismatch: expected={}, computed={}",
                        hex_encode(&expected),
                        hex_encode(&actual)
                    ));
                }
                Some(actual)
            } else if opts.allow_unverified_async_digest {
                None
            } else {
                return Err(
                    "MAGKV02 checksum_mode=CRC32C_ASYNC_SHA256 requires out-of-band sha256 verification; pass --expected-digest-hex or --allow-unverified-async-digest"
                        .to_string(),
                );
            };
            Ok(VerifiedFrameInfo {
                header,
                computed_crc32c: Some(computed_crc),
                computed_sha256: computed_sha,
            })
        }
        ChecksumMode::Crc32cAsyncBlake3 => {
            let computed_crc = crc32c_parts(&digest_parts);
            if computed_crc != header.crc32c {
                return Err(format!(
                    "MAGKV02 CRC32C mismatch: header=0x{:08x}, computed=0x{computed_crc:08x}",
                    header.crc32c
                ));
            }
            if opts.expected_digest_hex.is_some() {
                return Err(
                    "MAGKV02 async blake3 digest verification is unavailable in std-only Rust harness"
                        .to_string(),
                );
            }
            if !opts.allow_unverified_async_digest {
                return Err(
                    "MAGKV02 checksum_mode=CRC32C_ASYNC_BLAKE3 requires out-of-band blake3 verification; pass --allow-unverified-async-digest to accept CRC32C-only verification"
                        .to_string(),
                );
            }
            Ok(VerifiedFrameInfo {
                header,
                computed_crc32c: Some(computed_crc),
                computed_sha256: None,
            })
        }
    }
}

/// Build a synthetic valid frame for unit tests and CLI self-tests.
pub fn build_test_frame(
    encoding: KvEncodingV2,
    schema_version: u32,
    checksum_mode: ChecksumMode,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    fp16_k_layers: u8,
) -> Result<Vec<u8>, String> {
    if schema_version == SCHEMA_V1 && encoding.requires_schema_v2() {
        return Err("MAGKV01 does not support v2-only encoding".to_string());
    }
    let eff_fp16 = if encoding == KvEncodingV2::RotatedK4V4L01Fp16 {
        u32::from(fp16_k_layers)
    } else {
        0
    };
    let layout = slab_layout_v2(encoding, num_layers, num_kv_heads, head_dim, seq_len, eff_fp16)
        .ok_or_else(|| "invalid dimensions".to_string())?;
    let mut buf = vec![0u8; layout.total_len as usize];
    let magic = if schema_version == SCHEMA_V1 { MAGIC_V1 } else { MAGIC_V2 };
    let flags = if schema_version == SCHEMA_V1 {
        0
    } else {
        pack_v2_flags(checksum_mode, eff_fp16 as u8)
    };

    buf[OFF_MAGIC..OFF_MAGIC + 8].copy_from_slice(&magic);
    buf[OFF_VERSION..OFF_VERSION + 4].copy_from_slice(&schema_version.to_le_bytes());
    buf[OFF_ENCODING..OFF_ENCODING + 4].copy_from_slice(&(encoding as u32).to_le_bytes());
    buf[OFF_MODEL_HASH..OFF_MODEL_HASH + 32].copy_from_slice(&model_hash_for("tiny"));
    buf[OFF_NUM_LAYERS..OFF_NUM_LAYERS + 4].copy_from_slice(&num_layers.to_le_bytes());
    buf[OFF_NUM_KV_HEADS..OFF_NUM_KV_HEADS + 4].copy_from_slice(&num_kv_heads.to_le_bytes());
    buf[OFF_HEAD_DIM..OFF_HEAD_DIM + 4].copy_from_slice(&head_dim.to_le_bytes());
    buf[OFF_SEQ_LEN..OFF_SEQ_LEN + 4].copy_from_slice(&seq_len.to_le_bytes());
    buf[OFF_KEY_OFFSET..OFF_KEY_OFFSET + 8].copy_from_slice(&layout.key_offset.to_le_bytes());
    buf[OFF_KEY_LEN..OFF_KEY_LEN + 8].copy_from_slice(&layout.key_len.to_le_bytes());
    buf[OFF_VALUE_OFFSET..OFF_VALUE_OFFSET + 8].copy_from_slice(&layout.value_offset.to_le_bytes());
    buf[OFF_VALUE_LEN..OFF_VALUE_LEN + 8].copy_from_slice(&layout.value_len.to_le_bytes());
    buf[OFF_META_OFFSET..OFF_META_OFFSET + 8].copy_from_slice(&layout.meta_offset.to_le_bytes());
    buf[OFF_META_LEN..OFF_META_LEN + 8].copy_from_slice(&layout.meta_len.to_le_bytes());
    buf[OFF_TOTAL_LEN..OFF_TOTAL_LEN + 8].copy_from_slice(&layout.total_len.to_le_bytes());
    buf[OFF_GROUP_SIZE..OFF_GROUP_SIZE + 4]
        .copy_from_slice(&encoding.group_size_for(head_dim).to_le_bytes());
    buf[OFF_FLAGS..OFF_FLAGS + 4].copy_from_slice(&flags.to_le_bytes());

    let k0 = layout.key_offset as usize;
    let k1 = k0 + layout.key_len as usize;
    for (i, slot) in buf[k0..k1].iter_mut().enumerate() {
        *slot = ((i * 37 + 11) & 0xFF) as u8;
    }

    if schema_version == SCHEMA_V1 {
        let digest = sha256_parts(&[&buf[..OFF_DIGEST], &buf[OFF_RESERVED..HEADER_LEN], &buf[HEADER_LEN..]]);
        buf[OFF_DIGEST..OFF_DIGEST + 32].copy_from_slice(&digest);
    } else if checksum_mode != ChecksumMode::None {
        let crc = crc32c_parts(&[&buf[..OFF_DIGEST], &buf[OFF_RESERVED..HEADER_LEN], &buf[HEADER_LEN..]]);
        buf[OFF_DIGEST..OFF_DIGEST + 4].copy_from_slice(&crc.to_le_bytes());
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sub3bit_slab_sizes_match_python() {
        let size = |e| slab_sizes_v2(e, 1, 1, 128, 1, 0);
        // 4 B per-vector FP16 scales + 256 B per-(layer, kv_head) FP16 mu_k = 260 B.
        assert_eq!(size(KvEncodingV2::RotatedUnbiasedK3V2), Some((48, 32, 260)));
        assert_eq!(size(KvEncodingV2::RotatedUnbiasedK2V3), Some((32, 48, 260)));
        assert_eq!(size(KvEncodingV2::RotatedUnbiasedK2V2), Some((32, 32, 260)));
        // Multi-layer, multi-head, multi-token: meta = 4 * (L*H*S) + 2 * (L*H*D).
        assert_eq!(
            slab_sizes_v2(KvEncodingV2::RotatedUnbiasedK3V2, 2, 3, 128, 17, 0),
            Some((102 * 48, 102 * 32, 102 * 4 + 2 * 3 * 128 * 2))
        );
        for bad in [4, 96, 1024] {
            assert_eq!(
                slab_sizes_v2(KvEncodingV2::RotatedUnbiasedK2V2, 1, 1, bad, 1, 0),
                None
            );
        }
    }

    #[test]
    fn slab_sizes_validation_rejects_invalid_dims() {
        assert!(header_is_cacheline_aligned());
        assert_eq!(slab_sizes_v2(KvEncodingV2::DenseFp16, 0, 1, 64, 1, 0), None);
        assert_eq!(slab_sizes_v2(KvEncodingV2::DenseFp16, 1, 0, 64, 1, 0), None);
        assert_eq!(slab_sizes_v2(KvEncodingV2::DenseFp16, 1, 1, 0, 1, 0), None);
        assert_eq!(slab_sizes_v2(KvEncodingV2::DenseFp16, 1, 1, 64, 0, 0), None);
        assert_eq!(slab_sizes_v2(KvEncodingV2::RotatedK4V4, 1, 1, 96, 1, 0), None);
        assert_eq!(slab_sizes_v2(KvEncodingV2::RotatedK4V4, 1, 1, 1024, 1, 0), None);
        assert_eq!(
            slab_sizes_v2(KvEncodingV2::RotatedK4V4L01Fp16, 1, 1, 64, 1, 2),
            None
        );
        assert_eq!(
            slab_sizes_v2(KvEncodingV2::AffineK8V4, 1, 1, 48, 1, 0),
            None
        );
    }

    #[test]
    fn crc32c_matches_rfc3720_and_streaming() {
        assert_eq!(crc32c(b""), 0);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_parts(&[b"1234", b"5", b"6789"]), 0xE306_9283);
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            hex_encode(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        let expected = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1";
        assert_eq!(hex_encode(&sha256(msg)), expected);
        assert_eq!(hex_encode(&sha256_parts(&[&msg[..13], &msg[13..55], &msg[55..]])), expected);
    }

    #[test]
    fn magkv01_and_magkv02_verify_and_reject_corruption() {
        let strict = VerifyOptions::strict();

        // Valid MAGKV01 encodings 0..=2.
        for enc in [
            KvEncodingV2::DenseFp16,
            KvEncodingV2::AffineK8V4,
            KvEncodingV2::RotatedK4V4,
        ] {
            let mut frame = build_test_frame(enc, SCHEMA_V1, ChecksumMode::None, 2, 2, 64, 4, 0)
                .expect("build v1 frame");
            let info = verify_frame(&frame, &strict).expect("valid v1 frame");
            assert_eq!(info.header.schema_version, SCHEMA_V1);
            assert_eq!(info.header.encoding, enc);
            assert!(info.computed_sha256.is_some());

            // Payload bit flip must fail SHA-256 verification.
            frame[HEADER_LEN] ^= 0x01;
            assert!(verify_frame(&frame, &strict).is_err());
        }

        // Valid MAGKV02 encodings 0..=6 with CRC32C.
        for enc in [
            KvEncodingV2::DenseFp16,
            KvEncodingV2::AffineK8V4,
            KvEncodingV2::RotatedK4V4,
            KvEncodingV2::RotatedK4V4L01Fp16,
            KvEncodingV2::RotatedUnbiasedK3V2,
            KvEncodingV2::RotatedUnbiasedK2V3,
            KvEncodingV2::RotatedUnbiasedK2V2,
        ] {
            let fp16_l = if enc == KvEncodingV2::RotatedK4V4L01Fp16 { 1 } else { 0 };
            let mut frame = build_test_frame(enc, SCHEMA_V2, ChecksumMode::Crc32c, 2, 2, 64, 4, fp16_l)
                .expect("build v2 frame");
            let info = verify_frame(&frame, &strict).expect("valid v2 frame");
            assert_eq!(info.header.schema_version, SCHEMA_V2);
            assert_eq!(info.header.encoding, enc);
            assert_eq!(info.header.checksum_mode, ChecksumMode::Crc32c);
            assert!(info.computed_crc32c.is_some());

            // Payload bit flip must fail CRC32C verification.
            frame[HEADER_LEN] ^= 0x04;
            assert!(verify_frame(&frame, &strict).is_err());
        }

        // Non-zero tail padding in sub-3-bit frame must fail.
        let mut padded = build_test_frame(
            KvEncodingV2::RotatedUnbiasedK2V2,
            SCHEMA_V2,
            ChecksumMode::Crc32c,
            1,
            1,
            64,
            1,
            0,
        )
        .expect("build padded frame");
        let last = padded.len() - 1;
        padded[last] = 0xAA;
        let new_crc = crc32c_parts(&[&padded[..OFF_DIGEST], &padded[OFF_RESERVED..HEADER_LEN], &padded[HEADER_LEN..]]);
        padded[OFF_DIGEST..OFF_DIGEST + 4].copy_from_slice(&new_crc.to_le_bytes());
        assert!(verify_frame(&padded, &strict).is_err());

        // MAGKV02 ChecksumMode::None denied by default, allowed with allow_unverified.
        let unverified = build_test_frame(
            KvEncodingV2::DenseFp16,
            SCHEMA_V2,
            ChecksumMode::None,
            1,
            1,
            64,
            1,
            0,
        )
        .expect("build unverified frame");
        assert!(verify_frame(&unverified, &strict).is_err());
        let allow_opts = VerifyOptions {
            allow_unverified: true,
            ..VerifyOptions::strict()
        };
        assert!(verify_frame(&unverified, &allow_opts).is_ok());

        // MAGKV02 async SHA-256 verified when digest supplied, rejected when missing or wrong.
        let async_sha = build_test_frame(
            KvEncodingV2::AffineK8V4,
            SCHEMA_V2,
            ChecksumMode::Crc32cAsyncSha256,
            1,
            1,
            64,
            2,
            0,
        )
        .expect("build async sha frame");
        assert!(verify_frame(&async_sha, &strict).is_err());
        let good_hex = hex_encode(&sha256(&async_sha));
        let good_opts = VerifyOptions {
            expected_digest_hex: Some(good_hex),
            ..VerifyOptions::strict()
        };
        assert!(verify_frame(&async_sha, &good_opts).is_ok());
        let bad_opts = VerifyOptions {
            expected_digest_hex: Some("0".repeat(64)),
            ..VerifyOptions::strict()
        };
        assert!(verify_frame(&async_sha, &bad_opts).is_err());

        // MAGKV02 async BLAKE3 fails closed when digest supplied (no BLAKE3 in std Rust).
        let async_b3 = build_test_frame(
            KvEncodingV2::AffineK8V4,
            SCHEMA_V2,
            ChecksumMode::Crc32cAsyncBlake3,
            1,
            1,
            64,
            2,
            0,
        )
        .expect("build async blake3 frame");
        let b3_opts = VerifyOptions {
            expected_digest_hex: Some("1".repeat(64)),
            ..VerifyOptions::strict()
        };
        assert!(verify_frame(&async_b3, &b3_opts).is_err());
        let b3_allow = VerifyOptions {
            allow_unverified_async_digest: true,
            ..VerifyOptions::strict()
        };
        assert!(verify_frame(&async_b3, &b3_allow).is_ok());

        // MAGKV01 must reject v2-only encoding ids 3..=6.
        let mut forged_v1 = build_test_frame(
            KvEncodingV2::DenseFp16,
            SCHEMA_V1,
            ChecksumMode::None,
            1,
            1,
            64,
            1,
            0,
        )
        .expect("build v1 frame");
        for enc_id in 3u32..=6u32 {
            forged_v1[OFF_ENCODING..OFF_ENCODING + 4].copy_from_slice(&enc_id.to_le_bytes());
            assert!(parse_header(&forged_v1, DEFAULT_MAX_FRAME_BYTES, false).is_err());
        }

        // Non-zero reserved flag bits must fail.
        let mut bad_flags = build_test_frame(
            KvEncodingV2::DenseFp16,
            SCHEMA_V2,
            ChecksumMode::Crc32c,
            1,
            1,
            64,
            1,
            0,
        )
        .expect("build v2 frame");
        bad_flags[OFF_FLAGS..OFF_FLAGS + 4].copy_from_slice(&0x0000_0401u32.to_le_bytes());
        assert!(parse_header(&bad_flags, DEFAULT_MAX_FRAME_BYTES, false).is_err());
    }
}
