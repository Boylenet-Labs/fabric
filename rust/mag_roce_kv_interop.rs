// SPDX-License-Identifier: Apache-2.0
//! Standalone std-only Rust wire-interoperability and verification CLI for
//! `Boylenet-Labs/fabric` (`MAGKV01\0` / `MAGKV02\0` + `MAGTCP01` + `CRC32C`).
//!
//! Scope: this binary verifies wire framing, alignment padding, Castagnoli
//! CRC32C, and FIPS 180-4 SHA-256 checksums, and speaks the cleartext loopback
//! `MAGTCP01` protocol used by `tests/test_rust_interop.py`. It does NOT
//! implement RC-QP RoCEv2 RDMA (`--mode probe` and `--transport rocev2` fail
//! closed without silent TCP fallback).

#[allow(dead_code)]
#[path = "kv_v2_compat.rs"]
mod kv_v2_compat;

use std::env;
use std::fs::File;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use kv_v2_compat::{
    build_test_frame, crc32c, crc32c_update, ct_eq, hex_encode, model_hash_for, parse_header,
    sha256, verify_frame, ChecksumMode, KvEncodingV2, VerifyOptions, DEFAULT_MAX_FRAME_BYTES,
    HARD_MAX_FRAME_BYTES, HEADER_LEN, SCHEMA_V1, SCHEMA_V2,
};

const MAGTCP_MAGIC: &[u8; 8] = b"MAGTCP01";
const MAX_RECEIPT_BYTES: usize = 4096;
const DEFAULT_TIMEOUT_S: u64 = 15;
const MAX_TIMEOUT_S: u64 = 300;

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn json_opt_str(val: Option<&str>) -> String {
    match val {
        Some(s) => format!("\"{}\"", json_escape(s)),
        None => "null".to_string(),
    }
}

fn canonical_profile_name(raw: &str) -> &str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "tiny" => "tiny",
        "qwen3-1.7b" | "qwen3_1_7b" => "qwen3-1.7b",
        "llama-8b" | "llama3-8b" => "llama-8b",
        "gemma4-27b" => "gemma4-27b",
        "qwen4-32b" | "qwen3-32b" | "qwen-32b" => "qwen4-32b",
        _ => raw.trim(),
    }
}

fn take_arg_value(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_u64_arg(raw: &str, flag: &str, min: u64, max: u64) -> Result<u64, String> {
    let val = raw
        .parse::<u64>()
        .map_err(|_| format!("invalid integer for {flag}: {raw}"))?;
    if val < min || val > max {
        return Err(format!("{flag} must be in {min}..={max}, got {val}"));
    }
    Ok(val)
}

fn read_bounded(input: &str, max_bytes: u64) -> Result<Vec<u8>, String> {
    let limit = max_bytes
        .checked_add(1)
        .ok_or_else(|| "max_frame_bytes overflow".to_string())?;
    let mut data = Vec::new();
    let n = if input == "-" {
        io::stdin()
            .lock()
            .take(limit)
            .read_to_end(&mut data)
            .map_err(|e| format!("failed reading stdin: {e}"))?
    } else {
        let file = File::open(input).map_err(|e| format!("failed opening '{input}': {e}"))?;
        file.take(limit)
            .read_to_end(&mut data)
            .map_err(|e| format!("failed reading '{input}': {e}"))?
    };
    if (n as u64) > max_bytes {
        return Err(format!(
            "input exceeds max_frame_bytes ({max_bytes} bytes)"
        ));
    }
    Ok(data)
}

fn compute_gbps(num_bytes: u64, elapsed_ms: f64) -> f64 {
    if elapsed_ms <= 0.0 || !elapsed_ms.is_finite() {
        return 0.0;
    }
    (num_bytes as f64 * 8.0) / (elapsed_ms * 1e6)
}

fn format_magtcp_receipt(
    status: &str,
    iter: u64,
    bytes: u64,
    frame_sha256: &str,
    header_sha256: &str,
    wall_ms: f64,
    throughput_gbps: f64,
    error: Option<&str>,
) -> String {
    format!(
        "{{\"status\":\"{}\",\"iter\":{},\"bytes\":{},\"frame_sha256\":\"{}\",\"header_sha256\":\"{}\",\"wall_ms\":{:.4},\"throughput_gbps\":{:.4},\"error\":{}}}",
        json_escape(status),
        iter,
        bytes,
        json_escape(frame_sha256),
        json_escape(header_sha256),
        wall_ms,
        throughput_gbps,
        json_opt_str(error)
    )
}

fn send_len_json(stream: &mut TcpStream, payload: &str) -> Result<(), String> {
    let raw = payload.as_bytes();
    if raw.len() > MAX_RECEIPT_BYTES {
        return Err(format!("receipt exceeds {MAX_RECEIPT_BYTES} bytes"));
    }
    let len_be = (raw.len() as u32).to_be_bytes();
    stream
        .write_all(&len_be)
        .and_then(|()| stream.write_all(raw))
        .and_then(|()| stream.flush())
        .map_err(|e| format!("failed sending receipt: {e}"))
}

#[derive(Clone, Debug)]
struct ServerConfig {
    transport: String,
    bind: String,
    encoding: Option<KvEncodingV2>,
    profile: Option<String>,
    seq_len: Option<u32>,
    iters: u64,
    timeout_s: u64,
    max_frame_bytes: u64,
}

fn read_exact_deadline(
    stream: &mut TcpStream,
    buf: &mut [u8],
    deadline: Instant,
    label: &str,
) -> Result<(), String> {
    let mut offset = 0usize;
    while offset < buf.len() {
        let now = Instant::now();
        if now >= deadline {
            return Err(format!("deadline exceeded while reading {label}"));
        }
        stream
            .set_read_timeout(Some(deadline - now))
            .map_err(|e| format!("failed updating read timeout: {e}"))?;
        let end = buf.len().min(offset + 64 * 1024);
        match stream.read(&mut buf[offset..end]) {
            Ok(0) => {
                return Err(format!(
                    "peer closed connection while reading {label} ({offset}/{} bytes)",
                    buf.len()
                ));
            }
            Ok(n) => offset += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("failed reading {label}: {e}")),
        }
    }
    Ok(())
}

fn handle_magtcp01_conn(
    mut stream: TcpStream,
    iter: u64,
    cfg: &ServerConfig,
) -> Result<(), String> {
    stream
        .set_nonblocking(false)
        .map_err(|e| format!("failed setting blocking socket mode: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(cfg.timeout_s);
    let timeout = Some(Duration::from_secs(cfg.timeout_s));
    stream
        .set_read_timeout(timeout)
        .map_err(|e| format!("failed setting read timeout: {e}"))?;
    stream
        .set_write_timeout(timeout)
        .map_err(|e| format!("failed setting write timeout: {e}"))?;
    let _ = stream.set_nodelay(true);

    let mut magic = [0u8; 8];
    read_exact_deadline(&mut stream, &mut magic, deadline, "MAGTCP01 magic")?;
    if &magic != MAGTCP_MAGIC {
        let msg = format!("bad MAGTCP01 magic: {magic:?}");
        let _ = send_len_json(
            &mut stream,
            &format_magtcp_receipt("FAIL", iter, 0, "", "", 0.0, 0.0, Some(&msg)),
        );
        return Err(msg);
    }

    let mut len_buf = [0u8; 8];
    read_exact_deadline(&mut stream, &mut len_buf, deadline, "MAGTCP01 length")?;
    let total_len = u64::from_be_bytes(len_buf);
    if total_len < HEADER_LEN as u64 || total_len > cfg.max_frame_bytes {
        let msg = format!(
            "invalid MAGTCP01 frame length: {total_len} (max {})",
            cfg.max_frame_bytes
        );
        let _ = send_len_json(
            &mut stream,
            &format_magtcp_receipt("FAIL", iter, total_len, "", "", 0.0, 0.0, Some(&msg)),
        );
        return Err(msg);
    }

    let mut expected_sha = [0u8; 32];
    read_exact_deadline(&mut stream, &mut expected_sha, deadline, "MAGTCP01 sha256")?;

    let t0 = Instant::now();
    let mut hdr_buf = [0u8; HEADER_LEN];
    read_exact_deadline(&mut stream, &mut hdr_buf, deadline, "MAGKV01 header")?;

    let parsed = match parse_header(&hdr_buf, cfg.max_frame_bytes, false) {
        Ok(h) => h,
        Err(err) => {
            let msg = format!("invalid MAGKV01 header: {err}");
            let _ = send_len_json(
                &mut stream,
                &format_magtcp_receipt("FAIL", iter, total_len, "", "", 0.0, 0.0, Some(&msg)),
            );
            return Err(msg);
        }
    };
    if parsed.schema_version != SCHEMA_V1 {
        let msg = "MAGTCP01 requires MAGKV01 (schema_version=1)".to_string();
        let _ = send_len_json(
            &mut stream,
            &format_magtcp_receipt("FAIL", iter, total_len, "", "", 0.0, 0.0, Some(&msg)),
        );
        return Err(msg);
    }
    if parsed.layout.total_len != total_len {
        let msg = format!(
            "MAGTCP01 length ({total_len}) != MAGKV01 total_len ({})",
            parsed.layout.total_len
        );
        let _ = send_len_json(
            &mut stream,
            &format_magtcp_receipt("FAIL", iter, total_len, "", "", 0.0, 0.0, Some(&msg)),
        );
        return Err(msg);
    }
    if let Some(exp_enc) = cfg.encoding {
        if parsed.encoding != exp_enc {
            let msg = format!(
                "encoding mismatch: expected {}, got {}",
                exp_enc.cli_name(),
                parsed.encoding.cli_name()
            );
            let _ = send_len_json(
                &mut stream,
                &format_magtcp_receipt("FAIL", iter, total_len, "", "", 0.0, 0.0, Some(&msg)),
            );
            return Err(msg);
        }
    }
    if let Some(exp_seq) = cfg.seq_len {
        if parsed.seq_len != exp_seq {
            let msg = format!(
                "seq_len mismatch: expected {exp_seq}, got {}",
                parsed.seq_len
            );
            let _ = send_len_json(
                &mut stream,
                &format_magtcp_receipt("FAIL", iter, total_len, "", "", 0.0, 0.0, Some(&msg)),
            );
            return Err(msg);
        }
    }
    if let Some(ref prof) = cfg.profile {
        let exp_hash = model_hash_for(canonical_profile_name(prof));
        if !ct_eq(&parsed.model_hash, &exp_hash) {
            let msg = format!("model_hash mismatch for profile '{prof}'");
            let _ = send_len_json(
                &mut stream,
                &format_magtcp_receipt("FAIL", iter, total_len, "", "", 0.0, 0.0, Some(&msg)),
            );
            return Err(msg);
        }
    }

    let mut frame = vec![0u8; total_len as usize];
    frame[..HEADER_LEN].copy_from_slice(&hdr_buf);
    if total_len > HEADER_LEN as u64 {
        read_exact_deadline(
            &mut stream,
            &mut frame[HEADER_LEN..],
            deadline,
            "MAGKV01 payload",
        )?;
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let actual_sha = sha256(&frame);
    let actual_sha_hex = hex_encode(&actual_sha);
    if !ct_eq(&actual_sha, &expected_sha) {
        let msg = "raw frame SHA-256 mismatch".to_string();
        let _ = send_len_json(
            &mut stream,
            &format_magtcp_receipt(
                "FAIL",
                iter,
                total_len,
                &actual_sha_hex,
                "",
                wall_ms,
                0.0,
                Some(&msg),
            ),
        );
        return Err(msg);
    }

    let verify_opts = VerifyOptions {
        max_frame_bytes: cfg.max_frame_bytes,
        allow_unverified: false,
        allow_unverified_async_digest: false,
        expected_digest_hex: None,
    };
    let info = match verify_frame(&frame, &verify_opts) {
        Ok(v) => v,
        Err(err) => {
            let msg = format!("invalid MAGKV01 frame: {err}");
            let _ = send_len_json(
                &mut stream,
                &format_magtcp_receipt(
                    "FAIL",
                    iter,
                    total_len,
                    &actual_sha_hex,
                    "",
                    wall_ms,
                    0.0,
                    Some(&msg),
                ),
            );
            return Err(msg);
        }
    };
    let hdr_sha_hex = hex_encode(&info.header.sha256);
    let receipt = format_magtcp_receipt(
        "OK",
        iter,
        total_len,
        &actual_sha_hex,
        &hdr_sha_hex,
        wall_ms,
        compute_gbps(total_len, wall_ms),
        None,
    );
    send_len_json(&mut stream, &receipt)
}

fn run_server(cfg: &ServerConfig) -> Result<(), String> {
    if cfg.transport.eq_ignore_ascii_case("rocev2") || cfg.transport.eq_ignore_ascii_case("rdma") {
        return Err(
            "RoCEv2 RDMA transport is unavailable in std-only interop harness; refusing silent TCP fallback"
                .to_string(),
        );
    }
    if !cfg.transport.eq_ignore_ascii_case("tcp") {
        return Err(format!(
            "unsupported transport '{}' (expected tcp)",
            cfg.transport
        ));
    }
    let addr: SocketAddr = cfg
        .bind
        .parse()
        .map_err(|e| format!("invalid --bind socket address '{}': {e}", cfg.bind))?;
    let listener =
        TcpListener::bind(addr).map_err(|e| format!("failed binding to '{addr}': {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed setting nonblocking listener: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("failed querying local_addr: {e}"))?;
    let enc_str = cfg.encoding.map(|e| e.cli_name());
    println!(
        "{{\"bind\":\"{}\",\"mode\":\"server\",\"transport\":\"tcp\",\"protocol\":\"magtcp01\",\"encoding\":{}}}",
        json_escape(&local_addr.to_string()),
        json_opt_str(enc_str)
    );
    io::stdout()
        .flush()
        .map_err(|e| format!("failed flushing stdout: {e}"))?;

    for iter in 0..cfg.iters {
        let accept_deadline = Instant::now() + Duration::from_secs(cfg.timeout_s);
        let stream = loop {
            match listener.accept() {
                Ok((s, _peer)) => break s,
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if Instant::now() >= accept_deadline {
                        return Err(format!(
                            "accept timed out after {}s on iter {iter}",
                            cfg.timeout_s
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(format!("accept failed on iter {iter}: {e}")),
            }
        };
        handle_magtcp01_conn(stream, iter, cfg)?;
    }
    Ok(())
}

fn run_verify(
    input: &str,
    expected_encoding: Option<KvEncodingV2>,
    opts: &VerifyOptions,
) -> Result<(), String> {
    let data = read_bounded(input, opts.max_frame_bytes)?;
    let info = verify_frame(&data, opts)?;
    if let Some(exp) = expected_encoding {
        if info.header.encoding != exp {
            return Err(format!(
                "encoding mismatch: expected {}, got {}",
                exp.cli_name(),
                info.header.encoding.cli_name()
            ));
        }
    }
    let magic_str = String::from_utf8_lossy(&info.header.magic[..7]);
    let crc_hex = info.computed_crc32c.map(|c| format!("{c:08x}"));
    let sha_hex = info.computed_sha256.map(|s| hex_encode(&s));
    println!(
        "{{\"status\":\"OK\",\"magic\":\"{}\",\"schema_version\":{},\"encoding\":\"{}\",\"checksum_mode\":\"{}\",\"fp16_k_layers\":{},\"bytes\":{},\"crc32c_hex\":{},\"sha256_hex\":{},\"error\":null}}",
        json_escape(&magic_str),
        info.header.schema_version,
        info.header.encoding.cli_name(),
        info.header.checksum_mode.as_str(),
        info.header.fp16_k_layers,
        data.len(),
        json_opt_str(crc_hex.as_deref()),
        json_opt_str(sha_hex.as_deref())
    );
    Ok(())
}

fn run_crc32c(input: &str) -> Result<(), String> {
    let mut buf = [0u8; 64 * 1024];
    let mut acc = 0u32;
    let mut total = 0u64;
    let mut reader: Box<dyn Read> = if input == "-" {
        Box::new(io::stdin().lock())
    } else {
        let f = File::open(input).map_err(|e| format!("failed opening '{input}': {e}"))?;
        Box::new(f)
    };
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("failed reading input: {e}"))?;
        if n == 0 {
            break;
        }
        acc = crc32c_update(acc, &buf[..n]);
        total = total.saturating_add(n as u64);
    }
    println!(
        "{{\"status\":\"OK\",\"bytes\":{},\"crc32c_hex\":\"{:08x}\"}}",
        total, acc
    );
    Ok(())
}

fn run_self_test() -> Result<(), String> {
    if crc32c(b"123456789") != 0xE306_9283 {
        return Err("CRC32C RFC 3720 check value failed".to_string());
    }
    if hex_encode(&sha256(b"abc"))
        != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    {
        return Err("SHA-256 NIST vector failed".to_string());
    }
    let strict = VerifyOptions::strict();
    let v1_encs = [
        KvEncodingV2::DenseFp16,
        KvEncodingV2::AffineK8V4,
        KvEncodingV2::RotatedK4V4,
    ];
    for enc in v1_encs {
        let mut frame = build_test_frame(enc, SCHEMA_V1, ChecksumMode::None, 2, 2, 64, 4, 0)?;
        verify_frame(&frame, &strict)?;
        frame[HEADER_LEN] ^= 0x01;
        if verify_frame(&frame, &strict).is_ok() {
            return Err(format!("v1 {} failed to reject corruption", enc.cli_name()));
        }
    }
    let v2_encs = [
        KvEncodingV2::DenseFp16,
        KvEncodingV2::AffineK8V4,
        KvEncodingV2::RotatedK4V4,
        KvEncodingV2::RotatedK4V4L01Fp16,
        KvEncodingV2::RotatedUnbiasedK3V2,
        KvEncodingV2::RotatedUnbiasedK2V3,
        KvEncodingV2::RotatedUnbiasedK2V2,
    ];
    for enc in v2_encs {
        let l01 = if enc == KvEncodingV2::RotatedK4V4L01Fp16 {
            1
        } else {
            0
        };
        let mut frame = build_test_frame(enc, SCHEMA_V2, ChecksumMode::Crc32c, 2, 2, 64, 4, l01)?;
        verify_frame(&frame, &strict)?;
        frame[HEADER_LEN] ^= 0x80;
        if verify_frame(&frame, &strict).is_ok() {
            return Err(format!("v2 {} failed to reject corruption", enc.cli_name()));
        }
    }
    println!(
        "{{\"status\":\"OK\",\"mode\":\"self-test\",\"v1_encodings\":{},\"v2_encodings\":{},\"crc32c_check\":\"e3069283\"}}",
        v1_encs.len(),
        v2_encs.len()
    );
    Ok(())
}

fn dispatch(args: &[String]) -> Result<ExitCode, String> {
    let mut mode: Option<String> = None;
    let mut transport = "tcp".to_string();
    let mut bind = "127.0.0.1:0".to_string();
    let mut encoding: Option<KvEncodingV2> = None;
    let mut profile: Option<String> = None;
    let mut seq_len: Option<u32> = None;
    let mut iters: u64 = 1;
    let mut timeout_s: u64 = DEFAULT_TIMEOUT_S;
    let mut max_frame_bytes: u64 = DEFAULT_MAX_FRAME_BYTES;
    let mut input = "-".to_string();
    let mut allow_unverified = false;
    let mut allow_unverified_async_digest = false;
    let mut expected_digest_hex: Option<String> = None;
    let mut ib_dev: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => mode = Some(take_arg_value(args, &mut i, "--mode")?),
            "--transport" => transport = take_arg_value(args, &mut i, "--transport")?,
            "--bind" => bind = take_arg_value(args, &mut i, "--bind")?,
            "--encoding" => {
                let raw = take_arg_value(args, &mut i, "--encoding")?;
                encoding = Some(
                    KvEncodingV2::from_cli_name(&raw)
                        .ok_or_else(|| format!("unknown --encoding '{raw}'"))?,
                );
            }
            "--profile" => profile = Some(take_arg_value(args, &mut i, "--profile")?),
            "--seq-len" => {
                let raw = take_arg_value(args, &mut i, "--seq-len")?;
                seq_len = Some(parse_u64_arg(&raw, "--seq-len", 1, 1_048_576)? as u32);
            }
            "--iters" => {
                let raw = take_arg_value(args, &mut i, "--iters")?;
                iters = parse_u64_arg(&raw, "--iters", 1, 100_000)?;
            }
            "--timeout-s" => {
                let raw = take_arg_value(args, &mut i, "--timeout-s")?;
                timeout_s = parse_u64_arg(&raw, "--timeout-s", 1, MAX_TIMEOUT_S)?;
            }
            "--max-frame-bytes" => {
                let raw = take_arg_value(args, &mut i, "--max-frame-bytes")?;
                max_frame_bytes = parse_u64_arg(
                    &raw,
                    "--max-frame-bytes",
                    HEADER_LEN as u64,
                    HARD_MAX_FRAME_BYTES,
                )?;
            }
            "--input" => input = take_arg_value(args, &mut i, "--input")?,
            "--ib-dev" => {
                ib_dev = Some(take_arg_value(args, &mut i, "--ib-dev")?);
            }
            "--allow-unverified" => allow_unverified = true,
            "--allow-unverified-async-digest" => allow_unverified_async_digest = true,
            "--expected-digest-hex" => {
                expected_digest_hex = Some(take_arg_value(args, &mut i, "--expected-digest-hex")?);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    if ib_dev.is_some() && mode.as_deref() != Some("probe") {
        return Err("--ib-dev is only supported with --mode probe".to_string());
    }

    match mode.as_deref() {
        Some("server") => {
            let cfg = ServerConfig {
                transport,
                bind,
                encoding,
                profile,
                seq_len,
                iters,
                timeout_s,
                max_frame_bytes,
            };
            run_server(&cfg)?;
            Ok(ExitCode::SUCCESS)
        }
        Some("verify") => {
            let opts = VerifyOptions {
                max_frame_bytes,
                allow_unverified,
                allow_unverified_async_digest,
                expected_digest_hex,
            };
            run_verify(&input, encoding, &opts)?;
            Ok(ExitCode::SUCCESS)
        }
        Some("crc32c") => {
            run_crc32c(&input)?;
            Ok(ExitCode::SUCCESS)
        }
        Some("probe") => {
            println!(
                "{{\"status\":\"UNAVAILABLE\",\"error\":\"std-only interop harness does not implement RC-QP RoCEv2\"}}"
            );
            Ok(ExitCode::from(2))
        }
        Some("self-test") => {
            run_self_test()?;
            Ok(ExitCode::SUCCESS)
        }
        Some(other) => Err(format!(
            "unsupported --mode '{other}' (expected server, verify, crc32c, probe, or self-test)"
        )),
        None => Err("missing required --mode argument".to_string()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(code) => code,
        Err(err) => {
            println!(
                "{{\"status\":\"FAIL\",\"error\":\"{}\"}}",
                json_escape(&err)
            );
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn json_escape_handles_control_and_quotes() {
        assert_eq!(json_escape("a\"b\\c\n\x01"), "a\\\"b\\\\c\\n\\u0001");
    }

    #[test]
    fn magtcp01_loopback_server_roundtrip() {
        let frame = build_test_frame(
            KvEncodingV2::AffineK8V4,
            SCHEMA_V1,
            ChecksumMode::None,
            2,
            2,
            64,
            4,
            0,
        )
        .expect("build v1 frame");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let cfg = ServerConfig {
            transport: "tcp".to_string(),
            bind: addr.to_string(),
            encoding: Some(KvEncodingV2::AffineK8V4),
            profile: Some("tiny".to_string()),
            seq_len: Some(4),
            iters: 1,
            timeout_s: 5,
            max_frame_bytes: DEFAULT_MAX_FRAME_BYTES,
        };
        let srv = thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accept");
            handle_magtcp01_conn(stream, 0, &cfg)
        });

        let mut client = TcpStream::connect(addr).expect("connect");
        let raw_sha = sha256(&frame);
        client.write_all(MAGTCP_MAGIC).expect("write magic");
        client
            .write_all(&(frame.len() as u64).to_be_bytes())
            .expect("write len");
        client.write_all(&raw_sha).expect("write sha");
        client.write_all(&frame).expect("write frame");
        client.flush().expect("flush");

        let mut len_be = [0u8; 4];
        client.read_exact(&mut len_be).expect("read receipt len");
        let n = u32::from_be_bytes(len_be) as usize;
        let mut body = vec![0u8; n];
        client.read_exact(&mut body).expect("read receipt");
        let text = String::from_utf8(body).expect("utf8 receipt");
        assert!(text.contains("\"status\":\"OK\""), "unexpected receipt: {text}");
        srv.join().expect("server thread").expect("server ok");
    }

    #[test]
    fn self_test_and_unknown_flag_behavior() {
        run_self_test().expect("self-test ok");
        assert!(dispatch(&["--bogus".to_string()]).is_err());
        assert_eq!(
            dispatch(&["--mode".to_string(), "probe".to_string()]).expect("probe exit"),
            ExitCode::from(2)
        );
    }
}
