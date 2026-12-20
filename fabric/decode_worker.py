# SPDX-License-Identifier: Apache-2.0
"""Disaggregated decode worker receiving ``MAGKV`` snapshots and streaming tokens."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fabric.checksum import DigestAlgo
from fabric.kv_codec import (
    DEFAULT_MAX_DECODED_BYTES,
    KvEncoding,
    KvSnapshotHeader,
    KvTensors,
    ModelProfile,
    to_transformers_dynamic_cache,
)
from fabric.observatory_emitter import ObservatoryEmitter
from fabric.prefill_worker import MockQwen3Model, PrefillResult, PrefillWorker
from fabric.transport import (
    KvTransport,
    RoceConfig,
    RoceV2Transport,
    TcpZeroCopyTransport,
    TransferReceipt,
    TransportKind,
    make_loopback_pair,
)


class NumpyDynamicCache:
    """Lightweight Hugging Face ``DynamicCache``-compatible container for CPU mode."""

    def __init__(self, tensors: KvTensors) -> None:
        self.key_cache: list[NDArray[np.float16]] = [
            tensors.keys[i].copy() for i in range(tensors.keys.shape[0])
        ]
        self.value_cache: list[NDArray[np.float16]] = [
            tensors.values[i].copy() for i in range(tensors.values.shape[0])
        ]

    @property
    def num_layers(self) -> int:
        return len(self.key_cache)

    @property
    def seq_len(self) -> int:
        return int(self.key_cache[0].shape[1]) if self.key_cache else 0

    def append_token(
        self,
        layer_idx: int,
        k_tok: NDArray[np.float16],
        v_tok: NDArray[np.float16],
    ) -> None:
        """Append one ``(H_kv, 1, D)`` KV token slice to layer ``layer_idx``."""
        self.key_cache[layer_idx] = np.concatenate([self.key_cache[layer_idx], k_tok], axis=1)
        self.value_cache[layer_idx] = np.concatenate([self.value_cache[layer_idx], v_tok], axis=1)

    def to_kv_tensors(self) -> KvTensors:
        return KvTensors(
            keys=np.stack(self.key_cache, axis=0),
            values=np.stack(self.value_cache, axis=0),
        )


@dataclass(frozen=True)
class DecodeTelemetry:
    """End-to-end disaggregated decode telemetry for one request."""

    request_id: str
    encoding: str
    wire_version: int
    transport: str
    num_layers: int
    seq_len: int
    dense_bytes: int
    wire_bytes: int
    compression_ratio: float
    transfer_ms: float
    crc32c_ms: float
    decode_kv_ms: float
    ttft_ms: float
    decode_total_ms: float
    decode_tok_s: float
    throughput_gbps: float
    tokens_generated: list[int]
    crc32c_ok: bool
    async_digest_algo: str | None
    async_digest_hex: str | None
    chunk_count: int = 1


class DecodeWorker:
    """Receives quantized KV frames, reconstructs cache, and streams decoded tokens."""

    def __init__(
        self,
        transport: KvTransport,
        *,
        model_id: str = "qwen3-1.7b",
        use_transformers: bool = False,
        device: str = "cpu",
        async_digest: DigestAlgo | None = None,
        max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
        src_node: str = "prefill-0",
        dst_node: str = "decode-0",
        emitter: ObservatoryEmitter | None = None,
        codec_device: str = "cpu",
        codec_backend: str = "auto",
    ) -> None:
        self.transport = transport
        self.model_id = model_id
        self.use_transformers = use_transformers
        self.device = device
        self.async_digest = async_digest
        self.max_decoded_bytes = max_decoded_bytes
        self.src_node = src_node
        self.dst_node = dst_node
        self.emitter = emitter if emitter is not None else ObservatoryEmitter("")
        self.codec_device = codec_device
        self.codec_backend = codec_backend

    def recv_and_reconstruct(self) -> tuple[str, KvSnapshotHeader, Any, float, TransferReceipt]:
        """Receive single frame or multi-chunk snapshot, verify integrity, return cache."""
        if (
            self.use_transformers
            and self.codec_device != "cpu"
            and hasattr(self.transport, "recv_snapshot_gpu")
        ):
            from fabric.kv_codec_gpu import to_transformers_dynamic_cache_gpu

            req_id, header, gpu_tensors, decode_kv_ms, receipt, _gpu_timing = (
                self.transport.recv_snapshot_gpu(
                    device=self.codec_device,
                    backend=self.codec_backend,
                    async_digest=self.async_digest,
                    max_decoded_bytes=self.max_decoded_bytes,
                )
            )
            t_cache0 = time.perf_counter()
            cache = to_transformers_dynamic_cache_gpu(gpu_tensors)
            decode_kv_ms += (time.perf_counter() - t_cache0) * 1000.0
            return req_id, header, cache, decode_kv_ms, receipt

        req_id, header, tensors, decode_kv_ms, receipt = self.transport.recv_snapshot(
            async_digest=self.async_digest,
            max_decoded_bytes=self.max_decoded_bytes,
        )
        t_cache0 = time.perf_counter()
        if self.use_transformers:
            cache = to_transformers_dynamic_cache(tensors, device=self.device)
        else:
            cache = NumpyDynamicCache(tensors)
        decode_kv_ms += (time.perf_counter() - t_cache0) * 1000.0
        return req_id, header, cache, decode_kv_ms, receipt

    def recv_and_generate(
        self,
        *,
        mock_model: MockQwen3Model | None = None,
        last_prompt_token: int = 0,
        max_new_tokens: int = 8,
        prefill_ms: float = 0.0,
        encode_ms: float = 0.0,
        on_token: Callable[[int, int], None] | None = None,
    ) -> DecodeTelemetry:
        """Receive KV cache and stream ``max_new_tokens`` with full timing telemetry."""
        t_start = time.perf_counter()
        req_id, header, cache, decode_kv_ms, receipt = self.recv_and_reconstruct()
        dense_bytes = header.shape.dense_bytes()

        self.emitter.emit(
            request_id=req_id,
            stage="decode_start",
            src_node=self.src_node,
            dst_node=self.dst_node,
            transport=receipt.transport,
            encoding=header.encoding.cli_name,
            model_id=self.model_id,
            num_layers=header.shape.num_layers,
            seq_len=header.shape.seq_len,
            dense_bytes=dense_bytes,
            wire_bytes=receipt.wire_bytes,
            checksum_mode=header.checksum_mode.name.lower(),
            checksum_ms=receipt.crc32c_ms,
            transfer_ms=receipt.transfer_ms,
            throughput_gbps=receipt.throughput_gbps,
            crc32c_ok=receipt.crc32c_ok,
        )

        tokens: list[int] = []
        ttft_ms = 0.0
        t_gen0 = time.perf_counter()

        if self.use_transformers:
            import torch
            from transformers import AutoModelForCausalLM

            dtype = torch.float16 if self.device != "cpu" else torch.float32
            model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype).to(
                self.device
            )
            model.eval()
            cur = torch.tensor([[last_prompt_token]], dtype=torch.long, device=self.device)
            past = cache
            with torch.no_grad():
                for step in range(max_new_tokens):
                    out = model(input_ids=cur, past_key_values=past, use_cache=True)
                    tok = int(torch.argmax(out.logits[0, -1]).item())
                    past = out.past_key_values
                    cur = torch.tensor([[tok]], dtype=torch.long, device=self.device)
                    tokens.append(tok)
                    if step == 0:
                        ttft_ms = (
                            prefill_ms
                            + encode_ms
                            + receipt.transfer_ms
                            + decode_kv_ms
                            + (time.perf_counter() - t_gen0) * 1000.0
                        )
                    if on_token is not None:
                        on_token(step, tok)
        else:
            model = mock_model or MockQwen3Model(header.shape)
            cur_tok = last_prompt_token
            kv_tensors = cache.to_kv_tensors()
            k_arr = kv_tensors.keys
            v_arr = kv_tensors.values
            for step in range(max_new_tokens):
                tok = model.step_logits_argmax(k_arr, v_arr, cur_tok)
                tokens.append(tok)
                cur_tok = tok
                if step == 0:
                    ttft_ms = (
                        prefill_ms
                        + encode_ms
                        + receipt.transfer_ms
                        + decode_kv_ms
                        + (time.perf_counter() - t_gen0) * 1000.0
                    )
                if on_token is not None:
                    on_token(step, tok)

        gen_ms = max((time.perf_counter() - t_gen0) * 1000.0, 1e-6)
        decode_tok_s = (len(tokens) / gen_ms) * 1000.0 if tokens else 0.0
        _ = t_start

        self.emitter.emit(
            request_id=req_id,
            stage="decode_done",
            src_node=self.src_node,
            dst_node=self.dst_node,
            transport=receipt.transport,
            encoding=header.encoding.cli_name,
            model_id=self.model_id,
            num_layers=header.shape.num_layers,
            seq_len=header.shape.seq_len,
            dense_bytes=dense_bytes,
            wire_bytes=receipt.wire_bytes,
            checksum_mode=header.checksum_mode.name.lower(),
            checksum_ms=receipt.crc32c_ms,
            transfer_ms=receipt.transfer_ms,
            throughput_gbps=receipt.throughput_gbps,
            ttft_ms=ttft_ms,
            decode_tok_s=decode_tok_s,
            crc32c_ok=receipt.crc32c_ok,
            async_digest_status=(
                "skipped"
                if receipt.async_digest_hex is None
                else ("ok" if receipt.async_digest_match else "mismatch")
            ),
        )

        return DecodeTelemetry(
            request_id=req_id,
            encoding=header.encoding.cli_name,
            wire_version=header.schema_version,
            transport=receipt.transport,
            num_layers=header.shape.num_layers,
            seq_len=header.shape.seq_len,
            dense_bytes=dense_bytes,
            wire_bytes=receipt.wire_bytes,
            compression_ratio=dense_bytes / receipt.wire_bytes,
            transfer_ms=receipt.transfer_ms,
            crc32c_ms=receipt.crc32c_ms,
            decode_kv_ms=decode_kv_ms,
            ttft_ms=ttft_ms,
            decode_total_ms=gen_ms,
            decode_tok_s=decode_tok_s,
            throughput_gbps=receipt.throughput_gbps,
            tokens_generated=tokens,
            crc32c_ok=receipt.crc32c_ok,
            async_digest_algo=receipt.async_digest_algo,
            async_digest_hex=receipt.async_digest_hex,
            chunk_count=receipt.chunk_count,
        )


def run_disaggregated_loopback(
    *,
    request_id: str = "loopback-0001",
    profile: ModelProfile = ModelProfile.TINY,
    seq_len: int = 128,
    encoding: KvEncoding | str = KvEncoding.AFFINE_K8V4,
    wire_version: int = 2,
    max_new_tokens: int = 8,
    observatory_url: str = "",
) -> tuple[PrefillResult, DecodeTelemetry]:
    """Convenience single-process disaggregated prefill -> KV -> decode handoff."""
    shape = profile.shape(seq_len)
    model = MockQwen3Model(shape)
    ids = [(i * 11 + 5) % model.vocab_size for i in range(seq_len)]
    tx, rx = make_loopback_pair()
    with ObservatoryEmitter(observatory_url) as emitter, tx, rx:
        prefill = PrefillWorker(
            tx,
            model_id=profile.value,
            encoding=encoding,
            wire_version=wire_version,
            emitter=emitter,
        )
        decode = DecodeWorker(
            rx,
            model_id=profile.value,
            emitter=emitter,
        )
        p_res = prefill.run_prefill_and_send(request_id, ids, mock_model=model)
        d_res = decode.recv_and_generate(
            mock_model=model,
            last_prompt_token=ids[-1],
            max_new_tokens=max_new_tokens,
            prefill_ms=p_res.prefill_ms,
            encode_ms=p_res.encode_ms,
        )
        emitter.flush()
    return p_res, d_res


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Boylenet Fabric disaggregated decode worker")
    p.add_argument("--transport", default="tcp_zerocopy", choices=["rocev2", "tcp_zerocopy"])
    p.add_argument("--bind", required=True, help="Listen address host:port")
    p.add_argument("--ib-dev", default="auto", help="RDMA device name for --transport rocev2")
    p.add_argument("--model-id", default="qwen3-1.7b", help="Model identifier")
    p.add_argument("--backend", default="mock", choices=["mock", "transformers"])
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--observatory-url", default="", help="Disabled by default when empty")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    kind = TransportKind.parse(args.transport)
    host, port_str = args.bind.rsplit(":", 1)
    port = int(port_str)
    if kind is TransportKind.ROCEV2:
        with RoceV2Transport(RoceConfig(ib_dev=args.ib_dev, bind_ip=host, oob_port=port)) as tr:
            tr.recv_frame()
        return 0

    listener, bound_port = TcpZeroCopyTransport.listen_and_accept(host, port)
    print(json.dumps({"event": "listening", "host": host, "port": bound_port}), flush=True)
    with listener:
        conn, _peer = listener.accept()
        with (
            ObservatoryEmitter(args.observatory_url) as emitter,
            TcpZeroCopyTransport(conn) as transport,
        ):
            worker = DecodeWorker(
                transport,
                model_id=args.model_id,
                use_transformers=(args.backend == "transformers"),
                emitter=emitter,
            )
            tel = worker.recv_and_generate(max_new_tokens=args.max_new_tokens)
            print(
                json.dumps(
                    {
                        "request_id": tel.request_id,
                        "encoding": tel.encoding,
                        "transport": tel.transport,
                        "wire_bytes": tel.wire_bytes,
                        "compression_ratio": round(tel.compression_ratio, 4),
                        "transfer_ms": round(tel.transfer_ms, 4),
                        "crc32c_ms": round(tel.crc32c_ms, 4),
                        "decode_kv_ms": round(tel.decode_kv_ms, 4),
                        "ttft_ms": round(tel.ttft_ms, 4),
                        "decode_tok_s": round(tel.decode_tok_s, 2),
                        "tokens_generated": tel.tokens_generated,
                    }
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
