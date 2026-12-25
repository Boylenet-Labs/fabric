# SPDX-License-Identifier: Apache-2.0
"""Disaggregated prefill worker exporting ``past_key_values`` over ``fabric`` transports.

Supports two backends:
- ``mock``: Deterministic NumPy ``Qwen3``-geometry surrogate model (CPU only,
  zero GPU/PyTorch dependency, generates realistic heavy-tailed Layer-0 keys
  so codec ablations exercise the platykurtic Layer-0 regime).
- ``transformers``: Lazy-imports ``torch`` + ``transformers`` to run real
  ``Qwen3`` FP16 prefill (``use_cache=True``) and export ``past_key_values``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fabric.checksum import ChecksumMode, DigestAlgo
from fabric.kv_codec import (
    DEFAULT_MAX_FRAME_BYTES,
    SCHEMA_V2,
    KvEncoding,
    KvShape,
    KvTensors,
    ModelProfile,
    encode_kv_chunks,
    encode_kv_frame,
    extract_kv_from_cache,
)
from fabric.observatory_emitter import ObservatoryEmitter
from fabric.transport import (
    KvTransport,
    RoceConfig,
    RoceV2Transport,
    TcpZeroCopyTransport,
    TransferReceipt,
    TransportKind,
)


class MockQwen3Model:
    """Deterministic CPU-only ``Qwen3`` surrogate with realistic Layer-0 key kurtosis."""

    def __init__(self, shape_no_seq: KvShape, *, seed: int = 42, vocab_size: int = 256) -> None:
        self.num_layers = shape_no_seq.num_layers
        self.num_kv_heads = shape_no_seq.num_kv_heads
        self.head_dim = shape_no_seq.head_dim
        self.vocab_size = vocab_size
        self._seed = seed
        rng = np.random.default_rng(seed)
        # Fixed projection matrices keyed by layer index for deterministic KV + token scoring.
        self._embed = rng.standard_normal((vocab_size, self.head_dim), dtype=np.float32) * 0.15
        self._lm_head = rng.standard_normal((self.head_dim, vocab_size), dtype=np.float32) * 0.1

    def prefill(self, input_ids: list[int]) -> tuple[KvTensors, int]:
        """Produce deterministic ``(L, H_kv, S, D)`` FP16 KV tensors and first next token."""
        if not input_ids:
            raise ValueError("input_ids must be non-empty")
        seq_len = len(input_ids)
        emb = self._embed[np.asarray(input_ids, dtype=np.int64) % self.vocab_size]  # (S, D)
        rng = np.random.default_rng(self._seed + seq_len)

        keys = np.empty(
            (self.num_layers, self.num_kv_heads, seq_len, self.head_dim), dtype=np.float16
        )
        values = np.empty_like(keys)

        for layer in range(self.num_layers):
            phase = np.float32(0.17 * (layer + 1))
            base = np.roll(emb, shift=layer % self.head_dim, axis=1)
            k_layer = np.broadcast_to(
                base[None, :, :] * np.cos(phase),
                (self.num_kv_heads, seq_len, self.head_dim),
            ).copy()
            k_layer += rng.standard_normal(k_layer.shape, dtype=np.float32) * 0.18
            # Inject realistic outlier/high-kurtosis channels in Layer 0-1 (mirroring Qwen3-1.7B).
            if layer in (0, 1):
                outlier_dims = [0, self.head_dim // 4, self.head_dim // 2]
                k_layer[:, :, outlier_dims] *= np.float32(14.0)

            v_layer = np.broadcast_to(
                base[None, :, :] * np.sin(phase) + 0.05 * emb[None, :, :],
                (self.num_kv_heads, seq_len, self.head_dim),
            ).copy()
            v_layer += rng.standard_normal(v_layer.shape, dtype=np.float32) * 0.12
            keys[layer] = np.clip(k_layer, -65504.0, 65504.0).astype(np.float16)
            values[layer] = np.clip(v_layer, -65504.0, 65504.0).astype(np.float16)

        first_token = self.step_logits_argmax(keys, values, input_ids[-1])
        return KvTensors(keys=keys, values=values), first_token

    def step_logits_argmax(
        self,
        keys: NDArray[np.float16],
        values: NDArray[np.float16],
        last_token_id: int,
    ) -> int:
        """Deterministic attention-pooled single-token decode step over the KV cache."""
        q = self._embed[last_token_id % self.vocab_size]  # (D,)
        hidden = q.copy()
        inv_scale = np.float32(1.0 / np.sqrt(float(self.head_dim)))
        for layer in range(self.num_layers):
            k_l = keys[layer].astype(np.float32)  # (H, S, D)
            v_l = values[layer].astype(np.float32)
            scores = np.einsum("d,hsd->hs", hidden, k_l) * inv_scale
            scores -= scores.max(axis=-1, keepdims=True)
            weights = np.exp(scores)
            weights /= np.sum(weights, axis=-1, keepdims=True) + np.float32(1e-9)
            ctx = np.einsum("hs,hsd->d", weights, v_l) / np.float32(self.num_kv_heads)
            hidden = np.tanh(hidden + 0.25 * ctx)
        logits = hidden @ self._lm_head
        return int(np.argmax(logits))


def run_transformers_prefill(
    model_id: str,
    input_ids: list[int],
    *,
    device: str = "cpu",
) -> tuple[KvTensors, int]:
    """Run real PyTorch/Transformers ``Qwen3`` prefill (``use_cache=True``).

    Lazy-imports ``torch`` and ``transformers`` so CPU-only environments stay
    free of heavyweight GPU dependencies.
    """
    import torch
    from transformers import AutoModelForCausalLM

    dtype = torch.float16 if device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    tokens = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=tokens, use_cache=True)
    kv = extract_kv_from_cache(out.past_key_values)
    next_tok = int(torch.argmax(out.logits[0, -1]).item())
    return kv, next_tok


@dataclass(frozen=True)
class PrefillResult:
    """Telemetry returned by :meth:`PrefillWorker.export_and_send`."""

    request_id: str
    model_id: str
    encoding: str
    wire_version: int
    shape: KvShape
    dense_bytes: int
    wire_bytes: int
    compression_ratio: float
    prefill_ms: float
    encode_ms: float
    receipt: TransferReceipt
    first_token_id: int
    chunk_count: int = 1


class PrefillWorker:
    """Exports prefill KV caches via ``kv_codec`` over a pluggable transport."""

    def __init__(
        self,
        transport: KvTransport,
        *,
        model_id: str = "qwen3-1.7b",
        encoding: KvEncoding | str = KvEncoding.AFFINE_K8V4,
        wire_version: int = SCHEMA_V2,
        checksum_mode: ChecksumMode = ChecksumMode.CRC32C,
        fp16_k_layers: int | None = None,
        async_digest: DigestAlgo | None = None,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        src_node: str = "prefill-0",
        dst_node: str = "decode-0",
        emitter: ObservatoryEmitter | None = None,
        codec_device: str = "cpu",
        codec_backend: str = "auto",
        staging_buffer: Any = None,
    ) -> None:
        self.transport = transport
        self.model_id = model_id
        self.encoding = KvEncoding.parse(encoding)
        self.wire_version = wire_version
        self.checksum_mode = checksum_mode
        self.fp16_k_layers = fp16_k_layers
        self.async_digest = async_digest
        self.max_frame_bytes = max_frame_bytes
        self.src_node = src_node
        self.dst_node = dst_node
        self.emitter = emitter if emitter is not None else ObservatoryEmitter("")
        self.codec_device = codec_device
        self.codec_backend = codec_backend
        self._staging_buffer = staging_buffer

    def export_and_send(
        self,
        request_id: str,
        past_key_values: Any,
        *,
        prefill_ms: float = 0.0,
        first_token_id: int = 0,
    ) -> PrefillResult:
        """Encode ``past_key_values`` and transmit to the decode worker."""
        if self.codec_device != "cpu":
            from fabric.kv_codec_gpu import extract_kv_tensors_gpu, send_kv_gpu

            gpu_kv = extract_kv_tensors_gpu(past_key_values, device=self.codec_device)
            shape = gpu_kv.shape
            dense_bytes = shape.dense_bytes()
            self.emitter.emit(
                request_id=request_id,
                stage="prefill_start",
                src_node=self.src_node,
                dst_node=self.dst_node,
                transport=self.transport.kind.value,
                encoding=self.encoding.cli_name,
                model_id=self.model_id,
                num_layers=shape.num_layers,
                seq_len=shape.seq_len,
                dense_bytes=dense_bytes,
                wire_bytes=0,
                checksum_mode=self.checksum_mode.name.lower(),
            )
            receipt, enc_timing, chunk_count, wire_bytes = send_kv_gpu(
                self.transport,
                request_id,
                gpu_kv.keys,
                gpu_kv.values,
                self.encoding,
                model_id=self.model_id,
                wire_version=self.wire_version,
                checksum_mode=self.checksum_mode,
                fp16_k_layers=self.fp16_k_layers,
                max_frame_bytes=self.max_frame_bytes,
                backend=self.codec_backend,
                staging_buffer=self._staging_buffer,
            )
            self.emitter.emit(
                request_id=request_id,
                stage="tx_done",
                src_node=self.src_node,
                dst_node=self.dst_node,
                transport=self.transport.kind.value,
                encoding=self.encoding.cli_name,
                model_id=self.model_id,
                num_layers=shape.num_layers,
                seq_len=shape.seq_len,
                dense_bytes=dense_bytes,
                wire_bytes=wire_bytes,
                checksum_mode=self.checksum_mode.name.lower(),
                checksum_ms=receipt.crc32c_ms,
                transfer_ms=receipt.transfer_ms,
                throughput_gbps=receipt.throughput_gbps,
                crc32c_ok=receipt.crc32c_ok,
            )
            return PrefillResult(
                request_id=request_id,
                model_id=self.model_id,
                encoding=self.encoding.cli_name,
                wire_version=self.wire_version,
                shape=shape,
                dense_bytes=dense_bytes,
                wire_bytes=wire_bytes,
                compression_ratio=dense_bytes / wire_bytes,
                prefill_ms=prefill_ms,
                encode_ms=enc_timing.total_ms,
                receipt=receipt,
                first_token_id=first_token_id,
                chunk_count=chunk_count,
            )

        kv = extract_kv_from_cache(past_key_values)
        shape = kv.shape
        dense_bytes = shape.dense_bytes()

        self.emitter.emit(
            request_id=request_id,
            stage="prefill_start",
            src_node=self.src_node,
            dst_node=self.dst_node,
            transport=self.transport.kind.value,
            encoding=self.encoding.cli_name,
            model_id=self.model_id,
            num_layers=shape.num_layers,
            seq_len=shape.seq_len,
            dense_bytes=dense_bytes,
            wire_bytes=0,
            checksum_mode=self.checksum_mode.name.lower(),
        )

        full_layout = shape.layout(self.encoding, fp16_k_layers=self.fp16_k_layers)
        use_chunking = full_layout.total_frame_len > self.max_frame_bytes

        t_enc0 = time.perf_counter()
        if not use_chunking:
            frame = encode_kv_frame(
                kv.keys,
                kv.values,
                self.encoding,
                model_id=self.model_id,
                wire_version=self.wire_version,
                checksum_mode=self.checksum_mode,
                fp16_k_layers=self.fp16_k_layers,
            )
            encode_ms = (time.perf_counter() - t_enc0) * 1000.0
            wire_bytes = len(frame)
            chunk_count = 1
        else:
            chunks = encode_kv_chunks(
                kv.keys,
                kv.values,
                self.encoding,
                request_id=request_id,
                model_id=self.model_id,
                wire_version=self.wire_version,
                checksum_mode=self.checksum_mode,
                fp16_k_layers=self.fp16_k_layers,
                max_frame_bytes=self.max_frame_bytes,
            )
            encode_ms = (time.perf_counter() - t_enc0) * 1000.0
            wire_bytes = sum(len(c.frame) for c in chunks)
            chunk_count = len(chunks)

        self.emitter.emit(
            request_id=request_id,
            stage="tx_start",
            src_node=self.src_node,
            dst_node=self.dst_node,
            transport=self.transport.kind.value,
            encoding=self.encoding.cli_name,
            model_id=self.model_id,
            num_layers=shape.num_layers,
            seq_len=shape.seq_len,
            dense_bytes=dense_bytes,
            wire_bytes=wire_bytes,
            checksum_mode=self.checksum_mode.name.lower(),
        )

        if not use_chunking:
            receipt = self.transport.send_frame(
                request_id,
                frame,
                async_digest=self.async_digest,
            )
        else:
            receipt = self.transport.send_chunks(
                chunks,
                async_digest=self.async_digest,
            )

        self.emitter.emit(
            request_id=request_id,
            stage="tx_done",
            src_node=self.src_node,
            dst_node=self.dst_node,
            transport=self.transport.kind.value,
            encoding=self.encoding.cli_name,
            model_id=self.model_id,
            num_layers=shape.num_layers,
            seq_len=shape.seq_len,
            dense_bytes=dense_bytes,
            wire_bytes=wire_bytes,
            checksum_mode=self.checksum_mode.name.lower(),
            checksum_ms=receipt.crc32c_ms,
            transfer_ms=receipt.transfer_ms,
            throughput_gbps=receipt.throughput_gbps,
            crc32c_ok=receipt.crc32c_ok,
            async_digest_status=(
                "skipped"
                if receipt.async_digest_match is None
                else ("ok" if receipt.async_digest_match else "mismatch")
            ),
        )

        return PrefillResult(
            request_id=request_id,
            model_id=self.model_id,
            encoding=self.encoding.cli_name,
            wire_version=self.wire_version,
            shape=shape,
            dense_bytes=dense_bytes,
            wire_bytes=wire_bytes,
            compression_ratio=dense_bytes / wire_bytes,
            prefill_ms=prefill_ms,
            encode_ms=encode_ms,
            receipt=receipt,
            first_token_id=first_token_id,
            chunk_count=chunk_count,
        )

    def run_prefill_and_send(
        self,
        request_id: str,
        input_ids: list[int],
        *,
        mock_model: MockQwen3Model | None = None,
        use_transformers: bool = False,
        device: str = "cpu",
    ) -> PrefillResult:
        """Run prefill on ``mock_model`` or Transformers ``Qwen3``, then send KV."""
        t0 = time.perf_counter()
        if use_transformers:
            kv, first_tok = run_transformers_prefill(self.model_id, input_ids, device=device)
        else:
            model = mock_model or MockQwen3Model(ModelProfile.TINY.shape(len(input_ids)))
            kv, first_tok = model.prefill(input_ids)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        return self.export_and_send(
            request_id,
            kv,
            prefill_ms=prefill_ms,
            first_token_id=first_tok,
        )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Boylenet Fabric disaggregated prefill worker")
    p.add_argument("--transport", default="tcp_zerocopy", choices=["rocev2", "tcp_zerocopy"])
    p.add_argument("--connect", required=True, help="Target decode worker host:port")
    p.add_argument("--ib-dev", default="auto", help="RDMA device name for --transport rocev2")
    p.add_argument(
        "--encoding", default="k8v4", help="fp16 | k8v4 | k4v4 | k4v4_l01 | k3v2 | k2v3 | k2v2"
    )
    p.add_argument("--wire-version", type=int, default=2, choices=[1, 2])
    p.add_argument("--profile", default="tiny", help="Model geometry preset for mock backend")
    p.add_argument("--model-id", default="qwen3-1.7b", help="Model identifier")
    p.add_argument("--backend", default="mock", choices=["mock", "transformers"])
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--request-id", default="req-0001")
    p.add_argument("--observatory-url", default="", help="Disabled by default when empty")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    kind = TransportKind.parse(args.transport)
    host, port_str = args.connect.rsplit(":", 1)
    port = int(port_str)
    transport: KvTransport
    if kind is TransportKind.ROCEV2:
        transport = RoceV2Transport(RoceConfig(ib_dev=args.ib_dev, peer_ip=host, oob_port=port))
    else:
        transport = TcpZeroCopyTransport.connect(host, port)

    with ObservatoryEmitter(args.observatory_url) as emitter, transport:
        worker = PrefillWorker(
            transport,
            model_id=args.model_id,
            encoding=args.encoding,
            wire_version=args.wire_version,
            emitter=emitter,
        )
        profile = ModelProfile.parse(args.profile)
        mock = MockQwen3Model(profile.shape(args.seq_len))
        ids = [(i * 7 + 3) % 256 for i in range(args.seq_len)]
        result = worker.run_prefill_and_send(
            args.request_id,
            ids,
            mock_model=mock,
            use_transformers=(args.backend == "transformers"),
        )
        print(
            json.dumps(
                {
                    "request_id": result.request_id,
                    "encoding": result.encoding,
                    "dense_bytes": result.dense_bytes,
                    "wire_bytes": result.wire_bytes,
                    "compression_ratio": round(result.compression_ratio, 4),
                    "prefill_ms": round(result.prefill_ms, 4),
                    "encode_ms": round(result.encode_ms, 4),
                    "transfer_ms": round(result.receipt.transfer_ms, 4),
                    "crc32c_ms": round(result.receipt.crc32c_ms, 4),
                    "throughput_gbps": round(result.receipt.throughput_gbps, 4),
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
