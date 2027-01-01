# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Octave attention backend for NVIDIA GPUs (CUDA_OCTAVE).

CUDA counterpart of ROCM_OCTAVE: same packed KV format
(`vllm/v1/attention/ops/rocm_octave.py` is the reference), same metadata
builder and KV spec sizing; kernels from `torch.ops._octave_C`
(`csrc/attention/octave_cuda/`, loaded by `vllm/v1/attention/ops/cuda_octave.py`):

- KV write: `octave_cache_store` (bit-identical to the oracle).
- Decode / MTP / DFlash verify: `octave_decode` tensor-core tier, up to
  `QUERY_GROUP` consecutive query tokens of a request share each K/V read.
- Prefill: the chunk is stored first, then the same decode kernel runs over
  every prefill token with its causal K length, i.e. the chunk's own K/V are
  read quantized from the packed cache. Correct but not tuned for dense
  models; Qwen4Exp QSA prefill takes the sparse kernel instead.

Unsupported combinations raise; there is no dense fallback.
"""

import contextlib
from typing import ClassVar

import torch

from vllm.config import get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.rocm_octave_attn import (
    RocmOctaveAttentionBackend,
    RocmOctaveAttentionImpl,
    RocmOctaveMetadata,
    RocmOctaveMetadataBuilder,
    _max_capture_size,
)
from vllm.v1.attention.ops import cuda_octave as co
from vllm.v1.attention.ops import rocm_octave as sq
from vllm.v1.kv_cache_layout import KVCacheLayout

# Prefill query tokens per kernel call; bounds the fp32 split workspace
# (tokens x q_heads x (head_size + 2) x 4 B with one split).
_PREFILL_CHUNK = 2048


class CudaOctaveAttentionBackend(RocmOctaveAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "octave_k3v4",
        "octave_k3v3",
        "octave_k3v3_compact",
    ]

    @staticmethod
    def get_name() -> str:
        return "CUDA_OCTAVE"

    @staticmethod
    def get_impl_cls() -> type["CudaOctaveAttentionImpl"]:
        return CudaOctaveAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[RocmOctaveMetadataBuilder]:
        return RocmOctaveMetadataBuilder

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        from vllm.platforms import current_platform

        return current_platform.is_cuda() and (
            (capability.major, capability.minor) in co.SUPPORTED_CAPABILITIES
        )

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # The kernels take block/head/token strides; the slot is contiguous.
        return (KVCacheLayout.LBHNC, KVCacheLayout.LBNHC)


class CudaOctaveAttentionImpl(RocmOctaveAttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        if alibi_slopes is not None or sinks is not None:
            raise NotImplementedError("CUDA_OCTAVE does not support ALiBi or sinks")
        if sliding_window is not None or logits_soft_cap:
            raise NotImplementedError(
                "CUDA_OCTAVE does not support sliding window or soft cap"
            )
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("CUDA_OCTAVE supports decoder attention only")
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("CUDA_OCTAVE does not support KV sharing")

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        vllm_config = get_current_vllm_config()
        rope_dim = sq.rope_dim_from_hf_config(
            vllm_config.model_config.hf_text_config, head_size
        )
        co.check_platform(head_size, rope_dim)
        sq.register_rope_dim(head_size, rope_dim)
        self.fmt = sq.OctaveFormat.from_cache_dtype(kv_cache_dtype, head_size, rope_dim)
        self.ops = co.load_ops()
        co.check_slot_bytes(self.fmt, kv_cache_dtype)
        self._split_cap = None
        self.max_num_kv_splits = (
            vllm_config.attention_config.tq_max_kv_splits_for_cuda_graph
        )
        self._max_capture_size = _max_capture_size(vllm_config)
        self._k_signs: torch.Tensor | None = None
        self._v_signs: torch.Tensor | None = None
        self._mid_o: torch.Tensor | None = None
        co.log_once(
            f"attn:{kv_cache_dtype}",
            "CUDA_OCTAVE: kv_cache_dtype=%s, %d B per (token, KV head) slot, "
            "store=octave_cache_store, decode/verify=octave_decode "
            "(tensor-core tier, query_group=%d), prefill=decode kernel over "
            "the packed chunk",
            kv_cache_dtype,
            self.fmt.slot_bytes,
            co.QUERY_GROUP,
        )

    def do_kv_cache_update(
        self,
        layer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if slot_mapping.numel() == 0:
            return
        k_signs, v_signs = self._signs(key.device)
        n = slot_mapping.shape[0]
        self.ops.octave_cache_store(
            key[:n],
            value[:n],
            kv_cache,
            slot_mapping,
            k_signs,
            v_signs,
            self.fmt.kernel_code,
        )

    def _run_decode_kernel(
        self,
        out: torch.Tensor,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        q_to_req: torch.Tensor,
        q_to_klen: torch.Tensor,
        mid_o: torch.Tensor,
        splits: int,
    ) -> None:
        k_signs, v_signs = self._signs(q.device)
        # Async scheduling can free and reuse an input's memory before this
        # kernel reads it; tell the allocator these are in use on the stream.
        stream = torch.cuda.current_stream()
        for t in (q, out, block_table, q_to_req, q_to_klen, mid_o):
            with contextlib.suppress(Exception):
                t.record_stream(stream)
        self.ops.octave_decode(
            out,
            q,
            kv_cache,
            block_table,
            q_to_req,
            q_to_klen,
            mid_o,
            k_signs,
            v_signs,
            self.scale,
            splits,
            self.fmt.kernel_code,
            co.QUERY_GROUP,
        )

    def _decode(
        self,
        out: torch.Tensor,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        md: RocmOctaveMetadata,
        q_to_req: torch.Tensor,
        q_to_klen: torch.Tensor,
    ) -> None:
        num_q = q.shape[0]
        if num_q == 0:
            return
        mid_o, splits = self._mid_o_buffer(num_q, q.device)
        self._run_decode_kernel(
            out, q, kv_cache, md.block_table, q_to_req, q_to_klen, mid_o, splits
        )

    def _prefill(
        self,
        out: torch.Tensor,
        q: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        md: RocmOctaveMetadata,
    ) -> None:
        """The prefill tokens (already stored) run through the
        decode kernel with their causal K lengths, in chunks of
        _PREFILL_CHUNK query tokens with one split each."""
        ndt, n = md.num_decode_tokens, md.num_actual_tokens
        for start in range(ndt, n, _PREFILL_CHUNK):
            end = min(n, start + _PREFILL_CHUNK)
            mid_o = torch.empty(
                (end - start, self.num_heads, 1, self.head_size + 2),
                dtype=torch.float32,
                device=q.device,
            )
            self._run_decode_kernel(
                out[start:end],
                q[start:end],
                kv_cache,
                md.block_table,
                md.q_to_req[start:end],
                md.q_to_klen[start:end],
                mid_o,
                1,
            )
