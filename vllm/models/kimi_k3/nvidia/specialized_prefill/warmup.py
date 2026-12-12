# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Start-up warmup of the `sm107_specialized` prefill backend's KDA kernels.

Dummy runs never reach KDA's prefill path (`_forward` returns without attention
metadata), so its kernels would otherwise compile in the first served prefill:
the JIT extensions (fused Q|K|V conv, prefill glue) and every Triton variant the
served shapes reach. Called from `kimi_k3_triton_warmup` only when the KDA layer
selects the backend (`KimiK3DeltaAttention.specialized_prefill`)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention

logger = init_logger(__name__)


def warm_prefill_glue(worker: Any, layer: KimiK3DeltaAttention) -> None:
    """Prefill-only kernels, once each at the serving strides:
    - the prefill glue extension (JIT build / load);
    - KDA short conv: the per-plane stock and tile kernels and the fused Q|K|V
      CUDA conv (JIT build / load);
    - the output gate norm, every TILES variant, at the prefill and
      projection-overlap gate strides.
    Cache line 0 is the null block: the state kernels skip it (no writes)."""
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.models.kimi_k3.nvidia.ops import kda_conv, kda_norm, prefill_glue
    from vllm.v1.attention.backends.utils import (
        NULL_BLOCK_ID,
        compute_causal_conv1d_metadata,
    )

    prefill_glue.warmup()
    kv_cache = layer.kv_cache
    if not isinstance(kv_cache, (list, tuple)) or len(kv_cache) < 2:
        return
    conv_state = kv_cache[0]
    if not isinstance(conv_state, torch.Tensor) or not conv_state.numel():
        return
    # The conv kernels consume (lines, dim, width - 1), as in KDA forward.
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    device = conv_state.device
    dtype = worker.model_config.dtype
    P = int(layer.local_projection_size)
    H = int(layer.local_num_heads)
    D = int(layer.head_dim)
    # Row stride of the prefill projection output (KDA forward's split sizes).
    width = 4 * P + D + H + int(getattr(layer, "in_proj_padding", 0) or 0)
    logger.info("Warming up Kimi-K3 specialized prefill kernels.")

    # KDA short conv: q / k / v column slices of the projection (row stride
    # width), the layer's conv cache views, one 16-token sequence.
    T = 16
    proj = torch.zeros((T, width), dtype=dtype, device=device)
    qsl_cpu = torch.tensor([0, T], dtype=torch.int32)
    nums_dict, batch_ptr, offs = compute_causal_conv1d_metadata(qsl_cpu, device=device)
    md = SimpleNamespace(
        nums_dict=nums_dict, batch_ptr=batch_ptr, token_chunk_offset_ptr=offs
    )
    qsl = qsl_cpu.to(device)
    null = torch.full((1,), NULL_BLOCK_ID, dtype=torch.int32, device=device)
    no_init = torch.zeros(1, dtype=torch.bool, device=device)
    w = layer.conv1d.weight.view(
        layer.conv1d.weight.size(0), layer.conv1d.weight.size(2)
    )
    for x, wp, st in zip(
        proj[:, : 3 * P].split(P, dim=-1),
        w.split(P, dim=0),
        conv_state.split(P, dim=-2),
    ):
        xt = x.transpose(0, 1)
        causal_conv1d_fn(
            xt,
            wp,
            None,
            activation="silu",
            conv_states=st,
            has_initial_state=no_init,
            cache_indices=null,
            query_start_loc=qsl,
            metadata=md,
        )
        if kda_conv.supported(xt, wp, st, md):
            kda_conv.kda_prefill_conv(xt, wp, st, qsl, null, no_init, md)
    # The fused Q|K|V conv (CUDA): builds / loads the extension here, not in
    # the first prefill.
    if kda_conv.qkv_conv_supported(proj[:, : 3 * P], w, conv_state, P):
        kda_conv.qkv_conv(proj[:, : 3 * P], w, conv_state, qsl, null, no_init, P)

    # Output gate norm: the gate is a view of the prefill projection (row
    # stride width) or of the decode projection-overlap output (4 P).
    for stride in sorted({width, 4 * P}):
        kda_norm.warmup(H, stride, layer.o_norm.weight, float(layer.o_norm.eps))


def warm_kda_prefill_cores(layer: KimiK3DeltaAttention) -> None:
    """The KDA prefill cores' Triton kernels, which dummy runs never reach: the
    segment-parallel prefill's FP32 scan (`kda_segscan.chain_scan`) at the
    layer's head count and state dtype. The split FlashKDA extension is built
    and the persistent core compiled at layer init."""
    from vllm.models.kimi_k3.nvidia.ops import kda_segscan

    bufs = getattr(layer, "_segscan_bufs", None)
    kv_cache = layer.kv_cache
    if bufs is None or not isinstance(kv_cache, (list, tuple)) or len(kv_cache) < 2:
        return
    rec_state = kv_cache[1]
    if not isinstance(rec_state, torch.Tensor) or not rec_state.numel():
        return
    device = rec_state.device
    H, D = int(layer.local_num_heads), int(layer.head_dim)
    init = torch.zeros((1, H, D, D), dtype=rec_state.dtype, device=device)
    one = torch.ones(1, dtype=torch.int32, device=device)
    plan = SimpleNamespace(first=one * 0, count=one, num_seqs=1)
    kda_segscan.chain_scan(init, bufs.M, bufs.C, bufs.X, plan)  # type: ignore[arg-type]
    torch.accelerator.synchronize()
