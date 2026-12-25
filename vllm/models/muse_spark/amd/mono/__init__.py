# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL decode monokernel for Muse Spark on MI355X (`--monokernel`)."""

import importlib
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform

from .decoder import (
    ALL_LAYERS,
    FIRST_LAYER,
    FP8_KV_DTYPES,
    LAST_LAYER,
    MONO_LAYERS,
    NUM_CUS,
    MonoDims,
    MonoKernels,
    MuseSparkMono,
    _routed_experts,
    built_buckets,
    config_refusals,
    dense_fp8,
    deployment_refusals,
    fused_attention_layers,
    layer_refusals,
)

logger = init_logger(__name__)


def _ensure_writable_flydsl_cache() -> None:
    """AITER points FlyDSL at its bundled, read-only cache; new kernels need a
    writable one."""
    cur = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    if cur and os.access(cur, os.W_OK):
        return
    path = Path.home() / ".flydsl" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(path)


def _load_kernels() -> tuple[MonoKernels | None, str | None]:
    _ensure_writable_flydsl_cache()
    try:
        modules = {
            name: importlib.import_module(f"{__name__}.kernels.{name}")
            for name in ("k3", "k5", "k5m", "attn_frag")
        }
    except ImportError as e:
        return None, f"needs FlyDSL and AITER's FlyDSL helpers ({e})"
    return MonoKernels(**modules), None


RING1_OPTION = "monokernel_ep_ring1"


def ring1_option(vllm_config) -> bool:
    """`additional_config["monokernel_ep_ring1"]`: every rank also holds rank r + 1's
    routed experts, and each 8 / 16-row launch runs some of rank r + 1's used experts
    on rank r to even out the step's per-rank expert load (default off)."""
    extra = vllm_config.additional_config
    value = extra.get(RING1_OPTION, False) if isinstance(extra, dict) else False
    if not isinstance(value, bool):
        raise ValueError(
            f"additional_config {RING1_OPTION!r} must be true or false, got {value!r}."
        )
    return value


def static_refusals(lm: nn.Module, tp_rank: int, tp_size: int) -> list[str]:
    """Every reason this deployment cannot run the monokernel; empty = supported."""
    if not current_platform.is_rocm():
        return ["not ROCm"]
    from vllm.platforms.rocm import on_gfx950

    reasons = [] if on_gfx950() else ["not gfx950"]
    cus = torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    ).multi_processor_count
    if cus != NUM_CUS:
        reasons.append(f"{cus} CUs (kernel: {NUM_CUS})")
    text_config = lm.vllm_config.model_config.hf_text_config
    reasons += config_refusals(text_config)
    if reasons:
        return reasons
    experts = _routed_experts(lm.model.layers[FIRST_LAYER])
    moe_parallel = getattr(
        getattr(experts, "moe_config", None), "moe_parallel_config", None
    )
    reasons = deployment_refusals(lm.vllm_config, tp_rank, tp_size, moe_parallel)
    return reasons or layer_refusals(
        lm.model, MonoDims.from_config(text_config, tp_size)
    )


def maybe_attach_mono(lm: nn.Module) -> None:
    """Attach the monokernel to `lm.model` after the weights are final.

    Collective over the TP group: every rank calls it. A deployment that any
    rank cannot run raises on every rank, with every reason of this rank.
    """
    if not lm.vllm_config.kernel_config.monokernel:
        return
    model = lm.model
    if model.mono is not None:
        model.mono.refresh_weights(model)
        return
    group = get_tp_group()
    rank, world_size = group.rank_in_group, group.world_size
    text_config = lm.vllm_config.model_config.hf_text_config
    reasons = static_refusals(lm, rank, world_size)
    dims = MonoDims.from_config(text_config, world_size)
    kernels = None
    edge_reasons: list[str] = []  # why layers 0 and 61 stay stock in the K3 steps
    if not reasons:
        kernels, missing = _load_kernels()
        if missing is not None:
            reasons.append(missing)
        edge_reasons = layer_refusals(model, dims, ALL_LAYERS)
    verdict = torch.tensor([not reasons, not edge_reasons], dtype=torch.int32)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=group.cpu_group)
    supported, edges = verdict.tolist()
    if not supported:
        raise ValueError(
            "--monokernel: Muse Spark cannot run the monokernel: "
            + ("; ".join(reasons) or "a peer rank refused the deployment")
        )
    assert kernels is not None
    fp8 = dense_fp8(model)
    buckets = built_buckets(lm.vllm_config.scheduler_config.max_num_seqs, fp8)
    ring1 = ring1_option(lm.vllm_config)
    max_model_len = lm.vllm_config.model_config.max_model_len
    fused = fused_attention_layers(
        model.layers, max_model_len, kernels.attn_frag.VLLM_MAX_KEYS
    )
    if not fused:
        logger.info(
            "Muse Spark monokernel: verify attention unfused (max_model_len %d, "
            "fused builds cover %d)",
            max_model_len,
            kernels.attn_frag.VLLM_MAX_KEYS,
        )
    model.mono = MuseSparkMono(
        model,
        kernels,
        rank=rank,
        group=group.cpu_group,
        device=torch.device("cuda", torch.accelerator.current_device_index()),
        dims=dims,
        buckets=buckets,
        fused_attention=fused,
        kv_fp8=lm.vllm_config.cache_config.cache_dtype in FP8_KV_DTYPES,
        ring1_group=group if ring1 else None,
        k3_layers=ALL_LAYERS if edges else MONO_LAYERS,
    )
    k3_steps = f"8 / 16 rows: 0-{LAST_LAYER + 1}"
    if not edges:
        why = "; ".join(edge_reasons) or "refused by a peer rank"
        k3_steps = f"0 and {LAST_LAYER + 1} stock: {why}"
    logger.info(
        "Muse Spark monokernel attached: layers %d-%d (%s) of verify steps with "
        "up to %d rows run as FlyDSL launches (builds S=%s; MoE activations "
        "in bf16; %s qkv / pooler / unpooler weights; %s KV cache)",
        FIRST_LAYER,
        LAST_LAYER,
        k3_steps,
        buckets[-1],
        ",".join(map(str, buckets)),
        "FP8 (row-scaled, W8A16)" if fp8 else "bf16",
        "fp8 e4m3" if model.mono.kv_fp8 else "bf16",
    )


__all__ = ["MuseSparkMono", "maybe_attach_mono"]
