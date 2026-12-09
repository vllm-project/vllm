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
    FIRST_LAYER,
    FP8_KV_DTYPES,
    K3_ROWS,
    K5_ROWS,
    LAST_LAYER,
    NUM_CUS,
    ROWS_PER_REQUEST,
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
    mono_rows,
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


REQUESTS_OPTION = "monokernel_requests"


def requests_option(vllm_config) -> list[int] | None:
    """`additional_config["monokernel_requests"]`: the request counts of the
    verify steps that run the monokernel; unset = every count a build serves.
    """
    extra = vllm_config.additional_config
    value = extra.get(REQUESTS_OPTION) if isinstance(extra, dict) else None
    if value is None:
        return None
    top = K5_ROWS[-1] // ROWS_PER_REQUEST
    if (
        not isinstance(value, list)
        or not value
        or any(type(n) is not int or not 1 <= n <= top for n in value)
    ):
        raise ValueError(
            f"additional_config {REQUESTS_OPTION!r} must be a non-empty list of "
            f"request counts in 1..{top}, got {value!r}."
        )
    return value


RING1_OPTION = "monokernel_ep_ring1"


def ring1_option(vllm_config) -> bool:
    """Whether the kernels run EP ring1: every rank also holds rank r + 1's routed
    experts, and each 8 / 16-row launch runs some of rank r + 1's used experts on
    rank r to even out the step's per-rank expert load.
    `additional_config["monokernel_ep_ring1"]` decides; unset, it follows the
    "ring1" expert replica placement, whose copies the kernels then view."""
    extra = vllm_config.additional_config
    if not isinstance(extra, dict) or RING1_OPTION not in extra:
        replicas = vllm_config.parallel_config.expert_replica_config
        return replicas.placement == "ring1"
    value = extra[RING1_OPTION]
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
    kernels = None
    if not reasons:
        kernels, missing = _load_kernels()
        if missing is not None:
            reasons.append(missing)
    verdict = torch.tensor([0 if reasons else 1], dtype=torch.int32)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if int(verdict.item()) == 0:
        raise ValueError(
            "--monokernel: Muse Spark cannot run the monokernel: "
            + ("; ".join(reasons) or "a peer rank refused the deployment")
        )
    assert kernels is not None
    fp8 = dense_fp8(model)
    rows = mono_rows(
        lm.vllm_config.scheduler_config.max_num_seqs,
        requests_option(lm.vllm_config),
        fp8,
    )
    if not rows:
        top = mono_rows(lm.vllm_config.scheduler_config.max_num_seqs, None, fp8)
        raise ValueError(
            f"--monokernel: additional_config {REQUESTS_OPTION!r} selects no "
            f"request count the kernels serve (1..{len(top)}: max_num_seqs"
            + (", and FP8 dense weights cap the kernels" if fp8 else "")
            + ")"
        )
    ring1 = ring1_option(lm.vllm_config)
    extra = lm.vllm_config.additional_config
    explicit = isinstance(extra, dict) and RING1_OPTION in extra
    has_k3 = any(b in K3_ROWS for b in built_buckets(rows))
    if ring1 and not has_k3 and not explicit:
        logger.info(
            "Muse Spark monokernel: EP ring1 off (additional_config %r selects no "
            "K3 build, 1 or 2 requests)",
            REQUESTS_OPTION,
        )
        ring1 = False
    if ring1 and not has_k3:
        raise ValueError(
            f"--monokernel: additional_config {RING1_OPTION!r} needs a K3 build "
            f"(1 or 2 requests); {REQUESTS_OPTION!r} selects none"
        )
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
        dims=MonoDims.from_config(text_config, world_size),
        rows=rows,
        fused_attention=fused,
        kv_fp8=lm.vllm_config.cache_config.cache_dtype in FP8_KV_DTYPES,
        ring1_group=group if ring1 else None,
        # set explicitly: receive own copies where the placement's can't be viewed
        ring1_exchange=explicit,
    )
    logger.info(
        "Muse Spark monokernel attached: layers %d-%d of verify steps of %s "
        "requests run as FlyDSL launches (builds S=%s; MoE activations in bf16; "
        "%s qkv / pooler / unpooler weights; %s KV cache)",
        FIRST_LAYER,
        LAST_LAYER,
        ",".join(str(r // ROWS_PER_REQUEST) for r in rows),
        ",".join(map(str, built_buckets(rows))),
        "FP8 (row-scaled, W8A16)" if fp8 else "bf16",
        "fp8 e4m3" if model.mono.kv_fp8 else "bf16",
    )


__all__ = ["MuseSparkMono", "maybe_attach_mono"]
