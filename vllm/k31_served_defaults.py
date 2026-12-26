# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 P/D serving defaults keyed by the engine role.

Some prefill- and decode-side paths of a Kimi K3 P/D deployment (KV transfer,
Mooncake store, scheduler, prefill kernels) read environment variables. A
recipe should not have to set them. This module resolves the engine role and
fills in the serving values for that role before the engine and worker
processes start (they inherit the environment). A variable the user already set
always keeps its value.

Role: `VLLM_PD_ROLE` when set (prefill | decode), else the KV roles in
`--kv-transfer-config` (top level and `MultiConnector` children): any
`kv_producer` -> prefill, any `kv_consumer` -> decode. `kv_both` on both
sides leaves the role unset and changes nothing. A role found from the KV roles
is also exported as `VLLM_PD_ROLE`, so role-dependent defaults read at import
time in the engine and worker processes see it.

`VLLM_KIMI_K3_HIGH_THROUGHPUT=1` adds the high-concurrency tables for the pool shapes
they were measured on. `VLLM_K31_SERVED_DEFAULTS=0` turns every table off.
"""

import os
import sys
from typing import TYPE_CHECKING

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Both roles: the Mooncake store key schema must match on prefill and decode.
_COMMON: dict[str, str] = {
    "VLLM_MOONCAKE_SHORT_TAIL_TTL_S": "60",  # short partial-tail keys expire
    "VLLM_K31_STORE_BIN_SPLIT": "1",
    "VLLM_K31_STORE_KDA_SPLIT_LAYERS": "2",
    "VLLM_K31_LOOKUP_HIER": "1",
}

_PREFILL: dict[str, str] = {
    "VLLM_LONG_PREFILL_FILL_BUDGET": "1",  # fill the leftover step budget
    "VLLM_MOONCAKE_ALIGNED_STATE_TTL_S": "20",
    "VLLM_K31_STORE_EARLY_ISSUE": "64",
    "VLLM_K31_PUSH_F1": "1",
    # Prefill kernels, each bitwise equal to the path it replaces.
    "VLLM_KIMI_K3_FRONT_SITU_GEMM": "1",
    "VLLM_KIMI_K3_PREFILL_SHARED_GU": "1",
    "VLLM_KIMI_K3_PREFILL_KDA_NORM_QUANT": "1",
    "VLLM_KIMI_K3_PREFILL_KDA_CONV_IN_PROJ": "1",
    "VLLM_MLA_FUSED_Q_QUANT_PAD": "1",
    "VLLM_MLA_FUSED_Q_ABSORB": "1",
    "VLLM_MLA_FUSED_OUTPUT_GATE": "1",
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "2048",  # fewer indexer logits chunks
    # FP32-state KDA prefill: same recurrence, not bitwise equal to FlashKDA.
    "VLLM_KIMI_K3_FLASHINFER_FP32_KDA_PREFILL": "1",
}

_DECODE: dict[str, str] = {
    "VLLM_MOONCAKE_ALIGNED_STATE_TTL_S": "600",
}

# EPLB placement policy (no effect without --enable-eplb).
_DEP_EPLB: dict[str, str] = {
    "VLLM_EPLB_STICKY": "0.25",
    "VLLM_EPLB_STICKY_AFTER": "1",
}

# A prefill pool that runs the DEP layout: NVFP4 MegaMoE block shape and the
# prefill kernels, each bitwise equal to the path it replaces and falling back to
# it where its shape or probe check fails.
_DEP_PREFILL: dict[str, str] = {
    **_DEP_EPLB,
    "DG_NVFP4_MOE_BLOCK_K": "256",
    "DG_NVFP4_MOE_BLOCK_M": "240",
    "K31_PF_IDXG": "1",
    "K31_PF_IDXQ": "1",
    "K31_PF_KVS": "1",
    "K31_PF_STAGE2": "1",
    "K31_PF_K3": "1",
}

# A decode pool that runs the DEP layout (TP1 attention, experts sharded over the
# data-parallel ranks): the MoE step's served path. NVFP4 MegaMoE routed experts with
# pre-dispatch, the MXFP8 shared expert on its own stream with the fused SiTU + MXFP8
# front (each enabled only where its init probe or capability check passes) and the
# MXFP8 projection quantizer / tactics. Applied only to processes with the DEP layout,
# so hybrid and TP decode pools keep their behaviour.
_DEP_DECODE: dict[str, str] = {
    **_DEP_EPLB,
    "K31_NVFP4_DEPMOE": "1",
    "K31_M1": "1",
    "K31_DEPMOE_F3": "1",
    "K31_F3": "1",
    "K31_DEPMOE_SIDE_PRIO": "-2",
    "K31_MXFP8_FASTQ": "1",
    "K31_MXFP8_TACTICS": "1",
    "K31_EPLB_DECODE_ONLY": "1",  # expert load from decode/verify steps only
    "K31_EMBED_HOST": "1",
    "K31_K7_DYNEPI": "1",
    "K31_SLOPE_R2DTAC": "1",
    "K31_SLOPE4_CLIFF": "1",
    "VLLM_K31_MM_EXACT_TOKENS": "1",
    "VLLM_K31_IDX_PREFILL_BUF": "1",
}

# DEP decode pools of at least 48 data-parallel ranks (the width it was measured
# at): the drafter MLP de-replicated over the 4 ranks of a host inside the drafter
# FULL graph (drafter/node_shard.py; same-boot DEP48 b4 k5: -0.33 ms/step, FP32
# summation order only). It scopes itself (DEP decode, equal ranks per host, rows
# <= cap) and keeps the replicated MLP elsewhere; K31_DRF_NODE_SHARD=0 opts out.
_DEP48_DECODE: dict[str, str] = {
    "K31_DRF_NODE_SHARD": "4",
}

# DEP48 decode pools whose CUDA graphs stay at <= 8 requests per rank (<= 48 verify
# rows at k = 5): node-TP4 de-replication of the MLA input / output projections in
# addition to the layer-0 MLP (runtime/node_tp4d.py, free mode). Same-node A1/B/A2
# boots at DEP48 k5: b4 -0.290, b2 -0.378, b1 -0.339 ms/step (A2 - A1 +0.001, NULLs
# <= 0.02, 24 sites engaged, logprob gate PASS); at DEP32 the gain falls to ~0 at
# b8 (-0.09) and turns into a loss above ~55 rows per rank (b14 +0.34), so pools
# capturing more than 8 requests per rank keep "l0". A recipe that sets either
# variable keeps its value.
_DEP48_LOW_B_DECODE: dict[str, str] = {
    "K31_D_NODE_TP4": "free",
    "K31_D_NODE_TP4_FAMS": "mla,l0",
    # Drafter attention block as one drf_swa launch (the LOW_LATENCY / hybrid default; FA4-class error, K/V cache
    # bitwise on the SWA ring layout) and the drafter context step forked on its side stream at the target end
    # (DP > 1 otherwise runs it eagerly on the main stream after the sampler; same graph, same bits).
    # Same-boot DEP16 stand-in A-B-A, b4: see the commit message. =0 opts out of either.
    "K31_DRF_ATTN": "1",
    "K31_DRF_CTX_EARLY": "1",
}

# A TP16 engine with VLLM_KIMI_K3_LOW_LATENCY_DECODE (one request per TP16 x DCP16
# engine, 8 verify rows at k = 7): the specialized decode's TP16 kernels
# (K31_TP16_*). Any P/D role.
_TP16_LOW_LATENCY: dict[str, str] = {
    "K31_TP16_INDEXER": "1",
    "K31_TP16_EXPERTS": "1",
    "K31_TP16_TAIL": "1",
    "K31_TP16_OPROJ": "1",
    "K31_TP16_SPARSE_DCP": "1",
}

# An aggregated TP32 x DCP32 engine with VLLM_KIMI_K3_LOW_LATENCY_DECODE that serves
# one request (max_num_seqs 1, DP = PP = 1, no expert parallelism; 8 verify rows at
# k = 7): the TP32 forms of the specialized decode.
# Each is bitwise equal to the path it replaces, except K31_TP32_Q32 (q32 experts
# engine on a 128-row pad instead of the TP16 engine on 256: the pads are zero, same
# math) and K31_EP_GEMV=2 (drafter qkv / LM head / gate-up on cluster split-K: FP32
# summation order only, one rounding). K31_MARKOV_PSTEP=0 and K31_MBX_ONEROUND=0 pin
# the forms this shape was measured with (both forms bitwise equal). K31_DRS runs the
# whole decode step as one composed CUDA graph (same kernels); it is validated with one
# request and DP = PP = 1 only. K31_KDA_FLUSHWAIT keeps its default (on).
_TP32_LOW_LATENCY: dict[str, str] = {
    "K31_TP32_Q32": "1",  # q32 experts geometry
    "K31_TP32_Q32_MASK": "1",  # q32 FC1 zero pad rows as TMA out-of-bounds
    "K31EXP_Q32BOX1": "1",  # q32 FC2 one-chunk TMA box
    "K31_TAILPOLL": "3",  # MoE tail re-polls until nothing is pending
    "K31_TP32_QAF": "1",  # MlaQuery forked after IndexFront (launch order)
    "K31_EP_GEMV": "2",
    "K31_MARKOV_PSTEP": "0",
    "K31_MBX_ONEROUND": "0",
    "K31_TP32_OPROJ": "1",  # o_proj + two-shot all-reduce + AttnRes in one kernel
    "K31_TP32_SPARSE_DCP": "1",  # fused DCP32 sparse attention + merge
    "K31_DRF_OWNER_EMB": "1",  # drafter embedding as an owner-row multicast
    "K31_DRS": "1",
}

# VLLM_KIMI_K3_HIGH_THROUGHPUT, every pool shape below. Kernel modules read their
# variables at import, which this process may have done already: a spawned engine or
# worker process imports them again, a forked one would keep the old values.
_HT_COMMON: dict[str, str] = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
}

# VLLM_KIMI_K3_HIGH_THROUGHPUT, prefill pool with the DEP layout and 4 pipeline stages.
_HT_PREFILL: dict[str, str] = {
    **_HT_COMMON,
    "K31P_POOL_ROLE": "prefill",
    "VLLM_K31_FUSED_TOPK_CAP": "16384",
    "VLLM_K31_IDX_RS": "2",
}

# VLLM_KIMI_K3_HIGH_THROUGHPUT, DEP decode pool with 32 data-parallel ranks and k = 5.
_HT_DEP_DECODE: dict[str, str] = {
    **_HT_COMMON,
    "K31P_POOL_ROLE": "decode",
    "K31_DECK2_R2DX": "1",
    "K31_DEPFRONT_FR3_MAX": "192",
    "K31_DRF_ATTN": "1",
    "K31_DRF_CTX_EARLY": "1",
    "K31_DRF_NODE_SHARD": "4",
    "K31_DRF_NODE_SHARD_CAP": "128",
    "K31_D_NODE_TP4": "free",
    "K31_K7_ALIAS": "1",
    "K31_LMHEAD_TP4": "1",
    "K31_MKDEP_R2D": "1",
    "K31_PK7_LMHEAD": "1",
    "K31_R2D_KFREE": "1",
    "K31_R2D_KFREE_SCRATCH": "4",
    "VLLM_K31_ADMIT_HEADROOM": "0.02",
    "VLLM_K31_DP_LB": "mix:96:8:0:17:0",
    "VLLM_K31_PREEMPT_GRACE": "inf",
    "VLLM_K31_PREEMPT_VICTIM": "min_ctx",
    "VLLM_K31_SWA_RING": "2816",
}

# The DEP decode pool with at most 96 active rows per rank, where the fused MoE chain
# ends. The chain's weight copy takes about 45 GiB per GPU from the KV cache.
_HT_DEP_NARROW: dict[str, str] = {
    "K31_D_NODE_TP4_FAMS": "mla,l0",
    "K31_LMHEAD_TP4_CAP": "96",
    "VLLM_K31_DEP_GENPHASE": "1",
}

# The DEP decode pool with more active rows. Splitting the MLA projections over the
# node loses time on its steps.
_HT_DEP_WIDE: dict[str, str] = {
    "K31_D_NODE_TP4_FAMS": "l0",
    "K31_LMHEAD_TP4_CAP": "128",
}

# VLLM_KIMI_K3_HIGH_THROUGHPUT, hybrid decode pool (VLLM_KIMI_K3_HYBRID_EP_MOE) with
# TP8 x DCP8 and 4 data-parallel ranks.
_HT_HYBRID_DECODE: dict[str, str] = {
    **_HT_COMMON,
    "K31P_POOL_ROLE": "decode",
    "DG_NVFP4_MOE_BLOCK_M": "128",
    "K31_DRF_CTX_EARLY": "1",
    "K31_KDA_PS_Q8": "1",
    "K31_PK7_LMHEAD": "1",
    "VLLM_K31_HYB_GENPHASE": "1",
}

_KIMI_K3_ARCHS = ("KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration")


def _kv_roles(vllm_config: "VllmConfig") -> set[str]:
    kv = vllm_config.kv_transfer_config
    if kv is None:
        return set()
    roles = {kv.kv_role}
    extra = kv.kv_connector_extra_config or {}
    for child in extra.get("connectors", []) or []:
        if isinstance(child, dict) and child.get("kv_role"):
            roles.add(child["kv_role"])
    return {r for r in roles if r}


def pd_role(vllm_config: "VllmConfig") -> str:
    """Return the engine's P/D role: prefill, decode or "" (none)."""
    forced = envs.VLLM_PD_ROLE
    if forced:
        return forced
    roles = _kv_roles(vllm_config)
    if "kv_producer" in roles:
        return "prefill"
    if "kv_consumer" in roles:
        return "decode"
    return ""


def _dep_layout(vllm_config: "VllmConfig") -> bool:
    pc = vllm_config.parallel_config
    return (
        pc.tensor_parallel_size == 1
        and pc.data_parallel_size > 1
        and bool(pc.enable_expert_parallel)
    )


def _low_latency_verify_rows(vllm_config: "VllmConfig") -> None:
    """With VLLM_KIMI_K3_LOW_LATENCY_DECODE, k = 5 speculative tokens and no
    VLLM_KIMI_K3_VERIFY_ROWS set: verify rows per request = 6, so the per-batch
    tables also serve the k = 5 verify batches (e.g. 24 and 36 rows). Other k keep
    the tables as they are: the remap is defined for 6 rows per request only
    (cutedsl/common/policy.py)."""
    if "VLLM_KIMI_K3_VERIFY_ROWS" in os.environ:
        return
    if not envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE:
        return
    spec = vllm_config.speculative_config
    k = getattr(spec, "num_speculative_tokens", None) if spec is not None else None
    if k != 5:
        return
    os.environ["VLLM_KIMI_K3_VERIFY_ROWS"] = str(1 + k)
    logger.info_once("Kimi K3 low-latency decode: VLLM_KIMI_K3_VERIFY_ROWS=%d", 1 + k)


def _tp16_low_latency(vllm_config: "VllmConfig") -> None:
    if not envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE:
        return
    # TP32 (k31-gb300 TP32-C): the same levers. Each TP16 kernel checks its own
    # width and keeps the default path elsewhere; the TP16 experts runtime carries
    # the 96-row TP32 shard geometry (experts_tp16 ExpertsGeometry(tp=32)).
    if vllm_config.parallel_config.tensor_parallel_size not in (16, 32):
        return
    applied = {k: v for k, v in _TP16_LOW_LATENCY.items() if k not in os.environ}
    os.environ.update(applied)
    if applied:
        logger.info_once("Kimi K3 TP16 low-latency decode: %s", " ".join(applied))


def _tp32_low_latency(vllm_config: "VllmConfig") -> None:
    """With VLLM_KIMI_K3_LOW_LATENCY_DECODE: _TP32_LOW_LATENCY for an aggregated
    engine (no P/D role) with TP32 x DCP32, DP = PP = 1, no expert parallelism and
    max_num_seqs 1. Every other shape is unchanged."""
    if not envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE:
        return
    pc = vllm_config.parallel_config
    if (
        pc.tensor_parallel_size != 32
        or pc.decode_context_parallel_size != 32
        or pc.data_parallel_size != 1
        or pc.pipeline_parallel_size != 1
        or pc.enable_expert_parallel
        or vllm_config.scheduler_config.max_num_seqs != 1
        or pd_role(vllm_config)
    ):
        return
    table = dict(_TP32_LOW_LATENCY)
    # The GPU model runner's buffer_utils reads K31_DRS once, at import. If it is
    # already imported without it, a process forked from this one would run DRS
    # without its UVA buffer registry: keep DRS off then.
    bu = sys.modules.get("vllm.v1.worker.gpu.buffer_utils")
    if bu is not None and not getattr(bu, "_K31_DRS", False):
        del table["K31_DRS"]
    applied = {k: v for k, v in table.items() if k not in os.environ}
    os.environ.update(applied)
    if applied:
        logger.info_once(
            "Kimi K3 TP32 low-latency decode: %s",
            " ".join(f"{k}={v}" for k, v in applied.items()),
        )


def _full_step_tp8_only(vllm_config: "VllmConfig") -> None:
    """With VLLM_KIMI_K3_LOW_LATENCY_DECODE, VLLM_KIMI_K3_FULL_STEP_112_ROWS stays
    on only for TP8 engines without expert parallelism, the only ones that run its
    65-112 row steps. Elsewhere it would only widen the step mailboxes to 112 rows,
    and the TP16 tail (tail_tp16.FastTail7) indexes 64-row mailboxes, so those
    engines get 0: STEP_CAP 64, as before the switch."""
    if "VLLM_KIMI_K3_FULL_STEP_112_ROWS" in os.environ:
        return
    if not envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE:
        return
    pc = vllm_config.parallel_config
    if pc.tensor_parallel_size == 8 and not pc.enable_expert_parallel:
        return
    os.environ["VLLM_KIMI_K3_FULL_STEP_112_ROWS"] = "0"
    logger.info_once(
        "Kimi K3 low-latency decode: VLLM_KIMI_K3_FULL_STEP_112_ROWS=0 "
        "(TP%d%s engine)",
        pc.tensor_parallel_size,
        " expert-parallel" if pc.enable_expert_parallel else "",
    )


def _high_throughput(vllm_config: "VllmConfig", role: str) -> dict[str, str]:
    """The VLLM_KIMI_K3_HIGH_THROUGHPUT entries for this pool; empty for a shape
    without a measured table."""
    pc = vllm_config.parallel_config
    sched = vllm_config.scheduler_config
    spec = vllm_config.speculative_config
    k = (spec.num_speculative_tokens if spec is not None else None) or 0
    seats = sched.max_num_seqs
    if role == "prefill":
        if not _dep_layout(vllm_config) or pc.pipeline_parallel_size != 4:
            return {}
        table = dict(_HT_PREFILL)
        if envs.VLLM_PP_LAYER_PARTITION == "24,24,23,22":
            # The MoE half of the last layer of stages 0 and 1 runs one stage later.
            table["VLLM_K31_PP_MOE_SPILL"] = "23:1,47:2"
        return table
    if _dep_layout(vllm_config):
        if pc.data_parallel_size != 32 or k != 5:
            return {}
        active_rows = (sched.max_num_active_seqs or seats) * (1 + k)
        return {
            **_HT_DEP_DECODE,
            **(_HT_DEP_WIDE if active_rows > 96 else _HT_DEP_NARROW),
            "K31_MKDEP_R2D_ROWS": str(seats * (1 + k)),
            "K31_R2D_NMAX": str(max(16, 1 << (seats - 1).bit_length())),
        }
    if (
        envs.VLLM_KIMI_K3_HYBRID_EP_MOE
        and pc.enable_expert_parallel
        and pc.tensor_parallel_size == pc.decode_context_parallel_size == 8
        and pc.data_parallel_size == 4
        and (seats, k) in ((16, 7), (32, 5))
    ):
        # VLLM_K31_MLA_REQ_OWNER: the GiB per GPU taken from the KV cache.
        if seats == 16:
            return _HT_HYBRID_DECODE | {"VLLM_K31_MLA_REQ_OWNER": "26"}
        return _HT_HYBRID_DECODE | {
            "K31_HYB_KDA_B32": "1",
            "VLLM_K31_MLA_REQ_OWNER": "30",
            "VLLM_K31_MLA_REQ_MOVE": "1",
            "VLLM_K31_DSA_SPLIT_SELECT": "1",
        }
    return {}


def apply(vllm_config: "VllmConfig") -> None:
    """Fill in the serving defaults for this engine's P/D role."""
    if not envs.VLLM_K31_SERVED_DEFAULTS:
        return
    model_config = vllm_config.model_config
    archs = (getattr(model_config, "architectures", None) or []) if model_config else []
    if not any(a in _KIMI_K3_ARCHS for a in archs):
        return
    _low_latency_verify_rows(vllm_config)
    _tp16_low_latency(vllm_config)
    _tp32_low_latency(vllm_config)
    _full_step_tp8_only(vllm_config)
    role = pd_role(vllm_config)
    if role not in ("prefill", "decode"):
        if envs.VLLM_KIMI_K3_HIGH_THROUGHPUT:
            logger.warning_once(
                "VLLM_KIMI_K3_HIGH_THROUGHPUT ignored: this engine has no P/D role "
                "(set VLLM_PD_ROLE)"
            )
        return
    table = {
        "VLLM_PD_ROLE": role,
        **_COMMON,
        **(_PREFILL if role == "prefill" else _DECODE),
    }
    if _dep_layout(vllm_config):
        table.update(_DEP_PREFILL if role == "prefill" else _DEP_DECODE)
        if role == "decode" and vllm_config.parallel_config.data_parallel_size >= 48:
            table.update(_DEP48_DECODE)
            if vllm_config.scheduler_config.max_num_seqs <= 8:
                table.update(_DEP48_LOW_B_DECODE)
    if envs.VLLM_KIMI_K3_HIGH_THROUGHPUT:
        if high_throughput := _high_throughput(vllm_config, role):
            table.update(high_throughput)
        elif "K31P_POOL_ROLE" not in os.environ:
            # A worker also builds a config for the draft model (DCP 1, one pipeline
            # stage); it already has the entries applied for the target.
            logger.warning_once(
                "VLLM_KIMI_K3_HIGH_THROUGHPUT ignored: no table for this %s pool shape",
                role,
            )
    applied = {k: v for k, v in table.items() if k not in os.environ}
    os.environ.update(applied)
    kept = sorted(set(table) - set(applied))
    logger.info_once(
        "Kimi K3 %s engine: %d serving defaults applied, %d set by the user (%s)",
        role,
        len(applied),
        len(kept),
        " ".join(kept) or "-",
    )
