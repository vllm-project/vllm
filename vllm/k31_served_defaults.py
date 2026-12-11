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

`VLLM_K31_SERVED_DEFAULTS=0` turns the whole table off.
"""

import os
from typing import TYPE_CHECKING

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Both roles: the Mooncake store key schema must match on prefill and decode.
_COMMON: dict[str, str] = {
    "VLLM_MOONCAKE_SHORT_TAIL_TTL_S": "60",  # short partial-tail keys expire
}

_PREFILL: dict[str, str] = {
    "VLLM_LONG_PREFILL_FILL_BUDGET": "1",  # fill the leftover step budget
    "VLLM_MOONCAKE_ALIGNED_STATE_TTL_S": "20",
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

# A decode pool that runs the DEP layout (TP1 attention, experts sharded over the
# data-parallel ranks): the MoE step's served path. NVFP4 MegaMoE routed experts with
# pre-dispatch, the MXFP8 shared expert on its own stream with the fused SiTU + MXFP8
# front (each enabled only where its init probe or capability check passes) and the
# MXFP8 projection quantizer / tactics. Applied only to processes with the DEP layout,
# so hybrid and TP decode pools keep their behaviour.
_DEP_DECODE: dict[str, str] = {
    "K31_NVFP4_DEPMOE": "1",
    "K31_M1": "1",
    "K31_DEPMOE_F3": "1",
    "K31_F3": "1",
    "K31_DEPMOE_SIDE_PRIO": "-2",
    "K31_MXFP8_FASTQ": "1",
    "K31_MXFP8_TACTICS": "1",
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
    if vllm_config.parallel_config.tensor_parallel_size != 16:
        return
    applied = {k: v for k, v in _TP16_LOW_LATENCY.items() if k not in os.environ}
    os.environ.update(applied)
    if applied:
        logger.info_once("Kimi K3 TP16 low-latency decode: %s", " ".join(applied))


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
    _full_step_tp8_only(vllm_config)
    role = pd_role(vllm_config)
    if role not in ("prefill", "decode"):
        return
    table = {
        "VLLM_PD_ROLE": role,
        **_COMMON,
        **(_PREFILL if role == "prefill" else _DECODE),
    }
    if role == "decode" and _dep_layout(vllm_config):
        table.update(_DEP_DECODE)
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
