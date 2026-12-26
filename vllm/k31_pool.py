# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""[Kimi K3] Serving-pool role for the role-keyed prefill kernel defaults
of the GB300 max-throughput stack.

The role comes only from K31P_POOL_ROLE (prefill | decode | agg), which the
max-throughput launcher exports per pool. It is deliberately independent of
VLLM_PD_ROLE (vllm/k31_served_defaults.py): engines that do not export
K31P_POOL_ROLE keep every flag below off, so existing P/D recipes are unchanged.
(The reference tree also classified a process as prefill from the
DG_NVFP4_MOE_BLOCK_K=256 + DG_NVFP4_MOE_BLOCK_M=240 tile env when the role was
unset; that legacy fallback is not ported.)

Read once from the environment as the process received it.
"""

import logging
import os

_log = logging.getLogger(__name__)
ROLE = os.environ.get("K31P_POOL_ROLE", "").strip().lower()
PREFILL_POOL = ROLE == "prefill"

# Flags whose default follows the prefill role (an explicit value always wins).
ROLE_FLAGS = (
    "K31_PF_GU",
    "K31_PF_GNQ",
    "K31_PF_ATTNRES",
    "K31_PF_RTOPK",
    "K31_PF_QABS",
    "K31_PF_STAGE",
)


def prefill_default(name: str) -> bool:
    """Opt-in flag `name` ("1" on, anything else off) whose default is ON for
    prefill pools only; an explicit value wins."""
    v = os.environ.get(name)
    if v is None or v == "":
        return PREFILL_POOL
    return v == "1"


def resolved() -> dict:
    """The role-keyed defaults as this process resolves them."""
    out: dict = {n: int(prefill_default(n)) for n in ROLE_FLAGS}
    out["VLLM_K31_IDX_SCHED"] = os.environ.get("VLLM_K31_IDX_SCHED") or (
        "1" if PREFILL_POOL else "0"
    )
    out["VLLM_K31_PF_TOPK32"] = os.environ.get("VLLM_K31_PF_TOPK32") or (
        "gvr2" if PREFILL_POOL else "per_row"
    )
    out["VLLM_USE_FUSED_MQA_TOPK"] = os.environ.get("VLLM_USE_FUSED_MQA_TOPK") or (
        "0" if ROLE == "decode" else "1"
    )
    return out


if ROLE:
    _log.info(
        "k31_pool: role=%s defaults %s",
        ROLE,
        " ".join(f"{k}={v}" for k, v in resolved().items()),
    )
