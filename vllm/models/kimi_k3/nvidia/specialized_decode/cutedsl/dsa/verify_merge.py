# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Use the TP16 score histogram for the two-request q8 exchange.

Only replace the merge in the prepared (16, 8) slot. In particular the scorer,
local top-192 push, epochs, padded rows, ID-emitting diagnostics and the q1
graph with the same physical row count retain their own dispatch. On GB300
with the four-size verify menu the change saved 0.19 ms per step across 24
DSA layers at a 131k-token prefix (paired center, two visits).

VLLM_KIMI_K3_TP16_WIDE_VERIFY=1 also binds the (24, 8) and (32, 8) slots, or at q6
the (24, 6) slot, for any KV page size and with an FP32 KDA conv cache.
"""

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

from .... import nvfp4_view
from ..mla.query_wide import SPLIT_FROM
from .attn_fi import KERNELS
from .sparse_dcp_tp16 import hyb32_on

logger = init_logger(__name__)

WIDE = envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY
_KEYS = {8: ((16, 8), (24, 8), (32, 8)) if WIDE else ((16, 8),)}
_STEPS = {8: (8, 16, 24, 32)}
if WIDE:
    _KEYS[6], _STEPS[6] = ((24, 6),), (6, 12, 18, 24)


def _eligible(rt):
    box, cache, i = rt.dsa_dcp_box, rt.cache_config, rt.device.index
    return (
        rt.tp == rt.dcp == 16
        and rt.q in _KEYS
        and rt.hybrid is None
        and rt.single_replica
        and rt.batches == _STEPS[rt.q]
        and not rt.wide
        and not hyb32_on()
        and i is not None
        and current_platform.device_id_to_physical_device_id(i)
        == current_platform.visible_device_id_to_physical_device_id(i)
        and current_platform.get_device_capability(i) == (10, 3)
        and current_platform.num_compute_units(i) == 152
        and "GB300" in current_platform.get_device_name(i)
        and not nvfp4_view.enabled(rt.backbone.config)
        and cache.cache_dtype == "fp8"
        and (WIDE or cache.mamba_cache_dtype == "bfloat16")
        and cache.mamba_ssm_cache_dtype == "float32"
        and box is not None
        and (box.size, box.rank, box.heads, box.q_heads) == (16, rt.rank, 6, 128)
        and box.interleave == 1
        and box.cap == 64
        and box.q.dtype == torch.uint8
        and not box.q_mc
        and box.q_wire is not None
        and box.q_wire.dtype == torch.bfloat16
        and box.q_wire_mc != 0
    )


def _exchange(core, box, parity, key):
    stage = core.indexer_stage
    f = stage.fused
    rows = key[0]
    split = rows >= SPLIT_FROM
    # Check the bound interleave via the DcpBox. The indexer's own
    # interleave property requires a forward context, absent at KV bind.
    if not (
        core.box is box
        and core.parity == parity
        and (WIDE or core.tp16_pair is None)
        and core.fp8
        and not core.nvfp4
        and core.fi is not None
        and core.fi.fmt == "native"
        and core.cores.get(key) in (KERNELS if WIDE else ("prims_ts",))
        and not core.cores_ab.get(key)
        and core.split[key] == split
        and core.overlaps[key] == ("fork" if split else "front")
        and key not in core.after_front
        and stage.fp4
        and stage.topk == 2048
        and stage.local_topk == 192
        and stage.dcp_ids is None
        and f is not None
        and f.indexer is stage.indexer
        and f.indexer.dcp_world_size == 16
        and f.indexer.topk_tokens == 2048
        and f.planes == 1
        and (WIDE or f.page == 704)
        and f.fp4
        and f.logits_dtype == torch.bfloat16
        and f.ctas == 152
        and f.pitch == f.max_local_len == 65536
        and f.packed
        and f.topk == 192
        and f.exchange is not None
        and f.workspace is not None
        and key in f.exchange_kernels
        and f.exchanges(rows)
        and f.packs(rows)
    ):
        return None
    ex, ws = f.exchange, f.workspace
    _, base = f.exchange_kernels[key]
    if (
        (ex.world, ex.rank, ex.local_topk, ex.rows, ex.pairs)
        == (16, box.rank, 192, 64, 99)
        and (ws.world_size, ws.rank, ws.max_rows, ws.topk, ws.local_topk)
        == (16, box.rank, max(_STEPS[key[1]]), 2048, 192)
        and base.select == "radix"
        and not base.emit_ids
        and base.rows == rows
        and base.exchange is ex
        and base.ws is ws
    ):
        return f
    return None


def _prepare(rt):
    if not _eligible(rt):
        return []
    cores = [a.core for a in rt.attention.values() if a.kind == "dsa"]
    if len(cores) != 24:
        return []
    slots = [
        (key, _exchange(core, rt.dsa_dcp_box, i % 2, key))
        for i, core in enumerate(cores)
        for key in _KEYS[rt.q]
    ]
    if any(f is None for _, f in slots):
        return []

    from .indexer_tp16 import topk_exchange as tp16

    if not (
        tp16.LL64 and tp16.MERGE_FAST and tp16.CHEAP_RESCUE and not tp16.RESCUE_STAMP
    ):
        return []
    return [
        (
            f.exchange_kernels,
            key,
            f.exchange_kernels[key][0],
            tp16.ExchangeMerge(
                f.exchange, f.workspace, key[0], 2048, f.page, ordered_rescue=True
            ),
        )
        for key, f in slots
    ]


def prepare_verify_merge(rt) -> bool:
    """Bind once before capture, after prepare_pair and all native merge JITs.

    Each real KV binding reconstructs the native tables. Keep all of them on
    any local mismatch, optional JIT failure or peer veto.
    """
    try:
        merges = _prepare(rt)
    except Exception as exc:
        logger.warning_once("Kimi K3 TP16 verify merge unavailable: %s", exc)
        merges = []
    keys = _KEYS.get(rt.q, ())
    complete = int(len(merges) == 24 * len(keys) > 0)
    ready = torch.tensor([complete], device=rt.device, dtype=torch.int32)
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=rt.group)
    if not ready.item():
        return False
    for kernels, key, local, merge in merges:
        kernels[key] = local, merge
    logger.info(
        "Kimi K3 TP16 (rows, q)=%s rank=%d histogram merges=%d",
        keys,
        rt.rank,
        len(merges),
    )
    return True
