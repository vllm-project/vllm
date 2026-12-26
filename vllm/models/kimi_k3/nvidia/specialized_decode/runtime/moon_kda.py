# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Boot-only, all-rank B2 projection and prefetch binding for immutable BF16."""

from contextlib import contextmanager
from copy import copy

import torch

from vllm.logger import init_logger

from ... import compressed_scales, nvfp4_view
from .prefetch import weight_ranges
from .stem_cache import compatible

logger = init_logger(__name__)
SITES = tuple(i for i in range(2, 92) if i % 4 != 3)
BYTES = 6288 * 7168 * 2
STORAGE = 67 * BYTES


def require(ok, context):
    if not ok:
        raise ValueError(context)


def room(rt, cfg, extra):
    free, total = torch.cuda.mem_get_info(rt.device)
    cap = int(total * cfg.cache_config.resolved_gpu_memory_utilization)
    require(free - (total - cap) >= extra + (9 << 30), "KV headroom")


def dense(x, dev, shape):
    return (
        x.device == dev
        and x.dtype == torch.bfloat16
        and x.shape == shape
        and x.stride() == (shape[1], 1)
        and x.data_ptr() > 0
        and x.data_ptr() % 32 == 0
    )


def preflight(device, expanded, packed, torch):
    # Separate storage and finite, deterministic full/padded input. No RNG advance.
    x = torch.arange(12 * 7168, dtype=torch.int32, device=device).view(12, 7168)
    x = ((x * 73 + x // 149) % 251 - 125).to(torch.bfloat16) * 0.015625
    y = torch.empty((12, 6288), device=device, dtype=x.dtype)
    z = torch.empty_like(y)
    require(y.data_ptr() != z.data_ptr(), "aliased witness")
    checks = []
    for padded in (False, True):
        if padded:
            x[6:].zero_()
        for i in SITES:
            y.fill_(float("nan"))
            expanded[i].run(x, y)
            # Poison all D lanes, including zeros and the four alignment columns.
            z.view(torch.int16).copy_(y.view(torch.int16).bitwise_not())
            packed[i].run(x, z)
            checks.append(
                torch.isfinite(y).all()
                & (y.view(torch.int16) == z.view(torch.int16)).all()
            )
    require(
        len(checks) == 134 and torch.stack(checks).all().item(),
        "KDA projection mismatch",
    )
    return len(checks)


def _require(ok, where):
    if not ok:
        raise ValueError(f"packed KDA B2 prefetch mismatch at {where}")


def _retarget(rt, providers, projections, cols, cap):
    targets = [i for i in range(2, 92) if i % 4 != 3]
    _require(len(targets) == 67 and set(projections) == set(targets), "layers")
    original, expected, updated = [], [], []
    for i in targets:
        j = i - 1
        prev, cur = rt.layers[j], rt.layers[i]
        old, new = rt.feed_forward[j], providers[j]
        _require(
            prev.layer_idx == j == new.layer_idx == old.layer_idx
            and prev.is_moe_layer
            and cur.layer_idx == i
            and new is not old
            and new.experts is not old.experts
            and new.experts.grid_for(12) == 140
            and new.experts.ahead.get(12)
            and 12 in new.experts.prepared,
            j,
        )
        table = new.ahead.get(12)
        _require(
            table is not None
            and table is old.ahead.get(12)
            and table is rt.prefetch.ahead(j, 12)
            and table.device == rt.device
            and table.dtype == torch.int64
            and table.shape == (8, 2)
            and table.is_contiguous()
            and table.data_ptr() % 16 == 0,
            j,
        )
        expanded = cur.self_attn.in_proj_qkvgfab.weight
        packed = projections[i].weight
        _require(
            expanded.shape == (6288, 7168)
            and packed.shape == (6288, cols)
            and packed.device == expanded.device == rt.device
            and packed.dtype == expanded.dtype == torch.bfloat16
            and packed.is_contiguous()
            and packed.data_ptr() % 32 == 0
            and packed.data_ptr() != expanded.data_ptr(),
            i,
        )
        up = prev.mlp.routed_expert_up_proj.weight
        shard = up[896 * rt.rank : 896 * (rt.rank + 1)]
        first = weight_ranges((shard,))
        _require(
            up.shape[0] == 7168
            and up.device == rt.device
            and first == [(shard.data_ptr(), 6422528)],
            j,
        )
        original.append(table)
        empty = [(0, 0)] * 6
        expected.append(first + weight_ranges((expanded,), 32 << 20) + empty)
        updated.append(first + weight_ranges((packed,), cap) + empty)

    # One admission check before changing any private dictionary. A changed
    # stock cap, pointer, optional extra hint, or stale table vetoes all 67.
    baseline = torch.tensor(expected, dtype=torch.int64, device="cpu")
    _require(torch.equal(torch.stack(original).cpu(), baseline), "stock table")
    tables = torch.tensor(updated, dtype=torch.int64, device=rt.device)
    for i, table in zip(targets, tables.unbind()):
        moe = providers[i - 1]
        # direct_verify uses copy(self), so its original ahead dict is shared.
        moe.ahead = {**moe.ahead, 12: table}


def eligible(rt, cfg):
    target = cfg.speculative_config.target_model_config
    configs = (
        rt.backbone.config,
        cfg.model_config.hf_config,
        cfg.model_config.hf_text_config,
        target.hf_config,
        target.hf_text_config,
        getattr(target.hf_config, "text_config", None),
    )
    return (
        rt.stem_cache is not None
        and rt.stem_cache.ready
        and rt.stem_cache.widths == (12,)
        and rt.stem_cache.valid()
        and compatible(rt, cfg)
        and all(getattr(c, nvfp4_view.MARKER, None) is None for c in configs)
        and compressed_scales.enabled(cfg)
        and cfg.cache_config.enable_extensible_kv_cache
        and rt.device.type == "cuda"
        and torch.cuda.current_device() == rt.device.index
        and not torch.cuda.is_current_stream_capturing()
        and torch.cuda.get_device_capability(rt.device) == (10, 3)
        and torch.cuda.get_device_properties(rt.device).multi_processor_count == 152
        and torch.distributed.get_world_size(rt.group) == 8
        and torch.distributed.get_rank(rt.group) == rt.rank
    )


class Moon:
    def __init__(self, rt, providers, ops):
        self.providers, self.ops = providers, ops
        self.attention, self.direct = rt.attention, rt.direct_mlps
        self.native = self.direct[12]
        self.original = {i: self.attention[i].verify_warp for i in SITES}

    def apply(self):
        require(
            self.native is self.direct[12]
            and all(
                self.attention[i].verify_warp is op for i, op in self.original.items()
            ),
            "stale B2 dispatch",
        )
        self.direct[12] = self.providers
        for i, op in self.ops.items():
            self.attention[i].verify_warp = op

    @contextmanager
    def bound(self):
        self.apply()
        try:
            yield
        finally:
            self.direct[12] = self.native
            for i, op in self.original.items():
                self.attention[i].verify_warp = op


def stage(rt, moe_type):
    from ..cutedsl.gemm.moon_pack import pack
    from ..cutedsl.gemm.moon_projection import Projection
    from ..cutedsl.gemm.warp_splitk import WarpSplitKTactic

    orig = rt.direct_mlps[12]
    require(
        len(rt.layers) == 93 and set(orig) == set(rt.attention) == set(range(93)),
        "layers",
    )
    require(
        len(rt.hidden) == 2
        and all(dense(x[:12], rt.device, (12, 7168)) for x in rt.hidden),
        "input",
    )
    providers = orig.copy()
    for j in range(1, 93):
        p = orig[j]
        require(
            isinstance(p, moe_type)
            and p is not rt.feed_forward[j]
            and p.experts is not rt.feed_forward[j].experts
            and p.experts.grid_for(12) == 140,
            "direct expert dispatch",
        )
    ops = {}
    spans = []
    for i in SITES:
        a = rt.attention[i]
        w = rt.layers[i].self_attn.in_proj_qkvgfab.weight
        native = a.verify_warp
        require(
            a.kind == "kda"
            and a.layer is rt.layers[i]
            and a.standalone_gb300
            and a.core.standalone_gb300
            and dense(w, rt.device, (6288, 7168))
            and not w.requires_grad
            and a.projection.weight is w
            and a.projection.engine(12) == "warp"
            and 12 not in a.verify_kda
            and 12 not in a.verify_projection
            and native.weight is w
            and set(native.codes) == {12}
            and native.tactics[12]
            == WarpSplitKTactic(16, 16, 256, 5, 2, compact12=True)
            and dense(a.storage[12][0], rt.device, (12, 6288)),
            "KDA dispatch",
        )
        carrier, count = pack(w)
        require(
            dense(carrier, rt.device, (6288, 7168))
            and carrier.storage_offset() == 0
            and carrier.untyped_storage().nbytes() == BYTES
            and not carrier.requires_grad,
            "carrier",
        )
        spans.extend((x.data_ptr(), x.data_ptr() + BYTES) for x in (w, carrier))
        ops[i] = Projection(carrier, count)
        providers[i - 1] = copy(orig[i - 1])
    spans.sort()
    require(
        len(spans) == 134 and all(a[1] <= b[0] for a, b in zip(spans, spans[1:])),
        "alias",
    )
    _retarget(rt, providers, ops, 7168, 32 << 20)
    bundle = Moon(rt, providers, ops)
    preflight(rt.device, bundle.original, ops, torch)
    return bundle


def prepare(rt, cfg, moe_type):
    dist = torch.distributed
    ballot = torch.zeros(1, dtype=torch.int32, device=rt.device)

    def vote(ok):
        ballot.fill_(int(ok))
        dist.all_reduce(ballot, op=dist.ReduceOp.MIN, group=rt.group)
        return ballot.item() == 1

    ok = False
    try:
        if eligible(rt, cfg):
            room(rt, cfg, STORAGE + (256 << 20))
            ok = True
    except Exception as exc:
        logger.warning("KDA admission veto: %s", exc)
    if not vote(ok):
        return None
    ready = None
    try:
        bundle = stage(rt, moe_type)
        torch.cuda.synchronize(rt.device)
        room(rt, cfg, 0)
        ready = bundle
    except Exception as exc:
        torch.cuda.synchronize(rt.device)
        logger.warning("KDA packing veto: %s", exc)
    if not vote(ready is not None):
        return None
    return ready
