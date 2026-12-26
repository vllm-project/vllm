# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for DCP16 histogram selection. No CUDA context or actual JIT."""

from types import SimpleNamespace as NS

import pytest
import torch


def _setup(monkeypatch):
    pytest.importorskip("cutlass.cute")
    from vllm.models.kimi_k3.nvidia.ops import dcp_topk_merge
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (
        verify_merge as vm,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.indexer_tp16 import (
        topk_exchange as tp16,
    )

    platform = NS(
        device_id_to_physical_device_id=lambda i: i,
        visible_device_id_to_physical_device_id=lambda i: i,
        get_device_capability=lambda i: (10, 3),
        num_compute_units=lambda i: 152,
        get_device_name=lambda i: "NVIDIA GB300",
    )
    monkeypatch.setattr(vm, "current_platform", platform)
    monkeypatch.setattr(vm, "hyb32_on", lambda: False)
    monkeypatch.setattr(vm.nvfp4_view, "enabled", lambda cfg: cfg.nvfp4)
    monkeypatch.setattr(dcp_topk_merge, "index_planes", lambda: 1)
    monkeypatch.setattr(tp16, "CHEAP_RESCUE", True)
    monkeypatch.setattr(tp16, "RESCUE_STAMP", 0)
    box = NS(
        size=16,
        rank=6,
        heads=6,
        q_heads=128,
        interleave=1,
        cap=64,
        q=NS(dtype=torch.uint8),
        q_mc=0,
        q_wire=NS(dtype=torch.bfloat16),
        q_wire_mc=4096,
    )
    rt = NS(
        tp=16,
        dcp=16,
        q=8,
        single_replica=True,
        rank=6,
        batches=(8, 16, 24, 32),
        wide=(),
        hybrid=None,
        device=torch.device("cpu", 2),
        group=object(),
        backbone=NS(config=NS(nvfp4=False)),
        cache_config=NS(
            cache_dtype="fp8",
            mamba_cache_dtype="bfloat16",
            mamba_ssm_cache_dtype="float32",
        ),
        dsa_dcp_box=box,
        attention={0: NS(kind="kda")},
    )
    menus: list[dict[tuple[int | str, ...], tuple[object, object]]] = []
    for i in range(24):
        ex = NS(
            world=16,
            rank=6,
            local_topk=192,
            rows=64,
            pairs=99,
            recv=NS(device=rt.device),
        )
        ws = NS(world_size=16, rank=6, max_rows=32, topk=2048, local_topk=192)
        indexer = NS(dcp_world_size=16, topk_tokens=2048)
        menus.append(
            {
                (b, q): (
                    object(),
                    NS(select="radix", emit_ids=False, rows=b, exchange=ex, ws=ws),
                )
                for b in rt.batches
                for q in (1, 8)
            }
        )
        menus[-1][16, 8, "ids"] = (object(), object())
        fused = NS(
            indexer=indexer,
            planes=1,
            page=704,
            fp4=True,
            logits_dtype=torch.bfloat16,
            ctas=152,
            pitch=65536,
            max_local_len=65536,
            packed=True,
            topk=192,
            exchange=ex,
            workspace=ws,
            exchange_kernels=menus[-1],
            exchanges=lambda r: r == 16,
            packs=lambda r: r == 16,
        )
        stage = NS(
            fp4=True,
            topk=2048,
            local_topk=192,
            indexer=indexer,
            fused=fused,
            dcp_ids=None,
        )
        core = NS(
            indexer_stage=stage,
            box=box,
            parity=i % 2,
            tp16_pair=None,
            fp8=True,
            nvfp4=False,
            fi=NS(fmt="native"),
            cores={(16, 8): "prims_ts"},
            cores_ab={},
            split={(16, 8): False},
            overlaps={(16, 8): "front"},
            after_front=set(),
        )
        rt.attention[i + 1] = NS(kind="dsa", core=core)
    state = NS(
        votes=[],
        veto=False,
        compiled=0,
        fail=False,
        tp16=tp16,
        before=[m.copy() for m in menus],
        menus=menus,
    )

    def compile_merge(*args, ordered_rescue):
        state.compiled += 1
        assert args[0] in (16, 24, 32)
        assert args[1:] == (2048, 192, 16, 704, False, 2, True, True)
        assert ordered_rescue
        if state.fail and state.compiled == 24:
            raise RuntimeError("last layer JIT failed")
        return object()

    def vote(ready, op, group):
        assert group is rt.group and op == vm.dist.ReduceOp.MIN
        assert state.menus == state.before
        state.votes.append(ready.item())
        if state.veto:
            ready.zero_()

    monkeypatch.setattr(tp16, "compile_merge", compile_merge)
    monkeypatch.setattr(vm.dist, "all_reduce", vote)
    return rt, state, vm


def test_binds_one_physical_shape(monkeypatch):
    rt, state, vm = _setup(monkeypatch)
    assert vm.prepare_verify_merge(rt) is True
    assert state.votes == [1] and state.compiled == 24
    for old, new in zip(state.before, state.menus):
        assert old.keys() == new.keys()
        assert [k for k in old if new[k] is not old[k]] == [(16, 8)]
        local, original = old[16, 8]
        producer, selected = new[16, 8]
        assert producer is local
        assert selected.select == "digits"
        assert selected.exchange is original.exchange and selected.ws is original.ws


@pytest.mark.parametrize("q", [8, 6])
def test_wide_binds_every_verify_shape(monkeypatch, q):
    rt, state, vm = _setup(monkeypatch)
    keys = ((16, 8), (24, 8), (32, 8)) if q == 8 else ((24, 6),)
    monkeypatch.setattr(vm, "WIDE", True)
    monkeypatch.setitem(vm._KEYS, q, keys)
    monkeypatch.setitem(vm._STEPS, q, tuple(range(q, 4 * q + 1, q)))
    rt.q, rt.batches = q, vm._STEPS[q]
    rt.cache_config.mamba_cache_dtype = "float32"
    for i in range(24):
        core = rt.attention[i + 1].core
        core.tp16_pair = {16: object()}
        fused = core.indexer_stage.fused
        fused.workspace.max_rows = 4 * q
        for key in keys if q == 6 else keys[1:]:
            if key not in fused.exchange_kernels:  # the (24, 8) slot's, rebound
                fused.exchange_kernels[key] = fused.exchange_kernels[24, 8]
                state.before[i][key] = fused.exchange_kernels[key]
            core.cores[key] = "trtllm"
            core.split[key] = True
            core.overlaps[key] = "fork"
        fused.exchanges = fused.packs = lambda rows: rows <= 32
    assert vm.prepare_verify_merge(rt) is True
    assert state.votes == [1] and state.compiled == 24 * len(keys)
    for old, new in zip(state.before, state.menus):
        assert [k for k in old if new[k] is not old[k]] == list(keys)


@pytest.mark.parametrize(
    "case",
    [
        "peer",
        "late_jit",
        "tp",
        "dcp",
        "q",
        "dp",
        "hybrid",
        "paired_menu",
        "wide",
        "nvfp4",
        "mamba",
        "platform",
        "interleave",
        "wire",
        "missing_layer",
        "paired",
        "fi",
        "override",
        "ids",
        "pitch",
        "logits",
        "planes",
        "rank",
        "capacity",
        "pairs",
        "local_k",
        "stamp",
        "cheap",
        "missing_key",
    ],
)
def test_keeps_native_on_veto(monkeypatch, case):
    rt, state, vm = _setup(monkeypatch)
    core = rt.attention[24].core
    f = core.indexer_stage.fused
    edits = {
        "peer": (state, "veto", True),
        "late_jit": (state, "fail", True),
        "tp": (rt, "tp", 8),
        "dcp": (rt, "dcp", 8),
        "q": (rt, "q", 1),
        "dp": (rt, "single_replica", False),
        "hybrid": (rt, "hybrid", object()),
        "paired_menu": (rt, "batches", (8, 16)),
        "wide": (rt, "wide", (40,)),
        "nvfp4": (rt.backbone.config, "nvfp4", True),
        "mamba": (rt.cache_config, "mamba_ssm_cache_dtype", "bfloat16"),
        "platform": (vm.current_platform, "num_compute_units", lambda i: 148),
        "interleave": (core.box, "interleave", 2),
        "wire": (core.box.q_wire, "dtype", torch.uint8),
        "paired": (core, "tp16_pair", object()),
        "fi": (core, "cores", {(16, 8): "trtllm"}),
        "override": (core, "cores_ab", {(16, 8): {"trtllm"}}),
        "ids": (core.indexer_stage, "dcp_ids", object()),
        "pitch": (f, "pitch", 32768),
        "logits": (f, "logits_dtype", torch.float32),
        "planes": (f, "planes", 2),
        "rank": (f.workspace, "rank", 0),
        "capacity": (f.workspace, "max_rows", 16),
        "pairs": (f.exchange, "pairs", 100),
        "local_k": (f, "topk", 256),
        "stamp": (state.tp16, "RESCUE_STAMP", 32),
        "cheap": (state.tp16, "CHEAP_RESCUE", False),
    }
    if case == "missing_layer":
        del rt.attention[24]
    elif case == "missing_key":
        del f.exchange_kernels[16, 8]
        del state.before[-1][16, 8]
    else:
        monkeypatch.setattr(*edits[case])
    assert vm.prepare_verify_merge(rt) is False
    assert state.votes == [int(case == "peer")]
    assert state.compiled == (24 if case in ("peer", "late_jit") else 0)
    assert state.menus == state.before


@pytest.mark.parametrize(
    "rows,page,ids",
    [
        (8, 704, False),
        (40, 704, False),
        (16, 704, True),
    ],
)
def test_histogram_rejects_unproven_descriptor(monkeypatch, rows, page, ids):
    rt, state, _ = _setup(monkeypatch)
    f = rt.attention[24].core.indexer_stage.fused
    workspace = NS(**{**vars(f.workspace), "max_rows": 64})
    with pytest.raises(RuntimeError, match="four-request DCP16"):
        state.tp16.ExchangeMerge(
            f.exchange, workspace, rows, 2048, page, ids, ordered_rescue=True
        )
    assert not state.compiled
