# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native DCP Q grid selection at real-cache binding, before graph capture."""

from types import SimpleNamespace as NS

import pytest
import torch


def _stock():
    pass


def _direct():
    pass


def _runtime(monkeypatch):
    pytest.importorskip("cutlass.cute")
    import vllm.distributed as dist
    from vllm import config, platforms
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (
        prepared,
        wire_wait,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    monkeypatch.setattr(prepared, "QUERY_WAIT_WIDE_FROM", 1 << 30)
    props = NS(name="NVIDIA GB300", major=10, minor=3, multi_processor_count=152)
    cfg = NS(parallel_config=NS(data_parallel_size=4))
    ep = NS(world_size=32)
    monkeypatch.setattr(config, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(dist, "get_ep_group", lambda: ep)
    props.logical_id = 2
    platform = NS(
        device_id_to_physical_device_id=lambda i: props.logical_id,
        visible_device_id_to_physical_device_id=lambda i: i,
        get_device_capability=lambda i: (props.major, props.minor) if i == 2 else None,
        num_compute_units=lambda i: props.multi_processor_count if i == 2 else 0,
        get_device_name=lambda i: props.name if i == 2 else "",
    )
    monkeypatch.setattr(platforms, "current_platform", platform)
    rt = NS(
        tp=8,
        dcp=8,
        q=6,
        device=torch.device("cpu", 2),
        group=object(),
        layers=[object()] * 3,
        wide=(30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96),
        attention={},
        ep=ep,
        cfg=cfg,
        props=props,
    )
    rt.attention[0] = NS(kind="kda")
    for i in (1, 2):
        keys = [(rows, q) for rows in rt.wide for q in (1, 6)]
        core = NS(
            layer=NS(
                _quant_after_dcp_gather=True,
                kv_cache_dtype="fp8",
                use_shardq=False,
                use_pcp=False,
            ),
            indexer=NS(use_fp4_cache=False),
            fp8=True,
            heads=12,
            parity=i - 1,
            box=object(),
            query_stage=NS(scales=(object(),)),
            wire_wait=dict.fromkeys(keys, _stock),
            split=dict.fromkeys(keys, True),
            overlaps=dict.fromkeys(keys, "fork"),
            cores=dict.fromkeys(keys, "prims_ts"),
            cores_ab={},
        )
        rt.attention[i] = NS(kind="dsa", core=core)
    monkeypatch.setattr(
        wire_wait, "prepare_wire", lambda *args, full: _direct if full else _stock
    )
    return hybrid, rt, wire_wait


@pytest.mark.parametrize(
    "tp,dcp,q,dp,ep,want",
    [
        (8, 8, 6, 4, 32, True),
        (8, 8, 6, 6, 48, True),
        (8, 8, 8, 4, 32, True),
        (8, 8, 8, 8, 64, True),
        (8, 8, 6, 4, 48, False),
        (16, 16, 8, 2, 32, False),
        (8, 4, 6, 4, 32, False),
        (8, 8, 1, 4, 32, False),
    ],
)
def test_grid_topology(monkeypatch, tp, dcp, q, dp, ep, want):
    hybrid, rt, _ = _runtime(monkeypatch)
    rt.tp, rt.dcp, rt.q = tp, dcp, q
    rt.cfg.parallel_config.data_parallel_size, rt.ep.world_size = dp, ep
    assert hybrid._direct_receivers(rt) is want


@pytest.mark.parametrize(
    "case,local_off,veto",
    [
        ("wide waits", range(80, 97), ()),
        ("supported", (), ()),
        ("peer veto", (), (60,)),
        ("JIT error", (66,), ()),
        ("front", (60,), ()),
        ("unsplit", (66,), ()),
        ("other core", (66,), ()),
        ("other capture core", (66,), ()),
        ("missing wire", (60,), ()),
        ("missing width", {*range(42, 97)} - {60}, ()),
        ("shardq", range(42, 97), ()),
        ("other KV", range(42, 97), ()),
        ("other GPU", range(42, 97), ()),
        ("unknown", range(42, 97), ()),
        ("other capability", range(42, 97), ()),
        ("other name", range(42, 97), ()),
        ("remapped", range(42, 97), ()),
        ("unknown index", range(42, 97), ()),
    ],
)
def test_receiver_vote(monkeypatch, case, local_off, veto):
    hybrid, rt, wire = _runtime(monkeypatch)
    widths = wire.direct_rows(6)
    local = [rows in rt.wide and rows not in local_off for rows in widths]
    core = rt.attention[2].core
    if case == "JIT error":

        def build(box, parity, rows, *args, full):
            if rows == 66 and parity:
                raise RuntimeError("optional build failed on last layer")
            return _direct

        monkeypatch.setattr(wire, "prepare_wire", build)
    elif case == "front":
        core.overlaps[60, 6] = "front"
    elif case == "unsplit":
        core.split[66, 6] = False
    elif case == "other core":
        core.cores[66, 6] = "trtllm"
    elif case == "other capture core":
        core.cores_ab[66, 6] = {"trtllm"}
    elif case == "wide waits":
        from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import prepared

        monkeypatch.setattr(prepared, "QUERY_WAIT_WIDE_FROM", 80)
    elif case == "missing wire":
        del core.wire_wait[60, 6]
    elif case == "missing width":
        rt.wide = (60,)
    elif case == "shardq":
        core.layer.use_shardq = True
    elif case == "other KV":
        core.layer.kv_cache_dtype = "nvfp4_ds_mla"
    elif case == "other GPU":
        rt.props.multi_processor_count = 148
    elif case == "other capability":
        rt.props.minor = 0
    elif case == "other name":
        rt.props.name = "NVIDIA B300"
    elif case == "remapped":
        rt.props.logical_id = 1
    elif case == "unknown index":
        rt.device = torch.device("cpu")
    elif case == "unknown":
        del core.layer._quant_after_dcp_gather
    votes = []

    def vote(ready, op, group):
        assert group is rt.group and op == torch.distributed.ReduceOp.MIN
        votes.append(ready.tolist())
        for rows in veto:
            ready[widths.index(rows)] = 0

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    hybrid._prepare_query_receivers(rt)
    assert votes == [local]
    enabled = {m for m, on in zip(widths, local) if on} - {*veto}
    for i in (1, 2):
        table = rt.attention[i].core.wire_wait
        for (rows, q), launch in table.items():
            assert launch is (_direct if rows in enabled and q == 6 else _stock)
