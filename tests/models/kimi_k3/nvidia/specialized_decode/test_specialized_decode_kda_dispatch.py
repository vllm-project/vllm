# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 specialized decode, KDA family (CPU): the merged kernel dispatch of
`cutedsl.kda.prepared` (upstream's RecoverSSM record cores beside the tuned plain
verify tables), the deferred-verify record protocol switch, the folded env knobs and
the record-format state layout of `vllm.v1.worker.mamba_utils`. No kernel compiles."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("cutlass")

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda import (  # noqa: E402
    flow,
    head_defer,
    head_multi,
    inproj64,
    prepared,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import (  # noqa: E402
    providers,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.shapes import (  # noqa: E402
    Unsupported,
)
from vllm.v1.worker import mamba_utils  # noqa: E402

RUBIN, GB300 = (10, 7), (10, 3)
KDA_DIR = Path(prepared.__file__).parent


def test_no_env_reads_in_kda_family():
    """Every KDA decode kernel and table reads no environment variable: the shipped
    `K31PL_*` / `VLLM_K31_KDAFLOW_*` knobs are folded into module constants."""
    for path in sorted(KDA_DIR.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
                pytest.fail(f"{path.name}:{node.lineno} reads the environment")


def test_folded_env_defaults():
    """The served values of the removed env knobs are the defaults."""
    assert prepared.batch_table(prepared.VERIFY_COLS[RUBIN])[8] == 7
    loop = prepared.batch_table(prepared.FP32_LOOP[RUBIN][8][6])
    assert set(loop) == set(range(9, 24))
    assert head_multi.MULTI_TILE[2, 8] == (8, 15, 21)
    assert head_defer.OWN_CONV is True
    assert inproj64.FA_PUBLISH is True and inproj64.LIVE_PUSH is True
    assert flow.FLOW_SWZ is True
    assert flow.WARM2_MAX == 120
    assert flow.warm2_for(8, 120, False) and not flow.warm2_for(8, 121, False)


def test_record_protocol_shapes():
    """The deferred-verify record protocol: Rubin, an FP32 state, q8, TP16 (6 heads
    per rank) only."""
    assert prepared.record_protocol(8, False, 6, RUBIN)
    assert not prepared.record_protocol(8, True, 6, RUBIN)  # BF16 state
    assert not prepared.record_protocol(4, False, 6, RUBIN)
    assert not prepared.record_protocol(8, False, 12, RUBIN)
    assert not prepared.record_protocol(8, False, 6, GB300)


@pytest.mark.parametrize(
    "requests,q,expected",
    [
        (1, 8, "kdasplit"),  # KdaSplitStock (record form under the protocol)
        (9, 8, "loopstock"),  # FP32_LOOP (the served rows 9-23) ...
        (16, 8, "loopstock"),  # ... ahead of FP32_HALF (11-17)
        (24, 8, "loopstock"),  # FP32_VERIFY_WIDE
        (64, 8, "loopstock"),
        (38, 4, "kdasplit"),  # FP32_VERIFY_WIDE 36-40:0
        (300, 4, "feed"),  # FP32_FEED, open-ended above the last row
        (8, 1, "kdasplit"),  # q = 1 never runs a wide verify kernel
    ],
)
def test_rubin_fp32_verify_kernel(requests, q, expected):
    assert prepared.verify_kernel(requests, q, RUBIN, False, 0, 6) == expected


def test_gb300_plain_verify_keeps_kdasplit():
    """Without tuned tables (GB300) every plain verify row runs KdaSplitStock, and
    the wide verify rows stay on the stock KDA core (upstream's measurement)."""
    for requests in (1, 16, 64, 320):
        assert prepared.wide_kind(requests, 5, GB300, False, 0, 6) == 0
    assert not prepared.wide_tuned(GB300)
    assert prepared.wide_tuned(RUBIN)
    for dcp in (False, True):
        assert providers.wide_caps(dcp, False, GB300)["kda"] == 0
        assert providers.wide_caps(dcp, False)["kda"] == 0
        rubin = providers.wide_caps(dcp, False, RUBIN)
        assert rubin["kda"] == providers.ATTENTION_MAX
        assert providers.wide_caps(dcp, True)["kda"] == providers.ATTENTION_MAX


def test_split_stock_keeps_upstream_lean_field():
    """KdaSplitStock drops the evict hint of an unstaged schedule but keeps the
    sixth (lean, bitwise) field of upstream's TP16 B1 verify row, and always runs
    gate mode 0 with the narrow F_B order (stock's BF16 gates)."""
    schedule = prepared.schedule_of(6, 1, 0, 8, GB300, False)
    assert tuple(schedule) == (1, 8, 2, 8, 0, 1)
    core = prepared.KdaSplitStock(6, 1, 1, False, schedule, 8)
    assert core.lean and core.gate_mode == 0 and core.narrow_fb
    plain = prepared.KdaSplitStock(6, 2, 0, False, (1, 8, 0, 8), 8)
    assert not plain.lean


@pytest.mark.parametrize("bf16_state", [False, True])
def test_make_kernel_record_forms(bf16_state):
    """Rubin TP16 q8: an FP32 state runs the record forms (no per-token checkpoint
    stores), a BF16 state the plain kernels."""
    for requests in (1, 9, 16, 64):
        schedule = prepared.schedule_of(6, requests, 0, 8, RUBIN, bf16_state)
        options = (6, requests, 0, False, schedule, 8, bf16_state)
        kernel = prepared.make_kernel(options, RUBIN)
        records = (prepared.SPLIT_RECORD, *prepared.RECORD_FORMS.values())
        assert (type(kernel) in records) is (not bf16_state), type(kernel)


def _attention(heads=6, state=torch.float32, backend="native"):
    dim = heads * 128
    return SimpleNamespace(
        conv1d=SimpleNamespace(weight=torch.zeros(3 * dim, 1, 4), bias=None),
        dt_bias=torch.zeros(dim),
        A_log=torch.zeros(heads),
        f_b_proj=SimpleNamespace(weight=torch.zeros(dim, 128)),
        o_norm=SimpleNamespace(weight=torch.ones(128), eps=1e-5),
        gate_lower_bound=-5.0,
        recoverssm_records=None,
        kda_spec_decode_backend=backend,
        get_state_dtype=lambda: (torch.bfloat16, state),
        state_records=False,
    )


@pytest.mark.parametrize(
    "capability,state,q,expected",
    [
        (RUBIN, torch.float32, 8, True),
        (RUBIN, torch.bfloat16, 8, False),
        (RUBIN, torch.float32, 4, False),
        (GB300, torch.float32, 8, False),
    ],
)
def test_prepared_kda_sets_state_records(
    monkeypatch, capability, state, q, expected
):
    """PreparedKda decides the record protocol at build (before the runner reads
    the state layout) and marks the layer, whatever runtime built it."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    attention = _attention(state=state)
    core = prepared.PreparedKda(attention, {8: (3216, 0), (1, q): (3216, 0)}, True)
    assert core.state_records is expected
    assert attention.state_records is expected


def test_record_protocol_refuses_flashinfer_verify(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: RUBIN)
    attention = _attention(backend="flashinfer")
    with pytest.raises(RuntimeError, match="record protocol"):
        prepared.PreparedKda(attention, {(1, 8): (3216, 0)}, True)


def test_record_protocol_refuses_bf16_bound_state(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: RUBIN)
    core = prepared.PreparedKda(_attention(), {(1, 8): (3216, 0)}, True)
    assert core.state_records
    conv = torch.empty(4, 3 * 768, 10, device="meta")
    state = torch.empty(4, 6, 128, 128, dtype=torch.bfloat16, device="meta")
    with pytest.raises(Unsupported, match="record protocol"):
        core.prepare_caches((conv, state))


def test_record_state_heads():
    """The align copies fold a layer's temporal state only when the layer runs the
    record protocol; its layout must be FP32 [blocks, heads, 128, 128]."""
    state = torch.empty(3, 6, 128, 128)
    plain = SimpleNamespace(state_records=False)
    assert mamba_utils.record_state_heads(plain, state) == 0
    assert mamba_utils.record_state_heads(object(), state) == 0
    records = SimpleNamespace(state_records=True)
    assert mamba_utils.record_state_heads(records, state) == 6
    with pytest.raises(ValueError, match="record-format state"):
        mamba_utils.record_state_heads(records, state.bfloat16())
    assert mamba_utils.RECORD_TAG_ROW < 32  # within the first fold chunk's rows
    # q <= 8: the corrections take rows V_ROW .. V_ROW + 6 (verify_defer.RECORD_ROWS =
    # V_ROW + 7 rows staged), all below the tag row.
    assert mamba_utils.RECORD_V_ROW + 7 <= mamba_utils.RECORD_TAG_ROW


def test_record_kwargs_default_off():
    """No record-format state: the align kernels launch as before."""
    context = SimpleNamespace(state_record_heads=None)
    assert mamba_utils.MambaSpecDecodeGPUContext.record_kwargs(context) == {}
    heads = torch.tensor([0, 6], dtype=torch.int32)
    context = SimpleNamespace(state_record_heads=heads)
    kwargs = mamba_utils.MambaSpecDecodeGPUContext.record_kwargs(context)
    assert kwargs["HAS_RECORDS"] is True
    assert kwargs["state_record_heads_ptr"] is heads
