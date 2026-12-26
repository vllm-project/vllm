# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's KdaSplit verify under RecoverSSM: it leaves each request's
checkpoint, and the stock commit of its records reproduces the per-token states the
plain verify writes."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(100)
):
    pytest.skip("The specialized decode needs SM10x", allow_module_level=True)
pytest.importorskip("cutlass")

from vllm.models.kimi_k3.nvidia.ops.recoverssm import (  # noqa: E402
    KDARecoverSSMCommitContext,
    KDARecoverSSMRecords,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda.prepared import (  # noqa: E402
    PreparedKda,
)

D, HEADS, Q = 128, 12, 8  # TP8 Kimi-K3 heads, DSpark K=7 verify
DIM = HEADS * D
LOWER_BOUND = -5.0
DEVICE = torch.device("cuda")


def _attention(records):
    bf = torch.bfloat16
    linear = lambda rows, cols, s: SimpleNamespace(
        weight=(torch.randn(rows, cols, device=DEVICE) * s).to(bf)
    )
    return SimpleNamespace(
        conv1d=SimpleNamespace(
            weight=(torch.randn(3 * DIM, 1, 4, device=DEVICE) * 0.5).to(bf), bias=None
        ),
        dt_bias=torch.randn(DIM, device=DEVICE) * 0.5,
        A_log=torch.randn(HEADS, device=DEVICE) * 0.5,
        f_b_proj=linear(DIM, D, D**-0.5),
        o_norm=SimpleNamespace(weight=torch.rand(D, device=DEVICE) + 0.5, eps=1e-6),
        gate_lower_bound=LOWER_BOUND,
        recoverssm_records=records,
    )


@pytest.mark.parametrize("requests", [1, 4])
@torch.inference_mode()
def test_recoverssm_verify_and_commit_match_plain_verify(requests, monkeypatch):
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
        lambda: "DS",
    )
    torch.manual_seed(requests)
    records = KDARecoverSSMRecords.allocate(
        requests, HEADS, Q, D, torch.bfloat16, DEVICE
    )
    plain = _attention(None)
    recover = SimpleNamespace(**{**vars(plain), "recoverssm_records": records})

    slots = 1 + requests * Q
    conv = torch.randn(slots, 3 * DIM, Q + 2, device=DEVICE).to(torch.bfloat16)
    state = torch.randn(slots, HEADS, D, D, device=DEVICE) * 0.1
    pitch = 4 * DIM + D + HEADS
    projected = torch.randn(requests * Q, pitch, device=DEVICE).to(torch.bfloat16)
    accepted = torch.ones(requests, dtype=torch.int32, device=DEVICE)
    # Plain verify: request b's token t state goes to slot 1 + b * Q + t.
    table = torch.arange(1, slots, dtype=torch.int32, device=DEVICE).view(-1, Q)
    checkpoints = table[:, :1].contiguous()

    outs, caches = [], []
    recovered = (recover, checkpoints)
    for attention, rows in ((plain, table), recovered, recovered):
        cache = (conv.clone(), state.clone())
        kda = PreparedKda(attention, {(requests, Q): (pitch, 1)}, True)
        out = torch.empty(requests * Q, DIM, device=DEVICE, dtype=torch.bfloat16)
        kda.prepare_caches(cache).run(
            projected, out, caches=cache, slots=rows, accepted=accepted, q=Q
        )
        outs.append(out)
        caches.append(cache)
    (plain_conv, plain_state), (conv_after, checkpoint) = caches[:2]

    # The same convolution window and outputs; the checkpoints stay. One and two
    # requests record on KdaSplitOwned, which sums a dot product's four FP32 partials
    # in another order than the plain verify's KdaSplit; a rerun is bit-identical.
    torch.testing.assert_close(outs[2], outs[1], atol=0, rtol=0)
    torch.testing.assert_close(outs[1], outs[0], atol=4e-6, rtol=2**-7)
    assert (outs[1] == outs[0]).float().mean() > 0.999
    torch.testing.assert_close(conv_after, plain_conv, atol=0, rtol=0)
    torch.testing.assert_close(checkpoint, state, atol=0, rtol=0)

    # The stock commit of n sampled tokens folds tokens 0..n-1 into the checkpoint
    # and shifts the convolution window to them.
    sampled = torch.randint(1, Q + 1, (requests,), dtype=torch.int32, device=DEVICE)
    layer = SimpleNamespace(
        kv_cache=(conv_after, checkpoint),
        recoverssm_records=records,
        A_log=recover.A_log,
        dt_bias=recover.dt_bias,
        local_num_heads=HEADS,
        head_dim=D,
        gate_lower_bound=LOWER_BOUND,
    )
    context = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=Q, max_num_reqs=requests, backend="triton"
    )
    query_start = torch.arange(0, (requests + 1) * Q, Q, device=DEVICE).int()
    context.commit(sampled, checkpoints[:, 0], query_start)
    for b in range(requests):
        n, slot = int(sampled[b]), int(checkpoints[b, 0])
        expected = plain_state[int(table[b, n - 1])]
        torch.testing.assert_close(checkpoint[slot], expected, atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(
            conv_after[slot, :, :3], plain_conv[slot, :, n - 1 : n + 2], atol=0, rtol=0
        )


@pytest.mark.parametrize("q", [6, 8])
@pytest.mark.parametrize("requests", [1, 2])
@torch.inference_mode()
def test_owned_gate_uses_all_four_k_partitions(requests, q, monkeypatch):
    """Each F_B row selects one column. All four MMA chains must contribute."""
    monkeypatch.setattr("vllm.envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE", True)
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
        lambda: "DS",
    )
    torch.manual_seed(requests + q)
    records = KDARecoverSSMRecords.allocate(
        requests, HEADS, q, D, torch.bfloat16, DEVICE
    )
    attention = _attention(records)
    attention.f_b_proj.weight.copy_(torch.eye(D, device=DEVICE).repeat(HEADS, 1))
    pitch = 4 * DIM + D + HEADS
    projected = torch.randn(requests * q, pitch, device=DEVICE).bfloat16()
    features = projected[:, 4 * DIM : 4 * DIM + D]
    features.copy_(torch.arange(1, D + 1, device=DEVICE))
    slots = torch.arange(1, requests + 1, device=DEVICE, dtype=torch.int32)[:, None]
    state = torch.zeros(requests + 1, HEADS, D, D, device=DEVICE)
    conv = torch.zeros(requests + 1, 3 * DIM, q + 2, device=DEVICE).bfloat16()
    out = torch.empty(requests * q, DIM, device=DEVICE, dtype=torch.bfloat16)
    kda = PreparedKda(attention, {(requests, q): (pitch, 1)}, True)
    kda.prepare_caches((conv, state)).run(
        projected,
        out,
        caches=(conv, state),
        slots=slots,
        accepted=torch.ones(requests, device=DEVICE, dtype=torch.int32),
        q=q,
    )
    actual = records.key_gate[..., D:]
    expected = features.reshape(requests, 1, q, D).expand_as(actual)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("requests,q", [(3, 6), (3, 8), (4, 6), (4, 8)])
@torch.inference_mode()
def test_tp8_owned_matches_split_b(requests, q, monkeypatch):
    """The new schedule must retain SplitB's recovery records, including padding."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda import prepared

    if torch.cuda.get_device_properties(DEVICE).multi_processor_count != 152:
        pytest.skip("This TP8 schedule requires 152 SMs")

    monkeypatch.setattr("vllm.envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE", True)
    monkeypatch.setattr(
        "vllm.model_executor.layers.mamba.mamba_utils.get_conv_state_layout",
        lambda: "DS",
    )
    torch.manual_seed(41 + requests + q)
    pitch = 4 * DIM + D + HEADS
    projected = torch.randn(requests * q, pitch, device=DEVICE).bfloat16()
    state = torch.randn(requests + 1, HEADS, D, D, device=DEVICE) * 0.03
    conv = torch.randn(requests + 1, 3 * DIM, q + 2, device=DEVICE).bfloat16()
    slots = torch.arange(1, requests + 1, dtype=torch.int32, device=DEVICE)[:, None]
    slots[-1] = 0
    records = KDARecoverSSMRecords.allocate(
        requests, HEADS, q, D, torch.bfloat16, DEVICE
    )
    attention = _attention(records)

    def run(owned):
        records.key_gate.zero_()
        records.correction.zero_()
        cache = (conv.clone(), state.clone())
        out = torch.empty(requests * q, DIM, device=DEVICE, dtype=torch.bfloat16)
        core = PreparedKda(attention, {(requests, q): (pitch, 1)}, True)
        core.prepare_caches(cache).run(
            projected,
            out,
            caches=cache,
            slots=slots,
            accepted=torch.ones(requests, dtype=torch.int32, device=DEVICE),
            q=q,
        )
        assert bool(getattr(core.kernels[requests, q], "fbowned", False)) == owned
        return (out, *cache, records.key_gate.clone(), records.correction.clone())

    prepared.executable.cache_clear()
    try:
        use_owned = (requests, q) != (4, 6)
        actual = run(use_owned)
        # Exercise both implementations even where SplitB is the default.
        alternate = None if use_owned else (1, 8, 3, 8, 0, 1)
        monkeypatch.setattr(prepared, "owned_schedule", lambda *args: alternate)
        prepared.executable.cache_clear()
        expected = run(not use_owned)
        for value, ref in zip(actual, expected):
            torch.testing.assert_close(value, ref, atol=0, rtol=0)
    finally:
        prepared.executable.cache_clear()
