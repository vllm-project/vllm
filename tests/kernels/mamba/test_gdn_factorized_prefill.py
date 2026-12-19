# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Indexed GDN prefill against the FlashInfer serving path."""

import pytest
import torch

cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((8, 9), (12, 0)),
    reason="Requires SM89 or SM120",
)


@pytest.fixture
def gdn(monkeypatch):
    pytest.importorskip("triton")
    from vllm.model_executor.layers.mamba.gdn import gdn_factorized_prefill

    monkeypatch.setattr(gdn_factorized_prefill, "_BUFFERS", {})
    return gdn_factorized_prefill


@pytest.mark.parametrize("sm", [(8, 0), (8, 9), (9, 0), (12, 0), (12, 1)])
@pytest.mark.parametrize("hk,hv", [(8, 16), (16, 32), (16, 48), (8, 32)])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_dispatch(gdn, sm, hk, hv, checkpoint):
    for length in (1088, 2048, 3000, 4096, 8192, 16384, 16385):
        supported = (
            (hk, hv) in ((8, 16), (16, 32))
            and 2048 <= length <= 16384
            and (sm == (12, 0) or (sm == (8, 9) and not checkpoint))
        )
        assert gdn._is_supported(sm, hk, hv, length, 1, checkpoint) == supported
        assert not gdn._is_supported(sm, hk, hv, length, 2, checkpoint)


def _inputs(hk=8, hv=16, length=4096, norm=False):
    torch.manual_seed(42)
    with torch.device("cuda"):
        q, k = (torch.randn(1, length, hk, 128) for _ in range(2))
        if not norm:
            q, k = (torch.nn.functional.normalize(x, dim=-1) for x in (q, k))
        v = torch.randn(1, length, hv, 128, dtype=torch.bfloat16)
        g = torch.exp(-0.03 * torch.rand(1, length, hv))
        state = torch.randn(2, hv, 128, 128) * 0.03
        if hv != 48:
            state = state.bfloat16()
        state[1].fill_(torch.nan)
        return {
            "q": q.bfloat16(),
            "k": k.bfloat16(),
            "v": v,
            "g": g,
            "beta": torch.rand_like(g),
            "initial_state": state,
            "cu_seqlens": torch.tensor([0, length], dtype=torch.int32),
            "state_indices": torch.tensor([0], dtype=torch.int32),
            "output_state_indices": torch.tensor([1], dtype=torch.int32),
            "output": torch.full_like(v[0], torch.nan),
            "use_qk_l2norm_in_kernel": norm,
        }


def _check(actual, expected):
    actual, expected = actual.float().flatten(), expected.float().flatten()
    delta = actual - expected
    assert delta.abs().max() <= 0.125
    assert delta.norm() <= 0.04 * expected.norm()
    assert torch.nn.functional.cosine_similarity(actual, expected, dim=0) >= 0.999


@cuda
@pytest.mark.parametrize("hk,hv", [(8, 16), (16, 32), (16, 48)])
@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("norm", [False, True])
def test_flashinfer(gdn, monkeypatch, hk, hv, checkpoint, norm):
    pytest.importorskip("flashinfer.gdn_prefill")
    from vllm import envs
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        fi_chunk_gated_delta_rule,
    )

    args = _inputs(hk, hv, norm=norm)
    if checkpoint:
        args.update(
            state_checkpoints=torch.full_like(args["initial_state"][:1], torch.nan),
            checkpoint_cu_starts=torch.tensor([0, 2], device="cuda"),
            checkpoint_state_indices=torch.tensor([0, -1], device="cuda"),
            checkpoint_every_n_tokens=2048,
        )
    tensors = ["output", "initial_state"]
    if checkpoint:
        tensors.append("state_checkpoints")
    reference = args | {name: args[name].clone() for name in tensors}
    prefill = gdn.gdn_factorized_prefill
    routed = []

    def track(*args, **kwargs):
        result = prefill(*args, **kwargs)
        routed.append(result is not None)
        return result

    monkeypatch.setattr(gdn, "gdn_factorized_prefill", track)
    monkeypatch.setattr(envs, "VLLM_GDN_FACTORIZED_PREFILL", False)
    fi_chunk_gated_delta_rule(**reference, output_final_state=True, use_cp=False)
    assert not routed
    monkeypatch.setattr(envs, "VLLM_GDN_FACTORIZED_PREFILL", True)
    fi_chunk_gated_delta_rule(**args, output_final_state=True, use_cp=False)
    sm89 = torch.cuda.get_device_capability() == (8, 9)
    assert routed == [hv <= 32 and not (sm89 and checkpoint)]
    assert torch.equal(args["initial_state"][0], reference["initial_state"][0])
    _check(args["initial_state"][1], reference["initial_state"][1])
    _check(args["output"], reference["output"])
    if checkpoint:
        _check(args["state_checkpoints"], reference["state_checkpoints"])


@cuda
def test_workspace_and_capture(gdn):
    args = _inputs()
    assert gdn.gdn_factorized_prefill(**args) is not None
    mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        before = torch.accelerator.memory_stats()["allocation.all.allocated"]
        result = gdn.gdn_factorized_prefill(**args)
        assert torch.accelerator.memory_stats()["allocation.all.allocated"] == before
    finally:
        torch.cuda.set_sync_debug_mode(mode)
    assert result is not None and result[0].data_ptr() == args["output"].data_ptr()
    marker = torch.zeros(1, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        marker.add_(1)
        assert gdn.gdn_factorized_prefill(**args) is None
    graph.replay()
    assert marker.item() == 1


@cuda
def test_repeated_keys_and_singleton_tail(gdn):
    args = _inputs(length=2113)
    key = args["k"]
    key.zero_()
    key[..., 0] = 1
    args["q"] = key
    args["g"].fill_(0.999)
    args["g"][:, -1] = 0
    args["beta"].fill_(1.8)
    args["state_indices"] = torch.tensor([-1], device="cuda", dtype=torch.int32)
    assert gdn.gdn_factorized_prefill(**args) is not None
    assert args["output"].isfinite().all()
    final = args["initial_state"][1]
    assert final.isfinite().all()
    expected = args["v"][0, -1].float() * 1.8
    torch.testing.assert_close(final[..., 0].float(), expected, atol=0.04, rtol=0.01)
    _check(args["output"][-1], expected * 128**-0.5)
