# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for FlashInfer one-sided sentinel/Lamport topk_weights guard."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_nvlink_one_sided as pf_mod,
)


def _make_adapter(
    monkeypatch: pytest.MonkeyPatch,
    fake_comm: object,
) -> pf_mod.FlashInferNVLinkOneSidedPrepareAndFinalize:
    fake_mgr = SimpleNamespace(
        initialize=lambda **kw: None,
        get_communication=lambda: fake_comm,
    )
    monkeypatch.setattr(pf_mod, "FlashInferNVLinkOneSidedManager", type(fake_mgr))
    monkeypatch.setattr(
        pf_mod,
        "get_ep_group",
        lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(all2all_manager=fake_mgr)
        ),
    )
    return pf_mod.FlashInferNVLinkOneSidedPrepareAndFinalize(
        max_num_tokens=512,
        top_k=8,
        num_experts=256,
        hidden_size=128,
    )


def test_fast_transport_max_tokens_resolution() -> None:
    # FlashInfer sentinel API (takes precedence when present).
    assert (
        pf_mod._fast_transport_max_tokens(SimpleNamespace(sentinel_max_tokens=256))
        == 256
    )
    # FlashInfer 0.7.2/0.7.3 Lamport API.
    assert (
        pf_mod._fast_transport_max_tokens(
            SimpleNamespace(lamport_enabled=True, lamport_max_tokens=159)
        )
        == 159
    )
    assert (
        pf_mod._fast_transport_max_tokens(
            SimpleNamespace(lamport_enabled=False, lamport_max_tokens=159)
        )
        == 0
    )
    # Older FlashInfer without sentinel/Lamport attributes.
    assert pf_mod._fast_transport_max_tokens(SimpleNamespace()) == 0


@pytest.mark.parametrize(
    "comm_attrs,num_tokens,in_dtype,expected_dtype",
    [
        # Sentinel eligible: bfloat16/float16 upcast to float32.
        ({"sentinel_max_tokens": 256}, 16, torch.bfloat16, torch.float32),
        ({"sentinel_max_tokens": 256}, 256, torch.float16, torch.float32),
        # Lamport eligible: bfloat16 upcast to float32.
        (
            {"lamport_enabled": True, "lamport_max_tokens": 159},
            32,
            torch.bfloat16,
            torch.float32,
        ),
        # Already float32: zero-copy pass-through.
        ({"sentinel_max_tokens": 256}, 16, torch.float32, torch.float32),
        # Above fast-transport limit (fence path): keep original dtype.
        ({"sentinel_max_tokens": 256}, 300, torch.bfloat16, torch.bfloat16),
        (
            {"lamport_enabled": True, "lamport_max_tokens": 159},
            200,
            torch.bfloat16,
            torch.bfloat16,
        ),
        # Fence-only communicator: keep original dtype.
        ({"sentinel_max_tokens": 0}, 16, torch.bfloat16, torch.bfloat16),
        (
            {"lamport_enabled": False, "lamport_max_tokens": 0},
            16,
            torch.bfloat16,
            torch.bfloat16,
        ),
    ],
)
def test_prepare_upcasts_narrow_topk_weights_for_sentinel_lamport(
    monkeypatch: pytest.MonkeyPatch,
    comm_attrs: dict[str, object],
    num_tokens: int,
    in_dtype: torch.dtype,
    expected_dtype: torch.dtype,
) -> None:
    seen: dict[str, torch.Tensor] = {}

    class _FakeComm:
        def __init__(self) -> None:
            for k, v in comm_attrs.items():
                setattr(self, k, v)

        def dispatch(
            self,
            hidden_states: torch.Tensor,
            topk_ids: torch.Tensor,
            topk_weights: torch.Tensor,
            hidden_states_scale: torch.Tensor | None = None,
            runtime_max_tokens_per_rank: int | None = None,
        ) -> SimpleNamespace:
            seen["topk_weights"] = topk_weights
            return SimpleNamespace(
                hidden_states=hidden_states,
                hidden_states_scale=hidden_states_scale,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
            )

    adapter = _make_adapter(monkeypatch, _FakeComm())
    monkeypatch.setattr(pf_mod, "get_local_sizes", lambda: [num_tokens, num_tokens])

    a1 = torch.randn((num_tokens, 128), dtype=torch.bfloat16)
    topk_ids = torch.randint(0, 256, (num_tokens, 8), dtype=torch.int32)
    topk_weights = torch.randn((num_tokens, 8), dtype=in_dtype)
    quant_cfg = SimpleNamespace(
        quant_dtype=None,
        is_scale_swizzled=False,
        a1_gscale=None,
        per_act_token_quant=False,
        block_shape=None,
        mx_alignment=0,
    )

    _, _, _, _, out_weights = adapter.prepare(
        a1,
        topk_weights,
        topk_ids,
        num_experts=256,
        expert_map=None,
        apply_router_weight_on_input=False,
        quant_config=quant_cfg,
        defer_input_quant=True,
    )

    assert seen["topk_weights"].dtype == expected_dtype
    assert out_weights.dtype == expected_dtype
    if in_dtype == expected_dtype:
        assert seen["topk_weights"].data_ptr() == topk_weights.data_ptr()
    else:
        torch.testing.assert_close(seen["topk_weights"], topk_weights.to(torch.float32))
