# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bailing V3 KDA: which FLA chunk metadata `_forward` hands to `chunk_kda`.

The GDN metadata builder precomputes `chunk_indices` / `chunk_offsets` on the
CPU from the prefill-only `cu_seqlens`. `_forward` runs `chunk_kda` over every
non-spec row, so it may reuse them only when those are the prefill rows: in a
prefill-only step and in a prefill + speculative-decode step (the spec rows are
gathered out). In a mixed prefill + regular-decode step the decode rows sit in
`non_spec_query_start_loc` next to the prefills, so the precomputed tensors do
not match and both must be passed as None (chunk_kda derives them itself).

The layer runs on the CPU: the conv and recurrent kernels are replaced by
shape-preserving stand-ins and `chunk_kda` by a recorder, so the test checks
the arguments of the real call site in `_forward`.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models import bailing_moe_v3
from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3KimiDeltaAttention
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

H, D, W = 2, 8, 4  # local heads, head dim, conv width
PREFIX = "model.layers.0.self_attn"


def _layer() -> BailingMoeV3KimiDeltaAttention:
    layer = object.__new__(BailingMoeV3KimiDeltaAttention)
    torch.nn.Module.__init__(layer)
    num_slots = 8
    conv_state = torch.zeros(num_slots, 3 * H * D, W - 1)
    recurrent_state = torch.zeros(num_slots, H, D, D)
    layer.__dict__.update(
        prefix=PREFIX,
        head_dim=D,
        safe_gate=False,
        lower_bound=None,
        kv_cache=(conv_state, recurrent_state),
        _triton_checkpoint_spec=None,
    )
    for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
        layer.__dict__[name] = SimpleNamespace(
            weight=torch.zeros(H * D, 1, W), bias=None
        )
    return layer


def _metadata(kind: str) -> GDNAttentionMetadata:
    """Builder-shaped metadata for one step; chunk_indices/offsets are always set."""
    chunk_indices = torch.tensor([[0, 0], [1, 0], [1, 1]], dtype=torch.int32)
    chunk_offsets = torch.tensor([0, 1, 3], dtype=torch.int32)
    common = dict(chunk_indices=chunk_indices, chunk_offsets=chunk_offsets)
    if kind == "prefill_only":
        # two prompts of 5 and 70 tokens
        return GDNAttentionMetadata(
            num_prefills=2,
            num_prefill_tokens=75,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=75,
            has_initial_state=torch.tensor([False, True]),
            non_spec_query_start_loc=torch.tensor([0, 5, 75], dtype=torch.int32),
            non_spec_state_indices_tensor=torch.tensor([1, 2], dtype=torch.int32),
            **common,
        )
    if kind == "prefill_spec":
        # one speculative decode row (1 + 1 draft token) and a 70-token prompt
        spec_masks = torch.tensor([True, False])
        return GDNAttentionMetadata(
            num_prefills=1,
            num_prefill_tokens=70,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=1,
            num_spec_decode_tokens=2,
            num_actual_tokens=72,
            has_initial_state=torch.tensor([True]),
            spec_query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            non_spec_query_start_loc=torch.tensor([0, 70], dtype=torch.int32),
            spec_state_indices_tensor=torch.tensor([[3, 4]], dtype=torch.int32),
            non_spec_state_indices_tensor=torch.tensor([2], dtype=torch.int32),
            spec_sequence_masks=spec_masks,
            spec_sequence_masks_cpu=spec_masks,
            spec_token_indx=torch.arange(2),
            non_spec_token_indx=torch.arange(2, 72),
            num_accepted_tokens=torch.tensor([2], dtype=torch.int32),
            **common,
        )
    assert kind == "prefill_decode"
    # one regular decode row followed by a 70-token prompt, no spec decode
    return GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=70,
        num_decodes=1,
        num_decode_tokens=1,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=71,
        has_initial_state=torch.tensor([True, False]),
        non_spec_query_start_loc=torch.tensor([0, 1, 71], dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor([1, 2], dtype=torch.int32),
        **common,
    )


@pytest.mark.parametrize(
    "kind, reuses_builder_metadata",
    [("prefill_only", True), ("prefill_spec", True), ("prefill_decode", False)],
)
def test_kda_chunk_metadata_passed_to_chunk_kda(
    monkeypatch, kind, reuses_builder_metadata
):
    md = _metadata(kind)
    calls = []

    def fake_chunk_kda(q, k, v, g, beta, initial_state, **kw):
        calls.append(kw)
        return torch.zeros_like(v), torch.zeros_like(initial_state)

    def passthrough_conv_fn(x, *args, **kwargs):  # x: (dim, tokens)
        return x

    def passthrough_conv_update(x, *args, **kwargs):  # x: (tokens, dim)
        return x

    def fake_recurrent(q, **kwargs):
        return torch.zeros_like(q), None

    monkeypatch.setattr(
        bailing_moe_v3,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={PREFIX: md}),
    )
    monkeypatch.setattr(bailing_moe_v3, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(bailing_moe_v3, "causal_conv1d_fn", passthrough_conv_fn)
    monkeypatch.setattr(bailing_moe_v3, "causal_conv1d_update", passthrough_conv_update)
    monkeypatch.setattr(bailing_moe_v3, "fused_recurrent_kda_fwd", fake_recurrent)
    monkeypatch.setattr(bailing_moe_v3, "fused_recurrent_kda", fake_recurrent)
    monkeypatch.setattr(
        bailing_moe_v3, "get_triton_kda_checkpoint_buffer", lambda *a: (None, None)
    )
    monkeypatch.setattr(bailing_moe_v3, "chunk_kda", fake_chunk_kda)

    T = md.num_actual_tokens
    layer = _layer()
    core_attn_out = torch.zeros(1, T, H, D)
    layer._forward(
        torch.randn(T, H * D),
        torch.randn(T, H * D),
        torch.randn(T, H * D),
        torch.randn(1, T, H, D),
        torch.rand(1, T, H),
        core_attn_out,
    )

    assert len(calls) == 1
    kw = calls[0]
    # chunk_kda always runs over every non-spec row
    assert kw["cu_seqlens"] is md.non_spec_query_start_loc
    if reuses_builder_metadata:
        assert kw["chunk_indices"] is md.chunk_indices
        assert kw["chunk_offsets"] is md.chunk_offsets
    else:
        assert kw["chunk_indices"] is None
        assert kw["chunk_offsets"] is None
