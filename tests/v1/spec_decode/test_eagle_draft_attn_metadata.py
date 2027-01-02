# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the EAGLE speculator's draft attention metadata builder.

These tests guard the regression where `_build_uniform_attn_metadata` did
not populate `seq_lens_cpu_upper_bound` on the per-step
`CommonAttentionMetadata`. Several downstream attention backends and
helpers (`split_decodes_prefills_and_extends`, the MLA indexer,
flex-attention, cross-attention) assert this field is non-None, so
omitting it caused crashes at the start of draft decode for certain
backends (e.g. `ROCM_AITER_FA` with eagle/eagle3 spec decode):

    AssertionError: assert common_attn_metadata.seq_lens_cpu_upper_bound is not None
"""

from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode import speculator as base_speculator
from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator


def _make_fake_speculator(
    *,
    max_num_reqs: int = 8,
    max_num_tokens: int = 16,
    max_model_len: int = 1024,
    draft_max_seq_len: int = 1024,
) -> SimpleNamespace:
    """Build a fake EagleSpeculator with just the attributes used by
    `_build_uniform_attn_metadata`. We deliberately avoid constructing a
    real `EagleSpeculator` because that requires a full `VllmConfig`
    and a draft model.
    """
    fake_input_buffers = SimpleNamespace(
        positions=torch.arange(max_num_tokens, dtype=torch.int64),
        query_start_loc=torch.zeros(max_num_reqs + 1, dtype=torch.int32),
        seq_lens=torch.zeros(max_num_reqs, dtype=torch.int32),
        dcp_local_seq_lens=torch.zeros(max_num_reqs, dtype=torch.int32),
    )
    fake_block_tables = SimpleNamespace(
        input_block_tables=[torch.zeros(max_num_reqs, 4, dtype=torch.int32)],
        slot_mappings=torch.zeros(1, max_num_tokens, dtype=torch.int64),
        cp_size=1,
        cp_rank=0,
        cp_interleave=1,
    )
    fake = SimpleNamespace(
        arange_np=np.arange(max_num_reqs + 1, dtype=np.int32),
        draft_is_prefilling=torch.zeros(max_num_reqs, dtype=torch.bool),
        block_tables=fake_block_tables,
        dcp_size=1,
        input_buffers=fake_input_buffers,
        attn_groups=[],
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
        max_model_len=max_model_len,
        draft_max_seq_len=draft_max_seq_len,
    )
    # The uniform wrapper delegates through self; bind the real implementation.
    fake._build_attn_metadata = MethodType(EagleSpeculator._build_attn_metadata, fake)
    return fake


def _run_build(
    fake,
    *,
    num_reqs,
    num_reqs_padded,
    base,
    step,
    num_query_per_req=1,
    cg_mode=CUDAGraphMode.FULL,
):
    captured: dict[str, object] = {}

    def fake_build_attn_metadata(**kwargs):
        captured.update(kwargs)
        return {}

    # Request padding only occurs under FULL graphs, where the captured batch
    # is a uniform decode of num_reqs_padded * num_query_per_req tokens.
    batch_desc = BatchExecutionDescriptor(
        cg_mode=cg_mode,
        num_tokens=num_reqs_padded * num_query_per_req,
        num_reqs=num_reqs_padded,
        uniform_token_count=num_query_per_req,
    )

    with patch.object(base_speculator, "build_attn_metadata", fake_build_attn_metadata):
        EagleSpeculator._build_uniform_attn_metadata(
            fake,
            batch_desc=batch_desc,
            num_reqs=num_reqs,
            num_query_per_req=num_query_per_req,
            seq_lens_cpu_upper_bound=base,
            step=step,
        )
    return captured


def test_build_draft_attn_metadata_sets_seq_lens_cpu_upper_bound():
    """The fix: every per-step `CommonAttentionMetadata` carries a non-None
    `seq_lens_cpu_upper_bound` derived from the target-side upper bound plus
    the current draft-step offset. Padded entries are zeroed (matching the
    main model runner's convention)."""
    fake = _make_fake_speculator()
    base = torch.tensor([100, 200, 300, 0], dtype=torch.int32)

    captured = _run_build(fake, num_reqs=3, num_reqs_padded=4, base=base, step=2)

    assert torch.equal(captured["positions"], fake.input_buffers.positions[:4])
    bound = captured["seq_lens_cpu_upper_bound"]
    assert isinstance(bound, torch.Tensor), (
        "seq_lens_cpu_upper_bound must be a tensor, not None"
    )
    assert bound.shape == (4,), (
        f"expected shape (num_reqs_padded=4,), got {bound.shape}"
    )
    assert bound.device.type == "cpu"
    assert bound.dtype == torch.int32
    # base[:num_reqs] + step, padded tail zeroed.
    assert torch.equal(bound, torch.tensor([102, 202, 302, 0], dtype=torch.int32))


def test_build_draft_attn_metadata_zeroes_padded_upper_bound_tail():
    """The padded tail of the upper-bound tensor is zeroed, so it stays a
    valid tensor of length `num_reqs_padded` regardless of padding."""
    fake = _make_fake_speculator()
    base = torch.zeros(2, dtype=torch.int32)

    captured = _run_build(fake, num_reqs=1, num_reqs_padded=2, base=base, step=1)

    bound = captured["seq_lens_cpu_upper_bound"]
    assert isinstance(bound, torch.Tensor)
    assert bound.shape == (2,)
    # base is all zeros, so the real entry is 0 + step and the pad entry is 0.
    assert torch.equal(bound, torch.tensor([1, 0], dtype=torch.int32))


def test_build_draft_attn_metadata_preserves_mixed_full_graph_contract():
    """A token-keyed FULL draft graph uses the same bound and mixed routine
    flag as its capture metadata."""
    fake = _make_fake_speculator()
    batch_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=12,
        num_reqs=4,
    )
    captured: dict[str, object] = {}

    def fake_build_attn_metadata(**kwargs):
        captured.update(kwargs)
        return {}

    with patch.object(base_speculator, "build_attn_metadata", fake_build_attn_metadata):
        EagleSpeculator._build_attn_metadata(
            fake,
            num_reqs=3,
            batch_desc=batch_desc,
            query_start_loc_np=np.array([0, 2, 5, 5], dtype=np.int32),
            seq_lens_cpu_upper_bound=torch.tensor([2, 5, 5, 0]),
            step=0,
        )

    assert captured["num_reqs"] == 4
    assert captured["num_tokens"] == 12
    assert captured["max_query_len"] == 12
    assert captured["is_mixed_full_cudagraph"]


def test_build_draft_attn_metadata_clamps_to_max_model_len():
    """The per-request upper bound (target bound + step) is clamped to the
    model length so it never exceeds the allocated KV range."""
    fake = _make_fake_speculator(max_model_len=1024)
    base = torch.tensor([1023, 500], dtype=torch.int32)

    captured = _run_build(fake, num_reqs=2, num_reqs_padded=2, base=base, step=3)

    bound = captured["seq_lens_cpu_upper_bound"]
    # 1023 + 3 = 1026 -> clamped to 1024; 500 + 3 = 503 unaffected.
    assert torch.equal(bound, torch.tensor([1024, 503], dtype=torch.int32))


@pytest.mark.parametrize("draft_dcp_size", [1, 2])
def test_build_draft_attn_metadata_recomputes_dcp_local_seq_lens(draft_dcp_size):
    fake = _make_fake_speculator()
    fake.dcp_size = draft_dcp_size
    fake.block_tables.cp_size = 2
    fake.block_tables.cp_rank = 1
    fake.block_tables.cp_interleave = 4
    fake.input_buffers.seq_lens[:3] = torch.tensor([5, 9, 16])

    def fake_prepare(out, seq_lens, num_reqs, dcp_size, dcp_rank, cp_interleave):
        assert draft_dcp_size > 1
        assert seq_lens is fake.input_buffers.seq_lens
        assert (num_reqs, dcp_size, dcp_rank, cp_interleave) == (3, 2, 1, 4)
        out[:num_reqs].copy_(torch.tensor([1, 4, 8], dtype=torch.int32))
        out[num_reqs:].zero_()
        return out

    with patch.object(base_speculator, "prepare_dcp_local_seq_lens", fake_prepare):
        captured = _run_build(
            fake,
            num_reqs=3,
            num_reqs_padded=4,
            base=torch.tensor([5, 9, 16]),
            step=0,
        )

    local = captured["dcp_local_seq_lens"]
    if draft_dcp_size == 1:
        assert local is None
        return
    assert isinstance(local, torch.Tensor)
    assert local.data_ptr() == fake.input_buffers.dcp_local_seq_lens.data_ptr()
    assert local.tolist() == [1, 4, 8, 0]


@pytest.mark.parametrize(
    ("cg_mode", "expected"),
    [(CUDAGraphMode.FULL, 1024), (CUDAGraphMode.PIECEWISE, 300)],
)
def test_build_draft_attn_metadata_full_replay_uses_capture_max_seq_len(
    cg_mode, expected
):
    """A FULL replay runs kernels captured with max_model_len; metadata built
    for a shorter max_seq_len can disagree with them (e.g. FA3's non-causal
    window clamp changes its scheduler-metadata layout)."""
    fake = _make_fake_speculator(max_model_len=1024, draft_max_seq_len=300)
    base = torch.tensor([100, 200], dtype=torch.int32)

    captured = _run_build(
        fake, num_reqs=2, num_reqs_padded=2, base=base, step=1, cg_mode=cg_mode
    )

    assert captured["max_seq_len"] == expected
