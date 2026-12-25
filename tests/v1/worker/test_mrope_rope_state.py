# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GPU-computed text-only M-RoPE positions in RopeState."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.models.interfaces import SupportsMRoPE
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.mm.rope import RopeState, get_rope_state

IMAGE = object()


class _MRoPEModel(nn.Module, SupportsMRoPE):
    """Minimal M-RoPE model: linear [0..n-1] for text, non-linear for media."""

    MM_DELTA = -5
    supports_linear_text_mrope = True

    def __init__(self, num_dims: int = 3):
        super().__init__()
        self.num_dims = num_dims
        self.num_calls = 0

    def get_mrope_input_positions(self, input_tokens, mm_features):
        self.num_calls += 1
        n = len(input_tokens)
        base = torch.arange(n, dtype=torch.int64)
        if not mm_features:
            return base.unsqueeze(0).expand(self.num_dims, -1).clone(), 0
        # Distinct per-channel positions so any channel mixup is detectable.
        pos = torch.stack([base + 10 * (d + 1) for d in range(self.num_dims)], dim=0)
        return pos, self.MM_DELTA


class _NonLinearMRoPEModel(_MRoPEModel):
    supports_linear_text_mrope = False


def _rope_state(
    *,
    num_dims: int = 3,
    max_num_reqs: int = 8,
    max_num_tokens: int = 4096,
    max_model_len: int = 2048,
    linear_prefill_positions: bool = False,
    text_only_requests: bool = False,
) -> RopeState:
    device = torch.device(current_platform.device_type)
    return RopeState(
        num_dims=num_dims,
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        max_model_len=max_model_len,
        device=device,
        linear_prefill_positions=linear_prefill_positions,
        text_only_requests=text_only_requests,
    )


def test_get_rope_state_dispatch():
    device = torch.device(current_platform.device_type)

    non_mrope_cfg = SimpleNamespace(uses_mrope=False)
    assert get_rope_state(non_mrope_cfg, _MRoPEModel(), 4, 32, 64, device) is None

    # Model without opt-in always uses staged prefill positions.
    cfg_text = SimpleNamespace(
        uses_mrope=True, mrope_num_dims=3, supports_multimodal_inputs=False
    )
    rs_default = get_rope_state(cfg_text, _NonLinearMRoPEModel(), 4, 32, 64, device)
    assert rs_default is not None
    assert not rs_default.linear_prefill_positions
    assert rs_default.prefill_positions is not None
    assert rs_default.text_only is None

    # Opted-in model without multimodal ingress skips allocating prefill_positions.
    rs_linear = get_rope_state(cfg_text, _MRoPEModel(), 4, 32, 64, device)
    assert rs_linear is not None
    assert rs_linear.linear_prefill_positions
    assert rs_linear.prefill_positions is None
    assert rs_linear.text_only is None

    # Opted-in model with multimodal ingress uses per-request text_only flag.
    cfg_mm = SimpleNamespace(
        uses_mrope=True, mrope_num_dims=3, supports_multimodal_inputs=True
    )
    rs_mm = get_rope_state(cfg_mm, _MRoPEModel(), 4, 32, 64, device)
    assert rs_mm is not None
    assert not rs_mm.linear_prefill_positions
    assert rs_mm.prefill_positions is not None
    assert rs_mm.text_only is not None


def test_linear_mode_skips_host_positions_and_guards_mm_access():
    model = _MRoPEModel()
    state = _rope_state(linear_prefill_positions=True)
    assert state.prefill_positions is None

    state.init_prefill_positions(0, model, [1, 2, 3, 4], mm_features=[])
    assert model.num_calls == 0
    assert state.get_prefill_delta(0) == 0

    state.init_prefill_positions(
        1, model, [1, 2, 3, 4], mm_features=[], position_delta=-7
    )
    assert model.num_calls == 0
    assert state.get_prefill_delta(1) == -7

    with pytest.raises(ValueError, match="Multimodal features"):
        state.init_prefill_positions(0, model, [1, 2, 3], mm_features=[IMAGE])

    with pytest.raises(RuntimeError, match="linear mode"):
        state.read_prefill_positions(0, 4)

    with pytest.raises(RuntimeError, match="linear mode"):
        state.update_prefill_positions(0, torch.zeros((3, 4), dtype=torch.int32), 0)


def test_text_only_requests_skip_host_positions_and_handle_slot_reuse():
    model = _MRoPEModel()
    state = _rope_state(text_only_requests=True)
    assert state.text_only is not None

    # Multimodal request first -> staged.
    state.init_prefill_positions(0, model, [1, 2, 3], mm_features=[IMAGE])
    assert model.num_calls == 1
    assert not bool(state.text_only.np[0])
    assert state.get_prefill_delta(0) == _MRoPEModel.MM_DELTA

    # Reused slot with text-only request -> computed on GPU, delta reset to 0.
    state.init_prefill_positions(0, model, [1, 2, 3, 4], mm_features=[])
    assert model.num_calls == 1
    assert bool(state.text_only.np[0])
    assert state.get_prefill_delta(0) == 0

    # Reused slot with P/D transferred negative position_delta -> delta preserved.
    state.init_prefill_positions(
        0, model, [1, 2, 3, 4], mm_features=[], position_delta=-12
    )
    assert model.num_calls == 1
    assert bool(state.text_only.np[0])
    assert state.get_prefill_delta(0) == -12

    # Reused slot back to multimodal -> staged again.
    state.init_prefill_positions(0, model, [1, 2, 3], mm_features=[IMAGE])
    assert model.num_calls == 2
    assert not bool(state.text_only.np[0])
    assert state.get_prefill_delta(0) == _MRoPEModel.MM_DELTA


def _run_schedule(
    state: RopeState,
    model: _MRoPEModel,
    prompt_lens: list[int],
    has_mm: list[bool],
    position_deltas: list[int | None],
) -> list[torch.Tensor]:
    device = state.device
    for req_idx, (plen, is_mm, pdelta) in enumerate(
        zip(prompt_lens, has_mm, position_deltas)
    ):
        state.init_prefill_positions(
            req_idx,
            model,
            list(range(plen)),
            mm_features=[IMAGE] if is_mm else [],
            position_delta=pdelta,
        )
    state.apply_staged_writes()

    prefill_lens = torch.tensor(prompt_lens, dtype=torch.int32, device=device)

    # Exercise: (1) chunked prefill past BLOCK_SIZE=1024, (2) non-contiguous
    # PCP-style prefill fragments, (3) mixed prefill + decode + multi-token
    # speculative decode, and (4) empty row.
    steps = [
        # Step 0: chunked prefill across all requests
        (
            [0, 1, 2, 3],
            [
                list(range(0, 60)),
                list(range(0, 1200)),
                list(range(0, 9)),
                list(range(0, 500)),
            ],
        ),
        # Step 1: remaining prefill + non-contiguous PCP fragments + decode
        (
            [0, 1, 1, 2, 3],
            [
                list(range(60, 100)),
                [1200, 1201, 1205, 1206],
                list(range(1207, 1500)),
                [9, 10, 11],
                list(range(500, 777)),
            ],
        ),
        # Step 2: decode + empty row
        (
            [0, 1, 2, 3],
            [
                [100, 101],
                [],
                [12],
                [777, 778, 779, 780],
            ],
        ),
    ]

    outs: list[torch.Tensor] = []
    for idx_map_list, pos_lists in steps:
        cu = [0]
        flat_pos: list[int] = []
        for pl in pos_lists:
            flat_pos.extend(pl)
            cu.append(len(flat_pos))
        idx_mapping = torch.tensor(idx_map_list, dtype=torch.int32, device=device)
        query_start_loc = torch.tensor(cu, dtype=torch.int32, device=device)
        input_positions = torch.tensor(flat_pos, dtype=torch.int64, device=device)
        state.prepare_positions(
            idx_mapping, query_start_loc, prefill_lens, input_positions
        )
        outs.append(state.get_positions(len(flat_pos)).clone())
    return outs


@pytest.mark.parametrize("linear", [True, False])
@pytest.mark.parametrize("use_pd_deltas", [False, True])
def test_computed_positions_match_staged_positions(linear, use_pd_deltas):
    """GPU-computed text-only M-RoPE matches host-staged positions bit-for-bit,
    including chunked prefill, PCP fragments, decode, and P/D position deltas."""
    prompt_lens = [100, 1500, 9, 777]
    has_mm = [not linear and i % 2 == 1 for i in range(len(prompt_lens))]
    if use_pd_deltas:
        # Include both negative (clamped at 0 for early prefill indices) and
        # positive transferred P/D deltas on text-only requests.
        position_deltas: list[int | None] = [-25, None, 13, -100 if linear else None]
    else:
        position_deltas = [None] * len(prompt_lens)

    ref_outs = _run_schedule(
        _rope_state(), _MRoPEModel(), prompt_lens, has_mm, position_deltas
    )
    model = _MRoPEModel()
    fast_outs = _run_schedule(
        _rope_state(linear_prefill_positions=linear, text_only_requests=not linear),
        model,
        prompt_lens,
        has_mm,
        position_deltas,
    )
    assert model.num_calls == sum(has_mm)
    for ref, out in zip(ref_outs, fast_outs):
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
