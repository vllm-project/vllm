# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GPU-computed linear text-only M-RoPE positions in Model Runner V2."""

import pytest
import torch
import torch.nn as nn
from transformers import Qwen2VLConfig

from tests.config_utils import create_test_model_config
from vllm.model_executor.models.interfaces import SupportsMRoPE
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.mm.rope import RopeState, get_rope_state

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)

NUM_DIMS = 3
IMAGE = MultiModalFeatureSpec(
    data=None,
    modality="image",
    identifier="image",
    mm_position=PlaceholderRange(offset=0, length=1),
)


class _LinearTextMRoPEModel(nn.Module, SupportsMRoPE):
    """Sequential positions for text-only inputs; distinct channels for media."""

    supports_linear_text_mrope = True
    MM_DELTA = -7

    def __init__(self) -> None:
        super().__init__()
        self.num_calls = 0

    def get_mrope_input_positions(
        self, input_tokens: list[int], mm_features: list[MultiModalFeatureSpec]
    ) -> tuple[torch.Tensor, int]:
        self.num_calls += 1
        positions = torch.arange(len(input_tokens))
        if not mm_features:
            return positions.unsqueeze(0).expand(NUM_DIMS, -1), 0
        return (
            torch.stack([positions // (d + 1) for d in range(NUM_DIMS)]),
            self.MM_DELTA,
        )


class _NonLinearMRoPEModel(_LinearTextMRoPEModel):
    supports_linear_text_mrope = False


def _rope_state(**kwargs) -> RopeState:
    return RopeState(
        num_dims=NUM_DIMS,
        max_num_reqs=4,
        max_num_tokens=4096,
        max_model_len=4096,
        device=torch.device(current_platform.device_type),
        **kwargs,
    )


def test_linear_text_only_skips_prefill_positions_and_rejects_mm():
    model = _LinearTextMRoPEModel()
    state = _rope_state(linear_text_only=True)
    assert state.prefill_positions is None
    assert state.linear_text is None

    state.init_prefill_positions(0, model, [1, 2, 3, 4], mm_features=[])
    state.apply_staged_writes()
    assert model.num_calls == 0
    assert state.get_prefill_delta(0) == 0

    expected = torch.arange(4, dtype=torch.int32).expand(NUM_DIMS, -1)
    torch.testing.assert_close(state.read_prefill_positions(0, 4).cpu(), expected)

    with pytest.raises(RuntimeError, match="multimodal"):
        state.init_prefill_positions(0, model, [1, 2, 3], mm_features=[IMAGE])


def test_slot_reuse_and_evs_update_in_mixed_mode():
    model = _LinearTextMRoPEModel()
    state = _rope_state(supports_linear_text=True)
    assert state.prefill_positions is not None
    assert state.linear_text is not None

    # Multimodal request -> text-only request on the same slot.
    state.init_prefill_positions(0, model, [1, 2, 3], mm_features=[IMAGE])
    assert model.num_calls == 1
    assert state.linear_text.np[0] == 0
    assert state.get_prefill_delta(0) == _LinearTextMRoPEModel.MM_DELTA

    state.init_prefill_positions(0, model, [1, 2, 3, 4], mm_features=[])
    assert model.num_calls == 1
    assert state.linear_text.np[0] == 1
    assert state.get_prefill_delta(0) == 0
    state.apply_staged_writes()

    # Overwriting via EVS clears linear_text; apply_staged_writes publishes
    # both the cleared flag and the updated delta to the GPU kernel.
    recomputed = torch.stack(
        [
            torch.arange(10 * (d + 1), 10 * (d + 1) + 4, dtype=torch.int32)
            for d in range(NUM_DIMS)
        ]
    ).to(state.device)
    state.update_prefill_positions(0, recomputed, delta=-3)
    state.apply_staged_writes()
    assert state.linear_text.np[0] == 0
    assert state.get_prefill_delta(0) == -3
    torch.testing.assert_close(state.read_prefill_positions(0, 4), recomputed)

    device = state.device
    idx_mapping = torch.tensor([0], dtype=torch.int64, device=device)
    prefill_lens = torch.tensor([4, 0, 0, 0], dtype=torch.int32, device=device)
    # Prefill step must read the recomputed staged positions, not linear.
    state.prepare_positions(
        idx_mapping,
        torch.tensor([0, 4], dtype=torch.int32, device=device),
        prefill_lens,
        torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device),
    )
    torch.testing.assert_close(
        state.get_positions(4), recomputed.to(torch.int64), rtol=0, atol=0
    )
    # Decode step must apply the updated delta (-3).
    state.prepare_positions(
        idx_mapping,
        torch.tensor([0, 2], dtype=torch.int32, device=device),
        prefill_lens,
        torch.tensor([4, 5], dtype=torch.int64, device=device),
    )
    expected_decode = torch.tensor(
        [[1, 2]] * NUM_DIMS, dtype=torch.int64, device=device
    )
    torch.testing.assert_close(state.get_positions(2), expected_decode, rtol=0, atol=0)


def _run_batch_steps(
    state: RopeState,
    model: _LinearTextMRoPEModel,
    prompt_lens: list[int],
    has_mm: list[bool],
    position_deltas: list[int | None],
) -> list[torch.Tensor]:
    """Run chunked prefill (>BLOCK_SIZE), prefill tail, PCP-like non-contiguous
    and empty rows, and multi-token decode steps."""
    device = state.device
    for req_idx, (length, mm, delta) in enumerate(
        zip(prompt_lens, has_mm, position_deltas)
    ):
        state.init_prefill_positions(
            req_idx,
            model,
            [7] * length,
            [IMAGE] if mm else [],
            position_delta=delta,
        )
    state.apply_staged_writes()

    num_reqs = len(prompt_lens)
    order = list(reversed(range(num_reqs)))
    idx_mapping = torch.tensor(order, dtype=torch.int64, device=device)
    prefill_lens = torch.zeros(state.max_num_reqs, dtype=torch.int32, device=device)
    prefill_lens[:num_reqs] = torch.tensor(prompt_lens, dtype=torch.int32)

    outs: list[torch.Tensor] = []
    for step, (frac, max_query_len) in enumerate(
        [(0.0, 1200), (0.95, 200), (1.0, 4), (1.0, 4)]
    ):
        input_pos_list: list[int] = []
        query_lens: list[int] = []
        for req_idx in order:
            length = prompt_lens[req_idx]
            start = min(int(length * frac), length) + (step if frac >= 1.0 else 0)
            qlen = (
                max_query_len if start >= length else min(max_query_len, length - start)
            )
            query_lens.append(qlen)
            input_pos_list.extend(range(start, start + qlen))

        query_start_loc = torch.tensor(
            [0] + query_lens, dtype=torch.int32, device=device
        ).cumsum(0, dtype=torch.int32)
        input_positions = torch.tensor(input_pos_list, dtype=torch.int64, device=device)
        state.prepare_positions(
            idx_mapping, query_start_loc, prefill_lens, input_positions
        )
        outs.append(state.get_positions(len(input_pos_list)).clone())

    # PCP-like step: empty row, duplicate req_idx, and non-contiguous positions
    # mixing prefill (slot 1 and slot 2) and decode (slot 3).
    pcp_idx = torch.tensor([0, 2, 1, 2, 3], dtype=torch.int64, device=device)
    pcp_qsl = torch.tensor([0, 0, 2, 4, 6, 8], dtype=torch.int32, device=device)
    pcp_pos = torch.tensor(
        [0, 5, 10, 50, 7, 11, prompt_lens[3], prompt_lens[3] + 2],
        dtype=torch.int64,
        device=device,
    )
    state.prepare_positions(pcp_idx, pcp_qsl, prefill_lens, pcp_pos)
    outs.append(state.get_positions(len(pcp_pos)).clone())
    return outs


@pytest.mark.parametrize("linear_text_only", [True, False])
def test_linear_positions_match_staged_including_pd_deltas(linear_text_only: bool):
    prompt_lens = [100, 1500, 12, 777]
    has_mm = [not linear_text_only and i == 1 for i in range(len(prompt_lens))]
    # Cover zero, negative (clamped at 0 in early prefill), and positive PD deltas.
    position_deltas: list[int | None] = [
        None,
        None if has_mm[1] else -500,
        -20,
        17,
    ]

    ref_model = _LinearTextMRoPEModel()
    staged = _run_batch_steps(
        _rope_state(), ref_model, prompt_lens, has_mm, position_deltas
    )

    opt_model = _LinearTextMRoPEModel()
    opt_state = _rope_state(
        linear_text_only=linear_text_only,
        supports_linear_text=not linear_text_only,
    )
    computed = _run_batch_steps(
        opt_state, opt_model, prompt_lens, has_mm, position_deltas
    )

    assert opt_model.num_calls == sum(has_mm)
    for req_idx in range(len(prompt_lens)):
        torch.testing.assert_close(
            opt_state.read_prefill_positions(req_idx, prompt_lens[req_idx]).cpu(),
            _rope_state_read_ref(
                ref_model,
                prompt_lens[req_idx],
                has_mm[req_idx],
                position_deltas[req_idx],
            ),
            rtol=0,
            atol=0,
        )
    for ref, out in zip(staged, computed):
        torch.testing.assert_close(out, ref, rtol=0, atol=0)


def _rope_state_read_ref(
    model: _LinearTextMRoPEModel,
    length: int,
    mm: bool,
    delta: int | None,
) -> torch.Tensor:
    pos, _ = model.get_mrope_input_positions([7] * length, [IMAGE] if mm else [])
    if delta is not None and not mm:
        pos = (pos + delta).clamp(min=0)
    return pos.to(torch.int32)


def test_get_rope_state_selects_linear_mode():
    hf_config = Qwen2VLConfig(
        architectures=["Qwen2VLForConditionalGeneration"],
        text_config={
            "hidden_size": 896,
            "num_attention_heads": 7,
            "num_key_value_heads": 1,
            "num_hidden_layers": 1,
            "intermediate_size": 128,
            "rope_parameters": {"rope_type": "default", "mrope_section": [16, 24, 24]},
        },
    )
    device = torch.device(current_platform.device_type)
    linear_model = _LinearTextMRoPEModel()
    non_linear_model = _NonLinearMRoPEModel()

    mm_cfg = create_test_model_config(hf_config, max_model_len=32)
    mm_state = get_rope_state(mm_cfg, linear_model, 2, 32, 32, device)
    assert mm_state is not None
    assert not mm_state.linear_text_only
    assert mm_state.prefill_positions is not None
    assert mm_state.linear_text is not None

    lm_cfg = create_test_model_config(
        hf_config, max_model_len=32, language_model_only=True
    )
    lm_state = get_rope_state(lm_cfg, linear_model, 2, 32, 32, device)
    assert lm_state is not None
    assert lm_state.linear_text_only
    assert lm_state.prefill_positions is None
    assert lm_state.linear_text is None

    # enable_mm_embeds keeps multimodal ingress enabled even with language_model_only.
    embeds_cfg = create_test_model_config(
        hf_config, max_model_len=32, language_model_only=True, enable_mm_embeds=True
    )
    embeds_state = get_rope_state(embeds_cfg, linear_model, 2, 32, 32, device)
    assert embeds_state is not None
    assert not embeds_state.linear_text_only
    assert embeds_state.prefill_positions is not None
    assert embeds_state.linear_text is not None

    # Non-opted-in models always keep the staged path.
    non_linear_state = get_rope_state(lm_cfg, non_linear_model, 2, 32, 32, device)
    assert non_linear_state is not None
    assert not non_linear_state.linear_text_only
    assert non_linear_state.prefill_positions is not None
    assert non_linear_state.linear_text is None
