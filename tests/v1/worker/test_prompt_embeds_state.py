# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Model Runner V2 prompt-embeds overlay (PromptEmbedsState).

The overlay kernel reads each request's GPU-resident prompt embeddings through
a per-request pointer table and writes the rows scheduled this step into
`inputs_embeds`, honoring chunked prefill, draft lookahead, the
prompt/decode boundary (rows past the embeds length untouched), and the
mixed-mode `prompt_is_token_ids` mask (token-id rows keep the base embedding).
"""

import pytest
import torch

pytest.importorskip("triton")

from vllm.platforms import current_platform

if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "An accelerator is required for prompt-embeds overlay tests",
        allow_module_level=True,
    )

from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.prompt_embeds import PromptEmbedsState

HIDDEN = 24
MAX_NUM_REQS = 8
DEVICE = torch.device(current_platform.device_type)


def _new_request(
    req_id: str,
    prompt_embeds: torch.Tensor | None,
    prompt_is_token_ids: list[bool] | None = None,
) -> NewRequestData:
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=None,
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        block_ids=(),
        num_computed_tokens=0,
        lora_request=None,
        prefill_token_ids=[],
        prompt_embeds=prompt_embeds,
        prompt_is_token_ids=prompt_is_token_ids,
    )


def _make_state() -> PromptEmbedsState:
    return PromptEmbedsState(MAX_NUM_REQS, HIDDEN, torch.float32, DEVICE)


def _batch(
    num_scheduled: list[int], idx_mapping: list[int], num_computed: list[int]
) -> InputBatch:
    num_tokens = sum(num_scheduled)
    buffers = InputBuffers(MAX_NUM_REQS, num_tokens, DEVICE)
    batch = InputBatch.make_dummy(len(num_scheduled), num_tokens, buffers)
    query_start_loc = [0]
    for n in num_scheduled:
        query_start_loc.append(query_start_loc[-1] + n)
    batch.num_scheduled_tokens[:] = num_scheduled
    batch.idx_mapping_np[:] = idx_mapping
    batch.idx_mapping.copy_(torch.from_numpy(batch.idx_mapping_np))
    batch.query_start_loc_np[:] = query_start_loc
    batch.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.num_computed_tokens_np[:] = num_computed
    batch.seq_lens_cpu_upper_bound.copy_(
        torch.from_numpy(batch.num_computed_tokens_np + batch.num_scheduled_tokens)
    )
    batch.seq_lens.copy_(batch.seq_lens_cpu_upper_bound)
    return batch


def _apply(
    state: PromptEmbedsState,
    batch: InputBatch,
    *,
    draft_lookahead: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the overlay on a fresh base buffer; return (result, base)."""
    base = torch.full((batch.num_tokens, HIDDEN), -1.0, device=DEVICE)
    inputs_embeds = base.clone()
    state.apply(batch, inputs_embeds, draft_lookahead=draft_lookahead)
    torch.accelerator.synchronize()
    return inputs_embeds, base


def test_overlay_chunked_prefill_and_decode():
    """Rows within the embeds range come from prompt_embeds at the
    num_computed offset; requests without embeds and requests past their
    embeds length (decode) keep the base embedding."""
    state = _make_state()
    embeds_a = torch.randn(6, HIDDEN, dtype=torch.float32)
    embeds_b = torch.randn(5, HIDDEN, dtype=torch.float32)
    state.add_request(0, _new_request("a", embeds_a))
    state.add_request(1, _new_request("b", embeds_b))
    state.add_request(2, _new_request("c", None))
    state.apply_staged_writes()

    # a: chunk [2, 6) of its embeds; b: fully decoded; c: no embeds.
    batch = _batch([4, 1, 3], [0, 1, 2], [2, 7, 1])
    out, base = _apply(state, batch)

    torch.testing.assert_close(out[0:4], embeds_a[2:6].to(DEVICE))
    torch.testing.assert_close(out[4:8], base[4:8])


def test_overlay_clamps_to_embeds_length():
    """A window straddling the end of the prompt embeds writes only the
    in-range rows (e.g. final prefill chunk + sampled token)."""
    state = _make_state()
    embeds = torch.randn(4, HIDDEN, dtype=torch.float32)
    state.add_request(3, _new_request("a", embeds))
    state.apply_staged_writes()

    batch = _batch([3], [3], [2])
    out, base = _apply(state, batch)

    torch.testing.assert_close(out[0:2], embeds[2:4].to(DEVICE))
    torch.testing.assert_close(out[2:3], base[2:3])


def test_overlay_respects_is_token_ids_mask():
    """Mixed mode: positions marked as real token ids keep the base
    embedding; only embed positions are overwritten."""
    state = _make_state()
    embeds = torch.randn(5, HIDDEN, dtype=torch.float32)
    is_token_ids = [True, False, False, True, False]
    state.add_request(0, _new_request("a", embeds, is_token_ids))
    state.apply_staged_writes()

    batch = _batch([5], [0], [0])
    out, base = _apply(state, batch)

    embeds_gpu = embeds.to(DEVICE)
    for pos, is_token in enumerate(is_token_ids):
        expected = base[pos] if is_token else embeds_gpu[pos]
        torch.testing.assert_close(out[pos], expected)


def test_index_reuse_clears_stale_entry():
    """A request added at a previously-used index without embeds must not
    inherit the prior occupant's pointer-table entry."""
    state = _make_state()
    state.add_request(0, _new_request("a", torch.randn(4, HIDDEN, dtype=torch.float32)))
    # A second live embeds request so the kernel actually launches (the
    # overlay is skipped entirely when no request holds embeds).
    other = torch.randn(2, HIDDEN, dtype=torch.float32)
    state.add_request(1, _new_request("other", other))
    state.apply_staged_writes()
    state.remove_request("a")
    state.add_request(0, _new_request("b", None))
    state.apply_staged_writes()

    batch = _batch([2, 2], [0, 1], [0, 0])
    out, base = _apply(state, batch)

    torch.testing.assert_close(out[0:2], base[0:2])
    torch.testing.assert_close(out[2:4], other.to(DEVICE))


def test_draft_overlay_shifts_prompt_rows_in_a_mixed_batch():
    state = _make_state()
    full = torch.arange(3 * HIDDEN, dtype=torch.float32).view(3, HIDDEN)
    chunk = torch.arange(7 * HIDDEN, dtype=torch.float32).view(7, HIDDEN) + 100
    mixed = torch.arange(3 * HIDDEN, dtype=torch.float32).view(3, HIDDEN) + 300
    state.add_request(7, _new_request("full", full))
    state.add_request(3, _new_request("chunk", chunk))
    state.add_request(5, _new_request("mixed", mixed, [False, True, False]))
    state.add_request(2, _new_request("decode", full))
    state.apply_staged_writes()

    batch = _batch([3, 2, 3, 1], [7, 3, 5, 2], [0, 2, 0, 4])
    out, base = _apply(state, batch, draft_lookahead=1)

    # The full prefill ends with a sampled token. The partial chunk ends
    # with an embedding from the next chunk. The mixed mask shifts as well.
    expected = base.clone()
    expected[:2] = full[1:].to(DEVICE)
    expected[3:5] = chunk[3:5].to(DEVICE)
    expected[6] = mixed[2].to(DEVICE)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
