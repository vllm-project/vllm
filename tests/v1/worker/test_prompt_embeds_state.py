# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Model Runner V2 prompt-embeds overlay (PromptEmbedsState).

The overlay kernel reads each request's prompt embeddings through a per-request
pointer table and writes the rows scheduled this step into
`inputs_embeds`, honoring chunked prefill, draft lookahead, the
prompt/decode boundary (rows past the embeds length untouched), and the
mixed-mode `prompt_is_token_ids` mask (token-id rows keep the base embedding).
"""

import pytest
import torch

pytest.importorskip("triton")

from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_uva_available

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
    prompt_embeds_offset: int = 0,
) -> NewRequestData:
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=None,
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        packed_block_ids=(),
        num_computed_tokens=prompt_embeds_offset,
        lora_request=None,
        prefill_token_ids=[],
        prompt_embeds=prompt_embeds,
        prompt_is_token_ids=prompt_is_token_ids,
        prompt_embeds_offset=prompt_embeds_offset,
    )


def _make_state(free_after_prefill: bool = False) -> PromptEmbedsState:
    return PromptEmbedsState(
        MAX_NUM_REQS, HIDDEN, torch.float32, DEVICE, free_after_prefill
    )


def _batch(
    num_scheduled: list[int],
    idx_mapping: list[int],
    num_computed: list[int],
    req_ids: list[str],
) -> InputBatch:
    num_tokens = sum(num_scheduled)
    buffers = InputBuffers(MAX_NUM_REQS, num_tokens, DEVICE)
    batch = InputBatch.make_dummy(len(num_scheduled), num_tokens, buffers)
    query_start_loc = [0]
    for n in num_scheduled:
        query_start_loc.append(query_start_loc[-1] + n)
    batch.req_ids = req_ids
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
    defer_free: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the overlay on a fresh base buffer; return (result, base)."""
    base = torch.full((batch.num_tokens, HIDDEN), -1.0, device=DEVICE)
    inputs_embeds = base.clone()
    state.apply(
        batch, inputs_embeds, draft_lookahead=draft_lookahead, defer_free=defer_free
    )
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
    batch = _batch([4, 1, 3], [0, 1, 2], [2, 7, 1], ["a", "b", "c"])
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

    batch = _batch([3], [3], [2], ["a"])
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

    batch = _batch([5], [0], [0], ["a"])
    out, base = _apply(state, batch)

    embeds_gpu = embeds.to(DEVICE)
    for pos, is_token in enumerate(is_token_ids):
        expected = base[pos] if is_token else embeds_gpu[pos]
        torch.testing.assert_close(out[pos], expected)


@pytest.mark.parametrize("free_after_prefill", [True, False])
def test_overlay_with_prompt_embeds_offset(free_after_prefill: bool):
    """Rows and flags sent from `prompt_embeds_offset` on are read at their
    prompt positions, and dropped after the step computing the prompt's end."""
    state = _make_state(free_after_prefill)
    embeds = torch.randn(7, HIDDEN, dtype=torch.float32)
    is_token_ids = [False, False, False, False, True, False, False]
    state.add_request(
        0, _new_request("a", embeds[3:], is_token_ids[3:], prompt_embeds_offset=3)
    )
    # Fully computed before it was sent: no rows.
    state.add_request(1, _new_request("b", embeds[7:], prompt_embeds_offset=7))
    state.apply_staged_writes()

    out, base = _apply(state, _batch([2, 1], [0, 1], [3, 7], ["a", "b"]))
    torch.testing.assert_close(out[0:1], embeds[3:4].to(DEVICE))
    torch.testing.assert_close(out[1:3], base[1:3])

    out, base = _apply(state, _batch([3], [0], [5], ["a"]))
    torch.testing.assert_close(out[0:2], embeds[5:7].to(DEVICE))
    torch.testing.assert_close(out[2:3], base[2:3])
    assert ("a" in state.tensors) != free_after_prefill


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

    batch = _batch([2, 2], [0, 1], [0, 0], ["b", "other"])
    out, base = _apply(state, batch)

    torch.testing.assert_close(out[0:2], base[0:2])
    torch.testing.assert_close(out[2:4], other.to(DEVICE))


@pytest.mark.skipif(not is_uva_available(), reason="UVA is not available")
def test_embeds_take_no_device_memory():
    """With UVA the kernel reads the embeddings through their device view."""
    state = _make_state()
    before = torch.accelerator.memory_allocated()
    embeds = torch.randn(1024, HIDDEN, dtype=torch.float32)
    state.add_request(0, _new_request("a", embeds))
    state.apply_staged_writes()
    assert torch.accelerator.memory_allocated() == before
    embeds_view, _ = state.tensors["a"]
    assert embeds_view.device.type == DEVICE.type

    batch = _batch([8], [0], [100], ["a"])
    out, _ = _apply(state, batch)
    torch.testing.assert_close(out, embeds[100:108].to(DEVICE))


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

    batch = _batch(
        [3, 2, 3, 1], [7, 3, 5, 2], [0, 2, 0, 4], ["full", "chunk", "mixed", "decode"]
    )
    out, base = _apply(state, batch, draft_lookahead=1)

    # The full prefill ends with a sampled token. The partial chunk ends
    # with an embedding from the next chunk. The mixed mask shifts as well.
    expected = base.clone()
    expected[:2] = full[1:].to(DEVICE)
    expected[3:5] = chunk[3:5].to(DEVICE)
    expected[6] = mixed[2].to(DEVICE)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("free_after_prefill", [True, False])
def test_free_after_prefill(free_after_prefill: bool):
    """With free_after_prefill, a request's embeddings are dropped once the
    step computing the end of its prompt is scheduled, and decode steps after
    it keep the base embedding."""
    state = _make_state(free_after_prefill)
    embeds = torch.randn(6, HIDDEN, dtype=torch.float32)
    other = torch.randn(8, HIDDEN, dtype=torch.float32)
    state.add_request(0, _new_request("a", embeds))
    state.add_request(1, _new_request("other", other))
    state.apply_staged_writes()

    out, _ = _apply(state, _batch([4, 2], [0, 1], [0, 0], ["a", "other"]))
    torch.testing.assert_close(out[0:4], embeds[0:4].to(DEVICE))
    assert "a" in state.tensors

    out, _ = _apply(state, _batch([2, 2], [0, 1], [4, 2], ["a", "other"]))
    torch.testing.assert_close(out[0:2], embeds[4:6].to(DEVICE))
    assert ("a" in state.tensors) != free_after_prefill
    assert "other" in state.tensors

    out, base = _apply(state, _batch([1, 2], [0, 1], [6, 4], ["a", "other"]))
    torch.testing.assert_close(out[0:1], base[0:1])
    torch.testing.assert_close(out[1:3], other[4:6].to(DEVICE))


def test_free_after_prefill_waits_for_draft_overlay():
    state = _make_state(free_after_prefill=True)
    full = torch.arange(3 * HIDDEN, dtype=torch.float32).view(3, HIDDEN)
    chunk = torch.arange(4 * HIDDEN, dtype=torch.float32).view(4, HIDDEN) + 100
    state.add_request(7, _new_request("full", full))
    state.add_request(3, _new_request("chunk", chunk))
    state.apply_staged_writes()

    batch = _batch([3, 2], [7, 3], [0, 0], ["full", "chunk"])
    target, _ = _apply(state, batch, defer_free=True)
    torch.testing.assert_close(target, torch.cat((full, chunk[:2])).to(DEVICE))
    target_event = state.last_apply_event
    assert target_event is not None
    assert set(state.tensors) == {"full", "chunk"}
    full_ptr = state.tensors["full"][0].data_ptr()

    draft, base = _apply(state, batch, draft_lookahead=1, defer_free=True)
    draft_event = state.last_apply_event
    assert draft_event is not None and draft_event is not target_event
    assert set(state.tensors) == {"full", "chunk"}
    state.free_finished_prefills(batch)

    assert set(state.tensors) == {"chunk"}
    assert state.embeds_lens.np[7] == 0
    assert state.embeds_lens.np[3] == len(chunk)
    if not draft_event.query() or state.pending_free:
        ((event, (retained_embeds, _)),) = state.pending_free
        assert event is draft_event
        assert retained_embeds.data_ptr() == full_ptr
    expected = torch.cat((full[1:].to(DEVICE), base[2:3], chunk[1:3].to(DEVICE)))
    torch.testing.assert_close(draft, expected, atol=0, rtol=0)

    final_chunk = _batch([2], [3], [2], ["chunk"])
    target, _ = _apply(state, final_chunk, defer_free=True)
    torch.testing.assert_close(target, chunk[2:].to(DEVICE))
    state.free_finished_prefills(final_chunk)
    assert not state.tensors
    assert state.embeds_lens.np[3] == 0


@pytest.mark.skipif(
    not (current_platform.is_cuda() and is_uva_available()), reason="Requires CUDA UVA"
)
def test_free_after_prefill_draft_survives_uva_table_wrap():
    embeds = torch.arange(3 * HIDDEN, dtype=torch.float32).view(3, HIDDEN).pin_memory()
    batch = _batch([3], [0], [0], ["r1"])
    draft = torch.full((batch.num_tokens, HIDDEN), -1.0, device=DEVICE)
    target = torch.empty_like(draft)

    warmup = _make_state()
    warmup.add_request(0, _new_request("r1", embeds))
    warmup.apply_staged_writes()
    warmup.apply(batch, target)
    warmup.apply(batch, target, draft_lookahead=1)
    torch.accelerator.synchronize()

    state = _make_state(free_after_prefill=True)
    state.add_request(0, _new_request("r1", embeds))
    state.apply_staged_writes()
    state.apply(batch, target, defer_free=True)
    target_event = state.last_apply_event
    assert target_event is not None
    target_event.synchronize()
    torch.cuda._sleep(300_000_000)
    state.apply(batch, draft, draft_lookahead=1, defer_free=True)
    state.free_finished_prefills(batch)

    # Two staged writes wrap back to r1's slot while its draft is queued.
    state.add_request(1, _new_request("r2", embeds))
    state.apply_staged_writes()
    state.add_request(2, _new_request("r3", embeds))
    state.apply_staged_writes()
    draft_event = state.last_apply_event
    assert draft_event is not None and not draft_event.query()

    torch.accelerator.synchronize()
    expected = torch.full_like(draft, -1.0)
    expected[:-1] = embeds[1:].to(DEVICE)
    torch.testing.assert_close(draft, expected, atol=0, rtol=0)

    assert state.pending_free
    state.remove_request("r2")
    assert not state.pending_free
