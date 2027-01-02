# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import gc
import pickle
from array import array

import torch

from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.multimodal.utils import strip_covered_mm_data
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.request import Request
from vllm.v1.token_buffer import TokenBuffer
from vllm.v1.worker.cpu.states import CPURequestState


def _create_new_requests_data(prompt_embeds: torch.Tensor | None) -> NewRequestData:
    return NewRequestData(
        req_id="test_req",
        prompt_token_ids=None,
        mm_features=[],
        sampling_params=None,
        pooling_params=None,
        packed_block_ids=(array("i"),),
        num_computed_tokens=0,
        lora_request=None,
        prefill_token_ids=[],
        prompt_embeds=prompt_embeds,
    )


def test_repr_with_none() -> None:
    """Test repr when prompt_embeds is None."""
    new_requests_data = _create_new_requests_data(None)

    assert "prompt_embeds_shape=None" in repr(new_requests_data)
    assert "prompt_embeds_shape=None" in new_requests_data.anon_repr()


def test_repr_with_multi_element_tensor() -> None:
    """Test repr when prompt_embeds is a multi-element tensor."""
    prompt_embeds = torch.randn(10, 768)
    new_requests_data = _create_new_requests_data(prompt_embeds)

    assert "prompt_embeds_shape=torch.Size([10, 768])" in repr(new_requests_data)
    assert "prompt_embeds_shape=torch.Size([10, 768])" in new_requests_data.anon_repr()


def _mm_feature(offset: int, length: int) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem.dummy(),
        mm_position=PlaceholderRange(offset=offset, length=length),
        identifier=f"hash_{offset}",
        modality="image",
    )


def test_strip_covered_mm_data() -> None:
    """Items fully inside the computed prefix lose their data; items touching
    the uncomputed region keep it; already-None data stays None."""
    from dataclasses import replace

    covered = _mm_feature(offset=0, length=100)
    boundary = _mm_feature(offset=150, length=100)  # ends exactly at 250
    uncovered = _mm_feature(offset=300, length=100)
    already_none = replace(_mm_feature(offset=100, length=50), data=None)

    stripped = strip_covered_mm_data(
        [covered, boundary, uncovered, already_none], num_computed_tokens=250
    )

    assert stripped[0].data is None  # fully covered -> stripped
    assert stripped[1].data is None  # span end == computed -> covered -> stripped
    assert stripped[2].data is not None  # extends past prefix -> kept
    assert stripped[3].data is None  # was already None
    # non-data fields are preserved
    assert stripped[0].identifier == covered.identifier
    assert stripped[0].mm_position == covered.mm_position
    # original list is not mutated
    assert covered.data is not None


def test_strip_covered_mm_data_zero_computed() -> None:
    """With no prefix hit nothing is stripped."""
    features = [_mm_feature(offset=0, length=100)]
    stripped = strip_covered_mm_data(features, num_computed_tokens=0)
    assert stripped[0].data is not None


def _mm_feature_mixed(offset: int, length: int) -> MultiModalFeatureSpec:
    data = MultiModalKwargsItem(
        {
            "pixel_values": MultiModalFieldElem(
                data=torch.empty(4), field=MultiModalBatchedField()
            ),
            "image_grid_thw": MultiModalFieldElem(
                data=torch.ones(1, 3, dtype=torch.long),
                field=MultiModalBatchedField(keep_on_cpu=True),
            ),
        }
    )
    return MultiModalFeatureSpec(
        data=data,
        mm_position=PlaceholderRange(offset=offset, length=length),
        identifier=f"hash_{offset}",
        modality="image",
    )


def test_strip_covered_mm_data_mrope() -> None:
    """For M-RoPE models, covered items keep their keep_on_cpu metadata fields
    (the worker needs them to compute positions); payload fields are dropped."""
    covered = _mm_feature_mixed(offset=0, length=100)
    uncovered = _mm_feature_mixed(offset=300, length=100)

    stripped = strip_covered_mm_data(
        [covered, uncovered], num_computed_tokens=250, uses_mrope=True
    )

    assert stripped[0].data is not None
    assert list(stripped[0].data.keys()) == ["image_grid_thw"]
    assert stripped[1].data is not None
    assert set(stripped[1].data.keys()) == {"pixel_values", "image_grid_thw"}
    # original list is not mutated
    assert covered.data is not None
    assert set(covered.data.keys()) == {"pixel_values", "image_grid_thw"}


def test_strip_covered_mm_data_shm_address_item() -> None:
    """SHM address descriptors must survive stripping even when covered: the
    worker needs the address to resolve the payload and to acknowledge the
    sender's writer reference. Stripping it crashed the SHM receiver cache on
    the second identical request (vllm-project/vllm#54994)."""
    address_item = MultiModalKwargsItem(
        {
            "address": MultiModalFieldElem(data=4096, field=MultiModalBatchedField()),
            "monotonic_id": MultiModalFieldElem(data=7, field=MultiModalBatchedField()),
        }
    )
    feature = MultiModalFeatureSpec(
        data=address_item,
        mm_position=PlaceholderRange(offset=0, length=100),
        identifier="shm_item",
        modality="image",
    )

    stripped = strip_covered_mm_data([feature], num_computed_tokens=250)

    assert stripped[0].data is address_item


def test_unpickled_long_lists_are_untracked() -> None:
    """Workers receive these by pickle (deepcopy takes the same __setstate__
    path); long lists come back hidden from the cyclic GC, short ones (the
    common per-step case) are left alone. So are lists of block IDs, which are
    created on access."""
    for flags, tracked in (([True] * 1000, False), ([True, False], True)):
        new = _create_new_requests_data(None)
        new.prompt_is_token_ids = flags
        new = copy.deepcopy(new)
        assert gc.is_tracked(new.prompt_is_token_ids) is tracked
        assert new.prompt_is_token_ids == flags

    new = _create_new_requests_data(None)
    new.packed_block_ids = (array("i", range(1000)), array("i", [1, 2]))
    long, short = new.block_ids
    assert not gc.is_tracked(long) and gc.is_tracked(short)
    assert long == list(range(1000))


def test_new_request_block_id_lists_stay_local() -> None:
    """Connectors read the block IDs as lists, which must not then be sent to the
    workers along with the packed ones."""
    new = _create_new_requests_data(None)
    new.packed_block_ids = (array("i", [3, 1]), array("i"))
    state = new.__getstate__()
    assert new.block_ids == ([3, 1], [])
    assert new.__getstate__() == state
    assert copy.deepcopy(new).block_ids == new.block_ids


def _embeds_new_request_data(
    num_computed_tokens: int, strip: bool = True
) -> tuple[NewRequestData, Request]:
    request = Request(
        request_id="test_req",
        prompt_token_ids=[0] * 6,
        sampling_params=SamplingParams(),
        pooling_params=None,
        prompt_embeds=torch.randn(6, 4),
        prompt_is_token_ids=[True, False, False, True, False, False],
    )
    request.num_computed_tokens = num_computed_tokens
    new_req = NewRequestData.from_request(
        request,
        (array("i"),),
        request.prefill_token_ids,
        strip_computed_prompt_embeds=strip,
    )
    return new_req, request


def test_from_request_strips_computed_prompt_embeds() -> None:
    """Rows and token-id flags of computed positions are not sent, and past the
    prompt none are."""
    new_req, request = _embeds_new_request_data(4)
    assert request.prompt_embeds is not None and request.prompt_is_token_ids
    assert new_req.prompt_embeds_offset == 4
    assert new_req.prompt_embeds is not None
    torch.testing.assert_close(new_req.prompt_embeds, request.prompt_embeds[4:])
    assert new_req.prompt_is_token_ids == request.prompt_is_token_ids[4:]
    assert new_req.prompt_len == 6

    new_req, _ = _embeds_new_request_data(9)
    assert new_req.prompt_embeds_offset == 6
    assert new_req.prompt_embeds is not None and len(new_req.prompt_embeds) == 0


def test_from_request_keeps_computed_prompt_embeds_unless_stripped() -> None:
    new_req, request = _embeds_new_request_data(4, strip=False)
    assert new_req.prompt_embeds_offset == 0
    assert new_req.prompt_embeds is request.prompt_embeds


def test_from_request_trims_prompt_tail() -> None:
    prompt = list(range(100, 300))
    request = Request(
        request_id="test_tail",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(),
        pooling_params=None,
    )
    request.num_computed_tokens = 180
    new_req = NewRequestData.from_request(
        request,
        (array("i"),),
        request.prefill_token_ids,
        prompt_tail_window=64,
    )
    assert new_req.prompt_token_ids_offset == 116
    assert isinstance(new_req.prompt_token_ids, TokenBuffer)
    assert new_req.prompt_token_ids == prompt[116:]
    assert new_req.prefill_token_ids is new_req.prompt_token_ids
    assert new_req.prompt_len == 200

    # Original TokenBuffer must remain resizable (no dangling memoryview).
    assert isinstance(request.prompt_token_ids, TokenBuffer)
    request.prompt_token_ids.append(999)
    request.prompt_token_ids.pop()

    # Pickle protocol 5 should send the trimmed TokenBuffer out-of-band once.
    buffers: list[pickle.PickleBuffer] = []
    payload = pickle.dumps(new_req, protocol=5, buffer_callback=buffers.append)
    assert len(buffers) == 1
    unpickled = pickle.loads(payload, buffers=buffers)
    assert isinstance(unpickled.prompt_token_ids, TokenBuffer)
    assert unpickled.prefill_token_ids is unpickled.prompt_token_ids
    assert unpickled.prompt_token_ids == prompt[116:]
    assert unpickled.prompt_token_ids_offset == 116
    assert unpickled.prompt_len == 200

    # Trimming to an empty tail still preserves TokenBuffer.
    request.num_computed_tokens = len(prompt) + 64
    new_empty = NewRequestData.from_request(
        request,
        (array("i"),),
        request.prefill_token_ids,
        prompt_tail_window=64,
    )
    assert new_empty.prompt_token_ids_offset == len(prompt)
    assert isinstance(new_empty.prompt_token_ids, TokenBuffer)
    assert len(new_empty.prompt_token_ids) == 0
    assert new_empty.prompt_len == len(prompt)


def test_from_request_keeps_full_prompt_when_ineligible() -> None:
    prompt = list(range(100, 300))
    # Default prompt_tail_window=0 keeps full prompt.
    req_default = Request(
        request_id="test_default",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(),
        pooling_params=None,
    )
    req_default.num_computed_tokens = 180
    new_default = NewRequestData.from_request(
        req_default, (array("i"),), req_default.prefill_token_ids
    )
    assert new_default.prompt_token_ids_offset == 0
    assert new_default.prompt_token_ids is req_default.prompt_token_ids

    # Presence penalty needs full prompt history.
    req_pen = Request(
        request_id="test_pen",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(presence_penalty=0.5),
        pooling_params=None,
    )
    req_pen.num_computed_tokens = 180
    new_pen = NewRequestData.from_request(
        req_pen,
        (array("i"),),
        req_pen.prefill_token_ids,
        prompt_tail_window=64,
    )
    assert new_pen.prompt_token_ids_offset == 0
    assert new_pen.prompt_token_ids is req_pen.prompt_token_ids

    # M-RoPE position initialization needs the full prompt.
    req_mrope = Request(
        request_id="test_mrope",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(),
        pooling_params=None,
    )
    req_mrope.num_computed_tokens = 180
    new_mrope = NewRequestData.from_request(
        req_mrope,
        (array("i"),),
        req_mrope.prefill_token_ids,
        uses_mrope=True,
        prompt_tail_window=64,
    )
    assert new_mrope.prompt_token_ids_offset == 0
    assert new_mrope.prompt_token_ids is req_mrope.prompt_token_ids

    # Distinct prefill_token_ids of equal length must not be discarded.
    custom_prefill = [t + 1000 for t in prompt]
    new_custom = NewRequestData.from_request(
        req_mrope,
        (array("i"),),
        custom_prefill,
        prompt_tail_window=64,
    )
    assert new_custom.prompt_token_ids_offset == 0
    assert new_custom.prompt_token_ids is req_mrope.prompt_token_ids
    assert new_custom.prefill_token_ids is custom_prefill

    # Watermarking needs full prompt token history.
    req_wm = Request(
        request_id="test_wm",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(watermarking=True),
        pooling_params=None,
    )
    req_wm.num_computed_tokens = 180
    new_wm = NewRequestData.from_request(
        req_wm,
        (array("i"),),
        req_wm.prefill_token_ids,
        prompt_tail_window=64,
    )
    assert new_wm.prompt_token_ids_offset == 0
    assert new_wm.prompt_token_ids is req_wm.prompt_token_ids

    # Targeted prompt_logprob_token_ids needs full prompt tokens.
    req_plp_ids = Request(
        request_id="test_plp_ids",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(prompt_logprob_token_ids=[[1]]),
        pooling_params=None,
    )
    req_plp_ids.num_computed_tokens = 180
    new_plp_ids = NewRequestData.from_request(
        req_plp_ids,
        (array("i"),),
        req_plp_ids.prefill_token_ids,
        prompt_tail_window=64,
    )
    assert new_plp_ids.prompt_token_ids_offset == 0
    assert new_plp_ids.prompt_token_ids is req_plp_ids.prompt_token_ids

    # Pooling requests must keep full prompt tokens even if sampling_params is set.
    req_pool = Request(
        request_id="test_pool",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(),
        pooling_params=PoolingParams(),
    )
    req_pool.num_computed_tokens = 180
    new_pool = NewRequestData.from_request(
        req_pool,
        (array("i"),),
        req_pool.prefill_token_ids,
        prompt_tail_window=64,
    )
    assert new_pool.prompt_token_ids_offset == 0
    assert new_pool.prompt_token_ids is req_pool.prompt_token_ids

    # P/D requests carrying kv_transfer_params in extra_args remain eligible.
    req_pd = Request(
        request_id="test_pd",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(
            extra_args={"kv_transfer_params": {"do_remote_decode": True}}
        ),
        pooling_params=None,
    )
    req_pd.num_computed_tokens = 180
    new_pd = NewRequestData.from_request(
        req_pd,
        (array("i"),),
        req_pd.prefill_token_ids,
        prompt_tail_window=64,
    )
    assert new_pd.prompt_token_ids_offset == 116
    assert new_pd.prompt_token_ids == prompt[116:]
    assert new_pd.prompt_len == 200


def test_cpu_request_state_add_request_with_token_ids_offset() -> None:
    states = CPURequestState(
        max_num_reqs=1,
        max_model_len=256,
        max_num_batched_tokens=256,
        vocab_size=1024,
        device=torch.device("cpu"),
    )
    # Fill and release the single slot to verify offset writes on slot reuse.
    states.add_request(
        req_id="req_old",
        prompt_len=200,
        all_token_ids=list(range(1, 201)),
        num_computed_tokens=0,
        max_tokens=16,
    )
    states.remove_request("req_old")

    prompt = list(range(100, 300))
    request = Request(
        request_id="req_trimmed",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
    )
    request.num_computed_tokens = 180
    new_req = NewRequestData.from_request(
        request,
        (array("i"),),
        request.prefill_token_ids,
        prompt_tail_window=64,
    )
    assert new_req.prompt_token_ids_offset == 116

    states.add_request(
        req_id=new_req.req_id,
        prompt_len=new_req.prompt_len,
        all_token_ids=new_req.prefill_token_ids,
        num_computed_tokens=new_req.num_computed_tokens,
        max_tokens=16,
        token_ids_offset=new_req.prompt_token_ids_offset,
    )
    req_idx = states.req_id_to_index[new_req.req_id]
    assert states.prompt_len_np[req_idx] == 200
    assert states.prefill_len_np[req_idx] == 200
    assert int(states.total_len[req_idx]) == 200
    assert states.all_token_ids[req_idx, 116:200].tolist() == prompt[116:]
