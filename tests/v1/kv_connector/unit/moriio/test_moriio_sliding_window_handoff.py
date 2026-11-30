# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoRIIO READ P/D handoff of sliding-window KV, on CPU schedulers.

The prefiller computes all N prompt tokens; the decoder loads N - 1 and
recomputes the last one (position N - 1), whose window starts at N - WINDOW.
These tests drive real `Scheduler`s and `KVCacheManager`s on both legs (only
the transport is absent) and check that the block holding that position
survives on the prefiller, is allocated on the decoder, and is paired with the
right prefill block for the READ (#65550), and that both legs return every
block.
"""

import uuid

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    MoRIIOConnectorMetadata,
    get_role,
    set_role,
)
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import Request, RequestStatus

from ..utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    make_kv_cache_group,
)

BLOCK_SIZE = 16
WINDOW = 128
PROMPT_LENGTHS = range(WINDOW + 1, WINDOW + 3 * BLOCK_SIZE + 1)
# Spanning many chunks of `max_num_batched_tokens`: N - WINDOW + 1 and N - 1
# block-aligned.
LONG_PROMPT_LENGTHS = (WINDOW - 1 + 25 * BLOCK_SIZE, WINDOW + 1 + 25 * BLOCK_SIZE)
# N - WINDOW + 1, N, N + 1 (speculative lookahead) and N - 1 block-aligned.
BOUNDARY_LENGTHS = (
    WINDOW - 1 + BLOCK_SIZE,
    WINDOW + BLOCK_SIZE,
    WINDOW + 1 + BLOCK_SIZE,
    WINDOW + 2 * BLOCK_SIZE,
)
_ZMQ_ADDR = "host:127.0.0.1,handshake:4789,notify:4789"


@pytest.fixture(autouse=True)
def restore_moriio_role():
    role = get_role()
    yield
    set_role(role)


def _sliding_window_only_kv_cache_config() -> KVCacheConfig:
    spec = AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=4, head_size=16, dtype=torch.float16
    )
    return KVCacheConfig(
        num_blocks=1000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer0", "layer1"],
                spec,
                SlidingWindowManager,
                SlidingWindowManager.config(sliding_window=WINDOW),
            )
        ],
    )


def _scheduler(
    kv_role: str,
    sliding_window_only: bool = False,
    feature: str | None = None,
):
    """A READ scheduler over Full + SWA groups under HMA, or, for a uniform
    sliding-window model, a lone SWA group with HMA disabled (no window clip,
    but out-of-window blocks are still freed).

    `feature` adds speculative decoding ("spec"), async scheduling with three
    steps in flight ("async"), or an image model that must not split an image
    across chunks ("multimodal", as Gemma 3 forces).
    """
    multimodal = feature == "multimodal"
    vllm_config = create_vllm_config(
        model="llava-hf/llava-1.5-7b-hf" if multimodal else "facebook/opt-125m",
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=1024 if multimodal else 64,
        max_model_len=2048 if multimodal else 10000,
        kv_connector="MoRIIOConnector",
        kv_role=kv_role,
        kv_connector_extra_config={"read_mode": True, "backend": "xgmi"},
        disable_hybrid_kv_cache_manager=sliding_window_only,
        num_speculative_tokens=2 if feature == "spec" else None,
    )
    vllm_config.scheduler_config.disable_chunked_mm_input = multimodal
    vllm_config.scheduler_config.async_scheduling = feature == "async"
    vllm_config.scheduler_config.async_scheduling_depth = 3
    kv_cache_config = (
        _sliding_window_only_kv_cache_config()
        if sliding_window_only
        else make_kv_cache_config(
            BLOCK_SIZE, swa_enabled=True, sw_size=WINDOW, num_blocks=1000
        )
    )
    kv_cache_config.hash_block_size = BLOCK_SIZE
    return create_scheduler(vllm_config, kv_cache_config=kv_cache_config)


def _sliding_window_group(scheduler) -> int:
    (group_id,) = [
        i
        for i, g in enumerate(scheduler.kv_cache_config.kv_cache_groups)
        if issubclass(g.manager_cls, SlidingWindowManager)
    ]
    assert list(scheduler.kv_cache_config.transfer_groups) == list(
        scheduler.kv_cache_config.kv_cache_groups
    )
    return group_id


def _block_table(scheduler, request_id: str, group_id: int) -> list[int]:
    manager = scheduler.kv_cache_manager.coordinator.single_type_managers[group_id]
    return [b.block_id for b in manager.req_to_blocks[request_id]]


def _null_block(scheduler) -> int:
    return scheduler.kv_cache_manager.block_pool.null_block.block_id


def _window_start_block(num_tokens: int) -> int:
    """Logical block holding the oldest position the recomputed token reads."""
    return max(0, num_tokens - WINDOW) // BLOCK_SIZE


def _make_request(
    num_tokens: int, request_id: str, feature: str | None = None, **kwargs
) -> Request:
    request = create_request(num_tokens=num_tokens, block_size=BLOCK_SIZE, **kwargs)
    request.request_id = request_id
    if feature == "multimodal":
        # The prompt ends inside the image placeholder, like a Gemma 3
        # completion prompt ending in `<start_of_image>`.
        request.mm_features = [
            MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                mm_position=PlaceholderRange(offset=1, length=num_tokens - 1),
                identifier="image",
                modality="image",
            )
        ]
    return request


def _new_request_id() -> str:
    return f"___prefill_addr_{_ZMQ_ADDR}___decode_addr_{_ZMQ_ADDR}_{uuid.uuid4().hex}"


def _step(scheduler, scheduler_output, request: Request, end: int) -> None:
    """Report a model step whose scheduled tokens for `request` end at `end`."""
    scheduled = request.request_id in scheduler_output.num_scheduled_tokens
    reqs = [request] if scheduled else []
    output = create_model_runner_output(reqs)
    if reqs and end < request.num_prompt_tokens:
        output.sampled_token_ids = [[]]
    scheduler.update_from_output(scheduler_output, output)


def _record_local_hits(scheduler) -> list[int]:
    """Local prefix-cache hit lengths the scheduler reports to the connector."""
    hits: list[int] = []
    connector = scheduler.connector
    get_num_new_matched_tokens = connector.get_num_new_matched_tokens

    def spy(request, num_computed_tokens):
        hits.append(num_computed_tokens)
        return get_num_new_matched_tokens(request, num_computed_tokens)

    connector.get_num_new_matched_tokens = spy
    return hits


def _run_prefill(
    num_tokens: int,
    request_id: str,
    sliding_window_only: bool = False,
    feature: str | None = None,
    scheduler=None,
    **request_kwargs,
):
    """Prefill the prompt on a READ producer until the connector publishes it.

    Steps stay in flight as in EngineCore's batch queue. Returns the scheduler,
    the block table handed to `request_finished`, and the kv_transfer_params
    it returned for the decoder.
    """
    if scheduler is None:
        scheduler = _scheduler("kv_producer", sliding_window_only, feature)
    request = _make_request(
        num_tokens, request_id, feature, do_remote_decode=True, **request_kwargs
    )
    request.kv_transfer_params["transfer_id"] = "xfer"
    scheduler.add_request(request)

    finished: dict = {}
    connector = scheduler.connector
    request_finished = connector.request_finished_all_groups

    def spy(req, block_ids):
        finished["block_ids"] = [list(group) for group in block_ids]
        finished["result"] = request_finished(req, block_ids)
        return finished["result"]

    connector.request_finished_all_groups = spy
    in_flight = scheduler.vllm_config.max_concurrent_batches - 1
    pending: list = []
    most_in_flight = 0
    # Every step computes at least one prompt token.
    for _ in range(num_tokens + in_flight):
        if "result" in finished:
            break
        pending.append((scheduler.schedule(), request.num_computed_tokens))
        most_in_flight = max(most_in_flight, request.num_in_flight_tokens)
        if len(pending) > in_flight:
            scheduler_output, end = pending.pop(0)
            _step(scheduler, scheduler_output, request, end)
    for scheduler_output, end in pending:
        if "result" in finished:
            break
        _step(scheduler, scheduler_output, request, end)

    assert "result" in finished, (
        f"N={num_tokens}: prefill stalled at {request.num_computed_tokens} "
        f"of {request.num_prompt_tokens} tokens without publishing its blocks"
    )
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    if in_flight:
        chunk = scheduler.scheduler_config.max_num_batched_tokens
        assert most_in_flight > chunk, "no two prompt chunks were in flight"
    delay_free, params = finished["result"]
    assert delay_free
    return scheduler, finished["block_ids"], params


def _schedule_decode(
    num_tokens: int,
    request_id: str,
    params: dict,
    sliding_window_only: bool = False,
    feature: str | None = None,
    scheduler=None,
    **request_kwargs,
):
    """Admit the remote-prefilled request on a READ consumer for one step."""
    if scheduler is None:
        scheduler = _scheduler("kv_consumer", sliding_window_only, feature)
    request = _make_request(
        num_tokens, request_id, feature, do_remote_prefill=True, **request_kwargs
    )
    request.kv_transfer_params.update(params)
    scheduler.add_request(request)
    return scheduler, request, scheduler.schedule()


def _assert_read_pairs(
    num_tokens: int,
    request_id: str,
    p_scheduler,
    p_block_ids: list[list[int]],
    d_scheduler,
    scheduler_output,
    num_local_tokens: int = 0,
) -> None:
    """Every decode block MoRIIO READs into is paired with the prefill block
    of the same logical position, and the recomputed token's oldest in-window
    block is read from a real prefill block unless it is a local cache hit."""
    metadata = scheduler_output.kv_connector_metadata
    assert isinstance(metadata, MoRIIOConnectorMetadata)
    read = metadata.reqs_to_recv[request_id]

    p_null, d_null = _null_block(p_scheduler), _null_block(d_scheduler)
    sw_group = _sliding_window_group(d_scheduler)
    window_start = _window_start_block(num_tokens)
    # A local hit covering all N - 1 loaded tokens reads nothing and only
    # releases the producer's blocks.
    reads = any(read.local_block_ids)
    for group_id, p_table in enumerate(p_block_ids):
        d_table = _block_table(d_scheduler, request_id, group_id)
        pairs = (
            zip(
                read.local_block_ids[group_id],
                read.remote_block_ids[group_id],
                strict=True,
            )
            if reads
            else ()
        )
        sources = {d_table.index(dst): src for dst, src in pairs if dst != d_null}
        for position, src in sources.items():
            assert src != p_null and p_table.index(src) == position, (
                f"N={num_tokens} group {group_id}: decode block {position} "
                f"reads prefill block {src} (null block: {p_null}) of {p_table}"
            )
        if group_id == sw_group:
            assert d_table[window_start] != d_null
            assert (
                window_start in sources or window_start < num_local_tokens // BLOCK_SIZE
            ), (
                f"N={num_tokens}: decode never reads block {window_start}, "
                f"reads {sorted(sources)}"
            )


def _release(scheduler, request_id: str) -> None:
    """Deliver the worker's report that the decoder finished reading."""
    scheduler_output = scheduler.schedule()
    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output([], finished_sending={request_id}),
    )


def _free_blocks(scheduler) -> int:
    return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()


@pytest.mark.parametrize("num_tokens", PROMPT_LENGTHS)
def test_prefill_keeps_recomputed_token_window(num_tokens: int):
    """The block table the producer publishes still holds the block with the
    decoder's oldest in-window position, and the producer keeps it alive."""
    request_id = _new_request_id()
    scheduler, block_ids, _ = _run_prefill(num_tokens, request_id)
    sw_table = block_ids[_sliding_window_group(scheduler)]
    window_start = _window_start_block(num_tokens)
    block_id = sw_table[window_start]

    assert block_id != _null_block(scheduler), (
        f"N={num_tokens}: block {window_start} of {sw_table} was freed"
    )
    assert scheduler.kv_cache_manager.block_pool.blocks[block_id].ref_cnt > 0


@pytest.mark.parametrize("sliding_window_only", [False, True])
@pytest.mark.parametrize("num_tokens", [*PROMPT_LENGTHS, *LONG_PROMPT_LENGTHS])
def test_read_pairs_recomputed_token_window_with_prefill_kv(
    num_tokens: int, sliding_window_only: bool
):
    request_id = _new_request_id()
    p_scheduler, p_block_ids, params = _run_prefill(
        num_tokens, request_id, sliding_window_only
    )
    d_scheduler, _, scheduler_output = _schedule_decode(
        num_tokens, request_id, params, sliding_window_only
    )
    _assert_read_pairs(
        num_tokens, request_id, p_scheduler, p_block_ids, d_scheduler, scheduler_output
    )


@pytest.mark.parametrize("feature", ["spec", "async", "multimodal"])
@pytest.mark.parametrize("sliding_window_only", [False, True])
@pytest.mark.parametrize("num_tokens", BOUNDARY_LENGTHS)
def test_read_pairs_recomputed_token_window_with_scheduler_feature(
    num_tokens: int, sliding_window_only: bool, feature: str
):
    """The pairing holds with speculative lookahead blocks on the decoder,
    prompt chunks in flight under async scheduling, and a prompt ending inside an image
    that the prefiller must not split (it would never finish a truncated one).
    """
    request_id = _new_request_id()
    p_scheduler, p_block_ids, params = _run_prefill(
        num_tokens, request_id, sliding_window_only, feature
    )
    d_scheduler, _, scheduler_output = _schedule_decode(
        num_tokens, request_id, params, sliding_window_only, feature
    )
    _assert_read_pairs(
        num_tokens, request_id, p_scheduler, p_block_ids, d_scheduler, scheduler_output
    )


@pytest.mark.parametrize("cached_leg", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("sliding_window_only", [False, True])
@pytest.mark.parametrize("num_tokens", BOUNDARY_LENGTHS)
def test_read_pairs_recomputed_token_window_after_prefix_hit(
    num_tokens: int, sliding_window_only: bool, cached_leg: str
):
    """A leg that already computed the prompt starts from a local prefix-cache
    hit; the READ still pairs the window the decoder does not hold locally."""
    request_id = _new_request_id()
    scheduler = _scheduler(cached_leg, sliding_window_only)
    # The same tokens for every request.
    same_prompt = {"common_prefix_len": num_tokens}
    hits = _record_local_hits(scheduler)
    if cached_leg == "kv_producer":
        _run_prefill(num_tokens, "warmup", scheduler=scheduler, **same_prompt)
        _release(scheduler, "warmup")
        p_scheduler, p_block_ids, params = _run_prefill(
            num_tokens, request_id, scheduler=scheduler, **same_prompt
        )
        d_scheduler, _, scheduler_output = _schedule_decode(
            num_tokens, request_id, params, sliding_window_only, **same_prompt
        )
        num_local_tokens = 0
    else:
        warmup = _make_request(num_tokens, "warmup", max_tokens=1, **same_prompt)
        scheduler.add_request(warmup)
        # Every step computes at least one prompt token.
        for _ in range(num_tokens):
            scheduler_output = scheduler.schedule()
            _step(scheduler, scheduler_output, warmup, warmup.num_computed_tokens)
            if warmup.is_finished():
                break
        assert warmup.is_finished()
        p_scheduler, p_block_ids, params = _run_prefill(
            num_tokens, request_id, sliding_window_only, **same_prompt
        )
        d_scheduler, _, scheduler_output = _schedule_decode(
            num_tokens, request_id, params, scheduler=scheduler, **same_prompt
        )
        num_local_tokens = hits[-1]
    assert hits[-1] > 0, "the second request missed the prefix cache"
    _assert_read_pairs(
        num_tokens,
        request_id,
        p_scheduler,
        p_block_ids,
        d_scheduler,
        scheduler_output,
        num_local_tokens,
    )


@pytest.mark.parametrize("sliding_window_only", [False, True])
@pytest.mark.parametrize("num_tokens", BOUNDARY_LENGTHS)
def test_handoff_returns_every_block(num_tokens: int, sliding_window_only: bool):
    """The producer frees everything, the retained window included, once the
    decoder's READ completes; the decoder frees everything when it finishes."""
    request_id = _new_request_id()
    p_scheduler = _scheduler("kv_producer", sliding_window_only)
    d_scheduler = _scheduler("kv_consumer", sliding_window_only)
    p_free, d_free = _free_blocks(p_scheduler), _free_blocks(d_scheduler)

    _, _, params = _run_prefill(num_tokens, request_id, scheduler=p_scheduler)
    _, request, scheduler_output = _schedule_decode(
        num_tokens, request_id, params, scheduler=d_scheduler, max_tokens=2
    )
    # The recompute step samples the first token, then one step per token.
    for _ in range(request.max_tokens):
        _step(d_scheduler, scheduler_output, request, request.num_computed_tokens)
        if request.is_finished():
            break
        scheduler_output = d_scheduler.schedule()
    assert request.is_finished()
    _release(p_scheduler, request_id)

    assert request_id not in p_scheduler.requests
    assert _free_blocks(p_scheduler) == p_free
    assert _free_blocks(d_scheduler) == d_free


@pytest.mark.parametrize("sliding_window_only", [False, True])
def test_aborted_handoff_returns_every_block(sliding_window_only: bool):
    """An abort mid-prefill publishes nothing and frees the producer's blocks;
    an abort before decode allocation releases the producer's blocks."""
    num_tokens = BOUNDARY_LENGTHS[0]
    p_scheduler = _scheduler("kv_producer", sliding_window_only)
    p_free = _free_blocks(p_scheduler)
    request = _make_request(num_tokens, _new_request_id(), do_remote_decode=True)
    request.kv_transfer_params["transfer_id"] = "xfer"
    p_scheduler.add_request(request)
    scheduler_output = p_scheduler.schedule()
    _step(p_scheduler, scheduler_output, request, request.num_computed_tokens)
    assert 0 < request.num_computed_tokens < num_tokens
    p_scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert _free_blocks(p_scheduler) == p_free

    request_id = _new_request_id()
    _, _, params = _run_prefill(
        num_tokens, request_id, sliding_window_only, scheduler=p_scheduler
    )
    d_scheduler = _scheduler("kv_consumer", sliding_window_only)
    d_free = _free_blocks(d_scheduler)
    request = _make_request(num_tokens, request_id, do_remote_prefill=True)
    request.kv_transfer_params.update(params)
    d_scheduler.add_request(request)
    d_scheduler.finish_requests(request_id, RequestStatus.FINISHED_ABORTED)
    metadata = d_scheduler.schedule().kv_connector_metadata
    assert isinstance(metadata, MoRIIOConnectorMetadata)
    assert request_id in metadata.reqs_to_recv
    assert _free_blocks(d_scheduler) == d_free
    _release(p_scheduler, request_id)
    assert _free_blocks(p_scheduler) == p_free


@pytest.mark.parametrize("sliding_window_only", [False, True])
def test_abort_with_final_prefill_chunk_in_flight(sliding_window_only: bool):
    """An abort while the last prompt chunk is in flight publishes nothing on
    the prefiller. The decoder, whose loads are not ordered against in-flight
    steps, keeps the blocks of its in-flight recompute step out of the pool
    until the step completes."""
    num_tokens = BOUNDARY_LENGTHS[0]
    p_scheduler = _scheduler("kv_producer", sliding_window_only, "async")
    p_free = _free_blocks(p_scheduler)
    request = _make_request(num_tokens, _new_request_id(), do_remote_decode=True)
    request.kv_transfer_params["transfer_id"] = "xfer"
    p_scheduler.add_request(request)
    published = []
    request_finished = p_scheduler.connector.request_finished_all_groups

    def spy(req, block_ids):
        published.append(request_finished(req, block_ids))
        return published[-1]

    p_scheduler.connector.request_finished_all_groups = spy
    # As many steps as EngineCore keeps in flight; the last carries the final chunk.
    pending = [
        (p_scheduler.schedule(), request.num_computed_tokens)
        for _ in range(p_scheduler.vllm_config.max_concurrent_batches)
    ]
    assert request.num_in_flight_tokens == request.num_computed_tokens == num_tokens
    p_scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert published == [(False, None)]
    for scheduler_output, end in pending:
        _step(p_scheduler, scheduler_output, request, end)
    assert _free_blocks(p_scheduler) == p_free

    request_id = _new_request_id()
    p_scheduler = _scheduler("kv_producer", sliding_window_only)
    p_free = _free_blocks(p_scheduler)
    _, _, params = _run_prefill(num_tokens, request_id, scheduler=p_scheduler)
    d_scheduler = _scheduler("kv_consumer", sliding_window_only, "async")
    d_free = _free_blocks(d_scheduler)
    _, request, scheduler_output = _schedule_decode(
        num_tokens, request_id, params, scheduler=d_scheduler
    )
    assert request.num_in_flight_tokens == 1
    d_scheduler.finish_requests(request_id, RequestStatus.FINISHED_ABORTED)
    assert _free_blocks(d_scheduler) < d_free
    _step(d_scheduler, scheduler_output, request, num_tokens)
    assert _free_blocks(d_scheduler) == d_free
    _release(p_scheduler, request_id)
    assert _free_blocks(p_scheduler) == p_free
