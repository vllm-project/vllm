# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler flow of the P/D hidden-state handoff."""

import copy

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlConnector
from vllm.utils.math_utils import cdiv
from vllm.v1.core.hidden_state_record import (
    describe_hidden_state_handoff_mismatch,
    get_hidden_state_handoff_compat,
    get_record_tail_tokens,
    resolve_record_layers,
    verify_hidden_state_handoff,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    RSWAManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MLAAttentionSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.request import RequestStatus

from .utils import (
    as_single_stage,
    create_model_runner_output,
    create_request,
    create_scheduler,
    make_kv_cache_config,
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
    set_mtp_config,
)
from .utils import create_vllm_config as _create_vllm_config

pytestmark = pytest.mark.cpu_test

HANDOFF = {"hidden_state_handoff": True}


def create_vllm_config(**kwargs):
    # The handoff does not support NIXL host buffers, the default on CPU
    # platforms; where NIXL buffers live does not matter to these tests.
    kwargs.setdefault("kv_buffer_device", "cuda")
    kwargs.setdefault("kv_connector_extra_config", dict(HANDOFF))
    return _create_vllm_config(**kwargs)


# opt-125m: a 768-wide fp16 hidden state, 1536 bytes, stored as 3072 (a nibble
# per byte). Each token slot holds (96 + 96) * 2 bytes per head per layer, 768
# over the two layers.
TAIL_TOKENS = 4


def _spec(block_size, head_size=96):
    return AttentionSpec(
        block_size=block_size, num_kv_heads=2, head_size=head_size, dtype=torch.float16
    )


def _planned(vllm_config, kv_cache_config):
    """`kv_cache_config` with the record's layers resolved, as planning does."""
    as_single_stage(kv_cache_config)
    kv_cache_config.hidden_state_record_layers = resolve_record_layers(
        vllm_config, kv_cache_config.kv_cache_groups, (), None
    )
    return kv_cache_config


def _config(vllm_config, *groups):
    return _planned(
        vllm_config,
        KVCacheConfig(num_blocks=1000, kv_cache_tensors=[], kv_cache_groups=[*groups]),
    )


def _make(
    kv_role="kv_consumer",
    needs_kv_cache_zeroing=False,
    max_model_len=None,
    num_mtp_lookahead=0,
    extra_config=None,
    **kwargs,
):
    vllm_config = create_vllm_config(
        kv_role=kv_role,
        kv_load_failure_policy="recompute",
        kv_connector_extra_config={**HANDOFF, **(extra_config or {})},
        **kwargs,
    )
    if max_model_len is not None:
        vllm_config.model_config.max_model_len = max_model_len
    if num_mtp_lookahead:
        set_mtp_config(vllm_config, num_mtp_lookahead)
    bs = vllm_config.cache_config.block_size
    kv_cache_config = _config(
        vllm_config, make_kv_cache_group(["layer0", "layer1"], _spec(bs))
    )
    kv_cache_config.needs_kv_cache_zeroing = needs_kv_cache_zeroing
    scheduler = create_scheduler(vllm_config, kv_cache_config=kv_cache_config)
    handoff = scheduler.hidden_state_handoff
    assert handoff is not None and handoff.group_id == 0
    if not num_mtp_lookahead:
        assert handoff.tail_tokens == TAIL_TOKENS
    return vllm_config, scheduler


def _num_blocks(scheduler, request):
    return len(scheduler.kv_cache_manager.get_block_ids(request.request_id)[0])


def _recv(scheduler, request, failed=False):
    so = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    out = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    out.kv_connector_output = KVConnectorOutput(
        finished_recving={request.request_id},
        failed_recving={request.request_id} if failed else set(),
    )
    scheduler.update_from_output(so, out)


def test_decode_samples_from_record():
    """D loads the prompt's blocks plus those of the record's slots past the
    prompt, then samples the last prompt token from the record."""
    vllm_config, scheduler = _make()
    bs = vllm_config.cache_config.block_size
    # The record fits the last block, starts a new one, or spills into one.
    for num_tokens in (bs * 2 + 5, bs * 2, bs * 2 + bs - 1):
        request = create_request(
            block_size=bs,
            num_tokens=num_tokens,
            do_remote_prefill=True,
            num_remote_blocks=3,
        )
        scheduler.add_request(request)
        _recv(scheduler, request)
        assert _num_blocks(scheduler, request) == cdiv(num_tokens + TAIL_TOKENS, bs)
        so = scheduler.schedule()
        rid = request.request_id
        assert so.hidden_state_record_req_ids == {rid}
        assert so.num_scheduled_tokens[rid] == 1
        (new_req,) = so.scheduled_new_reqs
        assert new_req.num_computed_tokens == num_tokens - 1
        scheduler.update_from_output(so, create_model_runner_output([request]))
        so = scheduler.schedule()
        assert not so.hidden_state_record_req_ids
        assert request.num_computed_tokens == num_tokens + 1
        scheduler.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
        scheduler.update_from_output(so, create_model_runner_output([]))


def test_record_blocks_not_zeroed_under_load():
    """Blocks the load writes the record into are not zeroed under it."""
    vllm_config, scheduler = _make(needs_kv_cache_zeroing=True)
    bs = vllm_config.cache_config.block_size
    # The record starts a block past the prompt's.
    request = create_request(
        block_size=bs, num_tokens=bs * 2, do_remote_prefill=True, num_remote_blocks=3
    )
    scheduler.add_request(request)
    so = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert _num_blocks(scheduler, request) == 3
    assert not so.new_block_ids_to_zero


def test_failed_recv_recomputes():
    vllm_config, scheduler = _make()
    bs = vllm_config.cache_config.block_size
    request = create_request(
        block_size=bs, num_tokens=bs * 2 + 3, do_remote_prefill=True
    )
    scheduler.add_request(request)
    _recv(scheduler, request, failed=True)
    so = scheduler.schedule()
    assert not so.hidden_state_record_req_ids
    assert so.num_scheduled_tokens[request.request_id] > 1


def test_prefiller_hands_over_record_blocks():
    """P reserves the record's slots past the prompt and hands over their
    blocks with the prompt's."""
    vllm_config, scheduler = _make(kv_role="kv_producer")
    bs = vllm_config.cache_config.block_size
    for num_tokens in (bs * 2 + 3, bs * 2, bs * 2 + bs - 1):
        request = create_request(
            block_size=bs, num_tokens=num_tokens, do_remote_decode=True
        )
        scheduler.add_request(request)
        so = scheduler.schedule()
        assert so.num_scheduled_tokens[request.request_id] == num_tokens
        outs = scheduler.update_from_output(
            so, create_model_runner_output([request], use_eos=True)
        )
        params = outs[0].outputs[0].kv_transfer_params
        (remote_block_ids,) = params["remote_block_ids"]
        assert len(remote_block_ids) == cdiv(num_tokens + TAIL_TOKENS, bs)


def test_local_request_reserves_no_record():
    vllm_config, scheduler = _make(kv_role="kv_producer")
    bs = vllm_config.cache_config.block_size
    request = create_request(block_size=bs, num_tokens=bs * 2)
    scheduler.add_request(request)
    scheduler.schedule()
    assert _num_blocks(scheduler, request) == 2


def _abort(scheduler, request, so):
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.update_from_output(so, create_model_runner_output([]))


def test_record_past_max_model_len_recomputes():
    """A prompt whose record slots would end past max_model_len carries no
    record, as no request holds slots there: D recomputes its last token
    instead of sampling from slots past the request's blocks."""
    max_model_len = 128
    vllm_config, scheduler = _make(max_model_len=max_model_len)
    bs = vllm_config.cache_config.block_size
    for num_tokens, has_record in (
        (max_model_len - TAIL_TOKENS, True),
        (max_model_len - TAIL_TOKENS + 1, False),
        (max_model_len - 1, False),
    ):
        request = create_request(
            block_size=bs,
            num_tokens=num_tokens,
            do_remote_prefill=True,
            num_remote_blocks=max_model_len // bs,
            max_tokens=1,
        )
        scheduler.add_request(request)
        _recv(scheduler, request)
        so = scheduler.schedule()
        rid = request.request_id
        assert so.num_scheduled_tokens[rid] == 1
        assert so.hidden_state_record_req_ids == ({rid} if has_record else None)
        _abort(scheduler, request, so)


def test_prefiller_writes_records_it_reserved():
    """P's worker writes a record in the step that completes the prompt of a
    request that reserved the record's slots: a P/D request whose record fits
    under max_model_len. P computes the whole prompt either way."""
    max_model_len = 128
    vllm_config, scheduler = _make(kv_role="kv_producer", max_model_len=max_model_len)
    bs = vllm_config.cache_config.block_size
    budget = vllm_config.scheduler_config.max_num_batched_tokens
    for num_tokens, do_remote_decode, has_record in (
        (max_model_len - TAIL_TOKENS, True, True),
        (max_model_len - 1, True, False),
        (bs * 2, False, False),
    ):
        request = create_request(
            block_size=bs, num_tokens=num_tokens, do_remote_decode=do_remote_decode
        )
        scheduler.add_request(request)
        rid = request.request_id
        # Chunked prefill: the record comes with the last chunk only.
        for start in range(0, num_tokens, budget):
            so = scheduler.schedule()
            assert so.num_scheduled_tokens[rid] == min(budget, num_tokens - start)
            last = start + budget >= num_tokens
            assert so.hidden_state_record_req_ids == (
                {rid} if has_record and last else None
            )
            if not last:
                # A partial prefill samples no token.
                out = create_model_runner_output([request])
                out.sampled_token_ids = [[]]
                scheduler.update_from_output(so, out)
        reserved = TAIL_TOKENS if has_record else 0
        assert _num_blocks(scheduler, request) == cdiv(num_tokens + reserved, bs)
        _abort(scheduler, request, so)


def test_bidirectional_history_load_reserves_no_record():
    """A prefiller pulling a conversation's history from the decoder loads no
    record: it registers only the blocks the decoder hands over, then reserves
    the record's slots for the forward that completes the new prompt."""
    vllm_config, scheduler = _make(
        kv_role="kv_producer",
        extra_config={"bidirectional_kv_xfer": True, "kv_recompute_threshold": 0},
    )
    bs = vllm_config.cache_config.block_size
    num_history_blocks = 4
    num_tokens = 8 * bs
    request = create_request(
        block_size=bs, num_tokens=num_tokens, do_remote_decode=True
    )
    assert request.kv_transfer_params is not None
    request.kv_transfer_params.update(
        remote_block_ids=[list(range(num_history_blocks))],
        remote_num_tokens=num_history_blocks * bs,
        remote_engine_id="decode-engine",
        remote_request_id="decode-req",
        remote_host="decode-host",
        remote_port=5678,
    )
    scheduler.add_request(request)
    rid = request.request_id
    so = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    (local_block_ids,) = so.kv_connector_metadata.reqs_to_recv[rid].local_block_ids
    assert len(local_block_ids) == num_history_blocks
    out = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    out.kv_connector_output = KVConnectorOutput(finished_recving={rid})
    scheduler.update_from_output(so, out)
    so = scheduler.schedule()
    assert so.num_scheduled_tokens[rid] == num_tokens - num_history_blocks * bs
    assert so.hidden_state_record_req_ids == {rid}
    assert _num_blocks(scheduler, request) == cdiv(num_tokens + TAIL_TOKENS, bs)


def test_decoder_pull_range_covers_record_slots():
    """NIXL pull pairs blocks of different block sizes by their positions up to
    the last token the remote's blocks hold. Those include the record's slots
    past the prompt: counting only the prompt would pair P's block holding the
    record with D's first prompt block."""
    vllm_config, scheduler = _make()
    bs = vllm_config.cache_config.block_size
    request = create_request(
        block_size=bs, num_tokens=bs, do_remote_prefill=True, num_remote_blocks=2
    )
    assert request.kv_transfer_params is not None
    request.kv_transfer_params["remote_num_tokens"] = bs
    scheduler.add_request(request)
    so = scheduler.schedule()
    remote = so.kv_connector_metadata.reqs_to_recv[request.request_id].remote
    assert remote.num_tokens == bs + TAIL_TOKENS


def test_sample_only_rows_charge_drafter_window():
    """The drafter covers a sample-only row's last `window` prompt positions
    (k for k-module MTP), so the scheduler charges all of them to the input
    budget that sizes the drafter's input buffers."""
    window = 2
    vllm_config, scheduler = _make(num_mtp_lookahead=window, max_num_seqs=64)
    bs = vllm_config.cache_config.block_size
    budget = vllm_config.scheduler_config.max_num_batched_tokens
    requests = [
        create_request(
            request_id=i, block_size=bs, num_tokens=2 * bs + 3, do_remote_prefill=True
        )
        for i in range(budget // window + 8)
    ]
    for request in requests:
        scheduler.add_request(request)
    so = scheduler.schedule()
    assert all(r.status == RequestStatus.WAITING_FOR_REMOTE_KVS for r in requests)
    out = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    out.kv_connector_output = KVConnectorOutput(
        finished_recving={r.request_id for r in requests}
    )
    scheduler.update_from_output(so, out)
    so = scheduler.schedule()
    sample_only = so.hidden_state_record_req_ids
    assert sample_only is not None
    assert len(sample_only) == budget // window
    assert all(so.num_scheduled_tokens[rid] == 1 for rid in sample_only)


def test_record_carrier_group():
    """A full-attention group carries the record if there is one, else a
    sliding-window one; compressed caches cannot, nor draft layers."""
    vllm_config = create_vllm_config()
    common = dict(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
    full = (AttentionSpec(**common), None, None)
    swa = (
        AttentionSpec(**common),
        SlidingWindowManager,
        SlidingWindowManager.config(sliding_window=64),
    )
    rswa = (AttentionSpec(**common), RSWAManager, RSWAManager.config(rswa_window=64))
    compressed = (MLAAttentionSpec(**common, tokens_per_state=4), None, None)

    def carrier(*groups, draft_layers=()):
        layers = resolve_record_layers(
            vllm_config,
            [
                make_kv_cache_group([f"layer{i}"], spec, cls, cfg)
                for i, (spec, cls, cfg) in enumerate(groups)
            ],
            draft_layers,
            None,
        )
        return [name for name, _ in layers]

    assert carrier(swa, full) == ["layer1"]
    assert carrier(compressed, swa) == ["layer1"]
    assert carrier(rswa, swa) == ["layer0"]
    assert carrier(full, swa, draft_layers={"layer0"}) == ["layer1"]
    with pytest.raises(NotImplementedError):
        carrier(compressed)


def test_record_layers_sized_per_layer():
    """The record's slots come from each carrier layer's own size, so layers
    of different head sizes in one group are sized alike by the scheduler and
    the workers, which read the same planned layers."""
    vllm_config = create_vllm_config()
    bs = vllm_config.cache_config.block_size
    group = make_kv_cache_group_from_specs(
        {"layer0": _spec(bs, 32), "layer1": _spec(bs), "layer2": _spec(bs)}
    )
    kv_cache_config = _config(vllm_config, group)
    # (32 + 32) * 2 + 2 * (96 + 96) * 2 bytes per token slot.
    assert sum(size for _, size in kv_cache_config.hidden_state_record_layers) == 896
    assert get_record_tail_tokens(vllm_config, kv_cache_config) == cdiv(3072, 896)


@pytest.mark.parametrize("kv_connector", ["NixlConnector", "MooncakeConnector"])
def test_sliding_window_clip_covers_record_tail(kv_connector):
    """P/D connectors hand over a sliding-window group's last blocks; with the
    handoff they also cover the record's slots past the prompt."""
    vllm_config = create_vllm_config(kv_connector=kv_connector, kv_role="kv_producer")
    bs = vllm_config.cache_config.block_size
    kv_cache_config = _planned(
        vllm_config, make_kv_cache_config(bs, swa_enabled=True, sw_size=128)
    )
    scheduler = create_scheduler(vllm_config, kv_cache_config=kv_cache_config)
    assert scheduler.hidden_state_handoff is not None
    tail = scheduler.hidden_state_handoff.tail_tokens
    # Full group: (16 + 16) * 2 bytes per head, two layers; 3072 stored bytes.
    assert tail == 24
    connector = scheduler.connector
    assert isinstance(connector, (NixlConnector, MooncakeConnector))
    assert connector.connector_scheduler is not None
    blocks_per_sw = connector.connector_scheduler.blocks_per_sw
    assert blocks_per_sw == [0, cdiv(128 - 1 + tail, bs) + 1]


def test_sliding_window_carrier_hands_over_record_blocks():
    """Without a full-attention group, a sliding-window group carries the
    record: P hands over its window's last blocks, through the record's."""
    vllm_config = create_vllm_config(kv_role="kv_producer")
    bs = vllm_config.cache_config.block_size
    window = 2 * bs
    kv_cache_config = _config(
        vllm_config,
        make_kv_cache_group(
            ["layer0", "layer1"],
            _spec(bs),
            SlidingWindowManager,
            SlidingWindowManager.config(sliding_window=window),
        ),
    )
    scheduler = create_scheduler(vllm_config, kv_cache_config=kv_cache_config)
    handoff = scheduler.hidden_state_handoff
    assert handoff is not None and handoff.group_id == 0
    assert handoff.tail_tokens == TAIL_TOKENS
    # End at block_size - 2 so block 1 still holds a live window token and the
    # record spills into block 4, keeping all `n_sw` trailing blocks non-null.
    num_tokens = 3 * bs + bs - 2
    request = create_request(
        block_size=bs, num_tokens=num_tokens, do_remote_decode=True
    )
    scheduler.add_request(request)
    so = scheduler.schedule()
    assert so.num_scheduled_tokens[request.request_id] == num_tokens
    outs = scheduler.update_from_output(
        so, create_model_runner_output([request], use_eos=True)
    )
    params = outs[0].outputs[0].kv_transfer_params
    assert params is not None
    (remote_block_ids,) = params["remote_block_ids"]
    # The window's last blocks, ending with the one holding the record's end.
    n_sw = cdiv(window - 1 + TAIL_TOKENS, bs) + 1
    assert len(remote_block_ids) == n_sw
    blocks = scheduler.kv_cache_manager.get_block_ids(request.request_id)[0]
    last_record_block = (num_tokens + TAIL_TOKENS - 1) // bs
    assert remote_block_ids[-1] == blocks[last_record_block] != 0


@pytest.mark.parametrize("pp_size", [1, 2, 3])
def test_record_layers_of_pipelined_prefiller(pp_size):
    """A prefiller with PP keeps the records in its last stage's layers; a
    decoder configured with the prefiller's PP size reads them there."""
    p_config = create_vllm_config(kv_role="kv_producer")
    p_config.parallel_config.pipeline_parallel_size = pp_size
    d_config = create_vllm_config(
        kv_role="kv_consumer",
        kv_connector_extra_config={
            **HANDOFF,
            "hidden_state_handoff_producer_pp_size": pp_size,
        },
    )
    bs = p_config.cache_config.block_size
    # opt-125m has 12 layers.
    names = [f"model.layers.{i}.self_attn.attn" for i in range(12)]
    groups = [make_kv_cache_group(names, _spec(bs))]
    last_stage = {1: range(12), 2: range(6, 12), 3: range(8, 12)}[pp_size]
    p_layers = resolve_record_layers(
        p_config, groups, (), {names[i] for i in last_stage}
    )
    d_layers = resolve_record_layers(d_config, groups, (), None)
    assert p_layers == d_layers == tuple((names[i], 384) for i in last_stage)


def test_compat_covers_record_layout(monkeypatch):
    """P and D exchange KV only if the decoder reads the records where the
    prefiller writes them: a pipeline partition P sets must be set on D too
    (here 7 + 5 of 12 layers, whose last stage holds as many record slots as
    the default 6 + 6). They must also agree on max_model_len, which decides
    the requests that carry a record."""
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    p_config = create_vllm_config(kv_role="kv_producer")
    p_config.parallel_config.pipeline_parallel_size = 2

    def d_config():
        return create_vllm_config(
            kv_role="kv_consumer",
            kv_connector_extra_config={
                **HANDOFF,
                "hidden_state_handoff_producer_pp_size": 2,
            },
        )

    bs = p_config.cache_config.block_size
    names = [f"model.layers.{i}.self_attn.attn" for i in range(12)]

    def compat(vllm_config, last_stage):
        kv_cache_config = KVCacheConfig(
            num_blocks=1000,
            kv_cache_tensors=[],
            kv_cache_groups=[make_kv_cache_group(names, _spec(bs))],
        )
        as_single_stage(kv_cache_config)
        kv_cache_config.hidden_state_record_layers = resolve_record_layers(
            vllm_config,
            kv_cache_config.kv_cache_groups,
            (),
            None if last_stage is None else {names[i] for i in last_stage},
        )
        return (
            get_record_tail_tokens(vllm_config, kv_cache_config),
            get_hidden_state_handoff_compat(vllm_config, kv_cache_config),
        )

    p_tail, p_compat = compat(p_config, range(7, 12))
    d_tail, d_compat = compat(d_config(), None)
    assert d_tail == p_tail and d_compat != p_compat
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "7,5")
    assert compat(d_config(), None) == (p_tail, p_compat)
    shorter = d_config()
    shorter.model_config.max_model_len -= 1
    assert compat(shorter, None)[1] != p_compat
    assert describe_hidden_state_handoff_mismatch(p_compat, p_compat) is None
    msg = describe_hidden_state_handoff_mismatch("", p_compat)
    assert msg is not None and "off here" in msg


def test_handoff_is_opt_in():
    """The handoff is off unless configured on; configured on with a feature
    it does not support, it is an error."""
    vllm_config = create_vllm_config(kv_connector_extra_config={})
    assert vllm_config.kv_transfer_config is not None
    assert not vllm_config.kv_transfer_config.hidden_state_handoff

    vllm_config = create_vllm_config()
    vllm_config.parallel_config.decode_context_parallel_size = 2
    with pytest.raises(ValueError, match="decode context parallelism"):
        verify_hidden_state_handoff(vllm_config)
