# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import queue
import time
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.device_communicators.shm_broadcast import (
    MessageQueue,
    SpinCondition,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    frontend_block_hashes,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.engine import EngineCoreRequest, PrefixHashConfig
from vllm.v1.engine.core_client import (
    MPClient,
    _build_prompt_block_hasher,
)
from vllm.v1.request import Request


def test_mp_client_prepare_add_request_computes_matching_block_hashes(
    monkeypatch,
):
    saved_none_hash = getattr(kv_cache_utils, "NONE_HASH", None)
    try:
        hash_fn = get_hash_fn_by_name("sha256")
        init_none_hash(hash_fn)
        cfg = PrefixHashConfig(
            hash_algo="sha256",
            hash_block_size=16,
            none_hash=kv_cache_utils.NONE_HASH,
            num_lookahead_tokens=0,
        )
        client = object.__new__(MPClient)
        client._prefix_hash_config = cfg
        client._prompt_block_hasher = _build_prompt_block_hasher(cfg)
        client._prompt_block_hashers = {}

        req = EngineCoreRequest(
            request_id="req-1",
            prompt_token_ids=list(range(40)),
            mm_features=None,
            sampling_params=SamplingParams(),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt="salt-1",
            data_parallel_rank=None,
        )
        prepared = client._prepare_add_request(req)
        assert prepared.block_hashes is not None
        assert len(prepared.block_hashes) == 2

        engine_hasher = get_request_block_hasher(16, hash_fn, 0)
        ref = Request.from_engine_core_request(req, engine_hasher, None)
        validated = frontend_block_hashes(prepared, cfg)
        assert validated == ref.block_hashes
    finally:
        if saved_none_hash is None:
            monkeypatch.delattr(kv_cache_utils, "NONE_HASH", raising=False)
        else:
            monkeypatch.setattr(
                kv_cache_utils, "NONE_HASH", saved_none_hash, raising=False
            )


def test_mp_client_uses_engine_none_hash_and_per_dp_rank_hashers(monkeypatch):
    hash_fn = get_hash_fn_by_name("xxhash")
    # Frontend process has a different global NONE_HASH than either engine.
    frontend_global = BlockHash(hash_fn("frontend-seed"))
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", frontend_global, raising=False)

    rank0_none_hash = BlockHash(hash_fn("engine-rank-0-seed"))
    rank1_none_hash = BlockHash(hash_fn("engine-rank-1-seed"))
    assert rank0_none_hash != frontend_global
    assert rank1_none_hash != rank0_none_hash

    cfg0 = PrefixHashConfig(
        hash_algo="xxhash",
        hash_block_size=16,
        none_hash=rank0_none_hash,
        num_lookahead_tokens=0,
    )
    cfg1 = PrefixHashConfig(
        hash_algo="xxhash",
        hash_block_size=16,
        none_hash=rank1_none_hash,
        num_lookahead_tokens=0,
    )
    client = object.__new__(MPClient)
    client._prefix_hash_config = cfg0
    client._prompt_block_hasher = _build_prompt_block_hasher(cfg0)
    client._prefix_hash_configs = {0: cfg0, 1: cfg1}
    client._prompt_block_hashers = {
        0: _build_prompt_block_hasher(cfg0),
        1: _build_prompt_block_hasher(cfg1),
    }

    # Building hashers must not overwrite global NONE_HASH.
    current_none_hash = kv_cache_utils.NONE_HASH
    assert current_none_hash == frontend_global

    req = EngineCoreRequest(
        request_id="req-dp",
        prompt_token_ids=list(range(32)),
        mm_features=None,
        sampling_params=SamplingParams(),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    prep0 = client._prepare_add_request(req, engine=(0).to_bytes(2, "little"))
    prep1 = client._prepare_add_request(req, engine=(1).to_bytes(2, "little"))

    ref0 = Request.from_engine_core_request(
        req,
        get_request_block_hasher(16, hash_fn, 0, none_hash=rank0_none_hash),
        None,
    )
    ref1 = Request.from_engine_core_request(
        req,
        get_request_block_hasher(16, hash_fn, 0, none_hash=rank1_none_hash),
        None,
    )
    assert frontend_block_hashes(prep0, cfg0) == ref0.block_hashes
    assert frontend_block_hashes(prep1, cfg1) == ref1.block_hashes
    assert prep0.block_hashes != prep1.block_hashes


def test_mp_client_hashes_mixed_prompt_embeds_matching_request():
    hash_fn = get_hash_fn_by_name("sha256")
    engine_none_hash = BlockHash(hash_fn("mixed-embeds-seed"))
    cfg = PrefixHashConfig(
        hash_algo="sha256",
        hash_block_size=16,
        none_hash=engine_none_hash,
        num_lookahead_tokens=0,
    )
    client = object.__new__(MPClient)
    client._prefix_hash_config = cfg
    client._prompt_block_hasher = _build_prompt_block_hasher(cfg)
    client._prompt_block_hashers = {}

    # Positions with prompt_is_token_ids=False carry sentinel token IDs that
    # Request.__init__ zeroes before block hashing.
    prompt_token_ids = [999 if i % 3 == 0 else i + 10 for i in range(32)]
    prompt_is_token_ids = [i % 3 != 0 for i in range(32)]
    prompt_embeds = torch.arange(32 * 4, dtype=torch.float32).reshape(32, 4)

    req = EngineCoreRequest(
        request_id="req-mixed",
        prompt_token_ids=prompt_token_ids,
        prompt_embeds=prompt_embeds,
        prompt_is_token_ids=prompt_is_token_ids,
        mm_features=None,
        sampling_params=SamplingParams(),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    prepared = client._prepare_add_request(req)
    ref = Request.from_engine_core_request(
        req,
        get_request_block_hasher(16, hash_fn, 0, none_hash=engine_none_hash),
        None,
    )
    assert frontend_block_hashes(prepared, cfg) == ref.block_hashes


def test_spin_condition_wait_hooks_run_during_spin_until_readable():
    hook_calls: list[tuple[str, object]] = []
    metadata = [0, 0]

    cond = object.__new__(SpinCondition)
    cond.is_reader = True
    cond.last_read = time.monotonic()
    cond.last_notify_poll = cond.last_read
    cond.busy_loop_s = 10.0

    @contextlib.contextmanager
    def get_metadata(idx):
        yield metadata

    reader = SimpleNamespace(
        _is_remote_reader=False,
        _pending_overflow=False,
        _spin_condition=cond,
        local_reader_rank=0,
        current_idx=0,
        buffer=SimpleNamespace(get_metadata=get_metadata),
    )

    def on_wait(c):
        hook_calls.append(("wait", c))
        if len(hook_calls) >= 2:
            metadata[0] = 1

    def on_read(c):
        hook_calls.append(("read", c))

    SpinCondition.register_wait_hooks(on_wait=on_wait, on_read=on_read)
    try:
        MessageQueue.spin_until_readable(reader, [], time.monotonic() + 5.0)
        assert hook_calls == [("wait", cond), ("wait", cond)]

        # SpinCondition.wait() and record_read() invoke hooks directly too.
        hook_calls.clear()
        cond.wait()
        cond.record_read()
        assert hook_calls == [("wait", cond), ("read", cond)]
    finally:
        SpinCondition.unregister_wait_hooks(on_wait=on_wait, on_read=on_read)


def test_spin_condition_wait_hooks_stop_when_pending_arrives():
    calls = 0
    metadata = [0, 0]
    pending: list[int] = []
    cond = object.__new__(SpinCondition)
    cond.is_reader = True
    # Even if cond would be in idle mode, spin_until_readable must not block
    # in poller.poll() and must notice pending immediately on the next check.
    cond.last_read = 0.0
    cond.busy_loop_s = 0.0
    cond.poller = SimpleNamespace(
        poll=lambda **kwargs: pytest.fail("spin_until_readable must not poll ZMQ")
    )

    @contextlib.contextmanager
    def get_metadata(idx):
        yield metadata

    reader = SimpleNamespace(
        _is_remote_reader=False,
        _pending_overflow=False,
        _spin_condition=cond,
        local_reader_rank=0,
        current_idx=0,
        buffer=SimpleNamespace(get_metadata=get_metadata),
    )

    def on_wait(c):
        nonlocal calls
        calls += 1
        pending.append(1)

    SpinCondition.register_wait_hooks(on_wait=on_wait)
    try:
        MessageQueue.spin_until_readable(reader, pending, time.monotonic() + 5.0)
        assert calls == 1
        assert pending == [1]
    finally:
        SpinCondition.unregister_wait_hooks(on_wait=on_wait)


def test_engine_core_proc_init_and_idle_hooks():
    from vllm.v1.engine.core import EngineCoreProc

    seen: list[tuple[str, object]] = []

    def on_init(proc):
        seen.append(("init", proc))

    def on_idle(proc):
        seen.append(("idle", proc))
        # Enqueue an item so the blocking input_queue.get() unblocks cleanly.
        proc.input_queue.put_nowait(("item",))

    handled: list[tuple[object, ...]] = []
    proc = object.__new__(EngineCoreProc)
    proc._deferred_inputs = []
    proc.input_queue = queue.Queue()
    proc.aborts_queue = queue.Queue()
    proc.process_input_queue_block = True
    proc._reported_idle = False
    proc._notify_idle_state_callbacks = lambda: None
    proc._report_idle = lambda idle: None
    proc.has_work = lambda: bool(handled)
    proc.is_running = lambda: True
    proc._handle_client_request = lambda *args: handled.append(args)

    EngineCoreProc.register_init_hook(on_init)
    EngineCoreProc.register_idle_hook(on_idle)
    try:
        assert on_init in EngineCoreProc._init_hooks
        assert on_idle in EngineCoreProc._idle_hooks
        proc._process_input_queue()
        assert seen == [("idle", proc)]
        assert handled == [("item",)]
    finally:
        EngineCoreProc.unregister_init_hook(on_init)
        EngineCoreProc.unregister_idle_hook(on_idle)
        assert on_init not in EngineCoreProc._init_hooks
        assert on_idle not in EngineCoreProc._idle_hooks
