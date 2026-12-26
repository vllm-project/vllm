# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import time
from types import SimpleNamespace

from vllm.distributed.device_communicators.shm_broadcast import (
    REMOTE_POLL_WAIT_MS,
    MessageQueue,
    SpinCondition,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import (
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
    saved_none_hash = kv_cache_utils.NONE_HASH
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

        req = EngineCoreRequest(
            request_id="req-1",
            prompt_token_ids=list(range(40)),
            mm_features=None,
            sampling_params=SamplingParams(),
            pooling_params=None,
            eos_token_id=None,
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
        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", saved_none_hash)


def test_spin_condition_wait_hooks_run_during_spin_until_readable():
    waits: list[int | None] = []
    hook_calls: list[str] = []
    metadata = [0, 0]

    class _Cond:
        def wait(self, timeout_ms=None):
            waits.append(timeout_ms)
            if len(waits) >= 2:
                metadata[0] = 1

    @contextlib.contextmanager
    def get_metadata(idx):
        yield metadata

    reader = SimpleNamespace(
        _is_remote_reader=False,
        _pending_overflow=False,
        _spin_condition=_Cond(),
        local_reader_rank=0,
        current_idx=0,
        buffer=SimpleNamespace(get_metadata=get_metadata),
    )

    def on_wait(cond):
        hook_calls.append("wait")

    def on_read(cond):
        hook_calls.append("read")

    SpinCondition.register_wait_hooks(on_wait=on_wait, on_read=on_read)
    try:
        MessageQueue.spin_until_readable(reader, [], time.monotonic() + 5.0)
        assert waits == [REMOTE_POLL_WAIT_MS, REMOTE_POLL_WAIT_MS]
    finally:
        SpinCondition.unregister_wait_hooks(on_wait=on_wait, on_read=on_read)


def test_engine_core_proc_init_and_idle_hooks():
    from vllm.v1.engine.core import EngineCoreProc

    seen: list[str] = []

    def on_init(proc):
        seen.append(f"init:{proc}")

    def on_idle(proc):
        seen.append(f"idle:{proc}")

    EngineCoreProc.register_init_hook(on_init)
    EngineCoreProc.register_idle_hook(on_idle)
    try:
        assert on_init in EngineCoreProc._init_hooks
        assert on_idle in EngineCoreProc._idle_hooks
        for hook in list(EngineCoreProc._init_hooks):
            hook("eng")
        for hook in list(EngineCoreProc._idle_hooks):
            hook("eng")
        assert seen == ["init:eng", "idle:eng"]
    finally:
        EngineCoreProc.unregister_init_hook(on_init)
        EngineCoreProc.unregister_idle_hook(on_idle)
