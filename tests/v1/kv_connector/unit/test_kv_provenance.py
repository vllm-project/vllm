# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV a connector loads under a `KVProvenance` is prefix-cached only for
requests with the same provenance, never for native requests."""

from itertools import count

import pytest

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVProvenance
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.request import Request, RequestStatus

from .utils import (
    EOS_TOKEN_ID,
    MockKVConnector,
    create_model_runner_output,
    create_scheduler,
    create_vllm_config,
)

BLOCK_SIZE = 16
NUM_LOADED_TOKENS = 4 * BLOCK_SIZE
PROMPT = list(range(100, 101 + NUM_LOADED_TOKENS))
_request_ids = count()


class TaggedKVConnector(MockKVConnector):
    """Loads `num_tokens` tokens of KV under the `provenance` a request sends,
    in `kv_transfer_params[name]` if this connector has a `name`. The tests
    check what the scheduler caches, so its worker side copies no KV."""

    def _params(self, request: Request) -> dict:
        params = request.kv_transfer_params or {}
        name = self._kv_transfer_config.kv_connector_extra_config.get("name")
        return params.get(name, {}) if name else params

    def get_kv_provenance(self, request: Request) -> KVProvenance | None:
        params = self._params(request)
        sampling_params = request.sampling_params
        seed = params.get("reject_seed")
        if seed is not None and sampling_params and sampling_params.seed == seed:
            raise RuntimeError("the connector rejects the request")
        tag = params.get("provenance")
        return None if tag is None else KVProvenance(tag)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        num_tokens = self._params(request).get("num_tokens", 0)
        num_tokens = max(num_tokens - num_computed_tokens, 0)
        return num_tokens, num_tokens > 0 and self.config.is_async


KVConnectorFactory.register_connector(
    TaggedKVConnector.__name__, __name__, TaggedKVConnector.__name__
)


def _make_request(
    scheduler, params=None, cache_salt=None, block_hashes=None, block_hasher=None
):
    """A request for `PROMPT`, created the way the engine core creates it."""
    init_none_hash(sha256)
    sampling_params = SamplingParams(
        max_tokens=4, extra_args={"kv_transfer_params": params}
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    return Request(
        request_id=f"request-{next(_request_ids)}",
        prompt_token_ids=PROMPT,
        sampling_params=sampling_params,
        pooling_params=None,
        cache_salt=cache_salt,
        block_hasher=block_hasher or get_request_block_hasher(BLOCK_SIZE, sha256),
        block_hashes=block_hashes,
        kv_connector=scheduler.connector,
    )


def _schedule(scheduler, request: Request):
    output = scheduler.schedule()
    if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
        scheduler.update_from_output(
            output,
            create_model_runner_output([], finished_recving={request.request_id}),
        )
        output = scheduler.schedule()
    return output


def _num_prefix_hit_tokens(scheduler, request: Request, preempt=False) -> int:
    """Run a request to completion; return the prompt tokens it did not prefill
    (local and external prefix-cache hits). With `preempt`, the request is
    preempted after its first step and resumes."""
    scheduler.add_request(request)
    output = _schedule(scheduler, request)
    num_prefilled = output.num_scheduled_tokens[request.request_id]
    if preempt:
        scheduler.update_from_output(output, create_model_runner_output([request]))
        scheduler.running.remove(request)
        scheduler._preempt_request(request, 0.0)
        output = _schedule(scheduler, request)
    scheduler.update_from_output(
        output, create_model_runner_output([request], use_eos=True)
    )
    assert request.is_finished()
    return request.num_prompt_tokens - num_prefilled


def _kv_config(kv_connector="TaggedKVConnector", **extra_config):
    return create_vllm_config(
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=1024,
        kv_connector=kv_connector,
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("is_async", [False, True])
def test_loaded_kv_is_reused_only_under_its_provenance(is_async: bool):
    scheduler = create_scheduler(_kv_config(matched_tokens=0, is_async=is_async))

    def num_hits(params=None, cache_salt=None):
        request = _make_request(scheduler, params, cache_salt)
        return _num_prefix_hit_tokens(scheduler, request)

    # The loading request is preempted once and resumes under its tag.
    loaded = {"num_tokens": NUM_LOADED_TOKENS, "provenance": "translated:a"}
    request = _make_request(scheduler, loaded)
    assert _num_prefix_hit_tokens(scheduler, request, preempt=True) == (
        NUM_LOADED_TOKENS
    )

    # Native requests, a client salt equal to the tag and another tag must
    # not hit the loaded blocks.
    assert num_hits() == 0
    assert num_hits(cache_salt="translated:a") == 0
    assert num_hits({"provenance": "b"}) == 0

    # Hashes a frontend computed without the tag are kept for an untagged
    # request and recomputed for a tagged one, which then reuses the loaded
    # blocks from the prefix cache, without a load.
    frontend_hashes = [BlockHash(bytes([i]) * 32) for i in range(4)]
    request = _make_request(scheduler, block_hashes=list(frontend_hashes))
    assert request.block_hashes == frontend_hashes
    request = _make_request(
        scheduler, {"provenance": "translated:a"}, block_hashes=list(frontend_hashes)
    )
    assert request.block_hashes[0] != frontend_hashes[0]
    assert _num_prefix_hit_tokens(scheduler, request) == NUM_LOADED_TOKENS


@pytest.mark.cpu_test
def test_tagged_prompt_is_hashed_in_one_pass():
    scheduler = create_scheduler(_kv_config(matched_tokens=0, is_async=False))
    hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
    num_passes = 0

    def counting_hasher(request: Request) -> list[BlockHash]:
        nonlocal num_passes
        num_passes += 1
        return hasher(request)

    request = _make_request(
        scheduler, {"provenance": "t"}, block_hasher=counting_hasher
    )
    assert request.kv_provenance == "t"
    assert num_passes == 1


@pytest.mark.cpu_test
def test_multi_connector_keys_a_request_under_every_declared_provenance():
    children = [
        {
            "kv_connector": "TaggedKVConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "name": name,
                "matched_tokens": 0,
                "is_async": False,
            },
        }
        for name in ("a", "b")
    ]
    scheduler = create_scheduler(_kv_config("MultiConnector", connectors=children))

    def num_hits(params=None):
        request = _make_request(scheduler, params)
        return _num_prefix_hit_tokens(scheduler, request)

    # "a" declares a provenance but holds no KV; "b" loads the request's KV.
    a, b = {"provenance": "ta"}, {"provenance": "tb"}
    assert num_hits({"a": a, "b": b | {"num_tokens": NUM_LOADED_TOKENS}}) == (
        NUM_LOADED_TOKENS
    )
    for params in (None, {"a": a}, {"b": b}):
        assert num_hits(params) == 0
    assert num_hits({"a": a, "b": b}) == NUM_LOADED_TOKENS

    # The declared tags are keyed as one sorted json list, so a lone tag that
    # spells another set of tags does not share that set's blocks.
    assert _make_request(scheduler, {"a": a, "b": a}).kv_provenance == '["ta"]'
    assert _make_request(scheduler, {"a": a, "b": b}).kv_provenance == '["ta", "tb"]'
    lone = {"provenance": '["tc", "td"]', "num_tokens": NUM_LOADED_TOKENS}
    assert num_hits({"a": lone}) == NUM_LOADED_TOKENS
    assert num_hits({"a": {"provenance": "tc"}, "b": {"provenance": "td"}}) == 0


@pytest.mark.cpu_test
@pytest.mark.parametrize("tag", ["", 1])
def test_request_creation_rejects_an_invalid_provenance(tag):
    scheduler = create_scheduler(_kv_config(matched_tokens=0, is_async=False))
    with pytest.raises(ValueError, match="KVProvenance tag"):
        _make_request(scheduler, {"provenance": tag})


def test_llm_native_request_misses_kv_loaded_under_a_provenance(monkeypatch):
    # Keep the engine in this process, where the test connector is registered.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    llm = LLM(
        model="facebook/opt-125m",
        block_size=BLOCK_SIZE,
        enable_prefix_caching=True,
        enforce_eager=True,
        gpu_memory_utilization=0.3,
        max_model_len=512,
        kv_transfer_config=KVTransferConfig(
            kv_connector="TaggedKVConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"matched_tokens": 0, "is_async": False},
        ),
    )

    def num_cached_tokens(kv_transfer_params: dict | None = None, n: int = 1) -> int:
        params = SamplingParams(
            max_tokens=1,
            n=n,
            seed=0,
            extra_args={"kv_transfer_params": kv_transfer_params},
        )
        (output,) = llm.generate([{"prompt_token_ids": PROMPT}], params, use_tqdm=False)
        assert output.num_cached_tokens is not None
        return output.num_cached_tokens

    loaded = {"num_tokens": NUM_LOADED_TOKENS, "provenance": "translated:a"}
    assert num_cached_tokens(loaded) == NUM_LOADED_TOKENS
    assert num_cached_tokens() == 0
    # A request the connector rejects while it is created leaves no state
    # behind: an invalid tag, and the second of two children (seed 0 + 1) after
    # the first one reached the engine core.
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient)
    with pytest.raises(ValueError, match="KVProvenance tag"):
        num_cached_tokens({"provenance": ""})
    with pytest.raises(RuntimeError, match="connector rejects"):
        num_cached_tokens({"provenance": "t", "reject_seed": 1}, n=2)
    assert not llm.llm_engine.has_unfinished_requests()
    assert not llm.llm_engine.output_processor.parent_requests
    assert not client.engine_core.scheduler.has_unfinished_requests()
    assert num_cached_tokens({"provenance": "translated:a"}) == NUM_LOADED_TOKENS

    # The engine core recomputes the hashes a frontend sent for a tagged prompt.
    def engine_core_request(params, block_hashes=None) -> EngineCoreRequest:
        return EngineCoreRequest(
            request_id=f"request-{next(_request_ids)}",
            prompt_token_ids=PROMPT,
            mm_features=None,
            sampling_params=SamplingParams(extra_args={"kv_transfer_params": params}),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            block_hashes=block_hashes,
        )

    native, _ = client.engine_core.preprocess_add_request(engine_core_request(None))
    tagged, _ = client.engine_core.preprocess_add_request(
        engine_core_request({"provenance": "translated:a"}, list(native.block_hashes))
    )
    assert tagged.block_hashes[0] != native.block_hashes[0]
