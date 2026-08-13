# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

from vllm.v1.worker.adaptive_verification_profile_cache import (
    PROFILE_CACHE_SCHEMA_VERSION,
    CachedCurves,
    _cache_path,
    _digest,
    load_profile_cache,
    profile_cache_fingerprint,
    save_profile_cache,
    validate_profile_sentinel,
)


def _factors() -> dict:
    return {
        "schema": PROFILE_CACHE_SCHEMA_VERSION,
        "model": {"revision": "abc"},
        "hardware": {"sm": "12.1"},
        "profile": {"k": 5, "capture_sizes": [1, 8]},
    }


def _curves() -> CachedCurves:
    return [(1, 0.5), (4, 0.8)], [(1, 1.25), (8, 2.5)], 0.001


def test_profile_cache_exact_round_trip(tmp_path) -> None:
    factors = _factors()
    curves = _curves()

    save_profile_cache(factors, curves, str(tmp_path))

    assert load_profile_cache(factors, str(tmp_path)) == curves
    changed = {**factors, "profile": {**factors["profile"], "k": 4}}
    assert load_profile_cache(changed, str(tmp_path)) is None


def test_profile_cache_rejects_corruption(tmp_path) -> None:
    factors = _factors()
    save_profile_cache(factors, _curves(), str(tmp_path))
    path = _cache_path(profile_cache_fingerprint(factors), str(tmp_path))
    with open(path) as file:
        payload = json.load(file)
    payload["draft_curve"][0][1] = 999.0
    with open(path, "w") as file:
        json.dump(payload, file)

    assert load_profile_cache(factors, str(tmp_path)) is None


def test_profile_cache_rejects_other_schema_version(tmp_path) -> None:
    factors = _factors()
    save_profile_cache(factors, _curves(), str(tmp_path))
    path = _cache_path(profile_cache_fingerprint(factors), str(tmp_path))
    with open(path) as file:
        payload = json.load(file)
    payload.pop("checksum")
    payload["schema"] = PROFILE_CACHE_SCHEMA_VERSION - 1
    payload["checksum"] = _digest(payload)
    with open(path, "w") as file:
        json.dump(payload, file)

    assert load_profile_cache(factors, str(tmp_path)) is None


def test_profile_sentinel_requires_matching_graph_points() -> None:
    samples = [
        SimpleNamespace(
            num_kv_tokens=10000,
            forward_ms=12.0,
            drafter_ms=0.75,
            num_target_tokens=8,
            num_reqs=4,
            full_cudagraph=True,
        ),
        SimpleNamespace(
            num_kv_tokens=10000,
            forward_ms=12.2,
            drafter_ms=0.70,
            num_target_tokens=8,
            num_reqs=4,
            full_cudagraph=True,
        ),
    ]
    assert validate_profile_sentinel(samples, _curves())
    assert not validate_profile_sentinel(
        [*samples[:1], SimpleNamespace(**{**vars(samples[1]), "forward_ms": 2.0})],
        _curves(),
    )
    assert not validate_profile_sentinel(
        [
            *samples[:1],
            SimpleNamespace(**{**vars(samples[1]), "full_cudagraph": False}),
        ],
        _curves(),
    )


def test_profile_cache_cold_and_warm_start(tmp_path, monkeypatch):
    from contextlib import nullcontext

    import pytest

    from vllm.distributed import parallel_state
    from vllm.v1.worker import adaptive_verification_profile_cache as cache
    from vllm.v1.worker.gpu.async_utils import StepTimingSample
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av

    monkeypatch.setattr(cache.envs, "VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(
        cache.envs, "VLLM_ENABLE_ADAPTIVE_VERIFICATION_PROFILE_CACHE", True
    )
    monkeypatch.setattr(
        cache.envs, "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN", 8192
    )
    monkeypatch.setattr(
        cache,
        "current_platform",
        SimpleNamespace(
            get_device_name=lambda: "test",
            get_device_capability=lambda: None,
            get_device_total_memory=lambda: 1024,
        ),
    )
    tp = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        broadcast_object=lambda obj, src: obj,
        all_reduce=lambda x: x,
    )
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp)
    monkeypatch.setattr(av, "get_tp_group", lambda: tp)
    manager = av.AdaptiveVerificationManager.__new__(av.AdaptiveVerificationManager)
    manager.num_speculative_steps = 3
    manager.req_states = SimpleNamespace(max_num_batched_tokens=32, max_num_reqs=8)
    samples = []

    def dummy_run(*, num_tokens, num_reqs, context_len, skip_eplb):
        assert skip_eplb
        kv = num_reqs * context_len + num_tokens
        samples.append(
            StepTimingSample(
                forward_ms=2.0 + kv * 0.001,
                drafter_ms=1.0,
                num_target_tokens=num_tokens,
                num_reqs=num_reqs,
                full_cudagraph=num_tokens <= 16,
                num_kv_tokens=kv,
            )
        )

    group = SimpleNamespace(
        backend=SimpleNamespace(get_name=lambda: "test"),
        kv_cache_spec={"block_size": 16},
    )
    runner = SimpleNamespace(
        adaptive_verification=manager,
        device="cpu",
        _dummy_run=dummy_run,
        step_timing=SimpleNamespace(collect=lambda: nullcontext(samples)),
        attn_groups=[[group]],
        kv_cache_config=SimpleNamespace(num_blocks=128),
        kv_cache_dtype="auto",
        model=None,
        get_draft_model=lambda: None,
        model_config=SimpleNamespace(
            model="test/model",
            revision=None,
            code_revision=None,
            tokenizer_revision=None,
            max_model_len=16384,
            hf_config=SimpleNamespace(to_dict=dict, _commit_hash="abc"),
        ),
        vllm_config=SimpleNamespace(
            compile_factors=lambda: {"model": "test"},
            kernel_config=SimpleNamespace(moe_backend="auto", linear_backend="auto"),
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=32),
        compilation_config=SimpleNamespace(cudagraph_mode="FULL"),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )

    def profile(provisional=False):
        samples.clear()
        manager.kv_cost_ms_per_token = 0.0
        cache.initialize_adaptive_verification_profile(
            runner, [4, 8, 16], provisional=provisional
        )
        assert manager.kv_cost_ms_per_token == pytest.approx(0.001)
        return len(samples)

    assert profile(provisional=True) == 50
    assert not list(tmp_path.rglob("*.json"))
    assert profile() == 50
    (path,) = tmp_path.rglob("*.json")
    assert profile() == 2
    assert all(s.num_reqs == 4 and s.num_target_tokens == 16 for s in samples)
    assert profile(provisional=True) == 50
    for invalid in ("9" * 5000, "[" * 3000 + "]" * 3000):
        path.write_text(invalid)
        assert profile() == 50
        assert profile() == 2
