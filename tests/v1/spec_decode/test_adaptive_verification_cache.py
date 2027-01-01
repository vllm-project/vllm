# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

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


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", PROFILE_CACHE_SCHEMA_VERSION - 1),
        ("factors", {}),
        ("fingerprint", "wrong"),
        ("draft_curve", []),
        ("draft_curve", [[True, 1.0]]),
        ("draft_curve", [[1, 1.0], [1, 2.0]]),
        ("verify_curve", [[8, 1.0], [4, 2.0]]),
        ("verify_curve", [[1, 0.0]]),
        ("verify_curve", [[1, float("inf")]]),
        ("kv_cost_ms_per_token", None),
        ("kv_cost_ms_per_token", False),
        ("kv_cost_ms_per_token", -0.001),
        ("kv_cost_ms_per_token", float("nan")),
    ],
)
def test_profile_cache_rejects_invalid_payload_with_valid_checksum(
    tmp_path, field, value
) -> None:
    factors = _factors()
    save_profile_cache(factors, _curves(), str(tmp_path))
    path = _cache_path(profile_cache_fingerprint(factors), str(tmp_path))
    with open(path) as file:
        payload = json.load(file)
    payload.pop("checksum")
    payload[field] = value
    payload["checksum"] = _digest(payload)
    with open(path, "w") as file:
        json.dump(payload, file)

    assert load_profile_cache(factors, str(tmp_path)) is None


def test_failed_atomic_replace_preserves_previous_profile(tmp_path, monkeypatch):
    factors = _factors()
    draft, verify, _ = _curves()
    previous = (draft, verify, 0.0)
    save_profile_cache(factors, previous, str(tmp_path))

    replace = Mock(side_effect=OSError("disk full"))
    monkeypatch.setattr("os.replace", replace)
    save_profile_cache(factors, _curves(), str(tmp_path))

    replace.assert_called_once()
    assert load_profile_cache(factors, str(tmp_path)) == previous
    assert not list(tmp_path.rglob("*.tmp.*"))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_reqs", 3),
        ("num_target_tokens", 7),
        ("full_cudagraph", False),
        ("forward_ms", 2.0),
        ("forward_ms", float("nan")),
        ("drafter_ms", float("inf")),
        ("drafter_ms", 0.0),
        ("drafter_ms", 2.01),
    ],
)
def test_profile_sentinel_rejects_one_bad_replay(field, value):
    sample = SimpleNamespace(
        num_kv_tokens=10000,
        forward_ms=12.5,
        drafter_ms=0.8,
        num_target_tokens=8,
        num_reqs=4,
        full_cudagraph=True,
    )
    bad = SimpleNamespace(**{**vars(sample), field: value})
    assert validate_profile_sentinel([sample, sample], _curves())
    assert not validate_profile_sentinel([sample, bad], _curves())
    assert not validate_profile_sentinel([bad, sample], _curves())


@pytest.fixture
def profile_runner(tmp_path, monkeypatch):
    return _make_profile_runner(tmp_path, monkeypatch)


def _make_profile_runner(tmp_path, monkeypatch, tp=None):
    from contextlib import contextmanager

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
    tp = tp or SimpleNamespace(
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

    @contextmanager
    def collect():
        start = len(samples)
        timings = []
        yield timings
        timings.extend(samples[start:])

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
        device=getattr(tp, "device", "cpu"),
        _dummy_run=dummy_run,
        step_timing=SimpleNamespace(collect=collect),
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
            tensor_parallel_size=tp.world_size,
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

    return SimpleNamespace(profile=profile, runner=runner, samples=samples, tp=tp)


def test_profile_cache_cold_and_warm_start(tmp_path, profile_runner):
    profile = profile_runner.profile
    samples = profile_runner.samples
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


def test_profile_cache_invalidates_on_kv_resize(profile_runner):
    profile = profile_runner.profile
    config = profile_runner.runner.kv_cache_config
    assert profile() == 50
    config.num_blocks *= 2
    assert profile() == 50
    assert profile() == 2
    config.num_blocks //= 2
    assert profile() == 2


def test_profile_cache_requires_resolved_revision(tmp_path, profile_runner):
    profile_runner.runner.model_config.hf_config._commit_hash = None
    assert profile_runner.profile() == 50
    assert not list(tmp_path.rglob("*.json"))


def test_profile_cache_requires_tp_consensus(tmp_path, profile_runner):
    profile = profile_runner.profile
    tp = profile_runner.tp
    tp.world_size = profile_runner.runner.parallel_config.tensor_parallel_size = 2

    # Only the local rank agrees with the fingerprint.
    assert profile() == 50
    assert not list(tmp_path.rglob("*.json"))

    # Both ranks agree on the fingerprint and populate the cache.
    tp.all_reduce = lambda local: local * 2
    assert profile() == 50
    assert profile() == 2

    # The peer accepts the fingerprint but rejects the sentinel.
    peer_votes = iter([1, 0])
    tp.all_reduce = lambda local: local + next(peer_votes)
    assert profile() == 52
    tp.all_reduce = lambda local: local * 2
    assert profile() == 2


def test_disabled_cache_skips_existing_entry(tmp_path, profile_runner, monkeypatch):
    profile = profile_runner.profile
    assert profile() == 50
    (path,) = tmp_path.rglob("*.json")
    monkeypatch.setattr(
        "vllm.envs.VLLM_ENABLE_ADAPTIVE_VERIFICATION_PROFILE_CACHE", False
    )
    assert profile() == 50
    path.unlink()
    assert profile() == 50
    assert not path.exists()


def test_stale_timing_triggers_recalibration_and_replacement(tmp_path, profile_runner):
    profile = profile_runner.profile
    assert profile() == 50
    (path,) = tmp_path.rglob("*.json")
    factors = json.loads(path.read_text())["factors"]
    original = load_profile_cache(factors, str(tmp_path))
    assert original is not None
    draft, verify, _ = original
    save_profile_cache(factors, (draft, verify, 0.0), str(tmp_path))

    assert profile() == 52
    assert load_profile_cache(factors, str(tmp_path)) == original
    assert profile() == 2


def _cuda_cache_worker(rank, world_size, tmp_path):
    from dataclasses import replace
    from datetime import timedelta

    import torch.distributed as dist

    from vllm.distributed.parallel_state import GroupCoordinator

    torch.accelerator.set_device_index(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{tmp_path / 'store'}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    tp = GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=rank,
        torch_distributed_backend="nccl",
        use_device_communicator=True,
        group_name="profile_cache",
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            case = _make_profile_runner(tmp_path, patch, tp)
            assert case.profile() == 50
            assert case.profile() == 2

            # Only one rank sees a stale timing. Every rank must recalibrate.
            run = case.runner._dummy_run

            def slow_probe(**kwargs):
                run(**kwargs)
                if rank == world_size - 1 and len(case.samples) == 1:
                    case.samples[-1] = replace(case.samples[-1], drafter_ms=100.0)

            case.runner._dummy_run = slow_probe
            assert case.profile() == 52
            case.runner._dummy_run = run
            assert case.profile() == 2
    finally:
        tp.destroy()
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_cuda_profile_cache_rejects_one_rank_outlier(tmp_path, world_size):
    if not torch.cuda.is_available() or torch.accelerator.device_count() < world_size:
        pytest.skip(f"requires {world_size} CUDA GPUs")
    torch.multiprocessing.spawn(
        _cuda_cache_worker, args=(world_size, tmp_path), nprocs=world_size
    )
