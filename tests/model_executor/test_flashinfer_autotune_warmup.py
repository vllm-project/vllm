# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from inspect import signature
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, call, patch

import pytest
import torch

import vllm.model_executor.warmup.kernel_warmup as warmup
import vllm.utils.flashinfer as fi_utils
from vllm.config import MultiModalConfig
from vllm.config.utils import hash_config, hash_factors
from vllm.model_executor.warmup.flashinfer_autotune_cache import (
    _flashinfer_mm_encoder_autotune_hash,
    get_flashinfer_mm_encoder_autotune_config,
)
from vllm.model_executor.warmup.kernel_warmup import (
    _flashinfer_autotune_token_counts,
    _flashinfer_mm_encoder_autotune_num_items,
    _run_flashinfer_autotune_dummy_runs,
    flashinfer_autotune,
)

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "mode,num_items,tp_size,expected",
    [
        ("data", 1, 2, 0),
        ("data", 3, 2, 2),
        ("data", 4, 2, 4),
        ("data", 1, 4, 0),
        ("data", 3, 1, 3),
        ("weights", 3, 2, 3),
    ],
)
def test_encoder_autotune_dummy_items_balance_rank_shapes(
    mode, num_items, tp_size, expected
):
    """Balance data-mode tuning without exceeding the profiled item count."""
    from vllm.model_executor.models.vision import get_load_balance_assignment

    count = _flashinfer_mm_encoder_autotune_num_items(
        num_items, MultiModalConfig(mm_encoder_tp_mode=mode), tp_size
    )
    assert count == expected
    assert count <= num_items
    if mode == "data" and count:
        _, counts, loads = get_load_balance_assignment([256] * count, tp_size)
        assert min(counts) > 0
        assert len(set(counts)) == len(set(loads)) == 1


def test_encoder_autotune_identity_ignores_ipc():
    assert _flashinfer_mm_encoder_autotune_hash(
        MultiModalConfig(mm_tensor_ipc="torch_shm"), enable_chunked_prefill=True
    ) == _flashinfer_mm_encoder_autotune_hash(
        MultiModalConfig(), enable_chunked_prefill=True
    )


def test_encoder_autotune_identity_tracks_chunked_prefill():
    mm_config = MultiModalConfig()
    chunked = _flashinfer_mm_encoder_autotune_hash(
        mm_config, enable_chunked_prefill=True
    )
    unchunked = _flashinfer_mm_encoder_autotune_hash(
        mm_config, enable_chunked_prefill=False
    )
    assert chunked != unchunked


@pytest.fixture
def encoder_autotune_config(tmp_path):
    from transformers import Qwen2_5_VLConfig

    from vllm.config import DeviceConfig, KernelConfig, ModelConfig, VllmConfig

    Qwen2_5_VLConfig().save_pretrained(tmp_path)
    return VllmConfig(
        model_config=ModelConfig(
            str(tmp_path), skip_tokenizer_init=True, max_model_len=512
        ),
        device_config=DeviceConfig("cpu"),
        kernel_config=KernelConfig(enable_flashinfer_mm_encoder_autotune=True),
    )


@pytest.mark.parametrize("excluded_by", [None, "disabled", "skip_profiling"])
def test_encoder_autotune_eligibility(encoder_autotune_config, excluded_by):
    config = encoder_autotune_config
    mm_config = config.model_config.get_multimodal_config()
    if excluded_by == "disabled":
        config.kernel_config.enable_flashinfer_mm_encoder_autotune = False
    elif excluded_by == "skip_profiling":
        mm_config.skip_mm_profiling = True

    expected = mm_config if excluded_by is None else None
    assert get_flashinfer_mm_encoder_autotune_config(config) is expected


def test_encoder_autotune_processor_cache_capacity_preserves_both_hash_components(
    encoder_autotune_config,
):
    """Processor cache capacity must not change either part of the cache key."""
    config = encoder_autotune_config
    mm_config = config.model_config.get_multimodal_config()
    config_hash = hash_factors(config.compile_factors(include_version=False))
    encoder_hash = _flashinfer_mm_encoder_autotune_hash(
        mm_config, enable_chunked_prefill=True
    )

    assert mm_config.mm_processor_cache_gb > 0
    mm_config.mm_processor_cache_gb = 0
    assert hash_factors(config.compile_factors(include_version=False)) == config_hash
    assert (
        _flashinfer_mm_encoder_autotune_hash(mm_config, enable_chunked_prefill=True)
        == encoder_hash
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"mm_processor_kwargs": {"size": {"longest_edge": 256}}},
        {"limit_per_prompt": {"image": {"count": 1, "width": 256}}},
        {"limit_per_prompt": {"video": {"count": 1, "num_frames": 4}}},
        {"mm_encoder_tp_mode": "data"},
        {"mm_encoder_attn_backend": "TORCH_SDPA"},
        {"video_pruning_rate": 0.5},
    ],
)
def test_encoder_autotune_identity_covers_profiling_inputs(overrides):
    assert _flashinfer_mm_encoder_autotune_hash(
        MultiModalConfig(**overrides), enable_chunked_prefill=True
    ) != _flashinfer_mm_encoder_autotune_hash(
        MultiModalConfig(), enable_chunked_prefill=True
    )


def test_encoder_autotune_identity_tracks_video_pruning_method():
    assert _flashinfer_mm_encoder_autotune_hash(
        MultiModalConfig(video_pruning_rate=0.5, video_pruning_method="evs"),
        enable_chunked_prefill=True,
    ) != _flashinfer_mm_encoder_autotune_hash(
        MultiModalConfig(video_pruning_rate=0.5, video_pruning_method="vidcom2"),
        enable_chunked_prefill=True,
    )


class _FakeMoERunner:
    """Minimal MoERunner stand-in for token-count discovery tests."""

    moe_config: Any


def _make_moe(*, max_deferred_tokens: int = 128, enabled: bool = True):
    """Create a fake MoE layer with a deferred-finalize token limit."""
    moe = _FakeMoERunner()
    moe.moe_config = SimpleNamespace(
        use_deferred_moe_finalize=enabled,
        defer_moe_finalize_max_num_tokens=max_deferred_tokens,
    )
    return moe


def _make_runner(modules, *, max_tokens: int = 8192):
    """Create a runner carrying only the state used by FlashInfer warmup."""
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
        vllm_config=SimpleNamespace(
            model_config=None,
            attention_config=SimpleNamespace(hisparse_config=None),
            parallel_config=SimpleNamespace(
                enable_elastic_ep=False,
                nnodes=1,
                pipeline_parallel_size=1,
                data_parallel_rank=0,
            ),
        ),
        get_model=Mock(
            return_value=SimpleNamespace(modules=Mock(return_value=modules))
        ),
        get_draft_model=Mock(return_value=None),
        _dummy_run=Mock(),
        speculator=None,
    )


def test_flashinfer_autotune_token_counts_include_deferred_moe_limits():
    runner = _make_runner(
        [
            object(),
            _make_moe(max_deferred_tokens=128),
            _make_moe(max_deferred_tokens=128),
            _make_moe(max_deferred_tokens=64, enabled=False),
            _make_moe(max_deferred_tokens=-1),
        ]
    )

    with patch("vllm.model_executor.layers.fused_moe.MoERunner", _FakeMoERunner):
        token_counts = _flashinfer_autotune_token_counts(runner)

    assert token_counts == (8192, 128)


def test_flashinfer_autotune_token_counts_are_bounded_and_deduplicated():
    runner = _make_runner(
        [_make_moe(max_deferred_tokens=4096)],
        max_tokens=32,
    )

    with patch("vllm.model_executor.layers.fused_moe.MoERunner", _FakeMoERunner):
        token_counts = _flashinfer_autotune_token_counts(runner)

    assert token_counts == (32,)


@pytest.mark.parametrize("skip_attn", [False, True])
def test_flashinfer_autotune_uses_token_buckets_for_each_dummy_run(skip_attn):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    runner = _make_runner([])
    dummy_run_signature = signature(GPUModelRunner._dummy_run)
    runner._dummy_run.side_effect = lambda **kwargs: dummy_run_signature.bind(
        None, **kwargs
    )
    max_buckets = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 8192)
    deferred_buckets = (1, 2, 4, 8, 16, 32, 64, 128)

    with (
        patch(
            "vllm.model_executor.warmup.kernel_warmup."
            "_flashinfer_autotune_token_counts",
            return_value=(8192, 128),
        ),
        patch(
            "vllm.utils.flashinfer.flashinfer_get_hybrid_num_tokens_buckets",
            side_effect=(max_buckets, deferred_buckets),
        ) as get_buckets,
        patch("vllm.utils.flashinfer.autotune") as autotune,
    ):
        _run_flashinfer_autotune_dummy_runs(runner, skip_attn=skip_attn)

    assert get_buckets.call_args_list == [call(8192), call(128)]
    assert autotune.call_args_list == [
        call(tuning_buckets=max_buckets, round_up=True),
        call(tuning_buckets=deferred_buckets, round_up=True),
    ]
    assert runner._dummy_run.call_args_list == [
        call(
            num_tokens=8192,
            skip_eplb=True,
            is_profile=True,
            randomize_inputs=True,
            **({"skip_attn": True} if skip_attn else {}),
        ),
        call(
            num_tokens=128,
            skip_eplb=True,
            is_profile=True,
            randomize_inputs=True,
            **({"skip_attn": True} if skip_attn else {}),
        ),
    ]


@pytest.mark.parametrize(
    "has_v2,elastic_ep,node_count",
    [(False, False, 1), (True, False, 1), (True, True, 1), (True, False, 2)],
    ids=["v1", "v2", "elastic-v1", "multi-node-v1"],
)
@pytest.mark.parametrize(
    "hisparse,world_size,rank,skip_ops,failure",
    [
        (False, 1, 0, [], None),
        (False, 2, 0, [], None),
        (False, 2, 1, [], None),
        (True, 2, 0, ["fp4_gemm", "bmm_fp8"], None),
        (False, 2, 1, ["fp4_gemm"], "dummy"),
        (False, 2, 1, [], "replayssm"),
        (True, 2, 0, [], "kimi"),
    ],
)
def test_flashinfer_autotune_lifecycle(
    monkeypatch,
    tmp_path,
    has_v2,
    elastic_ep,
    node_count,
    hisparse,
    world_size,
    rank,
    skip_ops,
    failure,
):
    use_v2 = has_v2 and not elastic_ep and node_count == 1 and world_size == 1
    runner = _make_runner([])
    runner.vllm_config.parallel_config.enable_elastic_ep = elastic_ep
    runner.vllm_config.attention_config.hisparse_config = object() if hisparse else None
    model = runner.get_model()
    cache_path = tmp_path / "autotune.json"
    rank_cache_path = cache_path.with_name(f"autotune_dp0_rank{rank}.json")
    # A matching cache lets every rank skip the tuning sweep, so the dummy
    # failure case must run on a cache miss to reach the sweep at all.
    cache_hit = failure != "dummy"
    if cache_hit:
        rank_cache_path.write_text(json.dumps({"_metadata": {}, "op": 1}))
    events = Mock()
    events.tuner.load_configs.return_value = True
    events.tuner._dirty = True
    world = SimpleNamespace(
        rank_in_group=rank,
        world_size=world_size,
        cpu_group=object(),
        broadcast_object=events.broadcast,
        barrier=events.barrier,
    )

    @contextmanager
    def autotune_context(**kwargs):
        assert torch.is_inference_mode_enabled()
        events.enter()
        try:
            yield
        finally:
            events.exit()

    events.autotune.side_effect = autotune_context
    if failure is not None:
        getattr(events, failure).side_effect = RuntimeError("warmup failed")
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.autotuner",
        SimpleNamespace(
            AutoTuner=SimpleNamespace(get=lambda: events.tuner),
            set_autotune_process_group=events.set_group,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(autotune_v2=events.autotune, autotune_v2_reload=events.reload),
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_world_group", lambda: world
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_node_count", lambda: node_count
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group",
        lambda: SimpleNamespace(world_size=1),
    )
    monkeypatch.setattr(fi_utils, "has_flashinfer_autotune_v2", lambda: has_v2)
    monkeypatch.setattr(
        fi_utils, "has_flashinfer_rank_independent_autotune", lambda: has_v2
    )
    monkeypatch.setattr(fi_utils, "autotune", events.autotune)
    monkeypatch.setattr(warmup.envs, "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS", skip_ops)
    resolve_file = Mock(return_value=rank_cache_path)
    resolve_root = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(warmup, "resolve_rank_flashinfer_autotune_file", resolve_file)
    monkeypatch.setattr(warmup, "resolve_flashinfer_autotune_v2_root", resolve_root)

    def gather(out, value, *, group):
        out[:] = [value] * world_size

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(warmup, "_run_flashinfer_autotune_dummy_runs", events.dummy)
    monkeypatch.setattr(warmup, "replayssm_autotune_warmup", events.replayssm)
    monkeypatch.setattr(warmup, "_autotune_kimi_k3_kda_qkvg", events.kimi)
    monkeypatch.setattr(
        warmup, "autotune_hisparse_flashinfer_attention", events.hisparse
    )

    if failure is None:
        warmup.flashinfer_autotune(runner)
    else:
        with pytest.raises(RuntimeError, match="warmup failed"):
            warmup.flashinfer_autotune(runner)

    kwargs = {"skip_ops": set(skip_ops)} if skip_ops else {}
    expected = []
    if use_v2:
        resolve_file.assert_not_called()
        resolve_root.assert_called_once_with()
        expected.append(call.autotune(mode="tune", cache_root=str(tmp_path), **kwargs))
    else:
        resolve_root.assert_not_called()
        resolve_file.assert_called_once_with(runner)
        if cache_hit:
            expected.append(call.tuner.load_configs(str(rank_cache_path)))
        expected.append(call.autotune(tune_mode=True, **kwargs))
    expected.extend(
        [call.set_group(world.cpu_group if world_size > 1 else None), call.enter()]
    )
    if hisparse:
        expected.append(call.hisparse(runner))
    warmup_calls: list[tuple[str, object, dict]] = [
        ("replayssm", runner, {}),
        ("kimi", model, {}),
    ]
    sharded_dummy = (not use_v2) and (not cache_hit) and has_v2 and world_size > 1
    if use_v2 or not cache_hit:
        dummy_kwargs: dict[str, Any] = {"skip_attn": hisparse}
        if sharded_dummy:
            dummy_kwargs["shard_group"] = world
        warmup_calls.insert(0, ("dummy", runner, dummy_kwargs))
    for name, arg, kwargs in warmup_calls:
        if name == "dummy" and sharded_dummy:
            expected.append(call.set_group(None))
        expected.append(getattr(call, name)(arg, **kwargs))
        if name == "dummy" and sharded_dummy:
            expected.append(call.set_group(world.cpu_group))
        if failure == name:
            break
    expected.append(call.exit())
    expected.append(call.set_group(None))
    if failure is None:
        if world_size > 1:
            expected.append(call.barrier())
        if use_v2 and world_size > 1:
            expected.extend([call.reload(), call.barrier()])
        elif not use_v2:
            expected.append(call.tuner.save_configs(str(rank_cache_path)))
    assert events.mock_calls == expected


@pytest.mark.parametrize(
    "node_count,elastic_ep,pp_size",
    [(1, False, 1), (2, False, 1), (1, True, 1), (1, False, 2)],
)
@pytest.mark.parametrize("world_size,rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("max_reqs", [1, 2])
def test_sparse_autotune_respects_cache_selection(
    monkeypatch,
    tmp_path,
    node_count,
    elastic_ep,
    pp_size,
    world_size,
    rank,
    max_reqs,
):
    import vllm.model_executor.warmup.flashinfer_sparse_mla_warmup as sparse

    runner = _make_runner([])
    runner.max_num_reqs = max_reqs
    runner.vllm_config.kernel_config = SimpleNamespace(enable_flashinfer_autotune=True)
    runner.vllm_config.parallel_config.enable_elastic_ep = elastic_ep
    runner.vllm_config.parallel_config.pipeline_parallel_size = pp_size
    worker = SimpleNamespace(
        model_runner=runner,
        vllm_config=runner.vllm_config,
        execute_model=Mock(),
        sample_tokens=Mock(),
    )
    world = SimpleNamespace(
        rank_in_group=rank,
        world_size=world_size,
        broadcast_object=Mock(return_value=b"cached"),
        barrier=Mock(),
    )
    managed = Mock(return_value=nullcontext())
    legacy = Mock(return_value=nullcontext())
    reload = Mock()
    tuner = Mock()
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(autotune_v2=managed, autotune_v2_reload=reload),
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.autotuner",
        SimpleNamespace(AutoTuner=SimpleNamespace(get=lambda: tuner)),
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_world_group", lambda: world
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_node_count", lambda: node_count
    )
    monkeypatch.setattr(fi_utils, "has_flashinfer_autotune_v2", lambda: True)
    monkeypatch.setattr(sparse, "has_flashinfer", lambda: True)
    monkeypatch.setattr(
        sparse.current_platform, "is_device_capability_family", lambda _: True
    )
    monkeypatch.setattr(
        sparse, "_flashinfer_sparse_mla_decode_label", lambda *_: "DSv3.2"
    )
    monkeypatch.setattr(sparse, "resolve_flashinfer_autotune_v2_root", lambda: tmp_path)
    cache_path = tmp_path / "autotune.json"
    cache_path.write_bytes(b"cached")
    monkeypatch.setattr(
        sparse, "resolve_flashinfer_autotune_file", lambda _: cache_path
    )
    monkeypatch.setattr(sparse, "flashinfer_autotune", legacy)

    def mixed_warmup(*args, mixed_step_context=None, **kwargs):
        context = (
            mixed_step_context if mixed_step_context is not None else nullcontext()
        )
        with context:
            assert torch.is_inference_mode_enabled()
        return True

    mixed = Mock(side_effect=mixed_warmup)
    monkeypatch.setattr(sparse, "run_mixed_prefill_decode_warmup", mixed)
    assert sparse._run_flashinfer_sparse_mla_decode_autotune(worker, 16, frozenset())

    if node_count == 1 and not elastic_ep and pp_size == 1 and world_size == 1:
        managed.assert_called_once_with(mode="tune", cache_root=tmp_path)
        legacy.assert_not_called()
        world.broadcast_object.assert_not_called()
        tuner.load_configs.assert_not_called()
        reload.assert_not_called()
        world.barrier.assert_not_called()
    else:
        managed.assert_not_called()
        reload.assert_not_called()
        assert legacy.call_count == (1 if rank == 0 else 0)
        world.broadcast_object.assert_called_once_with(
            b"cached" if rank == 0 else None, src=0
        )
        tuner.load_configs.assert_called_once_with(str(cache_path))
    assert mixed.call_count == (1 if max_reqs >= 2 else 0)
    assert runner._dummy_run.call_count == (0 if mixed.called else 1)


def test_flashinfer_autotune_buckets_cover_drafter_tokens():
    """The drafter's M can exceed the pass size; buckets must include it."""
    runner = _make_runner([])
    runner.max_num_reqs = 256
    runner.max_num_tokens = 8192
    runner.speculator = SimpleNamespace(num_query_per_req=6)

    with (
        patch(
            "vllm.model_executor.warmup.kernel_warmup."
            "_flashinfer_autotune_token_counts",
            return_value=(8192, 128),
        ),
        patch(
            "vllm.utils.flashinfer.flashinfer_get_hybrid_num_tokens_buckets"
        ) as get_buckets,
        patch("vllm.utils.flashinfer.autotune"),
    ):
        _run_flashinfer_autotune_dummy_runs(runner)

    assert get_buckets.call_args_list == [call(8192), call(128 * 6)]
    assert [c.kwargs["num_tokens"] for c in runner._dummy_run.call_args_list] == [
        8192,
        128,
    ]


class _AutotuneGroup:
    def __init__(self, run, ranks):
        self.run = run
        self.ranks = tuple(ranks)
        self.world_size = len(self.ranks)
        self.rank_in_group = self.ranks.index(run.rank)
        self.cpu_group = self

    def record(self, operation):
        self.run.collectives[self.ranks][self.run.rank].append(operation)

    def all_gather_object(self, out, obj):
        # Ranks run sequentially: snapshot every rank's file before any saves.
        self.record(("all_gather",))
        if isinstance(obj, bool):
            out[:] = [rank not in self.run.rejected_load_ranks for rank in self.ranks]
            assert out[self.rank_in_group] == obj
            return
        out[:] = self.run.gathered.setdefault(
            self.ranks,
            [
                warmup._autotune_cache_fingerprint(self.run.cache_path(rank))
                for rank in self.ranks
            ],
        )

    def barrier(self):
        self.record(("barrier",))


class _AutotuneTuner:
    def __init__(self, run):
        self.run = run
        self.cache = {}
        self.loaded = None
        self._dirty = False

    def load_configs(self, path):
        if self.run.rank in self.run.rejected_load_ranks:
            return False
        self.loaded = json.loads(Path(path).read_text())
        self.cache.update(self.loaded)
        return True

    def clear_cache(self):
        self.cache.clear()
        self._dirty = False

    def save_configs(self, path):
        self.run.saves.append((self.run.rank, Path(path), dict(self.cache)))
        Path(path).write_text(json.dumps(self.cache))

    def profile(self, operation):
        if operation in self.cache:
            return
        group = self.run.tuning_group
        self.run.profile_groups[self.run.rank].append(
            None if group is None else group.ranks
        )
        for tactic in range(2):
            if group is not None:
                group.record(("all_reduce", operation, tactic))
        self.cache[operation] = self.run.rank // self.run.tp
        self._dirty = True


class _AutotuneRun:
    def __init__(self, pp, tp, cache_dir):
        self.pp, self.tp = pp, tp
        self.cache_dir = cache_dir
        self.rank = 0
        self.tuning_group = None
        self.collectives: dict[tuple[int, ...], dict[int, list[tuple[Any, ...]]]] = (
            defaultdict(lambda: defaultdict(list))
        )
        self.gathered = {}
        self.rejected_load_ranks: set[int] = set()
        self.tuners = {}
        self.saves = []
        self.profile_groups = defaultdict(list)

    def cache_path(self, rank):
        return self.cache_dir / f"autotune_configs_dp0_rank{rank}.json"

    def world(self):
        return _AutotuneGroup(self, range(self.pp * self.tp))

    def tensor_group(self):
        start = self.rank // self.tp * self.tp
        return _AutotuneGroup(self, range(start, start + self.tp))

    def pipeline_group(self):
        return SimpleNamespace(world_size=self.pp)

    def set_group(self, group):
        self.tuning_group = group

    def dummy_runs(self, runner, *, skip_attn=False):
        self.tuners[self.rank].profile("shared_gemm")
        if self.pp > 1 and self.rank // self.tp == 0:
            self.tuners[self.rank].profile("pp0_extra_gemm")

    def execute(self):
        for rank in range(self.pp * self.tp):
            self.rank = rank
            self.tuners[rank] = _AutotuneTuner(self)
            runner = _make_runner([])
            runner.vllm_config.parallel_config.pipeline_parallel_size = self.pp
            flashinfer_autotune(runner)
        return self

    def assert_collectives_match(self):
        for ranks, traces in self.collectives.items():
            assert set(traces) == set(ranks)
            expected = traces[ranks[0]]
            assert all(trace == expected for trace in traces.values()), dict(traces)


@pytest.fixture
def autotune_run(monkeypatch, tmp_path):
    import vllm.utils.flashinfer as fi_utils
    from vllm.distributed import parallel_state

    def make_run(*, pp=2, tp=4):
        run = _AutotuneRun(pp, tp, tmp_path)
        monkeypatch.setattr(fi_utils, "has_flashinfer_autotune_v2", lambda: pp > 1)
        monkeypatch.setattr(parallel_state, "get_node_count", lambda: 1)
        autotuner = ModuleType("flashinfer.autotuner")
        monkeypatch.setattr(
            autotuner,
            "AutoTuner",
            SimpleNamespace(get=lambda: run.tuners[run.rank]),
            raising=False,
        )
        monkeypatch.setattr(
            autotuner, "set_autotune_process_group", run.set_group, raising=False
        )
        monkeypatch.setitem(sys.modules, "flashinfer.autotuner", autotuner)
        monkeypatch.setattr(parallel_state, "get_world_group", run.world)
        monkeypatch.setattr(parallel_state, "get_tp_group", run.tensor_group)
        monkeypatch.setattr(parallel_state, "get_pp_group", run.pipeline_group)
        monkeypatch.setattr(fi_utils, "autotune", lambda **kwargs: nullcontext())
        monkeypatch.setattr(
            "torch.distributed.all_gather_object",
            lambda out, obj, group: group.all_gather_object(out, obj),
        )
        monkeypatch.setattr(
            warmup,
            "resolve_rank_flashinfer_autotune_file",
            lambda runner: run.cache_path(run.rank),
        )
        monkeypatch.setattr(warmup, "flashinfer_autotune_skip_ops", lambda runner: None)
        monkeypatch.setattr(
            warmup, "can_shard_flashinfer_autotune", lambda runner, group: False
        )
        monkeypatch.setattr(
            warmup, "_run_flashinfer_autotune_dummy_runs", run.dummy_runs
        )
        monkeypatch.setattr(warmup, "replayssm_autotune_warmup", lambda runner: None)
        monkeypatch.setattr(warmup, "_autotune_kimi_k3_kda_qkvg", lambda model: None)
        return run

    return make_run


@pytest.mark.parametrize("tp", [1, 4])
def test_heterogeneous_pp_stages_have_compatible_collectives(autotune_run, tp):
    run = autotune_run(tp=tp).execute()
    run.assert_collectives_match()
    for rank, groups in run.profile_groups.items():
        expected = tuple(range(rank // tp * tp, (rank // tp + 1) * tp))
        assert groups and all(
            group == (expected if tp > 1 else None) for group in groups
        )


def test_pp_stage_cache_roundtrip_isolated_and_asymmetric_hits_safe(
    autotune_run, tmp_path
):
    legacy = tmp_path / "autotune_configs.json"
    legacy.write_text('{"legacy_world_cache": 99}')
    cold = autotune_run().execute()
    cold.assert_collectives_match()
    assert [rank for rank, _, _ in cold.saves] == list(range(8))
    assert [path for _, path, _ in cold.saves] == [cold.cache_path(r) for r in range(8)]
    assert json.loads(legacy.read_text()) == {"legacy_world_cache": 99}
    stage_caches = [{"shared_gemm": 0, "pp0_extra_gemm": 0}, {"shared_gemm": 1}]
    assert all(cache == stage_caches[r // 4] for r, _, cache in cold.saves)
    warm = autotune_run().execute()
    warm.assert_collectives_match()
    assert not warm.profile_groups and not warm.saves
    for rank, tuner in warm.tuners.items():
        assert tuner.loaded == stage_caches[rank // 4]
    cold.cache_path(5).unlink()
    mixed = autotune_run().execute()
    mixed.assert_collectives_match()
    assert set(mixed.profile_groups) == {4, 5, 6, 7}
    assert all(mixed.tuners[rank].loaded is not None for rank in range(4))
    assert all(mixed.tuners[rank].loaded is None for rank in range(4, 8))


def test_pp1_tunes_world_group_and_saves_per_rank(autotune_run):
    run = autotune_run(pp=1, tp=4).execute()
    run.assert_collectives_match()
    assert [(rank, path) for rank, path, _ in run.saves] == [
        (rank, run.cache_path(rank)) for rank in range(4)
    ]
    assert all(groups == [(0, 1, 2, 3)] for groups in run.profile_groups.values())


def test_mismatched_rank_caches_are_ignored_by_every_rank(autotune_run):
    """One rank loading while others tune deadlocks the per-tactic reduce."""
    cold = autotune_run(pp=1, tp=4).execute()
    stale = cold.cache_path(2)
    stale.write_text(json.dumps({**json.loads(stale.read_text()), "old_gemm": 0}))
    rerun = autotune_run(pp=1, tp=4).execute()
    rerun.assert_collectives_match()
    assert all(tuner.loaded is None for tuner in rerun.tuners.values())
    assert set(rerun.profile_groups) == {0, 1, 2, 3}


@pytest.mark.parametrize("pp, tp", [(1, 1), (1, 4), (2, 4)])
def test_rejected_cache_retunes_every_rank_in_its_tuning_group(autotune_run, pp, tp):
    """Matching files can still be incompatible with one rank's runtime."""
    autotune_run(pp=pp, tp=tp).execute()
    rerun = autotune_run(pp=pp, tp=tp)
    rerun.rejected_load_ranks = {tp - 1}
    rerun.execute()
    rerun.assert_collectives_match()
    assert set(rerun.profile_groups) == set(range(tp))
    assert {rank for rank, _, _ in rerun.saves} == set(range(tp))


@pytest.mark.parametrize("model_family", ["minimax", "qwen3.5"])
def test_autotune_cache_key_normalizes_kv_init_fields(tmp_path, model_family):
    """KV-init write-backs do not change the key; block size still does."""
    from vllm.config import VllmConfig

    fresh = VllmConfig(
        model_config=_autotune_model_config(tmp_path / "model", model_family)
    )
    mutated = deepcopy(fresh)
    mutated.cache_config.mamba_block_size = 512
    mutated.cache_config.kv_cache_layout = "LBHNC"

    assert fresh.compile_factors() != mutated.compile_factors()
    assert _autotune_cache_hash(mutated) == _autotune_cache_hash(fresh)

    mutated.cache_config.block_size = 32
    assert _autotune_cache_hash(mutated) != _autotune_cache_hash(fresh)


@pytest.mark.parametrize("model_family", ["minimax", "qwen3.5"])
def test_autotune_cache_key_keeps_sliding_window_cache_dtype(tmp_path, model_family):
    """KV-init layout resolution must not drop the recipe's FP8 SWA dtype."""
    from vllm.config import CacheConfig, VllmConfig

    model_config = _autotune_model_config(tmp_path / "model", model_family)
    fresh = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(cache_dtype="nvfp4_swa_fp8"),
    )
    resolved = deepcopy(fresh)
    resolved.cache_config.kv_cache_layout = "HND"
    assert resolved.cache_config.sliding_window_cache_dtype == "fp8"
    assert _autotune_cache_hash(resolved) == _autotune_cache_hash(fresh)

    plain = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(cache_dtype="nvfp4"),
    )
    assert _autotune_cache_hash(fresh) != _autotune_cache_hash(plain)


def test_autotune_cache_key_separates_moe_routed_tuning_under_dp(monkeypatch):
    """DP runs with MoE padding skip tune the precomputed-routing TRT-LLM MoE
    ops instead of the logits ops; a cache tuned without them must not hit and
    skip tuning. Other configs, models without such a layer, and routing
    simulator runs (which keep the logits ops) keep their key."""
    from vllm.config import ParallelConfig, VllmConfig
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        flashinfer_autotune_cache_hash,
    )

    class Routed(RoutedExperts):
        supports_precomputed_routing = True

    def key(dp: int, skip: str, routed: bool, sim: str = "") -> str:
        monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", skip)
        monkeypatch.setenv("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", sim)
        config = VllmConfig(parallel_config=ParallelConfig(data_parallel_size=dp))
        layers = [torch.nn.Linear(2, 2)] + ([Routed.__new__(Routed)] if routed else [])
        model = SimpleNamespace(modules=lambda: iter(layers))
        return flashinfer_autotune_cache_hash(
            SimpleNamespace(vllm_config=config, get_model=lambda: model)
        )

    assert key(1, "1", routed=True) == key(1, "0", routed=True)
    assert key(2, "1", routed=True) != key(2, "0", routed=True)
    assert key(2, "1", routed=False) == key(2, "0", routed=False)
    sim = "uniform_random"
    assert key(2, "1", routed=True, sim=sim) == key(2, "0", routed=True, sim=sim)


def test_autotune_cache_key_normalizes_non_shape_eplb_fields():
    """EPLB runtime/logging knobs must not invalidate the autotune cache, while
    `enable_eplb` (MoE experts class selection) and the redundant expert counts
    (local physical expert counts) stay in the key."""
    from vllm.config.parallel import EPLBConfig, ParallelConfig
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        _normalize_parallel_config_for_hash,
    )

    def config(enable_eplb=True, enable_elastic_ep=False, **eplb) -> ParallelConfig:
        return ParallelConfig(
            data_parallel_size=2,
            enable_expert_parallel=True,
            enable_eplb=enable_eplb,
            enable_elastic_ep=enable_elastic_ep,
            eplb_config=EPLBConfig(**eplb),
        )

    def key(parallel_config: ParallelConfig) -> str:
        return hash_config(_normalize_parallel_config_for_hash(parallel_config))

    static = config(enable_eplb=False)
    eplb = config(num_redundant_experts=0)
    eplb_knobs = config(
        num_redundant_experts=0,
        window_size=200,
        step_interval=2048,
        log_balancedness=True,
        log_balancedness_interval=50,
        communicator="torch_gloo",
        enable_migration_batching=True,
    )
    assert _normalize_parallel_config_for_hash(static) is static
    assert key(eplb) != key(static)
    assert hash_config(eplb) != hash_config(eplb_knobs)
    assert key(eplb) == key(eplb_knobs)

    redundant = config(num_redundant_experts=4)
    draft = config(num_redundant_experts=4, draft_num_redundant_experts=8)
    assert len({key(eplb), key(redundant), key(draft)}) == 3

    # Elastic EP + use_async=True requires NIXL, so it normalizes to False.
    elastic = {"enable_elastic_ep": True, "num_redundant_experts": 0}
    elastic_a = config(**elastic, use_async=False)
    elastic_b = config(**elastic, use_async=False, step_interval=9999)
    assert key(elastic_a) == key(elastic_b)


def _autotune_model_config(model_dir: Path, model_family: str, **model_kwargs):
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig

    from vllm.config import ModelConfig

    if model_family == "minimax":
        from transformers import MiniMaxM3VLConfig

        hf_config = MiniMaxM3VLConfig(
            architectures=["MiniMaxM3SparseForConditionalGeneration"]
        )
    else:
        text_config = Qwen3_5MoeTextConfig(
            hidden_size=128,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            num_experts=8,
            num_experts_per_tok=2,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=32,
            vocab_size=128,
            layer_types=["full_attention"],
        )
        hf_config = Qwen3_5MoeConfig(
            architectures=["Qwen3_5MoeForConditionalGeneration"],
            text_config=text_config,
        )
    hf_config.save_pretrained(model_dir)
    return ModelConfig(
        model=str(model_dir),
        skip_tokenizer_init=True,
        max_model_len=128,
        dtype="bfloat16",
        **model_kwargs,
    )


def _autotune_identity(monkeypatch, identity):
    autotuner = ModuleType("flashinfer.autotuner.autotuner")
    monkeypatch.setattr(autotuner, "_collect_metadata", lambda: identity, raising=False)
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner.autotuner", autotuner)
    return autotuner


def _autotune_cache_hash(config) -> str:
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        flashinfer_autotune_cache_hash,
    )

    model = torch.nn.Module()
    return flashinfer_autotune_cache_hash(
        SimpleNamespace(vllm_config=config, get_model=lambda: model)
    )


@pytest.mark.parametrize("model_family", ["minimax", "qwen3.5"])
def test_autotune_cache_reuses_table_across_non_kernel_launch_settings(
    tmp_path, monkeypatch, model_family
):
    """A start with different placement, sleep, text-only and debug settings
    finds the table saved by an otherwise identical start."""
    from vllm.config import VllmConfig
    from vllm.model_executor.warmup import flashinfer_autotune_cache as cache
    from vllm.platforms import current_platform

    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    _autotune_identity(monkeypatch, ("0.7.6", (10, 0)))
    config = VllmConfig(
        model_config=_autotune_model_config(tmp_path / "model", model_family)
    )
    runner = SimpleNamespace(vllm_config=config, get_model=lambda: torch.nn.Module())
    cache_path = cache.resolve_flashinfer_autotune_file(runner)
    cache_path.write_text("{}")

    # Sleep mode on CUDA also turns on the cumem allocator.
    platform = type(current_platform)
    for name in (
        "is_cuda_alike",
        "is_sleep_mode_available",
        "is_cumem_allocator_available",
    ):
        monkeypatch.setattr(platform, name, lambda _: True)
    restarted = deepcopy(config)
    restarted.model_config = _autotune_model_config(
        tmp_path / "model",
        model_family,
        language_model_only=True,
        served_model_name="another-name",
        enable_sleep_mode=True,
    )
    assert restarted.model_config.enable_cumem_allocator
    restarted.parallel_config.data_parallel_rank = 1
    restarted.parallel_config.data_parallel_rank_local = 1
    for name, value in (
        ("VLLM_DP_RANK", "1"),
        ("VLLM_DP_RANK_LOCAL", "1"),
        ("VLLM_PORT", "8001"),
        ("MASTER_PORT", "29511"),
        ("NCCL_DEBUG", "INFO"),
        ("TORCH_LOGS", "recompiles"),
        ("TORCH_SHOW_CPP_STACKTRACES", "1"),
        ("TRITON_PRINT_AUTOTUNING", "1"),
        ("FLASHINFER_LOGLEVEL", "2"),
        ("CUDA_LAUNCH_BLOCKING", "1"),
    ):
        monkeypatch.setenv(name, value)
    restarted_runner = SimpleNamespace(
        vllm_config=restarted, get_model=lambda: torch.nn.Module()
    )

    assert cache.resolve_flashinfer_autotune_file(restarted_runner) == cache_path
    assert cache_path.is_file()


@pytest.mark.parametrize("model_family", ["minimax", "qwen3.5"])
def test_text_only_table_misses_multimodal_encoder_tuning(
    tmp_path, monkeypatch, model_family
):
    """A text-only table has no encoder winners and must not satisfy a
    multimodal start with encoder autotuning enabled."""
    from vllm.config import KernelConfig, VllmConfig
    from vllm.model_executor.warmup import flashinfer_autotune_cache as cache

    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    _autotune_identity(monkeypatch, ("0.7.6", (10, 0)))
    kernel_config = KernelConfig(enable_flashinfer_mm_encoder_autotune=True)
    text_only = VllmConfig(
        model_config=_autotune_model_config(
            tmp_path / "model", model_family, language_model_only=True
        ),
        kernel_config=kernel_config,
    )
    multimodal = VllmConfig(
        model_config=_autotune_model_config(tmp_path / "model", model_family),
        kernel_config=KernelConfig(enable_flashinfer_mm_encoder_autotune=True),
    )
    assert cache.get_flashinfer_mm_encoder_autotune_config(text_only) is None
    assert cache.get_flashinfer_mm_encoder_autotune_config(multimodal) is not None

    text_runner = SimpleNamespace(
        vllm_config=text_only, get_model=lambda: torch.nn.Module()
    )
    cache_path = cache.resolve_flashinfer_autotune_file(text_runner)
    cache_path.write_text("{}")
    mm_runner = SimpleNamespace(
        vllm_config=multimodal, get_model=lambda: torch.nn.Module()
    )

    assert cache.resolve_flashinfer_autotune_file(mm_runner) != cache_path


@pytest.mark.parametrize("model_family", ["minimax", "qwen3.5"])
def test_autotune_cache_key_separates_kernel_choice_inputs(
    tmp_path, monkeypatch, model_family
):
    """Library, device, parallel, precision and tuning-shape changes miss."""
    from vllm.config import VllmConfig

    identity = ("0.7.6", (10, 0))
    autotuner = _autotune_identity(monkeypatch, identity)
    config = VllmConfig(
        model_config=_autotune_model_config(tmp_path / model_family, model_family)
    )
    base = _autotune_cache_hash(config)

    for field, value in (
        ("tensor_parallel_size", 2),
        ("pipeline_parallel_size", 2),
    ):
        changed = deepcopy(config)
        setattr(changed.parallel_config, field, value)
        assert _autotune_cache_hash(changed) != base

    for field, value in (("dtype", "float16"), ("quantization", "fp8")):
        changed = deepcopy(config)
        setattr(changed.model_config, field, value)
        assert _autotune_cache_hash(changed) != base

    changed = deepcopy(config)
    changed.scheduler_config.max_num_batched_tokens *= 2
    assert _autotune_cache_hash(changed) != base

    for changed_identity in (("0.7.7", (10, 0)), ("0.7.6", (10, 3))):
        monkeypatch.setattr(
            autotuner,
            "_collect_metadata",
            lambda value=changed_identity: value,
            raising=False,
        )
        assert _autotune_cache_hash(config) != base

    monkeypatch.setattr(autotuner, "_collect_metadata", lambda: identity, raising=False)
    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS", "fp4_gemm")
    assert _autotune_cache_hash(config) != base


def test_flashinfer_identity_collects_metadata(monkeypatch):
    from vllm.model_executor.warmup import flashinfer_autotune_cache as cache

    metadata = {"gpu": "B200", "capability": (10, 0), "cuda_version": "13.0"}
    _autotune_identity(monkeypatch, metadata)

    assert cache._flashinfer_identity() == metadata


def test_autotune_cache_key_separates_metadata_environment(tmp_path, monkeypatch):
    """The same capability on another named GPU or software stack misses."""
    from vllm.config import VllmConfig

    config = VllmConfig(
        model_config=_autotune_model_config(tmp_path / "model", "minimax")
    )
    identity = {"gpu": "B200", "capability": (10, 0), "cuda_version": "13.0"}
    autotuner = _autotune_identity(monkeypatch, identity)
    base = _autotune_cache_hash(config)

    monkeypatch.setattr(
        autotuner,
        "_collect_metadata",
        lambda: {**identity, "gpu": "GB200"},
        raising=False,
    )
    assert _autotune_cache_hash(config) != base

    monkeypatch.setattr(
        autotuner,
        "_collect_metadata",
        lambda: {**identity, "cuda_version": "12.9"},
        raising=False,
    )
    assert _autotune_cache_hash(config) != base


@pytest.mark.parametrize("model_family", ["minimax", "qwen3.5"])
def test_non_mla_extensible_kv_does_not_change_key(tmp_path, monkeypatch, model_family):
    """Extensible KV does not add an MLA skip op to a non-MLA model."""
    from vllm.config import CacheConfig, VllmConfig
    from vllm.platforms import current_platform

    monkeypatch.setattr(type(current_platform), "is_cuda_alike", lambda _: True)
    assert not _autotune_model_config(tmp_path / "model", model_family).use_mla
    extensible = VllmConfig(
        model_config=_autotune_model_config(tmp_path / "model", model_family),
        cache_config=CacheConfig(enable_extensible_kv_cache=True),
    )
    standard = VllmConfig(
        model_config=_autotune_model_config(tmp_path / "model", model_family),
        cache_config=CacheConfig(enable_extensible_kv_cache=False),
    )

    assert _autotune_cache_hash(extensible) == _autotune_cache_hash(standard)


@pytest.mark.parametrize("model_family", ["minimax", "qwen3.5"])
def test_text_only_kv_consumer_reuses_multimodal_table(tmp_path, model_family):
    """Consumer-only embedding-input derivation does not change tuned ops."""
    from vllm.config import KVTransferConfig, VllmConfig

    def consumer():
        return KVTransferConfig(kv_connector="ExampleConnector", kv_role="kv_consumer")

    multimodal = VllmConfig(
        model_config=_autotune_model_config(tmp_path / "model", model_family),
        kv_transfer_config=consumer(),
    )
    text_only = VllmConfig(
        model_config=_autotune_model_config(
            tmp_path / "model", model_family, language_model_only=True
        ),
        kv_transfer_config=consumer(),
    )
    assert multimodal.model_config.multimodal_config.enable_mm_embeds
    assert not text_only.model_config.multimodal_config.enable_mm_embeds
    assert multimodal.compile_factors() != text_only.compile_factors()

    assert _autotune_cache_hash(multimodal) == _autotune_cache_hash(text_only)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8, 16, 24])
def test_shard_flashinfer_tuning_buckets_strides_and_matches_multi_pass(world_size):
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        shard_flashinfer_tuning_buckets,
    )

    # Exact hybrid bucket schedule for max_tokens=8192 (21 buckets).
    buckets = (
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        768,
        1024,
        1280,
        1536,
        1792,
        2048,
        2560,
        3072,
        3584,
        4096,
        8192,
    )
    shards = [
        shard_flashinfer_tuning_buckets(buckets, r, world_size)
        for r in range(world_size)
    ]

    # Every rank gets a non-empty slice; union covers all unique buckets.
    assert all(shards)
    assert sorted({b for shard in shards for b in shard}) == list(buckets)
    if world_size <= len(buckets):
        flattened = [b for shard in shards for b in shard]
        assert len(flattened) == len(buckets)

    # Deferred-finalize pass 2 (prefix of buckets) maps every bucket to the
    # exact same rank as pass 1 without needing an intermediate merge.
    pass2_buckets = (1, 2, 4, 8, 16, 32, 64, 128)
    pass2_shards = [
        shard_flashinfer_tuning_buckets(pass2_buckets, r, world_size)
        for r in range(world_size)
    ]
    for r in range(world_size):
        if r < len(pass2_buckets):
            assert set(pass2_shards[r]).issubset(set(shards[r]))

    if world_size == 8:
        # Max token load across 8 ranks is 9,488 (well below pow2-LPT's 13,312).
        assert max(sum(s) for s in shards) == 9488
    if world_size == 24:
        # Overflow ranks (> 21 buckets) fall back to the smallest bucket.
        assert all(shards[r] == (1,) for r in range(21, 24))


def test_merge_flashinfer_autotune_configs_merges_namespaced_records():
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        merge_flashinfer_autotune_configs,
    )

    rank0 = {
        "_metadata": {"gpu": "H100", "ver": "0.7.7"},
        "_records": {
            "dist_aware": {"b": [1.0], "shared": [0.5]},
            "extra_ns": {"x": [3.0]},
        },
        "op_b": ["tactic_b", 1],
        "op_shared": ["rank0_winner", 0],
    }
    rank1 = {
        "_metadata": {"gpu": "H100", "ver": "0.7.7"},
        "_records": {
            "dist_aware": {"a": [2.0], "shared": [0.9]},
            "rank1_ns": {"y": [4.0]},
        },
        "op_a": ["tactic_a", 2],
        "op_shared": ["rank1_winner", 1],
    }

    merged = merge_flashinfer_autotune_configs([rank0, rank1])
    assert merged["_metadata"] == {"gpu": "H100", "ver": "0.7.7"}
    # `_records` merges inside each namespace instead of dropping non-rank0.
    assert merged["_records"] == {
        "dist_aware": {"a": [2.0], "b": [1.0], "shared": [0.5]},
        "extra_ns": {"x": [3.0]},
        "rank1_ns": {"y": [4.0]},
    }
    assert merged["op_a"] == ["tactic_a", 2]
    assert merged["op_b"] == ["tactic_b", 1]
    assert merged["op_shared"] == ["rank0_winner", 0]
    assert list(merged.keys()) == [
        "_metadata",
        "_records",
        "op_a",
        "op_b",
        "op_shared",
    ]


@pytest.mark.parametrize(
    ("has_v2", "installed_version", "expected"),
    [
        (False, "0.7.7", False),
        (True, None, False),
        (True, "0.7.5", False),
        (True, "0.7.6.dev0", False),
        (True, "0.7.6", True),
        (True, "0.7.6.post1", True),
        (True, "0.7.7", True),
    ],
)
def test_has_flashinfer_rank_independent_autotune_version_gate(
    monkeypatch, has_v2, installed_version, expected
):
    fi_utils.has_flashinfer_rank_independent_autotune.cache_clear()
    monkeypatch.setattr(fi_utils, "has_flashinfer_autotune_v2", lambda: has_v2)
    monkeypatch.setattr(fi_utils, "_installed_version", lambda _pkg: installed_version)
    monkeypatch.setattr(fi_utils, "_get_submodule", lambda _name: None)
    try:
        assert fi_utils.has_flashinfer_rank_independent_autotune() is expected
    finally:
        fi_utils.has_flashinfer_rank_independent_autotune.cache_clear()


@pytest.mark.parametrize(
    ("world_size", "rank_independent", "peer_identity", "peer_shape", "expected"),
    [
        (1, True, ("0.7.7", (9, 0)), (4, 8), False),
        (2, False, ("0.7.7", (9, 0)), (4, 8), False),
        (2, True, ("0.7.7", (9, 0)), (4, 8), True),
        (2, True, ("0.7.7", (10, 0)), (4, 8), False),
        (2, True, ("0.7.7", (9, 0)), (3, 8), False),
    ],
)
def test_can_shard_flashinfer_autotune_checks_version_identity_and_shapes(
    monkeypatch, world_size, rank_independent, peer_identity, peer_shape, expected
):
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        can_shard_flashinfer_autotune,
    )

    local_identity = ("0.7.7", (9, 0))
    _autotune_identity(monkeypatch, local_identity)
    monkeypatch.setattr(
        fi_utils,
        "has_flashinfer_rank_independent_autotune",
        lambda: rank_independent,
    )

    local_model = torch.nn.Linear(8, 4, bias=False)
    peer_model = torch.nn.Linear(8, peer_shape[0], bias=False)
    runner = SimpleNamespace(get_model=lambda: local_model)
    group = SimpleNamespace(world_size=world_size, cpu_group=object())

    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        _model_param_shape_digest,
    )

    peer_sig = (peer_identity, _model_param_shape_digest(peer_model), "")

    def fake_gather(out, obj, *, group):
        out[:] = [obj, peer_sig][: len(out)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_gather)
    assert can_shard_flashinfer_autotune(runner, group) is expected


def test_run_flashinfer_autotune_dummy_runs_shards_and_handles_small_buckets():
    buckets = (1, 2)
    seen_calls: list[tuple[int, dict[str, Any]]] = []

    for rank in range(4):
        runner = _make_runner([])
        group = SimpleNamespace(rank_in_group=rank, world_size=4)
        with (
            patch(
                "vllm.model_executor.warmup.kernel_warmup."
                "_flashinfer_autotune_token_counts",
                return_value=(2,),
            ),
            patch(
                "vllm.utils.flashinfer.flashinfer_get_hybrid_num_tokens_buckets",
                return_value=buckets,
            ),
            patch("vllm.utils.flashinfer.autotune") as mock_autotune,
        ):
            _run_flashinfer_autotune_dummy_runs(runner, shard_group=group)
        assert runner._dummy_run.call_count == 1
        seen_calls.append((rank, mock_autotune.call_args.kwargs))

    assert all(kw["round_up"] is True and kw["tuning_buckets"] for _, kw in seen_calls)
    assert sorted({b for _, kw in seen_calls for b in kw["tuning_buckets"]}) == [1, 2]
    # Overflow ranks receive the smallest bucket rather than an empty tuple.
    assert seen_calls[2][1]["tuning_buckets"] == (1,)
    assert seen_calls[3][1]["tuning_buckets"] == (1,)


@pytest.mark.parametrize(("pp", "tp"), [(1, 4), (2, 2)])
def test_flashinfer_autotune_sharded_end_to_end_merge_and_warm_reload(
    monkeypatch, tmp_path, pp, tp
):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from vllm.distributed import parallel_state

    world_size = pp * tp
    tls = threading.local()

    class _SyncGroup:
        def __init__(self, ranks: tuple[int, ...]) -> None:
            self.ranks = ranks
            self.world_size = len(ranks)
            self._barrier = threading.Barrier(self.world_size, timeout=5.0)
            self._gather_barrier = threading.Barrier(self.world_size, timeout=5.0)
            self._gather_buf: list[Any] = [None] * self.world_size

        def view(self, rank: int) -> Any:
            parent = self
            local_rank = self.ranks.index(rank)

            class _View:
                rank_in_group = local_rank
                world_size = parent.world_size
                cpu_group = parent

                def barrier(self) -> None:
                    parent._barrier.wait()

                def gather(self, out: list[Any], obj: Any) -> None:
                    parent._gather_buf[local_rank] = obj
                    parent._gather_barrier.wait()
                    out[:] = list(parent._gather_buf)
                    parent._gather_barrier.wait()

            return _View()

    world_sync = _SyncGroup(tuple(range(world_size)))
    tp_syncs = [_SyncGroup(tuple(range(s * tp, (s + 1) * tp))) for s in range(pp)]

    class _FakeTuner:
        def __init__(self) -> None:
            self.data: dict[str, Any] = {}
            self._dirty = False

        def clear_cache(self) -> None:
            self.data.clear()
            self._dirty = False

        def save_configs(self, path: str) -> None:
            payload = {"_metadata": {"gpu": "H100"}, **self.data}
            Path(path).write_text(json.dumps(payload, indent=2))

        def load_configs(self, path: str) -> bool:
            raw = json.loads(Path(path).read_text())
            raw.pop("_metadata", None)
            self.data = dict(raw)
            # Simulate FlashInfer resetting _dirty on load_configs.
            self._dirty = False
            return True

    tuners = {r: _FakeTuner() for r in range(world_size)}
    active_groups: dict[int, list[Any]] = {r: [] for r in range(world_size)}
    tuned_buckets_by_rank: dict[int, list[int]] = {r: [] for r in range(world_size)}
    dummy_run_counts: dict[int, int] = {r: 0 for r in range(world_size)}
    current_buckets: dict[int, tuple[int, ...]] = {}
    current_tune_mode: dict[int, bool] = {}

    @contextmanager
    def fake_autotune(*, tune_mode: bool = True, tuning_buckets=None, **kwargs):
        r = tls.rank
        prev_mode = current_tune_mode.get(r, False)
        prev_buckets = current_buckets.get(r, ())
        current_tune_mode[r] = tune_mode
        if tuning_buckets is not None:
            current_buckets[r] = tuple(tuning_buckets)
        try:
            yield
        finally:
            current_tune_mode[r] = prev_mode
            current_buckets[r] = prev_buckets

    def fake_set_group(group: Any) -> None:
        tls.autotune_group = group

    def fake_all_gather(out: list[Any], obj: Any, *, group: Any) -> None:
        rank = tls.rank
        if group is world_sync:
            world_sync.view(rank).gather(out, obj)
        else:
            tp_syncs[rank // tp].view(rank).gather(out, obj)

    autotuner_mod = ModuleType("flashinfer.autotuner")
    monkeypatch.setattr(
        autotuner_mod,
        "AutoTuner",
        SimpleNamespace(get=lambda: tuners[tls.rank]),
        raising=False,
    )
    monkeypatch.setattr(
        autotuner_mod,
        "set_autotune_process_group",
        fake_set_group,
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", autotuner_mod)
    _autotune_identity(monkeypatch, {"gpu": "H100", "ver": "0.7.7"})
    monkeypatch.setattr(fi_utils, "has_flashinfer_autotune_v2", lambda: True)
    monkeypatch.setattr(
        fi_utils, "has_flashinfer_rank_independent_autotune", lambda: True
    )
    monkeypatch.setattr(fi_utils, "autotune", fake_autotune)
    monkeypatch.setattr(
        fi_utils,
        "flashinfer_get_hybrid_num_tokens_buckets",
        lambda _max_m: (1, 2, 4, 8, 16, 32, 64, 128),
    )
    monkeypatch.setattr(
        parallel_state, "get_world_group", lambda: world_sync.view(tls.rank)
    )
    monkeypatch.setattr(
        parallel_state,
        "get_tp_group",
        lambda: tp_syncs[tls.rank // tp].view(tls.rank),
    )
    monkeypatch.setattr(
        parallel_state, "get_pp_group", lambda: SimpleNamespace(world_size=pp)
    )
    monkeypatch.setattr(parallel_state, "get_node_count", lambda: 1)
    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather)
    monkeypatch.setattr(
        warmup,
        "resolve_rank_flashinfer_autotune_file",
        lambda _runner: tmp_path / f"autotune_dp0_rank{tls.rank}.json",
    )
    monkeypatch.setattr(warmup, "flashinfer_autotune_skip_ops", lambda _runner: None)
    monkeypatch.setattr(
        warmup, "_flashinfer_autotune_token_counts", lambda _runner: (128,)
    )
    monkeypatch.setattr(warmup, "replayssm_autotune_warmup", lambda _runner: None)
    monkeypatch.setattr(warmup, "_autotune_kimi_k3_kda_qkvg", lambda _model: None)

    def run_rank(rank: int) -> None:
        tls.rank = rank
        tls.autotune_group = None
        stage = rank // tp
        runner = _make_runner([])
        runner.vllm_config.parallel_config.pipeline_parallel_size = pp

        def dummy_run(**kwargs):
            dummy_run_counts[rank] += 1
            active_groups[rank].append(tls.autotune_group)
            if current_tune_mode.get(rank):
                for b in current_buckets.get(rank, ()):
                    key = f"stage{stage}_op_m{b}"
                    if key not in tuners[rank].data:
                        tuned_buckets_by_rank[rank].append(b)
                        tuners[rank].data[key] = [f"tactic_{b}", stage]
                        tuners[rank]._dirty = True

        runner._dummy_run.side_effect = dummy_run
        flashinfer_autotune(runner)

    # Cold run: sharded tuning + merge + post-merge verification pass + save.
    with ThreadPoolExecutor(max_workers=world_size) as pool:
        list(pool.map(run_rank, range(world_size)))

    expected_buckets = [1, 2, 4, 8, 16, 32, 64, 128]
    for stage in range(pp):
        stage_ranks = range(stage * tp, (stage + 1) * tp)
        expected_group = world_sync if pp == 1 else tp_syncs[stage]
        stage_tuned = [b for r in stage_ranks for b in tuned_buckets_by_rank[r]]
        # Each bucket in the stage was tuned by exactly one rank (0 re-profiles
        # during the post-merge unsharded verification pass).
        assert sorted(stage_tuned) == expected_buckets
        # Sharded pass disables per-tactic group; post-merge pass restores it.
        assert all(active_groups[r] == [None, expected_group] for r in stage_ranks)
        # Every rank persisted an identical, complete merged config file.
        saved_texts = [
            (tmp_path / f"autotune_dp0_rank{r}.json").read_text() for r in stage_ranks
        ]
        assert len(set(saved_texts)) == 1
        saved = json.loads(saved_texts[0])
        assert {k for k in saved if k != "_metadata"} == {
            f"stage{stage}_op_m{b}" for b in expected_buckets
        }

    # Warm restart: fresh tuners load merged per-rank files and skip dummy runs.
    for r in range(world_size):
        tuners[r] = _FakeTuner()
        dummy_run_counts[r] = 0
    with ThreadPoolExecutor(max_workers=world_size) as pool:
        list(pool.map(run_rank, range(world_size)))
    assert all(count == 0 for count in dummy_run_counts.values())
    for r in range(world_size):
        assert len(tuners[r].data) == len(expected_buckets)


def test_merge_sharded_failure_clears_cache_and_dirty_flag(monkeypatch):
    """A failed merge load must clear _dirty even if clear_cache does not."""
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        merge_sharded_flashinfer_autotune_configs,
    )

    class _StickyDirtyTuner:
        def __init__(self) -> None:
            self._dirty = True
            self.cleared = False

        def save_configs(self, path: str) -> None:
            Path(path).write_text(json.dumps({"_metadata": {}, "op_a": ["R", 1]}))

        def clear_cache(self) -> None:
            self.cleared = True
            # Intentionally leave _dirty=True to verify defensive reset.

        def load_configs(self, _path: str) -> bool:
            return True

    tuner = _StickyDirtyTuner()
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())

    def fake_gather(out, obj, *, group):
        if isinstance(obj, bool):
            out[:] = [True, False]
        else:
            out[:] = [obj, obj]

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_gather)
    assert merge_sharded_flashinfer_autotune_configs(tuner, group) is False
    assert tuner.cleared is True
    assert tuner._dirty is False


def test_merge_ignores_underscore_meta_keys(monkeypatch):
    """FlashInfer reserves underscore-prefixed top-level keys for metadata."""
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        merge_flashinfer_autotune_configs,
        merge_sharded_flashinfer_autotune_configs,
    )

    # Non-empty configs must strip per-rank `_generation` and future `_`-keys.
    merged = merge_flashinfer_autotune_configs(
        [
            {
                "_metadata": {"v": 1},
                "_generation": "hash0",
                "_schema": 2,
                "op_a": ["R", 1],
            },
            {
                "_metadata": {"v": 1},
                "_generation": "hash1",
                "_schema": 2,
                "op_b": ["R", 2],
            },
        ]
    )
    assert "_generation" not in merged
    assert "_schema" not in merged
    assert set(merged) == {"_metadata", "op_a", "op_b"}

    # Empty configs containing only underscore metadata keys must not merge.
    class _EmptyMetaTuner:
        def __init__(self) -> None:
            self.load_called = False

        def save_configs(self, path: str) -> None:
            Path(path).write_text(
                json.dumps(
                    {
                        "_metadata": {"v": 1},
                        "_generation": "empty_sha256",
                        "_schema": 2,
                    }
                )
            )

        def clear_cache(self) -> None:
            pass

        def load_configs(self, _path: str) -> bool:
            self.load_called = True
            return True

    tuner = _EmptyMetaTuner()
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())

    def fake_gather(out, obj, *, group):
        out[:] = [obj, obj]

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_gather)
    assert merge_sharded_flashinfer_autotune_configs(tuner, group) is False
    assert tuner.load_called is False


def test_flashinfer_autotune_sharded_oom_recovery_and_multi_pass(monkeypatch, tmp_path):
    """Verify two invariants on sharded multi-pass runs:
    1. Stride sharding keeps buckets on the same rank across pass 1 and pass 2
       so pass 2 reuses pass 1's in-memory configs without an intermediate merge.
    2. If a rank bails out early on OOM during the sharded pass (group=None),
       the post-merge unsharded pass (group restored) fills only the missing
       buckets in lockstep while skipping all already-cached buckets.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from vllm.distributed import parallel_state

    world_size = 4
    tls = threading.local()

    class _SyncGroup:
        def __init__(self) -> None:
            self.world_size = world_size
            self._barrier = threading.Barrier(world_size, timeout=5.0)
            self._gather_barrier = threading.Barrier(world_size, timeout=5.0)
            self._gather_buf: list[Any] = [None] * world_size

        def view(self, rank: int) -> Any:
            parent = self

            class _View:
                rank_in_group = rank
                world_size = parent.world_size
                cpu_group = parent

                def barrier(self) -> None:
                    parent._barrier.wait()

                def gather(self, out: list[Any], obj: Any) -> None:
                    parent._gather_buf[rank] = obj
                    parent._gather_barrier.wait()
                    out[:] = list(parent._gather_buf)
                    parent._gather_barrier.wait()

            return _View()

    world_sync = _SyncGroup()

    class _TwoLayerTuner:
        def __init__(self) -> None:
            self.file_configs: dict[str, Any] = {}
            self.profiling_cache: dict[str, Any] = {}
            self._dirty = False

        def clear_cache(self) -> None:
            self.file_configs.clear()
            self.profiling_cache.clear()
            self._dirty = False

        def has_entry(self, key: str) -> bool:
            return key in self.profiling_cache or key in self.file_configs

        def record(self, key: str, value: Any) -> None:
            self.profiling_cache[key] = value
            self._dirty = True

        def save_configs(self, path: str) -> None:
            merged = {**self.file_configs, **self.profiling_cache}
            payload = {
                "_metadata": {"gpu": "H100"},
                "_generation": "gen_hash",
                **merged,
            }
            Path(path).write_text(json.dumps(payload, indent=2))

        def load_configs(self, path: str) -> bool:
            raw = json.loads(Path(path).read_text())
            self.file_configs = {k: v for k, v in raw.items() if not k.startswith("_")}
            self._dirty = False
            return True

    tuners = {r: _TwoLayerTuner() for r in range(world_size)}
    current_buckets: dict[int, tuple[int, ...]] = {}
    pass1_buckets = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
    pass2_buckets = (1, 2, 4, 8, 16, 32, 64, 128)
    pass2_base_reprofiles: list[tuple[int, int]] = []
    pass2_deferred_profiles: list[int] = []
    post_merge_filled: dict[int, list[int]] = {r: [] for r in range(world_size)}
    lock = threading.Lock()

    @contextmanager
    def fake_autotune(*, tune_mode: bool = True, tuning_buckets=None, **kwargs):
        r = tls.rank
        prev = current_buckets.get(r, ())
        if tuning_buckets is not None:
            current_buckets[r] = tuple(tuning_buckets)
        try:
            yield
        finally:
            current_buckets[r] = prev

    def fake_set_group(group: Any) -> None:
        tls.autotune_group = group

    autotuner_mod = ModuleType("flashinfer.autotuner")
    monkeypatch.setattr(
        autotuner_mod,
        "AutoTuner",
        SimpleNamespace(get=lambda: tuners[tls.rank]),
        raising=False,
    )
    monkeypatch.setattr(
        autotuner_mod, "set_autotune_process_group", fake_set_group, raising=False
    )
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", autotuner_mod)
    _autotune_identity(monkeypatch, {"gpu": "H100", "ver": "0.7.7"})
    monkeypatch.setattr(fi_utils, "has_flashinfer_autotune_v2", lambda: True)
    monkeypatch.setattr(
        fi_utils, "has_flashinfer_rank_independent_autotune", lambda: True
    )
    monkeypatch.setattr(fi_utils, "autotune", fake_autotune)
    monkeypatch.setattr(
        fi_utils,
        "flashinfer_get_hybrid_num_tokens_buckets",
        lambda max_m: pass1_buckets if max_m == 8192 else pass2_buckets,
    )
    monkeypatch.setattr(
        parallel_state, "get_world_group", lambda: world_sync.view(tls.rank)
    )
    monkeypatch.setattr(
        parallel_state, "get_tp_group", lambda: world_sync.view(tls.rank)
    )
    monkeypatch.setattr(
        parallel_state, "get_pp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(parallel_state, "get_node_count", lambda: 1)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, obj, *, group: world_sync.view(tls.rank).gather(out, obj),
    )
    monkeypatch.setattr(
        warmup,
        "resolve_rank_flashinfer_autotune_file",
        lambda _runner: tmp_path / f"autotune_dp0_rank{tls.rank}.json",
    )
    monkeypatch.setattr(warmup, "flashinfer_autotune_skip_ops", lambda _runner: None)
    monkeypatch.setattr(
        warmup, "_flashinfer_autotune_token_counts", lambda _runner: (8192, 128)
    )
    monkeypatch.setattr(warmup, "replayssm_autotune_warmup", lambda _runner: None)
    monkeypatch.setattr(warmup, "_autotune_kimi_k3_kda_qkvg", lambda _model: None)

    def run_rank(rank: int) -> None:
        tls.rank = rank
        tls.autotune_group = None
        runner = _make_runner([])

        def dummy_run(*, num_tokens, **kwargs):
            tuner = tuners[rank]
            in_sharded_pass = tls.autotune_group is None
            for b in current_buckets[rank]:
                base_key = f"('base_op', 'RunnerA', (({b},),))"
                if not tuner.has_entry(base_key):
                    # Simulate FlashInfer's group=None early-return on OOM
                    # for rank 1 at M=512 (leaving M=512 and M=8192 untuned).
                    if in_sharded_pass and rank == 1 and b >= 512:
                        break
                    if in_sharded_pass and num_tokens == 128:
                        with lock:
                            pass2_base_reprofiles.append((rank, b))
                    if not in_sharded_pass:
                        post_merge_filled[rank].append(b)
                    tuner.record(base_key, ["RunnerA", b])
            if num_tokens == 128:
                for b in current_buckets[rank]:
                    def_key = f"('deferred_moe', 'RunnerB', (({b},),))"
                    if not tuner.has_entry(def_key):
                        if in_sharded_pass:
                            with lock:
                                pass2_deferred_profiles.append(b)
                        tuner.record(def_key, ["RunnerB", b])

        runner._dummy_run.side_effect = dummy_run
        flashinfer_autotune(runner)

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        list(pool.map(run_rank, range(world_size)))

    # Stride sharding kept pass-2 buckets on their pass-1 rank (0 re-profiles).
    assert pass2_base_reprofiles == []
    # Deferred-MoE ops in pass 2 were sharded cleanly (each bucket tuned once).
    assert sorted(pass2_deferred_profiles) == list(pass2_buckets)
    # Post-merge unsharded pass (group restored) filled ONLY the two buckets
    # rank 1 bailed out on (512, 8192) across every rank in lockstep.
    assert all(post_merge_filled[r] == [512, 8192] for r in range(world_size))
    # Every rank persisted the complete, byte-identical union of all configs.
    saved_texts = [
        (tmp_path / f"autotune_dp0_rank{r}.json").read_text() for r in range(world_size)
    ]
    assert len(set(saved_texts)) == 1
    saved = json.loads(saved_texts[0])
    assert {k for k in saved if not k.startswith("_")} == (
        {f"('base_op', 'RunnerA', (({b},),))" for b in pass1_buckets}
        | {f"('deferred_moe', 'RunnerB', (({b},),))" for b in pass2_buckets}
    )


def test_can_shard_checks_draft_model_shape_digest(monkeypatch):
    """Mismatched speculative draft model shapes must disable sharding."""
    from vllm.model_executor.warmup import flashinfer_autotune_cache as cache_mod
    from vllm.utils import flashinfer as fi_utils

    monkeypatch.setattr(
        fi_utils, "has_flashinfer_rank_independent_autotune", lambda: True
    )
    monkeypatch.setattr(cache_mod, "_flashinfer_identity", lambda: ("gpu", "0.7.7"))

    base = torch.nn.Linear(4, 4)
    draft_a = torch.nn.Linear(4, 4)
    draft_b = torch.nn.Linear(8, 4)
    runner = SimpleNamespace(get_model=lambda: base, get_draft_model=lambda: draft_a)
    group = SimpleNamespace(world_size=2, cpu_group=object())

    other_sig = (
        ("gpu", "0.7.7"),
        cache_mod._model_param_shape_digest(base),
        cache_mod._model_param_shape_digest(draft_b),
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, obj, *, group: out.__setitem__(slice(None), [obj, other_sig]),
    )
    assert cache_mod.can_shard_flashinfer_autotune(runner, group) is False
