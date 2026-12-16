# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

import vllm.model_executor.warmup.kernel_warmup as warmup
import vllm.utils.flashinfer as fi_utils
from vllm.model_executor.warmup.kernel_warmup import flashinfer_autotune

pytestmark = pytest.mark.cpu_test


def _make_runner(
    *,
    max_tokens: int = 8192,
    enable_jit_warmup: bool = True,
    pp: int = 1,
    is_moe: bool = False,
):
    return SimpleNamespace(
        max_num_tokens=max_tokens,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(is_moe=is_moe),
            attention_config=SimpleNamespace(hisparse_config=None),
            kernel_config=SimpleNamespace(enable_jit_warmup=enable_jit_warmup),
            parallel_config=SimpleNamespace(
                enable_elastic_ep=False,
                nnodes=1,
                pipeline_parallel_size=pp,
                data_parallel_rank=0,
            ),
        ),
        get_model=Mock(return_value=SimpleNamespace(modules=Mock(return_value=[]))),
        _dummy_run=Mock(),
        speculator=None,
    )


def _gemm_entry(num_tokens: int, runner: str = "CuteDSLMxfp8GemmRunner"):
    key = (
        f"('mxfp8_gemm', '{runner}', "
        f"(({num_tokens}, 5120), (5120, 1792), (-1,), (0,)), "
        "('torch.bfloat16', True))"
    )
    return key, [runner, [[128, 128], [1, 1], False, False, 1]]


def _moe_entry(num_tokens: int, runner: str = "CuteDslFusedMoERunner"):
    key = (
        f"('trtllm::fused_moe::gemm1', '{runner}', "
        f"(({num_tokens}, 6144), (32, 6144, 6144)), "
        "(torch.bfloat16, torch.bfloat16, 8, False))"
    )
    return key, [runner, 7]


def _non_cutedsl_entry(num_tokens: int):
    return _moe_entry(num_tokens, "MoERunner")


def _cache_json(*entries: tuple[str, Any], with_metadata: bool = False) -> str:
    data: dict[str, Any] = {"_metadata": {}} if with_metadata else {}
    data.update(entries)
    return json.dumps(data)


def _replay_events(buckets: tuple[int, ...]) -> list[tuple[str, bool, int | None]]:
    return [(kind, False, m) for m in buckets for kind in ("dummy", "indexer")] + [
        ("mm", False, None)
    ]


def _patch_common(monkeypatch, buckets: tuple[int, ...], autotune_ctx, indexer_fn):
    monkeypatch.setattr(fi_utils, "has_flashinfer_autotune_v2", lambda: False)
    monkeypatch.setattr(fi_utils, "autotune", autotune_ctx)
    monkeypatch.setattr(
        fi_utils, "flashinfer_get_hybrid_num_tokens_buckets", lambda _: buckets
    )
    monkeypatch.setattr(warmup, "_flashinfer_autotune_skip_ops", lambda _: None)
    monkeypatch.setattr(warmup, "replayssm_autotune_warmup", lambda _: None)
    monkeypatch.setattr(warmup, "_autotune_kimi_k3_kda_qkvg", lambda _: None)
    attn_mod = SimpleNamespace(autotune_indexer_wq_b=indexer_fn)
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.deepseek_v41",
        SimpleNamespace(attention=attn_mod),
    )
    monkeypatch.setitem(sys.modules, "vllm.models.deepseek_v41.attention", attn_mod)


@pytest.mark.parametrize(
    "entries,enable_jit_warmup,expected_events",
    [
        (
            (
                _gemm_entry(1, "CuteDSLMxfp8WarpSplitKRunner"),
                _moe_entry(16),
                _non_cutedsl_entry(128),
                _non_cutedsl_entry(8192),
            ),
            True,
            _replay_events((1, 16)),
        ),
        ((_gemm_entry(1), _moe_entry(16), _non_cutedsl_entry(8192)), False, []),
        ((_non_cutedsl_entry(128), _non_cutedsl_entry(8192)), True, []),
        ((_gemm_entry(1369), _non_cutedsl_entry(128)), True, _replay_events(())),
        (
            (_gemm_entry(16), ("legacy_key", ["CuteDSLFp4GemmRunner", 0])),
            True,
            _replay_events((1, 16, 128, 8192)),
        ),
    ],
    ids=[
        "low-m-cutedsl-excludes-high-m",
        "jit-warmup-disabled",
        "non-cutedsl-only",
        "non-text-bucket-still-runs-mm",
        "unparseable-key-falls-back-to-all",
    ],
)
def test_cutedsl_cache_hit_replay(
    monkeypatch, tmp_path, entries, enable_jit_warmup, expected_events
):
    """Real AutoTuner cache hit replays only matching CuTeDSL buckets and MM
    encoder in sorted order under `tune_mode=False`."""
    fi_autotuner = pytest.importorskip("flashinfer.autotuner")
    tuner = fi_autotuner.AutoTuner.get()
    tuner.clear_cache()

    cache_path = tmp_path / "autotune_configs_dp0_rank0.json"
    cache_path.write_text(_cache_json(*entries))

    mode_stack: list[bool] = []
    events: list[tuple[str, bool, int | None]] = []

    @contextmanager
    def record_autotune(*, tune_mode=True, **kwargs):
        assert torch.is_inference_mode_enabled()
        mode_stack.append(tune_mode)
        try:
            yield
        finally:
            mode_stack.pop()

    runner = _make_runner(max_tokens=8192, enable_jit_warmup=enable_jit_warmup)

    def record_dummy(*, num_tokens: int, randomize_inputs: bool = False, **kwargs):
        assert randomize_inputs is True
        events.append(("dummy", mode_stack[-1], num_tokens))

    runner._dummy_run.side_effect = record_dummy

    monkeypatch.setattr(fi_autotuner, "set_autotune_process_group", lambda _g: None)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_world_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1, cpu_group=None),
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group",
        lambda: SimpleNamespace(world_size=1),
    )
    monkeypatch.setattr(
        warmup, "resolve_rank_flashinfer_autotune_file", lambda _: cache_path
    )
    monkeypatch.setattr(
        warmup,
        "_run_flashinfer_autotune_mm_encoder",
        lambda _runner: events.append(("mm", mode_stack[-1], None)),
    )
    _patch_common(
        monkeypatch,
        (1, 16, 128, 8192),
        record_autotune,
        lambda _model, n: events.append(("indexer", mode_stack[-1], n)),
    )

    try:
        flashinfer_autotune(runner)
    finally:
        tuner.clear_cache()

    assert events == expected_events


class _ConcurrentGroup:
    """Multi-threaded collective group; rank splits fail on barrier mismatch."""

    def __init__(self, ranks: tuple[int, ...], timeout: float = 5.0):
        self.ranks = ranks
        self.world_size = len(ranks)
        self._barrier = threading.Barrier(self.world_size, timeout=timeout)
        self._slots: list[Any] = [None] * self.world_size
        self._tags: list[str] = [""] * self.world_size

    def _sync_tag(self, idx: int, tag: str) -> None:
        self._tags[idx] = tag
        self._barrier.wait()
        tags = list(self._tags)
        self._barrier.wait()
        assert len(set(tags)) == 1, f"Collective mismatch on {self.ranks}: {tags}"

    def all_gather_object(self, idx: int, out: list[Any], obj: Any) -> None:
        self._sync_tag(idx, "all_gather")
        self._slots[idx] = obj
        self._barrier.wait()
        out[:] = list(self._slots)
        self._barrier.wait()

    def barrier(self, idx: int, tag: str = "barrier") -> None:
        self._sync_tag(idx, tag)

    def handle(self, idx: int) -> SimpleNamespace:
        h = SimpleNamespace(
            rank_in_group=idx,
            world_size=self.world_size,
            all_gather_object=lambda out, obj: self.all_gather_object(idx, out, obj),
            barrier=lambda tag="barrier": self.barrier(idx, tag),
        )
        h.cpu_group = h
        return h


class _PerRankTuner:
    def __init__(self):
        self._file_configs: dict[str, tuple[str, Any]] = {}
        self._dirty = False

    def load_configs(self, path: str) -> bool:
        raw = json.loads(Path(path).read_text())
        self._file_configs = {
            k: (v[0], v[1]) for k, v in raw.items() if k != "_metadata"
        }
        return True

    def clear_cache(self) -> None:
        self._file_configs.clear()

    def save_configs(self, path: str) -> None:
        raise AssertionError("save_configs should not be called on cache hit")


@pytest.mark.parametrize(
    "dp,pp,tp,is_moe,rank_caches,expected_buckets,expected_mm",
    [
        # PP=1, TP=4: mixed CuTeDSL & non-CuTeDSL + asymmetric buckets share the
        # same fingerprint and replay the sorted union [1, 16, 128] in lockstep.
        (
            1,
            1,
            4,
            False,
            [
                (_gemm_entry(1), _gemm_entry(16)),
                (_gemm_entry(16), _moe_entry(128)),
                (_non_cutedsl_entry(1), _non_cutedsl_entry(128)),
                (_non_cutedsl_entry(1), _non_cutedsl_entry(128)),
            ],
            [[1, 16, 128]] * 4,
            [1] * 4,
        ),
        # PP=2, TP=2: stage 0 (ranks 0,1) replays [16]; stage 1 (ranks 2,3) skips.
        (
            1,
            2,
            2,
            False,
            [
                (_gemm_entry(16), _non_cutedsl_entry(128)),
                (_non_cutedsl_entry(16), _non_cutedsl_entry(128)),
                (_non_cutedsl_entry(16), _non_cutedsl_entry(128)),
                (_non_cutedsl_entry(16), _non_cutedsl_entry(128)),
            ],
            [[16], [16], [], []],
            [1, 1, 0, 0],
        ),
        # PP=2, DP=2, TP=1 MoE: stage-0 DP peers are ranks (0, 2) and stage-1
        # peers are (1, 3). Rank 0's CuTeDSL winner must synchronize with rank 2
        # so DP collectives in `_dummy_run` do not deadlock.
        (
            2,
            2,
            1,
            True,
            [
                (_gemm_entry(16),),
                (_non_cutedsl_entry(16),),
                (_non_cutedsl_entry(16),),
                (_non_cutedsl_entry(16),),
            ],
            [[16], [], [16], []],
            [1, 0, 1, 0],
        ),
    ],
    ids=[
        "pp1-tp4-mixed-union",
        "pp2-tp2-heterogeneous-stages",
        "pp2-dp2-tp1-moe-same-stage-dp-peers",
    ],
)
def test_multirank_mixed_cutedsl_caches_replay_in_lockstep(
    monkeypatch,
    tmp_path,
    dp,
    pp,
    tp,
    is_moe,
    rank_caches,
    expected_buckets,
    expected_mm,
):
    """Mixed per-rank caches synchronize replay across collaborating peers."""
    world_size = dp * pp * tp
    cache_paths = [
        tmp_path / f"autotune_configs_rank{r}.json" for r in range(world_size)
    ]
    for path, entries in zip(cache_paths, rank_caches):
        path.write_text(_cache_json(*entries, with_metadata=True))

    # Matches parallel_state.py layout: DP x PP x TP.
    all_ranks = torch.arange(world_size).reshape(dp, pp, tp)
    world_group = _ConcurrentGroup(tuple(range(world_size)))
    tp_groups = {
        r: (g, list(g.ranks).index(r))
        for row in all_ranks.reshape(-1, tp).tolist()
        for g in [_ConcurrentGroup(tuple(row))]
        for r in g.ranks
    }
    stage_groups = {
        r: (g, list(g.ranks).index(r))
        for row in all_ranks.transpose(0, 1).reshape(pp, dp * tp).tolist()
        for g in [_ConcurrentGroup(tuple(row))]
        for r in g.ranks
    }

    tls = threading.local()
    tuners = [_PerRankTuner() for _ in range(world_size)]
    replayed: list[list[int]] = [[] for _ in range(world_size)]
    mm_calls = [0] * world_size
    errors: list[BaseException] = []

    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, obj, group=None: group.all_gather_object(out, obj),
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.autotuner",
        SimpleNamespace(
            AutoTuner=SimpleNamespace(get=lambda: tuners[tls.rank]),
            set_autotune_process_group=lambda _g: None,
        ),
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_world_group",
        lambda: world_group.handle(tls.rank),
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_tp_group",
        lambda: tp_groups[tls.rank][0].handle(tp_groups[tls.rank][1]),
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_ep_group",
        lambda: stage_groups[tls.rank][0].handle(stage_groups[tls.rank][1]),
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group",
        lambda: SimpleNamespace(
            world_size=pp, is_first_rank=((tls.rank // tp) % pp == 0)
        ),
    )
    monkeypatch.setattr(
        warmup,
        "resolve_rank_flashinfer_autotune_file",
        lambda _r: cache_paths[tls.rank],
    )

    def mm_encoder(_runner):
        # Encoder only runs on first PP stage and synchronizes over TP.
        if (tls.rank // tp) % pp == 0:
            g, idx = tp_groups[tls.rank]
            g.barrier(idx, "mm_encoder")
            mm_calls[tls.rank] += 1

    monkeypatch.setattr(warmup, "_run_flashinfer_autotune_mm_encoder", mm_encoder)
    _patch_common(
        monkeypatch,
        (1, 16, 128, 256),
        lambda **kwargs: contextmanager(lambda: (yield))(),
        lambda _model, _n: None,
    )

    def run_rank(rank: int) -> None:
        tls.rank = rank
        runner = _make_runner(max_tokens=256, pp=pp, is_moe=is_moe)

        def collective_dummy_run(*, num_tokens: int, **kwargs):
            # Synchronize across same-stage DP x TP peers (independent of
            # kernel_warmup's group selection) to catch cross-DP splits.
            g, idx = stage_groups[rank]
            g.barrier(idx, f"dummy_run:{num_tokens}")
            replayed[rank].append(num_tokens)

        runner._dummy_run.side_effect = collective_dummy_run
        try:
            flashinfer_autotune(runner)
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=run_rank, args=(r,), daemon=True)
        for r in range(world_size)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive(), "Deadlock detected in multi-rank warmup replay"

    assert not errors, f"Rank thread errors: {errors}"
    assert replayed == expected_buckets
    assert mm_calls == expected_mm
