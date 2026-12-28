# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

import vllm.distributed.parallel_state as ps
import vllm.model_executor.warmup.kernel_warmup as warmup
import vllm.utils.flashinfer as fi_utils
from tests.config_utils import create_test_model_config
from tests.single_rank_group import SingleRankGroup
from vllm.config import VllmConfig

pytestmark = pytest.mark.cpu_test

NON_CUTEDSL = "MoERunner"
WARP = "CuteDSLMxfp8WarpSplitKRunner"
MOE_CUTE = "CuteDslFusedMoERunner"


def _entry(m: int, runner: str = "CuteDSLMxfp8GemmRunner", *, moe: bool = False):
    extras = "(torch.bfloat16, 8, False)" if moe else "('torch.bfloat16', True)"
    return f"('op', '{runner}', (({m}, 5120), (5120, 1792)), {extras})", [runner, 0]


def _ev(*buckets: int) -> list[tuple[bool, int | str]]:
    return [(False, m) for m in buckets] + [(False, "mm")]


class _Group:
    def __init__(self, members, rank, cpu_group=None):
        self.ranks = tuple(members)
        self.rank_in_group = self.ranks.index(rank)
        self.world_size = len(self.ranks)
        self.cpu_group = self if cpu_group is None else cpu_group

    def barrier(self):
        if self.cpu_group is not self:
            dist.barrier(group=self.cpu_group)


class _ReplayRunner:
    speculator = None

    def __init__(self, max_tokens, jit, pp, is_moe):
        self.model = torch.nn.Identity()
        self.vllm_config = VllmConfig()
        self.vllm_config.kernel_config.enable_jit_warmup = jit
        self.vllm_config.parallel_config.pipeline_parallel_size = pp
        if pp > 1:
            from transformers import MixtralConfig

            self.vllm_config.model_config = create_test_model_config(
                MixtralConfig() if is_moe else None
            )
        self.scheduler_config = self.vllm_config.scheduler_config
        self.scheduler_config.max_num_batched_tokens = self.max_num_tokens = max_tokens
        self.tuning = True
        self.events = []

    def get_model(self):
        return self.model

    def get_draft_model(self):
        return None

    def _dummy_run(self, *, num_tokens, **kwargs):
        self.events.append((self.tuning, num_tokens))

    @contextmanager
    def autotune(self, *, tune_mode=True, **kwargs):
        prev, self.tuning = self.tuning, tune_mode
        try:
            yield
        finally:
            self.tuning = prev


def _replay(
    monkeypatch,
    cache_path,
    *,
    tuner,
    max_tokens: int = 8192,
    jit: bool = True,
    pp: int = 1,
    is_moe: bool = False,
    buckets: tuple[int, ...] = (1, 16, 128, 8192),
    world=None,
    tp=None,
    ep=None,
    is_first_pp: bool = True,
) -> list[tuple[bool, int | str]]:
    world = world or SingleRankGroup()
    runner = _ReplayRunner(max_tokens, jit, pp, is_moe)
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.autotuner",
        SimpleNamespace(
            AutoTuner=SimpleNamespace(get=lambda: tuner),
            set_autotune_process_group=lambda _g: None,
        ),
    )
    pp_grp = _Group(range(pp), 0 if is_first_pp else 1)

    def record_encoder(runner):
        if is_first_pp:
            runner.events.append((runner.tuning, "mm"))

    for mod, name, fn in (
        (ps, "get_world_group", lambda: world),
        (ps, "get_tp_group", lambda: tp or world),
        (ps, "get_ep_group", lambda: ep),
        (ps, "get_pp_group", lambda: pp_grp),
        (fi_utils, "has_flashinfer_autotune_v2", lambda: False),
        (fi_utils, "autotune", runner.autotune),
        (fi_utils, "flashinfer_get_hybrid_num_tokens_buckets", lambda _: buckets),
        (warmup, "resolve_rank_flashinfer_autotune_file", lambda _: cache_path),
        (warmup, "_run_flashinfer_autotune_mm_encoder", record_encoder),
    ):
        monkeypatch.setattr(mod, name, fn)

    warmup.flashinfer_autotune(runner)
    return runner.events


@pytest.mark.parametrize(
    "entries,jit,expected",
    [
        (
            (
                _entry(16, MOE_CUTE, moe=True),
                _entry(1, WARP),
                _entry(128, NON_CUTEDSL),
                _entry(8192, NON_CUTEDSL),
            ),
            True,
            _ev(1, 16),
        ),
        ((_entry(16, MOE_CUTE, moe=True), _entry(1, WARP)), False, []),
        ((_entry(128, NON_CUTEDSL), _entry(8192, NON_CUTEDSL)), True, []),
        ((_entry(1369), _entry(128, NON_CUTEDSL)), True, _ev()),
    ],
    ids=["low-m-excludes-high-m", "jit-disabled", "non-cutedsl-only", "non-text-mm"],
)
def test_cutedsl_cache_hit_replay(monkeypatch, tmp_path, entries, jit, expected):
    tuner = pytest.importorskip("flashinfer.autotuner").AutoTuner()
    cache_path = tmp_path / "autotune_configs_dp0_rank0.json"
    cache_path.write_text(json.dumps(dict(entries)))
    assert _replay(monkeypatch, cache_path, tuner=tuner, jit=jit) == expected


@pytest.mark.parametrize(
    "max_tokens,entries,expected",
    [
        (
            21504,
            (
                _entry(16, MOE_CUTE, moe=True),
                _entry(16384, NON_CUTEDSL),
                _entry(32768),
            ),
            _ev(16, 21504),
        ),
        (21504, (_entry(21504, MOE_CUTE, moe=True),), _ev(21504)),
        (21504, (_entry(65536),), _ev()),
        (3000, (_entry(3072), _entry(2560, NON_CUTEDSL)), _ev(3000)),
    ],
    ids=["rounded-power-of-two", "exact-cap", "above-cap", "rounded-linear"],
)
def test_cutedsl_cache_hit_off_grid_max_tokens(
    monkeypatch, tmp_path, max_tokens, entries, expected
):
    tuner = pytest.importorskip("flashinfer.autotuner").AutoTuner()
    fi_moe_utils = pytest.importorskip("flashinfer.fused_moe.utils")
    cache_path = tmp_path / "autotune_configs_dp0_rank0.json"
    cache_path.write_text(json.dumps(dict(entries)))
    buckets = fi_moe_utils.get_hybrid_num_tokens_buckets(max_tokens)
    events = _replay(
        monkeypatch, cache_path, tuner=tuner, max_tokens=max_tokens, buckets=buckets
    )
    assert events == expected


class _RankTuner:
    """Load per-rank winners without requiring FlashInfer in spawned processes."""

    def __init__(self):
        self._dirty = False
        self._file_configs = {}
        self.reject_load = False

    def load_configs(self, path):
        if self.reject_load:
            return False
        self._file_configs = json.loads(Path(path).read_text())
        self._file_configs.pop("_metadata", None)
        return True

    def clear_cache(self):
        self._file_configs.clear()


@pytest.mark.parametrize(
    "dp,pp,tp,is_moe,rank_buckets,expected",
    [
        (1, 1, 4, False, [(1, 16), (16, 128), (), ()], [_ev(1, 16, 128)] * 4),
        (1, 2, 2, False, [(16,), (), (), ()], [_ev(16), _ev(16), [], []]),
        (2, 2, 1, True, [(16,), (), (), ()], [_ev(16), [], _ev(16), []]),
    ],
    ids=["pp1-tp4-mixed-union", "pp2-tp2-dense-stages", "pp2-dp2-tp1-moe-stage-dp"],
)
def test_multirank_mixed_cutedsl_caches(
    monkeypatch, tmp_path, dp, pp, tp, is_moe, rank_buckets, expected
):
    ranks = torch.arange(4).reshape(dp, pp, tp)
    tp_of = {r: tuple(row) for row in ranks.reshape(-1, tp).tolist() for r in row}
    ep_of = {
        r: tuple(row)
        for row in ranks.transpose(0, 1).reshape(pp, dp * tp).tolist()
        for r in row
    }

    def fake_gather(out, obj, group):
        out[:] = (
            [(True, rank_buckets[r]) for r in group.ranks]
            if isinstance(obj[0], bool)
            else [("{}", 2)] * group.world_size
        )
        assert out[group.rank_in_group] == obj

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_gather)
    actual = []
    for r in range(4):
        entries = [_entry(m) for m in rank_buckets[r]]
        entries += [_entry(128 + i, NON_CUTEDSL) for i in range(2 - len(entries))]
        p = tmp_path / f"autotune_rank{r}.json"
        p.write_text(json.dumps({"_metadata": {}, **dict(entries)}))
        actual.append(
            _replay(
                monkeypatch,
                p,
                tuner=_RankTuner(),
                max_tokens=256,
                pp=pp,
                is_moe=is_moe,
                buckets=(1, 16, 128, 256),
                world=_Group((0, 1, 2, 3), r),
                tp=_Group(tp_of[r], r),
                ep=_Group(ep_of[r], r) if is_moe else None,
                is_first_pp=((r // tp) % pp == 0),
            )
        )

    assert actual == expected


def _mixed_cache_rank(rank, tmp_path):
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            world = _Group(range(2), rank, dist.group.WORLD)
            path = tmp_path / f"rank{rank}.json"
            key, winner = _entry(128 if rank == 0 else 16)
            path.write_text(json.dumps({key: winner}))
            monkeypatch.setitem(sys.modules, "flashinfer.fused_moe.utils", None)
            tuner = _RankTuner()
            events = _replay(monkeypatch, path, tuner=tuner, world=world)
            assert events == _ev(16, 128), (rank, events)
            assert tuner._file_configs == {key: winner}

            if rank == 1:
                path.write_text(json.dumps({"('op', 'runner', {}, ())": winner}))
            events = _replay(monkeypatch, path, tuner=tuner, world=world)
            assert events == _ev(1, 16, 128, 8192), (rank, events)

            tuner.reject_load = rank == 1
            events = _replay(monkeypatch, path, tuner=tuner, world=world)
            assert events == [(True, 8192), (True, "mm")], (rank, events)
            assert not tuner._file_configs
    finally:
        dist.destroy_process_group()


def test_two_rank_mixed_cache_replay_and_miss(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    torch.multiprocessing.spawn(_mixed_cache_rank, args=(tmp_path,), nprocs=2)
