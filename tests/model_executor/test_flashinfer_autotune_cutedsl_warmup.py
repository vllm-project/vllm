# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

import vllm.distributed.parallel_state as ps
import vllm.model_executor.warmup.kernel_warmup as warmup
import vllm.utils.flashinfer as fi_utils
from vllm.model_executor.warmup.kernel_warmup import flashinfer_autotune

pytestmark = pytest.mark.cpu_test

NON_CUTEDSL = "MoERunner"
WARP = "CuteDSLMxfp8WarpSplitKRunner"
MOE_CUTE = "CuteDslFusedMoERunner"


def _entry(m: int, runner: str = "CuteDSLMxfp8GemmRunner", *, moe: bool = False):
    extras = "(torch.bfloat16, 8, False)" if moe else "('torch.bfloat16', True)"
    return f"('op', '{runner}', (({m}, 5120), (5120, 1792)), {extras})", [runner, 0]


def _ev(*buckets: int) -> list[tuple[bool, int | str]]:
    return [(False, m) for m in buckets] + [(False, "mm")]


@pytest.fixture
def replay(monkeypatch):
    def run(
        cache_path,
        *,
        tuner,
        max_tokens: int = 8192,
        jit: bool = True,
        pp: int = 1,
        is_moe: bool = False,
        buckets: tuple[int, ...] = (1, 16, 128, 8192),
        map_bucket=lambda b: b,
        world=None,
        tp=None,
        ep=None,
        is_first_pp: bool = True,
    ) -> list[tuple[bool, int | str]]:
        world = world or SimpleNamespace(rank_in_group=0, world_size=1, cpu_group=None)
        mode, recorded = True, []

        @contextmanager
        def fake_autotune(*, tune_mode=True, **kwargs):
            nonlocal mode
            prev, mode = mode, tune_mode
            try:
                yield
            finally:
                mode = prev

        def fail_ep():
            raise AssertionError("get_ep_group() must not be called for dense models")

        runner = SimpleNamespace(
            max_num_tokens=max_tokens,
            scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(is_moe=is_moe),
                attention_config=SimpleNamespace(hisparse_config=None),
                kernel_config=SimpleNamespace(enable_jit_warmup=jit),
                parallel_config=SimpleNamespace(
                    enable_elastic_ep=False,
                    nnodes=1,
                    pipeline_parallel_size=pp,
                    data_parallel_rank=0,
                ),
            ),
            get_model=lambda: SimpleNamespace(modules=lambda: []),
            _dummy_run=lambda *, num_tokens, **kw: recorded.append((mode, num_tokens)),
            speculator=None,
        )

        fi_mod = SimpleNamespace(
            AutoTuner=SimpleNamespace(get=lambda: tuner),
            set_autotune_process_group=lambda _g: None,
        )
        attn_mod = SimpleNamespace(autotune_indexer_wq_b=lambda _m, _n: None)
        monkeypatch.setitem(sys.modules, "flashinfer.autotuner", fi_mod)
        monkeypatch.setitem(
            sys.modules, "vllm.models.deepseek_v41", SimpleNamespace(attention=attn_mod)
        )
        monkeypatch.setitem(sys.modules, "vllm.models.deepseek_v41.attention", attn_mod)

        pp_grp = SimpleNamespace(world_size=pp, is_first_rank=is_first_pp)
        for mod, name, fn in (
            (ps, "get_world_group", lambda: world),
            (ps, "get_tp_group", lambda: tp or world),
            (ps, "get_ep_group", (lambda: ep) if ep else fail_ep),
            (ps, "get_pp_group", lambda: pp_grp),
            (fi_utils, "has_flashinfer_autotune_v2", lambda: False),
            (fi_utils, "autotune", fake_autotune),
            (fi_utils, "flashinfer_get_hybrid_num_tokens_buckets", lambda _: buckets),
            (fi_utils, "flashinfer_map_to_hybrid_bucket_uncapped", map_bucket),
            (warmup, "resolve_rank_flashinfer_autotune_file", lambda _: cache_path),
            (warmup, "_flashinfer_autotune_skip_ops", lambda _: None),
            (warmup, "replayssm_autotune_warmup", lambda _: None),
            (warmup, "_autotune_kimi_k3_kda_qkvg", lambda _: None),
            (
                warmup,
                "_run_flashinfer_autotune_mm_encoder",
                lambda _r: recorded.append((mode, "mm")) if is_first_pp else None,
            ),
        ):
            monkeypatch.setattr(mod, name, fn)

        flashinfer_autotune(runner)
        return recorded

    return run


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
def test_cutedsl_cache_hit_replay(replay, tmp_path, entries, jit, expected):
    """Real AutoTuner.load_configs replays sorted matching CuTeDSL buckets and MM."""
    tuner = pytest.importorskip("flashinfer.autotuner").AutoTuner()
    cache_path = tmp_path / "autotune_configs_dp0_rank0.json"
    cache_path.write_text(json.dumps(dict(entries)))
    assert replay(cache_path, tuner=tuner, jit=jit) == expected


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
    ids=[
        "off-grid-21504-maps-to-32768",
        "off-grid-21504-exact-capped-key",
        "above-mapped-max-excluded",
        "off-grid-3000-maps-to-3072",
    ],
)
def test_cutedsl_cache_hit_off_grid_max_tokens(
    replay, tmp_path, max_tokens, entries, expected
):
    """Off-grid replay candidates match both exact and uncapped FlashInfer keys."""
    tuner = pytest.importorskip("flashinfer.autotuner").AutoTuner()
    fi_moe_utils = pytest.importorskip("flashinfer.fused_moe.utils")
    cache_path = tmp_path / "autotune_configs_dp0_rank0.json"
    cache_path.write_text(json.dumps(dict(entries)))
    assert (
        replay(
            cache_path,
            tuner=tuner,
            max_tokens=max_tokens,
            buckets=fi_moe_utils.get_hybrid_num_tokens_buckets(max_tokens),
            map_bucket=fi_moe_utils.map_to_hybrid_bucket_uncapped,
        )
        == expected
    )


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
    monkeypatch, replay, tmp_path, dp, pp, tp, is_moe, rank_buckets, expected
):
    """Mixed per-rank caches with matching fingerprints stay aligned across peers."""
    ranks = torch.arange(4).reshape(dp, pp, tp)
    tp_of = {r: tuple(row) for row in ranks.reshape(-1, tp).tolist() for r in row}
    ep_of = {
        r: tuple(row)
        for row in ranks.transpose(0, 1).reshape(pp, dp * tp).tolist()
        for r in row
    }
    gathers: list[list[tuple[tuple[int, ...], str]]] = [[] for _ in range(4)]

    def grp(members: tuple[int, ...], r: int):
        g = SimpleNamespace(
            ranks=members,
            rank_in_group=members.index(r),
            world_size=len(members),
            barrier=lambda: None,
        )
        g.cpu_group = g
        return g

    def fake_gather(out, obj, group):
        is_load = isinstance(obj, tuple) and len(obj) == 2 and isinstance(obj[0], bool)
        gathers[group.ranks[group.rank_in_group]].append(
            (group.ranks, "load" if is_load else "fp")
        )
        out[:] = (
            [(True, rank_buckets[r]) for r in group.ranks]
            if is_load
            else [("{}", 2)] * len(group.ranks)
        )
        out[group.rank_in_group] = obj

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_gather)
    actual = []
    for r in range(4):
        entries = [_entry(m) for m in rank_buckets[r]]
        entries += [_entry(128 + i, NON_CUTEDSL) for i in range(2 - len(entries))]
        p = tmp_path / f"autotune_rank{r}.json"
        p.write_text(json.dumps({"_metadata": {}, **dict(entries)}))
        tuner = SimpleNamespace(
            _file_configs={k: tuple(v) for k, v in entries},
            _dirty=False,
            load_configs=lambda _p: True,
            clear_cache=lambda: None,
        )
        actual.append(
            replay(
                p,
                tuner=tuner,
                max_tokens=256,
                pp=pp,
                is_moe=is_moe,
                buckets=(1, 16, 128, 256),
                world=grp((0, 1, 2, 3), r),
                tp=grp(tp_of[r], r),
                ep=grp(ep_of[r], r) if is_moe else None,
                is_first_pp=((r // tp) % pp == 0),
            )
        )

    assert actual == expected
    assert all(
        gathers[p] == gathers[r]
        for r in range(4)
        for members, _ in gathers[r]
        for p in members
    )
