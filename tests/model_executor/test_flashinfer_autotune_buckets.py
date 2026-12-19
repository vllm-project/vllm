# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer autotune: tuning and lookups use the same M buckets.

The autotune warmup tunes under autotune(tuning_buckets=
get_hybrid_num_tokens_buckets(max M), round_up=True). FlashInfer
(flashinfer-ai/flashinfer#10475) keys tuned tactics by that list only while it
is active; serving maps M with each op's own mapper. These tests drive
FlashInfer's real AutoTuner.choose_one with the ops' real M specs; only the
profiler and the kernels are replaced.
"""

import ast
import pathlib
import sys
from types import SimpleNamespace as NS

import pytest
import torch

flashinfer = pytest.importorskip("flashinfer")
from flashinfer.autotuner import (  # noqa: E402
    AutoTuner,
    DynamicTensorSpec,
    TunableRunner,
    TuningConfig,
)
from flashinfer.fused_moe.utils import (  # noqa: E402
    get_hybrid_num_tokens_buckets,
    make_hybrid_bucket_mapper,
    map_to_hybrid_bucket_uncapped,
)

import vllm.model_executor.warmup.kernel_warmup as warmup  # noqa: E402
import vllm.utils.flashinfer as fi_utils  # noqa: E402
from vllm.model_executor.layers.fused_moe.utils import (  # noqa: E402
    fi_moe_largest_bucket,
    fi_moe_max_num_tokens,
)

K, N = 256, 128
TACTICS = tuple(range(64))


def _best(m: int) -> int:
    """The fastest tactic when profiled at M = m."""
    return m * 7 % 61 + 1


def _flashinfer_keys_listed_sizes() -> bool:
    """Whether this FlashInfer keys tuned tactics by the listed buckets
    (flashinfer-ai/flashinfer#10475) rather than the op's own mapper (#8545)."""
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec((0,), (0,), (8, 16, 32), lambda m: 32 if m > 16 else 16),
        )
    )
    with fi_utils.autotune(False, tuning_buckets=(8, 24), round_up=True):
        mapper = AutoTuner.get().get_effective_map_to_tuning_buckets(config)
        return mapper(20) == 24


LISTED = _flashinfer_keys_listed_sizes()


class _Runner(TunableRunner):
    def __init__(self, op: str):
        self.op = op

    def get_valid_tactics(self, inputs, profile):
        return list(TACTICS)

    def forward(self, inputs, tactic: int = -1, do_preparation: bool = False, **kw):
        return inputs[0]


def _spec(gen, mapper) -> TuningConfig:
    return TuningConfig(
        dynamic_tensor_specs=(DynamicTensorSpec((0,), (0,), gen, mapper),)
    )


# mm_fp4 and the CuTe-DSL MoE: uncapped hybrid mapper.
UNCAPPED = _spec(get_hybrid_num_tokens_buckets, map_to_hybrid_bucket_uncapped)


def _trtllm_moe_config(tune_max: int) -> TuningConfig:
    """flashinfer.fused_moe.shared.tuning.make_moe_tuning_config's M spec."""
    return _spec(
        get_hybrid_num_tokens_buckets(tune_max, 1), make_hybrid_bucket_mapper(tune_max)
    )


@pytest.fixture
def t(monkeypatch):
    """A fresh AutoTuner, a recording profiler and FlashInfer ops (mm_fp4, a
    TRT-LLM MoE, a CuTe-DSL MoE) that select through it."""
    profiled: dict[str, list[int]] = {}
    chosen: list[tuple[str, int, int]] = []

    def fake_profile(self, runner, inputs, tactic, tuning_config=None, **kwargs):
        m = inputs[0].shape[0]
        profiled.setdefault(runner.op, []).append(m)
        return 1.0 if tactic == _best(m) else 5.0

    def choose(op, m, config):
        _, tactic = AutoTuner.get().choose_one(
            op, [_Runner(op)], config, [torch.empty(m, K)]
        )
        chosen.append((op, m, tactic))
        return tactic

    def fake_mm_fp4(a, b, a_scale, b_scale, g_scale, dtype, **kwargs):
        choose("fp4_gemm", a.shape[0], UNCAPPED)
        return a.new_zeros(a.shape[0], N)

    def trtllm_moe(hidden_states, tune_max_num_tokens: int = 8192, **kwargs):
        return choose(
            "trtllm_moe",
            hidden_states.shape[0],
            _trtllm_moe_config(tune_max_num_tokens),
        )

    def cute_dsl_moe(x, **kwargs):
        return choose("cute_dsl_moe", x.shape[0], UNCAPPED)

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(flashinfer, "mm_fp4", fake_mm_fp4)
    monkeypatch.setattr(fi_utils, "_autotune_max_num_tokens", None)
    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
    for target in (
        "flashinfer.autotuner._collect_metadata",
        "flashinfer.autotuner.autotuner._collect_metadata",
    ):
        monkeypatch.setattr(target, lambda: {"test": "autotune-buckets"})
    # The dummy-run pass also tunes a DeepSeek-V4.1 op; stub its module.
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.deepseek_v41.attention",
        NS(autotune_indexer_wq_b=lambda model, n: None),
    )

    def fp4(m):
        before = len(chosen)
        x = torch.empty(m, K)
        fi_utils.flashinfer_mm_fp4(
            x, torch.empty(K, N), x, x, x, torch.bfloat16, False, "cutlass"
        )
        return chosen[before][2]

    def new_process():
        monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())

    return NS(
        profiled=profiled,
        choose=choose,
        fp4=fp4,
        trtllm_moe=trtllm_moe,
        cute_dsl_moe=cute_dsl_moe,
        new_process=new_process,
        calls=lambda: sum(len(v) for v in profiled.values()),
    )


def _moe_config(max_tokens, dp=1):
    return NS(max_num_tokens=max_tokens, dp_size=dp, elastic_ep_max_dp_size=None)


def _warmup(
    t, max_tokens, *, dp=1, chunk=None, fixed=True, speculator=None, max_num_tokens=None
):
    """VLLM's dummy-run passes (no CuTe-DSL BF16 pass) and the lookup state
    flashinfer_autotune sets. Each forward runs an FP4 GEMM on this rank's
    tokens and both MoE kinds on all DP ranks' tokens, with the limits vLLM
    passes (`fixed` = through the vLLM helpers; else the FlashInfer call as
    before the fix)."""
    moe_config = _moe_config(max_tokens, dp)
    tune_max = fi_moe_largest_bucket(moe_config)
    if chunk is not None:  # the routed NVFP4 TRT-LLM path
        tune_max = min(tune_max, chunk)
    moe_max = fi_moe_max_num_tokens(moe_config)

    def trtllm(m):
        x = torch.empty(m, K)
        if fixed:
            return fi_utils.flashinfer_moe_call(
                t.trtllm_moe, x, tune_max_num_tokens=tune_max
            )
        return t.trtllm_moe(x, tune_max_num_tokens=tune_max)

    def cute(m):
        x = torch.empty(m, K)
        if fixed:
            return fi_utils.flashinfer_uncapped_moe_call(
                t.cute_dsl_moe, moe_max, m, x=x
            )
        return t.cute_dsl_moe(x=x)

    def dummy_run(num_tokens, **kwargs):
        t.fp4(num_tokens)
        trtllm(num_tokens * dp)
        cute(num_tokens * dp)

    runner = NS(
        scheduler_config=NS(max_num_batched_tokens=max_tokens),
        speculator=speculator,
        max_num_reqs=1024,
        max_num_tokens=max_num_tokens or max_tokens,
        get_model=lambda: NS(modules=lambda: []),
        _dummy_run=dummy_run,
    )
    # flashinfer_autotune sets this before the dummy runs (and on a cache hit).
    fi_utils.set_flashinfer_autotune_max_num_tokens(
        warmup.flashinfer_autotune_max_num_tokens(runner) if fixed else None
    )
    warmup._run_flashinfer_autotune_dummy_runs(runner)
    return NS(tune_max=tune_max, moe_max=moe_max, trtllm=trtllm, cute=cute)


def test_test_configs_match_flashinfer():
    import inspect

    from flashinfer.fused_moe.cute_dsl import tuner as cute_tuner
    from flashinfer.fused_moe.shared import tuning
    from flashinfer.gemm import gemm_base

    for name in ("_MM_FP4_TUNING_CONFIG_8x4", "_MM_FP4_TUNING_CONFIG_128x4"):
        spec = getattr(gemm_base, name).dynamic_tensor_specs[0]
        assert spec.gen_tuning_buckets is get_hybrid_num_tokens_buckets
        assert spec.map_to_tuning_buckets is map_to_hybrid_bucket_uncapped
    src = inspect.getsource(tuning.make_moe_tuning_config)
    assert "get_hybrid_num_tokens_buckets(tune_max_num_tokens, 1)" in src
    assert "make_hybrid_bucket_mapper(tune_max_num_tokens)" in src
    src = inspect.getsource(cute_tuner)
    assert "gen_tuning_buckets=get_hybrid_num_tokens_buckets" in src
    assert "map_to_tuning_buckets=map_to_hybrid_bucket_uncapped" in src


CASES = [
    # max_num_batched_tokens, DP, chunk, M per rank at serving
    pytest.param(21504, 1, None, 20000, id="21504"),
    pytest.param(6144, 1, None, 6000, id="6144"),
    pytest.param(8192, 1, None, 6000, id="8192"),
    pytest.param(6144, 2, None, 5000, id="6144-dp2"),
    pytest.param(8192, 1, 4096, 3000, id="8192-chunk4096"),
]


@pytest.mark.parametrize("max_tokens,dp,chunk,m", CASES)
@pytest.mark.parametrize("fixed", [False, True], ids=["before", "fixed"])
def test_serving_finds_the_tuned_winner(t, max_tokens, dp, chunk, m, fixed):
    """Without the CuTe-DSL BF16 pass. Before the fix, with FlashInfer keying by
    the listed buckets, the off-grid and below-8192 maxima miss (default tactic
    -1); with it every op finds the winner of its bucket, without profiling."""
    w = _warmup(t, max_tokens, dp=dp, chunk=chunk, fixed=fixed)
    calls = t.calls()
    listed = get_hybrid_num_tokens_buckets(max_tokens)
    results = {
        "fp4": (t.fp4(m), min(b for b in listed if b >= m)),
        "trtllm": (w.trtllm(m * dp), make_hybrid_bucket_mapper(w.tune_max)(m * dp)),
        "cute": (
            w.cute(m * dp),
            min(b for b in get_hybrid_num_tokens_buckets(w.moe_max) if b >= m * dp),
        ),
    }
    # Before the fix the winners sit under the listed buckets of the dummy-run
    # size; serving looks up the op's own bucket.
    tuned = set(listed)
    own = {
        "fp4": map_to_hybrid_bucket_uncapped(m),
        "trtllm": make_hybrid_bucket_mapper(w.tune_max)(m * dp),
        "cute": map_to_hybrid_bucket_uncapped(m * dp),
    }
    for op, (tactic, bucket) in results.items():
        if fixed:
            assert tactic == _best(bucket), (op, bucket)
        elif LISTED:
            expected = _best(own[op]) if own[op] in tuned else -1
            assert tactic == expected, (op, own[op])
    assert t.calls() == calls  # serving profiles nothing
    at = AutoTuner.get()
    assert not at.is_tuning_mode and at._override_tuning_buckets is None


@pytest.mark.skipif(not LISTED, reason="needs FlashInfer with #10475")
def test_the_reported_cases_miss_before_the_fix(t):
    """#63159: 21504 -> M=20000 (FP4, CuTe-DSL MoE); TRT-LLM MoE: 6144 -> 6000."""
    w = _warmup(t, 21504, fixed=False)
    assert t.fp4(20000) == -1 and w.cute(20000) == -1
    t.new_process()
    w = _warmup(t, 6144, fixed=False)
    assert w.trtllm(6000) == -1


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_winners_after_saving_and_loading(t, tmp_path, version):
    from flashinfer.autotune_cache import autotune_v2

    if version == "v1":
        w = _warmup(t, 21504)
        AutoTuner.get().save_configs(str(tmp_path / "v1.json"))
    else:
        with autotune_v2(cache_root=tmp_path / "v2"):
            w = _warmup(t, 21504)
    calls = t.calls()
    t.new_process()
    if version == "v1":
        assert AutoTuner.get().load_configs(str(tmp_path / "v1.json"))
    else:
        with autotune_v2(mode="replay", cache_root=tmp_path / "v2"):
            pass
    # flashinfer_autotune sets the GEMM list on a cache hit too.
    fi_utils.set_flashinfer_autotune_max_num_tokens(21504)
    assert t.fp4(20000) == _best(21504)
    assert w.cute(20000) == _best(21504)
    assert w.trtllm(20000) == _best(21504)
    assert w.trtllm(6000) == _best(8192)
    assert t.calls() == calls

    t.new_process()
    w = _warmup(t, 6144)
    AutoTuner.get().save_configs(str(tmp_path / "small.json"))
    t.new_process()
    assert AutoTuner.get().load_configs(str(tmp_path / "small.json"))
    assert w.trtllm(6000) == _best(8192)


def test_drafter_tokens_raise_the_gemm_list(t):
    from vllm.model_executor.warmup.kernel_warmup import (
        flashinfer_autotune_max_num_tokens,
    )

    runner = NS(
        scheduler_config=NS(max_num_batched_tokens=100),
        speculator=NS(num_query_per_req=4),
        max_num_reqs=1024,
        max_num_tokens=400,
        get_model=lambda: NS(modules=lambda: []),
    )
    assert flashinfer_autotune_max_num_tokens(runner) == 400


def test_contexts_restore_the_enclosing_settings(t):
    """Inside an outer tuning context with another list, the helpers apply
    their own list to their call only, and outside any context they start no
    tuning."""
    fi_utils.set_flashinfer_autotune_max_num_tokens(21504)
    at = AutoTuner.get()
    outer = (1, 2, 4, 8, 64)
    with fi_utils.autotune(tuning_buckets=outer, round_up=True):
        state = (at.is_tuning_mode, at._override_tuning_buckets, at._override_round_up)
        t.fp4(64)
        fi_utils.flashinfer_moe_call(t.trtllm_moe, torch.empty(64, K))
        fi_utils.flashinfer_uncapped_moe_call(
            t.cute_dsl_moe, 64, 64, x=torch.empty(64, K)
        )
        assert (
            at.is_tuning_mode,
            at._override_tuning_buckets,
            at._override_round_up,
        ) == state
        t.choose("other", 64, UNCAPPED)
    assert sorted(set(t.profiled["other"])) == list(outer)
    assert sorted(set(t.profiled["trtllm_moe"])) == list(
        get_hybrid_num_tokens_buckets(8192, 1)
    )
    assert sorted(set(t.profiled["cute_dsl_moe"])) == list(
        get_hybrid_num_tokens_buckets(64)
    )
    assert not at.is_tuning_mode and at._override_tuning_buckets is None
    calls = t.calls()
    t.fp4(12)
    fi_utils.flashinfer_moe_call(t.trtllm_moe, torch.empty(12, K))
    assert t.calls() == calls and not at.is_tuning_mode


def test_trtllm_list_maps_like_its_mapper():
    from flashinfer.autotuner import make_bucket_mapper

    for tune_max in (8192, 12288, 21504, 4096):
        listed = make_bucket_mapper(
            tuple(get_hybrid_num_tokens_buckets(tune_max, 1)), round_map=True
        )
        own = make_hybrid_bucket_mapper(tune_max)
        for m in range(1, 2 * tune_max, 7):
            assert listed(m) == own(m), (tune_max, m)


_FI_MOE_APIS = (
    "cute_dsl_fused_moe",
    "cutlass_fused_moe",
    "trtllm_mxint4_block_scale_moe",
)


def _is_fi_moe_api(name: str) -> bool:
    if name.startswith(("has_", "prepare_", "rotate_")):
        return False
    return (name.startswith("trtllm_") and name.endswith("_moe")) or any(
        api in name for api in _FI_MOE_APIS
    )


def test_every_flashinfer_moe_call_goes_through_a_helper():
    """No FlashInfer MoE API is called directly in vLLM's fused-MoE experts or
    the MXINT4 wrapper; each goes through flashinfer_moe_call (TRT-LLM,
    CUTLASS) or flashinfer_uncapped_moe_call (CuTe-DSL)."""
    import vllm.model_executor.layers.fused_moe.experts as experts
    import vllm.model_executor.layers.quantization.utils.flashinfer_mxint4_moe as mx

    files = sorted(pathlib.Path(experts.__file__).parent.glob("*.py"))
    files.append(pathlib.Path(mx.__file__))
    checked = 0
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            assert not _is_fi_moe_api(name), f"{path.name}:{node.lineno} calls {name}"
            if name in ("flashinfer_moe_call", "flashinfer_uncapped_moe_call"):
                checked += 1
    assert checked >= 16
