# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe-DSL BF16 GEMM tuning buckets through FlashInfer's real autotuner.

`flashinfer.mm_bf16` is replaced by an op that selects its tactic with
FlashInfer's `AutoTuner.choose_one` under the BF16 GEMM's own tuning config, and
profiling by a lookup table: tuning, the bucket mapping and the winner lookup
are FlashInfer's. No GPU kernels run.
"""

import sys
from types import SimpleNamespace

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
from vllm.model_executor.layers import utils as layer_utils  # noqa: E402

CAPTURE_SIZES = [1, 2, 4, 8, 16, 24, 32, 48, 64, 128]
BF16_BUCKETS = (1, 2, 4, 8, 16, 24, 32)
K, N = 256, 128
TACTICS = tuple(range(64))


def _best(m: int) -> int:
    """The fastest tactic when profiled at M = m (distinct for M <= 32)."""
    return m * 7 % 61 + 1


class _Runner(TunableRunner):
    def __init__(self, op: str):
        self.op = op

    def get_valid_tactics(self, inputs, profile):
        return list(TACTICS)

    def forward(self, inputs, tactic: int = -1, do_preparation: bool = False, **kw):
        return inputs[0]


def _bf16_config() -> TuningConfig:
    """FlashInfer's BF16 GEMM M buckets and mapping (on input 0, dim 0)."""
    from flashinfer.gemm.gemm_base import _BF16_GEMM_SM100_TUNING_CONFIG

    spec = _BF16_GEMM_SM100_TUNING_CONFIG.dynamic_tensor_specs[0]
    return TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                (0,), (0,), spec.gen_tuning_buckets, spec.map_to_tuning_buckets
            ),
        )
    )


# FP4 GEMM and TRT-LLM MoE map M like this in FlashInfer.
FP4_CONFIG = TuningConfig(
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,), (0,), get_hybrid_num_tokens_buckets, map_to_hybrid_bucket_uncapped
        ),
    )
)
MOE_CONFIG = TuningConfig(
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            (0,), (0,), get_hybrid_num_tokens_buckets, make_hybrid_bucket_mapper(8192)
        ),
    )
)


@pytest.fixture
def tuner(monkeypatch):
    """A fresh AutoTuner (as in a new process), a recording profiler and a fake
    mm_bf16 that selects through it."""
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

    bf16_config = _bf16_config()

    def fake_mm_bf16(a, b, bias=None, pdl=False, out_dtype=None, backend="auto"):
        choose("bf16_gemm_pdl" if pdl else "bf16_gemm", a.shape[0], bf16_config)
        return a.new_zeros(a.shape[0], b.shape[1])

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def fake_mm_fp4(a, b, a_scale, b_scale, g_scale, dtype, **kwargs):
        choose("fp4_gemm", a.shape[0], FP4_CONFIG)
        return a.new_zeros(a.shape[0], N)

    monkeypatch.setattr(flashinfer, "mm_bf16", fake_mm_bf16)
    monkeypatch.setattr(flashinfer, "mm_fp4", fake_mm_fp4)
    monkeypatch.setattr(fi_utils, "_cutedsl_bf16_buckets", None)
    monkeypatch.setattr(fi_utils, "_gemm_tuning_buckets", None)
    fresh = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", fresh)

    t = SimpleNamespace(profiled=profiled, chosen=chosen, choose=choose)

    def bf16(m, pdl=False):
        before = len(chosen)
        fi_utils.flashinfer_bf16_mm(
            torch.empty(m, K), torch.empty(K, N), None, pdl, "cute-dsl"
        )
        return chosen[before][2]

    t.bf16 = bf16

    def fp4(m):
        """An FP4 GEMM through vLLM's flashinfer_mm_fp4 op; its tactic."""
        before = len(chosen)
        x = torch.empty(m, K)
        fi_utils.flashinfer_mm_fp4(
            x, torch.empty(K, N), x, x, x, torch.bfloat16, False, "cutlass"
        )
        return chosen[before][2]

    t.fp4 = fp4
    t.new_process = lambda: monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())
    return t


def _runner(dummy_run):
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(linear_backend="auto"),
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=CAPTURE_SIZES),
        ),
        _dummy_run=dummy_run,
    )


def _warmup(t, monkeypatch):
    """VLLM's CuTe-DSL BF16 pass; the dummy run calls one BF16 GEMM and one
    MoE op at the dummy-run M, like a forward."""
    monkeypatch.setattr(
        fi_utils, "is_flashinfer_cutedsl_bf16_gemm_supported", lambda: True
    )
    seen = []

    def dummy_run(num_tokens, **kwargs):
        seen.append(num_tokens)
        t.bf16(num_tokens)
        t.bf16(num_tokens, pdl=True)
        t.choose("moe", num_tokens, MOE_CONFIG)

    warmup._run_flashinfer_cutedsl_bf16_autotune(_runner(dummy_run))
    return seen


SERVE = ((24, 24), (20, 24), (17, 24), (32, 32), (5, 8), (3, 4), (1, 1))


def test_constants_agree():
    assert (
        fi_utils.FLASHINFER_CUTEDSL_BF16_MAX_M
        == layer_utils._FLASHINFER_CUTEDSL_BF16_MAX_M
    )


def test_buckets_are_the_cuda_graph_sizes_up_to_32():
    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=CAPTURE_SIZES)
    )
    assert fi_utils.flashinfer_cutedsl_bf16_buckets_from_config(cfg) == BF16_BUCKETS
    cfg.compilation_config.cudagraph_capture_sizes = []
    assert fi_utils.flashinfer_cutedsl_bf16_buckets_from_config(cfg) is None


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_bf16_tunes_cuda_graph_sizes_and_serves_their_winners(
    tuner, monkeypatch, tmp_path, version
):
    """BF16 profiles exactly the CUDA graph sizes up to 32, off-grid 24
    included; serving (no autotune context) finds the winner measured at the
    bucket each M rounds up to, also from a saved cache in a new process,
    without profiling. The MoE op in the same pass keeps its own buckets."""
    from flashinfer.autotune_cache import autotune_v2

    for target in (
        "flashinfer.autotuner._collect_metadata",
        "flashinfer.autotuner.autotuner._collect_metadata",
    ):
        monkeypatch.setattr(target, lambda: {"test": "bf16-buckets"})
    cache = tmp_path / "v1.json"
    if version == "v1":
        assert _warmup(tuner, monkeypatch) == [32]
        AutoTuner.get().save_configs(str(cache))
    else:
        with autotune_v2(cache_root=tmp_path / "v2"):
            assert _warmup(tuner, monkeypatch) == [32]
    assert fi_utils.get_flashinfer_cutedsl_bf16_buckets() == BF16_BUCKETS
    for op in ("bf16_gemm", "bf16_gemm_pdl"):
        assert sorted(set(tuner.profiled[op])) == list(BF16_BUCKETS)
    # MoE: FlashInfer's own buckets for M = 32, not the BF16 list (no 24).
    assert sorted(set(tuner.profiled["moe"])) == [1, 2, 4, 8, 16, 32]
    assert not AutoTuner.get().is_tuning_mode

    calls = sum(len(v) for v in tuner.profiled.values())
    for m, bucket in SERVE:
        assert tuner.bf16(m) == _best(bucket), m
        assert tuner.bf16(m, pdl=True) == _best(bucket), m
    assert tuner.choose("moe", 24, MOE_CONFIG) == _best(32)  # its own mapping

    # A new process: the saved cache, no buckets passed again.
    tuner.new_process()
    if version == "v1":
        assert AutoTuner.get().load_configs(str(cache))
    else:
        with autotune_v2(mode="replay", cache_root=tmp_path / "v2"):
            pass
    for m, bucket in SERVE:
        assert tuner.bf16(m) == _best(bucket), m
    assert sum(len(v) for v in tuner.profiled.values()) == calls


def test_without_cuda_graph_sizes_flashinfer_keeps_its_buckets(tuner, monkeypatch):
    monkeypatch.setattr(
        fi_utils, "is_flashinfer_cutedsl_bf16_gemm_supported", lambda: True
    )
    runner = _runner(lambda num_tokens, **kw: tuner.bf16(num_tokens))
    runner.vllm_config.compilation_config.cudagraph_capture_sizes = []
    warmup._run_flashinfer_cutedsl_bf16_autotune(runner)
    assert fi_utils.get_flashinfer_cutedsl_bf16_buckets() is None
    own = _bf16_config().dynamic_tensor_specs[0]
    gen = own.gen_tuning_buckets
    expected = sorted(set(gen(32) if callable(gen) else gen))
    assert sorted(set(tuner.profiled["bf16_gemm"])) == expected
    assert tuner.bf16(20) == _best(own.map_to_tuning_buckets(20))


def test_nested_bf16_context_keeps_the_outer_settings(tuner):
    """Inside the MoE/FP4 warmup context (tuning on, hybrid buckets), a BF16
    call uses the BF16 list and leaves the outer tuning, buckets and rounding
    in place for the next op; outside any context nothing tunes."""
    fi_utils.set_flashinfer_cutedsl_bf16_buckets(BF16_BUCKETS)
    at = AutoTuner.get()
    outer = get_hybrid_num_tokens_buckets(64)
    with fi_utils.autotune(tuning_buckets=outer, round_up=True):
        state = (at.is_tuning_mode, at._override_tuning_buckets, at._override_round_up)
        tuner.bf16(32)
        assert (
            at.is_tuning_mode,
            at._override_tuning_buckets,
            at._override_round_up,
        ) == state
        tuner.choose("fp4_gemm", 64, FP4_CONFIG)
    assert sorted(set(tuner.profiled["bf16_gemm"])) == list(BF16_BUCKETS)
    assert sorted(set(tuner.profiled["fp4_gemm"])) == list(outer)
    assert not at.is_tuning_mode
    assert at._override_tuning_buckets is None

    # Ordinary inference: no profiling, BF16 or other ops.
    calls = sum(len(v) for v in tuner.profiled.values())
    assert tuner.bf16(12, pdl=True) == -1  # never tuned: the default tactic
    tuner.bf16(12)
    tuner.choose("fp4_gemm", 50, FP4_CONFIG)
    assert sum(len(v) for v in tuner.profiled.values()) == calls
    assert not at.is_tuning_mode


@pytest.mark.parametrize("config", [FP4_CONFIG, MOE_CONFIG], ids=["fp4", "moe"])
def test_moe_and_fp4_tuning_and_lookup_agree(tuner, config):
    """The MoE/FP4 warmup context (hybrid buckets of the dummy-run size,
    round_up) keys winners by the listed sizes; serving maps M with the op's own
    hybrid mapper to the same sizes, so every M up to the tuned size finds the
    winner of its bucket."""
    max_tokens = 8192
    listed = get_hybrid_num_tokens_buckets(max_tokens)
    with fi_utils.autotune(tuning_buckets=listed, round_up=True):
        tuner.choose("op", max_tokens, config)
    assert sorted(set(tuner.profiled["op"])) == list(listed)
    mapper = config.dynamic_tensor_specs[0].map_to_tuning_buckets
    calls = len(tuner.profiled["op"])
    for m in (1, 3, 24, 100, 257, 300, 1000, 2100, 3000, 4500, 6000, 8192):
        assert mapper(m) in listed, m
        assert tuner.choose("op", m, config) == _best(mapper(m)), m
    assert len(tuner.profiled["op"]) == calls


def test_test_configs_match_flashinfer():
    """The FP4 and MoE test configs map M as FlashInfer's real ones do."""
    from flashinfer.gemm import gemm_base

    for name in ("_MM_FP4_TUNING_CONFIG_8x4", "_MM_FP4_TUNING_CONFIG_128x4"):
        spec = getattr(gemm_base, name).dynamic_tensor_specs[0]
        assert spec.gen_tuning_buckets is get_hybrid_num_tokens_buckets
        assert spec.map_to_tuning_buckets is map_to_hybrid_bucket_uncapped
    # TRT-LLM MoE: make_hybrid_bucket_mapper(tune_max_num_tokens), where vLLM
    # passes fi_moe_largest_bucket() = max(max_num_tokens * dp, 8192).
    assert make_hybrid_bucket_mapper(21504)(20000) == 21504


def _fp4_warmup(t, monkeypatch, max_tokens, speculator=None, max_num_tokens=None):
    """VLLM's dummy-run pass for FP4/MoE: hybrid buckets of the largest M, with
    one FP4 GEMM and one MoE op per dummy run; then the lookup buckets that
    flashinfer_autotune sets (also after a cache hit)."""
    from types import SimpleNamespace as NS

    runner = NS(
        scheduler_config=NS(max_num_batched_tokens=max_tokens),
        speculator=speculator,
        max_num_reqs=1024,
        max_num_tokens=max_num_tokens or max_tokens,
        get_model=lambda: NS(modules=lambda: []),
    )

    def dummy_run(num_tokens, **kwargs):
        t.fp4(num_tokens)
        t.choose(
            "moe",
            num_tokens,
            TuningConfig(
                dynamic_tensor_specs=(
                    DynamicTensorSpec(
                        (0,),
                        (0,),
                        get_hybrid_num_tokens_buckets,
                        make_hybrid_bucket_mapper(max_tokens),
                    ),
                )
            ),
        )

    runner._dummy_run = dummy_run
    # The pass also tunes a DeepSeek-V4.1 op; stub its module (model-free).
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.deepseek_v41.attention",
        NS(autotune_indexer_wq_b=lambda model, n: None),
    )
    warmup._run_flashinfer_autotune_dummy_runs(runner)
    buckets = warmup.flashinfer_gemm_tuning_buckets(runner)
    fi_utils.set_flashinfer_gemm_tuning_buckets(buckets)
    return runner, buckets


@pytest.mark.parametrize("max_tokens,m", [(8192, 6000), (21504, 20000)])
def test_fp4_finds_the_winner_of_the_top_bucket(tuner, monkeypatch, max_tokens, m):
    """Tuned up to max_tokens (hybrid buckets ending at it), an FP4 GEMM at M
    finds the winner measured at the bucket M rounds up to, without profiling;
    without the lookup buckets the op's own mapper misses for 21504."""
    _, buckets = _fp4_warmup(tuner, monkeypatch, max_tokens)
    assert buckets == get_hybrid_num_tokens_buckets(max_tokens)
    assert sorted(set(tuner.profiled["fp4_gemm"])) == list(buckets)
    calls = sum(len(v) for v in tuner.profiled.values())

    own = map_to_hybrid_bucket_uncapped(m)
    expected_bucket = min(b for b in buckets if b >= m)
    # The reported problem: the op's own mapping outside the context.
    fi_utils.set_flashinfer_gemm_tuning_buckets(None)
    assert tuner.fp4(m) == (_best(own) if own in buckets else -1)
    if max_tokens == 21504:
        assert own == 32768 and tuner.fp4(m) == -1  # fallback: no winner
    # The fix: the warmup buckets around the call.
    fi_utils.set_flashinfer_gemm_tuning_buckets(buckets)
    assert tuner.fp4(m) == _best(expected_bucket)
    assert tuner.fp4(max_tokens) == _best(max_tokens)
    assert tuner.fp4(300) == _best(512)
    assert sum(len(v) for v in tuner.profiled.values()) == calls
    assert not AutoTuner.get().is_tuning_mode
    assert AutoTuner.get()._override_tuning_buckets is None


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_fp4_top_bucket_after_saving_and_loading(tuner, monkeypatch, tmp_path, version):
    from flashinfer.autotune_cache import autotune_v2

    for target in (
        "flashinfer.autotuner._collect_metadata",
        "flashinfer.autotuner.autotuner._collect_metadata",
    ):
        monkeypatch.setattr(target, lambda: {"test": "fp4-buckets"})
    if version == "v1":
        with fi_utils.autotune():
            _, buckets = _fp4_warmup(tuner, monkeypatch, 21504)
        AutoTuner.get().save_configs(str(tmp_path / "v1.json"))
    else:
        with autotune_v2(cache_root=tmp_path / "v2"):
            _, buckets = _fp4_warmup(tuner, monkeypatch, 21504)
    calls = sum(len(v) for v in tuner.profiled.values())

    tuner.new_process()
    if version == "v1":
        assert AutoTuner.get().load_configs(str(tmp_path / "v1.json"))
    else:
        with autotune_v2(mode="replay", cache_root=tmp_path / "v2"):
            pass
    # A cache hit skips the dummy runs; flashinfer_autotune still sets these.
    fi_utils.set_flashinfer_gemm_tuning_buckets(buckets)
    assert tuner.fp4(20000) == _best(21504)
    assert tuner.fp4(6000) == _best(8192)
    assert sum(len(v) for v in tuner.profiled.values()) == calls


def test_drafter_tokens_raise_the_fp4_buckets(tuner, monkeypatch):
    """The largest dummy-run M includes the drafter's, not only
    max_num_batched_tokens."""
    from types import SimpleNamespace as NS

    runner, buckets = _fp4_warmup(
        tuner,
        monkeypatch,
        100,
        speculator=NS(num_query_per_req=4),
        max_num_tokens=400,
    )
    assert buckets == get_hybrid_num_tokens_buckets(400)
    assert buckets[-1] == 400


def test_fp4_buckets_keep_bf16_and_moe_isolated(tuner, monkeypatch):
    """The FP4 and BF16 lookup buckets apply to their own calls only: MoE keeps
    its own (consistent) mapping, BF16 its CUDA graph sizes, and every call
    restores the enclosing settings."""
    _fp4_warmup(tuner, monkeypatch, 21504)
    fi_utils.set_flashinfer_cutedsl_bf16_buckets(BF16_BUCKETS)
    with fi_utils.autotune():
        tuner.bf16(32)
    assert sorted(set(tuner.profiled["bf16_gemm"])) == list(BF16_BUCKETS)
    calls = sum(len(v) for v in tuner.profiled.values())
    at = AutoTuner.get()
    moe = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                (0,),
                (0,),
                get_hybrid_num_tokens_buckets,
                make_hybrid_bucket_mapper(21504),
            ),
        )
    )
    assert tuner.fp4(20000) == _best(21504)
    assert at._override_tuning_buckets is None
    # MoE without any context: its real mapper already gives the tuned key.
    assert tuner.choose("moe", 20000, moe) == _best(21504)
    assert tuner.bf16(24) == _best(24)
    assert tuner.bf16(20) == _best(24)
    assert at._override_tuning_buckets is None and not at.is_tuning_mode
    assert sum(len(v) for v in tuner.profiled.values()) == calls
