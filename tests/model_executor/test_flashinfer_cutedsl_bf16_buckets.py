# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe-DSL BF16 GEMM tuning buckets through FlashInfer's real autotuner.

`flashinfer.mm_bf16` is replaced by an op that selects its tactic with
FlashInfer's `AutoTuner.choose_one` under the BF16 GEMM's own tuning config, and
profiling by a lookup table: tuning, the bucket mapping and the winner lookup
are FlashInfer's. No GPU kernels run.
"""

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
    monkeypatch.setattr(flashinfer, "mm_bf16", fake_mm_bf16)
    monkeypatch.setattr(fi_utils, "_cutedsl_bf16_buckets", None)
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
