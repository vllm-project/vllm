# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 specialized decode: the coverage plan and strict coverage (no GPU).

- `cutedsl.common.policy.batch_table`: closed and open-ended row ranges.
- `shapes`: `rows_policy`, `captured_rows`, `Coverage` (plan, lines,
  `assert_complete`), `refuse` / `Uncovered`, `StockSteps`.
- `runtime`: the `kimi_k3_strict_coverage` and `kimi_k3_spin_guard` options, the
  online-quantization gate
  and the runner's FULL decode graph rows (`decode_graph_rows`).
- `runtime.decode.SpecializedDecode`: the coverage plan of the full and the wide
  steps, the strict refusal at a FULL capture, and the per-cause count of serving
  steps that run the stock forward.
"""

import pickle
from types import SimpleNamespace

import pytest

from vllm.models.kimi_k3.nvidia.specialized_decode import runtime, shapes
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import (
    batch_table,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.shapes import (
    Choice,
    Coverage,
    Path,
    Shape,
    StockSteps,
    Uncovered,
    captured_rows,
    refuse,
    rows_policy,
)

# ---------------------------------------------------------------- batch_table


def test_batch_table_closed_ranges_later_entries_win():
    table = batch_table("1-4:96,3-8:120,16:64.16.4.8,32-64:trtllm")
    assert table[1] == 96 and table[3] == 120 and table[8] == 120
    assert table[16] == (64, 16, 4, 8)
    assert table[48] == "trtllm"
    assert 9 not in table and table.get(9, "x") == "x"
    assert sorted(table) == [*range(1, 9), 16, *range(32, 65)]
    assert not table.open


def test_batch_table_open_range_covers_every_batch_past_it():
    table = batch_table("1-8:1,65-:2")
    assert table[65] == 2 and table[4096] == 2 and 10**6 in table
    assert 9 not in table and table.get(64) is None
    assert table.open and bool(table)
    # No finite batch set: iteration and friends refuse instead of dropping it.
    for op in (list, len, dict, lambda t: t.keys(), lambda t: t.items()):
        with pytest.raises(TypeError):
            op(table)
    assert set(table.values()) == {1, 2}
    assert table.materialized()[66] == 2
    copy = pickle.loads(pickle.dumps(table))
    assert copy.open and copy[10_000] == 2 and copy[3] == 1
    assert table.copy()[10_000] == 2


def test_batch_table_update_with_open_range():
    table = batch_table("1-8:1,64:3")
    table.update(batch_table("32-:5"))
    assert table[8] == 1 and table[32] == 5 and table[64] == 5 and table[999] == 5


# ----------------------------------------------------------------- rows_policy


def test_rows_policy_exact_q_then_star():
    entry = {8: "1-64:fused", "*": "1-64:twoshot,65-:stock"}
    assert rows_policy(entry, Shape(32, 8)) == "fused"
    assert rows_policy(entry, Shape(32, 4)) == "twoshot"
    assert rows_policy(entry, Shape(128, 8)) == "stock"  # falls through to "*"
    assert rows_policy("1-8:1", Shape(4, 1)) == 1
    assert rows_policy("1-8:1", Shape(16, 1), default=None) is None
    with pytest.raises(KeyError, match="M16"):
        rows_policy("1-8:1", Shape(16, 1), name="table")


def test_captured_rows_round_to_whole_requests_and_limit():
    assert captured_rows((1, 2, 4, 8, 16, 33), 4, 64) == (4, 8, 16, 36)
    assert captured_rows((1, 2, 4, 8), 4, 8) == (4, 8)


# -------------------------------------------------------------------- Coverage


def test_coverage_lines_and_complete():
    coverage = Coverage(q=4)
    coverage.specialize(8, {"kda": Choice(Path.TUNED), "moe": Choice(Path.GENERIC)})
    declared = Choice(Path.DECLARED, note="stock")
    coverage.specialize(16, {"attn_res": declared, "kda": Choice(Path.GENERIC)})
    coverage.stock(512, "too wide")
    assert coverage.stock_rows() == {512: "too wide"}
    assert coverage.lines() == [
        "M8(q4): kda=tuned moe=generic",
        "M16(q4): attn_res=declared(stock) kda=generic",
        "M512(q4): stock (too wide)",
    ]
    coverage.assert_complete((8, 16))  # attn_res is a declared stock family
    with pytest.raises(RuntimeError, match=r"M512\(q4\): stock \(too wide\)"):
        coverage.assert_complete((8, 16, 512))
    with pytest.raises(RuntimeError, match=r"M32\(q4\): not planned"):
        coverage.assert_complete((32,))
    with pytest.raises(RuntimeError, match="not a declared stock"):
        coverage.assert_complete((16,), declared=frozenset())


def test_coverage_refuses_stock_family_seam():
    coverage = Coverage(q=8)
    coverage.specialize(128, {"mla": Choice(Path.STOCK, note="S2")})
    with pytest.raises(RuntimeError, match=r"M128\(q8\): mla=stock\(S2\)"):
        coverage.assert_complete((128,))


def test_refuse_names_site_shape_and_option():
    with pytest.raises(Uncovered) as info:
        refuse("decode step", "no providers", Shape(96, 8))
    text = str(info.value)
    assert "decode step at M96(q8)" in text and "no providers" in text
    assert "kimi_k3_strict_coverage" in text
    assert isinstance(info.value, RuntimeError)


def test_stock_steps_count_only_while_serving(monkeypatch):
    steps = StockSteps("decode", rank=0)
    monkeypatch.setattr(StockSteps, "serving", staticmethod(lambda: False))
    steps.count("eager", 8)
    assert steps.counts == {}
    monkeypatch.setattr(StockSteps, "serving", staticmethod(lambda: True))
    for _ in range(3):
        steps.count("eager", 8)
    steps.count("prompt rows", 300)
    assert steps.counts == {"eager": 3, "prompt rows": 1}


# ------------------------------------------------------------- runtime config


def _extra(**kwargs):
    return SimpleNamespace(additional_config=kwargs)


@pytest.mark.parametrize(
    "value, expected",
    [(None, False), (True, True), (False, False), ("on", True), ("0", False)],
)
def test_strict_coverage_option(value, expected):
    extra = {} if value is None else {runtime.STRICT_COVERAGE_KEY: value}
    assert runtime.strict_coverage(SimpleNamespace(additional_config=extra)) is expected


def test_strict_coverage_option_rejects_garbage():
    with pytest.raises(ValueError, match="not a boolean"):
        runtime.strict_coverage(_extra(kimi_k3_strict_coverage="sometimes"))


def test_decode_config_defaults_to_stock_coverage():
    config = runtime.DecodeConfig(max_context=1024, dcp=1, q=1, capture_sizes=(1,))
    assert config.strict_coverage is False and config.captured == ()
    assert config.spin_guard is False  # the served (unguarded) poll loops


@pytest.mark.parametrize(
    "value, expected", [(None, False), (True, True), ("false", False), ("1", True)]
)
def test_spin_guard_option(value, expected):
    """`kimi_k3_spin_guard` (debug, default off) replaces K31_SPIN_GUARD."""
    extra = {} if value is None else {runtime.SPIN_GUARD_KEY: value}
    assert runtime.spin_guard(SimpleNamespace(additional_config=extra)) is expected


@pytest.mark.parametrize(
    "quant, expected",
    [
        (None, False),
        ({"targets": {"mlp": "fp8"}}, True),
        ({"linear": {"weight": "fp8"}}, True),
        ({"moe": {"activation": "mxfp8"}}, False),
        (SimpleNamespace(targets=None, linear=SimpleNamespace(weight="fp8")), True),
        (SimpleNamespace(targets=None, linear=None), False),
    ],
)
def test_online_linear_quantization(quant, expected):
    assert runtime.online_linear_quantization(quant) is expected


def _deployment(**overrides):
    """A TP8 Kimi K3 (MLA) deployment `runtime.unsupported` accepts."""
    import torch

    from vllm.config import CompilationMode, CUDAGraphMode

    text = SimpleNamespace(
        hidden_act="situ",
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        num_experts=896,
        num_experts_per_token=16,
        num_expert_group=1,
        topk_group=1,
        moe_router_activation_func="sigmoid",
        dsa_config=None,
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8,
            enable_expert_parallel=False,
            pipeline_parallel_size=1,
            use_ubatching=False,
            decode_context_parallel_size=1,
        ),
        speculative_config=None,
        model_config=SimpleNamespace(
            hf_text_config=text,
            quantization_config=None,
            enable_sleep_mode=False,
            dtype=torch.bfloat16,
        ),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        ),
        kernel_config=SimpleNamespace(moe_backend="auto", gemm_comm_fusion="auto"),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        lora_config=None,
    )
    for path, value in overrides.items():
        *parents, leaf = path.split(".")
        target = config
        for name in parents:
            target = getattr(target, name)
        setattr(target, leaf, value)
    return config


@pytest.fixture
def sm100(monkeypatch):
    import torch

    from vllm.platforms import current_platform

    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda *a, **k: True
    )
    monkeypatch.setattr(
        runtime, "kda_dtypes", lambda config: (torch.bfloat16, torch.float32)
    )


def test_unsupported_accepts_the_tp8_deployment(sm100):
    assert runtime.unsupported(_deployment()) is None


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (
            {"model_config.quantization_config": {"targets": {"o_proj": "fp8"}}},
            "online quantization of linear layers",
        ),
        ({"parallel_config.pipeline_parallel_size": 2}, "pipeline parallelism"),
        ({"parallel_config.tensor_parallel_size": 2}, "TP other than"),
        ({"cache_config.cache_dtype": "auto"}, "per-tensor fp8"),
        ({"lora_config": object()}, "LoRA"),
    ],
)
def test_unsupported_names_the_cause(sm100, overrides, reason):
    assert reason in runtime.unsupported(_deployment(**overrides))


def _graph_config(requests, *, max_tokens=512, max_seqs=64, sizes=()):
    compilation = SimpleNamespace(
        decode_cudagraph_capture_request_sizes=requests,
        max_cudagraph_capture_size=max_tokens,
        max_decode_cudagraph_capture_tokens=None,
        cudagraph_capture_sizes=list(sizes),
    )
    return SimpleNamespace(
        compilation_config=compilation,
        scheduler_config=SimpleNamespace(max_num_seqs=max_seqs),
        get_decode_cudagraph_query_lens=lambda q: {q: max_seqs},
    )


def test_decode_graph_rows_from_request_sizes():
    config = _graph_config([1, 2, 4, 8, 16, 32, 64, 128], max_tokens=256)
    # q8: at most 256 // 8 = 32 requests; the first size above it is captured
    # at the limit.
    assert runtime.decode_graph_rows(config, 8) == (8, 16, 32, 64, 128, 256)
    assert runtime.decode_graph_rows(_graph_config([]), 4) == ()


def test_decode_graph_rows_legacy_capture_sizes():
    config = _graph_config(None, max_tokens=64, max_seqs=8, sizes=(1, 2, 8, 30, 64))
    # Rounded up to whole q4 requests, within max_num_seqs * q = 32 rows.
    assert runtime.decode_graph_rows(config, 4) == (4, 8, 32)


# --------------------------------------------- SpecializedDecode coverage plan


def _layer(idx, kind, moe=True):
    attention = SimpleNamespace()
    if kind == "kda":
        attention.in_proj_qkvgfab = object()
    elif kind == "dsa":
        attention.dsa_indexer = object()
        attention.mla_attn = SimpleNamespace(mla_attn=SimpleNamespace(kv_cache=()))
    return SimpleNamespace(layer_idx=idx, self_attn=attention, is_moe_layer=moe)


class _Provider:
    def __init__(self, wide=()):
        self.wide = tuple(wide)
        self.layouts = 0

    def prepare_layout(self, caches):
        self.layouts += 1


class _WideMoE:
    def __init__(self, rows):
        self.rows = set(rows)

    def serves(self, b):
        return b in self.rows


def _decode(*, batches, wide, captured, strict=False, q=4):
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import decode

    sd = object.__new__(decode.SpecializedDecode)
    sd.q, sd.batches, sd.wide, sd.captured = q, tuple(batches), tuple(wide), captured
    sd.strict, sd.coverage, sd.kv_prepared = strict, None, True
    sd.dep, sd.hybrid, sd.rank = False, None, 0
    sd.stock_steps = StockSteps("decode", 0)
    sd.layers = (_layer(0, "kda", moe=False), _layer(1, "dsa"), _layer(2, "kda"))
    sd.attention = {0: _Provider(wide), 1: _Provider((96,)), 2: _Provider(wide)}
    sd.wide_cap = {"kda": 320, "dsa": 96, "mla": 0}
    sd.feed_forward = {}
    sd.wide_moe = {1: _WideMoE(wide), 2: _WideMoE(wide)}
    return decode, sd


def test_plan_coverage_full_wide_and_stock_rows():
    captured = (8, 64, 96, 128, 512)
    decode, sd = _decode(batches=(8, 64), wide=(96, 128), captured=captured)
    coverage = sd.plan_coverage()
    plan = coverage.plan
    assert set(plan) == {8, 64, 96, 128, 512}
    assert plan[8]["kda"].path is Path.TUNED and plan[8]["dsa"].path is Path.TUNED
    assert plan[96]["dsa"].path is Path.GENERIC and plan[96]["kda"].path is Path.GENERIC
    assert plan[96]["moe"].path is Path.GENERIC
    assert plan[96]["attn_res"].path is Path.DECLARED
    assert plan[96]["oproj"].path is Path.DECLARED
    assert plan[96]["dense"].path is Path.DECLARED
    # 128 rows: past the DSA layers' wide cap -> their stock attention module.
    assert plan[128]["dsa"].path is Path.STOCK
    assert coverage.stock_rows().keys() == {512}
    with pytest.raises(RuntimeError) as info:
        coverage.assert_complete(sd.captured, decode.WIDE_DECLARED)
    text = str(info.value)
    assert "M128(q4): dsa=stock" in text and "M512(q4): stock" in text
    assert "M96" not in text and "M8(" not in text


def test_strict_coverage_refuses_at_prepare_kv(monkeypatch):
    _, sd = _decode(batches=(8,), wide=(), captured=(8, 512), strict=True)
    sd.cache_config = SimpleNamespace(num_gpu_blocks=100)
    with pytest.raises(RuntimeError, match=r"M512\(q4\): stock"):
        sd.prepare_kv()
    _, lax = _decode(batches=(8,), wide=(), captured=(8, 512))
    lax.cache_config = SimpleNamespace(num_gpu_blocks=100)
    lax.prepare_kv()  # logs the stock row, no refusal
    assert lax.coverage.stock_rows().keys() == {512}
    assert lax.kv_prepared and lax.attention[0].layouts == 1


def test_profiling_cache_plans_nothing():
    _, sd = _decode(batches=(8,), wide=(), captured=(8, 512), strict=True)
    sd.cache_config = SimpleNamespace(num_gpu_blocks=None)
    sd.prepare_kv()
    assert sd.coverage is None and not sd.kv_prepared


def _positions(rows):
    return SimpleNamespace(shape=(rows,))


def test_plan_refuses_full_capture_only_under_strict(monkeypatch):
    decode, sd = _decode(batches=(8,), wide=(), captured=(8,), strict=True)
    monkeypatch.setattr(sd, "plan_step", lambda *a: (None, "prompt rows"))
    monkeypatch.setattr(decode, "full_capture", lambda: True)
    with pytest.raises(Uncovered, match="prompt rows"):
        sd.plan(_positions(8), None)
    sd.strict = False
    assert sd.plan(_positions(8), None) is None
    # The memory profiling's capture (KV not prepared) is never refused.
    monkeypatch.setattr(decode.torch.cuda, "is_current_stream_capturing", lambda: True)
    sd.strict, sd.kv_prepared = True, False
    assert sd.plan(_positions(8), None) is None


def test_plan_counts_serving_steps_on_the_stock_forward(monkeypatch):
    decode, sd = _decode(batches=(8,), wide=(), captured=(8,))
    monkeypatch.setattr(sd, "plan_step", lambda *a: (None, "eager step"))
    monkeypatch.setattr(decode, "full_capture", lambda: False)
    monkeypatch.setattr(decode.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(StockSteps, "serving", staticmethod(lambda: True))
    for _ in range(5):
        assert sd.plan(_positions(300), None) is None
    assert sd.stock_steps.counts == {"eager step": 5}


def test_plan_returns_the_planned_step(monkeypatch):
    _, sd = _decode(batches=(8,), wide=(), captured=(8,), strict=True)
    step = object()
    monkeypatch.setattr(sd, "plan_step", lambda *a: (step, None))
    assert sd.plan(_positions(8), None) is step


def test_shapes_module_has_no_env_switches():
    import inspect

    for module in (shapes, runtime):
        assert "environ" not in inspect.getsource(module)
