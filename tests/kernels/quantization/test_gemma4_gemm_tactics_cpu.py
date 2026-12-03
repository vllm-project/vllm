# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the SM100 GEMM tables for Gemma 4 31B: the pinned cute-dsl
`mm_fp4` tactics and the fused gate_up + GeGLU + NVFP4 kernel's default config.

The functions are compiled from their source files with stubs, so the checks
run with only torch and pytest installed.
"""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
FLASHINFER_UTILS = ROOT / "vllm/utils/flashinfer.py"
FUSED_MLP = ROOT / "vllm/model_executor/layers/fusion/gelu_nvfp4_gemm_cute_dsl.py"

GATE_UP, DOWN = (43008, 5376), (5376, 21504)
FUSED_CONFIG_NAMES = {
    "_CLUSTER_1X4_MAX_ROWS",
    "_CLUSTER_1X2_MAX_ROWS",
    "_UNFUSED_MAX_ROWS",
    "_default_gelu_nvfp4_l2_policy",
    "_default_gelu_nvfp4_config",
}


def _compile(path: Path, names: set[str], namespace: dict) -> dict:
    """Compile the named top-level assignments and functions of `path`, and
    the ones nested in a top-level `if` block, decorators dropped."""
    tree = ast.parse(path.read_text())
    nodes = []
    for node in tree.body:
        body = node.body if isinstance(node, ast.If) else [node]
        for child in body:
            if isinstance(child, ast.FunctionDef) and child.name in names:
                child.decorator_list = []
                nodes.append(child)
            elif isinstance(child, (ast.Assign, ast.AnnAssign)):
                target = (
                    child.targets[0] if isinstance(child, ast.Assign) else child.target
                )
                if isinstance(target, ast.Name) and target.id in names:
                    nodes.append(child)
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)
    missing = names - set(namespace)
    assert not missing, missing
    return namespace


@pytest.fixture
def fi():
    ns = {"torch": torch}
    return _compile(
        FLASHINFER_UTILS,
        {
            "_PINNED_MM_FP4_FLASHINFER",
            "_MmFp4Tactic",
            "_SM100_PINNED_MM_FP4_TACTICS",
            "pinned_mm_fp4_tactic",
            "_pinned_mm_fp4",
            "_flashinfer_mm_fp4",
        },
        ns,
    )


def test_tables_are_increasing_and_well_formed(fi):
    for shape, ranges in fi["_SM100_PINNED_MM_FP4_TACTICS"].items():
        rows = [max_rows for max_rows, _ in ranges]
        assert rows == sorted(set(rows)), shape
        for _, tactic in ranges:
            if tactic is None:
                continue
            tile, cluster, swap_ab, prefetch, kernel_type, tma_store = tactic
            assert len(tile) == 2 and len(cluster) == 2, tactic
            assert isinstance(swap_ab, bool) and isinstance(prefetch, bool)
            assert kernel_type == "sm100" and tma_store is None
            # FlashInfer only runs tiles narrower than 64 tokens up to 32 rows.
            if swap_ab and tile[1] < 64:
                assert max(r for r, t in ranges if t == tactic) <= 32


def _lookup(fi, m, shape):
    n, k = shape
    return fi["pinned_mm_fp4_tactic"](m, n, k)


def test_lookup_follows_row_ranges(fi):
    table = fi["_SM100_PINNED_MM_FP4_TACTICS"]
    for shape, ranges in table.items():
        lo = 1
        for max_rows, tactic in ranges:
            for m in {lo, (lo + max_rows) // 2, max_rows}:
                assert _lookup(fi, m, shape) == tactic, (shape, m)
            lo = max_rows + 1
        assert _lookup(fi, lo, shape) is None
        assert _lookup(fi, 10**6, shape) is None
    assert _lookup(fi, 16, (4096, 4096)) is None


def test_gemma4_entries(fi):
    g32 = ((128, 32), (4, 1), True, False, "sm100", None)
    assert _lookup(fi, 0, GATE_UP) is None
    assert _lookup(fi, -1, GATE_UP) is None
    assert _lookup(fi, 8, GATE_UP) is None
    assert _lookup(fi, 9, GATE_UP) == _lookup(fi, 32, GATE_UP) == g32
    assert _lookup(fi, 49, GATE_UP) is None  # the fused kernel serves these
    assert _lookup(fi, 32, DOWN) is None  # FlashInfer's split-K stays
    assert _lookup(fi, 33, DOWN) == _lookup(fi, 128, DOWN) is not None
    assert _lookup(fi, 129, DOWN) is None


class _Runner:
    def __init__(self):
        self.calls = []

    def __call__(self, inputs, tactic):
        self.calls.append((inputs, tactic))
        inputs[6].fill_(7)


def _fake_flashinfer(monkeypatch):
    runner = _Runner()
    runner_args = []
    stock_calls = []

    def make_runner(*args):
        runner_args.append(args)
        return runner

    gemm_base = SimpleNamespace(
        _get_cache_buf=lambda name, size, device: torch.empty(4, dtype=torch.uint8),
        DEFAULT_WORKSPACE_SIZE=4,
        _cute_dsl_gemm_fp4_runner=make_runner,
    )

    def mm_fp4(A, B, *args, **kwargs):
        stock_calls.append(kwargs)
        return torch.zeros(A.shape[0], B.shape[1])

    flashinfer = ModuleType("flashinfer")
    flashinfer.mm_fp4 = mm_fp4
    gemm = ModuleType("flashinfer.gemm")
    gemm.gemm_base = gemm_base
    flashinfer.gemm = gemm
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.gemm", gemm)
    return runner, runner_args, stock_calls


def _operands(m, shape):
    n, k = shape
    a = torch.zeros(m, k // 2, dtype=torch.uint8)
    b = torch.zeros(n, k // 2, dtype=torch.uint8).t()
    return a, b, torch.zeros(1), torch.zeros(1), torch.ones(1)


@pytest.mark.parametrize("supported", [True, False])
def test_op_body_runs_the_pinned_tactic(fi, monkeypatch, supported):
    runner, runner_args, stock_calls = _fake_flashinfer(monkeypatch)
    fi["_pinned_mm_fp4_supported"] = lambda: supported
    a, b, a_sf, b_sf, alpha = _operands(32, GATE_UP)
    out = fi["_flashinfer_mm_fp4"](
        a, b, a_sf, b_sf, alpha, torch.bfloat16, False, "cute-dsl"
    )
    assert out.shape == (32, GATE_UP[0])
    if not supported:
        assert not runner.calls and len(stock_calls) == 1
        return
    assert not stock_calls
    assert runner_args == [(10, 0, True, torch.bfloat16, True)]
    ((inputs, tactic),) = runner.calls
    assert tactic == _lookup(fi, 32, GATE_UP)
    assert inputs[0] is a and inputs[1] is b and inputs[2] is a_sf
    assert inputs[3] is b_sf and inputs[4] is alpha
    assert inputs[5] is torch.bfloat16 and inputs[7:9] == [16, True]
    assert inputs[6] is out and bool((out == 7).all())


@pytest.mark.parametrize(
    "m, shape, kwargs",
    [
        (16, DOWN, {}),  # no pinned tactic at these rows
        (16, (4096, 4096), {}),  # shape not in the table
        (32, GATE_UP, {"backend": "cutlass"}),
        (32, GATE_UP, {"use_nvfp4": False}),
        (32, GATE_UP, {"use_8x4_sf_layout": True}),
        (32, GATE_UP, {"block_size": 32}),
    ],
)
def test_op_body_keeps_flashinfer_otherwise(fi, monkeypatch, m, shape, kwargs):
    runner, _, stock_calls = _fake_flashinfer(monkeypatch)
    fi["_pinned_mm_fp4_supported"] = lambda: True
    a, b, a_sf, b_sf, alpha = _operands(m, shape)
    args = {"use_8x4_sf_layout": False, "backend": "cute-dsl", **kwargs}
    fi["_flashinfer_mm_fp4"](
        a,
        b,
        a_sf,
        b_sf,
        alpha,
        torch.bfloat16,
        args.pop("use_8x4_sf_layout"),
        args.pop("backend"),
        **args,
    )
    assert not runner.calls and len(stock_calls) == 1


def test_supported_needs_sm100_and_the_measured_flashinfer():
    ns: dict = {}
    _compile(
        FLASHINFER_UTILS,
        {"_PINNED_MM_FP4_FLASHINFER", "_pinned_mm_fp4_supported"},
        ns,
    )
    logs = []
    ns["logger"] = SimpleNamespace(info_once=lambda *a: logs.append(a))
    for cap, version, want in [
        (100, ns["_PINNED_MM_FP4_FLASHINFER"], True),
        (100, "0.7.4", False),
        (100, None, False),
        (103, ns["_PINNED_MM_FP4_FLASHINFER"], False),
    ]:
        ns["current_platform"] = SimpleNamespace(
            is_device_capability=lambda c, cap=cap: c == cap
        )
        ns["_installed_version"] = lambda _, version=version: version
        assert ns["_pinned_mm_fp4_supported"]() is want, (cap, version)
    assert len(logs) == 2


def test_fused_default_config_rows():
    ns = _compile(
        FUSED_MLP,
        FUSED_CONFIG_NAMES,
        {},
    )
    cfg = ns["_default_gelu_nvfp4_config"]
    c14, c12 = ns["_CLUSTER_1X4_MAX_ROWS"], ns["_CLUSTER_1X2_MAX_ROWS"]
    assert 0 < c14 < 256 < c12
    assert cfg(1) == cfg(c14) == ((128, 128), (1, 4))
    assert cfg(c14 + 1) == cfg(255) == ((128, 128), (1, 1))
    assert cfg(256) == ((256, 128), (2, 1))
    assert cfg(257) == cfg(c12) == ((128, 128), (1, 2))
    assert cfg(c12 + 1) == cfg(8192) == ((256, 128), (2, 1))
    # Avoid idle N-cluster CTAs when two_d // 128 is not divisible by cluster_n.
    assert cfg(16, two_d=384) == ((128, 128), (1, 1))
    assert cfg(257, two_d=384) == ((256, 128), (2, 1))
    # Gemma 4 31B at TP=8: two_d = 5376 = 42 * 128 (divisible by 2, not 4).
    assert cfg(16, two_d=5376) == ((128, 128), (1, 1))
    assert cfg(257, two_d=5376) == ((128, 128), (1, 2))
    # Gemma 4 31B at TP=1: two_d = 43008 = 336 * 128 (divisible by 4 and 2).
    assert cfg(16, two_d=43008) == ((128, 128), (1, 4))
    assert cfg(257, two_d=43008) == ((128, 128), (1, 2))


def test_fused_warmup_covers_every_default_config():
    warmed = []
    ns = _compile(
        FUSED_MLP,
        FUSED_CONFIG_NAMES | {"warmup_gelu_nvfp4_gemm"},
        {
            "is_fused_gate_up_gelu_nvfp4_supported": lambda: True,
            "_get_compiled_gelu_nvfp4_gemm": lambda t, c, l2, dev: warmed.append(
                (t, c, l2)
            ),
        },
    )
    ns["warmup_gelu_nvfp4_gemm"](0)
    warmed_set = set(warmed)
    cfg = ns["_default_gelu_nvfp4_config"]
    l2_fn = ns["_default_gelu_nvfp4_l2_policy"]
    c14, c12, unf = (
        ns["_CLUSTER_1X4_MAX_ROWS"],
        ns["_CLUSTER_1X2_MAX_ROWS"],
        ns["_UNFUSED_MAX_ROWS"],
    )
    # Every row count that reaches the fused path via gemma4_gate_up_gelu_nvfp4
    # must be warmed up (for both divisible and non-divisible two_d).
    for m in (unf + 1, c14 + 1, 255, 256, 257, c12, c12 + 1, 4096):
        for two_d in (384, 5376, 43008):
            tiler, cluster = cfg(m, two_d)
            assert (tiler, cluster, l2_fn(m)) in warmed_set, (m, two_d)
    if unf >= c14:
        assert ((128, 128), (1, 4), "b_ef") not in warmed_set
