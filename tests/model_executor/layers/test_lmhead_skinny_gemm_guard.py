# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""lm_head skinny-GEMM weight-size guard: core contracts.

wvSplitK_hf_sml streams a weight once for its whole 16-row tile, so its
cost is nearly flat in the row count (one HBM pass, not n). What shrinks
as the weight grows is the win over the generic GEMM, because hipBLASLt
reaches HBM peak on the largest weights: measured at n=2 and n=5 on
MI355X and K=5120, the skinny kernel is -17% at 250 MiB, -21% at 340
MiB, -2% at 2 GiB, and only slower past ~2.4 GiB (+0.6..+3.8%). The
guard keeps every weight above VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES on the
generic GEMM fall-through at 0 < n <= 6; the default cap is 1.5x the
memory-side cache size, read once from the hardware (384 MiB on MI355X,
192 MiB on MI300X-class parts), with a 1.5x 256 MiB fallback where that
cannot be read. The swap is NOT bit-exact (different GEMM kernel,
different accumulation order) -- these tests check the decision table,
dispatch selection, cap tuning and hardware-derivation, and numerical
agreement within bf16 GEMM tolerance. The decision table is parametrized
over the weight classes the cap was measured on, the row counts of the
dispatch window, and the three caps in play (1x the cache, 1.5x, 4x).
"""

import os

import pytest
import torch

import vllm.envs as envs
from vllm.model_executor.layers.utils import (
    _amd_l3_cache_bytes,
    _skinny_gemm_max_weight_bytes,
    _skinny_guard_warned,
    lmhead_skinny_guard_permits,
    rocm_unquantized_gemm_impl,
)

try:
    from vllm import _custom_ops as ops

    WVSPLITK_AVAILABLE = hasattr(ops, "wvSplitK")
except ImportError:
    WVSPLITK_AVAILABLE = False

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="GEMM kernels run on GPU"),
    pytest.mark.skipif(
        not WVSPLITK_AVAILABLE,
        reason="requires the ROCm skinny-GEMM custom ops",
    ),
]

_MAX_BYTES_VAR = "VLLM_SKINNY_GEMM_MAX_WEIGHT_BYTES"

_MIB = 1024 * 1024

# The weight classes the cap was measured on: bf16, K = 5120, MI355X (gfx950),
# named after the served dense projection they are.
DENSE_SMALL = (14336, 5120)  # 140 MiB: Qwen3.8-27B attn QKV + output gate
DRAFT_LM_HEAD = (32320, 5120)  # 316 MiB: DSpark draft lm_head shard, TP=4
QWEN38_GATE_UP = (34816, 5120)  # 340 MiB: Qwen3.8-27B MLP gate_up
QWEN32_GATE_UP = (51200, 5120)  # 500 MiB: Qwen3-32B MLP gate_up
DENSE_LM_HEAD = (248320, 5120)  # 2425 MiB: Qwen3.8-27B lm_head
SMALL_SHAPE = (2048, 7168)  # 29 MiB: far below any cap

# The three caps the decision table is evaluated at. OLD_CAP is the 1x
# memory-side cache default this PR replaces (256 MiB on MI355X), NEW_CAP the
# 1.5x it ships (384 MiB), WIDE_CAP the 4x revision that was withdrawn because
# it admitted QWEN32_GATE_UP -- the one weight class measured slower on the
# skinny path.
OLD_CAP = 256 * _MIB
NEW_CAP = 384 * _MIB
WIDE_CAP = 1024 * _MIB


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    # These tests assert exact dispatch selection, so pin every env var
    # that feeds it: state leaked by unrelated tests earlier in a long
    # suite run must not change the outcome here.
    monkeypatch.delenv(_MAX_BYTES_VAR, raising=False)
    monkeypatch.setenv("VLLM_ROCM_USE_SKINNY_GEMM", "1")
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    _skinny_guard_warned.clear()
    envs.disable_envs_cache()
    _skinny_gemm_max_weight_bytes.cache_clear()
    yield
    _skinny_guard_warned.clear()
    envs.disable_envs_cache()
    _skinny_gemm_max_weight_bytes.cache_clear()


def _weight(shape, seed=0):
    torch.manual_seed(seed)
    return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")


def _x(n, k, seed=1):
    torch.manual_seed(seed)
    return torch.randn(n, k, dtype=torch.bfloat16, device="cuda")


def _set_cap(max_bytes):
    # None -> the hardware-derived default (memory-side cache size, with
    # the 256 MiB fallback); an int -> that exact cap. The accessor caches
    # its one evaluation, so clear it after every change.
    if max_bytes is None:
        os.environ.pop(_MAX_BYTES_VAR, None)
    else:
        os.environ[_MAX_BYTES_VAR] = str(max_bytes)
    envs.disable_envs_cache()
    _skinny_gemm_max_weight_bytes.cache_clear()


def _skinny_dispatch(monkeypatch, x, w):
    """Whether rocm_unquantized_gemm_impl took the wvSplitK path, and its output.

    Spied at the op boundary rather than read from torch.profiler, which
    records nothing while another ROCProfiler SDK tool (e.g. the CI kernel
    recorder) is registered in the process.
    """
    calls = 0
    wvsplitk = ops.wvSplitK

    def spy(*args):
        nonlocal calls
        calls += 1
        return wvsplitk(*args)

    with monkeypatch.context() as m:
        m.setattr(ops, "wvSplitK", spy)
        out = rocm_unquantized_gemm_impl(x, w, None)
    return calls == 1, out


def _meta(shape):
    """The guard only reads nbytes and shape, so the decision table runs on
    meta tensors: representing the 2.4 GiB lm_head class costs nothing."""
    return torch.zeros(shape, dtype=torch.bfloat16, device="meta")


# The decision table: one row per measured weight class x row count x cap.
# (id, shape, n, cap, expect_skinny)
_GUARD_CASES = [
    # The 140 MiB dense class is under every cap in play: unchanged.
    ("dense_140mib_n2_new_cap", DENSE_SMALL, 2, NEW_CAP, True),
    ("dense_140mib_n6_new_cap", DENSE_SMALL, 6, NEW_CAP, True),
    # n > 6 is the dispatch window's business, not the cap's: the guard itself
    # is bytes-only.
    ("small_n8_new_cap", SMALL_SHAPE, 8, NEW_CAP, True),
    # The 316 MiB draft lm_head shard was gated by the 1x cache cap too, and is
    # freed here. The classes that do not move are the ones already under
    # 256 MiB and the ones still above 384 MiB.
    ("draft_lm_head_316mib_n6_old_cap", DRAFT_LM_HEAD, 6, OLD_CAP, False),
    ("draft_lm_head_316mib_n6_new_cap", DRAFT_LM_HEAD, 6, NEW_CAP, True),
    # The fix: Qwen3.8-27B's 340 MiB gate_up is admitted at 1.5x the cache for
    # every row count the window covers...
    ("qwen38_gate_up_340mib_n2_new_cap", QWEN38_GATE_UP, 2, NEW_CAP, True),
    ("qwen38_gate_up_340mib_n3_new_cap", QWEN38_GATE_UP, 3, NEW_CAP, True),
    ("qwen38_gate_up_340mib_n4_new_cap", QWEN38_GATE_UP, 4, NEW_CAP, True),
    ("qwen38_gate_up_340mib_n5_new_cap", QWEN38_GATE_UP, 5, NEW_CAP, True),
    ("qwen38_gate_up_340mib_n6_new_cap", QWEN38_GATE_UP, 6, NEW_CAP, True),
    # ...and was gated by the 1x cap this PR replaces, which is where the n=2
    # and n=4 rows of the end-to-end table come from.
    ("qwen38_gate_up_340mib_n2_old_cap", QWEN38_GATE_UP, 2, OLD_CAP, False),
    ("qwen38_gate_up_340mib_n6_old_cap", QWEN38_GATE_UP, 6, OLD_CAP, False),
    # n=1 keeps the stock wvSplitK path even when the weight is gated.
    ("qwen38_gate_up_340mib_n1_old_cap", QWEN38_GATE_UP, 1, OLD_CAP, True),
    # Qwen3-32B's 500 MiB gate_up is the one measured loss: it stays gated at
    # 1.5x, which is why the shipped cap is not the 4x revision that admitted
    # it (and cost +0.52% at n=2, +0.41% at n=6).
    ("qwen32_gate_up_500mib_n2_new_cap", QWEN32_GATE_UP, 2, NEW_CAP, False),
    ("qwen32_gate_up_500mib_n6_new_cap", QWEN32_GATE_UP, 6, NEW_CAP, False),
    ("qwen32_gate_up_500mib_n6_wide_cap", QWEN32_GATE_UP, 6, WIDE_CAP, True),
    # The multi-GiB lm_head class stays out of the skinny path either way.
    ("lm_head_2425mib_n2_new_cap", DENSE_LM_HEAD, 2, NEW_CAP, False),
    ("lm_head_2425mib_n6_wide_cap", DENSE_LM_HEAD, 6, WIDE_CAP, False),
    ("lm_head_2425mib_n1_new_cap", DENSE_LM_HEAD, 1, NEW_CAP, True),
]


@pytest.mark.parametrize(
    "label,shape,n,cap,expect_skinny",
    _GUARD_CASES,
    ids=[case[0] for case in _GUARD_CASES],
)
def test_guard_decision(label, shape, n, cap, expect_skinny):
    """Decision table: bytes-gated at 1 < n <= 6, n=1 (no pathology) always
    permits, and the boundary separates the 340 MiB class the skinny kernel is
    measured faster on from the 500 MiB class it is measured slower on."""
    _set_cap(cap)
    assert lmhead_skinny_guard_permits(_meta(shape), n) is expect_skinny, label


# Canned amdsmi cache lists (amdsmi_get_gpu_cache_info(...)["cache"]),
# trimmed to the fields the parse keys on; sizes are KB as amdsmi
# reports them.
_AMD_SMI_MI355X = [
    # L1 data / L1 inst / L2: the levels below the boundary.
    {
        "cache_properties": ["DATA_CACHE", "SIMD_CACHE"],
        "cache_level": 1,
        "cache_size": 32,
    },
    {
        "cache_properties": ["INST_CACHE", "SIMD_CACHE"],
        "cache_level": 1,
        "cache_size": 64,
    },
    {
        "cache_properties": ["DATA_CACHE", "SIMD_CACHE"],
        "cache_level": 2,
        "cache_size": 4096,
    },
    # The memory-side cache (MALL): 256 MiB, the level the guard keys on.
    {
        "cache_properties": ["DATA_CACHE", "SIMD_CACHE"],
        "cache_level": 3,
        "cache_size": 262144,
    },
]
_AMD_SMI_MI300X_CLASS = [
    {"cache_properties": ["DATA_CACHE"], "cache_level": 2, "cache_size": 8192},
    {"cache_properties": ["DATA_CACHE"], "cache_level": 3, "cache_size": 131072},
]


def test_l3_parse_selects_level3_data_cache():
    """The parse takes the level-3 DATA_CACHE (the memory-side cache),
    not the L2 below it, in amdsmi's KB units."""
    assert _amd_l3_cache_bytes(_AMD_SMI_MI355X) == 256 * 1024 * 1024
    assert _amd_l3_cache_bytes(_AMD_SMI_MI300X_CLASS) == 128 * 1024 * 1024
    # Empty list, or instruction caches only: no L3 to key on.
    assert _amd_l3_cache_bytes([]) is None
    assert (
        _amd_l3_cache_bytes(
            [{"cache_properties": ["INST_CACHE"], "cache_level": 3, "cache_size": 64}]
        )
        is None
    )


@pytest.mark.parametrize(
    "l3_bytes,expect_cap,expect_gate_up_skinny",
    [
        # MI355X-class: 256 MiB cache -> 384 MiB cap, admits the 340 MiB class.
        (256 * _MIB, NEW_CAP, True),
        # MI300X-class: 128 MiB cache -> 192 MiB cap, still gates it.
        (128 * _MIB, 192 * _MIB, False),
        # Unreadable cache -> 1.5x the 256 MiB fallback.
        (None, NEW_CAP, True),
    ],
)
def test_cap_env_hardware_fallback_precedence(
    monkeypatch, l3_bytes, expect_cap, expect_gate_up_skinny
):
    """Unset env: the cap is 1.5x whatever L3 size the library reports, so the
    decision boundary moves with the part (the 340 MiB class is admitted on
    MI355X and gated on MI300X-class parts, where the multiple is unmeasured);
    an unreadable L3 falls back to 1.5x the documented 256 MiB; an explicit
    env value overrides the hardware."""
    _set_cap(None)
    monkeypatch.setattr(
        "vllm.model_executor.layers.utils._amd_l3_cache_bytes",
        lambda cache_info=None: l3_bytes,
    )
    _skinny_gemm_max_weight_bytes.cache_clear()
    assert _skinny_gemm_max_weight_bytes() == expect_cap
    assert (
        lmhead_skinny_guard_permits(_meta(QWEN38_GATE_UP), 6) is expect_gate_up_skinny
    )

    _set_cap(WIDE_CAP)
    assert _skinny_gemm_max_weight_bytes() == WIDE_CAP


@pytest.mark.parametrize("shape", [QWEN32_GATE_UP, DENSE_LM_HEAD])
def test_census_warning_fires_once_per_site(caplog, shape):
    """One census WARNING per (shape, n) per process, on both gated classes.
    The cap is pinned so this does not depend on the host's L3 size."""
    _set_cap(NEW_CAP)
    w = _meta(shape)
    with caplog.at_level("WARNING", logger="vllm.model_executor.layers.utils"):
        assert not lmhead_skinny_guard_permits(w, 5)
        assert not lmhead_skinny_guard_permits(w, 5)  # same (shape, n): once
        assert not lmhead_skinny_guard_permits(w, 6)  # new n: second line
    warns = [r for r in caplog.records if "skinny-GEMM guard engaged" in r.message]
    assert len(warns) == 2
    assert str(shape[0]) in warns[0].message and "n=5" in warns[0].message
    assert "n=6" in warns[1].message


@pytest.mark.parametrize("n", [2, 4, 6])
@pytest.mark.parametrize(
    "cap,expect_skinny",
    [
        (NEW_CAP, True),  # shipped cap: the 340 MiB weight takes wvSplitK
        (OLD_CAP, False),  # 1x cache cap: redirected, the pre-PR behaviour
    ],
)
def test_gate_up_dispatch(monkeypatch, n, cap, expect_skinny):
    """Qwen3.8-27B's 340 MiB MLP gate_up, at every row count in the window:
    wvSplitK under the shipped cap, the generic GEMM under the 1x cache cap
    this PR replaces. These are the dispatches behind the n=2/n=4/n=6 rows of
    the end-to-end table, and both paths must agree within bf16 tolerance."""
    _set_cap(cap)
    w = _weight(QWEN38_GATE_UP)
    x = _x(n, QWEN38_GATE_UP[1])
    ref = torch.nn.functional.linear(x, w)
    skinny, out = _skinny_dispatch(monkeypatch, x, w)
    assert skinny is expect_skinny
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-1)


@pytest.mark.parametrize(
    "cap,expect_skinny",
    [
        (NEW_CAP, False),  # the measured loss stays on the generic GEMM
        (WIDE_CAP, True),  # the withdrawn 4x cap admitted it
    ],
)
def test_gated_class_dispatch(monkeypatch, cap, expect_skinny):
    """Qwen3-32B's 500 MiB gate_up at n=6: gated at the shipped cap (where it
    measured 0.4-0.5% slower on the skinny path) and admitted by the 4x
    revision, which is why the cap is 1.5x."""
    _set_cap(cap)
    w = _weight(QWEN32_GATE_UP)
    x = _x(6, QWEN32_GATE_UP[1])
    ref = torch.nn.functional.linear(x, w)
    skinny, out = _skinny_dispatch(monkeypatch, x, w)
    assert skinny is expect_skinny
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-1)


@pytest.mark.parametrize(
    "shape,n,expect_skinny",
    [
        (SMALL_SHAPE, 6, True),  # the row this PR adds to the window
        (DENSE_SMALL, 7, False),  # n=7 is outside the skinny branch
    ],
)
def test_guard_no_op_where_it_must_be(monkeypatch, shape, n, expect_skinny):
    """The window, not the cap, decides outside 1 < n <= 6: a 29 MiB weight
    takes wvSplitK at n=6 and nothing takes it at n=7, under the default cap
    AND a raised one."""
    w = _weight(shape)
    x = _x(n, shape[1])
    ref = torch.nn.functional.linear(x, w)
    for cap in (None, WIDE_CAP):
        _set_cap(cap)
        _skinny_guard_warned.clear()
        skinny, out = _skinny_dispatch(monkeypatch, x, w)
        assert skinny == expect_skinny, (
            f"cap={cap} bytes: skinny dispatch changed for shape={shape} n={n}"
        )
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-1)


def test_n1_big_weight_dispatch_unchanged(monkeypatch):
    """n=1 must keep the stock wvSplitK skinny kernel even under a cap that
    gates the weight, so single-row steps stay bit-identical to stock."""
    _set_cap(OLD_CAP)
    w = _weight(QWEN38_GATE_UP)
    x = _x(1, QWEN38_GATE_UP[1])
    skinny, _ = _skinny_dispatch(monkeypatch, x, w)
    assert skinny, "n=1 was redirected by the guard; the carve-out is missing"
