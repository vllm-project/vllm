# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing/selection tests for the AITER ASM cprr DCP-verify route.

Companion to the upstream segmented-verify tests. Everything here is pure CPU:
it pins the *decisions* (which route a KV group takes, which head count the
kernel runs at, which configurations are refused) rather than kernel numerics.
The numerics parity test against the segmented route needs a GPU and both
routes built; it is marked and skipped when unavailable.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

rocm_aiter_mla = pytest.importorskip(
    "vllm.v1.attention.backends.mla.rocm_aiter_mla",
    reason="ROCm AITER MLA backend not available",
)

_heads = rocm_aiter_mla._asm_dcp_verify_heads
_configured = rocm_aiter_mla._asm_dcp_verify_configured
_select_route = rocm_aiter_mla._select_dcp_decode_route
Route = rocm_aiter_mla._DCPDecodeRoute
NATIVE = rocm_aiter_mla._NATIVE_CPRR_HEADS
MIN_QLEN = rocm_aiter_mla._MIN_CPRR_QLEN


# --------------------------------------------------------------------------
# _asm_dcp_verify_heads -- which head count the cprr kernel runs at
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", NATIVE)
def test_native_head_counts_are_used_as_is(n):
    assert _heads(n) == n


def test_non_native_head_count_pads_up_to_the_next_native():
    """K3 at TP8/DCP8 gathers 96 heads for the target; unless AITER reports 96
    native it must run at 128, not silently fall out of the asm path."""
    assert _heads(96) == 128
    assert _heads(1) == 16
    assert _heads(17) == 32
    assert _heads(65) == 128


def test_head_count_above_the_largest_native_is_unservable():
    """0 means 'cannot serve'; anything else would route a shape the kernel
    has no build for."""
    assert _heads(max(NATIVE) + 1) == 0
    assert _heads(256) == 0


# --------------------------------------------------------------------------
# _asm_dcp_verify_configured -- reachability
# --------------------------------------------------------------------------


@pytest.fixture
def on_gfx950(monkeypatch):
    """The cprr kernels are built only for gfx950, so the gate checks the arch.
    Patched rather than detected, so both branches run on any runner."""
    import vllm.platforms.rocm as rocm

    monkeypatch.setattr(rocm, "on_gfx950", lambda: True)


def test_route_needs_dcp(on_gfx950):
    assert _configured(dcp_world_size=1, cp_interleave=1, multi_token_decode=True) is (
        False
    )
    assert _configured(dcp_world_size=8, cp_interleave=1, multi_token_decode=True) is (
        True
    )


def test_round_robin_interleave_other_than_one_is_excluded(on_gfx950):
    """The kernel's global-position causal window assumes interleave 1, the
    same restriction the segmented gate carries."""
    assert _configured(dcp_world_size=8, cp_interleave=2, multi_token_decode=True) is (
        False
    )
    assert _configured(dcp_world_size=8, cp_interleave=16, multi_token_decode=True) is (
        False
    )


def test_route_needs_multi_token_decode(on_gfx950):
    """Single-token decode is already served. Enabling the route for it would
    pad the head count on every step and buy nothing."""
    assert _configured(dcp_world_size=8, cp_interleave=1, multi_token_decode=False) is (
        False
    )


def test_route_needs_gfx950(monkeypatch):
    """hsa/gfx942/mla and hsa/gfx1250/mla carry no cprr rows, so off gfx950 the
    kernel lookup fails at the first verify step rather than falling back."""
    import vllm.platforms.rocm as rocm

    monkeypatch.setattr(rocm, "on_gfx950", lambda: False)
    assert _configured(dcp_world_size=8, cp_interleave=1, multi_token_decode=True) is (
        False
    )


# --------------------------------------------------------------------------
# AiterMLAMetadataBuilder -- the route the builder selects
# --------------------------------------------------------------------------

DCP = 8


def _build(monkeypatch, gathered_heads, segmented_supported=True, planner=None):
    """Run the real builder __init__ on CPU at TP8/DCP8 with speculative decoding.

    Stubs only what needs a GPU, AITER, or a DCP group, so the route decision
    under test is the one the builder actually makes.
    """

    def init_common_builder(self, *args, **kwargs):
        self.num_heads = gathered_heads // DCP
        self.q_data_type = torch.bfloat16
        self.mla_dims = SimpleNamespace(
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
        )
        self.dcp_world_size = DCP
        self.non_causal_multi_token_decode = False
        self.reorder_batch_threshold = 5

    monkeypatch.setattr(
        rocm_aiter_mla.MLACommonMetadataBuilder, "__init__", init_common_builder
    )
    monkeypatch.setattr(
        rocm_aiter_mla,
        "_segmented_dcp_verify_supported",
        lambda *args: segmented_supported,
    )
    monkeypatch.setattr(rocm_aiter_mla, "_fp8_mla_prefill_supported", lambda: False)
    # These cases pick between cprr and segmented. On a gfx942 runner the real
    # arch would add the Triton verify route, which this stub cannot build.
    import vllm.platforms.rocm as rocm

    monkeypatch.setattr(rocm, "on_gfx942", lambda: False)
    monkeypatch.setattr(
        rocm_aiter_mla, "get_dcp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=256),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter",
        SimpleNamespace(
            dtypes=SimpleNamespace(fp8="fp8", fp16="fp16", bf16="bf16"),
            get_mla_metadata_info_v1=lambda *args, **kwargs: tuple(
                (1, torch.int32) for _ in range(6)
            ),
            get_mla_decode_shape_support=planner
            or (lambda *args, **kwargs: SimpleNamespace(native=False, supported=None)),
        ),
    )
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=4),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=DCP, cp_kv_cache_interleave_size=1
        ),
        model_config=SimpleNamespace(max_model_len=16, dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        cache_config=SimpleNamespace(cache_dtype="fp8_e4m3", num_gpu_blocks=None),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: False),
            static_forward_context={},
        ),
    )
    return rocm_aiter_mla.AiterMLAMetadataBuilder(
        kv_cache_spec=SimpleNamespace(block_size=1, dtype=torch.bfloat16),
        layer_names=["layer.0"],
        vllm_config=config,
        device=torch.device("cpu"),
    )


def test_selects_cprr_for_k3_gathered_heads(on_gfx950, monkeypatch):
    """K3 at TP8/DCP8 gathers 96 heads; unless AITER's planner reports 96
    native, the builder must take cprr padded to 128."""
    builder = _build(monkeypatch, gathered_heads=96)
    assert builder._asm_dcp_verify
    assert builder._asm_dcp_verify_heads == 128
    assert builder._num_attention_heads == 128


def _fake_shape_support(monkeypatch, native_max_qlen=6, supported=True):
    """AITER's planner as v0.1.27+ answers cprr queries, and the queries asked.
    The builder's other planner queries get the same answer as in _build."""
    asked: list[tuple] = []

    def planner(num_heads, qlen, q_dtype, kv_dtype, **kwargs):
        if not kwargs.get("cp_round_robin"):
            return SimpleNamespace(native=False, supported=None)
        asked.append((num_heads, qlen, q_dtype, kv_dtype, kwargs))
        return SimpleNamespace(native=qlen <= native_max_qlen, supported=supported)

    monkeypatch.setitem(
        sys.modules,
        "aiter",
        SimpleNamespace(
            dtypes=SimpleNamespace(fp8="fp8"), get_mla_decode_shape_support=planner
        ),
    )
    return planner, asked


@pytest.mark.parametrize("supported", [True, None], ids=["asm", "opus"])
def test_selects_native_96_when_aiter_reports_it(on_gfx950, monkeypatch, supported):
    """The fp8 cprr kernel runs 96 heads unpadded where AITER plans it native,
    which skips the 96 -> 128 query pad and a quarter of the kernel's heads."""
    planner, _ = _fake_shape_support(monkeypatch, supported=supported)
    builder = _build(monkeypatch, gathered_heads=96, planner=planner)
    assert builder._asm_dcp_verify
    assert builder._asm_dcp_verify_heads == 96
    assert builder._num_attention_heads == 96


def test_native_96_asks_every_cprr_qlen(monkeypatch):
    _, asked = _fake_shape_support(monkeypatch)
    assert rocm_aiter_mla._aiter_native_fp8_cprr(96, "fp8", 6, DCP)
    cprr = dict(return_lse=True, cp_world_size=DCP, cp_round_robin=True)
    assert asked == [(96, q, "fp8", "fp8", cprr) for q in range(MIN_QLEN, 7)]


@pytest.mark.parametrize(
    "heads,kv_cache_dtype,max_qlen,native_max_qlen,supported",
    [
        (96, "fp8", 7, 6, True),  # AITER folds 96 heads past qlen 6
        (96, "fp8", 5, 6, False),  # planned native, but no kernel
        (96, "auto", 5, 6, True),  # bf16 KV is not probed
        (112, "fp8", 5, 6, True),  # only 96 is probed
    ],
)
def test_native_96_keeps_padding_otherwise(
    monkeypatch, heads, kv_cache_dtype, max_qlen, native_max_qlen, supported
):
    _fake_shape_support(monkeypatch, native_max_qlen, supported)
    assert not rocm_aiter_mla._aiter_native_fp8_cprr(
        heads, kv_cache_dtype, max_qlen, DCP
    )


def test_native_96_needs_aiter_shape_planner(monkeypatch):
    """Builds before get_mla_decode_shape_support keep padding: some of them
    reject 96-head metadata on the OPUS route."""
    monkeypatch.setitem(
        sys.modules, "aiter", SimpleNamespace(dtypes=SimpleNamespace(fp8="fp8"))
    )
    assert not rocm_aiter_mla._aiter_native_fp8_cprr(96, "fp8", 5, DCP)


@pytest.mark.parametrize(
    "gfx950,gathered_heads",
    [
        (True, 256),  # above the largest native cprr kernel
        (False, 96),  # cprr kernels exist only on gfx950
    ],
)
def test_falls_back_to_segmented_when_cprr_cannot_serve(
    monkeypatch, gfx950, gathered_heads
):
    """Decode must keep the gathered head count, not cprr's padded one."""
    import vllm.platforms.rocm as rocm

    monkeypatch.setattr(rocm, "on_gfx950", lambda: gfx950)
    builder = _build(monkeypatch, gathered_heads=gathered_heads)
    assert not builder._asm_dcp_verify
    assert builder._num_attention_heads == gathered_heads


def test_without_any_route_names_the_missing_segmented_build(on_gfx950, monkeypatch):
    with pytest.raises(ValueError) as exc:
        _build(monkeypatch, gathered_heads=256, segmented_supported=False)
    assert "256 DCP-gathered heads" in str(exc.value)
    assert "lacks segmented MLA decode" in str(exc.value)


# --------------------------------------------------------------------------
# qlen floor
# --------------------------------------------------------------------------


def test_min_cprr_qlen_is_above_two():
    """Qlen 2 is below CPRR's floor and must use segmented verification."""
    assert MIN_QLEN > 2


@pytest.mark.parametrize(
    "segmented,triton,causal,qlen,asm,expected",
    [
        (True, False, True, 1, True, Route.PLAIN),
        (True, False, True, 2, True, Route.SEGMENTED),
        (True, False, True, 3, True, Route.CPRR),
        (True, False, True, 4, True, Route.CPRR),
        (True, False, True, 4, False, Route.SEGMENTED),
        (True, False, False, 2, True, Route.PLAIN),
        (True, False, False, 4, False, Route.PLAIN),
        (False, False, True, 3, True, Route.CPRR),
        # gfx942: no cprr and no segmented, so causal verify goes to Triton.
        (False, True, True, 1, False, Route.PLAIN),
        (False, True, True, 2, False, Route.TRITON),
        (False, True, True, 4, False, Route.TRITON),
        (False, True, False, 4, False, Route.PLAIN),
        # cprr still wins at or above its qlen floor.
        (False, True, True, 4, True, Route.CPRR),
        (False, True, True, 2, True, Route.TRITON),
    ],
)
def test_dcp_decode_route(segmented, triton, causal, qlen, asm, expected):
    route = _select_route(
        supports_segmented=segmented,
        supports_triton=triton,
        causal=causal,
        max_qo_len=qlen,
        asm_selected=asm,
    )
    assert route is expected


def test_causal_multi_token_batch_without_a_valid_route_fails():
    with pytest.raises(RuntimeError, match="requires either segmented MLA"):
        _select_route(
            supports_segmented=False,
            supports_triton=False,
            causal=True,
            max_qo_len=2,
            asm_selected=True,
        )


# Kernel numerics live in test_rocm_aiter_mla_dcp_cprr_numerics.py, which runs
# the real builder and the real asm kernel on a gfx950 GPU.
