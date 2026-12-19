# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-collectable unit tests for AITER FP8 OPUS direct-paged sparse MLA prefill.

Mocks AITER's ``pa_sparse_prefill_fp8_opus_vllm_paged`` op and gfx950 platform
checks so routing, fallback, kill-switch, and decode-preservation invariants
can be collected and executed without GPU hardware.
"""

from __future__ import annotations

import importlib
import types
from types import SimpleNamespace

import pytest


def _require_vllm_and_torch():
    torch = pytest.importorskip("torch")
    vllm = pytest.importorskip("vllm")
    return torch, vllm


def _make_aligned_inputs(
    torch,
    *,
    num_tokens: int = 8,
    num_heads: int = 64,
    head_dim: int = 512,
    swa_blocks: int = 4,
    swa_bs: int = 128,
    comp_blocks: int | None = 4,
    comp_bs: int = 64,
    with_sink: bool = True,
):
    q = torch.zeros((num_tokens, num_heads, head_dim), dtype=torch.bfloat16)
    out = torch.zeros_like(q)
    swa_cache = torch.zeros((swa_blocks, swa_bs, 584), dtype=torch.uint8)
    swa_indptr = torch.arange(num_tokens + 1, dtype=torch.int32)
    swa_indices = torch.arange(num_tokens, dtype=torch.int32)
    if comp_blocks is not None:
        comp_cache = torch.zeros((comp_blocks, comp_bs, 584), dtype=torch.uint8)
        topk_indptr = torch.arange(num_tokens + 1, dtype=torch.int32)
        topk_indices = torch.arange(num_tokens, dtype=torch.int32)
    else:
        comp_cache = None
        topk_indptr = None
        topk_indices = None
    sink = torch.zeros(num_heads, dtype=torch.float32) if with_sink else None
    return dict(
        q=q,
        out=out,
        swa_k_cache=swa_cache,
        swa_indptr=swa_indptr,
        swa_indices=swa_indices,
        compressed_k_cache=comp_cache,
        topk_indptr=topk_indptr,
        topk_indices=topk_indices,
        attn_sink=sink,
    )


def _install_mock_aiter_op(monkeypatch, op_fn, module_name="aiter.ops.mla_sparse_prefill"):
    """Inject a fake AITER module exposing pa_sparse_prefill_fp8_opus_vllm_paged."""
    import vllm._aiter_ops as aiter_ops

    real_import = importlib.import_module
    fake_mod = types.SimpleNamespace()
    if op_fn is not None:
        fake_mod.pa_sparse_prefill_fp8_opus_vllm_paged = op_fn

    def fake_import(name: str, *args, **kwargs):
        if name == module_name:
            return fake_mod
        if name in (
            "aiter.ops.mla_sparse_prefill",
            "aiter.ops.pa_sparse_prefill_opus",
        ):
            raise ImportError(f"mocked missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    aiter_ops.rocm_aiter_ops._opus_fp8_vllm_paged_prefill_op.cache_clear()


def _enable_mock_gfx950(monkeypatch, *, on_gfx950: bool = True, aiter_on: bool = True):
    import vllm._aiter_ops as aiter_ops
    import vllm.platforms.rocm as rocm_platform

    monkeypatch.setattr(aiter_ops, "is_aiter_found_and_supported", lambda: True)
    monkeypatch.setattr(rocm_platform, "on_gfx950", lambda: on_gfx950)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1" if aiter_on else "0")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MLA", "1")
    aiter_ops.rocm_aiter_ops.refresh_env_variables()


def test_env_kill_switch_default_and_override(monkeypatch) -> None:
    """VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL defaults to True and obeys 0/False."""
    import importlib.util
    from pathlib import Path

    # Load vllm/envs.py directly so this test runs even on hosts without torch.
    envs_path = Path(__file__).resolve().parents[3] / "vllm" / "envs.py"
    spec = importlib.util.spec_from_file_location("_vllm_envs_unit", envs_path)
    assert spec is not None and spec.loader is not None
    envs_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(envs_mod)

    monkeypatch.delenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", raising=False)
    assert envs_mod.VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL is True

    monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "0")
    assert envs_mod.VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL is False

    monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "false")
    assert envs_mod.VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL is False

    monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "1")
    assert envs_mod.VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL is True


def test_feature_detection_import_guard(monkeypatch) -> None:
    """Feature probe finds the op in primary/re-export modules or returns None."""
    _require_vllm_and_torch()
    from vllm._aiter_ops import rocm_aiter_ops

    sentinel = lambda *a, **k: None  # noqa: E731
    _install_mock_aiter_op(monkeypatch, sentinel, "aiter.ops.mla_sparse_prefill")
    assert rocm_aiter_ops._opus_fp8_vllm_paged_prefill_op() is sentinel

    _install_mock_aiter_op(monkeypatch, sentinel, "aiter.ops.pa_sparse_prefill_opus")
    assert rocm_aiter_ops._opus_fp8_vllm_paged_prefill_op() is sentinel

    # Older AITER: module exists but lacks the symbol -> None, no exception.
    _install_mock_aiter_op(monkeypatch, None, "aiter.ops.mla_sparse_prefill")
    assert rocm_aiter_ops._opus_fp8_vllm_paged_prefill_op() is None


def test_gate_arch_kill_switch_and_missing_op(monkeypatch) -> None:
    """Gate requires gfx950, AITER+MLA enabled, kill-switch ON, and op present."""
    _require_vllm_and_torch()
    from vllm._aiter_ops import rocm_aiter_ops

    sentinel = lambda *a, **k: None  # noqa: E731
    try:
        _install_mock_aiter_op(monkeypatch, sentinel)
        monkeypatch.delenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", raising=False)
        _enable_mock_gfx950(monkeypatch, on_gfx950=True, aiter_on=True)
        assert rocm_aiter_ops.is_opus_fp8_prefill_enabled() is True

        # Kill-switch disables it.
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "0")
        rocm_aiter_ops.refresh_env_variables()
        assert rocm_aiter_ops.is_opus_fp8_prefill_enabled() is False

        # Non-gfx950 disables it silently.
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "1")
        _enable_mock_gfx950(monkeypatch, on_gfx950=False, aiter_on=True)
        assert rocm_aiter_ops.is_opus_fp8_prefill_enabled() is False

        # Missing op (older AITER) disables it silently.
        _install_mock_aiter_op(monkeypatch, None)
        _enable_mock_gfx950(monkeypatch, on_gfx950=True, aiter_on=True)
        assert rocm_aiter_ops.is_opus_fp8_prefill_enabled() is False
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize("num_heads", [32, 64])
@pytest.mark.parametrize("swa_only", [False, True])
def test_opus_fp8_prefill_dispatch_contract(
    monkeypatch, num_heads: int, swa_only: bool
) -> None:
    """Dispatcher forwards the exact 11-arg contract for two-cache and SWA-only."""
    torch, _ = _require_vllm_and_torch()
    from vllm._aiter_ops import rocm_aiter_ops

    calls: list[tuple[tuple, dict]] = []

    def fake_op(*args, **kwargs):
        calls.append((args, kwargs))
        out = kwargs.get("out")
        return out if out is not None else torch.empty_like(args[0])

    try:
        _install_mock_aiter_op(monkeypatch, fake_op)
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "1")
        _enable_mock_gfx950(monkeypatch, on_gfx950=True, aiter_on=True)

        inp = _make_aligned_inputs(
            torch,
            num_tokens=4,
            num_heads=num_heads,
            comp_blocks=None if swa_only else 4,
        )
        handled, result = rocm_aiter_ops.opus_fp8_sparse_mla_prefill_fwd(
            q=inp["q"],
            swa_k_cache=inp["swa_k_cache"],
            swa_indptr=inp["swa_indptr"],
            swa_indices=inp["swa_indices"],
            sm_scale=0.0441941738,
            out=inp["out"],
            attn_sink=inp["attn_sink"],
            compressed_k_cache=inp["compressed_k_cache"],
            topk_indptr=inp["topk_indptr"],
            topk_indices=inp["topk_indices"],
        )
        assert handled is True
        assert result is inp["out"]
        assert len(calls) == 1
        args, kwargs = calls[0]
        assert len(args) == 9
        (
            q_arg,
            unified_kv,
            prefix_idx,
            prefix_ptr,
            ext_kv,
            ext_idx,
            ext_ptr,
            sink_arg,
            scale_arg,
        ) = args
        assert q_arg is inp["q"]
        assert ext_kv is inp["swa_k_cache"]
        assert torch.equal(ext_idx, inp["swa_indices"])
        assert torch.equal(ext_ptr, inp["swa_indptr"])
        assert torch.equal(sink_arg, inp["attn_sink"])
        assert isinstance(scale_arg, float)
        assert kwargs["out"] is inp["out"]
        assert kwargs["num_kv_splits"] is None
        if swa_only:
            assert unified_kv.shape == (1, inp["swa_k_cache"].shape[1], 584)
            assert prefix_idx.numel() == 0
            assert torch.equal(prefix_ptr, torch.zeros_like(inp["swa_indptr"]))
        else:
            assert unified_kv is inp["compressed_k_cache"]
            assert torch.equal(prefix_idx, inp["topk_indices"])
            assert torch.equal(prefix_ptr, inp["topk_indptr"])
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


def test_opus_fp8_prefill_unsupported_configs_warn_and_fallback(monkeypatch) -> None:
    """Unsupported shapes/dtypes/block sizes/splits warn once and never raise."""
    torch, _ = _require_vllm_and_torch()
    import vllm._aiter_ops as aiter_ops
    from vllm._aiter_ops import rocm_aiter_ops

    warnings: list[str] = []
    monkeypatch.setattr(
        aiter_ops.logger,
        "warning_once",
        lambda msg, *args, **kwargs: warnings.append(msg % args if args else msg),
    )

    def raising_op(*args, **kwargs):
        raise RuntimeError("simulated runtime rejection")

    try:
        _install_mock_aiter_op(monkeypatch, raising_op)
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "1")
        _enable_mock_gfx950(monkeypatch, on_gfx950=True, aiter_on=True)

        base = _make_aligned_inputs(torch)

        # 1. Non-bf16 Q
        bad_q = dict(base, q=base["q"].half(), out=base["out"].half())
        assert rocm_aiter_ops.opus_fp8_sparse_mla_prefill_fwd(
            sm_scale=0.1, **bad_q
        ) == (False, None)
        assert "bfloat16" in warnings[-1]

        # 2. Non-power-of-2 block size
        bad_bs = dict(
            base,
            swa_k_cache=torch.zeros((2, 48, 584), dtype=torch.uint8),
        )
        assert rocm_aiter_ops.opus_fp8_sparse_mla_prefill_fwd(
            sm_scale=0.1, **bad_bs
        ) == (False, None)
        assert "power of 2" in warnings[-1]

        # 3. Unpadded block_size=1 (584 B is not 16-byte aligned)
        bad_bs1 = dict(
            base,
            swa_k_cache=torch.zeros((2, 1, 584), dtype=torch.uint8),
        )
        assert rocm_aiter_ops.opus_fp8_sparse_mla_prefill_fwd(
            sm_scale=0.1, **bad_bs1
        ) == (False, None)
        assert "16-byte aligned" in warnings[-1]

        # 4. Invalid num_kv_splits
        assert rocm_aiter_ops.opus_fp8_sparse_mla_prefill_fwd(
            sm_scale=0.1, num_kv_splits=64, **base
        ) == (False, None)
        assert "num_kv_splits" in warnings[-1]

        # 5. RuntimeError from op itself is caught and falls back safely
        assert rocm_aiter_ops.opus_fp8_sparse_mla_prefill_fwd(
            sm_scale=0.1, **base
        ) == (False, None)
        assert "simulated runtime rejection" in warnings[-1]
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


def test_deepseek_v41_prefill_routes_opus_and_decode_untouched(monkeypatch) -> None:
    """DeepSeek-V4.1 prefill routes to FP8 OPUS; fallback & decode stay on Triton."""
    torch, _ = _require_vllm_and_torch()
    import vllm.models.deepseek_v41.amd.rocm as dsv41_rocm
    from vllm._aiter_ops import rocm_aiter_ops

    opus_calls: list[tuple] = []
    triton_calls: list[tuple] = []
    inv_rope_bf16_calls: list[tuple] = []
    inv_rope_mxfp8_calls: list[tuple] = []

    def fake_opus(*args, **kwargs):
        opus_calls.append((args, kwargs))
        out = kwargs.get("out")
        return out if out is not None else torch.empty_like(args[0])

    monkeypatch.setattr(
        rocm_aiter_ops, "triton_sparse_mla_fwd", lambda *a, **k: triton_calls.append((a, k))
    )
    monkeypatch.setattr(
        dsv41_rocm,
        "rocm_inverse_rope_rows_",
        lambda *a, **k: inv_rope_bf16_calls.append((a, k)),
    )
    monkeypatch.setattr(
        dsv41_rocm,
        "rocm_inverse_rope_mxfp8_rows",
        lambda *a, **k: inv_rope_mxfp8_calls.append((a, k)),
    )

    inp = _make_aligned_inputs(torch, num_tokens=4, num_heads=64)
    positions = torch.arange(4, dtype=torch.int64)
    cos_sin = torch.zeros((16, 64), dtype=torch.float32)

    attn = dsv41_rocm.DeepseekV41ROCMAiterMLAAttention.__new__(
        dsv41_rocm.DeepseekV41ROCMAiterMLAAttention
    )
    torch.nn.Module.__init__(attn)
    attn.scale = 512**-0.5
    attn.n_local_heads = 64
    attn.head_dim = 512
    attn.rope_head_dim = 64
    attn.attn_sink = inp["attn_sink"]
    attn.kv_cache_dtype = "fp8_ds_mla"
    attn._plain_fp8_kv = False
    attn._use_aiter_sparse_mla = True
    attn.akr = None
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=cos_sin)
    attn.swa_cache_layer = SimpleNamespace(kv_cache=inp["swa_k_cache"])

    swa_md = SimpleNamespace(
        num_prefill_tokens=4,
        num_decodes=1,
        num_decode_tokens=1,
        prefill_swa_ragged_indices=inp["swa_indices"],
        prefill_swa_ragged_indptr=inp["swa_indptr"],
        decode_swa_ragged_indices=inp["swa_indices"][:1],
        decode_swa_ragged_indptr=inp["swa_indptr"][:2],
    )
    monkeypatch.setattr(
        attn,
        "_prefill_topk_ragged",
        lambda *a, **k: (inp["topk_indices"], inp["topk_indptr"]),
    )

    try:
        _install_mock_aiter_op(monkeypatch, fake_opus)
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "1")
        _enable_mock_gfx950(monkeypatch, on_gfx950=True, aiter_on=True)

        # 1. Prefill (BF16 out) -> routes to OPUS + standalone inverse RoPE.
        attn._forward_prefill_aiter(
            q=inp["q"],
            positions=positions,
            compressed_k_cache=inp["compressed_k_cache"],
            swa_k_cache=inp["swa_k_cache"],
            output=inp["out"],
            attn_metadata=SimpleNamespace(),
            swa_metadata=swa_md,
            mxfp8_out=None,
        )
        assert len(opus_calls) == 1
        assert len(triton_calls) == 0
        assert len(inv_rope_bf16_calls) == 1

        # 2. Prefill (MXFP8 out) -> routes to OPUS + rocm_inverse_rope_mxfp8_rows.
        mxfp8_data = torch.empty((4, 64 * 512), dtype=torch.uint8)
        mxfp8_scale = torch.empty((4, 64 * 512 // 32), dtype=torch.uint8)
        attn._forward_prefill_aiter(
            q=inp["q"],
            positions=positions,
            compressed_k_cache=inp["compressed_k_cache"],
            swa_k_cache=inp["swa_k_cache"],
            output=None,
            attn_metadata=SimpleNamespace(),
            swa_metadata=swa_md,
            mxfp8_out=(mxfp8_data, mxfp8_scale),
        )
        assert len(opus_calls) == 2
        assert len(triton_calls) == 0
        assert len(inv_rope_mxfp8_calls) == 1

        # 3. Decode MUST stay on AITER Triton even when OPUS prefill is enabled.
        attn._forward_decode(
            q=inp["q"][:1],
            positions=positions[:1],
            kv_cache=None,
            swa_metadata=swa_md,
            attn_metadata=None,
            swa_only=True,
            output=inp["out"][:1],
        )
        assert len(opus_calls) == 2
        assert len(triton_calls) == 1

        # 4. Kill-switch OFF -> prefill falls back to AITER Triton.
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "0")
        rocm_aiter_ops.refresh_env_variables()
        attn._forward_prefill_aiter(
            q=inp["q"],
            positions=positions,
            compressed_k_cache=inp["compressed_k_cache"],
            swa_k_cache=inp["swa_k_cache"],
            output=inp["out"],
            attn_metadata=SimpleNamespace(),
            swa_metadata=swa_md,
            mxfp8_out=None,
        )
        assert len(opus_calls) == 2
        assert len(triton_calls) == 2
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


def _make_v41_stub(torch, dsv41_rocm, inp, cos_sin, *, use_aiter_sparse_mla: bool):
    attn = dsv41_rocm.DeepseekV41ROCMAiterMLAAttention.__new__(
        dsv41_rocm.DeepseekV41ROCMAiterMLAAttention
    )
    torch.nn.Module.__init__(attn)
    attn.scale = 512**-0.5
    attn.n_local_heads = 64
    attn.head_dim = 512
    attn.nope_head_dim = 448
    attn.rope_head_dim = 64
    attn.window_size = 128
    attn.compress_ratio = 2
    attn.max_model_len = 1024
    attn.max_num_batched_tokens = 16
    attn.PREFILL_CHUNK_SIZE = 1
    attn.attn_sink = inp["attn_sink"]
    attn.kv_cache_dtype = "fp8_ds_mla"
    attn._plain_fp8_kv = False
    attn._has_foreign_kv_writer = False
    attn._use_aiter_sparse_mla = use_aiter_sparse_mla
    attn.akr = None
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=cos_sin)
    attn.swa_cache_layer = SimpleNamespace(kv_cache=inp["swa_k_cache"])
    attn.topk_indices_buffer = torch.zeros((5, 8), dtype=torch.int32)
    return attn


def _make_top_level_swa_metadata(torch, inp):
    return SimpleNamespace(
        num_prefill_tokens=4,
        num_decodes=1,
        num_decode_tokens=1,
        block_size=128,
        prefill_seq_lens=torch.tensor([4], dtype=torch.int32),
        prefill_seq_lens_cpu=torch.tensor([4], dtype=torch.int32),
        prefill_gather_lens=torch.tensor([4], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 5], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 5], dtype=torch.int32),
        block_table=torch.zeros((2, 2), dtype=torch.int32),
        prefill_left_visible=None,
        prefill_right_visible=None,
        prefill_swa_ragged_indices=inp["swa_indices"],
        prefill_swa_ragged_indptr=inp["swa_indptr"],
        decode_swa_indices=torch.zeros((1, 1), dtype=torch.int32),
        decode_swa_lens=torch.ones((1,), dtype=torch.int32),
        decode_swa_ragged_indices=inp["swa_indices"][:1],
        decode_swa_ragged_indptr=inp["swa_indptr"][:2],
        get_prefill_chunk_plan=lambda **k: [(0, 1, 2, 16)],
    )


@pytest.mark.parametrize("flag_mode", ["1flag", "2flag"])
def test_deepseek_v41_forward_prefill_top_level_dispatch(
    monkeypatch, flag_mode: str
) -> None:
    """Top-level _forward_prefill dispatch in 1-flag, 2-flag, and kill-switch modes.

    Verifies that both 1-flag (VLLM_ROCM_USE_AITER=1 only) and 2-flag
    (+ VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1) route fp8_ds_mla prefill to
    pa_sparse_prefill_fp8_opus_vllm_paged without invoking BF16 gather, that
    kill-switch=0 restores each mode's previous fallback (gather vs Triton),
    and that decode remains untouched.
    """
    torch, _ = _require_vllm_and_torch()
    import vllm.models.deepseek_v41.amd.rocm as dsv41_rocm
    from vllm._aiter_ops import rocm_aiter_ops

    two_flag = flag_mode == "2flag"
    counts = {
        "opus": 0,
        "triton": 0,
        "gather": 0,
        "combine": 0,
        "sparse_prefill": 0,
        "sparse_decode": 0,
        "inv_rope_bf16": 0,
        "inv_rope_mxfp8": 0,
    }

    def fake_opus(*args, **kwargs):
        counts["opus"] += 1
        out = kwargs.get("out")
        return out if out is not None else torch.empty_like(args[0])

    def fake_triton(*args, **kwargs):
        counts["triton"] += 1

    def fake_gather(*args, **kwargs):
        counts["gather"] += 1

    def fake_combine(*args, **kwargs):
        counts["combine"] += 1
        return (
            torch.zeros((4, 8), dtype=torch.int32),
            torch.ones((4,), dtype=torch.int32),
        )

    def fake_sparse_prefill(*args, **kwargs):
        counts["sparse_prefill"] += 1

    def fake_sparse_decode(*args, **kwargs):
        counts["sparse_decode"] += 1
        return 1

    def fake_inv_rope_bf16(*args, **kwargs):
        counts["inv_rope_bf16"] += 1

    def fake_inv_rope_mxfp8(*args, **kwargs):
        counts["inv_rope_mxfp8"] += 1

    class _FakeWorkspace:
        def get_simultaneous(self, *shapes):
            return [torch.empty(shape, dtype=dtype) for shape, dtype in shapes]

    monkeypatch.setattr(rocm_aiter_ops, "triton_sparse_mla_fwd", fake_triton)
    monkeypatch.setattr(dsv41_rocm, "dequantize_and_gather_k_cache", fake_gather)
    monkeypatch.setattr(dsv41_rocm, "combine_topk_swa_indices", fake_combine)
    monkeypatch.setattr(dsv41_rocm, "rocm_sparse_attn_prefill", fake_sparse_prefill)
    monkeypatch.setattr(dsv41_rocm, "rocm_sparse_attn_decode", fake_sparse_decode)
    monkeypatch.setattr(dsv41_rocm, "rocm_inverse_rope_rows_", fake_inv_rope_bf16)
    monkeypatch.setattr(dsv41_rocm, "rocm_inverse_rope_mxfp8_rows", fake_inv_rope_mxfp8)
    monkeypatch.setattr(
        dsv41_rocm, "current_workspace_manager", lambda: _FakeWorkspace()
    )

    inp = _make_aligned_inputs(torch, num_tokens=4, num_heads=64)
    positions = torch.arange(4, dtype=torch.int64)
    cos_sin = torch.zeros((16, 64), dtype=torch.float32)
    attn = _make_v41_stub(
        torch, dsv41_rocm, inp, cos_sin, use_aiter_sparse_mla=two_flag
    )
    swa_md = _make_top_level_swa_metadata(torch, inp)
    attn_md = SimpleNamespace(
        block_table=torch.zeros((2, 2), dtype=torch.int32), block_size=128
    )
    monkeypatch.setattr(
        attn,
        "_prefill_topk_ragged",
        lambda *a, **k: (inp["topk_indices"], inp["topk_indptr"]),
    )

    try:
        _install_mock_aiter_op(monkeypatch, fake_opus)
        monkeypatch.setenv(
            "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", "1" if two_flag else "0"
        )
        monkeypatch.delenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", raising=False)
        _enable_mock_gfx950(monkeypatch, on_gfx950=True, aiter_on=True)

        # Default ON -> OPUS direct-paged prefill, zero BF16 gather.
        attn._forward_prefill(
            q=inp["q"],
            positions=positions,
            compressed_k_cache=inp["compressed_k_cache"],
            swa_k_cache=inp["swa_k_cache"],
            output=inp["out"],
            attn_metadata=attn_md,
            swa_metadata=swa_md,
            mxfp8_out=None,
        )
        assert counts["opus"] == 1
        assert counts["gather"] == 0
        assert counts["combine"] == 0
        assert counts["sparse_prefill"] == 0
        assert counts["triton"] == 0
        # 2-flag rotates BF16 in _forward_prefill_aiter; 1-flag leaves it for forward_mqa.
        assert counts["inv_rope_bf16"] == (1 if two_flag else 0)

        # MXFP8 output in both modes rotates+quantizes once via rocm_inverse_rope_mxfp8_rows.
        mxfp8_data = torch.empty((4, 64 * 512), dtype=torch.uint8)
        mxfp8_scale = torch.empty((4, 64 * 512 // 32), dtype=torch.uint8)
        attn._forward_prefill(
            q=inp["q"],
            positions=positions,
            compressed_k_cache=inp["compressed_k_cache"],
            swa_k_cache=inp["swa_k_cache"],
            output=None,
            attn_metadata=attn_md,
            swa_metadata=swa_md,
            mxfp8_out=(mxfp8_data, mxfp8_scale),
        )
        assert counts["opus"] == 2
        assert counts["gather"] == 0
        assert counts["inv_rope_mxfp8"] == 1

        # Decode stays untouched in both modes.
        attn._forward_decode(
            q=inp["q"][:1],
            positions=positions[:1],
            kv_cache=None,
            swa_metadata=swa_md,
            attn_metadata=None,
            swa_only=True,
            output=inp["out"][:1],
        )
        assert counts["opus"] == 2
        assert counts["triton"] == (1 if two_flag else 0)
        assert counts["sparse_decode"] == (0 if two_flag else 1)

        # Kill-switch OFF -> falls back to each mode's previous prefill path.
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "0")
        rocm_aiter_ops.refresh_env_variables()
        attn._forward_prefill(
            q=inp["q"],
            positions=positions,
            compressed_k_cache=inp["compressed_k_cache"],
            swa_k_cache=inp["swa_k_cache"],
            output=inp["out"],
            attn_metadata=attn_md,
            swa_metadata=swa_md,
            mxfp8_out=None,
        )
        assert counts["opus"] == 2
        if two_flag:
            assert counts["triton"] == 2
            assert counts["gather"] == 0
            assert counts["sparse_prefill"] == 0
        else:
            assert counts["triton"] == 0
            assert counts["gather"] == 2  # compressed + SWA
            assert counts["combine"] == 1
            assert counts["sparse_prefill"] == 1
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize("flag_mode", ["1flag", "2flag"])
def test_deepseek_v41_warmup_workspace_reservation(
    monkeypatch, flag_mode: str
) -> None:
    """forward_mqa dummy warmup skips BF16 gather workspace when OPUS is effective."""
    torch, _ = _require_vllm_and_torch()
    import vllm.models.deepseek_v41.amd.rocm as dsv41_rocm
    from vllm._aiter_ops import rocm_aiter_ops

    two_flag = flag_mode == "2flag"
    reserve_calls: list[tuple] = []

    class _RecordingWorkspace:
        def get_simultaneous(self, *shapes):
            reserve_calls.append(shapes)
            return [torch.empty(shape, dtype=dtype) for shape, dtype in shapes]

    monkeypatch.setattr(
        dsv41_rocm,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=None),
    )
    monkeypatch.setattr(
        dsv41_rocm, "current_workspace_manager", lambda: _RecordingWorkspace()
    )

    inp = _make_aligned_inputs(torch, num_tokens=4, num_heads=64)
    positions = torch.arange(4, dtype=torch.int64)
    cos_sin = torch.zeros((16, 64), dtype=torch.float32)
    attn = _make_v41_stub(
        torch, dsv41_rocm, inp, cos_sin, use_aiter_sparse_mla=two_flag
    )
    attn.swa_cache_layer = SimpleNamespace(
        kv_cache=torch.tensor([]), block_size=128
    )
    fake_op = lambda *a, **k: None  # noqa: E731

    try:
        _install_mock_aiter_op(monkeypatch, fake_op)
        monkeypatch.setenv(
            "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", "1" if two_flag else "0"
        )
        monkeypatch.delenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", raising=False)
        _enable_mock_gfx950(monkeypatch, on_gfx950=True, aiter_on=True)

        # 1. OPUS enabled + supported config -> no BF16 gather reservation in either mode.
        out = torch.ones_like(inp["q"])
        attn.forward_mqa(inp["q"], None, positions, out)
        assert len(reserve_calls) == 0
        assert torch.count_nonzero(out) == 0

        # 2. Kill-switch=0 -> 1-flag reserves gather workspace; 2-flag stays unchanged (0).
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "0")
        rocm_aiter_ops.refresh_env_variables()
        attn.forward_mqa(inp["q"], None, positions, torch.ones_like(inp["q"]))
        assert len(reserve_calls) == (0 if two_flag else 1)

        # 3. Re-enable OPUS, but unsupported block_size=48 -> 1-flag reserves gather workspace.
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "1")
        rocm_aiter_ops.refresh_env_variables()
        attn.swa_cache_layer = SimpleNamespace(
            kv_cache=torch.tensor([]), block_size=48
        )
        attn.forward_mqa(inp["q"], None, positions, torch.ones_like(inp["q"]))
        assert len(reserve_calls) == (0 if two_flag else 2)

        # 4. Unsupported Q dtype (fp16) -> 1-flag reserves gather workspace.
        attn.swa_cache_layer = SimpleNamespace(
            kv_cache=torch.tensor([]), block_size=128
        )
        q_fp16 = inp["q"].half()
        attn.forward_mqa(q_fp16, None, positions, torch.ones_like(q_fp16))
        assert len(reserve_calls) == (0 if two_flag else 3)

        # 5. Missing op (older AITER) -> 1-flag reserves gather workspace.
        _install_mock_aiter_op(monkeypatch, None)
        attn.forward_mqa(inp["q"], None, positions, torch.ones_like(inp["q"]))
        assert len(reserve_calls) == (0 if two_flag else 4)
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


def _fused_capable_op(torch, calls):
    """A mock of the AITER op that advertises the fused ``out_mxfp8`` epilogue."""

    def op(
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        out=None,
        num_kv_splits=None,
        out_mxfp8=None,
        positions=None,
        cos_sin_cache=None,
    ):
        calls.append(
            dict(
                out=out,
                num_kv_splits=num_kv_splits,
                out_mxfp8=out_mxfp8,
                positions=positions,
                cos_sin_cache=cos_sin_cache,
            )
        )
        if out_mxfp8 is not None:
            return out_mxfp8[0]
        return out if out is not None else torch.empty_like(q)

    return op


def _mxfp8_pair(torch, num_tokens, num_heads):
    data = torch.empty((num_tokens, num_heads * 512), dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    scale = torch.empty((num_tokens, num_heads * 16), dtype=torch.uint8)
    return data, scale


@pytest.mark.parametrize("num_heads", [32, 64])
def test_opus_fp8_prefill_fused_mxfp8_dispatch(monkeypatch, num_heads: int) -> None:
    """An explicit MXFP8 pair goes to the op with no bf16 out; the result is (True, None)."""
    torch, _ = _require_vllm_and_torch()
    from vllm._aiter_ops import rocm_aiter_ops

    calls: list[dict] = []
    try:
        _install_mock_aiter_op(monkeypatch, _fused_capable_op(torch, calls))
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "1")
        _enable_mock_gfx950(monkeypatch, on_gfx950=True, aiter_on=True)
        inp = _make_aligned_inputs(torch, num_tokens=4, num_heads=num_heads)
        pair = _mxfp8_pair(torch, 4, num_heads)
        positions = torch.arange(4, dtype=torch.int64)
        cos_sin = torch.zeros((16, 64), dtype=torch.float32)
        handled, result = rocm_aiter_ops.opus_fp8_sparse_mla_prefill_fwd(
            q=inp["q"],
            swa_k_cache=inp["swa_k_cache"],
            swa_indptr=inp["swa_indptr"],
            swa_indices=inp["swa_indices"],
            sm_scale=0.1,
            attn_sink=inp["attn_sink"],
            compressed_k_cache=inp["compressed_k_cache"],
            topk_indptr=inp["topk_indptr"],
            topk_indices=inp["topk_indices"],
            out_mxfp8=pair,
            positions=positions,
            cos_sin_cache=cos_sin,
            rope_head_dim=64,
        )
        assert handled is True and result is None
        assert len(calls) == 1
        assert calls[0]["out"] is None
        assert calls[0]["out_mxfp8"] is pair
        assert calls[0]["positions"] is positions
        assert calls[0]["cos_sin_cache"] is cos_sin
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


def test_opus_fp8_prefill_fused_mxfp8_falls_back_to_bf16(monkeypatch) -> None:
    """Old AITER, unfit arguments, or a rejected fused call keep the bf16 output + separate epilogue."""
    torch, _ = _require_vllm_and_torch()
    from vllm._aiter_ops import rocm_aiter_ops

    num_heads = 64
    positions = torch.arange(4, dtype=torch.int64)
    cos_sin = torch.zeros((16, 64), dtype=torch.float32)

    def run(inp, **overrides):
        kw = dict(
            q=inp["q"],
            swa_k_cache=inp["swa_k_cache"],
            swa_indptr=inp["swa_indptr"],
            swa_indices=inp["swa_indices"],
            sm_scale=0.1,
            attn_sink=inp["attn_sink"],
            compressed_k_cache=inp["compressed_k_cache"],
            topk_indptr=inp["topk_indptr"],
            topk_indices=inp["topk_indices"],
            out_mxfp8=_mxfp8_pair(torch, 4, num_heads),
            positions=positions,
            cos_sin_cache=cos_sin,
        )
        kw.update(overrides)
        return rocm_aiter_ops.opus_fp8_sparse_mla_prefill_fwd(**kw)

    try:
        _enable_mock_gfx950(monkeypatch, on_gfx950=True, aiter_on=True)
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "1")
        inp = _make_aligned_inputs(torch, num_tokens=4, num_heads=num_heads)

        # 1. An AITER without out_mxfp8 (varargs mock): bf16 kernel, caller applies the epilogue.
        legacy: list[tuple] = []

        def legacy_op(*args, **kwargs):
            legacy.append((args, kwargs))
            return torch.empty_like(args[0])

        _install_mock_aiter_op(monkeypatch, legacy_op)
        handled, result = run(inp)
        assert handled is True and result is not None
        assert len(legacy) == 1 and "out_mxfp8" not in legacy[0][1]

        # 2. Unfit arguments (non-fp32 cos_sin_cache) with a fused-capable op: bf16 kernel only.
        calls: list[dict] = []
        _install_mock_aiter_op(monkeypatch, _fused_capable_op(torch, calls))
        handled, result = run(inp, cos_sin_cache=cos_sin.to(torch.bfloat16))
        assert handled is True and result is not None
        assert len(calls) == 1 and calls[0]["out_mxfp8"] is None

        # 3. Unaligned / wrongly typed MXFP8 pair and missing rotary inputs.
        calls.clear()
        data, scale = _mxfp8_pair(torch, 4, num_heads)
        handled, result = run(inp, out_mxfp8=(data.view(torch.uint8), scale))
        assert handled is True and result is not None and calls[-1]["out_mxfp8"] is None
        handled, result = run(inp, positions=None, cos_sin_cache=None)
        assert handled is True and result is not None and calls[-1]["out_mxfp8"] is None

        # 4. The fused call raising ValueError falls back to the bf16 kernel (second call).
        rejected: list[dict] = []

        def rejecting_op(q, *rest, out=None, num_kv_splits=None, out_mxfp8=None, **kw):
            rejected.append(dict(out_mxfp8=out_mxfp8))
            if out_mxfp8 is not None:
                raise ValueError("simulated fused rejection")
            return torch.empty_like(q)

        _install_mock_aiter_op(monkeypatch, rejecting_op)
        handled, result = run(inp)
        assert handled is True and result is not None
        assert [c["out_mxfp8"] is not None for c in rejected] == [True, False]
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize("flag_mode", ["1flag", "2flag"])
def test_deepseek_v41_fused_mxfp8_skips_separate_epilogue(
    monkeypatch, flag_mode: str
) -> None:
    """With a fused-capable AITER both flag modes pass the MXFP8 pair + rotary inputs and never run the standalone epilogue."""
    torch, _ = _require_vllm_and_torch()
    import vllm.models.deepseek_v41.amd.rocm as dsv41_rocm
    from vllm._aiter_ops import rocm_aiter_ops

    calls: list[dict] = []
    inv_rope_mxfp8_calls: list[tuple] = []
    inv_rope_bf16_calls: list[tuple] = []
    monkeypatch.setattr(
        dsv41_rocm,
        "rocm_inverse_rope_mxfp8_rows",
        lambda *a, **k: inv_rope_mxfp8_calls.append((a, k)),
    )
    monkeypatch.setattr(
        dsv41_rocm,
        "rocm_inverse_rope_rows_",
        lambda *a, **k: inv_rope_bf16_calls.append((a, k)),
    )

    inp = _make_aligned_inputs(torch, num_tokens=4, num_heads=64)
    positions = torch.arange(4, dtype=torch.int64)
    cos_sin = torch.zeros((16, 64), dtype=torch.float32)

    attn = dsv41_rocm.DeepseekV41ROCMAiterMLAAttention.__new__(
        dsv41_rocm.DeepseekV41ROCMAiterMLAAttention
    )
    torch.nn.Module.__init__(attn)
    attn.scale = 512**-0.5
    attn.n_local_heads = 64
    attn.head_dim = 512
    attn.rope_head_dim = 64
    attn.attn_sink = inp["attn_sink"]
    attn.kv_cache_dtype = "fp8_ds_mla"
    attn._plain_fp8_kv = False
    attn._use_aiter_sparse_mla = flag_mode == "2flag"
    attn.akr = None
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=cos_sin)
    attn.swa_cache_layer = SimpleNamespace(kv_cache=inp["swa_k_cache"])
    attn.compress_ratio = 0

    swa_md = SimpleNamespace(
        num_prefill_tokens=4,
        num_decodes=0,
        num_decode_tokens=0,
        prefill_swa_ragged_indices=inp["swa_indices"],
        prefill_swa_ragged_indptr=inp["swa_indptr"],
    )
    monkeypatch.setattr(
        attn,
        "_prefill_topk_ragged",
        lambda *a, **k: (inp["topk_indices"], inp["topk_indptr"]),
    )

    try:
        _install_mock_aiter_op(monkeypatch, _fused_capable_op(torch, calls))
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_OPUS_FP8_PREFILL", "1")
        _enable_mock_gfx950(monkeypatch, on_gfx950=True, aiter_on=True)
        pair = _mxfp8_pair(torch, 4, 64)
        assert attn._try_forward_prefill_opus_fp8(
            q=inp["q"],
            positions=positions,
            compressed_k_cache=inp["compressed_k_cache"],
            topk_indices=inp["topk_indices"],
            topk_indptr=inp["topk_indptr"],
            swa_k_cache=inp["swa_k_cache"],
            swa_indices=inp["swa_indices"],
            swa_indptr=inp["swa_indptr"],
            output=None,
            mxfp8_out=pair,
            rotate_bf16_output=flag_mode == "2flag",
        )
        assert len(calls) == 1
        assert calls[0]["out"] is None and calls[0]["out_mxfp8"] is pair
        assert calls[0]["positions"] is positions
        assert calls[0]["cos_sin_cache"] is cos_sin
        assert inv_rope_mxfp8_calls == [] and inv_rope_bf16_calls == []

        # The BF16 default is untouched: bf16 kernel out, no MXFP8 kwargs, rotation per mode.
        assert attn._try_forward_prefill_opus_fp8(
            q=inp["q"],
            positions=positions,
            compressed_k_cache=inp["compressed_k_cache"],
            topk_indices=inp["topk_indices"],
            topk_indptr=inp["topk_indptr"],
            swa_k_cache=inp["swa_k_cache"],
            swa_indices=inp["swa_indices"],
            swa_indptr=inp["swa_indptr"],
            output=inp["out"],
            mxfp8_out=None,
            rotate_bf16_output=flag_mode == "2flag",
        )
        assert len(calls) == 2
        assert calls[1]["out"] is inp["out"] and calls[1]["out_mxfp8"] is None
        assert len(inv_rope_bf16_calls) == (1 if flag_mode == "2flag" else 0)
        assert inv_rope_mxfp8_calls == []
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()
