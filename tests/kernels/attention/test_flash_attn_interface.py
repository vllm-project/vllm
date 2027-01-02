# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the FlashAttention wrapper's input layout contract."""

import importlib.util
import sys
from importlib.metadata import distribution
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def flash_attn_interface():
    # Load the wrapper without requiring the package's CUDA extensions.
    root = Path(__file__).resolve().parents[3]
    relative_path = Path("vllm/vllm_flash_attn/flash_attn_interface.py")
    path = root / relative_path
    if not path.is_file():
        # CI images move the source tree under src/ to test the installed wheel.
        path = root / "src" / relative_path
    if not path.is_file():
        # Native ROCm CI ships only the installed wheel and test workspace.
        path = Path(distribution("vllm").locate_file(relative_path))
    spec = importlib.util.spec_from_file_location("flash_attn_interface", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize("layout", ["scalar", "per_head", "none"])
@pytest.mark.parametrize(
    "dtype", [torch.float8_e4m3fn, torch.float8_e5m2, torch.bfloat16]
)
def test_fa4_descale_layout(
    flash_attn_interface, monkeypatch, batch_size, num_kv_heads, layout, dtype
):
    """FA4 receives unit-stride descales, including scalar-expanded (1, 1)."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    shape = (batch_size, num_kv_heads)
    descales: dict[str, torch.Tensor | None] = {}
    for i, name in enumerate(("q_descale", "k_descale", "v_descale")):
        if layout == "none":
            descales[name] = None
        else:
            scale = torch.tensor(i + 0.5, device="cpu")
            if layout == "per_head":
                scale = scale + torch.arange(num_kv_heads, device="cpu")
            descales[name] = scale.expand(shape)

    q = torch.empty(batch_size, 4, 128, dtype=dtype, device="cpu")
    kv = torch.empty(batch_size, num_kv_heads, 128, dtype=dtype, device="cpu")
    out = torch.empty_like(q, dtype=torch.bfloat16)
    fwd = Mock(return_value=(out, None, None, None, None))
    cute_interface = ModuleType("vllm.vllm_flash_attn.cute.interface")
    monkeypatch.setattr(cute_interface, "_flash_attn_fwd", fwd, raising=False)
    monkeypatch.setitem(sys.modules, cute_interface.__name__, cute_interface)
    cu_seqlens = torch.arange(batch_size + 1, dtype=torch.int32, device="cpu")

    flash_attn_interface.flash_attn_varlen_func(
        q,
        kv,
        kv,
        max_seqlen_q=1,
        cu_seqlens_q=cu_seqlens,
        max_seqlen_k=1,
        cu_seqlens_k=cu_seqlens,
        fa_version=4,
        **descales,
    )

    fwd.assert_called_once()
    for name, original in descales.items():
        actual = fwd.call_args.kwargs[name]
        if dtype == torch.bfloat16 or original is None:
            assert actual is None
        else:
            assert actual.stride(1) == 1
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
            if original.stride(1) == 1:
                assert actual is original


@pytest.mark.parametrize(
    (
        "batch_size",
        "num_heads",
        "num_kv_heads",
        "max_seqlen_q",
        "max_seqlen_k",
        "return_softmax_lse",
        "paged",
        "window_size",
        "use_alibi",
        "expected_window",
    ),
    [
        # Affected cases: non-paged FA2, B > 1, max_seqlen_q == 1, GQA/MQA,
        # return_softmax_lse=True, no window/alibi.
        (6, 8, 1, 1, 1, True, False, None, False, (-1, 1)),
        (6, 8, 2, 1, 129, True, False, (-1, -1), False, (-1, 129)),
        (2, 8, 1, 1, 0, True, False, None, False, (-1, 0)),
        # Unaffected cases must preserve window_size unchanged.
        (1, 8, 1, 1, 1, True, False, None, False, (-1, -1)),
        (6, 8, 8, 1, 1, True, False, None, False, (-1, -1)),
        (6, 8, 1, 2, 2, True, False, None, False, (-1, -1)),
        (6, 8, 1, 1, 1, False, False, None, False, (-1, -1)),
        (6, 8, 1, 1, 16, True, True, None, False, (-1, -1)),
        (6, 8, 1, 1, 16, True, False, (128, 0), False, (128, 0)),
        (6, 8, 1, 1, 16, True, False, None, True, (-1, -1)),
    ],
)
def test_fa2_nonpaged_gqa_lse_window_workaround(
    flash_attn_interface,
    monkeypatch,
    batch_size: int,
    num_heads: int,
    num_kv_heads: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    return_softmax_lse: bool,
    paged: bool,
    window_size: tuple[int, int] | None,
    use_alibi: bool,
    expected_window: tuple[int, int],
):
    """Non-paged FA2 GQA/MQA with B > 1, max_seqlen_q == 1, return_softmax_lse
    passes window_size_right = max_seqlen_k to skip seqlenq_ngroups_swapped."""
    total_q = batch_size * max_seqlen_q
    q = torch.empty(total_q, num_heads, 64, dtype=torch.bfloat16, device="cpu")
    if paged:
        k = torch.empty(batch_size, 16, num_kv_heads, 64, dtype=torch.bfloat16)
        v = torch.empty_like(k)
        block_table = torch.zeros(batch_size, 1, dtype=torch.int32)
        cu_seqlens_k = None
        seqused_k = torch.full((batch_size,), max_seqlen_k, dtype=torch.int32)
    else:
        total_k = max(batch_size * max_seqlen_k, 1)
        k = torch.empty(total_k, num_kv_heads, 64, dtype=torch.bfloat16)
        v = torch.empty_like(k)
        block_table = None
        cu_seqlens_k = torch.arange(batch_size + 1, dtype=torch.int32) * max_seqlen_k
        seqused_k = None
    cu_seqlens_q = torch.arange(batch_size + 1, dtype=torch.int32) * max_seqlen_q
    alibi_slopes = torch.ones(num_heads, dtype=torch.float32) if use_alibi else None

    lse = torch.empty(num_heads, total_q, dtype=torch.float32)
    varlen_fwd = Mock(return_value=(torch.empty_like(q), lse))
    fake_fa2_ops = ModuleType("_vllm_fa2_C")
    monkeypatch.setattr(fake_fa2_ops, "varlen_fwd", varlen_fwd, raising=False)
    monkeypatch.setattr(torch.ops, "_vllm_fa2_C", fake_fa2_ops, raising=False)

    flash_attn_interface.flash_attn_varlen_func(
        q,
        k,
        v,
        max_seqlen_q=max_seqlen_q,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=max_seqlen_k,
        cu_seqlens_k=cu_seqlens_k,
        seqused_k=seqused_k,
        block_table=block_table,
        causal=True,
        window_size=list(window_size) if window_size is not None else None,
        alibi_slopes=alibi_slopes,
        return_softmax_lse=return_softmax_lse,
        fa_version=2,
    )

    varlen_fwd.assert_called_once()
    args = varlen_fwd.call_args.args
    # Positional args 16 and 17 are window_size_left and window_size_right.
    assert (args[16], args[17]) == expected_window
