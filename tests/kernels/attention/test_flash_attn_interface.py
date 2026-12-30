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


@pytest.mark.parametrize("paged", [True, False])
def test_fa2_gqa_decode_allows_explicit_num_splits(
    flash_attn_interface, monkeypatch, paged
):
    """FA2 forwards num_splits > 1 on 1-token GQA decode (paged and non-paged)."""
    q = torch.empty(2, 16, 128, dtype=torch.bfloat16, device="cpu")
    kv = (
        torch.empty(4, 16, 2, 128, dtype=torch.bfloat16, device="cpu")
        if paged
        else torch.empty(8, 2, 128, dtype=torch.bfloat16, device="cpu")
    )
    out = torch.empty_like(q)
    cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32, device="cpu")
    seqused_k = torch.tensor([4, 4], dtype=torch.int32, device="cpu")
    block_table = (
        torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device="cpu")
        if paged
        else None
    )
    varlen_fwd = Mock(return_value=(out, None))
    fake_fa2_c = ModuleType("_vllm_fa2_C")
    fake_fa2_c.varlen_fwd = varlen_fwd  # type: ignore[attr-defined]
    monkeypatch.setattr(torch.ops, "_vllm_fa2_C", fake_fa2_c, raising=False)

    flash_attn_interface.flash_attn_varlen_func(
        q,
        kv,
        kv,
        max_seqlen_q=1,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=16384,
        seqused_k=seqused_k,
        block_table=block_table,
        causal=True,
        num_splits=8,
        fa_version=2,
    )

    varlen_fwd.assert_called_once()
    assert varlen_fwd.call_args.args[-2] == 8


@pytest.mark.parametrize(
    "kwargs,num_heads_q,head_dim",
    [
        ({"max_seqlen_q": 2}, 16, 128),
        ({}, 2, 128),  # MHA (num_heads_q == num_heads_k)
        ({"window_size": [128, 0]}, 16, 128),
        ({"dropout_p": 0.1}, 16, 128),
        ({}, 16, 60),  # head_dim not divisible by 8
        ({"alibi_slopes": torch.zeros(16, dtype=torch.float32)}, 16, 128),
    ],
)
def test_fa2_num_splits_gt1_rejected_outside_gqa_decode(
    flash_attn_interface, kwargs, num_heads_q, head_dim
):
    """FA2 rejects num_splits > 1 whenever C++ seqlenq_ngroups_swapped is false."""
    q = torch.empty(2, num_heads_q, head_dim, dtype=torch.bfloat16, device="cpu")
    kv = torch.empty(4, 16, 2, head_dim, dtype=torch.bfloat16, device="cpu")
    cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32, device="cpu")
    seqused_k = torch.tensor([4, 4], dtype=torch.int32, device="cpu")
    block_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device="cpu")
    call_kwargs = dict(
        max_seqlen_q=1,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=16384,
        seqused_k=seqused_k,
        block_table=block_table,
        causal=True,
        num_splits=8,
        fa_version=2,
    )
    call_kwargs.update(kwargs)

    with pytest.raises(NotImplementedError, match="num_splits > 1"):
        flash_attn_interface.flash_attn_varlen_func(q, kv, kv, **call_kwargs)
