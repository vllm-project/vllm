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


@pytest.mark.parametrize("fa_version", [2, 3, 4])
@pytest.mark.parametrize(
    ("num_blocks_per_seq", "page_size", "max_seqlen_k"),
    [
        (2, 16, 128),  # issue #70762 repro dimensions
        (2, 16, 33),  # off-by-one past addressable capacity
        (0, 16, 1),  # empty block_table with non-zero max_seqlen_k
    ],
)
def test_paged_kv_rejects_short_block_table(
    flash_attn_interface,
    monkeypatch,
    fa_version: int,
    num_blocks_per_seq: int,
    page_size: int,
    max_seqlen_k: int,
):
    """Reject paged calls whose block_table cannot address max_seqlen_k."""
    q = torch.empty(1, 2, 128, dtype=torch.bfloat16, device="cpu")
    kv = torch.empty(4, page_size, 2, 128, dtype=torch.bfloat16, device="cpu")
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device="cpu")
    seqused_k = torch.empty(1, dtype=torch.int32, device="meta")
    block_table = torch.zeros(1, num_blocks_per_seq, dtype=torch.int32, device="cpu")

    fwd = Mock(side_effect=AssertionError("kernel must not be invoked"))
    if fa_version == 4:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
        cute_interface = ModuleType("vllm.vllm_flash_attn.cute.interface")
        monkeypatch.setattr(cute_interface, "_flash_attn_fwd", fwd, raising=False)
        monkeypatch.setitem(sys.modules, cute_interface.__name__, cute_interface)

    with pytest.raises(ValueError, match="block_table"):
        flash_attn_interface.flash_attn_varlen_func(
            q,
            kv,
            kv,
            max_seqlen_q=1,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_k=max_seqlen_k,
            seqused_k=seqused_k,
            block_table=block_table,
            fa_version=fa_version,
        )
    fwd.assert_not_called()


@pytest.mark.parametrize(
    ("num_blocks_per_seq", "page_size", "max_seqlen_k"),
    [
        (2, 16, 32),  # exact addressable capacity
        (2, 16, 17),  # strictly within capacity
        (0, 16, 0),  # zero-length KV with empty block_table
        (2, 16, None),  # FA4 call without host max_seqlen_k
    ],
)
def test_paged_kv_accepts_block_table_within_capacity(
    flash_attn_interface,
    monkeypatch,
    num_blocks_per_seq: int,
    page_size: int,
    max_seqlen_k: int | None,
):
    """Valid paged calls pass validation without reading device seqused_k."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    q = torch.empty(1, 2, 128, dtype=torch.bfloat16, device="cpu")
    kv = torch.empty(4, page_size, 2, 128, dtype=torch.bfloat16, device="cpu")
    out = torch.empty_like(q)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device="cpu")
    # Meta tensor ensures validation never inspects seqused_k values (no D2H sync).
    seqused_k = torch.empty(1, dtype=torch.int32, device="meta")
    block_table = torch.zeros(1, num_blocks_per_seq, dtype=torch.int32, device="cpu")

    fwd = Mock(return_value=(out, None, None, None, None))
    cute_interface = ModuleType("vllm.vllm_flash_attn.cute.interface")
    monkeypatch.setattr(cute_interface, "_flash_attn_fwd", fwd, raising=False)
    monkeypatch.setitem(sys.modules, cute_interface.__name__, cute_interface)

    flash_attn_interface.flash_attn_varlen_func(
        q,
        kv,
        kv,
        max_seqlen_q=1,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=seqused_k,
        block_table=block_table,
        fa_version=4,
    )
    fwd.assert_called_once()
