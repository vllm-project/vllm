# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm._aiter_ops import is_aiter_found_and_supported
from vllm.platforms import current_platform

if not current_platform.is_rocm() or not is_aiter_found_and_supported():
    pytest.skip(
        "ROCm AITER sparse indexer test requires ROCm with AITER.",
        allow_module_level=True,
    )

from vllm._aiter_ops import rocm_aiter_ops
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as sparse_mod


def test_rocm_fp8_mqa_logits_disables_clean_logits(monkeypatch):
    captured = {}
    expected = torch.empty((1, 1))

    def fake_fp8_mqa_logits(*args, clean_logits):
        captured["clean_logits"] = clean_logits
        return expected

    monkeypatch.setattr(sparse_mod, "_ON_GFX942", False)
    monkeypatch.setattr(sparse_mod, "get_cdna_version", lambda: 0)
    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: True)
    monkeypatch.setattr(
        sparse_mod,
        "mqa_logits_module",
        lambda: SimpleNamespace(fp8_mqa_logits=fake_fp8_mqa_logits),
    )

    q = torch.empty((1, 1, 1))
    k_fp8 = torch.empty((1, 1))
    scale = torch.empty((1,))
    weights = torch.empty((1, 1))
    cu_seqlen_ks = torch.zeros((1,), dtype=torch.int32)
    cu_seqlen_ke = torch.ones((1,), dtype=torch.int32)

    result = sparse_mod.rocm_fp8_mqa_logits(
        q,
        (k_fp8, scale),
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
    )

    assert result is expected
    assert captured["clean_logits"] is False


@pytest.mark.parametrize(
    ("cu_count", "num_queries", "heads_blocks", "expected_splits"),
    [
        (304, 6, 1, 8),
        (304, 72, 1, 8),
        (304, 96, 1, 6),
        (304, 144, 1, 4),
        (304, 192, 1, 3),
        (304, 384, 1, 2),
        (304, 1024, 1, 1),
        (304, 48, 3, 4),
        (228, 72, 1, 6),
        (228, 144, 1, 3),
    ],
)
def test_decode_gfx942_unpacked_num_splits(
    monkeypatch,
    cu_count: int,
    num_queries: int,
    heads_blocks: int,
    expected_splits: int,
):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as decode_mod

    monkeypatch.setattr(decode_mod, "_decode_cu_count", lambda: cu_count)
    assert (
        decode_mod._decode_gfx942_unpacked_num_splits(num_queries, heads_blocks)
        == expected_splits
    )


def test_gfx942_unpacked_decode_uses_block_k_16_and_tuned_splits(monkeypatch):
    """Unpacked (16-head) gfx942 decode uses block_k=16 and tuned splits,
    while preserving gfx942_packed (32-head) and gfx950 (block_k=32)."""
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as decode_mod

    seen: list[tuple[str, int, int, int]] = []

    class _FakeKernel:
        def __init__(self, tag: str):
            self.tag = tag

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                if self.tag != "reduce":
                    seen.append(
                        (self.tag, grid[1], kwargs["BLOCK_H"], kwargs["BLOCK_K"])
                    )

            return _launch

    monkeypatch.setattr(
        decode_mod, "_sparse_attn_decode_partial_kernel", _FakeKernel("partial")
    )
    monkeypatch.setattr(
        decode_mod,
        "_sparse_attn_decode_chunked_partial_kernel",
        _FakeKernel("chunked"),
    )
    monkeypatch.setattr(
        decode_mod, "_sparse_attn_decode_reduce_kernel", _FakeKernel("reduce")
    )
    monkeypatch.setattr(decode_mod, "_decode_cu_count", lambda: 304)

    def _run(on_942: bool, on_950: bool, num_heads: int, num_queries: int):
        seen.clear()
        device = torch.device("cuda")
        monkeypatch.setattr(decode_mod, "_ON_GFX942", on_942)
        monkeypatch.setattr(decode_mod, "_ON_GFX950", on_950)
        q = torch.zeros(
            (num_queries, num_heads, 512), dtype=torch.bfloat16, device=device
        )
        main_cache = torch.zeros((2, 16, 584), dtype=torch.uint8, device=device)
        main_indices = torch.zeros(
            (num_queries * 16,), dtype=torch.int32, device=device
        )
        main_indptr = (
            torch.arange(0, num_queries + 1, dtype=torch.int32, device=device) * 16
        )
        decode_mod._rocm_sparse_attn_decode_ragged_triton(
            q=q,
            main_cache=main_cache,
            main_indices=main_indices,
            main_indptr=main_indptr,
            scale=1.0,
            attn_sink=None,
            nope_head_dim=448,
            rope_head_dim=64,
        )
        assert len(seen) == 1
        return seen[0]

    # gfx942 unpacked 16-head: partial kernel, tuned splits (6 at 96 rows), bh=16, bk=16
    assert _run(True, False, 16, 96) == ("partial", 6, 16, 16)
    # gfx942 packed 32-head: stays on chunked kernel, bh=32, bk=16
    tag, _, bh, bk = _run(True, False, 32, 96)
    assert (tag, bh, bk) == ("chunked", 32, 16)
    # gfx950 16-head: stays on chunked kernel, bh=16, bk=32
    tag, _, bh, bk = _run(False, True, 16, 96)
    assert (tag, bh, bk) == ("chunked", 16, 32)
