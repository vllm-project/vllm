# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for compressed-KV workspace retention in DeepSeek-V4.1 ROCm prefill."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip(
        "DeepSeek-V4.1 ROCm prefill retained-KV test requires ROCm.",
        allow_module_level=True,
    )

import vllm.models.deepseek_v41.amd.rocm as dsv41_rocm
import vllm.v1.worker.workspace as workspace


class _CountingWorkspaceManager(workspace.WorkspaceManager):
    def __init__(self) -> None:
        super().__init__(torch.device("cpu"))
        self.simultaneous_calls = 0
        self.retained_calls = 0

    def get_simultaneous(self, *shapes_and_dtypes):
        self.simultaneous_calls += 1
        return super().get_simultaneous(*shapes_and_dtypes)

    def get_retained(self, key, shape, dtype):
        self.retained_calls += 1
        return super().get_retained(key, shape, dtype)


def _setup_prefill(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_seqs: int = 1,
    presize: int = 0,
    on_gfx950: bool = False,
    gather_fn=None,
    prefill_fn=None,
):
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    if not torch.accelerator.is_available():
        monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    ws = _CountingWorkspaceManager()
    if presize:
        ws.get_simultaneous(((presize,), torch.uint8))
        ws.simultaneous_calls = 0

    monkeypatch.setattr(dsv41_rocm, "current_workspace_manager", lambda: ws)
    monkeypatch.setattr(
        dsv41_rocm.current_platform, "is_fp8_fnuz", lambda: not on_gfx950
    )
    monkeypatch.setattr(dsv41_rocm, "_ON_GFX950", on_gfx950)
    if gather_fn is not None:
        monkeypatch.setattr(dsv41_rocm, "dequantize_and_gather_k_cache", gather_fn)
    monkeypatch.setattr(
        dsv41_rocm,
        "combine_topk_swa_indices",
        lambda *_a, **_kw: (
            torch.zeros((4, 8), dtype=torch.int32),
            torch.full((4,), 8, dtype=torch.int32),
        ),
    )
    monkeypatch.setattr(
        dsv41_rocm,
        "rocm_sparse_attn_prefill",
        prefill_fn or (lambda *, output, **_kw: output.zero_()),
    )

    n_tok = 4 * num_seqs
    bt = torch.tensor([[i, 0, 0, 0] for i in range(num_seqs)], dtype=torch.int32)
    qsl = torch.arange(0, n_tok + 1, 4, dtype=torch.int32)
    swa_meta = SimpleNamespace(
        num_prefill_tokens=n_tok,
        num_decodes=0,
        num_decode_tokens=0,
        prefill_seq_lens=torch.full((num_seqs,), 16, dtype=torch.int32),
        prefill_gather_lens=torch.full((num_seqs,), 4, dtype=torch.int32),
        prefill_seq_lens_cpu=torch.full((num_seqs,), 16, dtype=torch.int32),
        query_start_loc_cpu=qsl,
        query_start_loc=qsl,
        block_table=bt,
        block_size=16,
        get_prefill_chunk_plan=lambda *, has_compressed, **_kw: (
            [(i, i + 1, 8, 16) for i in range(num_seqs)]
            if has_compressed
            else [(0, 1, 0, 8)]
        ),
    )
    attn_meta = SimpleNamespace(block_table=bt, block_size=16)
    topk = torch.zeros((n_tok, 8), dtype=torch.int32)
    q = torch.zeros((n_tok, 2, 16), dtype=torch.bfloat16)
    pos = torch.arange(n_tok)
    comp_cache = torch.zeros((4, 16), dtype=torch.uint8)
    out = torch.zeros((n_tok, 2, 12), dtype=torch.bfloat16)

    def run(
        *,
        compressed_cache_prefix: str | None = "model.layers.2.self_attn",
        always_gathers: bool = False,
        swa_val: int = 7,
        mxfp8_out=None,
    ) -> None:
        attn = object.__new__(dsv41_rocm.DeepseekV41ROCMAiterMLAAttention)
        attn._use_aiter_sparse_mla = False
        attn.topk_indices_buffer = topk
        attn.compress_ratio = 2 if compressed_cache_prefix is not None else 0
        attn.max_model_len, attn.window_size, attn.max_num_batched_tokens = 64, 8, 8
        attn.scale, attn.head_dim, attn.nope_head_dim, attn.rope_head_dim = (
            1.0,
            16,
            12,
            4,
        )
        attn.n_local_heads, attn.attn_sink = 2, None
        attn.rotary_emb = SimpleNamespace(cos_sin_cache=torch.zeros((8, 4)))
        attn.compressed_cache_prefix = compressed_cache_prefix
        attn.always_gathers_compressed_kv = always_gathers
        attn._forward_prefill(
            q=q,
            positions=pos,
            compressed_k_cache=None if compressed_cache_prefix is None else comp_cache,
            swa_k_cache=torch.full((4, 16), swa_val, dtype=torch.uint8),
            output=None if mxfp8_out is not None else out,
            attn_metadata=None if compressed_cache_prefix is None else attn_meta,
            swa_metadata=swa_meta,
            mxfp8_out=mxfp8_out,
        )

    return ws, run


def test_rocm_prefill_retains_compressed_kv_across_consumer_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gather_calls: list[tuple[str, int]] = []
    seen_kv: list[tuple[float, float]] = []

    def fake_gather(dst, cache, *, offset, **_kw):
        gather_calls.append(("compressed" if offset == 0 else "swa", offset))
        if offset == 0:
            dst[:, :8, :].fill_(3.0)
        else:
            dst[:, offset : offset + 4, :].fill_(float(cache[0, 0].item()))

    def fake_prefill(*, kv, output, **_kw):
        seen_kv.append((float(kv[0, 0, 0].item()), float(kv[8, 0, 0].item())))
        output.zero_()

    ws, run = _setup_prefill(
        monkeypatch, presize=4096, gather_fn=fake_gather, prefill_fn=fake_prefill
    )
    run(always_gathers=True, swa_val=7)
    # Small head scratch leaves the tail span intact; consumer skips compressed gather.
    ws.get_simultaneous(((1024,), torch.uint8))[0].zero_()
    run(always_gathers=False, swa_val=9)
    # Overlapping head scratch evicts the tail span; next consumer re-gathers.
    ws.get_simultaneous(((4096,), torch.uint8))[0].zero_()
    run(always_gathers=False, swa_val=11)

    assert gather_calls == [
        ("compressed", 0),
        ("swa", 8),
        ("swa", 8),
        ("compressed", 0),
        ("swa", 8),
    ]
    assert seen_kv == [(3.0, 7.0), (3.0, 9.0), (3.0, 11.0)]
    assert ws.simultaneous_calls == 2
    assert ws.retained_calls == 3


def test_rocm_prefill_multichunk_eviction_regathers_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compressed_gathers: list[int] = []
    seen_compressed: list[float] = []

    def fake_gather(dst, _cache, *, block_table, offset, **_kw):
        chunk_id = int(block_table[0, 0].item())
        if offset == 0:
            compressed_gathers.append(chunk_id)
            dst[:, :8, :].fill_(float(10 + chunk_id))
        else:
            dst[:, offset : offset + 4, :].fill_(7.0)

    def fake_prefill(*, kv, output, **_kw):
        seen_compressed.append(float(kv[0, 0, 0].item()))
        output.zero_()

    ws, run = _setup_prefill(
        monkeypatch,
        num_seqs=2,
        presize=4096,
        gather_fn=fake_gather,
        prefill_fn=fake_prefill,
    )
    run(always_gathers=True)
    run(always_gathers=False)

    assert compressed_gathers == [0, 1, 0, 1]
    assert seen_compressed == [10.0, 11.0, 10.0, 11.0]
    assert ws.simultaneous_calls == 0
    assert ws.retained_calls == 4


def test_rocm_prefill_swa_only_keeps_simultaneous_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gather_offsets: list[int] = []
    ws, run = _setup_prefill(
        monkeypatch,
        gather_fn=lambda *_a, offset, **_kw: gather_offsets.append(offset),
    )
    run(compressed_cache_prefix=None)
    assert ws.simultaneous_calls == 1
    assert ws.retained_calls == 0
    assert gather_offsets == [0]


def test_rocm_prefill_mxfp8_out_keeps_simultaneous_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gather_offsets: list[int] = []
    inv_rope_calls: list[int] = []
    monkeypatch.setattr(
        dsv41_rocm,
        "rocm_inverse_rope_mxfp8_rows",
        lambda *args: inv_rope_calls.append(len(args)),
    )
    ws, run = _setup_prefill(
        monkeypatch,
        on_gfx950=True,
        gather_fn=lambda *_a, offset, **_kw: gather_offsets.append(offset),
    )
    mxfp8_out = (
        torch.zeros((4, 2, 16), dtype=torch.uint8),
        torch.zeros((4, 2, 1), dtype=torch.uint8),
    )
    run(mxfp8_out=mxfp8_out)
    assert ws.simultaneous_calls == 1
    assert ws.retained_calls == 0
    assert gather_offsets == [0, 8]
    assert inv_rope_calls == [6]
