# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx90a paged MQA-logits for the sparse attention indexer.

gfx90a has no FP8 matrix instructions, so the decode logits kernel widens the
FP8 operands to fp16 with integer ops. The routing and the widening rule are
checked without a GPU; the kernel itself is compared against the eager torch
reference on any ROCm GPU, since it only needs an fp16 dot.
"""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Only used by ROCm"
)

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a ROCm GPU"
)


def test_e4m3fn_bytes_to_fp16_is_exact() -> None:
    """The kernel's bit widening yields `value / 256` for every finite byte
    (the kernel then multiplies by 256 in fp16, which is exact)."""
    raw = torch.arange(256, dtype=torch.int32)
    bits = ((raw & 0x80) << 8) | ((raw & 0x7F) << 7)
    # Reinterpret through int16 (two's complement) to reach the fp16 pattern.
    widened = (
        torch.where(bits >= 0x8000, bits - 0x10000, bits)
        .to(torch.int16)
        .view(torch.float16)
        .to(torch.float32)
    )
    expected = raw.to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
    finite = torch.isfinite(expected)
    # e4m3fn has two NaN encodings and no infinities.
    assert int((~finite).sum()) == 2
    torch.testing.assert_close(
        widened[finite] * 256.0, expected[finite], atol=0, rtol=0
    )
    assert torch.isfinite(widened).all()


@pytest.mark.parametrize(
    ("block_size", "compress_ratio", "cache_layout", "shuffled"),
    [
        (64, 1, None, True),
        (16, 2, None, True),
        (1, 1, None, False),
        (64, 4, None, False),
        (64, 1, "NORMAL", False),
    ],
)
def test_paged_mqa_logits_routes_to_gfx90a_kernel(
    monkeypatch, block_size, compress_ratio, cache_layout, shuffled
) -> None:
    """On gfx90a every cache layout takes the fp16-widening kernel."""
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mod

    calls: list[dict] = []
    sentinel = torch.empty(0)

    def fake_gfx90a(q, kv, w, ctx, bt, max_model_len, *, shuffled):
        calls.append({"max_model_len": max_model_len, "shuffled": shuffled})
        return sentinel

    def unexpected(*args, **kwargs):
        raise AssertionError("gfx90a must not reach the FP8 paths")

    monkeypatch.setattr(mod, "_ON_GFX90A", True)
    monkeypatch.setattr(mod, "rocm_fp8_paged_mqa_logits_gfx90a", fake_gfx90a)
    monkeypatch.setattr(mod, "rocm_fp8_paged_mqa_logits_triton", unexpected)
    monkeypatch.setattr(mod, "fp8_paged_mqa_logits_torch", unexpected)
    monkeypatch.setattr(mod, "paged_mqa_logits_module", unexpected)

    head_size = 32
    out = mod.rocm_fp8_paged_mqa_logits(
        torch.zeros(1, 1, 2, head_size, dtype=torch.uint8),
        torch.zeros(2, block_size, 1, head_size + 4, dtype=torch.uint8),
        torch.zeros(1, 2),
        torch.ones(1, dtype=torch.int32),
        torch.zeros(1, 2, dtype=torch.int32),
        torch.empty(0),
        128,
        compress_ratio=compress_ratio,
        cache_layout=cache_layout,
    )
    assert out is sentinel
    assert calls == [{"max_model_len": 128, "shuffled": shuffled}]


def test_sparse_attn_indexer_registers_on_gfx90a_without_aiter(monkeypatch) -> None:
    """gfx90a is below the AITER floor but still registers the indexer op."""
    import vllm._aiter_ops as aiter_ops_mod
    import vllm.platforms.rocm as rocm_platform

    registered: list[str] = []

    def fake_register(*, op_name, **kwargs):
        registered.append(op_name)

    monkeypatch.setattr(aiter_ops_mod, "_OPS_REGISTERED", False)
    monkeypatch.setattr(aiter_ops_mod, "is_aiter_found_and_supported", lambda: False)
    monkeypatch.setattr(
        aiter_ops_mod, "is_aiter_found_and_supported_on_rdna", lambda: False
    )
    monkeypatch.setattr(aiter_ops_mod, "direct_register_custom_op", fake_register)
    monkeypatch.setattr(rocm_platform, "on_gfx950", lambda: False)
    monkeypatch.setattr(rocm_platform, "on_gfx90a", lambda: True)

    aiter_ops_mod.rocm_aiter_ops.register_ops_once()
    assert registered == ["rocm_aiter_sparse_attn_indexer"]

    registered.clear()
    monkeypatch.setattr(aiter_ops_mod, "_OPS_REGISTERED", False)
    monkeypatch.setattr(rocm_platform, "on_gfx90a", lambda: False)
    aiter_ops_mod.rocm_aiter_ops.register_ops_once()
    assert registered == []


def _shuffle_indexer_k_values(values: torch.Tensor) -> torch.Tensor:
    """Flat rows `[num_blocks, block_size, dim]` -> 16x16 SHUFFLE tile order."""
    num_blocks, block_size, dim = values.shape
    tiles = values.reshape(num_blocks, block_size // 16, 16, dim // 16, 16)
    return tiles.transpose(-3, -2).reshape(num_blocks, block_size * dim)


@requires_gpu
@pytest.mark.parametrize("next_n", [1, 2])
@pytest.mark.parametrize(
    ("block_size", "shuffled"),
    [(1, False), (16, False), (16, True), (64, False), (64, True)],
)
@torch.inference_mode()
def test_fp8_paged_mqa_logits_gfx90a_matches_torch_ref(
    block_size: int, shuffled: bool, next_n: int
) -> None:
    """fp16-widening Triton decode logits vs the eager torch reference.

    Compare only valid key positions: the kernel skips the -inf pad that the
    torch ref writes past each row's context length.
    """
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mod
    from vllm.v1.worker.workspace import init_workspace_manager

    device = torch.device("cuda")
    init_workspace_manager(device)
    torch.manual_seed(0)

    # The kernel decodes e4m3fn bytes, the format gfx90a uses.
    fp8_dtype = torch.float8_e4m3fn
    batch_size = 3
    num_heads = 4
    head_size = 128
    max_model_len = 512
    seq_lens = [333, 64, 17]
    num_pages = [(seq_len + block_size - 1) // block_size for seq_len in seq_lens]
    num_blocks = sum(num_pages)

    q = torch.randn(
        batch_size, next_n, num_heads, head_size, device=device, dtype=torch.bfloat16
    ).to(fp8_dtype)
    weights = torch.rand(
        batch_size * next_n, num_heads, device=device, dtype=torch.float32
    )
    context_lens = torch.tensor(seq_lens, device=device, dtype=torch.int32)
    # Scatter the pages so logical and physical block order differ.
    physical = torch.randperm(num_blocks, device=device).to(torch.int32)
    block_tables = torch.zeros(
        (batch_size, max(num_pages)), device=device, dtype=torch.int32
    )
    page = 0
    for i, n_pages in enumerate(num_pages):
        block_tables[i, :n_pages] = physical[page : page + n_pages]
        page += n_pages

    values = torch.randn(
        num_blocks, block_size, head_size, device=device, dtype=torch.bfloat16
    ).to(fp8_dtype)
    scales = torch.rand(
        num_blocks, block_size, device=device, dtype=torch.float32
    ).clamp(min=1e-3)
    value_bytes = values.view(torch.uint8)
    if shuffled:
        value_bytes = _shuffle_indexer_k_values(value_bytes)
    kv_cache = torch.empty(
        num_blocks, block_size, 1, head_size + 4, device=device, dtype=torch.uint8
    )
    kv_flat = kv_cache.view(num_blocks, -1)
    scale_off = block_size * head_size
    kv_flat[:, :scale_off] = value_bytes.reshape(num_blocks, -1)
    kv_flat[:, scale_off:] = scales.contiguous().view(torch.uint8).view(num_blocks, -1)

    got = mod.rocm_fp8_paged_mqa_logits_gfx90a(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        max_model_len,
        shuffled=shuffled,
    ).clone()
    ref = mod.fp8_paged_mqa_logits_torch(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        max_model_len,
        shuffled=shuffled,
    )
    assert got.shape == (batch_size * next_n, max_model_len)
    for i, seq_len in enumerate(seq_lens):
        for n in range(next_n):
            row = i * next_n + n
            valid = seq_len - next_n + n + 1
            if valid <= 0:
                continue
            torch.testing.assert_close(
                got[row, :valid], ref[row, :valid], atol=1e-3, rtol=1e-4
            )
            # The indexer consumes these logits through top-k only.
            k = min(8, valid)
            assert set(got[row, :valid].topk(k).indices.tolist()) == set(
                ref[row, :valid].topk(k).indices.tolist()
            )


@requires_gpu
@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("block_size", [32, 64])
@torch.inference_mode()
def test_fp8_paged_mqa_logits_gfx90a_graph_replay(
    block_size: int, shuffled: bool
) -> None:
    """Capture the kernel once in a graph, then replay it with other inputs.

    Lengths and page tables are rotated in place between replays, so a replay
    that reused a length, a page table or the grid from capture time fails.
    Queries and keys are 1.0 and every scale is the id of its physical token,
    so a row's score at a position is exactly
    `head_size * num_heads * row_weight * physical_token_id`.
    """
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mod
    from vllm.v1.worker.workspace import init_workspace_manager

    device = torch.device("cuda")
    init_workspace_manager(device)

    fp8_dtype = torch.float8_e4m3fn
    num_heads = 32
    head_size = 128
    max_model_len = 640
    # Empty, one token, and one below / at / above a page boundary.
    seq_lens = [0, 1, block_size - 1, block_size, block_size + 1, 579]
    batch_size = len(seq_lens)
    pages_per_row = (max(seq_lens) + block_size - 1) // block_size
    # Every other physical page is unused, and no two rows share a page.
    num_blocks = 2 * batch_size * pages_per_row + 1
    block_tables = (
        2 * torch.arange(batch_size * pages_per_row, device=device, dtype=torch.int32)
        + 1
    ).view(batch_size, pages_per_row)

    q = torch.ones(
        batch_size, 1, num_heads, head_size, device=device, dtype=torch.bfloat16
    ).to(fp8_dtype)
    row_weights = torch.arange(1, batch_size + 1, device=device, dtype=torch.float32)
    weights = row_weights[:, None].expand(batch_size, num_heads).contiguous()
    context_lens = torch.tensor(seq_lens, device=device, dtype=torch.int32)

    values = torch.ones(
        num_blocks, block_size * head_size, device=device, dtype=torch.bfloat16
    ).to(fp8_dtype)
    # 1-based id of the physical token; exact in fp32.
    token_ids = (
        torch.arange(num_blocks * block_size, device=device, dtype=torch.float32) + 1
    ).view(num_blocks, block_size)
    kv_cache = torch.empty(
        num_blocks, block_size, 1, head_size + 4, device=device, dtype=torch.uint8
    )
    kv_flat = kv_cache.view(num_blocks, -1)
    scale_off = block_size * head_size
    kv_flat[:, :scale_off] = values.view(torch.uint8)
    kv_flat[:, scale_off:] = token_ids.view(torch.uint8).view(num_blocks, -1)

    def launch() -> torch.Tensor:
        return mod.rocm_fp8_paged_mqa_logits_gfx90a(
            q,
            kv_cache,
            weights,
            context_lens,
            block_tables,
            max_model_len,
            shuffled=shuffled,
        )

    # Compile and size the workspace outside the capture.
    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = launch()

    # Positions the page tables cover (all of them at the longest length).
    positions = torch.arange(pages_per_row * block_size, device=device)
    for replay in range(batch_size):
        if replay:
            context_lens.copy_(context_lens.roll(1))
            block_tables.copy_(block_tables.roll(2, dims=0))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

        pages = block_tables.long()[:, positions // block_size]
        expected = (
            float(head_size * num_heads)
            * row_weights[:, None]
            * token_ids[pages, positions % block_size]
        )
        for row, seq_len in enumerate(context_lens.tolist()):
            torch.testing.assert_close(
                out[row, :seq_len], expected[row, :seq_len], atol=0, rtol=0
            )
