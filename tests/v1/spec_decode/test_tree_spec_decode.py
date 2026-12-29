# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for zero-sync compact Markov tree speculation and Dual-Plane Split-KV."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.attention.ops.triton_tree_attention import (
    commit_accepted_tree_kv,
    triton_dual_plane_tree_attention,
)
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    _is_compatible,
)
from vllm.v1.worker.gpu.dp_utils import sync_cudagraph_and_dp_padding
from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
    build_compact_markov_tree,
)
from vllm.v1.worker.gpu.spec_decode.tree_core import (
    MAX_TREE_DRAFTS,
    SpecTreeInputs,
    TreeRejectionSampler,
    compact_accepted_tree_path_states,
    mask_tree_slot_mappings,
)
from vllm.v1.worker.utils import clear_layer_kv_caches

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA GPU")


@pytest.fixture(autouse=True)
def _single_rank_tp_group(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av_mod

    group = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        broadcast_object=lambda obj, src=0: obj,
        broadcast=lambda t, src=0: t,
    )
    monkeypatch.setattr(av_mod, "get_tp_group", lambda: group)


def _ancestor_masks_from_parents(parents: list[int]) -> list[int]:
    masks: list[int] = []
    for u, p in enumerate(parents):
        if u == 0:
            masks.append(1)
        else:
            masks.append(masks[p] | (1 << u))
    return masks


def _depths_from_parents(parents: list[int]) -> list[int]:
    depths: list[int] = []
    for u, p in enumerate(parents):
        depths.append(0 if u == 0 else depths[p] + 1)
    return depths


def _dense_tree_attention_ref(
    q: torch.Tensor,
    k_tree: torch.Tensor,
    v_tree: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    ancestor_masks: torch.Tensor,
    softmax_scale: float,
    softcap: float = 0.0,
    sliding_window: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    """Exact FP32 dense reference for Dual-Plane Split-KV tree attention."""
    num_q_heads = q.shape[1]
    num_kv_heads = k_tree.shape[1]
    gqa = num_q_heads // num_kv_heads
    block_size = key_cache.shape[1]
    max_tree_nodes = ancestor_masks.shape[1]
    win_left = sliding_window[0] if sliding_window is not None else -1

    out = torch.zeros_like(q, dtype=torch.float32)
    num_reqs = seq_lens.shape[0]
    for b in range(num_reqs):
        bos = int(query_start_loc[b].item())
        eos = int(query_start_loc[b + 1].item())
        qlen = eos - bos
        if qlen <= 0:
            continue
        seq_len = int(seq_lens[b].item())
        prefix_len = max(seq_len - qlen, 0)

        # Gather committed paged prefix [prefix_len, num_kv_heads, head_dim].
        if prefix_len > 0:
            pos = torch.arange(prefix_len, device=q.device)
            blk_idx = pos // block_size
            blk_off = pos % block_size
            phys_blk = block_table[b, blk_idx].long()
            k_pre = key_cache[phys_blk, blk_off].float()
            v_pre = value_cache[phys_blk, blk_off].float()
        else:
            k_pre = torch.empty((0, num_kv_heads, q.shape[2]), device=q.device)
            v_pre = torch.empty((0, num_kv_heads, q.shape[2]), device=q.device)

        k_loc = k_tree[bos:eos].float()
        v_loc = v_tree[bos:eos].float()
        k_all = torch.cat([k_pre, k_loc], dim=0)  # [seq_len, H_kv, D]
        v_all = torch.cat([v_pre, v_loc], dim=0)
        k_all = k_all.repeat_interleave(gqa, dim=1)  # [seq_len, H_q, D]
        v_all = v_all.repeat_interleave(gqa, dim=1)

        q_b = q[bos:eos].float()  # [qlen, H_q, D]
        scores = torch.einsum("qhd,khd->hqk", q_b, k_all) * softmax_scale
        if softcap > 0.0:
            scores = softcap * torch.tanh(scores / softcap)

        is_tree = qlen <= max_tree_nodes
        local_depths = [
            max(bin(int(ancestor_masks[b, v].item())).count("1") - 1, 0)
            if is_tree
            else v
            for v in range(qlen)
        ]
        mask = torch.zeros((qlen, seq_len), dtype=torch.bool, device=q.device)
        for u in range(qlen):
            q_abs = prefix_len + local_depths[u]
            win_min = max(q_abs - win_left, 0) if win_left >= 0 else 0
            if prefix_len > 0 and win_min < prefix_len:
                mask[u, win_min:prefix_len] = True
            am = int(ancestor_masks[b, u].item()) if is_tree else 0
            for v in range(qlen):
                k_abs = prefix_len + local_depths[v]
                in_window = win_left < 0 or k_abs >= win_min
                if is_tree:
                    if ((am >> v) & 1) and in_window:
                        mask[u, prefix_len + v] = True
                elif v <= u and in_window:
                    mask[u, prefix_len + v] = True

        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[bos:eos] = torch.einsum("hqk,khd->qhd", probs, v_all)
    return out.to(q.dtype)


@requires_cuda
@pytest.mark.parametrize("sliding_window", [(-1, -1), (0, -1), (1, -1), (12, -1)])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
def test_dual_plane_tree_attention_matches_dense_reference(
    sliding_window: tuple[int, int],
    softcap: float,
):
    """Dual-Plane Split-KV kernel matches dense reference across window sizes."""
    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_q_heads = 8
    num_kv_heads = 2
    head_dim = 128
    block_size = 16
    max_tree_nodes = 16
    num_blocks = 32

    # 3 requests:
    #   req 0: 12-node branching tree (sibling indices != depth; prefix 27 -> 2 pages)
    #   req 1: 16-node wide-beam tree (prefix 5 -> single partial page)
    #   req 2: 24-token mixed prefill (> max_tree_nodes, > window size, causal fallback)
    parents_0 = [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 9]
    parents_1 = [-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    q_lens = [len(parents_0), len(parents_1), 24]
    prefix_lens = [27, 5, 19]
    seq_lens = torch.tensor(
        [p + q for p, q in zip(prefix_lens, q_lens, strict=True)],
        dtype=torch.int32,
        device=device,
    )
    qsl = torch.tensor(
        [0, q_lens[0], q_lens[0] + q_lens[1], sum(q_lens)],
        dtype=torch.int32,
        device=device,
    )
    total_tokens = sum(q_lens)

    ancestor_masks = torch.zeros((3, max_tree_nodes), dtype=torch.int64, device=device)
    ancestor_masks[0, : len(parents_0)] = torch.tensor(
        _ancestor_masks_from_parents(parents_0), dtype=torch.int64, device=device
    )
    ancestor_masks[1, : len(parents_1)] = torch.tensor(
        _ancestor_masks_from_parents(parents_1), dtype=torch.int64, device=device
    )

    q = torch.randn((total_tokens, num_q_heads, head_dim), dtype=dtype, device=device)
    k_tree = torch.randn(
        (total_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    v_tree = torch.randn(
        (total_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    key_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    value_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    key_cache_orig = key_cache.clone()
    value_cache_orig = value_cache.clone()

    # Non-contiguous scrambled block table.
    block_table = torch.tensor(
        [
            [7, 2, 15, 11],
            [3, 9, 1, 0],
            [18, 4, 12, 6],
        ],
        dtype=torch.int32,
        device=device,
    )
    scale = head_dim**-0.5
    out = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q=q,
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        out=out,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        max_query_len=max(q_lens),
        softmax_scale=scale,
        softcap=softcap,
        sliding_window=sliding_window,
    )
    ref = _dense_tree_attention_ref(
        q=q,
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        softmax_scale=scale,
        softcap=softcap,
        sliding_window=sliding_window,
    )
    torch.testing.assert_close(out, ref, atol=2.5e-2, rtol=2.5e-2)
    # Plane 1 paged KV cache must remain 100% untouched during verification.
    assert torch.equal(key_cache, key_cache_orig)
    assert torch.equal(value_cache, value_cache_orig)


@requires_cuda
def test_commit_accepted_tree_kv_cross_page_boundary_and_split_page_group():
    """Deferred path-only commit honors kernel-mapped split-page block tables."""
    torch.manual_seed(7)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_kv_heads = 2
    head_dim = 64
    manager_block_size = 32
    kernel_block_size = 16
    blocks_per_mgr = manager_block_size // kernel_block_size
    num_mgr_blocks = 10
    num_kernel_blocks = num_mgr_blocks * blocks_per_mgr

    # Manager block table (page size 32) mapped into kernel block table (page size 16):
    #   req 0: mgr blocks [2, 5] -> kernel blocks [4, 5, 10, 11]
    #          prefix_len = 14, qlen = 12, winning path [0, 2, 5, 9, 11] (len 5)
    #          -> logical pos 14, 15 (kernel blk 4) and 16, 17, 18 (kernel blk 5).
    #   req 1: mgr blocks [3, 7] -> kernel blocks [6, 7, 14, 15]
    #          prefix_len = 31, qlen = 6, winning path [0, 1, 3] (len 3)
    #          -> logical pos 31 (kernel blk 7) and 32, 33 (kernel blk 14).
    #   req 2: prefill row with commit_path_len = 0 -> must write NOTHING.
    mgr_block_table = torch.tensor(
        [[2, 5], [3, 7], [1, 4]], dtype=torch.int32, device=device
    )
    offsets = torch.arange(blocks_per_mgr, dtype=torch.int32, device=device)
    kernel_block_table = (
        mgr_block_table.unsqueeze(-1) * blocks_per_mgr + offsets
    ).reshape(3, -1)

    qsl = torch.tensor([0, 12, 18, 24], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([14 + 12, 31 + 6, 6], dtype=torch.int32, device=device)
    k_tree = torch.randn((24, num_kv_heads, head_dim), dtype=dtype, device=device)
    v_tree = torch.randn((24, num_kv_heads, head_dim), dtype=dtype, device=device)
    key_cache = torch.zeros(
        (num_kernel_blocks, kernel_block_size, num_kv_heads, head_dim),
        dtype=dtype,
        device=device,
    )
    value_cache = torch.zeros_like(key_cache)

    accepted_path = torch.tensor(
        [
            [0, 2, 5, 9, 11, 0],
            [0, 1, 3, 0, 0, 0],
            [0, 1, 2, 3, 4, 5],
        ],
        dtype=torch.int32,
        device=device,
    )
    accepted_path_len = torch.tensor([5, 3, 0], dtype=torch.int32, device=device)

    commit_accepted_tree_kv(
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=kernel_block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        accepted_path=accepted_path,
        accepted_path_len=accepted_path_len,
    )

    expected_slots = [
        # req 0 (bos=0): crosses split-page boundary 15 -> 16 inside manager page 2
        (4, 14, 0),
        (4, 15, 2),
        (5, 0, 5),
        (5, 1, 9),
        (5, 2, 11),
        # req 1 (bos=12): crosses manager-page boundary 31 -> 32 (kernel blk 7 -> 14)
        (7, 15, 12 + 0),
        (14, 0, 12 + 1),
        (14, 1, 12 + 3),
    ]
    written = {(blk, off) for blk, off, _ in expected_slots}
    for blk, off, src_tok in expected_slots:
        assert torch.equal(key_cache[blk, off], k_tree[src_tok])
        assert torch.equal(value_cache[blk, off], v_tree[src_tok])

    for blk in range(num_kernel_blocks):
        for off in range(kernel_block_size):
            if (blk, off) not in written:
                assert torch.count_nonzero(key_cache[blk, off]).item() == 0
                assert torch.count_nonzero(value_cache[blk, off]).item() == 0


@pytest.mark.parametrize(
    ("k_blk", "beam_widths", "num_drafts"),
    [
        (2, (3,), 3),
        (5, (3, 3, 2, 2), 11),
        (7, (3, 3, 2, 2, 2, 2), 15),
    ],
)
@pytest.mark.parametrize("mode", ["normal", "ties", "extreme_underflow"])
def test_build_compact_markov_tree_prefix_closure_invariants(
    k_blk: int,
    beam_widths: tuple[int, ...],
    num_drafts: int,
    mode: str,
):
    """Exact prefix closure 0 <= parent[u] < u holds across K_blk and extreme logits."""
    torch.manual_seed(123)
    device = torch.device("cuda" if CUDA_AVAILABLE else "cpu")
    batch = 4
    vocab = 32
    d_model = 8
    embed_w = torch.randn((vocab, d_model), device=device) * 0.1
    bias_w = torch.randn((d_model, vocab), device=device) * 0.1

    def markov_bias(emb: torch.Tensor) -> torch.Tensor:
        return emb @ bias_w

    anchor_ids = torch.randint(0, vocab, (batch,), device=device)
    if mode == "ties":
        base_logits = torch.zeros((batch, k_blk, vocab), device=device)
        bias_w.zero_()
    elif mode == "extreme_underflow":
        base_logits = torch.full((batch, k_blk, vocab), -1.0e30, device=device)
        base_logits[:, :, 0] = 0.0
        base_logits[:, :, 1] = -1.0e30
    else:
        base_logits = torch.randn((batch, k_blk, vocab), device=device)

    d2t = torch.arange(vocab, device=device) + 100
    proposal = build_compact_markov_tree(
        base_logits,
        anchor_ids,
        lambda ids: embed_w[(ids - 100).clamp(0, vocab - 1)],
        markov_bias,
        num_drafts=num_drafts,
        beam_widths=beam_widths,
        d2t_scatter_index=d2t,
    )

    assert proposal.draft_tokens.shape == (batch, num_drafts)
    assert proposal.parent_indices.shape == (batch, num_drafts + 1)
    assert torch.all((proposal.draft_tokens >= 100) & (proposal.draft_tokens < 132))

    parents_cpu = proposal.parent_indices.cpu().tolist()
    for row in parents_cpu:
        assert row[0] == -1
        for u in range(1, num_drafts + 1):
            assert 0 <= row[u] < u, f"Broken topological closure at u={u}: {row}"


def test_build_compact_markov_tree_bf16_extreme_mask_preserves_parents():
    """Finite BF16 extreme negative masks overflowing to -inf in FP32 addition
    must rank strictly below finite parents so grandchildren never reparent to root."""
    device = torch.device("cuda" if CUDA_AVAILABLE else "cpu")
    m_min = torch.finfo(torch.bfloat16).min
    base_logits = torch.tensor(
        [[[0.0, m_min], [m_min, 0.0]]], dtype=torch.bfloat16, device=device
    )
    anchor_ids = torch.zeros((1,), dtype=torch.int64, device=device)
    proposal = build_compact_markov_tree(
        base_logits,
        anchor_ids,
        lambda ids: torch.zeros((ids.shape[0], 4), dtype=torch.bfloat16, device=device),
        lambda emb: torch.zeros((emb.shape[0], 2), dtype=torch.bfloat16, device=device),
        num_drafts=3,
        beam_widths=(2,),
    )
    toks = proposal.draft_tokens[0].cpu().tolist()
    pars = proposal.parent_indices[0].cpu().tolist()
    # FP64-exact selection order is pool IDs [0 (tok 0, par root),
    # 2 (tok 1, par 0), 1 (tok 1, par root)] -> both distinct root children
    # {0, 1} present and zero grandchild reparented to the root.
    assert pars == [-1, 0, 1, 0], f"Unexpected parent remap under BF16 mask: {pars}"
    assert toks == [0, 1, 1], f"Unexpected tokens under BF16 mask: {toks}"
    root_children = [toks[u - 1] for u in range(1, 4) if pars[u] == 0]
    assert sorted(root_children) == [0, 1]


@requires_cuda
def test_spec_tree_inputs_masks_positions_u62_and_empty_row():
    """SpecTreeInputs handles prefill protection, u=62 bitmasks, and qlen=0."""
    device = torch.device("cuda")
    m_rows = MAX_TREE_DRAFTS + 1  # 63 rows -> includes u = 62
    sti = SpecTreeInputs(max_num_reqs=4, num_rows=m_rows, device=device)

    # Slot 0: small branching prefix followed by chain up to u=62.
    tree_par_list = [-1, 0, 0, 1, 2, 2, 3, 5] + list(range(7, m_rows - 1))
    tree_par = torch.tensor(tree_par_list, dtype=torch.int32, device=device)
    sti.parents_by_req[0] = tree_par
    sti.parents_by_req[1] = tree_par

    # Batch:
    #   b=0 -> slot 0, decode (root_pos=20 >= prefill_len=10, qlen=8)
    #   b=1 -> slot 1, short prefill (root_pos=0 < prefill_len=5, qlen=5 <= M)
    #   b=2 -> padded empty row (qlen=0, b >= num_reqs)
    positions = torch.tensor(
        [20, 21, 22, 23, 24, 25, 26, 27, 0, 1, 2, 3, 4],
        dtype=torch.int64,
        device=device,
    )
    qsl = torch.tensor([0, 8, 13, 13], dtype=torch.int32, device=device)
    idx_mapping = torch.tensor([0, 1], dtype=torch.int64, device=device)
    prefill_len = torch.tensor([10, 5, 0, 0], dtype=torch.int32, device=device)
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=3,
        positions=positions,
        query_start_loc=qsl,
        idx_mapping=idx_mapping,
        spec_tree_parents=None,
        spec_tree_ancestor_masks=None,
    )

    sti.apply(batch, prefill_len=prefill_len, dummy=False)
    exp_depths = _depths_from_parents(tree_par_list[:8])
    assert positions[:8].cpu().tolist() == [20 + d for d in exp_depths]
    assert batch.spec_tree_ancestor_masks[0, :8].cpu().tolist() == (
        _ancestor_masks_from_parents(tree_par_list[:8])
    )
    # Short prefill and padded rows must use non-overflowing chain mask at u=62.
    expected_u62_mask = (1 << 62) | ((1 << 62) - 1)
    assert positions[8:13].cpu().tolist() == [0, 1, 2, 3, 4]
    assert int(batch.spec_tree_ancestor_masks[1, 62].item()) == expected_u62_mask
    assert int(batch.spec_tree_ancestor_masks[2, 62].item()) == expected_u62_mask


@requires_cuda
def test_mask_tree_slot_mappings_prompt_extension_placeholders():
    """Prefill extension keeps real prompt slots and masks drafts + decode rows."""
    device = torch.device("cuda")
    # 3 requests in mixed batch:
    #   b=0 (slot 0): 1-token prompt extension (root=9, prefill_len=10) + 3 drafts
    #                 -> keep ONLY bos+0, mask bos+1..bos+3.
    #   b=1 (slot 1): decode row (root=20, prefill_len=10, qlen=4) -> mask ALL 4.
    #   b=2 (slot 2): 3-token prefill (root=2, prefill_len=5, qlen=3) -> keep ALL 3.
    slot_mappings = torch.arange(1, 23, dtype=torch.int64, device=device).view(2, 11)
    qsl = torch.tensor([0, 4, 8, 11], dtype=torch.int32, device=device)
    positions = torch.tensor(
        [9, 10, 11, 12, 20, 21, 22, 23, 2, 3, 4], dtype=torch.int64, device=device
    )
    idx_mapping = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
    prefill_len = torch.tensor([10, 10, 5], dtype=torch.int32, device=device)

    mask_tree_slot_mappings(
        slot_mappings, qsl, positions, idx_mapping, prefill_len, num_reqs=3
    )

    sm = slot_mappings.cpu().tolist()
    for g, base in enumerate((1, 12)):
        # b=0: slot 0 kept, slots 1..3 masked
        assert sm[g][0] == base + 0
        assert sm[g][1:4] == [PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID]
        # b=1: all decode slots masked
        assert sm[g][4:8] == [PAD_SLOT_ID] * 4
        # b=2: all real prefill slots kept
        assert sm[g][8:11] == [base + 8, base + 9, base + 10]


@requires_cuda
@pytest.mark.parametrize("logprobs_mode", ["raw_logprobs", "raw_logits"])
def test_tree_rejection_sampler_logprobs_nans_and_path_compaction(logprobs_mode: str):
    """TreeRejectionSampler returns path-ordered logprobs, ranks, NaNs, and compacts."""
    device = torch.device("cuda")
    m_rows = 6
    # Tree: 0 -> {1, 2}; 2 -> {3, 4}; 4 -> {5}
    parents = torch.tensor([[-1, 0, 0, 2, 2, 4]], dtype=torch.int32, device=device)
    # Winning path: 0 -> 2 -> 4 -> 5 (predictor rows [0, 2, 4, 5]).
    input_ids = torch.tensor([99, 10, 20, 30, 40, 50], dtype=torch.int32, device=device)
    target_choices = [20, 99, 40, 99, 50, 77]
    vocab = 100
    logits = torch.linspace(-2.0, -1.0, vocab, device=device).repeat(m_rows, 1)
    for row, tok in enumerate(target_choices):
        logits[row, tok] = 10.0 + row
        logits[row, (tok + 1) % vocab] = 5.0 + row
    # Inject a NaN on an unvisited sibling row (row 1) to verify NaN aggregation.
    logits_with_nan = logits.clone()
    logits_with_nan[1, 3] = float("nan")

    class DummySampler:
        compute_nans = True
        logprob_token_ids_state = None
        req_states = SimpleNamespace(
            prefill_len=SimpleNamespace(
                gpu=torch.tensor([5], dtype=torch.int32, device=device)
            )
        )

        def __init__(self, mode: str):
            self.logprobs_mode = mode

        def get_logprobs_dims(self, idx_mapping_np):
            del idx_mapping_np
            return (2, 0)

        def sample(
            self,
            lg,
            *args,
            return_logprobs: bool = False,
            allow_fused_sampler: bool = True,
        ):
            del args, return_logprobs
            assert allow_fused_sampler is False
            safe = torch.nan_to_num(lg, nan=-1e9)
            return safe.argmax(dim=-1).to(torch.int64), lg

    verifier = TreeRejectionSampler(
        sampler=DummySampler(logprobs_mode),
        max_num_reqs=2,
        num_rows=m_rows,
        device=device,
    )
    positions = torch.tensor([5, 6, 6, 7, 7, 8], dtype=torch.int64, device=device)
    cu_np = np.array([0, m_rows], dtype=np.int32)
    batch = SimpleNamespace(
        num_reqs=1,
        input_ids=input_ids,
        positions=positions,
        logits_indices=torch.arange(m_rows, dtype=torch.int64, device=device),
        cu_num_logits=torch.tensor([0, m_rows], dtype=torch.int32, device=device),
        cu_num_logits_np=cu_np,
        query_start_loc=torch.tensor([0, m_rows], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([5 + m_rows], dtype=torch.int32, device=device),
        seq_lens_cpu_upper_bound=torch.tensor([5 + m_rows], dtype=torch.int32),
        idx_mapping=torch.tensor([0], dtype=torch.int64, device=device),
        idx_mapping_np=np.array([0], dtype=np.intp),
        expanded_idx_mapping=torch.zeros(m_rows, dtype=torch.int64, device=device),
        expanded_local_pos=torch.arange(m_rows, dtype=torch.int32, device=device),
        spec_tree_parents=parents,
        spec_tree_path=None,
        spec_tree_path_len=None,
    )

    out = verifier(logits_with_nan, batch)
    assert out.num_sampled.cpu().tolist() == [4]
    assert out.num_rejected.cpu().tolist() == [2]
    assert out.sampled_token_ids[0, :4].cpu().tolist() == [20, 40, 50, 77]
    assert batch.spec_tree_path[0, :4].cpu().tolist() == [0, 2, 4, 5]
    assert batch.spec_tree_path_len.cpu().tolist() == [4]
    # Per-request aggregated NaN count (1 NaN across the request's 6 logit rows).
    assert out.num_nans is not None
    assert out.num_nans.shape == (1,)
    assert out.num_nans.cpu().tolist() == [1]

    # Logprobs must correspond to predictor rows [0, 2, 4, 5] in emitted order.
    assert out.logprobs_tensors is not None
    lp = out.logprobs_tensors
    assert lp.cu_num_generated_tokens == [0, m_rows]
    assert lp.logprob_token_ids[:4, 0].cpu().tolist() == [20, 40, 50, 77]
    assert lp.selected_token_ranks[:4].cpu().tolist() == [1, 1, 1, 1]
    expected_rows = [0, 2, 4, 5]
    expected_ref = (
        logits[expected_rows]
        if logprobs_mode == "raw_logits"
        else torch.log_softmax(logits[expected_rows], dim=-1)
    )
    for d, (_row, tok) in enumerate(zip(expected_rows, [20, 40, 50, 77], strict=True)):
        torch.testing.assert_close(
            lp.logprobs[d, 0].cpu(),
            expected_ref[d, tok].cpu(),
            atol=1e-4,
            rtol=1e-4,
        )
        assert int(lp.logprob_token_ids[d, 1].item()) == tok
        assert int(lp.logprob_token_ids[d, 2].item()) == (tok + 1) % vocab

    # Verify in-place hidden/aux/position compaction along path [0, 2, 4, 5].
    hidden = torch.arange(m_rows * 16, dtype=torch.float32, device=device).view(
        m_rows, 16
    )
    aux = [hidden.clone() * 2.0]
    expected_hidden = hidden[[0, 2, 4, 5]].clone()
    expected_aux = aux[0][[0, 2, 4, 5]].clone()
    compact_accepted_tree_path_states(hidden, aux, batch)
    assert torch.equal(hidden[:4], expected_hidden)
    assert torch.equal(aux[0][:4], expected_aux)
    assert batch.positions[:4].cpu().tolist() == [5, 6, 7, 8]


def test_full_cudagraph_tree_verify_descriptor_and_dp_sync():
    """FULL graphs separate tree_verify modes; DP idle is neutral, conflict eager."""
    ordinary_full = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=12,
        num_reqs=1,
        uniform_token_count=12,
        tree_verify=False,
    )
    tree_full = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=12,
        num_reqs=1,
        uniform_token_count=12,
        tree_verify=True,
    )
    piecewise = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE,
        num_tokens=16,
        num_reqs=None,
        tree_verify=False,
    )

    assert not _is_compatible(ordinary_full, 1, 12, 12, 0, None, 1, tree_verify=True)
    assert not _is_compatible(tree_full, 1, 12, 12, 0, None, 1, tree_verify=False)
    assert _is_compatible(tree_full, 1, 12, 12, 0, None, 1, tree_verify=True)
    assert _is_compatible(ordinary_full, 1, 12, 12, 0, None, 1, tree_verify=False)
    # PIECEWISE executes attention outside the graph so it serves both modes.
    assert _is_compatible(piecewise, 1, 12, 12, 0, None, 1, tree_verify=True)
    assert _is_compatible(piecewise, 1, 12, 12, 0, None, 1, tree_verify=False)

    class StubCGManager:
        cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        enable_tree_verify = True
        graphs_ready = True

        def __init__(self):
            self.last_tree_verify = None

        def resolve_effective_loras(self, num_active_loras: int) -> int:
            return num_active_loras

        def dispatch(
            self,
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras=0,
            max_query_len=None,
            num_ubatches=1,
            tree_verify=False,
        ):
            self.last_tree_verify = tree_verify
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                uniform_token_count=uniform_token_count,
                max_query_len=max_query_len,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
                tree_verify=tree_verify,
            )

    # Case 1: rank 0 active (tree_verify=True), rank 1 idle (num_tokens=0, neutral)
    # -> both agree on tree_verify=True FULL graph.
    class FakeDPGroup:
        dead_dp_ranks: set[int] = set()

        def __init__(self, cols):
            self.cols = cols

        def cpu_all_reduce_(self, t: torch.Tensor):
            for col_idx, col in enumerate(self.cols):
                t[:, col_idx] = torch.tensor(col, dtype=torch.int32)

    # Case 1: rank 0 active (tree_verify=True), rank 1 idle carrying physical
    # dummy tokens (num_tokens=12, is_dp_idle=True -> neutral vote 0)
    # -> both agree on tree_verify=True FULL graph.
    cg_mgr = StubCGManager()
    dp_group_idle = FakeDPGroup(
        [
            [12, 1, 12, 12, 0, 1, 0, 2],  # rank 0: tree
            [12, 1, 12, 12, 0, 1, 0, 0],  # rank 1: idle dummy
        ]
    )
    with (
        patch(
            "vllm.v1.worker.gpu.dp_utils.should_skip_dp_coordination",
            return_value=False,
        ),
        patch("vllm.v1.worker.gpu.dp_utils.get_dp_group", return_value=dp_group_idle),
    ):
        desc, sync = sync_cudagraph_and_dp_padding(
            cg_mgr,
            num_tokens=12,
            num_reqs=1,
            uniform_token_count=12,
            dp_size=2,
            dp_rank=1,
            max_query_len=12,
            tree_verify=False,
            is_dp_idle=True,
        )
    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.tree_verify is True
    assert sync is not None and sync.tree_verify is True
    assert cg_mgr.last_tree_verify is True

    # Case 2: rank 0 active (tree=2), rank 1 active (ordinary=1) -> eager.
    dp_group_disagree = FakeDPGroup(
        [
            [12, 1, 12, 12, 0, 1, 0, 2],
            [1, 1, 1, 1, 0, 1, 0, 1],
        ]
    )
    with (
        patch(
            "vllm.v1.worker.gpu.dp_utils.should_skip_dp_coordination",
            return_value=False,
        ),
        patch(
            "vllm.v1.worker.gpu.dp_utils.get_dp_group", return_value=dp_group_disagree
        ),
    ):
        desc, sync = sync_cudagraph_and_dp_padding(
            cg_mgr,
            num_tokens=1,
            num_reqs=1,
            uniform_token_count=1,
            dp_size=2,
            dp_rank=1,
            max_query_len=1,
            tree_verify=False,
        )
    assert desc.cg_mode == CUDAGraphMode.NONE
    assert desc.tree_verify is False
    assert sync is not None and sync.eager is True and sync.tree_verify is None


def test_tree_sampling_params_admission_guards():
    """Path-dependent request options are rejected at admission; row-local ones pass."""
    tree_spec = SimpleNamespace(tree_num_drafts=11, dspark_tree_num_drafts=11)

    # Row-local options + logprobs must pass.
    valid = SamplingParams(
        temperature=0.8,
        top_k=20,
        top_p=0.95,
        min_p=0.05,
        logit_bias={5: 0.5},
        allowed_token_ids=[1, 2, 3],
        min_tokens=4,
        logprobs=3,
    )
    valid.validate_tree_spec_decode(tree_spec)

    # Disabled tree spec allows all options.
    SamplingParams(presence_penalty=0.5, bad_words=["foo"]).validate_tree_spec_decode(
        SimpleNamespace(tree_num_drafts=None, dspark_tree_num_drafts=None)
    )

    for kwargs, expected_param in [
        ({"presence_penalty": 0.2}, "presence_penalty"),
        ({"frequency_penalty": 0.2}, "frequency_penalty"),
        ({"repetition_penalty": 1.1}, "repetition_penalty"),
        ({"bad_words": ["ban"]}, "bad_words"),
        ({"thinking_token_budget": 0}, "thinking_token_budget"),
        (
            {"structured_outputs": StructuredOutputsParams(json={"type": "object"})},
            "structured_outputs",
        ),
        ({"trace_decode_token_ids": [1, 2]}, "trace_decode_token_ids"),
    ]:
        sp = SamplingParams(**kwargs)
        with pytest.raises(VLLMValidationError) as exc_info:
            sp.validate_tree_spec_decode(tree_spec)
        assert exc_info.value.parameter == expected_param

    # Pretokenized _bad_words_token_ids must also be rejected.
    sp_pretok = SamplingParams()
    sp_pretok._bad_words_token_ids = [[42, 43]]
    with pytest.raises(VLLMValidationError) as exc_info:
        sp_pretok.validate_tree_spec_decode(tree_spec)
    assert exc_info.value.parameter == "bad_words"


def test_dspark_tree_fail_closed_validation(monkeypatch):
    """DSparkSpeculatorConfig validates tree config ownership, layout, and caps."""
    from vllm.v1.worker.gpu.spec_decode.dspark import config as dspark_cfg_mod
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    monkeypatch.setattr(dspark_cfg_mod.current_platform, "is_cuda", lambda: True)

    def _make_spec(**overrides):
        hf_cfg = overrides.pop(
            "hf_config", SimpleNamespace(block_size=7, vocab_size=151936)
        )
        base = dict(
            num_speculative_tokens=11,
            dspark_draft_topk=None,
            quantization=None,
            draft_lm_head_quantization=None,
            target_lm_head_quantization=None,
            dspark_tree_num_drafts=11,
            dspark_tree_beam_widths=(3, 3, 2, 2, 2, 2),
            enable_adaptive_verification=False,
            use_confidence_head=None,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
            target_model_config=SimpleNamespace(
                architectures=["Qwen3ForCausalLM"],
                hf_config=SimpleNamespace(model_type="qwen3"),
            ),
            target_parallel_config=SimpleNamespace(
                decode_context_parallel_size=1,
                max_dcp_size=1,
                prefill_context_parallel_size=1,
            ),
            draft_model_config=SimpleNamespace(
                architectures=["Qwen3DSparkModel"],
                hf_config=hf_cfg,
            ),
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    # Valid anchor-first config passes.
    DSparkSpeculatorConfig.apply_options(_make_spec())

    # Fill-in (Speculators format): block_size=7 predicts K=6 -> 5 beam widths.
    fill_in_spec = _make_spec(
        dspark_tree_beam_widths=(3, 3, 2, 2, 2),
        hf_config=SimpleNamespace(
            block_size=7, sample_from_anchor=False, vocab_size=151936
        ),
    )
    q_toks, k_pred, widths = DSparkSpeculatorConfig.resolve_tree_layout(fill_in_spec)
    assert (q_toks, k_pred, widths) == (7, 6, (3, 3, 2, 2, 2))
    DSparkSpeculatorConfig.apply_options(fill_in_spec)

    # Beam widths without tree mode rejected.
    with pytest.raises(ValueError, match="dspark_tree_beam_widths"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(dspark_tree_num_drafts=None, dspark_tree_beam_widths=(3, 2))
        )

    # Adaptive verification is unlocked in PR-3 (for effective pool_size <= 64).
    DSparkSpeculatorConfig.apply_options(_make_spec(enable_adaptive_verification=True))
    # Wide beams with pool_size > 64 remain allowed for Fixed-Tree but are
    # rejected for Tree-AV (fused single-CTA calibration kernel cap).
    wide_fixed = _make_spec(
        dspark_tree_num_drafts=62,
        dspark_tree_beam_widths=(5, 5, 5, 5, 5, 5),
        enable_adaptive_verification=False,
    )
    DSparkSpeculatorConfig.apply_options(wide_fixed)
    with pytest.raises(ValueError, match="pool_size <= 64"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(
                dspark_tree_num_drafts=62,
                dspark_tree_beam_widths=(5, 5, 5, 5, 5, 5),
                enable_adaptive_verification=True,
            )
        )

    # HF default dspark_draft_topk rejected even when CLI option is None.
    with pytest.raises(ValueError, match="dspark_draft_topk"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(
                hf_config=SimpleNamespace(
                    block_size=7, vocab_size=151936, dspark_draft_topk=16
                )
            )
        )

    # Probabilistic drafting & non-standard rejection method rejected.
    with pytest.raises(ValueError, match="probabilistic"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(draft_sample_method="probabilistic")
        )
    with pytest.raises(ValueError, match="rejection_sample_method"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(rejection_sample_method="block")
        )

    # Exceeding pool size or invalid beam width rejected.
    with pytest.raises(ValueError, match="dspark_tree_num_drafts"):
        DSparkSpeculatorConfig.apply_options(_make_spec(dspark_tree_num_drafts=60))
    with pytest.raises(ValueError, match="dspark_tree_beam_widths\\[0\\]"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(dspark_tree_beam_widths=(6, 3, 2, 2, 2, 2))
        )

    # Per-group DCP (e.g. -dcp.indexer=2 where decode_context_parallel_size=1
    # but max_dcp_size=2), -pcp.q_proj > 1, and LingDSparkSpeculatorConfig must
    # reject tree mode.
    from vllm.config.parallel import ParallelGroup

    with pytest.raises(ValueError, match="DCP"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(
                target_parallel_config=SimpleNamespace(
                    decode_context_parallel_size=1,
                    max_dcp_size=2,
                    prefill_context_parallel_size=1,
                )
            )
        )
    with pytest.raises(ValueError, match="PCP"):
        DSparkSpeculatorConfig.apply_options(
            _make_spec(
                target_parallel_config=SimpleNamespace(
                    decode_context_parallel_size=1,
                    max_dcp_size=1,
                    prefill_context_parallel_size=1,
                    prefill_context_parallel_group_sizes={ParallelGroup.Q_PROJ: 2},
                )
            )
        )
    non_tree_cfg = DSparkSpeculatorConfig(
        _make_spec(
            dspark_tree_num_drafts=None,
            dspark_tree_beam_widths=None,
            draft_decode_context_parallel_size=2,
        )
    )
    assert "DCP=2, PCP=4" in (
        non_tree_cfg.pcp_unsupported_reason(
            SimpleNamespace(
                decode_context_parallel_size=1,
                max_dcp_size=2,
                prefill_context_parallel_size=4,
            )  # type: ignore[arg-type]
        )
        or ""
    )

    from vllm.v1.worker.gpu.spec_decode.dspark.ling_config import (
        LingDSparkSpeculatorConfig,
    )

    with pytest.raises(ValueError, match="Ling MLA DSpark does not support tree"):
        LingDSparkSpeculatorConfig.apply_options(_make_spec())
    with pytest.raises(ValueError, match="Ling MLA DSpark does not support tree"):
        LingDSparkSpeculatorConfig.apply_options(
            _make_spec(dspark_tree_num_drafts=None, dspark_tree_beam_widths=(3, 2))
        )

    monkeypatch.setattr(dspark_cfg_mod.current_platform, "is_cuda", lambda: False)
    with pytest.raises(ValueError, match="CUDA only"):
        DSparkSpeculatorConfig.apply_options(_make_spec())


def test_triton_tree_scratch_accounting_validation_and_teardown():
    """TritonAttentionImpl validates capabilities, scratch bytes, and teardown."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    impl = TritonAttentionImpl(
        num_heads=8,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        attn_type=AttentionType.DECODER,
    )
    layer = SimpleNamespace(
        kv_cache=[],
        impl=impl,
        kv_sharing_target_layer_name=None,
        use_mm_prefix=True,  # Default on plain Attention layers (e.g. Qwen3-8B).
    )
    # Plain Qwen3-8B: use_mm_prefix=True with is_mm_prefix_lm=False must PASS.
    impl.validate_spec_tree_verify(layer, torch.bfloat16, is_mm_prefix_lm=False)
    # Opted-out layer on an MM-prefix LM must also PASS.
    impl.validate_spec_tree_verify(
        SimpleNamespace(kv_sharing_target_layer_name=None, use_mm_prefix=False),
        torch.bfloat16,
        is_mm_prefix_lm=True,
    )
    assert impl.tree_scratch_bytes(512, torch.bfloat16) == 2 * 512 * 2 * 128 * 2

    # Unbound commit must raise rather than silently return.
    with pytest.raises(RuntimeError, match="uninitialized"):
        impl.commit_accepted_tree_kv(
            torch.zeros((1, 1), dtype=torch.int32),
            torch.zeros(2, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros((1, 2), dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
        )

    # Teardown via clear_layer_kv_caches detaches scratch and cache views.
    impl.allocate_tree_scratch(64, torch.bfloat16, torch.device("cpu"))
    impl._tree_key_cache_ref = torch.empty(1)
    impl._tree_value_cache_ref = torch.empty(1)
    assert impl._tree_k_scratch is not None and impl._tree_v_scratch is not None
    clear_layer_kv_caches([layer])
    assert impl._tree_k_scratch is None
    assert impl._tree_v_scratch is None
    assert impl._tree_key_cache_ref is None
    assert impl._tree_value_cache_ref is None

    # Capability rejections: KV sharing and active MM prefix (is_mm_prefix_lm=True).
    with pytest.raises(ValueError, match="KV-sharing"):
        impl.validate_spec_tree_verify(
            SimpleNamespace(
                kv_sharing_target_layer_name="layer.0", use_mm_prefix=False
            ),
            torch.bfloat16,
        )
    with pytest.raises(ValueError, match="use_mm_prefix"):
        impl.validate_spec_tree_verify(
            SimpleNamespace(kv_sharing_target_layer_name=None, use_mm_prefix=True),
            torch.bfloat16,
            is_mm_prefix_lm=True,
        )


def test_topk_log_probs_cancellation_free_bf16_and_literal_full_cg_dispatch():
    """_topk_log_probs preserves BF16 [32, 18] mass; literal FULL dispatches tree."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import _topk_log_probs

    # 1. Exact excluded-max FP32 centering avoids cancellation on BF16 [32, 18].
    logits = torch.tensor([[32.0, 18.0], [32.0, 32.0]], dtype=torch.bfloat16)
    topv, topi = _topk_log_probs(logits, k=2)
    assert topi[0].tolist() == [0, 1]
    assert topv[0, 0].item() == pytest.approx(-8.3152837e-7, rel=1e-4)
    assert topv[0, 1].item() == pytest.approx(-14.000001, rel=1e-5)
    assert topv[1, 0].item() == pytest.approx(-0.6931472, rel=1e-5)
    assert topv[1, 1].item() == pytest.approx(-0.6931472, rel=1e-5)

    # 2. Real ModelCudaGraphManager in literal CUDAGraphMode.FULL plans and
    #    dispatches separate ordinary and tree_verify descriptors (descriptor
    #    dispatch check; real CUDA graph capture/replay runs in E2E).
    from vllm.v1.worker.gpu import cudagraph_utils as cg_mod

    vllm_cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL,
            prefill_cudagraph_capture_token_sizes=[16, 32, 256],
            decode_cudagraph_capture_request_sizes=[1, 2],
            cudagraph_capture_sizes=[16, 32, 256],
            use_cudagraph=True,
        ),
        model_config=SimpleNamespace(max_model_len=2048),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=256),
        lora_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            enable_dbo=False,
            num_ubatches=1,
            data_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(dspark_tree_num_drafts=11),
    )
    orig_get_pp = cg_mod.get_pp_group
    orig_is_brk = cg_mod.is_breakable_cudagraph_enabled
    orig_pool = cg_mod.current_platform.get_global_graph_pool
    try:
        cg_mod.get_pp_group = lambda: SimpleNamespace(
            is_first_rank=True, is_last_rank=True
        )
        cg_mod.is_breakable_cudagraph_enabled = lambda _cfg: False
        cg_mod.current_platform.get_global_graph_pool = lambda: None
        mgr = ModelCudaGraphManager(
            vllm_cfg,
            device=torch.device("cpu"),
            cudagraph_mode=CUDAGraphMode.FULL,
            decode_query_lens={12: 8},
            enable_tree_verify=True,
        )
    finally:
        cg_mod.get_pp_group = orig_get_pp
        cg_mod.is_breakable_cudagraph_enabled = orig_is_brk
        cg_mod.current_platform.get_global_graph_pool = orig_pool

    mgr._graphs_captured = True
    full_descs = mgr._capture_descs[CUDAGraphMode.FULL]
    tree_descs = [d for d in full_descs if d.tree_verify]
    assert tree_descs
    assert any(not d.tree_verify for d in full_descs)
    # Literal FULL skips unreachable tree sizes (> max_num_reqs * decode_query_len)
    # and bounds captured max_query_len to decode_query_len.
    assert all(d.num_tokens <= 8 * 12 for d in tree_descs)
    assert all(d.max_query_len == min(d.num_tokens, 12) for d in tree_descs)
    tree_hit = mgr.dispatch(
        1,
        12,
        uniform_token_count=12,
        num_active_loras=0,
        max_query_len=12,
        tree_verify=True,
    )
    mixed_prefill_miss = mgr.dispatch(
        1,
        12,
        uniform_token_count=None,
        num_active_loras=0,
        max_query_len=None,
        tree_verify=True,
    )
    ord_hit = mgr.dispatch(
        1,
        12,
        uniform_token_count=12,
        num_active_loras=0,
        max_query_len=12,
        tree_verify=False,
    )
    assert tree_hit.cg_mode == CUDAGraphMode.FULL and tree_hit.tree_verify is True
    assert mixed_prefill_miss.cg_mode == CUDAGraphMode.NONE
    assert ord_hit.cg_mode == CUDAGraphMode.FULL and ord_hit.tree_verify is False

    # 3. TreeRejectionSampler accepts enable_adaptive_verification keyword.
    sampler_stub = SimpleNamespace()
    v_off = TreeRejectionSampler(
        sampler_stub, 4, 12, torch.device("cpu"), enable_adaptive_verification=False
    )
    v_on = TreeRejectionSampler(
        sampler_stub, 4, 12, torch.device("cpu"), enable_adaptive_verification=True
    )
    assert v_off.enable_adaptive_verification is False
    assert v_on.enable_adaptive_verification is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("use_swa_and_softcap", [False, True])
def test_dual_plane_tree_attention_split_kv_and_large_head_dim(
    head_dim: int,
    use_swa_and_softcap: bool,
):
    """3D Split-KV and large head_dim=256 match exact dense reference."""
    from vllm.v1.attention.ops.triton_tree_attention import (
        triton_dual_plane_tree_attention,
    )

    torch.manual_seed(17 + head_dim + int(use_swa_and_softcap))
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_q_heads, num_kv_heads = 8, 2
    block_size = 16
    num_reqs_active = 2
    num_reqs_padded = 8
    q_lens = [12, 8]
    prefixes = [300, 1300]
    total_tokens = sum(q_lens)
    num_segments = 8

    parents_rows = [
        [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7],
        [-1, 0, 0, 1, 2, 2, 3, 4],
    ]
    max_qlen = max(q_lens)
    ancestor_masks = torch.zeros(
        (num_reqs_padded, max_qlen), dtype=torch.int64, device=device
    )
    for b, pars in enumerate(parents_rows):
        for u, p in enumerate(pars):
            mask = 1 << u
            if p >= 0:
                mask |= int(ancestor_masks[b, p].item())
            ancestor_masks[b, u] = mask

    max_blocks = max((p + block_size - 1) // block_size for p in prefixes) + 2
    total_blocks = num_reqs_active * max_blocks + 4
    key_cache = torch.randn(
        (total_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    value_cache = torch.randn(
        (total_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    block_table = torch.zeros(
        (num_reqs_padded, max_blocks), dtype=torch.int32, device=device
    )
    qsl = torch.full((num_reqs_padded + 1,), total_tokens, dtype=torch.int32)
    seq_lens = torch.zeros((num_reqs_padded,), dtype=torch.int32)
    cur = 0
    for b in range(num_reqs_active):
        qsl[b] = cur
        cur += q_lens[b]
        seq_lens[b] = prefixes[b] + q_lens[b]
        block_table[b] = torch.arange(
            b * max_blocks + 1,
            (b + 1) * max_blocks + 1,
            dtype=torch.int32,
            device=device,
        )
    qsl = qsl.to(device)
    seq_lens = seq_lens.to(device)

    q = torch.randn((total_tokens, num_q_heads, head_dim), dtype=dtype, device=device)
    k_tree = torch.randn(
        (total_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    v_tree = torch.randn(
        (total_tokens, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    scale = head_dim**-0.5
    softcap = 30.0 if use_swa_and_softcap else 0.0
    win = (700, -1) if use_swa_and_softcap else (-1, -1)

    out_2d = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q,
        k_tree,
        v_tree,
        key_cache,
        value_cache,
        out_2d,
        block_table,
        qsl,
        seq_lens,
        ancestor_masks,
        max_query_len=max_qlen,
        softmax_scale=scale,
        softcap=softcap,
        sliding_window=win,
    )

    segm_out = torch.full(
        (total_tokens, num_q_heads, num_segments, head_dim),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )
    segm_max = torch.full(
        (total_tokens, num_q_heads, num_segments),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )
    segm_expsum = torch.full(
        (total_tokens, num_q_heads, num_segments),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )
    out_3d = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q,
        k_tree,
        v_tree,
        key_cache,
        value_cache,
        out_3d,
        block_table,
        qsl,
        seq_lens,
        ancestor_masks,
        max_query_len=max_qlen,
        softmax_scale=scale,
        softcap=softcap,
        sliding_window=win,
        seq_threshold_3D=num_reqs_padded * 2,
        num_par_softmax_segments=num_segments,
        softmax_segm_output=segm_out,
        softmax_segm_max=segm_max,
        softmax_segm_expsum=segm_expsum,
    )

    # Dense FP32 reference for both active requests.
    gqa = num_q_heads // num_kv_heads
    ref = torch.empty_like(q, dtype=torch.float32)
    off = 0
    for b in range(num_reqs_active):
        ql = q_lens[b]
        pl = prefixes[b]
        blks = block_table[b, : (pl + block_size - 1) // block_size].long()
        kp = key_cache[blks].reshape(-1, num_kv_heads, head_dim)[:pl].float()
        vp = value_cache[blks].reshape(-1, num_kv_heads, head_dim)[:pl].float()
        kt = k_tree[off : off + ql].float()
        vt = v_tree[off : off + ql].float()
        k_all = torch.cat([kp, kt], dim=0).repeat_interleave(gqa, dim=1)
        v_all = torch.cat([vp, vt], dim=0).repeat_interleave(gqa, dim=1)
        qb = q[off : off + ql].float()
        scores = torch.einsum("qhd,khd->hqk", qb, k_all) * scale
        if softcap > 0.0:
            scores = softcap * torch.tanh(scores / softcap)
        depths = [
            bin(int(ancestor_masks[b, u].item())).count("1") - 1 for u in range(ql)
        ]
        mask = torch.zeros((ql, pl + ql), dtype=torch.bool, device=device)
        for u in range(ql):
            win_min = max(0, pl + depths[u] - win[0]) if win[0] >= 0 else 0
            mask[u, win_min:pl] = True
            for v in range(ql):
                if ((int(ancestor_masks[b, u].item()) >> v) & 1) and (
                    win[0] < 0 or depths[v] >= depths[u] - win[0]
                ):
                    mask[u, pl + v] = True
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ref[off : off + ql] = torch.einsum("hqk,khd->qhd", probs, v_all)
        off += ql

    torch.testing.assert_close(out_2d.float(), ref, atol=2.5e-2, rtol=2e-2)
    torch.testing.assert_close(out_3d.float(), ref, atol=2.5e-2, rtol=2e-2)
    torch.testing.assert_close(out_3d.float(), out_2d.float(), atol=1.5e-2, rtol=1e-2)
    # Short prefix (300 <= 512) uses 1-segment direct store (leaves NaN scratch
    # untouched); long prefix (1300 > 512, effective 700 > 512 under SWA) writes
    # multi-segment scratch.
    assert torch.isnan(segm_max[: q_lens[0]]).all()
    assert torch.isfinite(segm_max[q_lens[0] :, :, 0]).all()


def test_tree_attn_smem_budget_clamps_stages_and_tiles(monkeypatch):
    """SMEM guard keeps Hopper defaults, shrinks tiles, and fails closed on no-fit."""
    from vllm.v1.attention.backends import triton_attn as triton_attn_mod
    from vllm.v1.attention.ops import triton_tree_attention as tree_attn_mod
    from vllm.v1.attention.ops.triton_tree_attention import (
        _estimate_tree_attn_smem_bytes,
        _select_tree_attn_tile_and_stages,
        select_tree_attn_smem_config,
    )

    # Hopper per-block opt-in (227 KiB = 232448 B and 228 KiB = 233472 B):
    # ordinary FP16/BF16 shapes retain unmodified 3-stage defaults.
    for hopper_limit in (232448, 233472):
        assert _select_tree_attn_tile_and_stages(64, 128, 2, hopper_limit) == (
            64,
            None,
        )
        assert _select_tree_attn_tile_and_stages(64, 256, 2, hopper_limit) == (
            32,
            None,
        )
        assert _select_tree_attn_tile_and_stages(32, 512, 2, hopper_limit) == (
            16,
            None,
        )

    # 99 KiB (101376 B, e.g. SM86/SM89/SM120): 3-stage cp.async K/V ring
    # exceeds 99 KiB for (64, 64, D=128) and (32, 32, D=256), clamping stages
    # to 2; wide M=256 shrinks block_kv tile to 32.
    assert _select_tree_attn_tile_and_stages(64, 128, 2, 101376) == (64, 2)
    assert _select_tree_attn_tile_and_stages(32, 256, 2, 101376) == (32, 2)
    bkv_mqa, ns_mqa = _select_tree_attn_tile_and_stages(64, 256, 2, 101376)
    assert (bkv_mqa, ns_mqa) == (32, 2)
    assert _estimate_tree_attn_smem_bytes(64, bkv_mqa, 256, 2, ns_mqa) <= 101376 - 4096

    bkv_shrink, ns_shrink = _select_tree_attn_tile_and_stages(256, 128, 2, 101376)
    assert (bkv_shrink, ns_shrink) == (32, 1)
    assert (
        _estimate_tree_attn_smem_bytes(256, bkv_shrink, 128, 2, ns_shrink)
        <= 101376 - 4096
    )

    # 64 KiB budget: MQA-256 fits at 1 stage; unsupported M=64, D=512 returns None.
    bkv_64, ns_64 = _select_tree_attn_tile_and_stages(64, 256, 2, 65536)
    assert (bkv_64, ns_64) == (32, 1)
    assert _estimate_tree_attn_smem_bytes(64, bkv_64, 256, 2, ns_64) <= 65536 - 4096
    assert _select_tree_attn_tile_and_stages(64, 512, 2, 65536) is None
    assert _select_tree_attn_tile_and_stages(128, 512, 2, 101376) is None
    assert _select_tree_attn_tile_and_stages(16, 128, 2, 8192) is None
    assert select_tree_attn_smem_config(64, 1, 512, 2, 65536) is None

    # validate_spec_tree_verify fails closed at startup when geometry exceeds SMEM.
    impl = triton_attn_mod.TritonAttentionImpl.__new__(
        triton_attn_mod.TritonAttentionImpl
    )
    impl.attn_type = triton_attn_mod.AttentionType.DECODER
    impl._is_per_token_head_quant = False
    impl.kv_cache_dtype = "auto"
    impl.kv_sharing_target_layer_name = None
    impl.sinks = None
    impl.alibi_slopes = None
    impl.chunk_lookback = -1
    impl.num_heads = 64
    impl.num_kv_heads = 1
    impl.head_size = 512
    monkeypatch.setattr(tree_attn_mod, "_device_max_shared_mem_bytes", lambda _: 65536)
    with pytest.raises(ValueError, match="shared-memory budget"):
        impl.validate_spec_tree_verify(
            SimpleNamespace(kv_sharing_target_layer_name=None, use_mm_prefix=False),
            torch.bfloat16,
        )

    # Launch path also fails closed before invoking Triton if called directly.
    monkeypatch.setattr(
        tree_attn_mod, "_resolve_tensor_max_smem_bytes", lambda _t: 65536
    )
    q_big = torch.empty((1, 64, 512), dtype=torch.bfloat16)
    kv_big = torch.empty((1, 1, 512), dtype=torch.bfloat16)
    cache_big = torch.empty((1, 16, 1, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shared-memory budget"):
        tree_attn_mod.triton_dual_plane_tree_attention(
            q_big,
            kv_big,
            kv_big,
            cache_big,
            cache_big,
            torch.empty_like(q_big),
            torch.zeros((1, 1), dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            torch.ones((1, 1), dtype=torch.int64),
            max_query_len=1,
            softmax_scale=512**-0.5,
        )


def test_dp_sync_mixed_tree_verify_falls_back_to_piecewise():
    """Mixed DP tree/ordinary votes share PIECEWISE instead of dropping to Eager."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import dp_utils as dp_mod
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    class _FakeCGManager:
        cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        enable_tree_verify = True
        graphs_ready = True

        def resolve_effective_loras(self, num_active_loras: int) -> int:
            return num_active_loras

        def dispatch(
            self,
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras=0,
            max_query_len=None,
            tree_verify=False,
        ):
            assert uniform_token_count is None and max_query_len is None
            assert tree_verify is False
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.PIECEWISE,
                num_tokens=max(16, num_tokens),
                num_reqs=None,
                num_active_loras=num_active_loras,
            )

    class _FakeDPGroup:
        dead_dp_ranks: set[int] = set()

        def cpu_all_reduce_(self, tensor: torch.Tensor) -> None:
            # Rank 0 runs tree verify (vote=2), rank 1 runs ordinary decode (vote=1).
            tensor[0, 1] = 8
            tensor[1, 1] = 1
            tensor[2, 1] = 1
            tensor[3, 1] = 1
            tensor[4, 1] = 0
            tensor[5, 1] = 8
            tensor[6, 1] = 0
            tensor[7, 1] = 1

    orig_dp = dp_mod.get_dp_group
    orig_skip = dp_mod.should_skip_dp_coordination
    try:
        dp_mod.get_dp_group = lambda: _FakeDPGroup()
        dp_mod.should_skip_dp_coordination = lambda: False
        desc, state = dp_mod.sync_cudagraph_and_dp_padding(
            cudagraph_manager=_FakeCGManager(),
            num_tokens=16,
            num_reqs=1,
            uniform_token_count=16,
            dp_size=2,
            dp_rank=0,
            max_query_len=16,
            tree_verify=True,
        )
    finally:
        dp_mod.get_dp_group = orig_dp
        dp_mod.should_skip_dp_coordination = orig_skip

    assert desc.cg_mode == CUDAGraphMode.PIECEWISE
    assert desc.tree_verify is True
    assert desc.num_tokens == 16
    assert state.eager is False
    assert state.tree_verify is None


def test_dspark_resolve_tree_layout_nested_draft_vocab_size():
    """resolve_tree_layout reads draft_vocab_size from nested dflash_config."""
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    spec = SimpleNamespace(
        dspark_tree_num_drafts=5,
        dspark_tree_beam_widths=(3, 2),
        enable_adaptive_verification=False,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                vocab_size=32000,
                dflash_config={"block_size": 3, "draft_vocab_size": 2},
            )
        ),
    )
    with pytest.raises(ValueError, match="draft_vocab_size=2"):
        DSparkSpeculatorConfig.resolve_tree_layout(spec)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA for Triton tree kernel")
def test_dual_plane_3d_split_kv_varlen_padded_and_universal_scratch_cap(monkeypatch):
    """Varlen FULL graphs with num_reqs_padded == T_cap still use 3D at low B,
    while oversized MQA/64-seg scratch volume cleanly stays in 2D."""
    from vllm.v1.attention.ops import triton_tree_attention as tree_attn_mod

    reduce_calls: list[int] = []
    orig_reduce = tree_attn_mod.reduce_segments

    def _spy_reduce(grid):
        reduce_calls.append(grid[0])
        return orig_reduce[grid]

    class _ReduceProxy:
        def __getitem__(self, grid):
            return _spy_reduce(grid)

    monkeypatch.setattr(tree_attn_mod, "reduce_segments", _ReduceProxy())

    device = torch.device("cuda")
    # Case 1: Varlen FULL graph T_cap=64 (B=4 active * 16 tok, padded to R_pad=64)
    # on Qwen3-8B shape (H_q=32, H_kv=8, D=128, seq_threshold_3D=16, S=16).
    t_cap, r_pad = 64, 64
    h_q, h_kv, head_dim, segs = 32, 8, 128, 16
    q = torch.randn((t_cap, h_q, head_dim), dtype=torch.bfloat16, device=device)
    k_tree = torch.randn((t_cap, h_kv, head_dim), dtype=torch.bfloat16, device=device)
    v_tree = torch.randn((t_cap, h_kv, head_dim), dtype=torch.bfloat16, device=device)
    key_cache = torch.randn(
        (64, 16, h_kv, head_dim), dtype=torch.bfloat16, device=device
    )
    value_cache = torch.randn_like(key_cache)
    out = torch.empty_like(q)
    block_table = torch.zeros((r_pad, 16), dtype=torch.int32, device=device)
    qsl = torch.full((r_pad + 1,), t_cap, dtype=torch.int32, device=device)
    qsl[:5] = torch.tensor([0, 16, 32, 48, 64], dtype=torch.int32, device=device)
    seq_lens = torch.zeros((r_pad,), dtype=torch.int32, device=device)
    seq_lens[:4] = 256
    ancestor_masks = torch.ones((r_pad, 16), dtype=torch.int64, device=device)
    segm_out = torch.empty(
        (t_cap, h_q, segs, head_dim), dtype=torch.float32, device=device
    )
    segm_max = torch.empty((t_cap, h_q, segs), dtype=torch.float32, device=device)
    segm_exp = torch.empty((t_cap, h_q, segs), dtype=torch.float32, device=device)

    tree_attn_mod.triton_dual_plane_tree_attention(
        q,
        k_tree,
        v_tree,
        key_cache,
        value_cache,
        out,
        block_table,
        qsl,
        seq_lens,
        ancestor_masks,
        max_query_len=16,
        softmax_scale=head_dim**-0.5,
        seq_threshold_3D=16,
        num_par_softmax_segments=segs,
        softmax_segm_output=segm_out,
        softmax_segm_max=segm_max,
        softmax_segm_expsum=segm_exp,
    )
    assert reduce_calls == [64], "Varlen FULL graph T=64 (R_pad=64) must activate 3D"

    # Case 2: MQA-256 (H_q=64, H_kv=1, D=256, seq_threshold_3D=128) at T=80
    # exceeds the universal 64 MiB FP32 scratch-element cap (T_cap=64) and stays 2D.
    reduce_calls.clear()
    t_mqa, h_q2, h_kv2, d2 = 80, 64, 1, 256
    q2 = torch.randn((t_mqa, h_q2, d2), dtype=torch.bfloat16, device=device)
    k2 = torch.randn((t_mqa, h_kv2, d2), dtype=torch.bfloat16, device=device)
    v2 = torch.randn((t_mqa, h_kv2, d2), dtype=torch.bfloat16, device=device)
    kc2 = torch.randn((16, 16, h_kv2, d2), dtype=torch.bfloat16, device=device)
    vc2 = torch.randn_like(kc2)
    out2 = torch.empty_like(q2)
    bt2 = torch.zeros((5, 8), dtype=torch.int32, device=device)
    qsl2 = torch.tensor([0, 16, 32, 48, 64, 80], dtype=torch.int32, device=device)
    sl2 = torch.full((5,), 128, dtype=torch.int32, device=device)
    am2 = torch.ones((5, 16), dtype=torch.int64, device=device)
    so2 = torch.empty((t_mqa, h_q2, segs, d2), dtype=torch.float32, device=device)
    sm2 = torch.empty((t_mqa, h_q2, segs), dtype=torch.float32, device=device)
    se2 = torch.empty((t_mqa, h_q2, segs), dtype=torch.float32, device=device)

    tree_attn_mod.triton_dual_plane_tree_attention(
        q2,
        k2,
        v2,
        kc2,
        vc2,
        out2,
        bt2,
        qsl2,
        sl2,
        am2,
        max_query_len=16,
        softmax_scale=d2**-0.5,
        seq_threshold_3D=128,
        num_par_softmax_segments=segs,
        softmax_segm_output=so2,
        softmax_segm_max=sm2,
        softmax_segm_expsum=se2,
    )
    assert reduce_calls == [], "Oversized MQA-256 scratch must stay 2D"


def test_markov_tree_parent_cap_prevents_wide_beam_oom():
    """Wide beam_widths cap carried parents at num_drafts and reject > max."""
    from vllm.v1.worker.gpu.spec_decode.dspark.config import (
        MAX_TREE_DRAFTS,
        DSparkSpeculatorConfig,
        markov_tree_step_specs,
    )

    capped = markov_tree_step_specs((5, 20, 60, 60), max_parents=11)
    assert all(n_par <= 11 and next_beam <= 11 for _, n_par, _, _, next_beam in capped)

    # Wide-beam build produces exact top-11 tree with bounded parent allocations.
    torch.manual_seed(0)
    B, K_blk, V = 2, 5, 64
    base_logits = torch.randn((B, K_blk, V))
    anchor_ids = torch.randint(0, V, (B,))
    emb_w = torch.randn((V, 8)) * 0.1
    bias_w = torch.randn((8, V)) * 0.1
    prop = build_compact_markov_tree(
        base_logits,
        anchor_ids,
        lambda ids: emb_w[ids],
        lambda e: e @ bias_w,
        num_drafts=11,
        beam_widths=(5, 20, 60, 60),
    )
    assert prop.draft_tokens.shape == (B, 11)
    for row in prop.parent_indices.tolist():
        assert row[0] == -1
        for u in range(1, 12):
            assert 0 <= row[u] < u

    # resolve_tree_layout rejects any beam width > MAX_TREE_DRAFTS.
    spec = SimpleNamespace(
        dspark_tree_num_drafts=11,
        dspark_tree_beam_widths=(5, 20, 60, MAX_TREE_DRAFTS + 1),
        enable_adaptive_verification=False,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                vocab_size=32000,
                dflash_config={"block_size": 5, "draft_vocab_size": 32000},
            )
        ),
    )
    with pytest.raises(ValueError, match="MAX_TREE_DRAFTS"):
        DSparkSpeculatorConfig.resolve_tree_layout(spec)


def test_validate_spec_tree_verify_rejects_rswa(monkeypatch):
    """validate_tree_runner_config fails closed on non-CUDA, R-SWA, and DCP > 1."""
    from vllm.platforms import current_platform
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
    from vllm.v1.worker.gpu.spec_decode.tree_core import validate_tree_runner_config

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)

    impl = TritonAttentionImpl.__new__(TritonAttentionImpl)
    impl.attn_type = AttentionType.DECODER
    impl.kv_cache_dtype = "auto"
    impl.kv_sharing_target_layer_name = None
    impl.sinks = None
    impl.alibi_slopes = None
    impl.chunk_lookback = -1
    impl.num_heads = 8
    impl.num_kv_heads = 2
    impl.head_size = 128
    dummy_layer = SimpleNamespace(
        kv_sharing_target_layer_name=None, use_mm_prefix=False
    )
    impl.validate_spec_tree_verify(dummy_layer, torch.bfloat16)

    def _runner_cfg(*, rswa_window=None, dcp_size=1, max_dcp_size=None):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                num_ubatches=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=dcp_size,
                max_dcp_size=dcp_size if max_dcp_size is None else max_dcp_size,
            ),
            kv_transfer_config=None,
            attention_config=SimpleNamespace(use_non_causal=False),
            model_config=SimpleNamespace(rswa_window=rswa_window),
            cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        )

    validate_tree_runner_config(_runner_cfg())
    with pytest.raises(ValueError, match="R-SWA"):
        validate_tree_runner_config(_runner_cfg(rswa_window=1024))
    with pytest.raises(ValueError, match="DCP"):
        validate_tree_runner_config(_runner_cfg(dcp_size=2))
    with pytest.raises(ValueError, match="DCP"):
        validate_tree_runner_config(_runner_cfg(dcp_size=1, max_dcp_size=2))
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    with pytest.raises(ValueError, match="CUDA only"):
        validate_tree_runner_config(_runner_cfg())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flat_q_grid_mixed_prefill_decode_tree_attention_parity():
    """Mixed long-prefill + short-decode triggers FLAT_Q_GRID and matches reference."""
    from vllm.v1.attention.ops.triton_tree_attention import (
        triton_dual_plane_tree_attention,
    )

    torch.manual_seed(42)
    device = torch.device("cuda")
    # Row 0: 192-token prefill (num_q_blks=12 > 4 -> FLAT_Q_GRID=True).
    # Rows 1..4: 8-node branching tree decodes with committed prefix KV.
    qlens = [192, 8, 8, 8, 8]
    prefixes = [32, 48, 64, 16, 80]
    num_reqs = len(qlens)
    total_tokens = sum(qlens)
    num_q_heads, num_kv_heads, head_dim = 8, 2, 64
    block_size = 16
    scale = head_dim**-0.5

    q = torch.randn(
        total_tokens, num_q_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k_tree = torch.randn(
        total_tokens, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    v_tree = torch.randn(
        total_tokens, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
    )

    max_blocks = 16
    num_blocks = num_reqs * max_blocks + 2
    k_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    block_table = torch.arange(
        1, 1 + num_reqs * max_blocks, dtype=torch.int32, device=device
    ).view(num_reqs, max_blocks)

    qsl_cpu = [0] + [int(x) for x in np.cumsum(qlens)]
    qsl = torch.tensor(qsl_cpu, dtype=torch.int32, device=device)
    seq_lens = torch.tensor(
        [p + q_l for p, q_l in zip(prefixes, qlens)], dtype=torch.int32, device=device
    )

    # Branching 8-node tree parents: root 0 -> (1, 2); 1 -> (3, 4); 2 -> (5, 6); 3 -> 7.
    parents = [-1, 0, 0, 1, 1, 2, 2, 3]
    ancestor_tree = []
    for u in range(8):
        m = 0
        cur = u
        while cur >= 0:
            m |= 1 << cur
            cur = parents[cur]
        ancestor_tree.append(m)
    ancestor_masks = torch.zeros((num_reqs, 8), dtype=torch.int64, device=device)
    for b in range(1, num_reqs):
        ancestor_masks[b] = torch.tensor(
            ancestor_tree, dtype=torch.int64, device=device
        )
    for u in range(8):
        ancestor_masks[0, u] = (1 << (u + 1)) - 1

    out = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q,
        k_tree,
        v_tree,
        k_cache,
        v_cache,
        out,
        block_table,
        qsl,
        seq_lens,
        ancestor_masks,
        max_query_len=max(qlens),
        softmax_scale=scale,
    )

    # Exact FP32 PyTorch reference for every request (both long prefill and trees).
    gqa = num_q_heads // num_kv_heads
    for b in range(num_reqs):
        bos, eos = qsl_cpu[b], qsl_cpu[b + 1]
        plen, qlen = prefixes[b], qlens[b]
        # Gather committed prefix KV from paged cache.
        blk_ids = block_table[b, : (plen + block_size - 1) // block_size].long()
        kp = k_cache[blk_ids].reshape(-1, num_kv_heads, head_dim)[:plen]
        vp = v_cache[blk_ids].reshape(-1, num_kv_heads, head_dim)[:plen]
        k_all = torch.cat([kp, k_tree[bos:eos]], dim=0).float()
        v_all = torch.cat([vp, v_tree[bos:eos]], dim=0).float()
        k_all = k_all.repeat_interleave(gqa, dim=1)
        v_all = v_all.repeat_interleave(gqa, dim=1)
        qb = q[bos:eos].float()
        scores = torch.einsum("qhd,khd->hqk", qb, k_all) * scale
        mask = torch.zeros((qlen, plen + qlen), dtype=torch.bool, device=device)
        mask[:, :plen] = True
        if b == 0:
            tril = torch.tril(torch.ones((qlen, qlen), dtype=torch.bool, device=device))
            mask[:, plen:] = tril
        else:
            for u in range(qlen):
                for v in range(qlen):
                    if (ancestor_tree[u] >> v) & 1:
                        mask[u, plen + v] = True
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ref = torch.einsum("hqk,khd->qhd", probs, v_all)
        assert torch.allclose(out[bos:eos].float(), ref, atol=2.5e-2, rtol=2.5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_topk_log_probs_noncontiguous_vocab_stride():
    """_topk_log_probs respects non-unit vocab stride without silent corruption."""
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import _topk_log_probs

    torch.manual_seed(7)
    base = torch.randn(5120, 4, dtype=torch.bfloat16, device="cuda")
    strided = base.t()  # [4, 5120] with stride(1) == 4 != 1
    assert strided.stride(1) != 1
    lp_strided, idx_strided = _topk_log_probs(strided, 5)
    lp_contig, idx_contig = _topk_log_probs(strided.contiguous(), 5)
    assert torch.equal(idx_strided, idx_contig)
    assert torch.allclose(lp_strided, lp_contig, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("vocab", [17, 4096, 4097, 8195])
@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_fused_add_topk_log_probs_parity_and_edges(vocab: int, k: int):
    """Fused base+bias+top-k+LSE matches CPU FP32 reference across edge cases."""
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import _topk_log_probs

    torch.manual_seed(13 + vocab + k)
    base_3d = torch.randn((4, 3, vocab), dtype=torch.bfloat16, device="cuda") * 4.0
    base_step = base_3d[:, 1, :]  # non-contiguous along dim 0
    bias = torch.randn((4, 3, vocab), dtype=torch.bfloat16, device="cuda") * 2.0
    # Row 1: exact tie at top; Row 2: all -inf; Row 3: NaN entry.
    base_step[1, : min(8, vocab)] = 100.0
    bias[1, :, : min(8, vocab)] = 0.0
    bias[2, 0, :] = float("-inf")
    bias[3, 0, 0] = float("nan")

    got_lp, got_idx = _topk_log_probs(bias, k, base_step=base_step)
    ref_lp, ref_idx = _topk_log_probs(bias.cpu(), k, base_step=base_step.cpu())

    assert torch.allclose(got_lp[0].cpu(), ref_lp[0], atol=1e-5, rtol=1e-5)
    for p in range(3):
        assert len(set(got_idx[0, p].tolist())) == k
        # Deterministic lowest-index tie-breaking on row 1.
        assert got_idx[1, p].tolist() == list(range(k))
        assert torch.allclose(got_lp[1, p].cpu(), ref_lp[1, p], atol=1e-5, rtol=1e-5)
    # Non-finite rows emit -inf log-probs with distinct valid indices in [0, vocab).
    for row_i in (2, 3):
        assert torch.isneginf(got_lp[row_i, 0]).all()
        ids = got_idx[row_i, 0].tolist()
        assert len(set(ids)) == k and all(0 <= idx < vocab for idx in ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_add_topk_log_probs_extreme_finite_negatives():
    """Finite logits down to -FLT_MAX strictly beat -inf within and across blocks."""
    import math

    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import _topk_log_probs

    flt_min = torch.finfo(torch.float32).min
    # 1. Single-block [-inf, -FLT_MAX] and [-3.4e38, -3.4e38].
    x = torch.tensor(
        [[float("-inf"), flt_min], [-3.4e38, -3.4e38]],
        dtype=torch.float32,
        device="cuda",
    )
    lp, idx = _topk_log_probs(x, k=1)
    assert idx[:, 0].tolist() == [1, 0]
    assert lp[0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert lp[1, 0].item() == pytest.approx(-math.log(2.0), abs=1e-5)

    # 2. Cross-block: 4096 entries of -inf followed by -FLT_MAX at index 4096.
    x_cross = torch.full((1, 4097), float("-inf"), dtype=torch.float32, device="cuda")
    x_cross[0, 4096] = flt_min
    lp_c, idx_c = _topk_log_probs(x_cross, k=1)
    assert idx_c[0, 0].item() == 4096
    assert lp_c[0, 0].item() == pytest.approx(0.0, abs=1e-6)

    # 3. Fused BF16 base + bias summing below -3.4e38.
    bf16_min = torch.finfo(torch.bfloat16).min
    base = torch.tensor([[bf16_min, bf16_min]], dtype=torch.bfloat16, device="cuda")
    bias = torch.tensor(
        [[[-14.0 * (2.0**116), -13.0 * (2.0**116)]]],
        dtype=torch.bfloat16,
        device="cuda",
    )
    lp_b, idx_b = _topk_log_probs(bias, k=1, base_step=base)
    assert idx_b[0, 0, 0].item() == 1
    assert lp_b[0, 0, 0].item() == pytest.approx(0.0, abs=1e-6)


def _score_candidate_edges_ref(
    topv: torch.Tensor,
    k_ch: int,
    cell_base: int,
    calib_slope: torch.Tensor,
    calib_intercepts: torch.Tensor,
    cell_offset_by_req: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference oracle for tree edge calibration (test-only)."""
    import torch.nn.functional as F

    valid = torch.isfinite(topv)
    log_q = torch.where(valid, topv, torch.full_like(topv, -1.0)).clamp_max(0.0)
    one_minus_q = (-torch.expm1(log_q)).clamp_min(1.0e-38)
    feat = (log_q - torch.log(one_minus_q)).clamp(-12.0, 12.0)
    feat = torch.where(valid, feat, torch.zeros_like(feat))

    ranks = torch.arange(
        cell_base, cell_base + k_ch, dtype=torch.int64, device=topv.device
    )
    if cell_offset_by_req is not None:
        off = cell_offset_by_req.to(torch.int64)
        while off.ndim < topv.ndim:
            off = off.unsqueeze(-1)
        cell_idx = ranks + off
    else:
        cell_idx = ranks
    betas = calib_intercepts[cell_idx]
    if calib_slope.numel() > 1 and cell_offset_by_req is not None:
        bank_idx = (cell_offset_by_req > 0).to(torch.int64)
        slope = calib_slope[bank_idx]
        while slope.ndim < topv.ndim:
            slope = slope.unsqueeze(-1)
    else:
        slope = calib_slope[0] if calib_slope.ndim > 0 else calib_slope
    z = slope * feat + betas
    raw_pred = torch.where(valid, torch.sigmoid(z), torch.full_like(z, 0.5))

    eff_pred = torch.where(valid, raw_pred, torch.zeros_like(raw_pred))
    sib_sum = eff_pred.sum(dim=-1, keepdim=True).clamp_min(1.0)
    pred_simplex = eff_pred / sib_sum
    pred_out = raw_pred
    log_alpha = torch.where(
        sib_sum > 1.0,
        torch.log(pred_simplex.clamp_min(1.0e-38)),
        F.logsigmoid(z),
    ).clamp_max(0.0)
    log_alpha = torch.where(valid, log_alpha, torch.full_like(log_alpha, float("-inf")))
    cells = torch.where(
        valid,
        cell_idx.expand_as(topv).to(torch.int32),
        torch.full_like(topv, -1, dtype=torch.int32),
    )
    return log_alpha, feat, pred_out, cells


def _calibrate_and_permute_tree_ref(
    all_raw_edge_lp: torch.Tensor,
    all_toks: torch.Tensor,
    all_par: torch.Tensor,
    top_pidx: torch.Tensor,
    calib_slope: torch.Tensor,
    calib_intercepts: torch.Tensor,
    step_specs: tuple[tuple[int, int, int, int, int], ...],
    d2t_scatter_index: torch.Tensor | None = None,
    *,
    cell_offset_by_req: torch.Tensor | None = None,
):
    """Exact PyTorch reference oracle for post-selection calibration & permutation."""
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
        _finalize_tree_proposal,
    )
    from vllm.v1.worker.gpu.spec_decode.tree_core import TreeSpecProposal

    B = all_toks.shape[0]
    pool_calib_scores: list[torch.Tensor] = []
    pool_feats: list[torch.Tensor] = []
    pool_preds: list[torch.Tensor] = []
    pool_cells: list[torch.Tensor] = []

    cell_base = 0
    for depth_idx, (_, n_par, k_ch, pool_off, _) in enumerate(step_specs):
        span = n_par * k_ch
        raw_slice = all_raw_edge_lp[:, pool_off : pool_off + span]
        topv = raw_slice if depth_idx == 0 else raw_slice.view(B, n_par, k_ch)
        calib_edge_lp, feat_s, pred_s, cell_s = _score_candidate_edges_ref(
            topv,
            k_ch,
            cell_base,
            calib_slope,
            calib_intercepts,
            cell_offset_by_req=cell_offset_by_req,
        )
        cell_base += k_ch
        if depth_idx == 0:
            cand_calib_lp = calib_edge_lp
        else:
            cum_so_far = torch.cat(pool_calib_scores, dim=1)
            par_idx = all_par[:, pool_off : pool_off + span]
            par_calib_lp = torch.gather(cum_so_far, 1, par_idx)
            cand_calib_lp = torch.minimum(
                par_calib_lp + calib_edge_lp.reshape(B, span), par_calib_lp
            )
            cand_calib_lp = torch.nan_to_num(
                cand_calib_lp,
                nan=float("-inf"),
                neginf=float("-inf"),
                posinf=0.0,
            ).clamp_max(0.0)
        pool_calib_scores.append(cand_calib_lp)
        pool_feats.append(feat_s.reshape(B, span))
        pool_preds.append(pred_s.reshape(B, span))
        pool_cells.append(cell_s.reshape(B, span))

    all_calib_scores = torch.cat(pool_calib_scores, dim=1)
    top_calib_lp = torch.gather(all_calib_scores, 1, top_pidx)
    perm = torch.argsort(-top_calib_lp, dim=-1, stable=True)
    final_pidx = torch.gather(top_pidx, 1, perm)
    final_lp = torch.gather(top_calib_lp, 1, perm)
    prop = _finalize_tree_proposal(
        all_toks, all_par, final_pidx, final_lp, d2t_scatter_index
    )
    return TreeSpecProposal(
        draft_tokens=prop.draft_tokens,
        parent_indices=prop.parent_indices,
        node_scores=prop.node_scores,
        node_features=torch.gather(torch.cat(pool_feats, dim=1), 1, final_pidx),
        node_edge_preds=torch.gather(torch.cat(pool_preds, dim=1), 1, final_pidx),
        node_cell_ids=torch.gather(torch.cat(pool_cells, dim=1), 1, final_pidx),
    )


@requires_cuda
def test_calibrated_tree_physical_permutation_exact_prefix_optimality():
    """Calibrated tree keeps PR-2 set, permutes nodes by survival, stays valid."""
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
        _topk_log_probs,
        build_compact_markov_tree,
        markov_tree_pool_and_cells,
    )

    torch.manual_seed(2026)
    device = torch.device("cuda")
    B, K_blk, V = 3, 4, 32
    beam_widths = (3, 2, 2)
    num_drafts = 8
    _, num_cells = markov_tree_pool_and_cells(beam_widths)
    embed_w = torch.randn((V, 8), device=device) * 0.1
    bias_w = torch.randn((8, V), device=device) * 0.1
    anchor_ids = torch.randint(0, V, (B,), device=device)
    base_logits = torch.randn((B, K_blk, V), device=device) * 2.0
    base_logits[2, 2, :] = float("-inf")

    raw_prop = build_compact_markov_tree(
        base_logits,
        anchor_ids,
        lambda ids: embed_w[ids],
        lambda emb: emb @ bias_w,
        num_drafts=num_drafts,
        beam_widths=beam_widths,
    )
    slope = torch.tensor([0.85], dtype=torch.float32, device=device)
    intercepts = torch.zeros(num_cells, dtype=torch.float32, device=device)
    intercepts[0] = -1.5
    intercepts[1] = 1.2
    calib_prop = build_compact_markov_tree(
        base_logits,
        anchor_ids,
        lambda ids: embed_w[ids],
        lambda emb: emb @ bias_w,
        num_drafts=num_drafts,
        beam_widths=beam_widths,
        calib_slope=slope,
        calib_intercepts=intercepts,
    )
    assert calib_prop.node_scores is not None
    assert calib_prop.node_features is not None
    assert calib_prop.node_edge_preds is not None
    assert calib_prop.node_cell_ids is not None
    assert torch.isfinite(calib_prop.node_scores).all()
    assert torch.isfinite(calib_prop.node_features).all()
    assert torch.isfinite(calib_prop.node_edge_preds).all()

    for b in range(B):
        assert sorted(calib_prop.draft_tokens[b].cpu().tolist()) == sorted(
            raw_prop.draft_tokens[b].cpu().tolist()
        )
        par = calib_prop.parent_indices[b].cpu().tolist()
        assert par[0] == -1
        for u in range(1, num_drafts + 1):
            assert 0 <= par[u] < u, f"Broken closure at b={b}, u={u}: {par}"
        scores = calib_prop.node_scores[b].cpu().tolist()
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1] - 1e-6
        for c, f, p in zip(
            calib_prop.node_cell_ids[b].cpu().tolist(),
            calib_prop.node_features[b].cpu().tolist(),
            calib_prop.node_edge_preds[b].cpu().tolist(),
            strict=True,
        ):
            if c < 0:
                assert f == 0.0 and p == pytest.approx(0.5)

    # BF16 dominant logits [32, 22] give log-odds ~10.0; [32, 18] clamps at 12.0.
    dom_topv, _ = _topk_log_probs(
        torch.tensor([[32.0, 22.0]], dtype=torch.bfloat16, device=device), k=2
    )
    _, dom_feat, _, _ = _score_candidate_edges_ref(
        dom_topv,
        k_ch=2,
        cell_base=0,
        calib_slope=torch.tensor([1.0], dtype=torch.float32, device=device),
        calib_intercepts=torch.zeros(2, dtype=torch.float32, device=device),
    )
    assert dom_feat[0, 0].item() == pytest.approx(10.0, abs=1e-2)
    sat_topv, _ = _topk_log_probs(
        torch.tensor([[32.0, 18.0]], dtype=torch.bfloat16, device=device), k=2
    )
    _, sat_feat, _, _ = _score_candidate_edges_ref(
        sat_topv,
        k_ch=2,
        cell_base=0,
        calib_slope=torch.tensor([1.0], dtype=torch.float32, device=device),
        calib_intercepts=torch.zeros(2, dtype=torch.float32, device=device),
    )
    assert sat_feat[0, 0].item() == pytest.approx(12.0, abs=1e-4)


@requires_cuda
def test_is_cumulative_tree_budget_commit_cost_and_live_timing(monkeypatch):
    """IS_CUMULATIVE budget, tree commit surface, G=0 split, refill guard, EMA."""
    import numpy as np

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.async_utils import StepTimingSample
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av_mod
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
        assign_draft_token_budget,
        build_cost_surface_2d,
    )

    class _DummyTP:
        world_size = 1
        rank_in_group = 0

        def broadcast_object(self, obj, src: int = 0):
            return obj

        def broadcast(self, t, src: int = 0):
            return t

    monkeypatch.setattr(av_mod, "get_tp_group", lambda: _DummyTP())

    device = torch.device("cuda")
    scores = torch.tensor(
        [
            [0.95, 0.85, 0.72, 0.60, 0.40, 0.20],
            [0.50, 0.30, 0.15, 0.08, 0.04, 0.01],
        ],
        dtype=torch.float32,
        device=device,
    )
    idx_mapping = torch.tensor([0, 1], dtype=torch.int64, device=device)
    capacities = torch.tensor([6, 6], dtype=torch.int32, device=device)
    survival = torch.empty(12, dtype=torch.int32, device=device)
    assign_draft_token_budget(
        scores, idx_mapping, capacities, 5, survival, is_cumulative=True
    )
    assert capacities.cpu().tolist() == [4, 1]

    # Build 2D surface with distinct ordinary (tree_verify=False) vs tree verify
    # latencies AND commit timings: commit_ms = 0.2 + 0.02*B + 0.01*A.
    samples = []
    for b, t, a in (
        (1, 1, 0),
        (1, 8, 2),
        (1, 8, 5),
        (8, 8, 0),
        (8, 64, 16),
        (8, 64, 40),
        (16, 16, 0),
        (16, 128, 32),
        (16, 128, 64),
    ):
        is_tree = t > b
        fwd_ms = (1.2 + 0.03 * b) if not is_tree else (2.5 + 0.05 * b + 0.01 * t)
        samples.append(
            StepTimingSample(
                forward_ms=fwd_ms,
                drafter_ms=0.6 + 0.01 * b,
                num_target_tokens=t,
                num_reqs=b,
                full_cudagraph=True,
                context_len=1022,
                skip_drafts=False,
                commit_ms=(0.2 + 0.02 * b + 0.01 * a) if is_tree else 0.0,
                committed_tokens=a,
                tree_verify=is_tree,
            )
        )
    draft_active = np.array([0.6 + 0.01 * b for b in range(17)], dtype=np.float64)
    surface = build_cost_surface_2d(
        samples, draft_active, max_num_reqs=16, cudagraph_limit=128
    )
    assert surface is not None
    assert surface.ordinary_verify_ms is not None
    # G=0 uses un-smeared ordinary decode cost; G>=1 uses tree verify surface.
    v_curve = surface.estimate_verify_ms(8, 8, 4, mean_context_len=1022.0)
    assert v_curve[0] == pytest.approx(1.2 + 0.03 * 8, rel=1e-4)
    assert v_curve[1] >= 2.5 + 0.05 * 8
    # Explicit use_ordinary_zero=False returns tree verify latency even at G=0.
    v_tree_zero = surface.estimate_verify_ms(
        8, 8, 0, mean_context_len=1022.0, use_ordinary_zero=False
    )
    assert v_tree_zero[0] > 2.5
    assert surface.estimate_commit_ms(8, 40) == pytest.approx(
        0.2 + 0.02 * 8 + 0.01 * 40, rel=1e-3
    )

    req_states = SimpleNamespace(
        max_num_reqs=4,
        max_num_batched_tokens=64,
        num_speculative_steps=6,
        device=device,
        req_id_to_index={"r0": 0, "r1": 1},
        num_computed_tokens_np=np.array([1022, 1022, 0, 0], dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.array([10, 10, 0, 0], dtype=np.int32)),
    )
    qsl = torch.zeros(5, dtype=torch.int32, device=device)
    mgr = AdaptiveVerificationManager(
        req_states=req_states,
        query_start_loc=qsl,
        num_bonus_tokens=1,
        max_total_logits=64,
        is_tree_mode=True,
    )
    mgr._cost_surface = surface
    mgr.cost_tables = (draft_active[:5], np.ones(65, dtype=np.float64))
    mgr._stale_confidences[mgr._stale_idx].np[:2].fill(0.0)
    num_toks = mgr.get_num_tokens(
        np.array([7, 7], dtype=np.int32),
        np.array([6, 6], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    assert num_toks == 2
    assert mgr.pending_draft_budget == 0
    ordinary_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=16,
        num_reqs=4,
        max_query_len=7,
        tree_verify=False,
    )
    assert (
        mgr.refill_draft_budget(
            ordinary_desc,
            dp_sync_state=SimpleNamespace(),
            num_tokens=2,
            decode_graph_eligible=True,
        )
        == 2
    )

    class FakeEvent:
        def __init__(self, ms: float):
            self._ms = ms

        def query(self) -> bool:
            return True

        def elapsed_time(self, other: FakeEvent) -> float:
            return other._ms

    mgr._live_step_count = 10
    mgr._kappa_verify = 1.0
    mgr._kappa_commit = 1.0
    mgr._kappa_draft = 1.0
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import _LiveTimingSlot
    from vllm.v1.worker.gpu.spec_decode.verification_plan import (
        ProposalMode,
        VerifyLayout,
    )

    slot = _LiveTimingSlot(
        verify_start=FakeEvent(0.0),  # type: ignore[arg-type]
        verify_end=FakeEvent(20.0),  # type: ignore[arg-type]
        commit_start=FakeEvent(0.0),  # type: ignore[arg-type]
        commit_end=FakeEvent(2.0 * (0.2 + 0.02 * 2 + 0.01 * 10)),  # type: ignore[arg-type]
        draft_start=FakeEvent(0.0),  # type: ignore[arg-type]
        draft_end=FakeEvent(4.0),  # type: ignore[arg-type]
        actual_commit_tokens_cpu=torch.tensor([10], dtype=torch.int32),
        pred_verify_ms=10.0,
        pred_verify_base_ms=10.0,
        pred_verify_ctx_ms=0.0,
        pred_draft_ms=2.0,
        commit_num_reqs=2,
        skipped_drafts=False,
        verify_recorded=True,
        commit_recorded=True,
        armed=True,
        verify_layout=VerifyLayout.TREE,
        proposal_mode=ProposalMode.TREE,
    )
    mgr._poll_live_timing_slot(slot)
    assert mgr._kappa_verify == pytest.approx(1.057, abs=2e-3)
    assert mgr._kappa_commit == pytest.approx(1.057, abs=2e-3)
    assert mgr._kappa_draft == pytest.approx(1.057, abs=2e-3)


@requires_cuda
def test_tree_av_logprobs_unequal_admission_slicing():
    """AV-trimmed tree batches attach device cu_num_logits for exact slicing."""
    from vllm.v1.worker.gpu.spec_decode.tree_core import TreeRejectionSampler

    device = torch.device("cuda")
    vocab = 16
    parents = torch.tensor(
        [[-1, 0, 1, 2], [-1, 0, 0, 2]], dtype=torch.int32, device=device
    )
    input_ids = torch.tensor([9, 5, 3, 7], dtype=torch.int32, device=device)
    logits = torch.full((4, vocab), -10.0, dtype=torch.float32, device=device)
    logits[0, 11] = 10.0
    logits[1, 7] = 10.0
    logits[2, 1] = 10.0
    logits[3, 14] = 10.0

    class _StubSampler:
        compute_nans = False
        logprobs_mode = "raw_logprobs"
        logprob_token_ids_state = None
        req_states = SimpleNamespace(
            prefill_len=SimpleNamespace(
                gpu=torch.tensor([1, 1], dtype=torch.int32, device=device)
            )
        )
        sampling_states = SimpleNamespace(
            max_num_logprobs=2,
            num_logprobs=SimpleNamespace(
                np=[2, 2], gpu=torch.tensor([2, 2], dtype=torch.int32, device=device)
            ),
            logprob_token_ids=None,
        )

        def get_logprobs_dims(self, idx_mapping_np):
            return 2, 0

        def sample(self, lg, *args, return_logprobs=False, **kwargs):
            toks = lg.argmax(dim=-1).to(torch.int64)
            return toks, (lg if return_logprobs else None)

    verifier = TreeRejectionSampler(
        sampler=_StubSampler(),
        max_num_reqs=4,
        num_rows=4,
        device=device,
        enable_adaptive_verification=True,
    )
    batch = SimpleNamespace(
        num_reqs=2,
        input_ids=input_ids,
        positions=torch.tensor([5, 8, 9, 9], dtype=torch.int64, device=device),
        logits_indices=torch.arange(4, dtype=torch.int64, device=device),
        cu_num_logits=torch.tensor([0, 1, 4], dtype=torch.int32, device=device),
        cu_num_logits_np=torch.tensor([0, 4, 8], dtype=torch.int32).numpy(),
        query_start_loc=torch.tensor([0, 1, 4], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([6, 11], dtype=torch.int32, device=device),
        seq_lens_cpu_upper_bound=torch.tensor([6, 11], dtype=torch.int32),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int64, device=device),
        idx_mapping_np=[0, 1],
        expanded_idx_mapping=torch.tensor(
            [0, 1, 1, 1], dtype=torch.int64, device=device
        ),
        expanded_local_pos=torch.tensor([0, 0, 1, 2], dtype=torch.int32, device=device),
        spec_tree_parents=parents,
        spec_tree_path=None,
        spec_tree_path_len=None,
    )
    out = verifier(logits, batch)
    assert out.logprobs_tensors is not None
    lp_cpu = out.logprobs_tensors.to_cpu_nonblocking()
    torch.accelerator.synchronize()
    assert lp_cpu.cu_num_generated_tokens_tensor is not None
    assert lp_cpu.cu_num_generated_tokens_tensor.tolist() == [0, 1, 4]
    lists = lp_cpu.tolists()
    assert lists.cu_num_generated_tokens == [0, 1, 4]
    assert [row[0] for row in lists.slice_request(0, 1).logprob_token_ids] == [11]
    assert [row[0] for row in lists.slice_request(1, 2).logprob_token_ids] == [7, 14]


@requires_cuda
def test_tree_irls_genuine_refit_fp64_parity_strided_slots_and_reset():
    """Branching IRLS refit matches exact dense FP64 solve, handles stride & reset."""
    import numpy as np

    from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
        OnlineAcceptanceEstimator,
    )

    torch.manual_seed(99)
    device = torch.device("cuda")
    batch = 32
    m_drafts = 12
    num_cells = 8
    max_path_len = 6
    max_num_reqs = 64

    parents_list = [-1] + [max(0, (u - 1) // 2) for u in range(1, m_drafts + 1)]
    parents = (
        torch.tensor(parents_list, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .repeat(batch, 1)
        .contiguous()
    )
    path = torch.zeros((batch, max_path_len), dtype=torch.int32, device=device)
    path_len = torch.ones(batch, dtype=torch.int32, device=device)
    for b in range(batch):
        cur = 0
        chain = [0]
        target_depth = b % (max_path_len - 1)
        for _ in range(target_depth):
            children = [u for u in range(1, m_drafts + 1) if parents_list[u] == cur]
            if not children:
                break
            cur = children[b % len(children)]
            chain.append(cur)
        path_len[b] = len(chain)
        path[b, : len(chain)] = torch.tensor(chain, dtype=torch.int32, device=device)

    slots_base = torch.arange(0, batch * 2, 2, dtype=torch.int64, device=device)
    padded_slots = torch.cat(
        [slots_base, torch.tensor([-1, -1], dtype=torch.int64, device=device)]
    )
    strided_buf = torch.full(
        (padded_slots.shape[0] * 3,), -99, dtype=torch.int64, device=device
    )
    strided_buf[::3] = padded_slots
    strided_idx = strided_buf[::3]
    assert strided_idx.stride(0) == 3

    feats = torch.randn((batch + 2, m_drafts), dtype=torch.float32, device=device)
    preds = torch.sigmoid(feats)
    cells = (
        (torch.arange(m_drafts, dtype=torch.int32, device=device) % num_cells)
        .unsqueeze(0)
        .repeat(batch + 2, 1)
        .contiguous()
    )

    gpu_est = OnlineAcceptanceEstimator(
        max_num_reqs=max_num_reqs,
        num_speculative_steps=m_drafts,
        num_cells=num_cells,
        device=device,
        max_path_len=max_path_len,
    )
    slope_ptr = gpu_est.slope.data_ptr()
    intercepts_ptr = gpu_est.intercepts.data_ptr()

    valid_mask = strided_idx >= 0
    valid_slots = strided_idx[valid_mask]
    gpu_est.features[valid_slots] = feats[valid_mask]
    gpu_est.predictions[valid_slots] = preds[valid_mask]
    gpu_est.cell_ids[valid_slots] = cells[valid_mask]
    torch.testing.assert_close(gpu_est.features[slots_base].cpu(), feats[:batch].cpu())
    assert torch.equal(gpu_est.cell_ids[slots_base].cpu(), cells[:batch].cpu())

    gpu_est.clear_slot(1)
    assert torch.all(gpu_est.cell_ids[1] == -1)

    rows = m_drafts + 1
    cu_logits = torch.arange(
        0, (batch + 1) * rows, rows, dtype=torch.int32, device=device
    )
    total_toks = batch * rows
    positions = torch.full((total_toks,), 16, dtype=torch.int64, device=device)
    logits_indices = torch.arange(total_toks, dtype=torch.int64, device=device)
    prefill_len = torch.full((max_num_reqs,), 8, dtype=torch.int32, device=device)

    steps_to_refit = min(
        gpu_est.WARMUP_REFIT_INTERVAL,
        max(
            gpu_est.MIN_OBS_REFIT_STEPS,
            (gpu_est.OBS_REFIT_BUDGET + batch - 1) // batch,
        ),
    )
    pre_steps = steps_to_refit - 1
    for _ in range(pre_steps):
        assert not gpu_est.step_tree(
            slots_base,
            cu_logits,
            parents,
            path,
            path_len,
            positions,
            logits_indices,
            prefill_len,
        )

    assert gpu_est._refits == 0
    # Independent exact Python/FP64 reference accumulation for on-path masking.
    ref_info = np.zeros((num_cells, 3), dtype=np.float64)
    ref_grad = np.zeros((num_cells, 2), dtype=np.float64)
    ref_cnt = np.zeros(num_cells, dtype=np.float64)
    feats_np = feats[:batch].cpu().numpy().astype(np.float64)
    preds_np = preds[:batch].cpu().numpy().astype(np.float64)
    cells_np = cells[:batch].cpu().numpy()
    path_np = path.cpu().numpy()
    plen_np = path_len.cpu().numpy()
    for b in range(batch):
        on_path = {0} | {int(path_np[b, d]) for d in range(1, int(plen_np[b]))}
        for k in range(m_drafts):
            j = k + 1
            if parents_list[j] not in on_path:
                continue
            c = int(cells_np[b, k])
            y = 1.0 if j in on_path else 0.0
            f = feats_np[b, k]
            p = preds_np[b, k]
            w = max(p * (1.0 - p), 1.0e-4)
            r = y - p
            ref_info[c, 0] += w * f * f
            ref_info[c, 1] += w * f
            ref_info[c, 2] += w
            ref_grad[c, 0] += r * f
            ref_grad[c, 1] += r
            ref_cnt[c] += 1.0

    np.testing.assert_allclose(
        gpu_est.counts.cpu().numpy(), ref_cnt * pre_steps, atol=1e-4
    )
    np.testing.assert_allclose(
        gpu_est.info.cpu().numpy(), ref_info * pre_steps, atol=1e-3, rtol=1e-3
    )
    np.testing.assert_allclose(
        gpu_est.grad.cpu().numpy(), ref_grad * pre_steps, atol=1e-3, rtol=1e-3
    )
    assert float(gpu_est.counts.sum().item()) < pre_steps * batch * m_drafts * 0.6

    info_r = ref_info * steps_to_refit
    grad_r = ref_grad * steps_to_refit
    cnt_r = ref_cnt * steps_to_refit
    l2 = gpu_est.TREE_L2
    damp = gpu_est.DAMPING_OBSERVATIONS
    H = np.zeros((1 + num_cells, 1 + num_cells), dtype=np.float64)
    H[0, 0] = info_r[:, 0].sum() + l2
    for c in range(num_cells):
        H[0, c + 1] = info_r[c, 1]
        H[c + 1, 0] = info_r[c, 1]
        H[c + 1, c + 1] = info_r[c, 2] + l2
    g = np.zeros(1 + num_cells, dtype=np.float64)
    g[0] = grad_r[:, 0].sum()
    g[1:] = grad_r[:, 1]
    delta_raw = np.linalg.solve(H, g)
    total_n = cnt_r.sum()
    step_w = float(np.clip(delta_raw[0] * (total_n / (total_n + damp)), -0.5, 0.5))
    exp_slope = float(np.clip(1.0 + step_w, 0.05, 4.0))
    eff_step_w = exp_slope - 1.0
    exp_bias = np.zeros(num_cells, dtype=np.float64)
    for c in range(num_cells):
        sb = (grad_r[c, 1] - info_r[c, 1] * eff_step_w) / (info_r[c, 2] + l2)
        sb *= cnt_r[c] / (cnt_r[c] + damp)
        sb = float(np.clip(sb, -1.0, 1.0))
        exp_bias[c] = float(np.clip(0.0 + sb, -6.0, 4.0))

    assert gpu_est.step_tree(
        slots_base,
        cu_logits,
        parents,
        path,
        path_len,
        positions,
        logits_indices,
        prefill_len,
    )
    assert gpu_est._refits == 1
    assert not np.allclose(gpu_est.intercepts.cpu().numpy(), 0.0)
    assert float(gpu_est.slope.item()) == pytest.approx(exp_slope, abs=1e-4)
    np.testing.assert_allclose(gpu_est.intercepts.cpu().numpy(), exp_bias, atol=1e-4)
    assert float(gpu_est.info.abs().sum().item()) == 0.0
    assert float(gpu_est.grad.abs().sum().item()) == 0.0
    assert float(gpu_est.counts.sum().item()) == 0.0

    gpu_est.reset_state()
    assert gpu_est.slope.data_ptr() == slope_ptr
    assert gpu_est.intercepts.data_ptr() == intercepts_ptr
    assert float(gpu_est.slope.item()) == 1.0
    assert float(gpu_est.intercepts.abs().sum().item()) == 0.0
    assert float(gpu_est.features.abs().sum().item()) == 0.0
    assert torch.all(gpu_est.predictions == 0.5)
    assert torch.all(gpu_est.cell_ids == -1)
    assert gpu_est._steps_since_refit == 0 and gpu_est._refits == 0


def _tp2_tree_irls_worker(rank: int, world_size: int, port: int, result_queue):
    import os

    import torch.distributed as dist

    from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
        OnlineAcceptanceEstimator,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cuda:0")

        class _GlooTPGroup:
            def __init__(self, r: int, ws: int):
                self.rank_in_group = r
                self.world_size = ws

            def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
                tmp = tensor.cpu()
                dist.broadcast(tmp, src=src)
                tensor.copy_(tmp)
                return tensor

        tp = _GlooTPGroup(rank, world_size)
        est = OnlineAcceptanceEstimator(
            max_num_reqs=8,
            num_speculative_steps=4,
            num_cells=4,
            device=device,
            max_path_len=4,
        )
        if rank == 1:
            est.slope.fill_(1.9)
            est.intercepts.fill_(-2.5)
        idx = torch.tensor([0, 1], dtype=torch.int64, device=device)
        feats = torch.tensor(
            [[1.0, -0.5, 0.2, -1.0], [0.8, 0.1, -0.4, 0.5]],
            dtype=torch.float32,
            device=device,
        )
        preds = torch.sigmoid(feats)
        cells = torch.tensor(
            [[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int32, device=device
        )
        est.features[idx] = feats
        est.predictions[idx] = preds
        est.cell_ids[idx] = cells
        parents = torch.tensor(
            [[-1, 0, 0, 1, 2], [-1, 0, 0, 1, 2]], dtype=torch.int32, device=device
        )
        path = torch.tensor(
            [[0, 2, 4, 0], [0, 1, 0, 0]], dtype=torch.int32, device=device
        )
        path_len = torch.tensor([3, 2], dtype=torch.int32, device=device)
        cu_logits = torch.tensor([0, 5, 10], dtype=torch.int32, device=device)
        positions = torch.full((10,), 10, dtype=torch.int64, device=device)
        logits_indices = torch.arange(10, dtype=torch.int64, device=device)
        prefill_len = torch.full((8,), 4, dtype=torch.int32, device=device)
        for _ in range(est.WARMUP_REFIT_INTERVAL):
            est.step_tree(
                idx,
                cu_logits,
                parents,
                path,
                path_len,
                positions,
                logits_indices,
                prefill_len,
                tp_group=tp,
            )
        result_queue.put(
            (rank, est.slope.cpu().tolist(), est.intercepts.cpu().tolist())
        )
    finally:
        dist.destroy_process_group()


@requires_cuda
def test_tree_irls_tp2_refit_broadcast_convergence():
    """TP2 rank-0 refit broadcasts identical (slope, intercepts) to perturbed rank 1."""
    import socket

    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_tp2_tree_irls_worker, args=(2, port, q), nprocs=2, join=True)
    res = dict((r, (s, b)) for r, s, b in (q.get(), q.get()))
    assert res[0] == res[1]
    assert res[0][0] != [1.9] and res[0][1] != [-2.5] * 4


def test_tree_av_dp_probe_voting_probe_cleanup_and_mixed_prefill_planning():
    """Verify DP active-probe voting, ratio=2 target+draft cleanup sentinels,
    extensible committed-capacity probe gating, and mixed-prefill draft zeroing."""
    import numpy as np

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
    from vllm.v1.worker.gpu import dp_utils
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
        CostSurface2D,
    )

    class _StubCgm:
        graphs_ready = True

        def resolve_effective_loras(self, num_active_loras: int) -> int:
            return num_active_loras

        def dispatch(self, num_reqs, num_tokens, uniform_token_count, **kwargs):
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                uniform_token_count=uniform_token_count,
                tree_verify=bool(kwargs.get("tree_verify", False)),
            )

    class _StubDPGroup:
        dead_dp_ranks = set()

        def cpu_all_reduce_(self, tensor):
            tensor[:, 1] = tensor[:, 0]

    orig_dp = dp_utils.get_dp_group
    orig_skip = dp_utils.should_skip_dp_coordination
    try:
        dp_utils.get_dp_group = lambda: _StubDPGroup()
        dp_utils.should_skip_dp_coordination = lambda: False
        desc_active, sync_active = dp_utils.sync_cudagraph_and_dp_padding(
            _StubCgm(),
            num_reqs=1,
            num_tokens=12,
            uniform_token_count=12,
            dp_size=2,
            dp_rank=0,
            tree_verify=True,
            is_dp_idle=False,
        )
        assert desc_active.tree_verify is True
        assert sync_active is not None and sync_active.tree_verify is True

        class _PiecewiseCgm:
            graphs_ready = True

            def resolve_effective_loras(self, num_active_loras: int) -> int:
                return num_active_loras

            def dispatch(self, num_reqs, num_tokens, uniform_token_count, **kwargs):
                return BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.PIECEWISE,
                    num_tokens=num_tokens,
                    num_reqs=num_reqs,
                    uniform_token_count=uniform_token_count,
                    tree_verify=False,
                )

        desc_pw, sync_pw = dp_utils.sync_cudagraph_and_dp_padding(
            _PiecewiseCgm(),
            num_reqs=2,
            num_tokens=24,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            tree_verify=True,
            is_dp_idle=False,
        )
        assert desc_pw.cg_mode == CUDAGraphMode.PIECEWISE
        assert desc_pw.tree_verify is False
        assert sync_pw is not None and sync_pw.tree_verify is True
    finally:
        dp_utils.get_dp_group = orig_dp
        dp_utils.should_skip_dp_coordination = orig_skip

    from vllm.v1.worker.gpu.async_utils import StepTimingCollector

    stc = StepTimingCollector()
    with stc.collect() as collected:
        stc.discard()
        stc.forward_end()
        stc.drafter_start()
        stc.drafter_end()
    assert collected == []

    from vllm.v1.worker.gpu import model_runner as mr_mod

    spec_32 = AttentionSpec(
        block_size=32, num_kv_heads=2, head_size=4, dtype=torch.float32
    )
    t_grp = SimpleNamespace(kv_cache_spec=spec_32, layer_names=["target_l0"])
    d_grp = SimpleNamespace(kv_cache_spec=spec_32, layer_names=["draft_l0"])
    zeroer_calls: list[tuple[list, list[int], int, list[int]]] = []

    class _SpyZeroer:
        def __init__(
            self,
            device,
            *,
            attn_groups_iter,
            kernel_block_sizes,
            static_forward_context,
            num_blocks,
        ):
            self._groups = list(attn_groups_iter)
            self._kbs = list(kernel_block_sizes)
            self._num_blocks = num_blocks

        def zero_block_ids(self, block_ids: list[int]) -> None:
            zeroer_calls.append(
                (self._groups, self._kbs, self._num_blocks, list(block_ids))
            )

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.device = torch.device("cpu")
    runner.kv_block_zeroer = None
    runner.extensible_kv_cache = SimpleNamespace(num_committed_blocks=4)
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(max_dcp_size=1)
    )
    runner.kv_cache_config = SimpleNamespace(
        num_blocks=8,
        kv_cache_groups=[
            KVCacheGroup({"target_l0": spec_32}, FullAttentionManager.config(), 32)
        ],
        num_blocks_per_group=lambda n: [n],
    )
    runner.kernel_block_sizes = [16]
    runner.max_model_len = 64
    runner.block_tables = SimpleNamespace(
        input_block_tables=[torch.zeros((4, 8), dtype=torch.int32)],
        block_sizes=[16],
        _slot_mapping_enabled=[True],
    )
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    runner.attn_groups = [[t_grp]]
    draft_spec = DFlashSpeculator.__new__(DFlashSpeculator)
    draft_spec.attn_groups = [[d_grp]]
    draft_spec.draft_attn_layer_names = set()
    draft_spec.num_query_per_req = 0
    runner.speculator = draft_spec
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    assert not runner._can_stage_dummy_writable_blocks(2, 4, 14)
    assert runner._can_stage_dummy_writable_blocks(1, 4, 0)

    orig_zeroer = mr_mod.KVBlockZeroer
    try:
        mr_mod.KVBlockZeroer = _SpyZeroer
        runner._zero_probe_blocks(1, 6)
        assert len(zeroer_calls) == 1
        groups_seen, kbs_seen, total_seen, ids_seen = zeroer_calls[0]
        assert groups_seen == [t_grp, d_grp]
        assert kbs_seen == [16]
        assert total_seen == 8
        assert ids_seen == [1, 2, 3]
        installed_ids: list[list[int]] = []
        runner.kv_block_zeroer = SimpleNamespace(
            zero_block_ids=lambda ids: installed_ids.append(list(ids))
        )
        runner._zero_probe_blocks(1, 3)
        assert installed_ids == []
        assert len(zeroer_calls) == 2
        assert zeroer_calls[1][0] == [t_grp, d_grp]
        assert zeroer_calls[1][3] == [1, 2]
    finally:
        mr_mod.KVBlockZeroer = orig_zeroer

    from vllm.v1.worker.gpu.input_batch import (
        InputBatch,
        InputBuffers,
    )
    from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
        set_dummy_probe_context,
    )

    spec_16 = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=4, dtype=torch.float32
    )
    het_bufs = InputBuffers(
        max_num_reqs=4, max_num_tokens=16, device=torch.device("cpu")
    )
    bt_zero = torch.zeros((4, 8), dtype=torch.int32)
    bt_zero_tables = SimpleNamespace(
        input_block_tables=[bt_zero],
        block_sizes=[16],
        _slot_mapping_enabled=[True],
    )
    grp_16 = [KVCacheGroup({"t0": spec_16}, FullAttentionManager.config(), 16)]
    batch_zero = InputBatch.make_dummy(
        num_reqs=2, num_tokens=8, input_buffers=het_bufs, is_padding=False
    )
    eff_z, touched_z = set_dummy_probe_context(
        batch_zero,
        bt_zero_tables,
        context_len=0,
        num_kv_blocks_per_group=[5],
        max_model_len=64,
        kv_cache_groups=grp_16,
        avoid_null_block=True,
    )
    assert eff_z == 0 and touched_z == 3
    assert bt_zero[:2, 0].tolist() == [1, 2]
    bt_small = torch.zeros((4, 8), dtype=torch.int32)
    bt_small_tables = SimpleNamespace(
        input_block_tables=[bt_small],
        block_sizes=[16],
        _slot_mapping_enabled=[True],
    )
    batch_small = InputBatch.make_dummy(
        num_reqs=2, num_tokens=8, input_buffers=het_bufs, is_padding=False
    )
    assert set_dummy_probe_context(
        batch_small,
        bt_small_tables,
        context_len=14,
        num_kv_blocks_per_group=[2],
        max_model_len=64,
        kv_cache_groups=grp_16,
        avoid_null_block=True,
    ) == (0, -1)
    assert torch.count_nonzero(bt_small).item() == 0

    bt_het_t = torch.zeros((4, 8), dtype=torch.int32)
    bt_het_d = torch.zeros((4, 8), dtype=torch.int32)
    het_zeroed: list[list[int]] = []
    het_runner = GPUModelRunner.__new__(GPUModelRunner)
    het_runner.device = torch.device("cpu")
    het_runner.speculator = None
    het_runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(max_dcp_size=1)
    )
    het_runner.kv_block_zeroer = SimpleNamespace(
        zero_block_ids=lambda ids: het_zeroed.append(list(ids))
    )
    het_runner.extensible_kv_cache = None
    het_runner.max_model_len = 128
    het_runner.kv_cache_config = SimpleNamespace(
        num_blocks=12,
        kv_cache_groups=[
            KVCacheGroup({"ht0": spec_16}, FullAttentionManager.config(), 16),
            KVCacheGroup({"hd0": spec_32}, FullAttentionManager.config(), 32),
        ],
        num_blocks_per_group=lambda n: [n, n],
    )
    het_runner.block_tables = SimpleNamespace(
        input_block_tables=[bt_het_t, bt_het_d],
        block_sizes=[16, 32],
        _slot_mapping_enabled=[True, True],
    )
    # 12 blocks leaves 11 usable blocks < 8 (ht0) + 4 (hd0) needed for disjoint
    # write + visible-prefix pages across both requests.
    assert not het_runner._can_stage_dummy_writable_blocks(
        2, 4, 46, extra_write_tokens=7
    )
    het_runner.kv_cache_config.num_blocks = 13
    assert het_runner._can_stage_dummy_writable_blocks(2, 4, 46, extra_write_tokens=7)
    het_batch = InputBatch.make_dummy(
        num_reqs=2,
        num_tokens=8,
        input_buffers=het_bufs,
        max_query_len=12,
        is_padding=False,
    )
    het_ranges: dict[int, int] = {}
    eff_het, touched_het = set_dummy_probe_context(
        het_batch,
        het_runner.block_tables,
        context_len=46,
        num_kv_blocks_per_group=[13, 13],
        max_model_len=128,
        kv_cache_groups=het_runner.kv_cache_config.kv_cache_groups,
        avoid_null_block=True,
        extra_write_tokens=7,
        touched_pool0_ranges=het_ranges,
    )
    # 12 usable blocks split proportionally 4:2 -> ht0 [1, 9), hd0 [9, 13).
    assert eff_het == 46 and touched_het > 0
    ht_writes = bt_het_t[:2, 2:4].flatten().tolist()
    hd_writes = bt_het_d[:2, 1:2].flatten().tolist()
    ht_pref = bt_het_t[:2, :2].flatten().tolist()
    hd_pref = bt_het_d[:2, :1].flatten().tolist()
    assert len(set(ht_writes)) == 4 and 0 not in ht_writes
    assert len(set(hd_writes)) == 2 and 0 not in hd_writes
    assert len(set(ht_pref)) == 4 and set(ht_pref).isdisjoint(ht_writes)
    assert len(set(hd_pref)) == 2 and set(hd_pref).isdisjoint(hd_writes)
    assert set(bt_het_t[:2, :4].flatten().tolist()).isdisjoint(
        set(bt_het_d[:2, :2].flatten().tolist())
    )
    het_runner._zero_probe_blocks(1, touched_het, ranges=dict(het_ranges))
    assert het_zeroed == [sorted(ht_writes + hd_writes)]

    mgr = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    mgr._init_runtime_state(is_tp_rank_0=True, is_tree_mode=True)
    mgr.num_speculative_steps = 3
    mgr.num_bonus_tokens = 1
    mgr._max_total_logits = 64
    mgr._available_draft_slots = np.full(2, 3, dtype=np.int32)
    mgr._stale_idx = 0
    mgr._stale_synced = [True]
    mgr._gpu_confidence_observed = np.ones(2, dtype=np.bool_)
    mgr._stale_observed = [np.ones(2, dtype=np.bool_)]
    mgr._gpu_valid_steps = np.full(2, 3, dtype=np.int32)
    mgr._stale_valid_steps = [np.full(2, 3, dtype=np.int32)]
    mgr._stale_confidences = [
        SimpleNamespace(
            np=np.array(
                [[1.0, 1.0, 1.0], [0.9, 0.2, 0.1]],
                dtype=np.float32,
            )
        )
    ]
    mgr.req_states = SimpleNamespace(
        req_id_to_index={"prefill_req": 0, "decode_req": 1},
        num_computed_tokens_np=np.array([4, 10], dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.array([6, 6], dtype=np.int32)),
    )
    mgr._cost_surface = CostSurface2D(
        req_grid=np.array([2], dtype=np.int64),
        token_grid=np.array([3, 4, 5, 6], dtype=np.int64),
        base_grid_ms=np.array([[1.0, 1.05, 5.0, 9.0]], dtype=np.float64),
        ref_context_len=0.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.array([0.0, 0.2, 0.2], dtype=np.float64),
        draft_skip_ms=np.zeros(3, dtype=np.float64),
        cudagraph_limit=64,
    )
    mgr.cost_tables = (
        mgr._cost_surface.draft_active_ms,
        np.array([0.0, 0.5, 0.8, 1.0, 1.05, 5.0, 9.0], dtype=np.float64),
    )

    from dataclasses import replace

    total_toks = mgr.get_num_tokens(
        np.array([4, 3], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    bb = mgr._batch_budget
    assert bb is not None
    assert bb.eligible_drafts.tolist() == [0, 2]
    assert bb.raw_total_drafts == 4
    assert bb.draft_budget == 1
    assert total_toks == (2 + 1) + 1

    mgr._cost_surface = replace(mgr._cost_surface, commit_per_tok_ms=0.20)
    mgr.get_num_tokens(
        np.array([4, 3], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    assert mgr._batch_budget is not None and mgr._batch_budget.draft_budget == 1

    mgr._cost_surface = replace(mgr._cost_surface, commit_per_tok_ms=0.25)
    mgr.get_num_tokens(
        np.array([4, 3], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    assert mgr._batch_budget is not None and mgr._batch_budget.draft_budget == 0


@requires_cuda
@pytest.mark.parametrize(
    ("widths", "num_drafts", "use_d2t"),
    [
        ((3, 3, 2, 2, 2), 1, False),
        ((3, 3, 2, 2, 2), 11, False),
        ((3, 3, 2, 2, 2), 15, True),
        ((4, 4, 4, 4, 4), 62, True),
    ],
)
def test_fused_tree_calibration_kernel_differential_parity(widths, num_drafts, use_d2t):
    """Fused Triton calibration kernel matches exact PyTorch oracle across M=1..62."""
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
        MAX_FUSED_TREE_AV_POOL_SIZE,
        _calibrate_and_permute_tree_triton,
        markov_tree_pool_and_cells,
        markov_tree_step_specs,
    )

    device = torch.device("cuda")
    torch.manual_seed(42)
    step_specs = markov_tree_step_specs(widths)
    p_total, num_cells = markov_tree_pool_and_cells(widths)
    B = 4

    all_par = torch.full((B, p_total), -1, dtype=torch.int64, device=device)
    for depth_idx, (_, n_par, k_ch, pool_off, _) in enumerate(step_specs):
        if depth_idx == 0:
            continue
        prev_off = step_specs[depth_idx - 1][3]
        par_ids = torch.arange(prev_off, prev_off + n_par, device=device)
        all_par[:, pool_off : pool_off + n_par * k_ch] = (
            par_ids.unsqueeze(-1).expand(n_par, k_ch).reshape(1, -1)
        )

    all_toks = torch.randint(0, 64, (B, p_total), dtype=torch.int64, device=device)
    all_raw = -torch.rand((B, p_total), dtype=torch.float32, device=device) * 3.0 - 0.01
    all_raw[0, :4] = torch.tensor([-1e-5, -1e-5, -0.5, -2.0], device=device)
    all_raw[1, 1] = float("-inf")
    all_raw[1, 3] = float("nan")
    c0 = step_specs[0][2]
    all_raw[2, :c0] = float("-inf")
    all_raw[3, 0] = -105.0
    all_raw[3, 1] = -104.0

    topo_edge = torch.nan_to_num(
        all_raw, nan=float("-inf"), neginf=float("-inf"), posinf=0.0
    ).clamp_max(0.0)
    topo_cum = topo_edge.clone()
    for depth_idx, (_, n_par, k_ch, pool_off, _) in enumerate(step_specs):
        if depth_idx == 0:
            continue
        span = n_par * k_ch
        par_lp = torch.gather(topo_cum, 1, all_par[:, pool_off : pool_off + span])
        topo_cum[:, pool_off : pool_off + span] = torch.minimum(
            par_lp + topo_edge[:, pool_off : pool_off + span], par_lp
        )
    top_pidx = torch.argsort(-topo_cum, dim=-1, stable=True)[:, :num_drafts]
    assert top_pidx.stride(0) == p_total

    slope = torch.tensor([1.15], dtype=torch.float32, device=device)
    intercepts = torch.linspace(
        -0.8, 0.9, num_cells, dtype=torch.float32, device=device
    )
    d2t = (
        torch.arange(1000, 1064, dtype=torch.int64, device=device) if use_d2t else None
    )

    ref = _calibrate_and_permute_tree_ref(
        all_raw, all_toks, all_par, top_pidx, slope, intercepts, step_specs, d2t
    )
    assert p_total <= MAX_FUSED_TREE_AV_POOL_SIZE
    out_toks = torch.empty((B, num_drafts + 3), dtype=torch.int32, device=device)[
        :, :num_drafts
    ]
    out_pars = torch.empty((B, num_drafts + 4), dtype=torch.int32, device=device)[
        :, : num_drafts + 1
    ]
    out_scores = torch.empty((B, num_drafts + 2), dtype=torch.float32, device=device)[
        :, :num_drafts
    ]
    got = _calibrate_and_permute_tree_triton(
        all_raw,
        all_toks,
        all_par,
        top_pidx,
        slope,
        intercepts,
        widths,
        d2t,
        out_draft_tokens=out_toks,
        out_parents=out_pars,
        out_node_scores=out_scores,
    )
    assert got.draft_tokens.data_ptr() == out_toks.data_ptr()
    assert torch.equal(got.draft_tokens.to(torch.int64), ref.draft_tokens)
    assert torch.equal(got.parent_indices, ref.parent_indices)
    assert torch.equal(got.node_cell_ids, ref.node_cell_ids)
    assert torch.allclose(got.node_scores, ref.node_scores, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got.node_features, ref.node_features, atol=1e-4, rtol=1e-4)
    assert torch.allclose(
        got.node_edge_preds, ref.node_edge_preds, atol=1e-5, rtol=1e-5
    )


@requires_cuda
def test_fused_tree_calibration_finite_endpoint_underflow_and_p64_cap():
    """Verify extreme BF16/FP32 boundaries and explicit pool_size > 64 rejection."""
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
        _calibrate_and_permute_tree_triton,
        _topk_log_probs,
        build_compact_markov_tree,
        markov_tree_pool_and_cells,
        markov_tree_step_specs,
    )

    device = torch.device("cuda")
    m_min = torch.finfo(torch.bfloat16).min

    widths_s = (2,)
    _, n_cells_s = markov_tree_pool_and_cells(widths_s)
    slope_s = torch.tensor([0.5], dtype=torch.float32, device=device)
    beta_s = torch.zeros((n_cells_s,), dtype=torch.float32, device=device)
    base_bf16 = torch.tensor(
        [[[0.0, m_min], [m_min, 0.0]]], dtype=torch.bfloat16, device=device
    )
    prop_bf16 = build_compact_markov_tree(
        base_bf16,
        torch.zeros((1,), dtype=torch.int64, device=device),
        lambda ids: torch.zeros((ids.shape[0], 4), dtype=torch.bfloat16, device=device),
        lambda emb: torch.zeros((emb.shape[0], 2), dtype=torch.bfloat16, device=device),
        num_drafts=3,
        beam_widths=widths_s,
        calib_slope=slope_s,
        calib_intercepts=beta_s,
    )
    pars_bf16 = prop_bf16.parent_indices[0].cpu().tolist()
    toks_bf16 = prop_bf16.draft_tokens[0].cpu().tolist()
    root_children = [toks_bf16[u - 1] for u in range(1, 4) if pars_bf16[u] == 0]
    assert sorted(root_children) == [0, 1]

    row_bf16 = torch.tensor([[1.125e36, m_min]], dtype=torch.bfloat16, device=device)
    topv_end, _ = _topk_log_probs(row_bf16, 2)
    assert torch.isfinite(topv_end[0, 1]) and float(topv_end[0, 1].item()) < -3.4e38
    specs_s = markov_tree_step_specs(widths_s)
    p_s = markov_tree_pool_and_cells(widths_s)[0]
    all_raw_end = torch.full((1, p_s), -1.0, dtype=torch.float32, device=device)
    all_raw_end[0, :2] = topv_end[0]
    all_toks_end = torch.arange(p_s, dtype=torch.int64, device=device).unsqueeze(0)
    all_par_end = torch.tensor([[-1, -1, 0, 0, 1, 1]], dtype=torch.int64, device=device)
    top_pidx_end = torch.tensor([[0, 1, 2]], dtype=torch.int64, device=device)
    slope_end = torch.tensor([0.05], dtype=torch.float32, device=device)
    beta_end = torch.zeros((n_cells_s,), dtype=torch.float32, device=device)
    ref_end = _calibrate_and_permute_tree_ref(
        all_raw_end,
        all_toks_end,
        all_par_end,
        top_pidx_end,
        slope_end,
        beta_end,
        specs_s,
    )
    got_end = _calibrate_and_permute_tree_triton(
        all_raw_end,
        all_toks_end,
        all_par_end,
        top_pidx_end,
        slope_end,
        beta_end,
        widths_s,
    )
    assert torch.equal(got_end.draft_tokens, ref_end.draft_tokens)
    assert torch.equal(got_end.parent_indices, ref_end.parent_indices)
    assert torch.allclose(got_end.node_scores, ref_end.node_scores, atol=1e-5)

    all_raw_uf = torch.full((1, p_s), -1.0, dtype=torch.float32, device=device)
    all_toks_uf = torch.tensor(
        [[10, 20, 30, 40, 50, 60]], dtype=torch.int64, device=device
    )
    beta_uf = torch.tensor(
        [-104.5, -103.5, -5.0, -5.0], dtype=torch.float32, device=device
    )
    top_pidx_uf = torch.tensor([[0, 1]], dtype=torch.int64, device=device)
    got_uf = _calibrate_and_permute_tree_triton(
        all_raw_uf,
        all_toks_uf,
        all_par_end,
        top_pidx_uf,
        torch.tensor([1.0], device=device),
        beta_uf,
        widths_s,
    )
    assert got_uf.draft_tokens[0].tolist() == [20, 10]
    assert torch.all(got_uf.node_scores == 0.0)

    # Calibrated build explicitly rejects pool_size > 64 (Fixed-Tree still allows it).
    widths_95 = (5, 5, 5, 5, 5, 5)
    p_95, n_cells_95 = markov_tree_pool_and_cells(widths_95)
    assert p_95 == 95
    base_95 = torch.randn((2, 7, 32), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="pool_size <= 64"):
        build_compact_markov_tree(
            base_95,
            torch.zeros((2,), dtype=torch.int64, device=device),
            lambda ids: torch.zeros(
                (ids.shape[0], 4), dtype=torch.bfloat16, device=device
            ),
            lambda emb: torch.zeros(
                (emb.shape[0], 32), dtype=torch.bfloat16, device=device
            ),
            num_drafts=62,
            beam_widths=widths_95,
            calib_slope=torch.tensor([1.1], device=device),
            calib_intercepts=torch.zeros(n_cells_95, device=device),
        )


@requires_cuda
def test_fused_tree_calibration_cudagraph_live_refit_and_padded_replay():
    """CUDA-graph-captured fused calibration reads live in-place refit weights."""
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
        build_compact_markov_tree,
        markov_tree_pool_and_cells,
    )

    device = torch.device("cuda")
    torch.manual_seed(7)
    widths = (3, 3, 2, 2, 2)
    num_drafts = 15
    _, num_cells = markov_tree_pool_and_cells(widths)
    B_pad, K_blk, V, H = 4, len(widths) + 1, 32, 16

    embed_w = torch.randn((V, H), dtype=torch.float32, device=device) * 0.1
    bias_w = torch.randn((H, V), dtype=torch.float32, device=device) * 0.1
    base_logits = torch.randn((B_pad, K_blk, V), dtype=torch.float32, device=device)
    anchor_ids = torch.randint(0, V, (B_pad,), dtype=torch.int64, device=device)
    slope = torch.tensor([1.0], dtype=torch.float32, device=device)
    intercepts = torch.zeros(num_cells, dtype=torch.float32, device=device)

    out_toks = torch.empty((B_pad, num_drafts), dtype=torch.int32, device=device)
    out_pars = torch.empty((B_pad, num_drafts + 1), dtype=torch.int32, device=device)
    out_scores = torch.empty((B_pad, num_drafts), dtype=torch.float32, device=device)
    out_feats = torch.empty((B_pad, num_drafts), dtype=torch.float32, device=device)
    out_preds = torch.empty((B_pad, num_drafts), dtype=torch.float32, device=device)
    out_cells = torch.empty((B_pad, num_drafts), dtype=torch.int32, device=device)

    def run_once():
        return build_compact_markov_tree(
            base_logits,
            anchor_ids,
            lambda ids: embed_w[ids],
            lambda emb: emb @ bias_w,
            num_drafts=num_drafts,
            beam_widths=widths,
            calib_slope=slope,
            calib_intercepts=intercepts,
            out_draft_tokens=out_toks,
            out_parents=out_pars,
            out_node_scores=out_scores,
            out_node_features=out_feats,
            out_node_edge_preds=out_preds,
            out_node_cell_ids=out_cells,
        )

    run_once()
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_once()

    g.replay()
    torch.accelerator.synchronize()
    scores_before = out_scores[:2].clone()
    preds_before = out_preds[:2].clone()

    slope.fill_(1.8)
    intercepts.fill_(-1.5)
    g.replay()
    torch.accelerator.synchronize()
    assert not torch.allclose(out_scores[:2], scores_before)
    assert not torch.allclose(out_preds[:2], preds_before)

    eager = build_compact_markov_tree(
        base_logits,
        anchor_ids,
        lambda ids: embed_w[ids],
        lambda emb: emb @ bias_w,
        num_drafts=num_drafts,
        beam_widths=widths,
        calib_slope=slope,
        calib_intercepts=intercepts,
    )
    assert torch.equal(out_toks.to(torch.int64), eager.draft_tokens)
    assert torch.equal(out_pars, eager.parent_indices)
    assert torch.equal(out_cells, eager.node_cell_ids)
    assert torch.allclose(out_scores, eager.node_scores, atol=1e-5, rtol=1e-5)


@requires_cuda
def test_tree_estimator_temperature_regime_isolation_and_obs_budget():
    """Greedy/stochastic cells stay isolated and obs-budget refit triggers cleanly."""
    from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
        OnlineAcceptanceEstimator,
    )
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
        build_compact_markov_tree,
        markov_tree_pool_and_cells,
    )

    torch.manual_seed(77)
    device = torch.device("cuda")
    widths = (3, 2, 2)
    _, base_cells = markov_tree_pool_and_cells(widths)
    num_drafts = 8
    B, K_blk, V = 2, 4, 32
    embed_w = torch.randn((V, 8), device=device) * 0.1
    bias_w = torch.randn((8, V), device=device) * 0.1
    anchor_ids = torch.randint(0, V, (B,), device=device)
    base_logits = torch.randn((B, K_blk, V), device=device) * 2.0

    slope = torch.tensor([0.9], dtype=torch.float32, device=device)
    intercepts = torch.zeros(2 * base_cells, dtype=torch.float32, device=device)
    intercepts[:base_cells] = 0.5
    intercepts[base_cells:] = -1.2
    temps = torch.tensor([0.0, 1.0], dtype=torch.float32, device=device)

    prop = build_compact_markov_tree(
        base_logits,
        anchor_ids,
        lambda ids: embed_w[ids],
        lambda emb: emb @ bias_w,
        num_drafts=num_drafts,
        beam_widths=widths,
        calib_slope=slope,
        calib_intercepts=intercepts,
        temperature_by_state=temps,
        base_num_cells=base_cells,
    )
    assert prop.node_cell_ids is not None
    assert int(prop.node_cell_ids[0].max().item()) < base_cells
    assert int(prop.node_cell_ids[1].min().item()) >= base_cells
    assert float(prop.node_scores[0].mean().item()) > float(
        prop.node_scores[1].mean().item()
    )

    est = OnlineAcceptanceEstimator(
        max_num_reqs=64,
        num_speculative_steps=num_drafts,
        num_cells=2 * base_cells,
        device=device,
        max_path_len=K_blk + 1,
    )
    slots = torch.arange(32, dtype=torch.int32, device=device)
    cu = torch.arange(
        0, 33 * (num_drafts + 1), num_drafts + 1, dtype=torch.int32, device=device
    )
    pars = (
        torch.arange(-1, num_drafts, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .repeat(32, 1)
    )
    path = torch.zeros((32, K_blk + 1), dtype=torch.int32, device=device)
    plen = torch.ones((32,), dtype=torch.int32, device=device)
    pos = torch.full((32 * (num_drafts + 1),), 16, dtype=torch.int64, device=device)
    lidx = torch.arange(32 * (num_drafts + 1), dtype=torch.int64, device=device)
    pref = torch.full((64,), 8, dtype=torch.int32, device=device)
    est.features[slots] = 1.0
    est.predictions[slots] = 0.7
    est.cell_ids[slots] = base_cells
    for _ in range(7):
        assert not est.step_tree(slots, cu, pars, path, plen, pos, lidx, pref)
    assert est.step_tree(slots, cu, pars, path, plen, pos, lidx, pref)
    assert float(est.intercepts[:base_cells].abs().max().item()) == 0.0
    assert float(est.intercepts[base_cells].item()) < 0.0

    est._refits = est.WARMUP_REFITS
    steady_steps = est.OBS_REFIT_BUDGET_STEADY // 32
    for _ in range(steady_steps - 1):
        assert not est.step_tree(slots, cu, pars, path, plen, pos, lidx, pref)
    assert est.step_tree(slots, cu, pars, path, plen, pos, lidx, pref)


def test_commit_model_two_point_fit_and_l0_large_page_size(monkeypatch):
    """2-point commit fit retains slope and L0 anchor stays well below L1."""
    from vllm.v1.worker.gpu.async_utils import StepTimingSample
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av_mod
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )
    from vllm.v1.worker.gpu.spec_decode.cost_surface import (
        _fit_nonnegative_commit_model,
    )

    monkeypatch.setattr(
        av_mod,
        "get_tp_group",
        lambda: SimpleNamespace(
            world_size=1,
            rank_in_group=0,
            broadcast_object=lambda obj, src=0: obj,
            broadcast=lambda t, src=0: t,
        ),
    )

    samples = [
        StepTimingSample(
            1.0, 0.2, 16, 4, True, commit_ms=0.10, committed_tokens=8, tree_verify=True
        ),
        StepTimingSample(
            2.0, 0.2, 64, 4, True, commit_ms=0.30, committed_tokens=28, tree_verify=True
        ),
    ]
    c0, c_b, c_a = _fit_nonnegative_commit_model(samples)
    assert c0 >= 0.0 and c_b >= 0.0 and c_a > 0.005

    req_states = SimpleNamespace(
        max_num_batched_tokens=512,
        max_num_reqs=16,
        max_model_len=256,
        num_speculative_steps=7,
        device=torch.device("cpu"),
    )
    av = AdaptiveVerificationManager(
        req_states,
        torch.zeros(17, dtype=torch.int32),
        num_bonus_tokens=1,
        max_total_logits=512,
        is_tree_mode=True,
    )
    batches = list(
        av.batches_to_profile([16, 64], kv_block_size=128, committed_kv_blocks=64)
    )
    ctx_lens = {int(b.get("context_len", 0)) for b in batches}
    assert min(ctx_lens) < max(ctx_lens)
    assert max(ctx_lens) - min(ctx_lens) >= 128


@requires_cuda
def test_tree_irls_zero_label_recovery_and_cross_bank_censored_decay(monkeypatch):
    """Bypass wake forces a probe and idle bank cells relax without lockout."""
    import numpy as np

    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av_mod
    from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
        OnlineAcceptanceEstimator,
    )
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
        CostSurface2D,
    )

    monkeypatch.setattr(
        av_mod,
        "get_tp_group",
        lambda: SimpleNamespace(
            world_size=1,
            rank_in_group=0,
            broadcast_object=lambda obj, src=0: obj,
            broadcast=lambda t, src=0: t,
        ),
    )
    device = torch.device("cuda")
    req_states = SimpleNamespace(
        max_num_batched_tokens=512,
        max_num_reqs=8,
        max_model_len=1024,
        num_speculative_steps=11,
        device=device,
        req_id_to_index={f"r{i}": i for i in range(4)},
        num_computed_tokens_np=np.full(8, 256, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.full(8, 32, dtype=np.int32)),
    )
    av = AdaptiveVerificationManager(
        req_states,
        torch.zeros(9, dtype=torch.int32, device=device),
        num_bonus_tokens=1,
        max_total_logits=512,
        is_tree_mode=True,
    )
    assert av._cold_prior is not None
    assert float(av._cold_prior.sum()) < 5.0
    assert np.all(np.diff(av._cold_prior) < 0.0)

    av.cost_tables = (np.ones(9), np.linspace(1.0, 20.0, 512))
    av._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 8.0]),
        token_grid=np.array([4.0, 64.0]),
        base_grid_ms=np.array([[2.0, 20.0], [2.0, 20.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(9, 1.0),
        draft_skip_ms=np.zeros(9),
        cudagraph_limit=64,
    )
    for s in av._stale_confidences:
        s.np.fill(0.01)
    av._skipping_drafts = True
    av._consecutive_skipped_steps = av._skip_probe_interval
    assert av.should_skip_next_drafts(4, np.arange(4, dtype=np.int32), 4) is False
    assert av._verify_probe_pending is True
    av.get_num_tokens(
        np.full(4, 12, dtype=np.int32),
        np.full(4, 11, dtype=np.int32),
        np.arange(4, dtype=np.int32),
    )
    assert av._batch_budget is not None and av._batch_budget.draft_budget == 4
    assert av._verify_probe_pending is False

    # 2-Bank cross-bank relaxation: Bank 0 receives observations while Bank 1
    # has total_n == 0 with a negative intercept; Bank 1 MUST still relax
    # toward 0.0 (no permanent cross-bank starvation lockout).
    est = OnlineAcceptanceEstimator(
        max_num_reqs=4,
        num_speculative_steps=4,
        num_cells=8,
        device=device,
        num_banks=2,
        max_path_len=4,
    )
    est.intercepts.copy_(
        torch.tensor(
            [-3.0, -4.0, 0.0, 0.0, -4.0, -2.0, 0.0, 0.0],
            dtype=torch.float32,
            device=device,
        )
    )
    est.info[0] = torch.tensor([1.0, 0.5, 1.0], device=device)
    est.grad[0] = torch.tensor([0.2, 0.5], device=device)
    est.counts[0] = 20.0
    est._refit()
    # Censored cell in active Bank 0 decays; idle Bank 1 (total_n == 0) is
    # preserved untouched so one temperature regime cannot erase another.
    assert float(est.intercepts[1].item()) == pytest.approx(-4.0 * 0.98, abs=1e-5)
    assert float(est.intercepts[4].item()) == pytest.approx(-4.0, abs=1e-5)
    assert float(est.intercepts[5].item()) == pytest.approx(-2.0, abs=1e-5)
    assert float(est.intercepts[6].item()) == 0.0


@requires_cuda
def test_tree_irls_fp32_saturation_non_collapse_and_two_bank_routing():
    """FP32 sigmoid saturation cannot collapse slope; 2-bank uses unscaled logit(q)."""
    from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
        OnlineAcceptanceEstimator,
    )
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
        _calibrate_and_permute_tree_triton,
        markov_tree_pool_and_cells,
        markov_tree_step_specs,
    )

    device = torch.device("cuda")
    widths = (3, 2, 2)
    p_total, base_cells = markov_tree_pool_and_cells(widths)
    num_drafts = 8
    B, K_blk, V = 3, 4, 32

    est = OnlineAcceptanceEstimator(
        max_num_reqs=8,
        num_speculative_steps=num_drafts,
        num_cells=2 * base_cells,
        device=device,
        num_banks=2,
        max_path_len=K_blk + 1,
    )
    assert est.slope.shape == (2,)
    slots = torch.arange(2, dtype=torch.int32, device=device)
    feats = torch.full((2, num_drafts), 12.0, dtype=torch.float32, device=device)
    preds = torch.ones((2, num_drafts), dtype=torch.float32, device=device)
    cells = torch.zeros((2, num_drafts), dtype=torch.int32, device=device)
    est.features[slots] = feats
    est.predictions[slots] = preds
    est.cell_ids[slots] = cells
    cu = torch.tensor(
        [0, num_drafts + 1, 2 * (num_drafts + 1)], dtype=torch.int32, device=device
    )
    pars = (
        torch.arange(-1, num_drafts, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .repeat(2, 1)
    )
    path = torch.zeros((2, K_blk + 1), dtype=torch.int32, device=device)
    plen = torch.ones((2,), dtype=torch.int32, device=device)
    pos = torch.full((2 * (num_drafts + 1),), 16, dtype=torch.int64, device=device)
    lidx = torch.arange(2 * (num_drafts + 1), dtype=torch.int64, device=device)
    pref = torch.full((8,), 8, dtype=torch.int32, device=device)
    est.step_tree(slots, cu, pars, path, plen, pos, lidx, pref)
    assert float(est.info[0, 0].item()) >= 2.0 * 1e-4 * 144.0 - 1e-5
    est._refit()
    assert float(est.slope[0].item()) >= 0.5 - 1e-6
    assert float(est.slope[1].item()) == pytest.approx(1.0, abs=1e-6)

    torch.manual_seed(11)
    step_specs = markov_tree_step_specs(widths, max_parents=num_drafts)
    p_eff = step_specs[-1][3] + step_specs[-1][1] * step_specs[-1][2]
    all_par = torch.full((B, p_eff), -1, dtype=torch.int64, device=device)
    for depth_idx, (_, n_par, k_ch, pool_off, _) in enumerate(step_specs):
        if depth_idx == 0:
            continue
        prev_off = step_specs[depth_idx - 1][3]
        par_ids = torch.arange(prev_off, prev_off + n_par, device=device)
        all_par[:, pool_off : pool_off + n_par * k_ch] = (
            par_ids.unsqueeze(-1).expand(n_par, k_ch).reshape(1, -1)
        )
    all_raw = -torch.rand((B, p_eff), dtype=torch.float32, device=device) * 3.0 - 0.05
    all_toks = torch.randint(0, V, (B, p_eff), dtype=torch.int64, device=device)
    top_pidx = (
        torch.arange(num_drafts, dtype=torch.int64, device=device)
        .unsqueeze(0)
        .repeat(B, 1)
    )
    slopes = torch.tensor([1.2, 0.7], dtype=torch.float32, device=device)
    intercepts = torch.zeros(2 * base_cells, dtype=torch.float32, device=device)
    intercepts[:base_cells] = 0.6
    intercepts[base_cells:] = -0.3
    cell_off = torch.tensor(
        [0, base_cells, base_cells], dtype=torch.int32, device=device
    )
    temps = torch.tensor([0.0, 0.2, 1.5], dtype=torch.float32, device=device)

    prop_gpu = _calibrate_and_permute_tree_triton(
        all_raw,
        all_toks,
        all_par,
        top_pidx,
        slopes,
        intercepts,
        widths,
        max_parents=num_drafts,
        temperature_by_state=temps,
        base_num_cells=base_cells,
    )
    prop_ref = _calibrate_and_permute_tree_ref(
        all_raw,
        all_toks,
        all_par,
        top_pidx,
        slopes,
        intercepts,
        step_specs,
        cell_offset_by_req=cell_off,
    )
    assert prop_gpu.node_features is not None and prop_gpu.node_edge_preds is not None
    assert float(prop_gpu.node_features.abs().max().item()) <= 12.0 + 1e-5
    assert torch.allclose(prop_gpu.node_scores, prop_ref.node_scores, atol=1e-4)
    assert torch.allclose(prop_gpu.node_edge_preds, prop_ref.node_edge_preds, atol=1e-4)
    assert torch.allclose(prop_gpu.node_features, prop_ref.node_features, atol=1e-4)
    root_child_mask = prop_gpu.parent_indices[:, 1:] == 0
    for b_idx in range(B):
        # Simplex normalization constrains arrival probabilities (node_scores),
        # while node_edge_preds keeps unnormalized one-vs-rest sigmoid(z) for IRLS.
        sib_sum = float(
            prop_gpu.node_scores[b_idx][root_child_mask[b_idx]].sum().item()
        )
        assert sib_sum <= 1.0 + 1e-5

    # Verify fused direct scatter with strided req_idx_mapping & -1 padding guard.
    strided_buf = torch.full((B * 3,), -99, dtype=torch.int64, device=device)
    strided_buf[::3] = torch.tensor([5, -1, 2], dtype=torch.int64, device=device)
    strided_map = strided_buf[::3]
    state_temps = torch.zeros(8, dtype=torch.float32, device=device)
    state_temps[5], state_temps[2] = 0.0, 1.5
    est.reset_state()
    sentinel = torch.full((num_drafts,), 7.5, dtype=torch.float32, device=device)
    est.features[0].copy_(sentinel)
    _calibrate_and_permute_tree_triton(
        all_raw,
        all_toks,
        all_par,
        top_pidx,
        slopes,
        intercepts,
        widths,
        max_parents=num_drafts,
        req_idx_mapping=strided_map,
        temperature_by_state=state_temps,
        base_num_cells=base_cells,
        scatter_obs_by_req_idx=True,
        out_node_features=est.features,
        out_node_edge_preds=est.predictions,
        out_node_cell_ids=est.cell_ids,
    )
    assert torch.equal(est.features[0], sentinel)
    torch.testing.assert_close(
        est.features[5], prop_gpu.node_features[0], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        est.features[2], prop_gpu.node_features[2], atol=1e-5, rtol=1e-5
    )
    assert torch.equal(est.cell_ids[5], prop_gpu.node_cell_ids[0])
    assert torch.equal(est.cell_ids[2], prop_gpu.node_cell_ids[2])


def test_tree_av_mixed_chunked_prefill_opportunity_cost_pricing(monkeypatch):
    """Mixed chunked-prefill prices tree drafts by decode opportunity cost."""
    import numpy as np

    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av_mod
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
        CostSurface2D,
    )

    monkeypatch.setattr(
        av_mod,
        "get_tp_group",
        lambda: SimpleNamespace(
            world_size=1,
            rank_in_group=0,
            broadcast_object=lambda obj, src=0: obj,
            broadcast=lambda t, src=0: t,
        ),
    )
    req_states = SimpleNamespace(
        max_num_batched_tokens=8192,
        max_num_reqs=32,
        max_model_len=16384,
        num_speculative_steps=11,
        device=torch.device("cpu"),
        req_id_to_index={**{f"d{i}": i for i in range(16)}, "pre": 16},
        num_computed_tokens_np=np.array([256] * 16 + [0], dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.array([32] * 16 + [8192], dtype=np.int32)),
    )
    av = AdaptiveVerificationManager(
        req_states,
        torch.zeros(33, dtype=torch.int32),
        num_bonus_tokens=1,
        max_total_logits=8192,
        is_tree_mode=True,
    )
    av.cost_tables = (np.ones(33), np.ones(8192))
    av._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 17.0]),
        token_grid=np.array([17.0, 4096.0, 4300.0]),
        base_grid_ms=np.array([[3.0, 45.0, 65.4], [3.5, 50.0, 70.4]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(33, 0.5),
        draft_skip_ms=np.zeros(33),
        cudagraph_limit=17,
        tail_slope_ms_per_tok=0.1,
    )
    scheduled = np.array([12] * 16 + [4096], dtype=np.int32)
    drafts = np.array([11] * 16 + [0], dtype=np.int32)
    slots = np.arange(17, dtype=np.int32)

    for s in av._stale_confidences:
        s.np[:16].fill(0.10)
    av.get_num_tokens(scheduled, drafts, slots)
    assert av._batch_budget is not None and av._batch_budget.draft_budget == 0

    for s in av._stale_confidences:
        s.np[:16].fill(0.85)
    av.get_num_tokens(scheduled, drafts, slots)
    assert av._batch_budget is not None and av._batch_budget.draft_budget > 0


@requires_cuda
def test_dp_zero_draft_run_tree_verify_commits_root_kv():
    """Regression: DP>1 G=0 bucket-aligned FULL tree_verify=True MUST invoke
    TreeRejectionSampler and emit path_len==1 so root KV commits to paged cache."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.tree_core import TreeRejectionSampler

    device = torch.device("cuda")
    vocab = 16
    num_reqs = 2
    logits = torch.full((num_reqs, vocab), -10.0, dtype=torch.float32, device=device)
    logits[0, 5] = 10.0
    logits[1, 9] = 10.0

    class _StubSampler:
        compute_nans = False
        logprobs_mode = "raw_logprobs"
        logprob_token_ids_state = None
        req_states = SimpleNamespace(
            prefill_len=SimpleNamespace(
                gpu=torch.tensor([1, 1], dtype=torch.int32, device=device)
            )
        )

        def get_logprobs_dims(self, idx_mapping_np):
            return None

        def sample(self, lg, *args, return_logprobs=False, **kwargs):
            return lg.argmax(dim=-1).to(torch.int64), None

        def __call__(self, *args, **kwargs):
            raise AssertionError(
                "Ordinary sampler must NOT run when run_tree_verify=True"
            )

    stub_sampler = _StubSampler()
    verifier = TreeRejectionSampler(
        sampler=stub_sampler,
        max_num_reqs=4,
        num_rows=4,
        device=device,
        enable_adaptive_verification=True,
    )
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.device = device
    runner.batch_sharder = None
    runner.masked_token_ids = None
    runner.spec_tree_inputs = SimpleNamespace()
    runner.tree_rejection_sampler = verifier
    runner.sampler = stub_sampler
    runner.rejection_sampler = None
    runner.model_state = SimpleNamespace(
        select_sample_hidden_states=lambda h, b: h[b.logits_indices],
        compute_sample_logits=lambda h: logits,
        num_new_sampled_tokens_per_step=1,
    )
    runner.req_states = SimpleNamespace(
        prefill_len=SimpleNamespace(
            gpu=torch.tensor([1, 1], dtype=torch.int32, device=device)
        )
    )

    # num_draft_tokens == 0 (qlen == 1 per request), yet run_tree_verify == True!
    batch = SimpleNamespace(
        num_reqs=num_reqs,
        num_draft_tokens=0,
        input_ids=torch.tensor([3, 4], dtype=torch.int32, device=device),
        positions=torch.tensor([5, 8], dtype=torch.int64, device=device),
        logits_indices=torch.arange(num_reqs, dtype=torch.int64, device=device),
        cu_num_logits=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        cu_num_logits_np=torch.tensor([0, 1, 2], dtype=torch.int32).numpy(),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([6, 9], dtype=torch.int32, device=device),
        seq_lens_cpu_upper_bound=torch.tensor([6, 9], dtype=torch.int32),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int64, device=device),
        idx_mapping_np=[0, 1],
        expanded_idx_mapping=torch.tensor([0, 1], dtype=torch.int64, device=device),
        expanded_local_pos=torch.tensor([0, 0], dtype=torch.int32, device=device),
        spec_tree_parents=torch.tensor(
            [[-1, 0, 1, 2], [-1, 0, 1, 2]], dtype=torch.int32, device=device
        ),
        spec_tree_path=None,
        spec_tree_path_len=None,
    )
    hidden = torch.zeros((num_reqs, 4), dtype=torch.float32, device=device)
    out, num_sampled, num_rejected = runner.sample(
        hidden, batch, None, run_tree_verify=True
    )
    assert batch.spec_tree_path is not None
    assert batch.spec_tree_path_len is not None
    assert batch.spec_tree_path[:, 0].cpu().tolist() == [0, 0]
    assert batch.spec_tree_path_len.cpu().tolist() == [1, 1]
    assert out.sampled_token_ids[:, 0].cpu().tolist() == [5, 9]
    assert num_sampled.cpu().tolist() == [1, 1]
    assert num_rejected.cpu().tolist() == [0, 0]

    # Actually execute deferred KV commit for G=0 root-only paths and verify
    # root K/V lands at logical positions 5 and 8 while all other slots stay 0.
    k_tree = torch.randn((num_reqs, 2, 64), dtype=torch.bfloat16, device=device)
    v_tree = torch.randn((num_reqs, 2, 64), dtype=torch.bfloat16, device=device)
    key_cache = torch.zeros((4, 16, 2, 64), dtype=torch.bfloat16, device=device)
    value_cache = torch.zeros_like(key_cache)
    block_table = torch.tensor([[1], [2]], dtype=torch.int32, device=device)
    commit_accepted_tree_kv(
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        query_start_loc=batch.query_start_loc,
        seq_lens=batch.seq_lens,
        accepted_path=batch.spec_tree_path,
        accepted_path_len=batch.spec_tree_path_len,
    )
    assert torch.equal(key_cache[1, 5], k_tree[0])
    assert torch.equal(value_cache[1, 5], v_tree[0])
    assert torch.equal(key_cache[2, 8], k_tree[1])
    assert torch.equal(value_cache[2, 8], v_tree[1])
    key_cache[1, 5] = 0
    key_cache[2, 8] = 0
    value_cache[1, 5] = 0
    value_cache[2, 8] = 0
    assert torch.count_nonzero(key_cache).item() == 0
    assert torch.count_nonzero(value_cache).item() == 0


def test_dp_forced_tree_zero_pricing_and_uniform_probe_wake():
    """DP>1 prices G=0 as tree+root commit; probe wake gives 1 child per req."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )
    from vllm.v1.worker.gpu.spec_decode.cost_surface import CostSurface2D

    # 1. DP>1 forced-tree G=0 pricing: ordinary_verify_ms is much faster (2ms)
    # than tree verify (10ms + 2ms root commit). Under DP=1, G=0 beats G=1 on
    # low scores; under DP=2, G=0 also pays tree+root commit (12ms), so G>=1 wins!
    surf = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([2.0, 4.0, 10.0]),
        base_grid_ms=np.array([[10.0, 10.0, 10.0], [10.0, 10.0, 10.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.zeros(3),
        draft_skip_ms=np.zeros(3),
        cudagraph_limit=10,
        commit_base_ms=2.0,
        commit_per_req_ms=0.0,
        commit_per_tok_ms=0.0,
        ordinary_verify_ms=np.array([2.0, 2.0, 2.0]),
    )

    def _make_tree_mgr(confs: np.ndarray, dp_size: int) -> AdaptiveVerificationManager:
        mgr = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
        mgr._init_runtime_state(dp_size=dp_size, is_tree_mode=True)
        mgr.num_speculative_steps = confs.shape[1]
        mgr._available_draft_slots = np.full(
            confs.shape[0], confs.shape[1], dtype=np.int32
        )
        mgr._stale_confidences = [SimpleNamespace(np=confs)]  # type: ignore[list-item]
        mgr._stale_synced = [True]
        mgr._gpu_confidence_observed = np.ones(confs.shape[0], dtype=np.bool_)
        mgr._stale_observed = [np.ones(confs.shape[0], dtype=np.bool_)]
        mgr._gpu_valid_steps = np.full(confs.shape[0], confs.shape[1], dtype=np.int32)
        mgr._stale_valid_steps = [
            np.full(confs.shape[0], confs.shape[1], dtype=np.int32)
        ]
        mgr._stale_idx = 0
        mgr.req_states = SimpleNamespace(
            req_id_to_index={"r0": 0, "r1": 1},
            num_computed_tokens_np=np.array([64, 64], dtype=np.int32),
            prefill_len=SimpleNamespace(np=np.array([16, 16], dtype=np.int32)),
            device=torch.device("cpu"),
        )
        mgr.cost_tables = (np.zeros(3), np.full(32, 10.0))
        mgr._cost_surface = surf
        mgr._max_total_logits = 1 << 20
        mgr.num_bonus_tokens = 1
        mgr._batch_draft_capacity = torch.empty(4, dtype=torch.int32)
        mgr._cu_num_logits = torch.empty(5, dtype=torch.int32)
        mgr.query_start_loc = torch.empty(5, dtype=torch.int32)
        mgr._copy_admitted_drafts_to_host = True
        return mgr

    sched2 = np.array([4, 4], dtype=np.int32)
    drafts2 = np.array([3, 3], dtype=np.int32)
    slots2 = np.array([0, 1], dtype=np.int32)
    low_confs = np.array([[0.30, 0.05, 0.01], [0.30, 0.05, 0.01]], dtype=np.float32)
    mgr_dp1 = _make_tree_mgr(low_confs, dp_size=1)
    assert mgr_dp1.get_num_tokens(sched2, drafts2, slots2) == 2
    assert mgr_dp1.pending_draft_budget == 0

    mgr_dp2 = _make_tree_mgr(low_confs, dp_size=2)
    assert mgr_dp2.get_num_tokens(sched2, drafts2, slots2) > 2
    assert mgr_dp2.pending_draft_budget is not None and mgr_dp2.pending_draft_budget > 0

    # Outside the FULL graph ceiling (or with no FULL graphs), DP>1 runs
    # piecewise/eager ordinary decode at G=0 with no tree commit, so G=0 must
    # use ordinary-zero pricing rather than forced tree-verify + root commit.
    for limit in (1, 0):
        mgr_dp2_large = _make_tree_mgr(low_confs, dp_size=2)
        mgr_dp2_large._cost_surface = CostSurface2D(
            req_grid=surf.req_grid,
            token_grid=surf.token_grid,
            base_grid_ms=surf.base_grid_ms,
            ref_context_len=surf.ref_context_len,
            ctx_slope_per_req_tok_ms=surf.ctx_slope_per_req_tok_ms,
            draft_active_ms=surf.draft_active_ms,
            draft_skip_ms=surf.draft_skip_ms,
            cudagraph_limit=limit,
            commit_base_ms=surf.commit_base_ms,
            commit_per_req_ms=surf.commit_per_req_ms,
            commit_per_tok_ms=surf.commit_per_tok_ms,
            ordinary_verify_ms=surf.ordinary_verify_ms,
        )
        assert mgr_dp2_large.get_num_tokens(sched2, drafts2, slots2) == 2
        assert mgr_dp2_large.pending_draft_budget == 0

    # Mixed batch with a fresh 1-token prompt (computed=0) is not FULL
    # decode-graph eligible even below cudagraph_limit, so DP>1 must price G=0
    # as ordinary decode (no forced tree verify/commit); a 1-token extension
    # with prior context remains eligible and keeps forced-tree pricing.
    sched_mix = np.array([4, 1], dtype=np.int32)
    drafts_mix = np.array([3, 0], dtype=np.int32)
    for explicit_eligible in (False, None):
        mgr_dp2_fresh = _make_tree_mgr(low_confs, dp_size=2)
        mgr_dp2_fresh.req_states.num_computed_tokens_np = np.array(
            [64, 0], dtype=np.int32
        )
        mgr_dp2_fresh.req_states.prefill_len = SimpleNamespace(
            np=np.array([16, 1], dtype=np.int32)
        )
        assert (
            mgr_dp2_fresh.get_num_tokens(
                sched_mix,
                drafts_mix,
                slots2,
                decode_graph_eligible=explicit_eligible,
            )
            == 2
        )
        assert mgr_dp2_fresh.pending_draft_budget == 0

    mgr_dp2_ext = _make_tree_mgr(low_confs, dp_size=2)
    mgr_dp2_ext.req_states.num_computed_tokens_np = np.array([64, 1], dtype=np.int32)
    mgr_dp2_ext.req_states.prefill_len = SimpleNamespace(
        np=np.array([16, 2], dtype=np.int32)
    )
    assert mgr_dp2_ext.get_num_tokens(sched_mix, drafts_mix, slots2) > 2
    assert (
        mgr_dp2_ext.pending_draft_budget is not None
        and mgr_dp2_ext.pending_draft_budget > 0
    )

    # 2. _verify_probe_pending guarantees 1 root child per eligible request even
    # when one request has much higher scores than the other.
    skew_confs = np.array([[0.95, 0.90, 0.85], [0.05, 0.02, 0.01]], dtype=np.float32)
    mgr_probe = _make_tree_mgr(skew_confs, dp_size=1)
    mgr_probe._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([2.0, 4.0, 10.0]),
        base_grid_ms=np.array([[100.0, 100.0, 100.0], [100.0, 100.0, 100.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.zeros(3),
        draft_skip_ms=np.zeros(3),
        cudagraph_limit=10,
        ordinary_verify_ms=np.array([1.0, 1.0, 1.0]),
    )
    mgr_probe._verify_probe_pending = True
    total_toks = mgr_probe.get_num_tokens(sched2, drafts2, slots2)
    assert total_toks == 4  # 2 roots + 2 probe drafts
    assert mgr_probe._batch_budget is not None
    assert mgr_probe._batch_budget.uniform_probe_one is True
    cu_logits, qsl, budget, admitted = mgr_probe.reallocate_drafts(
        torch.tensor([0, 1], dtype=torch.int64)
    )
    assert budget == 2
    assert admitted is not None
    assert admitted.wait().tolist() == [1, 1]
    assert cu_logits.tolist() == [0, 2, 4]
    assert qsl[:3].tolist() == [0, 2, 4]


def test_estimator_clear_slot_invalidates_valid_and_probe_rotation(monkeypatch):
    """F4b: clear_slot zeros valid mask; F5: sparse wake probe rotates across reqs."""
    from vllm.v1.worker.gpu.spec_decode import acceptance_estimator as ae_mod
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av_mod
    from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
        OnlineAcceptanceEstimator,
    )
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )
    from vllm.v1.worker.gpu.spec_decode.cost_surface import CostSurface2D

    if not hasattr(ae_mod.triton, "next_power_of_2"):
        monkeypatch.setattr(
            ae_mod.triton,
            "next_power_of_2",
            lambda n: 1 if n <= 1 else 1 << (int(n) - 1).bit_length(),
            raising=False,
        )
    monkeypatch.setattr(
        av_mod,
        "get_tp_group",
        lambda: SimpleNamespace(broadcast_object=lambda obj, src=0: obj),
    )

    est = OnlineAcceptanceEstimator(
        max_num_reqs=4, num_speculative_steps=3, device=torch.device("cpu")
    )
    est.valid[1].fill_(True)
    est.clear_slot(1)
    assert not est.valid[1].any().item()

    # Sparse wake probe with max_draft_budget=1 across 3 eligible reqs rotates.
    confs = np.full((3, 2), 0.01, dtype=np.float32)
    mgr = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    mgr._init_runtime_state(is_tree_mode=True, dp_size=1)
    mgr.num_speculative_steps = 2
    mgr.num_bonus_tokens = 1
    mgr._max_total_logits = 4  # 3 bonus + 1 draft budget max!
    mgr._available_draft_slots = np.full(3, 2, dtype=np.int32)
    mgr.req_states = SimpleNamespace(
        num_computed_tokens_np=np.array([64, 64, 64], dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.array([16, 16, 16], dtype=np.int32)),
        device=torch.device("cpu"),
    )
    mgr._stale_confidences = [SimpleNamespace(np=confs)]  # type: ignore[list-item]
    mgr._stale_synced = [True]
    mgr._gpu_confidence_observed = np.ones(3, dtype=np.bool_)
    mgr._stale_observed = [np.ones(3, dtype=np.bool_)]
    mgr._gpu_valid_steps = np.full(3, 2, dtype=np.int32)
    mgr._stale_valid_steps = [np.full(3, 2, dtype=np.int32)]
    mgr._stale_idx = 0
    mgr._batch_draft_capacity = torch.zeros(3, dtype=torch.int32)
    mgr._cu_num_logits = torch.zeros(4, dtype=torch.int32)
    mgr.query_start_loc = torch.zeros(4, dtype=torch.int32)
    mgr._copy_admitted_drafts_to_host = True
    mgr._admitted_drafts_cpu = torch.zeros(3, dtype=torch.int32)
    mgr.cost_tables = (np.zeros(4), np.ones(10))
    mgr._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 3.0]),
        token_grid=np.array([3.0, 4.0, 9.0]),
        base_grid_ms=np.array([[10.0, 11.0, 12.0], [10.0, 11.0, 12.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.zeros(4),
        draft_skip_ms=np.zeros(4),
        cudagraph_limit=9,
        ordinary_verify_ms=np.array([1.0, 1.0, 1.0, 1.0]),
    )
    sched = np.array([3, 3, 3], dtype=np.int32)
    drafts = np.array([2, 2, 2], dtype=np.int32)
    slots = np.array([0, 1, 2], dtype=np.int32)
    seen_admitted: list[list[int]] = []
    for _ in range(3):
        mgr._verify_probe_pending = True
        assert mgr.get_num_tokens(sched, drafts, slots) == 4
        _, _, budget, admitted = mgr.reallocate_drafts(
            torch.tensor([0, 1, 2], dtype=torch.int64)
        )
        assert budget == 1 and admitted is not None
        seen_admitted.append(admitted.wait().tolist())
    assert seen_admitted == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_tree_eager_ordinary_stitch_monotone_and_legacy_fallback():
    """Eager tree surface stays >= ordinary eager and monotone across
    t_lo, far tail (> t_hi), single-B, no-eager-tree, and capture_sizes=None."""
    from vllm.v1.worker.gpu.async_utils import StepTimingSample
    from vllm.v1.worker.gpu.spec_decode.cost_surface import build_cost_surface_2d

    # Reachable probe shapes: K=3 (rows=4), Bmax=16, Tmax=128, caps=[1,2,4,8].
    def _build_reachable(ord_fn, tree_fn, caps: list[int] | None = None):
        rows = 4
        s_list: list[StepTimingSample] = []
        # FULL ordinary (T==B) and FULL tree (B < T <= min(8, B*rows))
        for b in (1, 2, 4, 8):
            s_list.append(
                StepTimingSample(
                    ord_fn(b, b), 0.2, b, b, True, context_len=64, tree_verify=False
                )
            )
        for cap, bs in ((4, (1, 2)), (8, (2, 4))):
            for b in bs:
                s_list.append(
                    StepTimingSample(
                        tree_fn(b, cap),
                        0.2,
                        cap,
                        b,
                        True,
                        context_len=64,
                        tree_verify=True,
                    )
                )
        # Over-width ordinary eager (T > B * rows, tree_verify=False)
        for b, ts in ((1, (5, 8, 9)), (16, (96, 128))):
            for t in ts:
                s_list.append(
                    StepTimingSample(
                        ord_fn(b, t),
                        0.2,
                        t,
                        b,
                        False,
                        context_len=64,
                        tree_verify=False,
                    )
                )
        # Decode-width tree eager above cg_limit=8 (9..64, tree_verify=True)
        for t, bs in ((9, (3, 9)), (12, (3, 12)), (32, (8, 16)), (64, (16,))):
            for b in bs:
                is_tree = t > b and t <= b * rows
                s_list.append(
                    StepTimingSample(
                        tree_fn(b, t) if is_tree else ord_fn(b, t),
                        0.2,
                        t,
                        b,
                        False,
                        context_len=64,
                        tree_verify=is_tree,
                    )
                )
        return build_cost_surface_2d(
            s_list, np.full(17, 0.2), 16, 8, capture_sizes=caps
        )

    # 1. Noisy tree eager measured slightly BELOW ordinary (-0.3ms): must never
    # dip across t_lo=9 and pointwise == vector.
    surf_noise = _build_reachable(
        lambda b, t: 1.0 + 0.1 * t,
        lambda b, t: 0.7 + 0.1 * t,
        caps=[1, 2, 4, 8],
    )
    assert surf_noise is not None and surf_noise.eager_ordinary_grid is not None
    v_cross = surf_noise.estimate_verify_ms(3, 7, 3, 64.0, use_cudagraph=False)
    assert np.all(np.diff(v_cross) >= -1e-9), v_cross
    for g in range(1, 4):
        pt = surf_noise.estimate_verify_ms(
            3, 7 + g, 0, 64.0, use_cudagraph=False, use_ordinary_zero=False
        )[0]
        assert float(pt) == pytest.approx(float(v_cross[g]), abs=1e-9)

    # 2. Far tail (T > t_hi=64) where ordinary curves steeper: G>=1 tree must
    # stay >= G=0 ordinary with exact delta_hi.
    surf_tail = _build_reachable(
        lambda b, t: 1.0 + 0.2 * t + 0.04 * max(t - 64, 0),
        lambda b, t: 2.0 + 0.2 * t + 0.04 * max(t - 64, 0),
        caps=[1, 2, 4, 8],
    )
    assert surf_tail is not None
    v_tail = surf_tail.estimate_verify_ms(4, 119, 2, 64.0, use_cudagraph=False)
    assert float(v_tail[1]) > float(v_tail[0]) + 0.2, v_tail
    assert np.all(np.diff(v_tail) >= -1e-9), v_tail

    # 3. Legacy capture_sizes=None (full_graph_lines is None) uses the same
    # eager evaluator instead of collapsing below ordinary G=0.
    surf_legacy = _build_reachable(
        lambda b, t: 1.0 + 0.2 * t,
        lambda b, t: 3.0 + 0.2 * t,
        caps=None,
    )
    assert surf_legacy is not None and surf_legacy.full_graph_lines is None
    v_leg = surf_legacy.estimate_verify_ms(2, 6, 2, 64.0, use_cudagraph=False)
    assert np.all(np.diff(v_leg) >= -1e-9), v_leg
    assert float(v_leg[1]) >= float(v_leg[0]) + 1.5

    # 4. No eager tree samples (cg_limit >= max_decode_tokens): clean fallback.
    no_tree_eager = [
        StepTimingSample(2.0, 0.2, 1, 1, True, context_len=64, tree_verify=False),
        StepTimingSample(3.0, 0.2, 4, 4, True, context_len=64, tree_verify=False),
        StepTimingSample(4.0, 0.2, 4, 1, True, context_len=64, tree_verify=True),
        StepTimingSample(6.0, 0.2, 8, 4, True, context_len=64, tree_verify=True),
        StepTimingSample(7.0, 0.2, 5, 1, False, context_len=64, tree_verify=False),
        StepTimingSample(10.0, 0.2, 16, 4, False, context_len=64, tree_verify=False),
    ]
    surf_no_te = build_cost_surface_2d(
        no_tree_eager, np.full(5, 0.2), 4, 8, capture_sizes=[4, 8]
    )
    assert surf_no_te is not None
    v_no_te = surf_no_te.estimate_verify_ms(2, 6, 2, 64.0, use_cudagraph=False)
    assert np.all(np.isfinite(v_no_te)) and np.all(np.diff(v_no_te) >= -1e-9)

    # 5. Pure decode above cg_limit (Bmax=11, caps=[1,2,4,8]): G=0 is in eager
    # mode and must use eager_ordinary_grid instead of cross-mode 1D diagonal
    # extrapolation (which made G=0=8.0ms > G=1=5.3ms and drafted at 0 gain).
    bmax11_samples: list[StepTimingSample] = []
    for b in (1, 2, 4, 8):
        bmax11_samples.append(
            StepTimingSample(
                1.0 + 0.1 * b, 0.0, b, b, True, context_len=64, tree_verify=False
            )
        )
    for cap, bs in ((2, (1,)), (4, (1, 2)), (8, (2, 4))):
        for b in bs:
            bmax11_samples.append(
                StepTimingSample(
                    1.0 + 0.1 * cap + 0.2,
                    0.0,
                    cap,
                    b,
                    True,
                    context_len=64,
                    tree_verify=True,
                )
            )
    for b, t, is_tree in (
        (1, 5, False),
        (1, 8, False),
        (1, 9, False),
        (9, 9, False),
        (3, 9, True),
        (11, 12, True),
        (11, 44, True),
        (11, 64, False),
        (11, 128, False),
    ):
        bmax11_samples.append(
            StepTimingSample(
                4.0 + 0.1 * t + (0.2 if is_tree else 0.0),
                0.0,
                t,
                b,
                False,
                context_len=64,
                tree_verify=is_tree,
            )
        )
    surf_b11 = build_cost_surface_2d(
        bmax11_samples, np.zeros(12), 11, 8, capture_sizes=[1, 2, 4, 8]
    )
    assert surf_b11 is not None
    for b in (9, 10, 11):
        v_b = surf_b11.estimate_verify_ms(b, b, 2, 64.0, use_cudagraph=True)
        assert float(v_b[0]) == pytest.approx(4.0 + 0.1 * b, abs=1e-5), (b, v_b)
        assert float(v_b[1]) > float(v_b[0]), (b, v_b)


def test_tree_dp_refill_mixed_and_commit_objectives(monkeypatch):
    """DP refill preserves mixed Dinkelbach & flat-graph commit
    objectives, and forced-tree G=0 + non-unit kappa_commit."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av_mod
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )
    from vllm.v1.worker.gpu.spec_decode.cost_surface import CostSurface2D

    monkeypatch.setattr(
        av_mod,
        "get_tp_group",
        lambda: SimpleNamespace(broadcast_object=lambda obj, src=0: obj),
    )

    def _mk_mgr(confs, ctx, prefill_len, surface, cap_sizes, *, kappa_commit=1.0):
        mgr = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
        mgr._init_runtime_state(is_tree_mode=True, dp_size=2)
        mgr.num_speculative_steps = confs.shape[1]
        mgr.num_bonus_tokens = 1
        mgr._max_total_logits = 16
        mgr._available_draft_slots = np.full(
            confs.shape[0], confs.shape[1], dtype=np.int32
        )
        mgr.req_states = SimpleNamespace(
            num_computed_tokens_np=np.asarray(ctx, dtype=np.int32),
            prefill_len=SimpleNamespace(np=np.asarray(prefill_len, dtype=np.int32)),
            device=torch.device("cpu"),
        )
        mgr._stale_confidences = [SimpleNamespace(np=confs)]  # type: ignore[list-item]
        mgr._stale_synced = [True]
        mgr._gpu_confidence_observed = np.ones(confs.shape[0], dtype=np.bool_)
        mgr._stale_observed = [np.ones(confs.shape[0], dtype=np.bool_)]
        mgr._gpu_valid_steps = np.full(confs.shape[0], confs.shape[1], dtype=np.int32)
        mgr._stale_valid_steps = [
            np.full(confs.shape[0], confs.shape[1], dtype=np.int32)
        ]
        mgr._stale_idx = 0
        mgr.cost_tables = (np.zeros(5), np.ones(16))
        mgr._cost_surface = surface
        mgr._cudagraph_limit = max(cap_sizes)
        mgr._capture_sizes = tuple(cap_sizes)
        mgr._kappa_commit = kappa_commit
        return mgr

    # 1. Flat graph + mixed finishing 1-token prefill (S=2 > D=1, c_A=2.0):
    # G=0 rate=2/3 > G=1 rate=2.5/4; refill must NOT blindly jump to G=1!
    surf_flat = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([1.0, 4.0]),
        base_grid_ms=np.array([[1.0, 1.0], [1.0, 1.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.zeros(5),
        draft_skip_ms=np.zeros(5),
        cudagraph_limit=4,
        commit_per_tok_ms=2.0,
        pad_cost_ratio=1.0,
        full_graph_lines={
            4: (np.array([1.0, 2.0]), np.array([1.0, 1.0]), 0.0),
        },
    )
    mgr_a = _mk_mgr(
        np.array([[0.5], [0.0]], dtype=np.float32),
        [64, 1],
        [16, 2],
        surf_flat,
        [4],
    )
    t_a = mgr_a.get_num_tokens(
        np.array([2, 1], dtype=np.int32),
        np.array([1, 0], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        decode_graph_eligible=True,
    )
    assert t_a == 2
    desc4 = SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL, num_tokens=4, max_query_len=2, tree_verify=True
    )
    dp_a = DPSyncState(
        num_tokens_across_dp=np.array([4, 4], dtype=np.int32),
        uniform_token_count=None,
        max_query_len=2,
        eager=False,
        num_reqs=2,
        max_unpadded_tokens=2,
        tree_verify=True,
    )
    assert mgr_a.refill_draft_budget(desc4, dp_a, t_a, decode_graph_eligible=True) == 2

    # 2. Mixed 1-token unfinished chunk (S=D=1) with active-token slope:
    # V(B=1,T)=0.2+0.8T, V(B=2,T)=2.4+0.8T, c_A=0.1 -> R*=1/1.1.
    # With peer_active=2 (no free verify), refill keeps G=0; with peer_active=3
    # (peer hides +0.8ms verify), marginal cost is only +0.05ms commit -> G=1!
    surf_mix = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([1.0, 4.0]),
        base_grid_ms=np.array([[1.0, 3.4], [3.2, 5.6]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.zeros(5),
        draft_skip_ms=np.zeros(5),
        cudagraph_limit=4,
        commit_per_tok_ms=0.1,
        pad_cost_ratio=0.0,
        full_graph_lines={
            4: (np.array([1.0, 2.0]), np.array([0.2, 2.4]), 0.8),
        },
    )
    mgr_b = _mk_mgr(
        np.array([[0.5], [0.0]], dtype=np.float32),
        [64, 1],
        [16, 3],
        surf_mix,
        [4],
    )
    t_b = mgr_b.get_num_tokens(
        np.array([2, 1], dtype=np.int32),
        np.array([1, 0], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        decode_graph_eligible=True,
    )
    assert t_b == 2
    assert mgr_b.refill_draft_budget(desc4, dp_a, t_b, decode_graph_eligible=True) == 2
    dp_b_free = DPSyncState(
        num_tokens_across_dp=np.array([4, 4], dtype=np.int32),
        uniform_token_count=None,
        max_query_len=2,
        eager=False,
        num_reqs=2,
        max_unpadded_tokens=3,
        tree_verify=True,
    )
    assert (
        mgr_b.refill_draft_budget(desc4, dp_b_free, t_b, decode_graph_eligible=True)
        == 3
    )

    # 3. Pure-decode free=0 with forced-tree G=0 (ordinary_verify_ms much lower
    # than tree G=0) and non-unit kappa_commit:
    # V_tree(T)=6 + 2*T (G=0->10, G=1->12), ordinary_verify_ms=1.0,
    # commit_base=5.0, kappa_commit=2.0 -> commit=10.0.
    # G=1 requires score > 4/(10+5*kappa): 0.2667 at kappa=1 vs 0.20 at kappa=2.
    # At score=0.23: kappa=2 picks G=1 (2.23/22 > 2/20), while omitting kappa
    # (kappa=1: 2.23/17 < 2/15) OR using ordinary G=0 (2/11 > 2.23/22) picks 0!
    surf_forced = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([2.0, 4.0]),
        base_grid_ms=np.array([[10.0, 14.0], [10.0, 14.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.zeros(5),
        draft_skip_ms=np.zeros(5),
        cudagraph_limit=4,
        ordinary_verify_ms=np.array([1.0, 1.0, 1.0]),
        commit_base_ms=5.0,
        pad_cost_ratio=0.0,
        full_graph_lines={
            4: (np.array([1.0, 2.0]), np.array([6.0, 6.0]), 2.0),
        },
    )
    mgr_c = _mk_mgr(
        np.array([[0.23], [0.0]], dtype=np.float32),
        [64, 64],
        [16, 16],
        surf_forced,
        [4],
        kappa_commit=2.0,
    )
    mgr_c.get_num_tokens(
        np.array([2, 2], dtype=np.int32),
        np.array([1, 1], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        decode_graph_eligible=True,
    )
    assert mgr_c._batch_budget is not None
    mgr_c._batch_budget = mgr_c._batch_budget._replace(draft_budget=0)
    assert mgr_c.refill_draft_budget(desc4, dp_a, 2, decode_graph_eligible=True) == 3


def test_tree_builder_scatter_obs_contract_validation():
    """scatter_obs_by_req_idx=True validates mapping, buffer presence,
    dimensions/strides, slot capacity vs temperature, B=0, and calibration."""
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
        _calibrate_and_permute_tree_triton,
        build_compact_markov_tree,
    )

    def _call(B=1, **kw):
        return _calibrate_and_permute_tree_triton(
            torch.zeros((B, 6), dtype=torch.float32),
            torch.zeros((B, 6), dtype=torch.int64),
            torch.full((B, 6), -1, dtype=torch.int64),
            torch.arange(2, dtype=torch.int64).unsqueeze(0).expand(B, 2),
            torch.ones(2, dtype=torch.float32),
            torch.zeros(4, dtype=torch.float32),
            (2,),
            scatter_obs_by_req_idx=True,
            **kw,
        )

    f8 = torch.zeros((8, 2), dtype=torch.float32)
    p8 = torch.zeros((8, 2), dtype=torch.float32)
    c8 = torch.zeros((8, 2), dtype=torch.int32)
    m1 = torch.tensor([5], dtype=torch.int64)
    temps8 = torch.zeros(8, dtype=torch.float32)

    # Missing mapping, non-int32/int64 mapping (e.g. complex64), missing buffers
    with pytest.raises(ValueError, match="req_idx_mapping"):
        _call(out_node_features=f8, out_node_edge_preds=p8, out_node_cell_ids=c8)
    with pytest.raises(ValueError, match="int32/int64"):
        _call(
            req_idx_mapping=torch.zeros(1, dtype=torch.complex64),
            out_node_features=f8,
            out_node_edge_preds=p8,
            out_node_cell_ids=c8,
        )
    with pytest.raises(ValueError, match="preallocated"):
        _call(req_idx_mapping=m1)
    with pytest.raises(ValueError, match="preallocated"):
        _call(req_idx_mapping=m1, out_node_features=f8, out_node_edge_preds=p8)
    # Short columns (< M), overlapping rows, fewer rows than temperature_by_state
    with pytest.raises(ValueError, match="non-overlapping 2D"):
        _call(
            req_idx_mapping=m1,
            out_node_features=torch.zeros((8, 1), dtype=torch.float32),
            out_node_edge_preds=p8,
            out_node_cell_ids=c8,
        )
    with pytest.raises(ValueError, match="non-overlapping 2D"):
        overlap = torch.zeros(4, dtype=torch.float32).as_strided((3, 2), (1, 1))
        _call(
            req_idx_mapping=m1,
            out_node_features=overlap,
            out_node_edge_preds=p8,
            out_node_cell_ids=c8,
        )
    with pytest.raises(ValueError, match="fewer state rows"):
        _call(
            req_idx_mapping=m1,
            temperature_by_state=temps8,
            out_node_features=torch.zeros((2, 2), dtype=torch.float32),
            out_node_edge_preds=p8,
            out_node_cell_ids=c8,
        )
    # B=0 with valid preallocated buffers succeeds without launching kernel
    prop0 = _call(
        B=0,
        req_idx_mapping=torch.empty(0, dtype=torch.int64),
        temperature_by_state=temps8,
        out_node_features=f8,
        out_node_edge_preds=p8,
        out_node_cell_ids=c8,
    )
    assert prop0.draft_tokens.shape == (0, 2)
    # Host metadata capacity checks on calib_intercepts / base_num_cells / slope
    with pytest.raises(ValueError, match="base_num_cells"):
        _call(
            base_num_cells=-1,
            req_idx_mapping=m1,
            out_node_features=f8,
            out_node_edge_preds=p8,
            out_node_cell_ids=c8,
        )
    with pytest.raises(ValueError, match="bank overlap"):
        _call(
            base_num_cells=2,
            req_idx_mapping=m1,
            temperature_by_state=temps8,
            out_node_features=f8,
            out_node_edge_preds=p8,
            out_node_cell_ids=c8,
        )
    with pytest.raises(ValueError, match="calib_intercepts"):
        _call(
            base_num_cells=4,
            req_idx_mapping=m1,
            temperature_by_state=temps8,
            out_node_features=f8,
            out_node_edge_preds=p8,
            out_node_cell_ids=c8,
        )
    with pytest.raises(ValueError, match="calib_slope"):
        _calibrate_and_permute_tree_triton(
            torch.zeros((1, 6), dtype=torch.float32),
            torch.zeros((1, 6), dtype=torch.int64),
            torch.full((1, 6), -1, dtype=torch.int64),
            torch.arange(2, dtype=torch.int64).unsqueeze(0),
            torch.empty(0, dtype=torch.float32),
            torch.zeros(4, dtype=torch.float32),
            (2,),
        )
    # Public entrypoint fails fast when scatter_obs_by_req_idx=True without calib
    with pytest.raises(ValueError, match="calib_slope"):
        build_compact_markov_tree(
            torch.zeros((1, 2, 8), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int64),
            lambda x: x,
            lambda x: torch.zeros((x.shape[0], 8)),
            num_drafts=2,
            beam_widths=(2,),
            scatter_obs_by_req_idx=True,
        )


@requires_cuda
def test_tree_builder_scatter_obs_oob_and_bank_isolation():
    """GPU OOB positive/negative req_idx_mapping leaves all non-target
    rows untouched and safely defaults OOB rows to greedy bank 0."""
    from vllm.v1.worker.gpu.spec_decode.dspark.tree_builder import (
        _calibrate_and_permute_tree_triton,
        markov_tree_pool_and_cells,
        markov_tree_step_specs,
    )

    device = torch.device("cuda")
    widths = (4, 4, 4, 4)
    m_drafts = 15
    step_specs = markov_tree_step_specs(widths, max_parents=m_drafts)
    p_total = step_specs[-1][3] + step_specs[-1][1] * step_specs[-1][2]
    _, base_cells = markov_tree_pool_and_cells(widths)
    obs_rows = 4
    batch = 3

    # Valid rooted parent table by depth (depth 0 -> -1, depth d -> depth d-1).
    par_list: list[int] = []
    prev_off = -1
    for depth_idx, (_, n_par, k_ch, pool_off, _) in enumerate(step_specs):
        for p_i in range(n_par):
            parent_pidx = -1 if depth_idx == 0 else prev_off + p_i
            par_list.extend([parent_pidx] * k_ch)
        prev_off = pool_off
    assert len(par_list) == p_total

    import math

    all_par = (
        torch.tensor(par_list, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(batch, p_total)
        .contiguous()
    )
    # Use -log(4) so bank 0 simplex-normalizes to 0.25 while bank 1 stays
    # strictly below simplex cap at ~0.148135 (clearly separating both banks).
    all_lp = torch.full(
        (batch, p_total), -math.log(4.0), dtype=torch.float32, device=device
    )
    all_tok = (
        torch.arange(batch * p_total, dtype=torch.int32, device=device)
        .view(batch, p_total)
        .contiguous()
    )
    top_pidx = (
        torch.arange(m_drafts, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(batch, m_drafts)
        .contiguous()
    )
    # Distinct greedy (bank 0) vs stochastic (bank 1) parameters; use strided
    # non-contiguous slope to cover `.contiguous()` normalization in launch.
    slope = torch.tensor([1.0, 99.0, 0.5, 99.0], dtype=torch.float32, device=device)[
        ::2
    ]
    assert not slope.is_contiguous()
    intercepts = torch.cat(
        [
            torch.full((base_cells,), 0.8, dtype=torch.float32, device=device),
            torch.full((base_cells,), -1.2, dtype=torch.float32, device=device),
        ]
    )
    # Physical tail temperatures > 0 to prove OOB positive index does NOT read tail
    temp_full = torch.tensor(
        [0.0, 0.7, 0.0, 0.0, 0.9, 0.9, 0.9, 0.9], dtype=torch.float32, device=device
    )
    obs_feat_full = torch.full(
        (obs_rows + 4, m_drafts), -77.0, dtype=torch.float32, device=device
    )
    obs_pred_full = torch.full(
        (obs_rows + 4, m_drafts), -88.0, dtype=torch.float32, device=device
    )
    obs_cid_full = torch.full(
        (obs_rows + 4, m_drafts), -99, dtype=torch.int32, device=device
    )
    req_idx = torch.tensor([1, 6, -1], dtype=torch.int64, device=device)

    prop = _calibrate_and_permute_tree_triton(
        all_lp,
        all_tok,
        all_par,
        top_pidx,
        slope,
        intercepts,
        widths,
        max_parents=m_drafts,
        req_idx_mapping=req_idx,
        temperature_by_state=temp_full[:obs_rows],
        base_num_cells=base_cells,
        scatter_obs_by_req_idx=True,
        out_node_features=obs_feat_full[:obs_rows],
        out_node_edge_preds=obs_pred_full[:obs_rows],
        out_node_cell_ids=obs_cid_full[:obs_rows],
    )
    torch.accelerator.synchronize()

    # Exact PyTorch reference oracle: row 0 -> stochastic bank, rows 1/2 -> greedy bank.
    ref = _calibrate_and_permute_tree_ref(
        all_lp,
        all_tok.to(torch.int64),
        all_par.to(torch.int64),
        top_pidx.to(torch.int64),
        slope.contiguous(),
        intercepts,
        step_specs,
        cell_offset_by_req=torch.tensor(
            [base_cells, 0, 0], dtype=torch.int64, device=device
        ),
    )

    # All non-target rows (0, 2, 3 and physical tail 4..7) remain untouched sentinels.
    untouched = [0, 2, 3, 4, 5, 6, 7]
    assert torch.all(obs_feat_full[untouched] == -77.0)
    assert torch.all(obs_pred_full[untouched] == -88.0)
    assert torch.all(obs_cid_full[untouched] == -99)

    # In-bounds slot 1 matches reference features, edge preds, and cell IDs exactly.
    assert torch.allclose(obs_feat_full[1], ref.node_features[0], atol=1e-4)
    assert torch.allclose(obs_pred_full[1], ref.node_edge_preds[0], atol=1e-4)
    assert torch.equal(obs_cid_full[1], ref.node_cell_ids[0])
    assert torch.all(obs_cid_full[1] >= base_cells)
    assert torch.all(obs_cid_full[1] < 2 * base_cells)

    # All 3 rows match reference scores; OOB rows [6, -1] select greedy bank (~0.25)
    # while valid stochastic row 0 stays strictly lower (~0.148135).
    assert torch.allclose(prop.node_scores, ref.node_scores, atol=1e-5)
    assert torch.allclose(prop.node_scores[1], prop.node_scores[2], atol=1e-6)
    assert float(prop.node_scores[1, 0]) == pytest.approx(0.25, abs=1e-4)
    assert float(prop.node_scores[0, 0]) == pytest.approx(0.148135, abs=1e-4)
    assert float(prop.node_scores[1, 0]) > float(prop.node_scores[0, 0]) + 0.05


@requires_cuda
def test_spec_tree_inputs_runtime_flags_single_specialization():
    """Runtime (is_dummy, has_prefill_len) flags handle all 4 combos,
    padding/empty/short-prefill/over-width/branching/u=62, with 1 Triton key."""
    from triton import knobs

    from vllm.v1.worker.gpu.spec_decode.tree_core import (
        SpecTreeInputs,
        _apply_spec_tree_positions_and_masks_kernel,
    )

    device = torch.device("cuda")
    m_rows = 63  # includes u = 62 (MAX_TREE_DRAFTS)
    sti = SpecTreeInputs(max_num_reqs=8, num_rows=m_rows, device=device)

    # Branching parent tree on slot 1 (used to verify has_prefill_len gating):
    # root=0, nodes 1 & 2 -> parent 0, node 3 -> parent 1.
    par_slot1 = [-1, 0, 0, 1] + [u - 1 for u in range(4, m_rows)]
    sti.parents_by_req[1] = torch.tensor(par_slot1, dtype=torch.int32, device=device)

    # Branching parent tree on slot 2:
    # root=0, nodes 1..4 -> parent 0, node 5 -> 2, ..., u=62 -> 61.
    par_slot2 = [-1, 0, 0, 0, 0, 2] + [u - 1 for u in range(6, m_rows)]
    sti.parents_by_req[2] = torch.tensor(par_slot2, dtype=torch.int32, device=device)

    # Multi-req batch:
    # row 0: qlen=0 (empty -> chain)
    # row 1: prefilling row (slot 1, qlen=4, root_pos=5 < prefill_len=20)
    # row 2: active branching decode row (slot 2, qlen=63, root_pos=100 >= 10)
    # row 3: padded row (b >= num_reqs=3 -> chain)
    qsl = torch.tensor(
        [0, 0, 4, 4 + m_rows, 4 + m_rows], dtype=torch.int32, device=device
    )
    idx_map = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
    prefill_len = torch.tensor(
        [0, 20, 10, 0, 0, 0, 0, 0], dtype=torch.int32, device=device
    )
    base_pos = torch.arange(4 + m_rows, dtype=torch.int64, device=device)
    base_pos[0:4] = torch.tensor([5, 6, 7, 8], dtype=torch.int64, device=device)
    base_pos[4 : 4 + m_rows] = 100 + torch.arange(
        m_rows, dtype=torch.int64, device=device
    )

    def _run(dummy: bool, pass_plen: bool):
        pos = base_pos.clone()
        batch = SimpleNamespace(
            num_reqs=3,
            num_reqs_after_padding=4,
            positions=pos,
            idx_mapping=idx_map,
            query_start_loc=qsl,
            spec_tree_parents=None,
            spec_tree_ancestor_masks=None,
        )
        sti.apply(
            batch,
            prefill_len=(prefill_len if pass_plen else None),
            dummy=dummy,
        )
        torch.accelerator.synchronize()
        return (
            pos.cpu().tolist(),
            batch.spec_tree_parents.cpu().tolist(),
            batch.spec_tree_ancestor_masks.cpu().tolist(),
        )

    def _cache_keys() -> dict[int, set[object]]:
        out: dict[int, set[object]] = {}
        for (
            dev_id,
            entry,
        ) in _apply_spec_tree_positions_and_masks_kernel.device_caches.items():
            cache_dict = entry[0] if isinstance(entry, tuple) else entry
            if isinstance(cache_dict, dict):
                out[dev_id] = set(cache_dict.keys())
        return out

    # Warm up once on (dummy=True, pass_plen=False) like capture_model(), then
    # assert zero subsequent JIT compilations and identical Triton cache keys.
    pos_10, par_10, mask_10 = _run(dummy=True, pass_plen=False)
    keys_before = _cache_keys()
    assert sum(len(k) for k in keys_before.values()) >= 1
    compiled_after_warmup: list[str] = []
    prev_hook = knobs.runtime.jit_post_compile_hook

    def _rec_hook(**kwargs):
        fn = kwargs.get("fn")
        compiled_after_warmup.append(getattr(fn, "name", "<unknown>"))
        if prev_hook is not None:
            return prev_hook(**kwargs)
        return None

    knobs.runtime.jit_post_compile_hook = _rec_hook
    try:
        pos_11, par_11, _ = _run(dummy=True, pass_plen=True)
        pos_00, par_00, mask_00 = _run(dummy=False, pass_plen=False)
        pos_01, par_01, mask_01 = _run(dummy=False, pass_plen=True)

        # B=1 & over-width (qlen = m_rows + 1 > M -> chain fallback)
        b1_pos = torch.arange(m_rows + 1, dtype=torch.int64, device=device) + 50
        b1_batch = SimpleNamespace(
            num_reqs=1,
            num_reqs_after_padding=1,
            positions=b1_pos.clone(),
            idx_mapping=torch.tensor([2], dtype=torch.int64, device=device),
            query_start_loc=torch.tensor(
                [0, m_rows + 1], dtype=torch.int32, device=device
            ),
            spec_tree_parents=None,
            spec_tree_ancestor_masks=None,
        )
        sti.apply(b1_batch, prefill_len=prefill_len, dummy=False)
        torch.accelerator.synchronize()
    finally:
        knobs.runtime.jit_post_compile_hook = prev_hook

    assert compiled_after_warmup == []
    assert _cache_keys() == keys_before

    # (1, 0) & (1, 1): all rows emit linear chain and leave positions untouched.
    assert par_10[1][:4] == [-1, 0, 1, 2]
    assert par_10[2][:6] == [-1, 0, 1, 2, 3, 4]
    assert par_11[1][:4] == [-1, 0, 1, 2]
    assert par_11[2][:6] == [-1, 0, 1, 2, 3, 4]
    assert pos_10 == base_pos.cpu().tolist()
    assert pos_11 == base_pos.cpu().tolist()
    assert mask_10[2][62] == (1 << 63) - 1

    # (0, 1): row 1 is prefilling (5 < 20 -> chain), row 2 uses branching tree.
    assert par_01[0][:4] == [-1, 0, 1, 2]
    assert par_01[1][:4] == [-1, 0, 1, 2]
    assert pos_01[0:4] == [5, 6, 7, 8]
    assert par_01[3][:4] == [-1, 0, 1, 2]
    assert par_01[2][:6] == [-1, 0, 0, 0, 0, 2]
    # Branching depths on row 2: root=100, 1..4=101, 5 (child of 2)=102, 62=159.
    assert pos_01[4 : 4 + 6] == [100, 101, 101, 101, 101, 102]
    assert pos_01[4 + 62] == 102 + (62 - 5)
    # Node 5's ancestor mask is {0, 2, 5}; sibling 1 excluded from u=62 branch.
    assert mask_01[2][5] == (1 << 0) | (1 << 2) | (1 << 5)
    assert (mask_01[2][62] >> 62) & 1 == 1
    assert (mask_01[2][62] >> 1) & 1 == 0

    # (0, 0): has_prefill_len=0 ignores prefill_len -> BOTH row 1 and row 2 branch!
    assert par_00[1][:4] == [-1, 0, 0, 1]
    assert pos_00[0:4] == [5, 6, 6, 7]
    assert mask_00[1][3] == (1 << 0) | (1 << 1) | (1 << 3)
    assert par_00[2][:6] == [-1, 0, 0, 0, 0, 2]
    assert pos_00[4 : 4 + 6] == [100, 101, 101, 101, 101, 102]
    assert mask_00[2][5] == (1 << 0) | (1 << 2) | (1 << 5)

    # B=1 & over-width falls back to chain and preserves positions.
    assert b1_batch.spec_tree_parents[0, :6].cpu().tolist() == [-1, 0, 1, 2, 3, 4]
    assert b1_batch.positions.cpu().tolist() == b1_pos.cpu().tolist()


def test_validate_tree_target_attention_layers_requires_explicit_backend_opt_in(
    monkeypatch,
):
    """Subclasses of TritonAttentionBackend must explicitly opt in to tree verify."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.rocm_rdna_attn import RocmRdnaAttentionBackend
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend,
        TritonAttentionImpl,
    )
    from vllm.v1.attention.backends.triton_attn_diffkv import (
        TritonAttentionDiffKVBackend,
    )
    from vllm.v1.worker.gpu.spec_decode.tree_core import (
        validate_tree_target_attention_layers,
    )

    class _InheritedBackend(TritonAttentionBackend):
        pass

    class _ExplicitOptInBackend(TritonAttentionBackend):
        supports_spec_tree_verify = True

    impl = TritonAttentionImpl.__new__(TritonAttentionImpl)
    impl.attn_type = AttentionType.DECODER
    impl._is_per_token_head_quant = False
    impl.kv_cache_dtype = "auto"
    impl.kv_sharing_target_layer_name = None
    impl.sinks = None
    impl.alibi_slopes = None
    impl.chunk_lookback = -1
    impl.num_heads = 8
    impl.num_kv_heads = 2
    impl.head_size = 128

    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(is_mm_prefix_lm=False, rswa_window=None)
    )

    def _run_with(backend_cls):
        layer = SimpleNamespace(
            is_draft_layer=False,
            kv_sharing_target_layer_name=None,
            use_mm_prefix=False,
            impl=impl,
            get_attn_backend=lambda: backend_cls,
        )
        monkeypatch.setattr(
            "vllm.config.get_layers_from_vllm_config",
            lambda _cfg, _cls: {"model.layers.0.self_attn.attn": layer},
        )
        return validate_tree_target_attention_layers(vllm_cfg, torch.bfloat16)

    # Concrete opted-in backends pass.
    assert _run_with(TritonAttentionBackend) == [impl]
    assert _run_with(_ExplicitOptInBackend) == [impl]

    # Inherited Triton subclasses that do not explicitly opt in must fail closed.
    for rejected in (
        TritonAttentionDiffKVBackend,
        RocmRdnaAttentionBackend,
        _InheritedBackend,
    ):
        with pytest.raises(
            ValueError,
            match="does not explicitly opt in to speculative tree verification",
        ):
            _run_with(rejected)

    # Composite multi-variant and delegating singleton impls must fail closed
    # even on an opted-in backend, while ordinary TritonAttentionImpl (whose
    # inherited get_impl_variants returns (self,)) passes above.
    class _CompositeLikeImpl(TritonAttentionImpl):
        def get_impl_variants(self):
            return (self, self)

    class _DelegatingSingletonImpl(TritonAttentionImpl):
        def get_impl_variants(self):
            return (impl,)

    for bad_cls in (_CompositeLikeImpl, _DelegatingSingletonImpl):
        bad_impl = bad_cls.__new__(bad_cls)
        bad_layer = SimpleNamespace(
            is_draft_layer=False,
            kv_sharing_target_layer_name=None,
            use_mm_prefix=False,
            impl=bad_impl,
            get_attn_backend=lambda: TritonAttentionBackend,
        )
        monkeypatch.setattr(
            "vllm.config.get_layers_from_vllm_config",
            lambda _cfg, _cls, _layer=bad_layer: {
                "model.layers.0.self_attn.attn": _layer
            },
        )
        with pytest.raises(ValueError, match="composite impl"):
            validate_tree_target_attention_layers(vllm_cfg, torch.bfloat16)


@requires_cuda
def test_tree_attention_backend_conformance_sibling_isolation_and_cross_page_commit():
    """Cross-backend conformance: pre-placed sibling perturbation isolation and
    non-identity accepted-path commit across a KV page boundary."""
    torch.manual_seed(123)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_q_heads = 8
    num_kv_heads = 2
    head_dim = 64
    block_size = 16
    num_blocks = 8

    # Topology: root 0 -> sibling 1 (placed BEFORE chosen child!), root 0 -> child 2 ->
    # grandchild 3, sibling 1 -> child 4. Accepted path is non-identity [0, 2, 3].
    parents = [-1, 0, 0, 2, 1]
    qlen = len(parents)
    prefix_len = 15  # accepted path [0, 2, 3] lands on pos 15 (blk 2) & 16, 17 (blk 5)
    qsl = torch.tensor([0, qlen], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([prefix_len + qlen], dtype=torch.int32, device=device)
    ancestor_masks = torch.tensor(
        [_ancestor_masks_from_parents(parents)], dtype=torch.int64, device=device
    )
    block_table = torch.tensor([[2, 5, 7]], dtype=torch.int32, device=device)

    q = torch.randn((qlen, num_q_heads, head_dim), dtype=dtype, device=device)
    k_tree = torch.randn((qlen, num_kv_heads, head_dim), dtype=dtype, device=device)
    v_tree = torch.randn((qlen, num_kv_heads, head_dim), dtype=dtype, device=device)
    key_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device=device
    )
    value_cache = torch.randn_like(key_cache)
    key_cache_orig = key_cache.clone()
    value_cache_orig = value_cache.clone()

    scale = head_dim**-0.5
    out_base = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q=q,
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        out=out_base,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        max_query_len=qlen,
        softmax_scale=scale,
    )

    # Verification must leave main PagedKV untouched.
    assert torch.equal(key_cache, key_cache_orig)
    assert torch.equal(value_cache, value_cache_orig)

    # Perturb pre-placed non-ancestor siblings (nodes 1 and 4): accepted path [0, 2, 3]
    # must remain bit-exact invariant.
    k_sib = k_tree.clone()
    v_sib = v_tree.clone()
    k_sib[[1, 4]] += 50.0
    v_sib[[1, 4]] -= 50.0
    out_sib = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q=q,
        k_tree=k_sib,
        v_tree=v_sib,
        key_cache=key_cache,
        value_cache=value_cache,
        out=out_sib,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        max_query_len=qlen,
        softmax_scale=scale,
    )
    assert torch.equal(out_base[[0, 2, 3]], out_sib[[0, 2, 3]])

    # Positive control: perturbing visible ancestor root 0's V must move nodes 2 and 3.
    v_root = v_tree.clone()
    v_root[0] += 50.0
    out_root = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q=q,
        k_tree=k_tree,
        v_tree=v_root,
        key_cache=key_cache,
        value_cache=value_cache,
        out=out_root,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        max_query_len=qlen,
        softmax_scale=scale,
    )
    assert (out_root[2] - out_base[2]).abs().max().item() > 0.1
    assert (out_root[3] - out_base[3]).abs().max().item() > 0.1

    # Deferred commit of non-identity path [0, 2, 3] across page boundary 15 -> 16.
    accepted_path = torch.tensor([[0, 2, 3, 0, 0]], dtype=torch.int32, device=device)
    accepted_path_len = torch.tensor([3], dtype=torch.int32, device=device)
    commit_accepted_tree_kv(
        k_tree=k_tree,
        v_tree=v_tree,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        accepted_path=accepted_path,
        accepted_path_len=accepted_path_len,
    )

    committed = [(2, 15, 0), (5, 0, 2), (5, 1, 3)]
    written = {(blk, off) for blk, off, _ in committed}
    for blk, off, src_tok in committed:
        assert torch.equal(key_cache[blk, off], k_tree[src_tok])
        assert torch.equal(value_cache[blk, off], v_tree[src_tok])

    # Every committed prefix slot and untouched tail/other-block slot stays bit-exact.
    for blk in range(num_blocks):
        for off in range(block_size):
            if (blk, off) not in written:
                assert torch.equal(key_cache[blk, off], key_cache_orig[blk, off])
                assert torch.equal(value_cache[blk, off], value_cache_orig[blk, off])


def test_warmup_kernels_runs_mixed_prefill_tree_decode_step(monkeypatch):
    """Generic _warmup_kernels must run a real mixed prefill + tree decode step
    whenever spec_tree_inputs is active so slot-masking and mixed dual-plane
    tree kernels compile before jit_monitor_mode='error' activates."""
    from tests.v1.core.utils import new_kv_cache_group
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
    from vllm.v1.worker.gpu import warmup

    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    def _run(spec_tree_inputs):
        group = new_kv_cache_group(
            ["layer0"],
            AttentionSpec(
                block_size=16,
                num_kv_heads=2,
                head_size=64,
                dtype=torch.bfloat16,
            ),
        )
        runner = SimpleNamespace(
            num_speculative_steps=3,
            speculative_config=SimpleNamespace(max_num_new_slots_for_drafting=0),
            decode_query_len=4,
            is_pooling_model=False,
            is_encoder_decoder=False,
            is_last_pp_rank=False,
            max_num_reqs=4,
            max_num_tokens=2048,
            max_model_len=128,
            model_config=SimpleNamespace(get_vocab_size=lambda: 128),
            model_state=SimpleNamespace(max_encoder_len=0),
            scheduler_config=SimpleNamespace(
                max_num_seqs=4, max_num_batched_tokens=2048
            ),
            kv_cache_config=KVCacheConfig(
                num_blocks=64, kv_cache_tensors=[], kv_cache_groups=[group]
            ),
            vllm_config=SimpleNamespace(
                num_lookahead_tokens=3,
                num_scheduled_spec_tokens=3,
                is_mm_encoder_only=False,
                scheduler_config=SimpleNamespace(max_num_active_seqs=None),
                cache_config=SimpleNamespace(enable_prefix_caching=False),
                parallel_config=SimpleNamespace(
                    decode_context_parallel_size=1,
                    max_dcp_size=1,
                ),
            ),
            spec_tree_inputs=spec_tree_inputs,
            speculator=SimpleNamespace(reset_state=lambda: None, num_query_per_req=4),
            _max_spec_dummy_reqs=lambda: 4,
            kv_block_zeroer=None,
            kv_connector=SimpleNamespace(set_disabled=lambda _v: None),
            extensible_kv_cache=None,
            block_tables=SimpleNamespace(redirect_writes_to_null_block=False),
        )
        executed = []
        warmup._warmup_kernels(
            runner,
            worker_execute_model=executed.append,
            worker_sample_tokens=lambda _g: None,
            greedy=True,
        )
        return [
            o
            for o in executed
            if o.scheduled_new_reqs
            and o.scheduled_cached_reqs.req_ids
            and o.scheduled_spec_decode_tokens
        ]

    # Non-tree warmup emits no mixed prefill + decode step.
    assert _run(spec_tree_inputs=None) == []

    # Tree-enabled warmup emits one mixed prefill + tree decode step.
    mixed_steps = _run(spec_tree_inputs=object())
    assert len(mixed_steps) == 1
    mixed = mixed_steps[0]
    assert len(mixed.scheduled_new_reqs) == 1
    assert len(mixed.scheduled_cached_reqs.req_ids) == 1
    cached_id = mixed.scheduled_cached_reqs.req_ids[0]
    assert len(mixed.scheduled_spec_decode_tokens[cached_id]) == 3


def test_dspark_hash_factors_unchanged_without_tree_and_class_defaults():
    """Non-tree DSpark hash_factors must match upstream (enable_av, draft_tp),
    and DSparkSpeculator.__new__ must expose safe None class defaults."""
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    cfg_linear = DSparkSpeculatorConfig(
        SimpleNamespace(
            enable_adaptive_verification=True,
            draft_tensor_parallel_size=4,
            dspark_tree_num_drafts=None,
            dspark_tree_beam_widths=None,
        )
    )
    assert cfg_linear.hash_factors() == [True, 4]

    cfg_tree = DSparkSpeculatorConfig(
        SimpleNamespace(
            enable_adaptive_verification=False,
            draft_tensor_parallel_size=1,
            dspark_tree_num_drafts=15,
            dspark_tree_beam_widths=[5, 4, 3],
        )
    )
    assert cfg_tree.hash_factors() == [False, 1, 15, [5, 4, 3]]

    bare = DSparkSpeculator.__new__(DSparkSpeculator)
    assert bare.tree_spec_config is None
    assert bare.tree_parents_out is None
    assert bare.tree_acceptance_estimator is None
    assert bare.chain_acceptance_estimator is None
    assert bare.supports_dual_chain_mode is False


def test_clear_layer_kv_caches_invalidates_tree_kv_commit_ptr_cache():
    """Clearing KV caches on sleep/reset drops cached device data_ptr tables."""
    from vllm.v1.worker.gpu.spec_decode import tree_core as tc_mod

    tc_mod._TREE_KV_COMMIT_PTR_CACHE[(0, 1, 2)] = (
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
        torch.zeros(1, dtype=torch.int64),
    )
    assert tc_mod._TREE_KV_COMMIT_PTR_CACHE
    clear_layer_kv_caches({})
    assert not tc_mod._TREE_KV_COMMIT_PTR_CACHE


def test_flash_attention_backend_explicit_tree_opt_in_and_fail_closed(monkeypatch):
    """FlashAttentionBackend opts in via cls.__dict__, subclasses do not inherit,
    and FlashAttentionImpl.validate_spec_tree_verify fails closed on bypass/DCP/FP8."""
    from vllm.platforms import current_platform
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionBackend,
        FlashAttentionImpl,
    )
    from vllm.v1.attention.backends.flash_attn_diffkv import (
        FlashAttentionDiffKVBackend,
    )

    assert "supports_spec_tree_verify" in FlashAttentionBackend.__dict__
    assert FlashAttentionBackend.supports_spec_tree_verify is True
    assert "supports_spec_tree_verify" not in FlashAttentionDiffKVBackend.__dict__

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    impl = FlashAttentionImpl.__new__(FlashAttentionImpl)
    impl.num_heads = 32
    impl.num_kv_heads = 8
    impl.head_size = 128
    impl.attn_type = AttentionType.DECODER
    impl.kv_cache_dtype = "auto"
    impl.kv_sharing_target_layer_name = None
    impl.sinks = None
    impl.alibi_slopes = None
    impl.dcp_world_size = 1

    layer = SimpleNamespace(
        kv_sharing_target_layer_name=None,
        use_mm_prefix=False,
        kv_cache_update_bypass=False,
    )
    impl.validate_spec_tree_verify(layer, torch.bfloat16)

    layer.kv_cache_update_bypass = True
    with pytest.raises(ValueError, match="kv_cache_update_bypass"):
        impl.validate_spec_tree_verify(layer, torch.bfloat16)

    layer.kv_cache_update_bypass = False
    impl.kv_cache_dtype = "fp8"
    with pytest.raises(ValueError, match="quantized"):
        impl.validate_spec_tree_verify(layer, torch.bfloat16)


@requires_cuda
def test_flash_attention_impl_hybrid_tree_forward_and_batched_commit_parity():
    """FlashAttentionImpl dispatches tree-verify steps to Dual-Plane Triton on
    its native [num_blocks, num_kv_heads, block_size, 2*head_size] KV cache
    and supports 1-launch batched commit via tree_kv_commit_tensors()."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionImpl,
        FlashAttentionMetadata,
    )
    from vllm.v1.worker.gpu.spec_decode.tree_core import commit_accepted_tree_states

    device = torch.device("cuda")
    torch.manual_seed(17)
    num_blocks, block_size = 6, 16
    num_heads, num_kv_heads, head_size = 8, 2, 64
    prefix_len, qlen = 15, 5
    scale = head_size**-0.5

    kv_cache = torch.randn(
        (num_blocks, num_kv_heads, block_size, 2 * head_size),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache_orig = kv_cache.clone()
    q = torch.randn((qlen, num_heads, head_size), dtype=torch.bfloat16, device=device)
    k = torch.randn(
        (qlen, num_kv_heads, head_size), dtype=torch.bfloat16, device=device
    )
    v = torch.randn(
        (qlen, num_kv_heads, head_size), dtype=torch.bfloat16, device=device
    )
    block_table = torch.tensor([[2, 5, 0, 0]], dtype=torch.int32, device=device)
    qsl = torch.tensor([0, qlen], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([prefix_len + qlen], dtype=torch.int32, device=device)
    slot_mapping = torch.full((qlen,), -1, dtype=torch.int64, device=device)
    ancestor_masks = torch.tensor(
        [[0b00001, 0b00011, 0b00101, 0b01101, 0b10011]],
        dtype=torch.int64,
        device=device,
    )

    impl = FlashAttentionImpl.__new__(FlashAttentionImpl)
    impl.num_heads = num_heads
    impl.num_kv_heads = num_kv_heads
    impl.head_size = head_size
    impl.scale = scale
    impl.logits_soft_cap = 0
    impl.sliding_window = (-1, -1)
    impl.attn_type = AttentionType.DECODER
    impl.kv_cache_dtype = "auto"
    impl.kv_sharing_target_layer_name = None
    impl.sinks = None
    impl.alibi_slopes = None
    impl.dcp_world_size = 1
    impl.vllm_flash_attn_version = 3
    impl.allocate_tree_scratch(qlen, torch.bfloat16, device)

    meta = FlashAttentionMetadata(
        num_actual_tokens=qlen,
        max_query_len=qlen,
        query_start_loc=qsl,
        max_seq_len=prefix_len + qlen,
        seq_lens=seq_lens,
        block_table=block_table,
        slot_mapping=slot_mapping,
        causal=True,
        spec_tree_ancestor_masks=ancestor_masks,
    )
    out_fa_hybrid = torch.empty_like(q)
    impl.forward(
        layer=torch.nn.Module(),
        query=q,
        key=k,
        value=v,
        kv_cache=kv_cache,
        attn_metadata=meta,
        output=out_fa_hybrid,
    )
    assert torch.equal(kv_cache, kv_cache_orig)

    k_view, v_view = kv_cache.transpose(1, 2).split(head_size, dim=-1)
    out_ref = torch.empty_like(q)
    triton_dual_plane_tree_attention(
        q=q,
        k_tree=k,
        v_tree=v,
        key_cache=k_view,
        value_cache=v_view,
        out=out_ref,
        block_table=block_table,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        ancestor_masks=ancestor_masks,
        max_query_len=qlen,
        softmax_scale=scale,
    )
    assert torch.equal(out_fa_hybrid, out_ref)

    # Verify the batched commit kernel commits cleanly across 2 FA layers.
    kv_cache_2 = torch.randn_like(kv_cache)
    k_2 = torch.randn_like(k)
    v_2 = torch.randn_like(v)
    impl_2 = FlashAttentionImpl.__new__(FlashAttentionImpl)
    impl_2.num_heads = num_heads
    impl_2.num_kv_heads = num_kv_heads
    impl_2.head_size = head_size
    impl_2.scale = scale
    impl_2.logits_soft_cap = 0
    impl_2.sliding_window = (-1, -1)
    impl_2.attn_type = AttentionType.DECODER
    impl_2.kv_cache_dtype = "auto"
    impl_2.kv_sharing_target_layer_name = None
    impl_2.sinks = None
    impl_2.alibi_slopes = None
    impl_2.dcp_world_size = 1
    impl_2.vllm_flash_attn_version = 3
    impl_2.allocate_tree_scratch(qlen, torch.bfloat16, device)
    out_fa_2 = torch.empty_like(q)
    impl_2.forward(
        layer=torch.nn.Module(),
        query=q,
        key=k_2,
        value=v_2,
        kv_cache=kv_cache_2,
        attn_metadata=meta,
        output=out_fa_2,
    )
    assert impl.tree_kv_commit_tensors() is not None
    assert impl_2.tree_kv_commit_tensors() is not None
    accepted_path = torch.tensor([[0, 2, 3, 0, 0]], dtype=torch.int32, device=device)
    accepted_path_len = torch.tensor([3], dtype=torch.int32, device=device)
    fake_group = SimpleNamespace(map_to_kernel_block_table=lambda bt: bt)
    fake_batch = SimpleNamespace(
        num_reqs=1,
        has_prefill=False,
        positions=torch.arange(prefix_len, prefix_len + qlen, device=device),
        query_start_loc=qsl,
        seq_lens=seq_lens,
        idx_mapping=torch.zeros(1, dtype=torch.int64, device=device),
        spec_tree_path=accepted_path,
        spec_tree_path_len=accepted_path_len,
    )
    commit_len = commit_accepted_tree_states(
        [
            (0, "fa_layer_0", fake_group, impl),
            (0, "fa_layer_1", fake_group, impl_2),
        ],
        fake_batch,  # type: ignore[arg-type]
        attn_metadata=None,
        block_tables=(block_table,),
        prefill_len_gpu=torch.zeros(1, dtype=torch.int32, device=device),
        draft_hidden_states=None,
        spec_hidden_states=None,
        aux_hidden_states=None,
        drafter_consumes_only_aux=False,
        mask_prefill=False,
    )
    assert commit_len.tolist() == [3]
    k_after, v_after = kv_cache.transpose(1, 2).split(head_size, dim=-1)
    k2_after, v2_after = kv_cache_2.transpose(1, 2).split(head_size, dim=-1)
    for blk, off, src in ((2, 15, 0), (5, 0, 2), (5, 1, 3)):
        assert torch.equal(k_after[blk, off], k[src])
        assert torch.equal(v_after[blk, off], v[src])
        assert torch.equal(k2_after[blk, off], k_2[src])
        assert torch.equal(v2_after[blk, off], v_2[src])


def test_flash_attention_builder_tree_verify_first_does_not_poison_aot_swa(
    monkeypatch,
):
    """A tree-verify build() with aot_schedule=False must not lock
    aot_sliding_window=(-1, -1) before the first real AOT build() resolves SWA."""
    from vllm.v1.attention.backends import flash_attn as fa_mod
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder

    builder = FlashAttentionMetadataBuilder.__new__(FlashAttentionMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(block_size=16, cache_dtype="auto"),
    )
    builder.model_config = builder.vllm_config.model_config
    builder.cache_config = builder.vllm_config.cache_config
    builder.use_doc_segments = False
    builder.kv_cache_dtype = torch.bfloat16
    builder.block_size = 16
    builder.mm_prefix_query_ranges_np = None
    builder.rswa_window = None
    builder.aot_schedule = True
    builder.aot_sliding_window = None
    builder.use_full_cuda_graph = False
    builder.max_cudagraph_size = None
    builder.max_num_splits = 0
    builder.num_heads_q = 8
    builder.num_heads_kv = 2
    builder.headdim = 64
    builder.headdim_v = 64
    builder.dcp_world_size = 1
    builder.dcp_local_seq_lens = None
    builder.num_gathered_q_heads = 8
    builder.fa_version = 3
    builder.split_mixed_batch = False
    builder.use_cascade = False
    builder.cascade_attention_enabled = False
    builder.supports_mm_prefix = False
    builder._scheduler_metadata = None
    builder._tree_softmax_segm_output = None
    builder._tree_softmax_segm_max = None
    builder._tree_softmax_segm_expsum = None

    swa_calls: list[int] = []
    monkeypatch.setattr(
        fa_mod,
        "_get_sliding_window_configs",
        lambda _cfg: swa_calls.append(1) or {(4096, 0)},
    )
    monkeypatch.setattr(
        fa_mod,
        "get_scheduler_metadata",
        lambda **_kw: torch.zeros(1, dtype=torch.int32),
        raising=False,
    )

    def _common(with_tree: bool):
        return SimpleNamespace(
            num_reqs=1,
            num_actual_tokens=4,
            max_query_len=4,
            max_seq_len=16,
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
            seq_lens=torch.tensor([16], dtype=torch.int32),
            _seq_lens_cpu=torch.tensor([16], dtype=torch.int32),
            _num_computed_tokens_cpu=torch.tensor([12], dtype=torch.int32),
            block_table_tensor=torch.zeros((1, 4), dtype=torch.int32),
            slot_mapping=torch.zeros(4, dtype=torch.int64),
            causal=True,
            spec_tree_ancestor_masks=(
                torch.ones((1, 4), dtype=torch.int64) if with_tree else None
            ),
            encoder_seq_lens=None,
            encoder_seq_lens_cpu=None,
            dcp_local_seq_lens=None,
            mm_req_doc_ranges=None,
            rswa_prefix_lens=None,
        )

    meta_tree = builder.build(0, _common(with_tree=True))
    assert meta_tree.spec_tree_ancestor_masks is not None
    assert builder.aot_sliding_window is None
    assert swa_calls == []

    meta_normal = builder.build(0, _common(with_tree=False))
    assert meta_normal.spec_tree_ancestor_masks is None
    assert builder.aot_sliding_window == (4096, 0)
    assert swa_calls == [1]


@requires_cuda
@pytest.mark.parametrize("attn_backend", ["TRITON_ATTN", "FLASH_ATTN"])
def test_dspark_tree_av_e2e_matches_target_and_accepts_tokens(
    vllm_runner,
    tmp_path,
    enable_pickle,
    attn_backend: str,
):
    """End-to-end tiny dummy-weight Qwen3 + Qwen3DSpark tree+AV run matches
    eager target greedy logprobs and records positive accepted token counts
    under both TRITON_ATTN and hybrid FLASH_ATTN (FA3/FA4)."""
    from transformers import Qwen3Config

    from tests.models.utils import check_logprobs_close
    from vllm.config import (
        AttentionConfig,
        CompilationConfig,
        CompilationMode,
        CUDAGraphMode,
    )
    from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
    from vllm.v1.metrics.reader import Counter

    if attn_backend == "FLASH_ATTN" and get_flash_attn_version() not in (3, 4):
        pytest.skip("Hybrid FLASH_ATTN adaptive tree verification requires FA3/FA4")

    target_dir = tmp_path / "target"
    draft_dir = tmp_path / "draft"
    base_cfg = dict(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    target_cfg = Qwen3Config(num_hidden_layers=2, **base_cfg)
    target_cfg.architectures = ["Qwen3ForCausalLM"]
    target_cfg.save_pretrained(target_dir)

    draft_cfg = Qwen3Config(num_hidden_layers=1, **base_cfg)
    draft_cfg.architectures = ["Qwen3DSparkModel"]
    draft_cfg.update(
        dict(
            block_size=4,
            markov_rank=16,
            mask_token_id=0,
            dflash_config={"target_layer_ids": [0, 1], "mask_token_id": 0},
        )
    )
    draft_cfg.save_pretrained(draft_dir)

    def _align_module(mod: torch.nn.Module) -> None:
        for name, param in mod.named_parameters():
            if name.endswith("norm.weight") or "embed_tokens.weight" in name:
                param.data.fill_(1.0)
            elif name.endswith("lm_head.weight"):
                param.data.zero_()
                for rank, tok in enumerate((7, 8, 9, 10, 11)):
                    param.data[tok].fill_(4.0 - 0.75 * rank)
            elif "o_proj" in name or "down_proj" in name or "markov_" in name:
                param.data.zero_()

    def _init_worker_target_and_draft(worker) -> None:
        runner = worker.model_runner
        _align_module(runner.model)
        spec = getattr(runner, "speculator", None)
        draft_model = getattr(spec, "model", None) if spec is not None else None
        if draft_model is not None:
            _align_module(draft_model)
            inner = getattr(draft_model, "model", None)
            rebuild = getattr(inner, "_build_fused_kv_buffers", None)
            if callable(rebuild):
                rebuild()

    common_kwargs = dict(
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=4,
        block_size=16,
        kv_cache_memory_bytes=64 * 1024 * 1024,
        gpu_memory_utilization=0.05,
        enable_prefix_caching=False,
        disable_log_stats=False,
        attention_config=AttentionConfig(backend=attn_backend),
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            cudagraph_capture_sizes=[1, 4, 8, 16, 32],
        ),
    )
    prompts = [[3, 4, 5], [9, 10, 11, 12]]
    sampling = SamplingParams(temperature=0, max_tokens=12, ignore_eos=True, logprobs=5)

    with vllm_runner(
        str(target_dir),
        speculative_config=dict(
            method="dspark",
            model=str(draft_dir),
            num_speculative_tokens=7,
            dspark_tree_num_drafts=7,
            dspark_tree_beam_widths=[3, 2, 2],
            enable_adaptive_verification=True,
        ),
        **common_kwargs,
    ) as model:
        model.collective_rpc(_init_worker_target_and_draft)
        actual = model.generate_w_logprobs(prompts, sampling, use_tqdm=False)
        metrics = {
            m.name: m.value for m in model.llm.get_metrics() if isinstance(m, Counter)
        }
        assert metrics.get("vllm:spec_decode_num_verified_tokens", 0) > 0
        assert metrics.get("vllm:spec_decode_num_accepted_tokens", 0) > 0

    with vllm_runner(str(target_dir), enforce_eager=True, **common_kwargs) as ref_model:
        ref_model.collective_rpc(_init_worker_target_and_draft)
        expected = ref_model.generate_w_logprobs(prompts, sampling, use_tqdm=False)

    check_logprobs_close(
        outputs_0_lst=expected,
        outputs_1_lst=actual,
        name_0="target",
        name_1=f"dspark-tree-av-{attn_backend.lower()}",
    )


def test_dspark_resolve_num_spec_tokens_preserves_inkling2_and_speculators():
    """Inkling2 dspark_block_size=7 (already block_size-1) must stay 7 while
    speculators fill-in block_size=7 with sample_from_anchor=False yields 6."""
    from vllm.models.inkling2.configs import Inkling2DSparkConfig
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    inkling_cfg = Inkling2DSparkConfig(block_size=8)
    spec_inkling = SimpleNamespace(
        dspark_tree_num_drafts=None,
        num_speculative_tokens=None,
        draft_model_config=SimpleNamespace(hf_config=inkling_cfg),
    )
    DSparkSpeculatorConfig.resolve_num_speculative_tokens(spec_inkling)
    assert spec_inkling.num_speculative_tokens == 7

    # Explicit num_speculative_tokens=7 also preserved.
    spec_inkling_exp = SimpleNamespace(
        dspark_tree_num_drafts=None,
        num_speculative_tokens=7,
        draft_model_config=SimpleNamespace(hf_config=inkling_cfg),
    )
    DSparkSpeculatorConfig.resolve_num_speculative_tokens(spec_inkling_exp)
    assert spec_inkling_exp.num_speculative_tokens == 7

    # Speculators fill-in format: block_size=7, sample_from_anchor=False -> K=6.
    fill_in_cfg = SimpleNamespace(block_size=7, sample_from_anchor=False)
    spec_fill_in = SimpleNamespace(
        dspark_tree_num_drafts=None,
        num_speculative_tokens=None,
        draft_model_config=SimpleNamespace(hf_config=fill_in_cfg),
    )
    DSparkSpeculatorConfig.resolve_num_speculative_tokens(spec_fill_in)
    assert spec_fill_in.num_speculative_tokens == 6

    # Standard anchor-first DSpark: block_size=7, sample_from_anchor=True -> K=7.
    std_cfg = SimpleNamespace(block_size=7, sample_from_anchor=True)
    spec_std = SimpleNamespace(
        dspark_tree_num_drafts=None,
        num_speculative_tokens=None,
        draft_model_config=SimpleNamespace(hf_config=std_cfg),
    )
    DSparkSpeculatorConfig.resolve_num_speculative_tokens(spec_std)
    assert spec_std.num_speculative_tokens == 7


def test_dp_tree_zero_budget_unifies_pricing_and_use_tree_verify(monkeypatch):
    """Under DP>1, pending_use_tree_verify must agree with get_num_tokens'
    force_tree_zero condition: True on FULL-graph-covered pure decode G=0,
    False on eager/above-cg_limit G=0 and on 1-token prefill extensions with
    stripped -1 placeholder drafts."""
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av_mod
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
        StepTimingSample,
    )

    monkeypatch.setattr(av_mod, "new_d2h_stream", lambda device: None)
    monkeypatch.setattr(
        av_mod,
        "get_tp_group",
        lambda: SimpleNamespace(
            world_size=1,
            rank_in_group=0,
            broadcast_object=lambda obj, src=0: obj,
        ),
    )
    monkeypatch.setattr(
        av_mod,
        "get_dp_group",
        lambda: SimpleNamespace(
            world_size=2,
            rank_in_group=0,
            broadcast_object=lambda obj, src=0: obj,
        ),
    )
    req_states = SimpleNamespace(
        max_num_reqs=8,
        max_num_batched_tokens=64,
        max_model_len=512,
        num_speculative_steps=3,
        device=torch.device("cpu"),
        num_computed_tokens_np=np.array([16, 16, 16, 8], dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.array([16, 16, 16, 9], dtype=np.int32)),
    )
    qsl = torch.zeros(9, dtype=torch.int32)
    mgr = AdaptiveVerificationManager(
        req_states,
        qsl,
        num_bonus_tokens=1,
        max_total_logits=64,
        is_tree_mode=True,
        dp_size=2,
    )
    mgr._cudagraph_limit = 2
    mgr._capture_sizes = (1, 2)
    samples = [
        StepTimingSample(1.0, 0.2, 1, 1, True, context_len=64),
        StepTimingSample(100.0, 0.2, 4, 1, True, context_len=64),
        StepTimingSample(1.0, 0.2, 2, 2, True, context_len=64),
        StepTimingSample(100.0, 0.2, 8, 2, True, context_len=64),
        StepTimingSample(1.0, 0.2, 3, 3, False, context_len=64),
        StepTimingSample(100.0, 0.2, 12, 3, False, context_len=64),
    ]
    mgr.set_initial_cost_curves(samples)
    for slot_buf in mgr._stale_confidences:
        slot_buf.np[:] = 0.0
    for s in range(len(mgr._stale_synced)):
        mgr._stale_synced[s] = True

    # 1. Pure decode within cg_limit (B=2 <= 2): G=0 stays on FULL tree graph.
    assert (
        mgr.get_num_tokens(
            np.array([4, 4], dtype=np.int32),
            np.array([3, 3], dtype=np.int32),
            np.array([0, 1], dtype=np.intp),
            decode_graph_eligible=True,
        )
        == 2
    )
    assert mgr.pending_draft_budget == 0
    assert mgr.pending_use_tree_verify is True

    # 2. Pure decode above cg_limit (B=3 > 2): G=0 runs eager ordinary decode.
    assert (
        mgr.get_num_tokens(
            np.array([4, 4, 4], dtype=np.int32),
            np.array([3, 3, 3], dtype=np.int32),
            np.array([0, 1, 2], dtype=np.intp),
            decode_graph_eligible=True,
        )
        == 3
    )
    assert mgr.pending_draft_budget == 0
    assert mgr.pending_use_tree_verify is False

    # 3. 1-token prefill extension with -1 placeholder drafts (slot 3: 8 < 9):
    # eligible_drafts == 0 -> max_draft_budget == 0 -> ordinary 0-draft decode.
    assert (
        mgr.get_num_tokens(
            np.array([4], dtype=np.int32),
            np.array([3], dtype=np.int32),
            np.array([3], dtype=np.intp),
            decode_graph_eligible=True,
        )
        == 1
    )
    assert mgr.pending_draft_budget == 0
    assert mgr.pending_use_tree_verify is False


def test_temperature_bank_pigeonhole_and_2bank_global_refit_counter_sync():
    """_count_decode_temperature_banks uses post-compaction last_per_req_draft_ub
    bounds (including AsyncScheduler CHAIN width 6 vs raw 15 and uniform_probe_one),
    and global _maybe_refit on a 2-bank estimator resets per-bank counters."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
        OnlineAcceptanceEstimator,
    )

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(
                np=np.array([0.0, 0.8, 0.0, 0.8], dtype=np.float32)
            )
        )
    )
    # Under AsyncScheduler in CHAIN mode: raw num_draft_tokens_per_req is [15, 15],
    # while ProposalSlotLedger + reallocate_drafts sets last_per_req_draft_ub=[6, 6].
    runner.adaptive_verification = SimpleNamespace(
        last_per_req_draft_ub=np.array([6, 6], dtype=np.int32)
    )
    ib_chain_full = SimpleNamespace(
        is_prefilling_np=np.array([False, False], dtype=bool),
        idx_mapping_np=np.array([0, 1], dtype=np.intp),
        num_draft_tokens_per_req=np.array([15, 15], dtype=np.int32),
        num_draft_tokens=12,
    )
    assert runner._count_decode_temperature_banks(ib_chain_full, 2) == (1, 1)

    # Ambiguous tight GPU-ranked CHAIN budget (4 <= 6 on each bank) -> None.
    runner.adaptive_verification.last_per_req_draft_ub = np.array(
        [4, 4], dtype=np.int32
    )
    ib_chain_tight = SimpleNamespace(
        is_prefilling_np=np.array([False, False], dtype=bool),
        idx_mapping_np=np.array([0, 1], dtype=np.intp),
        num_draft_tokens_per_req=np.array([15, 15], dtype=np.int32),
        num_draft_tokens=4,
    )
    assert runner._count_decode_temperature_banks(ib_chain_tight, 2) is None

    # uniform_probe_one exact CPU admission [1, 1] with G=2 -> exact (1, 1)
    # despite raw num_draft_tokens_per_req=[15, 15].
    runner.adaptive_verification.last_per_req_draft_ub = np.array(
        [1, 1], dtype=np.int32
    )
    ib_probe = SimpleNamespace(
        is_prefilling_np=np.array([False, False], dtype=bool),
        idx_mapping_np=np.array([0, 1], dtype=np.intp),
        num_draft_tokens_per_req=np.array([15, 15], dtype=np.int32),
        num_draft_tokens=2,
    )
    assert runner._count_decode_temperature_banks(ib_probe, 2) == (1, 1)

    # 2 greedy + 1 stoch in CHAIN mode (ub=[6, 6, 6], raw=[15, 15, 15]) with G=8:
    # at least 8 - 6 = 2 greedy drafts guaranteed -> (1, 0).
    runner.adaptive_verification.last_per_req_draft_ub = np.array(
        [6, 6, 6], dtype=np.int32
    )
    ib_chain_semi = SimpleNamespace(
        is_prefilling_np=np.array([False, False, False], dtype=bool),
        idx_mapping_np=np.array([0, 1, 2], dtype=np.intp),
        num_draft_tokens_per_req=np.array([15, 15, 15], dtype=np.int32),
        num_draft_tokens=8,
    )
    assert runner._count_decode_temperature_banks(ib_chain_semi, 3) == (1, 0)

    # 2-bank OnlineAcceptanceEstimator: global fallback refit on step 20 must
    # zero _bank_steps_since_refit / _bank_obs_since_refit alongside GPU state.
    est = OnlineAcceptanceEstimator(
        max_num_reqs=4,
        num_speculative_steps=2,
        device=torch.device("cpu"),
        num_banks=2,
        num_cells=4,
    )
    calls = 0

    def _fake_refit() -> None:
        nonlocal calls
        calls += 1

    est._refit = _fake_refit  # type: ignore[method-assign]
    for _ in range(OnlineAcceptanceEstimator.REFIT_INTERVAL - 1):
        assert not est._maybe_refit(
            use_warmup=False, num_reqs=2, bank_obs_counts=(1, 1)
        )
    assert est._bank_steps_since_refit == [
        OnlineAcceptanceEstimator.REFIT_INTERVAL - 1,
        OnlineAcceptanceEstimator.REFIT_INTERVAL - 1,
    ]
    assert est._maybe_refit(use_warmup=False, num_reqs=2, bank_obs_counts=None)
    assert calls == 1
    assert est._bank_steps_since_refit == [0, 0]
    assert est._bank_obs_since_refit == [0, 0]
    # Next unambiguous step has only 1 step of fresh GPU data -> must NOT refit.
    assert not est._maybe_refit(use_warmup=False, num_reqs=2, bank_obs_counts=(1, 1))
    assert calls == 1


def test_can_stage_dummy_writable_blocks_respects_reserved_pool0_and_ref_shape():
    """_can_stage_dummy_writable_blocks must forward reserved_pool0_blocks and
    _probe_pool0_ref_shape so precheck agrees 1:1 with set_dummy_probe_context."""
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import set_dummy_probe_context

    spec_16 = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=4, dtype=torch.float32
    )
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.extensible_kv_cache = None
    runner.max_model_len = 128
    runner.speculator = None
    runner.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(max_dcp_size=1)
    )
    runner.kv_cache_config = SimpleNamespace(
        num_blocks=6,
        kv_cache_groups=[
            KVCacheGroup({"t0": spec_16}, FullAttentionManager.config(), 16)
        ],
        num_blocks_per_group=lambda n: [n],
    )
    runner.block_tables = SimpleNamespace(
        input_block_tables=[torch.zeros((4, 8), dtype=torch.int32)],
        block_sizes=[16],
        _slot_mapping_enabled=[True],
    )
    # 2 reqs * (1 write + 1 disjoint visible prefix) = 4 blocks required.
    # reserved_pool0=1 -> span=5 (fits); reserved_pool0=2 -> span=4 (exact fit);
    # reserved_pool0=3 -> span=3 (fails).
    assert runner._can_stage_dummy_writable_blocks(2, 4, 16)
    runner._probe_mamba_plan = SimpleNamespace(reserved_pool0_blocks=2)
    assert runner._can_stage_dummy_writable_blocks(2, 4, 16)
    runner._probe_mamba_plan = SimpleNamespace(reserved_pool0_blocks=3)
    assert not runner._can_stage_dummy_writable_blocks(2, 4, 16)

    bufs = InputBuffers(max_num_reqs=4, max_num_tokens=16, device=torch.device("cpu"))
    batch = InputBatch.make_dummy(
        num_reqs=2, num_tokens=8, input_buffers=bufs, is_padding=False
    )
    assert set_dummy_probe_context(
        batch,
        runner.block_tables,
        context_len=16,
        num_kv_blocks_per_group=[6],
        max_model_len=128,
        kv_cache_groups=runner.kv_cache_config.kv_cache_groups,
        avoid_null_block=True,
        reserved_pool0_blocks=3,
    ) == (0, -1)


def test_count_decode_temperature_banks_pigeonhole_tight_budget():
    """Tight mixed-temperature AV budgets must not credit an unadmitted bank."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(
                np=np.array([0.0, 0.8, 0.0, 0.8], dtype=np.float32)
            )
        )
    )

    # Ambiguous tight budget: 1 greedy (cap 3) + 1 stoch (cap 3), G=1 -> None.
    ib_tight = SimpleNamespace(
        is_prefilling_np=np.array([False, False]),
        num_draft_tokens_per_req=np.array([3, 3], dtype=np.int32),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        num_draft_tokens=1,
    )
    assert runner._count_decode_temperature_banks(ib_tight, 1) is None

    # Semi-tight: greedy cap=2, stoch cap=6, G=5 -> stoch guaranteed >=1, greedy=0.
    ib_semi = SimpleNamespace(
        is_prefilling_np=np.array([False, False]),
        num_draft_tokens_per_req=np.array([2, 6], dtype=np.int32),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        num_draft_tokens=5,
    )
    assert runner._count_decode_temperature_banks(ib_semi, 2) == (0, 1)

    # Full budget: G=6 >= cap_greedy + cap_stoch -> exact (1, 1).
    ib_full = SimpleNamespace(
        is_prefilling_np=np.array([False, False]),
        num_draft_tokens_per_req=np.array([3, 3], dtype=np.int32),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        num_draft_tokens=6,
    )
    assert runner._count_decode_temperature_banks(ib_full, 2) == (1, 1)


def test_tree_3d_token_cap_64mib_budget():
    """3D split-KV scratch cap covers 256 tokens on 32Q/8KV/D=128 (C=1..16),
    and DFlashSpeculator graph context tokens scale up to max_num_tokens."""
    from vllm.v1.attention.ops.triton_tree_attention import (
        MIN_TREE_3D_SPLIT_KV_TOKENS,
        tree_3d_token_cap,
    )
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    assert tree_3d_token_cap(16, 8, 32, 128, 16) == 256
    assert tree_3d_token_cap(16, 8, 64, 128, 16) == 128
    assert MIN_TREE_3D_SPLIT_KV_TOKENS == 512

    spec = DFlashSpeculator.__new__(DFlashSpeculator)
    spec.num_speculative_steps = 15
    spec.max_num_tokens = 2048
    assert spec._num_graph_context_tokens(8) == 128
    assert spec._num_graph_context_tokens(64) == 1024
    assert spec._num_graph_context_tokens(256) == 2048


@requires_cuda
def test_predict_from_probs_fused_cumprod_matches_torch_cumprod():
    """Fused predict_from_probs writes calibrated conditional probs and exact
    cumulative survival in one Triton launch across both temperature banks."""
    from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
        OnlineAcceptanceEstimator,
    )

    device = torch.device("cuda")
    est = OnlineAcceptanceEstimator(
        max_num_reqs=8,
        num_speculative_steps=5,
        num_cells=10,
        device=device,
        num_banks=2,
    )
    est.slope.copy_(torch.tensor([1.2, 0.7], device=device))
    est.intercepts.copy_(
        torch.tensor(
            [0.1, -0.1, 0.0, -0.2, 0.05, -0.3, -0.2, -0.1, 0.0, 0.1],
            device=device,
        )
    )
    probs = torch.tensor(
        [
            [0.9, 0.8, 0.7, 0.6, 0.5],
            [0.6, 0.5, 0.4, 0.3, 0.2],
            [0.8, 0.7, 0.6, 0.5, 0.4],
        ],
        dtype=torch.float32,
        device=device,
    )
    idx_map = torch.tensor([1, 3, -1], dtype=torch.int64, device=device)
    temp = torch.tensor([0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0], device=device)
    cond_out = torch.full_like(probs, -9.0)
    surv_out = torch.full_like(probs, -9.0)
    est.predict_from_probs(probs, idx_map, cond_out, temp, cumprod_out=surv_out)

    expected_surv = torch.cumprod(cond_out[:2], dim=1)
    assert torch.allclose(surv_out[:2], expected_surv, atol=1e-6)
    # Padded row (idx_map == -1) must remain untouched.
    assert torch.all(cond_out[2] == -9.0)
    assert torch.all(surv_out[2] == -9.0)


def test_warmup_spec_req_cap_and_small_headdim_3d_scratch():
    """Narrow-tree warmup reqs respect _max_spec_dummy_reqs and headdim<=8
    3D split-KV scratch pads to >= 16."""
    from vllm.v1.attention.ops.triton_tree_attention import (
        allocate_tree_3d_softmax_scratch,
    )
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.warmup import _cap_num_warmup_reqs

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.max_num_reqs = 256
    runner.max_num_tokens = 512
    runner.speculative_config = SimpleNamespace(max_num_new_slots_for_drafting=3)
    runner.speculator = SimpleNamespace(num_query_per_req=8, context_kv_only=False)
    runner.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_active_seqs=64)
    )
    assert _cap_num_warmup_reqs(runner, 256, 1) == 46
    runner.speculator.context_kv_only = True
    assert runner._max_spec_dummy_reqs() == 170

    vllm_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(tree_num_drafts=7),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
    )
    _, _, _, seg_out, _, _ = allocate_tree_3d_softmax_scratch(
        vllm_config=vllm_cfg,
        num_heads_q=8,
        num_heads_kv=2,
        headdim=8,
        device=torch.device("cpu"),
        decode_cudagraph_enabled=False,
    )
    assert seg_out.shape[-1] == 16


def test_validate_tree_target_attention_layers_rejects_shared_impl(monkeypatch):
    """Distinct layers sharing one mutable attention impl must fail closed."""
    from vllm.v1.attention.backend import AttentionImplBase
    from vllm.v1.worker.gpu.spec_decode import tree_core

    class _FakeBackend:
        supports_spec_tree_verify = True

    class _FakeImpl(AttentionImplBase):
        def get_impl_variants(self):
            return [self]

        def validate_spec_tree_verify(
            self, layer, model_dtype, *, is_mm_prefix_lm: bool = False
        ):
            return None

        def tree_scratch_bytes(self, max_num_tokens, dtype):
            return 0

        def allocate_tree_scratch(self, max_num_tokens, dtype, device):
            return None

        def commit_accepted_tree_kv(self, *args, **kwargs):
            return None

    shared_impl = _FakeImpl.__new__(_FakeImpl)
    fake_layers = {
        "layer0": SimpleNamespace(
            is_draft_layer=False,
            get_attn_backend=lambda: _FakeBackend,
            impl=shared_impl,
        ),
        "layer1": SimpleNamespace(
            is_draft_layer=False,
            get_attn_backend=lambda: _FakeBackend,
            impl=shared_impl,
        ),
    }
    monkeypatch.setattr(
        "vllm.config.get_layers_from_vllm_config",
        lambda cfg, cls: fake_layers,
    )
    fake_cfg = SimpleNamespace(model_config=SimpleNamespace(is_mm_prefix_lm=False))
    with pytest.raises(ValueError, match="shares mutable attention impl"):
        tree_core.validate_tree_target_attention_layers(fake_cfg, torch.bfloat16)


@requires_cuda
def test_misaligned_512_swa_single_segment_tree_attention_parity():
    """Unaligned 512-token SWA keeps 1-segment direct store and matches SDPA."""
    from vllm.v1.attention.ops.triton_tree_attention import (
        triton_dual_plane_tree_attention,
    )

    device = torch.device("cuda")
    torch.manual_seed(7)
    num_q_heads, num_kv_heads, head_dim = 4, 2, 64
    block_size = 16
    prefix_len = 1000
    qlen = 4
    seq_len = prefix_len + qlen
    num_blocks = (seq_len + block_size - 1) // block_size + 2

    q = torch.randn((qlen, num_q_heads, head_dim), dtype=torch.bfloat16, device=device)
    k_tree = torch.randn(
        (qlen, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    v_tree = torch.randn(
        (qlen, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    k_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn(
        (num_blocks, block_size, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(
        0
    )
    qsl = torch.tensor([0, qlen], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    ancestor_masks = torch.tensor(
        [[0b0001, 0b0011, 0b0101, 0b1101]], dtype=torch.int64, device=device
    )
    out_3d = torch.empty_like(q)
    out_2d = torch.empty_like(q)
    seg_out = torch.full((16, num_q_heads, 16, 64), -99.0, device=device)
    seg_max = torch.full((16, num_q_heads, 16), -99.0, device=device)
    seg_exp = torch.full((16, num_q_heads, 16), -99.0, device=device)
    scale = head_dim**-0.5

    triton_dual_plane_tree_attention(
        q,
        k_tree,
        v_tree,
        k_cache,
        v_cache,
        out_3d,
        block_table,
        qsl,
        seq_lens,
        ancestor_masks,
        max_query_len=qlen,
        softmax_scale=scale,
        sliding_window=(511, 0),
        seq_threshold_3D=32,
        num_par_softmax_segments=16,
        softmax_segm_output=seg_out,
        softmax_segm_max=seg_max,
        softmax_segm_expsum=seg_exp,
    )
    triton_dual_plane_tree_attention(
        q,
        k_tree,
        v_tree,
        k_cache,
        v_cache,
        out_2d,
        block_table,
        qsl,
        seq_lens,
        ancestor_masks,
        max_query_len=qlen,
        softmax_scale=scale,
        sliding_window=(511, 0),
    )
    assert torch.allclose(out_3d, out_2d, atol=2e-2, rtol=2e-2)
    # 1-segment direct store must not touch 3D FP32 scratch buffers.
    assert torch.all(seg_out == -99.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_padded_one_token_prompt_logprobs_emits_zero_rows_and_masks_stale_tail():
    """Padded 1-token prefill emits zero prompt logprob rows and masks stale IDs."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.prompt_logprob import (
        PromptLogprobsWorker,
        get_prompt_logprobs_token_ids,
    )

    device = torch.device("cuda")
    worker = PromptLogprobsWorker(max_num_reqs=4, device=device)
    worker.add_request("req_1tok_padded", 0, SamplingParams(prompt_logprobs=2))

    all_token_ids = torch.zeros((4, 16), dtype=torch.int32, device=device)
    all_token_ids[0, 0] = 42
    all_token_ids[0, 1:5] = torch.tensor([9001, 9002, 9003, 9004], device=device)
    num_computed = torch.zeros(4, dtype=torch.int32, device=device)
    prompt_lens_np = np.array([1, 0, 0, 0], dtype=np.int32)
    prompt_lens_gpu = torch.tensor(prompt_lens_np, dtype=torch.int32, device=device)
    qsl_np = np.array([0, 5], dtype=np.int32)
    idx_np = np.array([0], dtype=np.int32)
    input_batch = SimpleNamespace(
        req_ids=["req_1tok_padded"],
        num_tokens=5,
        idx_mapping_np=idx_np,
        idx_mapping=torch.tensor(idx_np, dtype=torch.int32, device=device),
        query_start_loc_np=qsl_np,
        query_start_loc=torch.tensor(qsl_np, dtype=torch.int32, device=device),
        num_scheduled_tokens=np.array([5], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([0], dtype=np.int32),
        prefill_len_np=np.array([1], dtype=np.int32),
    )
    masked_ids = get_prompt_logprobs_token_ids(
        5,
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        num_computed,
        all_token_ids,
        prompt_lens=prompt_lens_gpu,
    )
    assert masked_ids.tolist() == [0, 0, 0, 0, 0]
    result = worker.compute_prompt_logprobs(
        logits_fn=lambda h: torch.zeros((h.shape[0], 64), device=device),
        hidden_states=torch.zeros((5, 8), dtype=torch.float32, device=device),
        input_batch=input_batch,
        all_token_ids=all_token_ids,
        num_computed_tokens=num_computed,
        prompt_lens=prompt_lens_np,
        prompt_lens_gpu=prompt_lens_gpu,
    )
    assert result == {}


def test_shortened_positive_draft_never_trains_skip_kappa_and_posinf_parity():
    """Positive-width shortened draft steps (0 < K < Kmax) must not train SKIP
    or active draft kappa, and CPU sanitize_probabilities maps +inf to 0.0."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.spec_decode.adaptive_mode_policy import (
        sanitize_probabilities,
    )
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        _LIVE_EMA_WARMUP_STEPS,
        AdaptiveVerificationManager,
        _LiveTimingSlot,
    )
    from vllm.v1.worker.gpu.spec_decode.verification_plan import ProposalMode

    # CPU/GPU parity: +inf maps to 0.0 so a finite 0.5 outranks +inf.
    cleaned = sanitize_probabilities(
        np.array([float("inf"), 0.5, -float("inf"), float("nan")], dtype=np.float32)
    )
    assert cleaned.tolist() == [0.0, 0.5, 0.0, 0.0]

    class _FakeEvent:
        def __init__(self, t_ms: float = 0.0):
            self._t = t_ms

        def record(self) -> None:
            pass

        def query(self) -> bool:
            return True

        def elapsed_time(self, end: _FakeEvent) -> float:
            return end._t - self._t

    def _fake_slot(v_ms: float, d_ms: float) -> _LiveTimingSlot:
        return _LiveTimingSlot(
            verify_start=_FakeEvent(0.0),
            verify_end=_FakeEvent(v_ms),
            commit_start=_FakeEvent(0.0),
            commit_end=_FakeEvent(0.0),
            draft_start=_FakeEvent(0.0),
            draft_end=_FakeEvent(d_ms),
            actual_commit_tokens_cpu=torch.zeros(1, dtype=torch.int32),
        )

    mgr = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    mgr._init_runtime_state(is_tp_rank_0=True, is_tree_mode=False)
    mgr.num_speculative_steps = 7
    mgr.num_bonus_tokens = 1
    mgr.supports_chain_mode = False
    mgr.supports_skip_drafts = True
    mgr._cudagraph_limit = 64
    mgr.cost_tables = (np.ones(16), np.ones(65))
    mgr._cost_surface = SimpleNamespace(
        has_skip_draft_probes=True,
        estimate_verify_components_for_layout=lambda *a, **kw: (
            np.array([1.0]),
            np.array([0.0]),
        ),
        estimate_draft_components_for_mode=lambda *a, proposal_mode=None, **kw: (
            (0.1, 0.0) if proposal_mode == ProposalMode.SKIP else (2.0, 0.0)
        ),
    )
    slot = _fake_slot(1.0, 2.0)
    mgr._live_slots = [slot]
    mgr._live_step_count = _LIVE_EMA_WARMUP_STEPS
    mgr._early_exit = None
    mgr.should_skip_next_drafts = lambda *a, **kw: False

    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=2,
        num_scheduled_tokens=np.array([2], dtype=np.int32),
        num_draft_tokens_per_req=np.array([1], dtype=np.int32),
        num_computed_tokens_np=np.array([16], dtype=np.int32),
        prefill_len_np=np.array([8], dtype=np.int32),
        has_prefill=False,
        idx_mapping_np=np.array([0], dtype=np.int32),
        is_prefilling_np=np.array([False], dtype=np.bool_),
        num_draft_tokens=1,
    )
    desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, num_tokens=2)
    skip = mgr.on_step_start(
        batch,
        desc,
        dp_sync_state=None,
        scheduler_skip_drafts=False,
        num_spec_tokens_to_schedule=1,
        verification_plan=None,
    )
    assert skip is False
    assert slot.proposal_mode == ProposalMode.CHAIN
    assert slot.skipped_drafts is False
    assert slot.shortened_draft is True
    slot.armed = True
    mgr._poll_live_timing_slot(slot)
    assert mgr._skip_draft_timed is False
    assert mgr._kappa_draft_skip == 1.0
    assert mgr._tree_draft_timed is False
    assert mgr._kappa_draft == 1.0

    # Contrast: true K=0 step records ProposalMode.SKIP and updates SKIP kappa.
    slot_skip = _fake_slot(1.0, 0.2)
    mgr._live_slots = [slot_skip]
    mgr._live_slot_idx = 0
    mgr.on_step_start(
        batch,
        desc,
        dp_sync_state=None,
        scheduler_skip_drafts=False,
        num_spec_tokens_to_schedule=0,
        verification_plan=None,
    )
    assert slot_skip.proposal_mode == ProposalMode.SKIP
    assert slot_skip.skipped_drafts is True
    assert slot_skip.shortened_draft is False
    slot_skip.armed = True
    mgr._poll_live_timing_slot(slot_skip)
    assert mgr._skip_draft_timed is True
    assert mgr._kappa_draft_skip > 1.0


def test_probe_draft_lookahead_tree_prefix_isolation_and_swa_dcp():
    """Linear/tree probes reserve draft lookahead + disjoint prefixes, L=0
    linear staging populates query blocks, and SWA/DCP sizing are exact."""
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.spec_decode.adaptive_mode_policy import (
        resolve_long_profile_context,
    )
    from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
        build_dummy_mamba_slot_plan,
        resolve_pool0_attn_caps,
        set_dummy_probe_context,
    )

    spec_16 = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=4, dtype=torch.float32
    )
    mixed_grp = KVCacheGroup(
        {"t0": spec_16, "d0": spec_16}, FullAttentionManager.config(), 16
    )
    caps_lin = resolve_pool0_attn_caps(
        [mixed_grp],
        11,
        reserved_blocks=1,
        ctx_len=64,
        query_len=9,
        draft_layer_names={"d0"},
        draft_extra_query=8,
        max_model_len=128,
    )
    assert caps_lin == [(10, 16, 0, 1, 8)]
    bufs = InputBuffers(max_num_reqs=2, max_num_tokens=32, device=torch.device("cpu"))
    bt_lin = torch.zeros((2, 8), dtype=torch.int32)
    tables_lin = SimpleNamespace(
        input_block_tables=[bt_lin], block_sizes=[16], _slot_mapping_enabled=[True]
    )
    b_lin = InputBatch.make_dummy(
        num_reqs=1, num_tokens=9, input_buffers=bufs, max_query_len=9, is_padding=False
    )
    eff_l, touched_l = set_dummy_probe_context(
        b_lin,
        tables_lin,
        context_len=64,
        num_kv_blocks_per_group=[11],
        max_model_len=128,
        kv_cache_groups=[mixed_grp],
        avoid_null_block=False,
        draft_layer_names={"d0"},
        draft_extra_query=8,
    )
    assert eff_l == 64 and touched_l == 7
    assert bt_lin[0, :6].tolist() == [1, 2, 3, 4, 5, 6]

    bt_l0 = torch.zeros((2, 8), dtype=torch.int32)
    tables_l0 = SimpleNamespace(
        input_block_tables=[bt_l0], block_sizes=[16], _slot_mapping_enabled=[True]
    )
    b_l0 = InputBatch.make_dummy(
        num_reqs=1, num_tokens=9, input_buffers=bufs, max_query_len=9, is_padding=False
    )
    eff_0, touched_0 = set_dummy_probe_context(
        b_l0,
        tables_l0,
        context_len=0,
        num_kv_blocks_per_group=[11],
        max_model_len=128,
        kv_cache_groups=[mixed_grp],
        avoid_null_block=False,
        draft_layer_names={"d0"},
        draft_extra_query=8,
    )
    assert eff_0 == 0 and touched_0 == 3
    assert bt_l0[0, :2].tolist() == [1, 2]

    bt_tree = torch.zeros((2, 8), dtype=torch.int32)
    tables_tree = SimpleNamespace(
        input_block_tables=[bt_tree], block_sizes=[16], _slot_mapping_enabled=[True]
    )
    b_tree2 = InputBatch.make_dummy(
        num_reqs=2,
        num_tokens=24,
        input_buffers=bufs,
        max_query_len=12,
        is_padding=False,
    )
    assert set_dummy_probe_context(
        b_tree2,
        tables_tree,
        context_len=62,
        num_kv_blocks_per_group=[11],
        max_model_len=128,
        kv_cache_groups=[mixed_grp],
        avoid_null_block=True,
        extra_write_tokens=8,
        draft_layer_names={"d0"},
        draft_extra_query=8,
    ) == (0, -1)

    swa_grp = KVCacheGroup.from_layers(
        {"swa": SlidingWindowManager.layer_config(spec_16, sliding_window=2048)}
    )
    ctx_res = resolve_long_profile_context(
        width=9,
        base_l1=8184,
        anchor_l0=64,
        max_num_reqs=4,
        max_num_tokens=1024,
        eff_max_model_len=16384,
        caps=[],
        max_swa_window=2048,
        has_full_attn=False,
        require_full_width=True,
        kv_cap_resolver=lambda ctx, q: resolve_pool0_attn_caps(
            [swa_grp], 130, reserved_blocks=1, ctx_len=ctx, query_len=q
        ),
    )
    assert ctx_res is not None and ctx_res[0] == 8183

    # R1 multi-SWA LCM (32 & 48, reach=4095, D=33, 216 blocks, upper=8184 -> 8127).
    swa_32 = KVCacheGroup.from_layers(
        {
            "swa32": SlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=32, num_kv_heads=2, head_size=4, dtype=torch.float32
                ),
                sliding_window=4096,
            )
        }
    )
    swa_48 = KVCacheGroup.from_layers(
        {
            "swa48": SlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=48, num_kv_heads=2, head_size=4, dtype=torch.float32
                ),
                sliding_window=4096,
            )
        }
    )
    r1_res = resolve_long_profile_context(
        width=33,
        base_l1=8184,
        anchor_l0=64,
        max_num_reqs=4,
        max_num_tokens=1024,
        eff_max_model_len=8218,
        caps=[],
        max_swa_window=4096,
        has_full_attn=False,
        require_full_width=True,
        kv_cap_resolver=lambda ctx, q: resolve_pool0_attn_caps(
            [swa_32, swa_48], 216, reserved_blocks=1, ctx_len=ctx, query_len=q
        ),
    )
    assert r1_res is not None and r1_res[0] == 8127

    # R2 linear FULL SKIP matches staged decode_width (Full + SWA reach=31, 17 blocks,
    # D=17, L=64 -> B=2 T=2 SKIP drops to B=1 with zero read-table aliasing).
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )

    r2_groups = [
        KVCacheGroup.from_layers({"f0": FullAttentionManager.layer_config(spec_16)}),
        KVCacheGroup.from_layers(
            {"s0": SlidingWindowManager.layer_config(spec_16, sliding_window=32)}
        ),
    ]
    mgr_r2 = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    mgr_r2.is_tree_mode = False
    mgr_r2.supports_chain_mode = False
    mgr_r2.chain_num_drafts = 0
    mgr_r2.supports_mixed_prefill_tree_verify = False
    mgr_r2.num_speculative_steps = 16
    mgr_r2.num_bonus_tokens = 1
    mgr_r2.req_states = SimpleNamespace(
        max_num_reqs=2, max_num_batched_tokens=64, max_model_len=256
    )
    r2_skips = [
        b
        for b in mgr_r2.batches_to_profile(
            [1, 2, 4, 17],
            max_probe_reqs=2,
            enable_skip_probes=True,
            committed_kv_blocks=17,
            kv_cap_resolver=lambda ctx, q: resolve_pool0_attn_caps(
                r2_groups, 17, reserved_blocks=1, ctx_len=ctx, query_len=q
            ),
            kv_skip_cap_resolver=lambda ctx, q: resolve_pool0_attn_caps(
                r2_groups, 17, reserved_blocks=1, ctx_len=ctx, query_len=q
            ),
            max_model_len=256,
        )
        if b.get("allow_skip_drafts")
    ]
    assert r2_skips and all(int(b["num_reqs"]) == 1 for b in r2_skips)

    # R3 short-window SWA tree precheck (reach=7, p=16, L=62, B=2, width=12, Qd=8,
    # 7 blocks -> 0 visible prefix pages outside write zone -> fits cleanly).
    swa_short = KVCacheGroup.from_layers(
        {"s7": SlidingWindowManager.layer_config(spec_16, sliding_window=8)}
    )
    bt_r3 = torch.zeros((2, 8), dtype=torch.int32)
    tables_r3 = SimpleNamespace(
        input_block_tables=[bt_r3], block_sizes=[16], _slot_mapping_enabled=[True]
    )
    b_r3 = InputBatch.make_dummy(
        num_reqs=2,
        num_tokens=24,
        input_buffers=bufs,
        max_query_len=12,
        is_padding=False,
    )
    eff_r3, touched_r3 = set_dummy_probe_context(
        b_r3,
        tables_r3,
        context_len=62,
        num_kv_blocks_per_group=[7],
        max_model_len=128,
        kv_cache_groups=[swa_short],
        avoid_null_block=True,
        extra_write_tokens=8,
    )
    assert eff_r3 == 62 and touched_r3 == 7
    assert bt_r3[:2, 3:6].tolist() == [[1, 2, 3], [4, 5, 6]]
    assert bt_r3[:2, :3].tolist() == [[0, 0, 0], [0, 0, 0]]

    dcp_full = KVCacheGroup.from_layers(
        {"full": FullAttentionManager.layer_config(spec_16)}
    )
    dcp_full.dcp_sharded = True
    mamba_spec = MambaSpec(shapes=((4, 8),), dtypes=(torch.bfloat16,), block_size=64)
    mamba_grp = KVCacheGroup.from_layers(
        {
            "gdn": MambaManager.layer_config(
                mamba_spec, enable_prefix_caching=False, num_speculative_blocks=3
            )
        }
    )
    dcp_plan = build_dummy_mamba_slot_plan(
        [dcp_full, mamba_grp],
        committed_blocks=29,
        max_num_reqs=8,
        ref_context_len=64,
        decode_width=4,
        dcp_size=2,
    )
    assert dcp_plan is not None and dcp_plan.max_num_reqs == 4


def test_mla_sliding_window_guard_ring_isolation_cleanup_and_inkling2():
    """Verify MLA/B12x impls lacking `sliding_window`, CircularBufferManager
    probe isolation, full pool-0 cleanup (block 0 + reserved state slots),
    Inkling2 AV opt-out, and `InputBatch.make_dummy` active-token clamping."""
    from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )
    from vllm.v1.worker.gpu.spec_decode.cost_surface import extract_ctx_windows
    from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
        build_dummy_mamba_slot_plan,
        collect_touched_pool0_blocks,
    )

    assert Inkling2DSparkSpeculatorConfig.supports_adaptive_verification is False

    attn_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    mla_group = KVCacheGroup.from_layers(
        {"mla.0": FullAttentionManager.layer_config(attn_spec)}
    )
    target_w, draft_w = extract_ctx_windows(
        [mla_group],
        {"mla.0": SimpleNamespace(impl=SimpleNamespace())},
    )
    assert target_w == () and draft_w == ()
    swa_group = KVCacheGroup.from_layers(
        {"swa.0": SlidingWindowManager.layer_config(attn_spec, sliding_window=4096)}
    )
    mixed_w, mixed_dw = extract_ctx_windows(
        [mla_group, swa_group],
        {
            "mla.0": SimpleNamespace(impl=SimpleNamespace()),
            "swa.0": SimpleNamespace(impl=SimpleNamespace(sliding_window=(4096, 0))),
        },
    )
    assert len(mixed_w) == 2 and mixed_w[0][1] == 4096 and mixed_w[1][1] is None
    assert mixed_dw == ()

    mgr_tight = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    mgr_tight._init_runtime_state(is_tp_rank_0=True, is_tree_mode=False)
    mgr_tight.num_speculative_steps = 8
    mgr_tight.num_bonus_tokens = 1
    mgr_tight.supports_chain_mode = False
    mgr_tight.req_states = SimpleNamespace(
        max_num_reqs=4, max_num_batched_tokens=64, max_model_len=8
    )
    tight_batches = list(
        mgr_tight.batches_to_profile(
            [1, 2, 4, 8, 16, 32], max_probe_reqs=2, max_model_len=8
        )
    )
    assert tight_batches and {b["num_reqs"] for b in tight_batches}.issuperset({1, 2})

    ring_spec = AttentionSpec(
        block_size=8, num_kv_heads=1, head_size=64, head_size_v=0, dtype=torch.float32
    )
    ring_group = KVCacheGroup.from_layers(
        {"ring.0": CircularBufferManager.layer_config(ring_spec)}
    )
    plan = build_dummy_mamba_slot_plan([mla_group, ring_group], 16, 4)
    assert plan is not None and plan.max_num_reqs >= 1
    assert plan.groups[0].group_idx == 1 and plan.groups[0].n_cols == 1
    assert collect_touched_pool0_blocks(
        {5: 7}, plan, 16, include_null_block=True
    ) == sorted(set(range(plan.reserved_pool0_blocks)) | {0, 5, 6})
    assert collect_touched_pool0_blocks({}, None, 16, include_null_block=True) == [0]

    buf = InputBuffers(16, 32, torch.device("cpu"))
    batch = InputBatch.make_dummy(
        num_reqs=8,
        num_tokens=16,
        input_buffers=buf,
        max_query_len=4,
        is_padding=False,
        num_reqs_after_padding=8,
        num_active_reqs=None,
        num_active_tokens=3,
    )
    assert batch.num_tokens == 3 and batch.num_reqs == 3
