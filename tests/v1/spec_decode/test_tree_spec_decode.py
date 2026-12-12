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

        def __init__(self):
            self.last_tree_verify = None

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
            [12, CUDAGraphMode.FULL.value, 12, 12, 0, 1, 0, 2],  # rank 0: tree
            [12, CUDAGraphMode.FULL.value, 12, 12, 0, 1, 0, 0],  # rank 1: idle dummy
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
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL, num_tokens=12, num_reqs=1
            ),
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
            [12, CUDAGraphMode.FULL.value, 12, 12, 0, 1, 0, 2],
            [1, CUDAGraphMode.FULL.value, 1, 1, 0, 1, 0, 1],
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
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1
            ),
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


def test_dspark_tree_fail_closed_validation():
    """DSparkSpeculatorConfig validates tree config ownership, layout, and caps."""
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    def _make_spec(**overrides):
        hf_cfg = overrides.pop(
            "hf_config", SimpleNamespace(block_size=7, vocab_size=151936)
        )
        base = dict(
            num_speculative_tokens=11,
            dspark_draft_topk=None,
            quantization=None,
            draft_lm_head_quantization=None,
            dspark_tree_num_drafts=11,
            dspark_tree_beam_widths=(3, 3, 2, 2, 2, 2),
            enable_adaptive_verification=False,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
            target_model_config=SimpleNamespace(
                architectures=["Qwen3ForCausalLM"],
                hf_config=SimpleNamespace(model_type="qwen3"),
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
    prefixes = [300, 520]
    total_tokens = sum(q_lens)
    num_segments = 8

    parents_rows = [
        [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7],
        [-1, 0, 0, 1, 2, 2, 3, 4],
    ]
    max_qlen = max(q_lens)
    anc_masks = torch.zeros(
        (num_reqs_padded, max_qlen), dtype=torch.int64, device=device
    )
    for b, pars in enumerate(parents_rows):
        for u, p in enumerate(pars):
            mask = 1 << u
            if p >= 0:
                mask |= int(anc_masks[b, p].item())
            anc_masks[b, u] = mask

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
    win = (150, -1) if use_swa_and_softcap else (-1, -1)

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
        anc_masks,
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
        anc_masks,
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
        depths = [bin(int(anc_masks[b, u].item())).count("1") - 1 for u in range(ql)]
        mask = torch.zeros((ql, pl + ql), dtype=torch.bool, device=device)
        for u in range(ql):
            win_min = max(0, pl + depths[u] - win[0]) if win[0] >= 0 else 0
            mask[u, win_min:pl] = True
            for v in range(ql):
                if ((int(anc_masks[b, u].item()) >> v) & 1) and (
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
    # Confirm 3D actually wrote segment 0 scratch when q.shape[0] <= threshold.
    assert torch.isfinite(segm_max[:, :, 0]).all()


def test_dp_sync_mixed_tree_verify_falls_back_to_piecewise():
    """Mixed DP tree/ordinary votes share PIECEWISE instead of dropping to Eager."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import dp_utils as dp_mod
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    class _FakeCGManager:
        cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        enable_tree_verify = True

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
            tensor[1, 1] = CUDAGraphMode.FULL.value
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
            desired_batch_desc=BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=16,
                num_reqs=1,
                tree_verify=True,
            ),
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
    anc_masks = torch.ones((r_pad, 16), dtype=torch.int64, device=device)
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
        anc_masks,
        max_query_len=16,
        softmax_scale=head_dim**-0.5,
        seq_threshold_3D=16,
        num_par_softmax_segments=segs,
        softmax_segm_output=segm_out,
        softmax_segm_max=segm_max,
        softmax_segm_expsum=segm_exp,
    )
    assert reduce_calls == [64], "Varlen FULL graph T=64 (R_pad=64) must activate 3D"

    # Case 2: MQA-256 (H_q=64, H_kv=1, D=256, seq_threshold_3D=128) at T=32
    # exceeds the universal FP32 scratch-element cap (T_cap=16) and stays 2D.
    reduce_calls.clear()
    t_mqa, h_q2, h_kv2, d2 = 32, 64, 1, 256
    q2 = torch.randn((t_mqa, h_q2, d2), dtype=torch.bfloat16, device=device)
    k2 = torch.randn((t_mqa, h_kv2, d2), dtype=torch.bfloat16, device=device)
    v2 = torch.randn((t_mqa, h_kv2, d2), dtype=torch.bfloat16, device=device)
    kc2 = torch.randn((16, 16, h_kv2, d2), dtype=torch.bfloat16, device=device)
    vc2 = torch.randn_like(kc2)
    out2 = torch.empty_like(q2)
    bt2 = torch.zeros((2, 8), dtype=torch.int32, device=device)
    qsl2 = torch.tensor([0, 16, 32], dtype=torch.int32, device=device)
    sl2 = torch.tensor([128, 128], dtype=torch.int32, device=device)
    am2 = torch.ones((2, 16), dtype=torch.int64, device=device)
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
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                vocab_size=32000,
                dflash_config={"block_size": 5, "draft_vocab_size": 32000},
            )
        ),
    )
    with pytest.raises(ValueError, match="MAX_TREE_DRAFTS"):
        DSparkSpeculatorConfig.resolve_tree_layout(spec)


def test_validate_spec_tree_verify_rejects_rswa():
    """TritonAttentionImpl.validate_spec_tree_verify fails closed on R-SWA."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    impl = TritonAttentionImpl.__new__(TritonAttentionImpl)
    impl.attn_type = AttentionType.DECODER
    impl._is_per_token_head_quant = False
    impl.kv_cache_dtype = "auto"
    impl.kv_sharing_target_layer_name = None
    impl.sinks = None
    impl.alibi_slopes = None
    impl.chunk_lookback = -1
    dummy_layer = SimpleNamespace(
        kv_sharing_target_layer_name=None, use_mm_prefix=False
    )
    impl.validate_spec_tree_verify(dummy_layer, torch.bfloat16)
    with pytest.raises(ValueError, match="R-SWA"):
        impl.validate_spec_tree_verify(dummy_layer, torch.bfloat16, rswa_window=1024)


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
    anc_tree = []
    for u in range(8):
        m = 0
        cur = u
        while cur >= 0:
            m |= 1 << cur
            cur = parents[cur]
        anc_tree.append(m)
    anc_masks = torch.zeros((num_reqs, 8), dtype=torch.int64, device=device)
    for b in range(1, num_reqs):
        anc_masks[b] = torch.tensor(anc_tree, dtype=torch.int64, device=device)
    for u in range(8):
        anc_masks[0, u] = (1 << (u + 1)) - 1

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
        anc_masks,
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
                    if (anc_tree[u] >> v) & 1:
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
    inv_temp_by_req: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference oracle for tree edge calibration (test-only)."""
    import torch.nn.functional as F

    valid = torch.isfinite(topv)
    log_q = torch.where(valid, topv, torch.full_like(topv, -1.0)).clamp_max(0.0)
    one_minus_q = (-torch.expm1(log_q)).clamp_min(1.0e-38)
    feat = log_q - torch.log(one_minus_q)
    if inv_temp_by_req is not None:
        it = inv_temp_by_req.to(torch.float32)
        while it.ndim < topv.ndim:
            it = it.unsqueeze(-1)
        feat = feat * it
    feat = feat.clamp(-12.0, 12.0)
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
    inv_temp_by_req: torch.Tensor | None = None,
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
            inv_temp_by_req=inv_temp_by_req,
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
    slot = SimpleNamespace(
        verify_start=FakeEvent(0.0),
        verify_end=FakeEvent(20.0),
        commit_start=FakeEvent(0.0),
        commit_end=FakeEvent(2.0 * (0.2 + 0.02 * 2 + 0.01 * 10)),
        draft_start=FakeEvent(0.0),
        draft_end=FakeEvent(4.0),
        pred_verify_ms=10.0,
        pred_draft_ms=2.0,
        commit_num_reqs=2,
        actual_commit_tokens_cpu=torch.tensor([10], dtype=torch.int32),
        skipped_drafts=False,
        verify_recorded=True,
        commit_recorded=True,
        armed=True,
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
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL, num_tokens=12, num_reqs=1, tree_verify=True
            ),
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
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.PIECEWISE,
                num_tokens=24,
                num_reqs=2,
                tree_verify=False,
            ),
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
    runner.attn_groups = [[t_grp]]
    runner.speculator = SimpleNamespace(attn_groups=[[d_grp]])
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
        assert installed_ids == [[1, 2]]
        assert len(zeroer_calls) == 1
    finally:
        mr_mod.KVBlockZeroer = orig_zeroer

    from vllm.v1.worker.gpu.input_batch import (
        InputBatch,
        InputBuffers,
        set_dummy_context,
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
    eff_z, touched_z = set_dummy_context(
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
    assert set_dummy_context(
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
    assert het_runner._can_stage_dummy_writable_blocks(2, 4, 46, extra_write_tokens=7)
    het_batch = InputBatch.make_dummy(
        num_reqs=2,
        num_tokens=8,
        input_buffers=het_bufs,
        max_query_len=12,
        is_padding=False,
    )
    het_ranges: dict[int, int] = {}
    eff_het, touched_het = set_dummy_context(
        het_batch,
        het_runner.block_tables,
        context_len=46,
        num_kv_blocks_per_group=[12, 12],
        max_model_len=128,
        kv_cache_groups=het_runner.kv_cache_config.kv_cache_groups,
        avoid_null_block=True,
        extra_write_tokens=7,
        touched_pool0_ranges=het_ranges,
    )
    # 2 pool-0 groups share 11 non-null blocks: ht0 owns [1, 6), hd0 owns [6, 12).
    assert eff_het == 46 and touched_het == 8
    assert sorted(bt_het_t[:2, 2:4].flatten().tolist()) == [1, 2, 3, 4]
    assert sorted(bt_het_d[:2, 1:2].flatten().tolist()) == [6, 7]
    assert set(bt_het_t[:2, :2].flatten().tolist()) == {5}
    assert set(bt_het_d[:2, :1].flatten().tolist()).issubset({8, 9, 10, 11})
    assert set(bt_het_t[:2, :4].flatten().tolist()).isdisjoint(
        set(bt_het_d[:2, :2].flatten().tolist())
    )
    het_runner._zero_probe_blocks(1, touched_het, ranges=dict(het_ranges))
    assert het_zeroed == [[1, 2, 3, 4, 6, 7]]

    mgr = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    mgr._init_runtime_state(is_tp_rank_0=True, is_tree_mode=True)
    mgr.num_speculative_steps = 3
    mgr.num_bonus_tokens = 1
    mgr._max_total_logits = 64
    mgr._stale_idx = 0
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

    mgr._cost_surface = replace(mgr._cost_surface, commit_per_tok_ms=0.25)
    mgr.get_num_tokens(
        np.array([4, 3], dtype=np.int32),
        np.array([2, 2], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    assert mgr._batch_budget is not None and mgr._batch_budget.draft_budget == 1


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
    # Censored cell in Bank 0 decays.
    assert float(est.intercepts[1].item()) == pytest.approx(-4.0 * 0.98, abs=1e-5)
    # Starved Bank 1 (total_n == 0) ALSO decays while zero cells stay exact 0.0.
    assert float(est.intercepts[4].item()) == pytest.approx(-4.0 * 0.98, abs=1e-5)
    assert float(est.intercepts[5].item()) == pytest.approx(-2.0 * 0.98, abs=1e-5)
    assert float(est.intercepts[6].item()) == 0.0


@requires_cuda
def test_tree_irls_fp32_saturation_non_collapse_and_two_bank_inv_temp():
    """FP32 sigmoid saturation cannot collapse slope; 2-bank & 1/T match oracle."""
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
    inv_temp = torch.tensor([1.0, 5.0, 1.0 / 1.5], dtype=torch.float32, device=device)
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
        inv_temp_by_req=inv_temp,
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
        mgr._stale_confidences = [SimpleNamespace(np=confs)]  # type: ignore[list-item]
        mgr._stale_synced = [True]
        mgr._stale_observed = [np.ones(confs.shape[0], dtype=np.bool_)]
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
    mgr.req_states = SimpleNamespace(
        num_computed_tokens_np=np.array([64, 64, 64], dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.array([16, 16, 16], dtype=np.int32)),
        device=torch.device("cpu"),
    )
    mgr._stale_confidences = [SimpleNamespace(np=confs)]  # type: ignore[list-item]
    mgr._stale_synced = [True]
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
