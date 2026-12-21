# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused LiteTopK MQA-logits + top-k prefill vs the dense indexer path."""

import pytest
import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
    fused_mqa_topk_available,
    fused_mqa_topk_prefill,
    get_fused_mqa_topk_workspaces,
)
from vllm.model_executor.layers.sparse_attn_indexer import as_fp32_logits
from vllm.utils.deep_gemm import (
    fp8_fp4_mqa_logits,
    mqa_logits_mx_inputs,
    mqa_logits_use_mx_scales,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
)
from vllm.v1.worker.workspace import current_workspace_manager

requires_fused_mqa_topk = pytest.mark.skipif(
    not torch.cuda.is_available() or not fused_mqa_topk_available(),
    reason="Requires the SM100 fused MQA+top-k extension",
)

TOPKS = (512, 1024, 2048)
TOPK = 2048
LOGITS_BUDGET = 512 * 1024**2


def _dense(q, k, scales, weights, starts, ends, topk=TOPK):
    """Upstream dense path: budgeted DeepGEMM logits + top_k_per_row_prefill."""
    k_scale = scales
    if mqa_logits_use_mx_scales():
        # Power-of-two scales as four equal UE8M0 bytes, like the K cache.
        exp = torch.log2(scales).round().to(torch.int64) + 127
        k_scale = (exp * 0x01010101).to(torch.int32)
    rows = q.shape[0]
    out = torch.full((rows, topk), -1, device=q.device, dtype=torch.int32)
    lens = ends - starts
    max_len = max(1, int(lens.max()))
    step = max(1, LOGITS_BUDGET // (4 * max_len))
    for i in range(0, rows, step):
        j = min(rows, i + step)
        q_scale, w = mqa_logits_mx_inputs(q[i:j], None, weights[i:j], torch.float32)
        logits = as_fp32_logits(
            fp8_fp4_mqa_logits(
                (q[i:j], q_scale), (k, k_scale), w, starts[i:j], ends[i:j], max_len
            ),
            lens[i:j],
        )
        # Compressed logits: row r holds keys [starts[r], ends[r]) from column 0.
        ops.top_k_per_row_prefill(
            logits,
            torch.zeros_like(lens[i:j]),
            lens[i:j],
            out[i:j],
            j - i,
            logits.stride(0),
            logits.stride(1),
            topk,
        )
    return out


def _logits(q, k, scales, weights, starts, ends):
    """fp32 reference scores: sum_h w * relu(q . k) * scale, -inf off-range."""
    kf = k.float()
    out = torch.zeros(q.shape[0], k.shape[0], device=q.device)
    for h in range(q.shape[1]):
        out += weights[:, h, None] * torch.relu(q[:, h].float() @ kf.T)
    out *= scales[None]
    n = torch.arange(k.shape[0], device=q.device)
    off = (n[None] < starts[:, None]) | (n[None] >= ends[:, None])
    return out.masked_fill(off, -torch.inf)


def _check(rel, q, k, scales, weights, starts, ends, scores=True):
    """Check request-relative indices and optionally their FP32 scores."""
    topk = rel.shape[1]
    visible = (ends - starts).clamp(min=0)
    valid = rel >= 0
    assert (valid.sum(1) == visible.clamp(max=topk)).all(), "valid count"
    assert (rel[~valid] == -1).all(), "padding must be -1"
    idx = rel.long() + starts[:, None].long()
    assert ((~valid) | ((idx >= starts[:, None]) & (idx < ends[:, None]))).all()
    srt = idx.masked_fill(~valid, -1).sort().values
    assert ((srt[:, 1:] < 0) | (srt.diff(dim=1) > 0)).all(), "duplicates"
    if not scores:
        return
    # Check scores in row blocks so the reference logits stay small.
    step = max(1, LOGITS_BUDGET // (4 * k.shape[0]))
    for i in range(0, q.shape[0], step):
        j = min(q.shape[0], i + step)
        logits = _logits(q[i:j], k, scales, weights[i:j], starts[i:j], ends[i:j])
        ref = logits.topk(topk, dim=1).values
        chosen = logits.gather(1, idx[i:j].clamp(min=0)).masked_fill(
            ~valid[i:j], -torch.inf
        )
        torch.testing.assert_close(
            chosen.sort(descending=True).values, ref, rtol=2e-4, atol=1e-4
        )


def _inputs(rows, keys, seed=913, heads=32):
    torch.manual_seed(seed)
    q = torch.randn(rows, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    k = torch.randn(keys, 128, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.ones(keys, device="cuda")
    weights = torch.randn(rows, heads, device="cuda") / heads
    return q, k, scales, weights


def _check_overlap(out, dense):
    # Both sets have unique valid ids. Only shared keys occur twice.
    keys = torch.cat((out, dense), dim=1).sort().values
    overlap = ((keys[:, :-1] >= 0) & (keys.diff(dim=1) == 0)).sum()
    assert overlap >= 0.98 * (dense >= 0).sum()


def _compare_dense(q, k, scales, weights, starts, ends, topk, *, ties=False):
    out = torch.empty(q.shape[0], topk, device=q.device, dtype=torch.int32)
    fused_mqa_topk_prefill(q, k, scales, weights, starts, ends, out)
    _check(out, q, k, scales, weights, starts, ends)
    dense = _dense(q, k, scales, weights, starts, ends, topk)
    _check(dense, q, k, scales, weights, starts, ends, scores=False)
    if not ties:
        _check_overlap(out, dense)


def _recovered_rows(q, k, scales, weights, starts, ends, out):
    """Run one full-context window and identify rows rescored by recovery."""
    topk = out.shape[1]
    workspaces = get_fused_mqa_topk_workspaces(
        q.device, q.shape[0], q.shape[1], k.shape[0], topk
    )
    torch.ops._C.fused_mqa_topk_prefill(
        q, k, scales, weights, starts, ends, out, *workspaces
    )
    _, _, _, indices, row_state = workspaces
    return (row_state[0] < topk) | (row_state[0] > indices.shape[1])


@requires_fused_mqa_topk
@pytest.mark.parametrize(
    "keys,rows,case,topk,heads",
    [
        (1024, 8, "cancellation", 512, 32),
        (4096, 64, "causal", 512, 32),
        (16384, 16, "early", 2048, 64),
        (32768, 16, "bounds", 1024, 32),
        (65536, 16, "ties", 512, 64),
        (131072, 16, "hot", 2048, 32),
        (262145, 9, "padding", 1024, 64),
        (1048576, 16, "causal", 512, 32),
    ],
)
def test_single_request_matches_dense(keys, rows, case, topk, heads):
    q, k, scales, weights = _inputs(rows, keys, heads=heads)
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    ends = torch.arange(keys - rows + 1, keys + 1, device="cuda", dtype=torch.int32)
    if case == "cancellation":
        # Opposite heads cancel in the linear term but add after ReLU.
        q = torch.ones_like(q, dtype=torch.float32)
        q[:, 1::2] = -1
        k = torch.ones_like(k, dtype=torch.float32)
        k[-topk:] = 2
        q, k = q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn)
        weights.fill_(1)
        ends.fill_(keys)
    elif case == "early":
        ends[:5] = ends.new_tensor([0, 1, topk - 1, topk, topk + 1])
    elif case == "bounds":
        starts.fill_(333)
        ends[::2] = keys // 2
    elif case == "ties":
        weights.zero_()
    elif case == "hot":
        weights = weights.abs()
        scales[:12288] = 4
    _compare_dense(q, k, scales, weights, starts, ends, topk, ties=case == "ties")


@requires_fused_mqa_topk
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("topk", TOPKS)
def test_multi_request_chunk_matches_dense(topk, heads):
    """Packed requests: rows of request r see [cu[r], cu[r] + causal_end)."""
    lens = [40000, 1500, 70000, 9]
    q_lens = [min(n, 128) for n in lens]
    rows, keys = sum(q_lens), sum(lens)
    q, k, scales, weights = _inputs(rows, keys, seed=917, heads=heads)
    starts, ends, base = [], [], 0
    for n, m in zip(lens, q_lens):
        starts += [base] * m
        ends += list(range(base + n - m + 1, base + n + 1))
        base += n
    starts = torch.tensor(starts, device="cuda", dtype=torch.int32)
    ends = torch.tensor(ends, device="cuda", dtype=torch.int32)
    _compare_dense(q, k, scales, weights, starts, ends, topk)


@requires_fused_mqa_topk
def test_large_chunk_single_call():
    """Reuse the same workspaces across full windows and a partial last one."""
    rows, keys = 8193, 32768
    q, k, scales, weights = _inputs(rows, keys, seed=921)
    weights[0].zero_()  # Force recovery before reusing the candidate slab.
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    ends = torch.arange(keys - rows + 1, keys + 1, device="cuda", dtype=torch.int32)
    out = torch.empty(rows, TOPK, device="cuda", dtype=torch.int32)
    fused_mqa_topk_prefill(q, k, scales, weights, starts, ends, out)
    _check(out, q, k, scales, weights, starts, ends)


@requires_fused_mqa_topk
@pytest.mark.parametrize("heads,topk", [(32, 512), (64, 2048)])
def test_recovery_with_period_aligned_keys(heads, topk):
    """A second request repeating at the sample stride forces exact recovery."""
    rows, keys = 128, 16384  # per request
    q, k, scales, weights = _inputs(2 * rows, 2 * keys, seed=929, heads=heads)
    k = k.float()
    k[keys:] = k[keys : keys + 65].repeat(-(-keys // 65), 1)[:keys]
    k = k.to(torch.float8_e4m3fn)
    starts = torch.tensor([0] * rows + [keys] * rows, device="cuda", dtype=torch.int32)
    causal = torch.arange(keys - rows + 1, keys + 1, device="cuda", dtype=torch.int32)
    ends = starts + causal.repeat(2)
    out = torch.full((2 * rows, topk), -7, device="cuda", dtype=torch.int32)
    recovered = _recovered_rows(q, k, scales, weights, starts, ends, out)
    assert recovered[rows:].any()
    _check(out, q, k, scales, weights, starts, ends)


@requires_fused_mqa_topk
@pytest.mark.parametrize("shared", [8.0, 256.0])
def test_gate_with_common_score_offset(shared):
    """A common offset, even beyond FP16 range, must not force recovery."""
    rows, keys, topk = 256, 65536, TOPK
    q, k, scales, weights = _inputs(rows, keys, seed=5)
    # A shared component in dimension 0 adds shared * shared to every q.k.
    q = q.float()
    k = k.float()
    q[:, :, 0] = shared
    k[:, 0] = shared
    q, k = q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn)
    weights = torch.full_like(weights, 1.0 / 32)
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    ends = torch.arange(keys - rows + 1, keys + 1, device="cuda", dtype=torch.int32)
    out = torch.empty(rows, topk, device="cuda", dtype=torch.int32)
    recovered = _recovered_rows(q, k, scales, weights, starts, ends, out)
    assert not recovered.any()
    _check(out, q, k, scales, weights, starts, ends)


@requires_fused_mqa_topk
def test_cuda_graph_replay():
    # Three copies of each key force ties at the top-2048 boundary.
    rows, keys = 64, 65535
    q, k, scales, weights = _inputs(rows, keys)
    k = k[: keys // 3].repeat(3, 1)
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    ends = torch.arange(keys - rows + 1, keys + 1, device="cuda", dtype=torch.int32)
    out = torch.empty(rows, TOPK, device="cuda", dtype=torch.int32)

    def fn():
        fused_mqa_topk_prefill(q, k, scales, weights, starts, ends, out)

    fn()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    weights.neg_()
    fn()
    eager = out.sort(dim=1).values
    out.fill_(-7)
    for _ in range(3):
        graph.replay()
    assert torch.equal(eager, out.sort(dim=1).values)
    _check(out, q, k, scales, weights, starts, ends)
    # A later copy can only be selected if the earlier one was selected.
    selected = torch.zeros((rows, keys), device=q.device, dtype=torch.bool)
    copies = selected.scatter_(1, out.long(), True).view(rows, 3, -1)
    assert not (copies[:, 1:] & ~copies[:, :-1]).any()


@requires_fused_mqa_topk
def test_op_rejects_bad_inputs():
    q, k, scales, weights = _inputs(16, 4096)
    starts = torch.zeros(16, device="cuda", dtype=torch.int32)
    ends = torch.full((16,), 4096, device="cuda", dtype=torch.int32)
    workspaces = get_fused_mqa_topk_workspaces(q.device, 16, 32, 4096)
    op = torch.ops._C.fused_mqa_topk_prefill
    out = torch.empty(16, TOPK, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="q must be"):
        op(*_inputs(16, 4096, heads=16), starts, ends, out, *workspaces)
    out768 = torch.empty(16, 768, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="out must be"):
        op(q, k, scales, weights, starts, ends, out768, *workspaces)
    wide = torch.empty(16, 2 * TOPK, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="must be contiguous"):
        op(q, k, scales, weights, starts, ends, wide[:, :TOPK], *workspaces)
    indices = workspaces[3]
    workspaces[3] = indices.new_empty(indices.numel() + 1)[1:].view_as(indices)
    with pytest.raises(RuntimeError, match="indices must be 16-byte aligned"):
        op(q, k, scales, weights, starts, ends, out, *workspaces)


KPOOL = 4


def _kpool_inputs(pool_lens=(20000, 70000), q_rows=96, tail=2, seed=919):
    """The last `q_rows` tokens of two requests score their visible pools."""
    q, k, _, weights = _inputs(q_rows * len(pool_lens), sum(pool_lens), seed)
    starts, ends, positions, base = [], [], [], 0
    for n in pool_lens:
        tokens = KPOOL * n + tail
        pos = torch.arange(tokens - q_rows, tokens)
        positions.append(pos)
        starts += [base] * q_rows
        ends += (base + (pos + 1) // KPOOL).tolist()
        base += n
    i32 = dict(device="cuda", dtype=torch.int32)
    # Unit power-of-two scales as four UE8M0 bytes, like the SM100 K cache.
    scales = torch.full((k.shape[0], 4), 127, device="cuda", dtype=torch.uint8)
    return (
        q,
        k,
        scales,
        weights,
        torch.tensor(starts, **i32),
        torch.tensor(ends, **i32),
        torch.cat(positions).cuda(),
    )


def _run_kpool_indexer(monkeypatch, inputs, fused_mqa_topk, budget_mb=512):
    """Run the kpool indexer prefill on one packed chunk."""
    import vllm.models.glm5next.nvidia.sparse_indexer as kpool_indexer

    q, k, scales, weights, starts, ends, positions = inputs
    rows, keys = q.shape[0], k.shape[0]
    chunk = DeepseekV32IndexerPrefillChunkMetadata(
        block_table=torch.zeros(2, 1, device="cuda", dtype=torch.int32),
        cu_seqlen_ks=starts,
        cu_seqlen_ke=ends,
        cu_seq_lens=torch.zeros(3, device="cuda", dtype=torch.int32),
        token_to_seq=torch.zeros(keys, device="cuda", dtype=torch.int32),
        total_seq_lens=keys,
        max_seqlen_k=int((ends - starts).max()),
        token_start=0,
        token_end=rows,
        num_reqs=2,
        skip_kv_gather=True,  # K is already in the gather workspace
        local_cu_seq_lens=torch.zeros(3, device="cuda", dtype=torch.int32),
        local_total_seq_lens=keys,
        max_local_total_seq_lens=keys,
    )
    metadata = DeepseekV32IndexerMetadata(
        seq_lens=torch.zeros(2, device="cuda", dtype=torch.int32),
        max_seq_len=int(positions.max()) + 1,
        slot_mapping=torch.zeros(rows, device="cuda", dtype=torch.int64),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=2,
        num_prefill_tokens=rows,
        prefill=DeepseekV32IndexerPrefillMetadata(
            chunks=[chunk], max_prefill_seq_len=int(positions.max()) + 1
        ),
    )
    k_buf, scale_buf = current_workspace_manager().get_simultaneous(
        (k.shape, k.dtype), (scales.shape, scales.dtype)
    )
    k_buf.copy_(k)
    scale_buf.copy_(scales)
    monkeypatch.setattr(envs, "VLLM_USE_FUSED_MQA_TOPK", fused_mqa_topk)
    monkeypatch.setattr(envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", budget_mb)
    out = torch.empty(rows, TOPK + KPOOL - 1, device="cuda", dtype=torch.int32)
    with set_forward_context({"indexer": metadata}, get_current_vllm_config()):
        return kpool_indexer.sparse_attn_indexer_kpool(
            hidden_states=torch.empty(rows, 1, device="cuda"),
            k_cache_prefix="indexer",
            kv_cache=torch.empty(0, device="cuda"),
            q_quant=q,
            q_scale=None,
            k=None,
            weights=weights,
            quant_block_size=128,
            scale_fmt="ue8m0",
            topk_tokens=TOPK,
            head_dim=128,
            max_pool_len=keys,
            total_seq_lens=keys,
            topk_indices_buffer=out,
            skip_k_cache_insert=True,
            index_kpool=KPOOL,
            positions=positions,
        )


@requires_fused_mqa_topk
@pytest.mark.usefixtures("workspace_init", "default_vllm_config")
def test_kpool_indexer_fused_matches_dense(monkeypatch):
    """Select the top 512 pools per request and append its incomplete tail."""
    inputs = _kpool_inputs()
    fused = _run_kpool_indexer(monkeypatch, inputs, fused_mqa_topk=True)
    dense = _run_kpool_indexer(monkeypatch, inputs, fused_mqa_topk=False)
    q, k, _, weights, starts, ends, pos = inputs
    pools = fused[:, :TOPK:KPOOL] // KPOOL
    _check(pools, q, k, weights.new_ones(k.shape[0]), weights, starts, ends)
    _check_overlap(fused, dense)
    tail = (ends - starts)[:, None] * KPOOL + torch.arange(KPOOL - 1, device=q.device)
    assert torch.equal(fused[:, TOPK:], tail.masked_fill(tail > pos[:, None], -1))


def _check_dense_pools(inputs, out):
    """Compare selected scores against a single dense pass, allowing ties."""
    q, k, scales, weights, starts, ends, _ = inputs
    lens = ends - starts
    q_scale, w = mqa_logits_mx_inputs(q, None, weights, torch.float32)
    logits = as_fp32_logits(
        fp8_fp4_mqa_logits(
            (q, q_scale),
            (k, scales.view(torch.int32).squeeze(-1)),
            w,
            starts,
            ends,
            int(lens.max()),
        ),
        lens,
    )
    logits.masked_fill_(
        torch.arange(logits.shape[1], device=q.device) >= lens[:, None], -torch.inf
    )
    pools = out[:, :TOPK:KPOOL].long() // KPOOL
    scores = logits.gather(1, pools).sort(descending=True).values
    assert torch.equal(scores, logits.topk(TOPK // KPOOL).values)


@requires_fused_mqa_topk
@pytest.mark.usefixtures("workspace_init", "default_vllm_config")
def test_kpool_indexer_short_chunk_stays_dense(monkeypatch):
    inputs = _kpool_inputs(pool_lens=(9000, 20000))
    out = _run_kpool_indexer(monkeypatch, inputs, fused_mqa_topk=True)
    _check_dense_pools(inputs, out)


@requires_fused_mqa_topk
@pytest.mark.usefixtures("workspace_init", "default_vllm_config")
def test_kpool_indexer_dense_fallback_splits_rows(monkeypatch):
    """A small logits budget forces multiple dense passes over a packed chunk."""
    inputs = _kpool_inputs()
    out = _run_kpool_indexer(monkeypatch, inputs, fused_mqa_topk=False, budget_mb=1)
    _check_dense_pools(inputs, out)
