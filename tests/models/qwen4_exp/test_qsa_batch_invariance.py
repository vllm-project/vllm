# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Under VLLM_BATCH_INVARIANT a QSA row's picks and output ignore the batch."""

import pytest
import torch

import vllm.envs as envs
from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerBackend
from vllm.models.qwen4_exp.nvidia import model as _model  # noqa: F401 (import cycle)
from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as indexer_ops
from vllm.models.qwen4_exp.nvidia.qsa import (
    Qwen4ExpQSABackend,
    Qwen4ExpQSAHiSparseBackend,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("batch", [8, 100, 1100])  # around the split-K tiers
def test_qsa_attention_batch_invariant(monkeypatch, fp8, prefill, batch):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert Qwen4ExpQSABackend.supports_batch_invariance()
    assert not Qwen4ExpQSAHiSparseBackend.supports_batch_invariance()
    g = torch.Generator("cuda").manual_seed(batch)
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    pages, page = 16, 16
    cache = torch.randn(batch * pages, page, 2, 128, device="cuda", generator=g)
    k, v = cache.to(dtype).split(64, dim=-1)
    q = torch.randn(batch, 16, 64, device="cuda", generator=g).to(dtype)
    gate = torch.randn(batch, 16, 64, device="cuda", generator=g).bfloat16()
    perm = torch.randperm(batch * pages, device="cuda", generator=g)
    table = perm.int().view(batch, pages)
    ids = torch.stack(
        [torch.randperm(64, device="cuda", generator=g)[:24] for _ in range(batch)]
    ).int()
    ids[::5, -3:] = -1  # padded rows

    def attend(rows, prefill):
        return qsa_ops.qsa_sparse_paged_attention(
            q[rows],
            k,
            v,
            ids[rows],
            table[rows],
            torch.arange(len(rows), device="cuda", dtype=torch.int32),
            prefill,
            k_scale=0.5 if fp8 else None,
            v_scale=2.0 if fp8 else None,
            output_gate=gate[rows],
            positions=torch.full((len(rows),), pages * page - 1, device="cuda"),
            compress_ratio=4,
        )

    configs = {qsa_ops._select_config(n, 2, p, 96) for n in (1, batch) for p in (0, 1)}
    assert len(configs) == 1  # one split at one tile, whatever the batch holds
    row, rows = batch // 2, list(range(batch))  # batched in the other mode
    assert torch.equal(attend([row], prefill)[0], attend(rows, not prefill)[row])


def topk(logits, lens):
    out = torch.empty(len(lens), 512, dtype=torch.int32, device="cuda")
    ws = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
    lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    indexer_ops._topk(logits, lens, 2048, 4, out, ws, "auto", prefill=False)
    return out


@pytest.mark.parametrize("visible", [300, 3000])
def test_qsa_indexer_topk_batch_invariant(monkeypatch, visible):
    """Alone vs. 100 rows (above the cooperative limit) in a wider buffer."""
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert QSAIndexerBackend.supports_batch_invariance()
    g = torch.Generator("cuda").manual_seed(visible)
    row = torch.randn(visible, device="cuda", generator=g)
    narrow = torch.full((1, 4096), float("nan"), device="cuda")
    narrow[0, :visible] = row
    wide = torch.randn(100, 8192, device="cuda", generator=g)
    wide[37, :visible], wide[37, visible:] = row, 1e9  # ignored past visible
    lens = torch.randint(1, 8192, (100,), device="cuda", generator=g).tolist()
    lens[37] = visible
    alone = topk(narrow, [visible])[0]
    assert torch.equal(alone, topk(wide, lens)[37])
    n = min(visible, 512)
    assert torch.equal(alone[:n], row.topk(n).indices.sort()[0].int())
    assert (alone[n:] == -1).all()


@pytest.mark.parametrize("visible, pair", [(768, True), (2048, True), (3072, False)])
def test_qsa_indexer_topk_ties(monkeypatch, visible, pair):
    """Blocks tied at the cutoff: the lowest IDs win, on every call."""
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    g = torch.Generator("cuda").manual_seed(visible)
    row = torch.randperm(visible, device="cuda", generator=g).float()
    cut = visible - 512.5  # pair: 511 above, two tied for the last pick
    row = row.masked_fill((row - cut).abs() == 0.5, cut) if pair else row * 0
    want = row.sort(descending=True, stable=True)[1][:512].sort()[0].int()
    logits = torch.cat([row, row.new_full((4096 - visible,), -float("inf"))])[None]
    for _ in range(64):
        assert torch.equal(topk(logits, [visible])[0], want)
