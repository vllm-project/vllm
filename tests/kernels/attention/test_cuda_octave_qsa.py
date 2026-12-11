# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp QSA owner with an Octave main KV cache (CUDA_OCTAVE kernels)
against the PyTorch reference (vllm/v1/attention/ops/rocm_octave.py).
Tolerances: relative L2 <= 1e-2 and cosine >= 0.999 against the dequantized
reference.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import create_local_vllm_config
from vllm.config import set_current_vllm_config
from vllm.platforms import current_platform
from vllm.v1.attention.ops import cuda_octave as co
from vllm.v1.attention.ops import rocm_octave as sq

GPU_OK = (
    current_platform.is_cuda()
    and tuple(torch.cuda.get_device_capability()) in co.SUPPORTED_CAPABILITIES
)
gpu = pytest.mark.skipif(
    not GPU_OK, reason="needs a GPU in cuda_octave.SUPPORTED_CAPABILITIES"
)
FMTS = ["octave_k3v3_compact", "octave_k3v3", "octave_k3v4"]
D, HQ, HKV = 256, 16, 2


def _close(got, ref):
    got, ref = got.float().flatten(), ref.float().flatten()
    rel = ((got - ref).norm() / ref.norm()).item()
    cos = torch.nn.functional.cosine_similarity(got, ref, dim=0).item()
    return rel, cos


def _selected_tokens(block_ids, position, topk, cr):
    """Plain-Python qsa_selected_tokens (nvidia/ops/qsa_indexer.py)."""
    seq_len = max(position + 1, 0)
    visible = seq_len // cr
    expanded = min(visible, topk) * cr
    toks = []
    for c in range(expanded):
        b = block_ids[c // cr]
        if b >= 0:
            toks.append(b * cr + c % cr)
    toks += list(range(visible * cr, seq_len))
    return toks


@gpu
@pytest.mark.parametrize("layout", ["head_major", "token_major", "hybrid_page"])
@pytest.mark.parametrize("dtype", FMTS)
def test_qsa_octave_attend(tmp_path, dtype, layout):
    """Kernel-side selection (octave_decode_sparse) with the fused output
    gate against a plain-Python selection over the dequantized reference."""
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401  (qsa <-> model import cycle)
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAImpl
    from vllm.models.qwen4_exp.nvidia.qsa_metadata import QSAPagedRows

    cfg = create_local_vllm_config(tmp_path, D, HQ, HKV, partial_rotary_factor=0.25)
    with set_current_vllm_config(cfg):
        impl = Qwen4ExpQSAImpl(HQ, D, D**-0.5, HKV, dtype)
    assert impl.is_octave
    dev, bs, cr, topk = "cuda", 16, 4, 8
    # The Octave split buffer is not taken from the shared workspace.
    assert impl.max_splitk_partial_rows(4096, topk, cr) == 0
    gen = torch.Generator(device="cpu").manual_seed(4)
    seq_lens = [97, 41]
    nblk = [(s + bs - 1) // bs for s in seq_lens]
    total = sum(nblk) + 2
    perm = torch.randperm(total, generator=gen).int()
    table = torch.full((2, max(nblk) + 1), -1, dtype=torch.int32)
    table[0, : nblk[0]] = perm[: nblk[0]]
    table[1, : nblk[1]] = perm[nblk[0] : nblk[0] + nblk[1]]
    table = table.to(dev)
    # Logical [B, H, N, C]; physically head-major (as vLLM allocated it for
    # Qwen4 on the 3090) or token-major [B, N, H, C].
    slot_b = impl.octave_fmt.slot_bytes
    if layout == "head_major":
        cache = torch.zeros(total, HKV, bs, slot_b, dtype=torch.uint8, device=dev)
    elif layout == "token_major":
        cache = torch.zeros(
            total, bs, HKV, slot_b, dtype=torch.uint8, device=dev
        ).permute(0, 2, 1, 3)
    else:
        # Token-major inside a block whose stride carries extra bytes (as in
        # the hybrid Qwen4 pool: strides (4961280, 196, 392, 1)); block stride
        # not a multiple of the token stride.
        blk = bs * HKV * slot_b + 136
        raw = torch.zeros(total * blk, dtype=torch.uint8, device=dev)
        cache = raw.as_strided((total, HKV, bs, slot_b), (blk, slot_b, HKV * slot_b, 1))
    kv = []
    for r, s in enumerate(seq_lens):
        k = torch.randn(s, HKV * D, generator=gen).to(dev, torch.bfloat16)
        v = torch.randn(s, HKV * D, generator=gen).to(dev, torch.bfloat16)
        pos = torch.arange(s, device=dev)
        slots = (table[r, pos // bs].long() * bs + pos % bs).contiguous()
        impl.do_kv_cache_update(None, k, v, cache, slots)
        kv.append(slots)
    # Rows: req 0 decode at 96 (24 visible groups > topk), req 0 at 30 (7
    # visible < topk, -1 padding), req 1 at 40 with a -1 hole inside the
    # selection, req 1 at 2 (tail only), one padding row, duplicates.
    rows = [
        (0, 96, [23, 5, 0, 17, 9, 11, 2, 20]),
        (0, 30, [6, 0, 3, 1, 4, 2, 5, -1]),
        (1, 40, [9, 1, -1, 4, 0, 7, 8, 3]),
        (1, 2, [-1] * 8),
        (-1, -1, [-1] * 8),
        (0, 63, [3, 3, 10, 10, 15, 0, 0, 7]),
    ]  # duplicates (read as often as selected)
    n = len(rows)
    token_to_req = torch.tensor([r[0] for r in rows], dtype=torch.int32, device=dev)
    positions = torch.tensor([r[1] for r in rows], dtype=torch.int64, device=dev)
    block_ids = torch.tensor([r[2] for r in rows], dtype=torch.int32, device=dev)
    q = torch.randn(n, HQ * D, generator=gen).to(dev, torch.bfloat16)
    gate = torch.randn(n, HQ * D, generator=gen).to(dev, torch.bfloat16)
    out = torch.zeros(n, HQ * D, dtype=torch.bfloat16, device=dev)
    # Through the owner's paged dispatch, as the QSA forward calls it.
    impl.attend_paged(
        SimpleNamespace(indexer=SimpleNamespace(compress_ratio=cr)),
        QSAPagedRows(q, block_ids, positions, token_to_req, out, gate),
        cache,
        None,
        use_prefill_config=False,
        block_table=table,
    )
    assert torch.isfinite(out).all()
    for i, (req, pos, ids) in enumerate(rows):
        toks = _selected_tokens(ids, pos, topk, cr) if req >= 0 else []
        if not toks:
            assert out[i].abs().max().item() == 0.0, f"row {i} should be empty"
            continue
        slots = kv[req][torch.tensor(toks, device=dev)]
        sel = cache[slots // bs, :, slots % bs]  # (T, Hkv, slot)
        k, v = sq.reference_dequantize(sel, impl.octave_fmt)
        k = k.repeat_interleave(HQ // HKV, 1)
        v = v.repeat_interleave(HQ // HKV, 1)
        s = torch.einsum("hd,thd->ht", q[i].view(HQ, D).float(), k) * impl.scale
        ref = torch.einsum("ht,thd->hd", torch.softmax(s, -1), v)
        ref = ref * torch.sigmoid(gate[i].view(HQ, D).float())
        rel, cos = _close(out[i].view(HQ, D), ref)
        assert rel <= 1e-2 and cos >= 0.999, f"row {i}"
