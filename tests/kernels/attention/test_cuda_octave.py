# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA Octave KV kernels (vllm._octave_C) against the PyTorch reference in
vllm/v1/attention/ops/rocm_octave.py (the same reference as test_rocm_octave.py).
"""

import math

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops import rocm_octave as sq


def _has_kernels() -> bool:
    if not current_platform.is_cuda():
        return False
    try:
        import vllm._octave_C  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _has_kernels(), reason="CUDA Octave kernels (vllm._octave_C) not built"
)

HEAD, ROPE, BLOCK = 256, 64, 16
CACHE_DTYPES = ["octave_k3v4", "octave_k3v3", "octave_k3v3_compact"]
SCALE = 1 / 16


def _ops():
    return torch.ops._octave_C


def _format(cache_dtype: str) -> sq.OctaveFormat:
    return sq.OctaveFormat.from_cache_dtype(cache_dtype, HEAD, ROPE)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _token_slots(cache: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """(blocks, H, block_size, slot) cache -> (T, H, slot) for flat slots."""
    flat = cache.permute(0, 2, 1, 3).reshape(-1, cache.shape[1], cache.shape[3])
    return flat[slots]


def _fill(cache, block_ids, k, v, signs, fmt):
    n = k.shape[0]
    slots = (
        block_ids.long().repeat_interleave(BLOCK)[:n] * BLOCK
        + torch.arange(n, device=k.device) % BLOCK
    )
    _ops().octave_cache_store(k, v, cache, slots, signs, signs, fmt.kernel_code)
    return slots


@pytest.mark.parametrize(
    "cache_dtype,slot_bytes",
    [("octave_k3v4", 248), ("octave_k3v3", 216), ("octave_k3v3_compact", 196)],
)
def test_slot_bytes_match_reference(cache_dtype, slot_bytes):
    fmt = _format(cache_dtype)
    assert fmt.slot_bytes == slot_bytes
    assert _ops().octave_slot_bytes(fmt.kernel_code) == slot_bytes


@pytest.mark.parametrize("cache_dtype", CACHE_DTYPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_store_matches_reference(cache_dtype, dtype):
    torch.manual_seed(0)
    dev, fmt = "cuda", _format(cache_dtype)
    signs = sq.sign_bits(HEAD).to(dev)
    t, hkv = 1024, 2
    k = torch.randn(t, hkv, HEAD, device=dev)
    k[..., 100] *= 8  # an outlier channel is spread by the rotation
    k = k.to(dtype)
    v = torch.randn(t, hkv, HEAD, device=dev).to(dtype)
    nblk = t // BLOCK + 4
    cache = torch.zeros(nblk, hkv, BLOCK, fmt.slot_bytes, dtype=torch.uint8, device=dev)
    slots = _fill(cache, torch.randperm(nblk, device=dev), k, v, signs, fmt)

    got = _token_slots(cache, slots)
    ref = sq.reference_quantize(k.float(), v.float(), fmt)
    # The kernel follows the reference op by op (built without FMA
    # contraction); only the summation order of two reductions differs, so
    # nearly every slot is byte-identical and the rest differ by a code tie.
    same = (got == ref).all(dim=-1).float().mean().item()
    assert same > 0.99, same
    k_got, v_got = sq.reference_dequantize(got, fmt)
    k_ref, v_ref = sq.reference_dequantize(ref, fmt)
    assert _rel(k_got, k_ref) < 1e-3 and _rel(v_got, v_ref) < 1e-3
    assert _rel(k_got, k) < 0.2
    assert _rel(v_got, v) < (0.12 if fmt.v_bits == 4 else 0.22)


@pytest.mark.parametrize("cache_dtype", CACHE_DTYPES)
def test_store_skips_padding_slots_and_unaligned_cache(cache_dtype):
    torch.manual_seed(2)
    dev, fmt = "cuda", _format(cache_dtype)
    signs = sq.sign_bits(HEAD).to(dev)
    t, hkv, nblk = 40, 2, 8
    k = torch.randn(t, hkv, HEAD, device=dev).half()
    v = torch.randn(t, hkv, HEAD, device=dev).half()
    slots = torch.randperm(nblk * BLOCK, device=dev)[:t]
    slots[::5] = -1  # padding tokens
    # Slot rows start one byte into the allocation: byte-wise stores.
    raw = torch.full(
        (nblk * hkv * BLOCK * fmt.slot_bytes + 1,), 0xAB, dtype=torch.uint8, device=dev
    )
    cache = raw[1:].view(nblk, hkv, BLOCK, fmt.slot_bytes)
    _ops().octave_cache_store(k, v, cache, slots, signs, signs, fmt.kernel_code)
    keep = slots >= 0
    ref = sq.reference_quantize(k[keep].float(), v[keep].float(), fmt)
    got = _token_slots(cache, slots[keep])
    assert (got == ref).all(dim=-1).float().mean().item() > 0.95
    written = torch.zeros(nblk * BLOCK, dtype=torch.bool, device=dev)
    written[slots[keep]] = True
    flat = cache.permute(0, 2, 1, 3).reshape(nblk * BLOCK, -1)
    assert (flat[~written] == 0xAB).all()
    assert raw[0].item() == 0xAB


def _paged_requests(fmt, lens, hkv, signs, num_blocks=512, seed=1):
    torch.manual_seed(seed)
    dev = "cuda"
    cache = torch.zeros(
        num_blocks, hkv, BLOCK, fmt.slot_bytes, dtype=torch.uint8, device=dev
    )
    max_blocks = max(math.ceil(n / BLOCK) for n in lens)
    block_table = torch.zeros(len(lens), max_blocks, dtype=torch.int32, device=dev)
    free = torch.randperm(num_blocks, device=dev)
    used = 0
    for i, n in enumerate(lens):
        nb = math.ceil(n / BLOCK)
        block_table[i, :nb] = free[used : used + nb].int()
        used += nb
        k = torch.randn(n, hkv, HEAD, device=dev).bfloat16()
        v = torch.randn(n, hkv, HEAD, device=dev).bfloat16()
        _fill(cache, block_table[i, :nb], k, v, signs, fmt)
    return cache, block_table


@pytest.mark.parametrize("cache_dtype", CACHE_DTYPES)
@pytest.mark.parametrize("query_group", [1, 4, 8])
@pytest.mark.parametrize("num_splits", [1, 37])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decode_matches_reference(cache_dtype, query_group, num_splits, dtype):
    """Decode and MTP verification (up to 4 consecutive query tokens per
    request, each with its own causal length) plus a padded query with no
    request. query_group 1, 4, 8: 8, 32, 64 rows per block (one, two, four
    m16 tiles)."""
    dev, fmt = "cuda", _format(cache_dtype)
    signs = sq.sign_bits(HEAD).to(dev)
    hkv, group = 2, 8
    lens = [1, 16, 37, 700, 4096]
    cache, block_table = _paged_requests(fmt, lens, hkv, signs)
    q_to_req, q_to_klen = [], []
    for i, n in enumerate(lens):
        nq = min(4, n)
        for j in range(nq):
            q_to_req.append(i)
            q_to_klen.append(n - nq + 1 + j)
    q_to_req.append(len(lens) + 3)  # cudagraph padding: no request
    q_to_klen.append(0)
    q_to_req = torch.tensor(q_to_req, dtype=torch.int32, device=dev)
    q_to_klen = torch.tensor(q_to_klen, dtype=torch.int32, device=dev)
    num_q = q_to_req.numel()
    q = (torch.randn(num_q, hkv * group, HEAD, device=dev) * 2).to(dtype)
    out = torch.empty_like(q)
    mid_o = torch.empty(
        num_q, hkv * group, num_splits, HEAD + 2, dtype=torch.float32, device=dev
    )
    _ops().octave_decode(
        out, q, cache, block_table, q_to_req, q_to_klen, mid_o, signs, signs,
        SCALE, num_splits, fmt.kernel_code, query_group,
    )  # fmt: skip
    ref = sq.reference_attention(
        q.float(), cache, block_table, q_to_req.clamp(max=len(lens) - 1),
        q_to_klen, fmt, SCALE,
    )  # fmt: skip
    # Only the query precision differs (fp16 operands on the tensor cores).
    assert _rel(out[:-1], ref[:-1]) < 2e-2
    assert out[-1].abs().max().item() == 0


@pytest.mark.parametrize("cache_dtype", CACHE_DTYPES)
def test_decode_reads_every_codebook_entry(cache_dtype):
    """Every 3-/4-bit code through the kernels' codebook lookups (the
    __byte_perm tables of format.cuh): slots of uniformly random code bytes
    with valid scales. Causal length 1 returns the dequantized V of one token
    (any wrong V entry shows), longer lengths weight the tokens by K scores."""
    torch.manual_seed(5)
    dev, fmt = "cuda", _format(cache_dtype)
    signs = sq.sign_bits(HEAD).to(dev)
    hkv, group, n = 2, 8, 128
    nblk = n // BLOCK
    cache = torch.randint(
        0, 256, (nblk, hkv, BLOCK, fmt.slot_bytes), dtype=torch.uint8, device=dev
    )
    scales = torch.empty(nblk, hkv, BLOCK, fmt.num_scales, device=dev)
    scales = scales.uniform_(0.5, 2.0).half().view(torch.uint8)
    cache[..., fmt.off_scales : fmt.off_scales + 2 * fmt.num_scales] = scales
    # request i starts at block i: the length-1 queries read 8 different slots
    perm = torch.randperm(nblk, device=dev, dtype=torch.int32)
    block_table = torch.stack([perm.roll(-i) for i in range(nblk)])
    klens = [1] * nblk + [2, 3, 17, 40, n]
    reqs = list(range(nblk)) + [0] * 5
    q_to_klen = torch.tensor(klens, dtype=torch.int32, device=dev)
    q_to_req = torch.tensor(reqs, dtype=torch.int32, device=dev)
    q = (torch.randn(len(klens), hkv * group, HEAD, device=dev) * 4).half()
    out = torch.empty_like(q)
    mid_o = torch.empty(len(klens), hkv * group, 4, HEAD + 2, device=dev)
    _ops().octave_decode(
        out, q, cache, block_table, q_to_req, q_to_klen, mid_o, signs, signs,
        SCALE, 4, fmt.kernel_code, 1,
    )  # fmt: skip
    ref = sq.reference_attention(
        q.float(), cache, block_table, q_to_req, q_to_klen, fmt, SCALE
    )
    one = q_to_klen == 1
    assert _rel(out[one], ref[one]) < 2e-3
    assert _rel(out[~one], ref[~one]) < 1e-2


def _selected_tokens(block_ids, position, cr):
    """Token ids read for one query row, in the column order of
    qsa_selected_tokens: selected compressed blocks, then the open tail."""
    seq_len = int(position) + 1
    visible = seq_len // cr
    topk = block_ids.numel()
    toks = []
    for c in range(min(visible, topk) * cr):
        b = int(block_ids[c // cr])
        if b >= 0:
            toks.append(b * cr + c % cr)
    toks.extend(range(visible * cr, seq_len))
    return toks


def _sparse_reference(q, cache, block_table, block_ids, positions, token_to_req,
                      cr, fmt, gate):  # fmt: skip
    num_q, hq, _ = q.shape
    hkv = cache.shape[1]
    out = torch.zeros(num_q, hq, HEAD, dtype=torch.float32, device=q.device)
    for i in range(num_q):
        toks = torch.tensor(
            _selected_tokens(block_ids[i], positions[i], cr), device=q.device
        )
        if toks.numel() == 0:
            continue
        req = int(token_to_req[i])
        blocks = block_table[req, toks // BLOCK].long()
        k, v = sq.reference_dequantize(cache[blocks, :, toks % BLOCK], fmt)
        k = k.repeat_interleave(hq // hkv, dim=1)
        v = v.repeat_interleave(hq // hkv, dim=1)
        p = torch.softmax(torch.einsum("hd,thd->ht", q[i].float(), k) * SCALE, -1)
        out[i] = torch.einsum("ht,thd->hd", p, v)
    if gate is not None:
        out = out * torch.sigmoid(gate.float())
    return out


@pytest.mark.parametrize("cache_dtype", CACHE_DTYPES)
@pytest.mark.parametrize("num_q,num_splits", [(6, 4), (300, 1)])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
def test_decode_sparse_matches_reference(cache_dtype, num_q, num_splits, gated,
                                         pos_dtype):  # fmt: skip
    """QSA sparse attention: the kernel resolves the indexer selection
    (block ids, -1 padded, duplicates allowed) plus the causal tail itself.
    300 query rows take the prefill tile path."""
    torch.manual_seed(3)
    dev, fmt = "cuda", _format(cache_dtype)
    signs = sq.sign_bits(HEAD).to(dev)
    hkv, group, cr, topk = 2, 8, 4, 32
    lens = [3000, 517]
    cache, block_table = _paged_requests(fmt, lens, hkv, signs, seed=4)
    token_to_req = torch.randint(0, len(lens), (num_q,), device=dev, dtype=torch.int32)
    lens_t = torch.tensor(lens, device=dev)
    positions = (torch.rand(num_q, device=dev) * lens_t[token_to_req.long()]).long()
    positions[0] = 0
    visible = (positions + 1) // cr
    block_ids = (
        torch.rand(num_q, topk, device=dev) * visible[:, None].clamp(min=1)
    ).int()
    block_ids[:, -3:] = -1
    block_ids[1, 1] = block_ids[1, 0]  # duplicate selection
    positions = positions.to(pos_dtype)
    q = (torch.randn(num_q, hkv * group, HEAD, device=dev) * 2).half()
    gate = torch.randn_like(q) if gated else None
    out = torch.empty_like(q)
    mid_o = torch.empty(
        num_q, hkv * group, num_splits, HEAD + 2, dtype=torch.float32, device=dev
    )
    _ops().octave_decode_sparse(
        out, q, cache, block_ids, positions, token_to_req, block_table, mid_o,
        signs, signs, SCALE, num_splits, fmt.kernel_code, cr, 1, gate,
    )  # fmt: skip
    ref = _sparse_reference(
        q, cache, block_table, block_ids, positions, token_to_req, cr, fmt, gate
    )
    assert _rel(out, ref) < 2e-2


def test_rejects_bad_arguments():
    dev, fmt = "cuda", _format("octave_k3v4")
    signs = sq.sign_bits(HEAD).to(dev)
    k = torch.randn(4, 1, HEAD, device=dev).half()
    cache = torch.zeros(1, 1, BLOCK, fmt.slot_bytes, dtype=torch.uint8, device=dev)
    slots = torch.arange(4, device=dev)
    with pytest.raises(RuntimeError, match="slot size mismatch"):
        _ops().octave_cache_store(k, k, cache, slots, signs, signs, 3)
    with pytest.raises(RuntimeError, match="slot_mapping"):
        _ops().octave_cache_store(
            k, k, cache, slots.int(), signs, signs, fmt.kernel_code
        )
    with pytest.raises(RuntimeError, match="unknown format"):
        _ops().octave_slot_bytes(5)


def _local_memory_kernels(res_usage: str) -> list[str]:
    """Kernels with a stack frame or local memory in `cuobjdump -res-usage`
    output (spills live in the stack frame)."""
    bad, arch, func = [], "", ""
    for line in res_usage.splitlines():
        line = line.strip()
        if line.startswith("arch ="):
            arch = line.split("=", 1)[1].strip()
        elif line.startswith("Function "):
            func = line[len("Function ") :].rstrip(":")
        elif line.startswith("REG:") and func:
            fields = dict(f.split(":", 1) for f in line.split() if ":" in f)
            used = int(fields.get("STACK", 0)) or int(fields.get("LOCAL", 0))
            if used:
                bad.append(f"{arch} {func}: {line}")
            func = ""
    return bad


def test_kernels_have_no_local_memory():
    """Static: no kernel in vllm._octave_C uses local memory (CUDA's scratch)
    on any built architecture. Needs cuobjdump of the CUDA toolkit."""
    import os
    import shutil
    import subprocess

    import vllm._octave_C as ext
    from torch.utils.cpp_extension import CUDA_HOME

    tool = shutil.which("cuobjdump") or (
        os.path.join(CUDA_HOME, "bin", "cuobjdump") if CUDA_HOME else None
    )
    lib = ext.__file__
    if tool is None or not os.path.exists(tool):
        pytest.skip("cuobjdump not found")
    assert tool is not None and lib is not None
    out = subprocess.run(
        [tool, "-res-usage", lib],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "Function " in out, "no kernels found in " + lib
    bad = _local_memory_kernels(out)
    assert not bad, "local memory in:\n" + "\n".join(bad)
