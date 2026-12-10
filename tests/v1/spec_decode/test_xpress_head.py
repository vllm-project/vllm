# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy

import pytest
import torch

from vllm.model_executor.models.qwen3_xpress import XPressRefinerHead
from vllm.platforms import current_platform
from vllm.utils.mem_utils import get_max_shared_memory_bytes
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.gpu.spec_decode.xpress import kernels

V, H, B, R = 61, 32, 8, 16
DEVICE = torch.device(current_platform.device_type)


# Serving stores L*tril + I and drops the residual; training stores raw L and adds it.
# If these ever diverge, a checkpoint silently means something different at
# serving time.
def test_fold_matches_the_unfolded_sublayer():
    head = _head()
    torch.manual_seed(3)
    raw_l = torch.randn(R, B, B, dtype=torch.float64) * 0.3
    h, prev = _inputs()
    hcache = head.hidden_cache(h)

    expected = _unfolded_refine_bias(head, raw_l, prev, hcache)

    head.fold_from_raw_(raw_l)
    actual = head.refine_bias(prev, hcache)

    torch.testing.assert_close(actual, expected)


# Jacobi iteration is only valid because of this: a settled prefix cannot be disturbed
# by later slots that are still changing.
def test_block_mixing_is_causal():
    head = _head()
    head.fold_from_raw_(torch.randn(R, B, B, dtype=torch.float64) * 0.3)
    h, prev = _inputs()
    hcache = head.hidden_cache(h)

    cut = 5
    perturbed = prev.clone()
    perturbed[:, cut] = (perturbed[:, cut] + 7) % V

    base = head.refine_bias(prev, hcache)
    other = head.refine_bias(perturbed, hcache)

    torch.testing.assert_close(other[:, :cut], base[:, :cut])
    assert not torch.allclose(other[:, cut:], base[:, cut:]), (
        "perturbing prev[cut] changed nothing at or after cut -- the mixer is "
        "not wired to the block at all"
    )


# A weight update reruns the post-load hook: the fused copies take the new weights
# and keep their storage, which captured CUDA graphs read.
def test_fused_buffers_refilled_in_place():
    head = _head()
    head.fold_from_raw_(torch.randn(R, B, B, dtype=torch.float64) * 0.3)
    head.process_weights_after_loading()
    buf = head._fused_buf
    assert buf is not None
    ptrs = {k: v.data_ptr() for k, v in buf.items()}

    with torch.no_grad():
        head.mlp_down.weight.mul_(-2)
    head.fold_from_raw_(torch.randn(R, B, B, dtype=torch.float64) * 0.3)
    head.process_weights_after_loading()

    assert head._fused_buf is buf
    assert {k: v.data_ptr() for k, v in buf.items()} == ptrs
    torch.testing.assert_close(buf["wd_t"], head.mlp_down.weight.t())
    torch.testing.assert_close(buf["mix_kjc"], head.mix_L.permute(1, 2, 0))


# Greedy refine has no sampling, so repeated calls must agree exactly, also when
# one returns the refined logits the online acceptance estimator reads. Those
# must be the logits the draft was picked from. The fused kernels are the only
# implementation, so this runs where they do: on a GPU, at the serving dtype.
@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs CUDA, ROCm or XPU",
)
@pytest.mark.parametrize("topc", [0, 16])
def test_jacobi_is_deterministic(topc: int):
    dtype = torch.bfloat16
    head = _head(device=DEVICE, dtype=dtype)
    head.topc = topc
    head.fold_from_raw_(torch.randn(R, B, B, dtype=dtype, device=DEVICE) * 0.3)
    head.process_weights_after_loading()
    torch.manual_seed(13)
    base = torch.randn(2, B, V, dtype=dtype, device=DEVICE)
    h = torch.randn(2, B, H, dtype=dtype, device=DEVICE)
    anchor = torch.randint(0, V, (2,), device=DEVICE)
    tok_am1 = torch.randint(0, V, (2,), device=DEVICE)

    first, no_logits = head.jacobi_refine_greedy(base, h, anchor, tok_am1, 4)
    second, logits = head.jacobi_refine_greedy(
        base, h, anchor, tok_am1, 4, return_logits=True
    )
    assert first.shape == (2, B - 1)
    assert torch.equal(first, second)
    assert no_logits is None
    assert logits is not None and logits.shape == (2 * (B - 1), topc or V)
    if not topc:
        picked = logits.gather(1, first.reshape(-1, 1)).squeeze(1)
        torch.testing.assert_close(picked, logits.max(dim=-1).values)


# Every launch config of the latent pass must compute the same latent, at the
# Qwen3-8B-XPress-b16 shapes the tile sizes were chosen for. Each pipeline stage of
# the in-kernel MLP holds its three [R, HT] weight tiles in shared memory (plus one
# more as headroom); per stage count, the largest HT that fits this device runs.
_RANK, _MLP_HIDDEN, _BLOCK = 256, 512, 16


def _fused_mlp_tiles() -> list[tuple[int, int]]:
    if current_platform.is_xpu() and torch.xpu.is_available():
        smem = torch.xpu.get_device_properties(0).local_mem_size
    elif current_platform.is_cuda_alike() and torch.cuda.is_available():
        smem = get_max_shared_memory_bytes()
    else:
        return []
    tiles = []
    for stages in (1, 2, 3):
        fit = [ht for ht in (64, 32, 16) if (3 * stages + 1) * _RANK * ht * 2 <= smem]
        tiles += [(fit[0], stages)] if fit else []
    return tiles


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs CUDA, ROCm or XPU",
)
@pytest.mark.parametrize("kc", [None, _RANK // 2, _RANK // 4])
@pytest.mark.parametrize(
    "do_mlp,rc,ht,num_stages",
    [(None, None, 64, None)]
    + [(False, rc, 64, 1) for rc in (None, 16, _RANK)]
    + [(True, None, ht, s) for ht, s in _fused_mlp_tiles()],
)
def test_latent_pass_matches_reference(
    do_mlp: bool | None,
    rc: int | None,
    kc: int | None,
    ht: int,
    num_stages: int | None,
):
    set_random_seed(0)
    n, v = 5, 1000
    head = XPressRefinerHead(
        vocab_size=v,
        hidden_size=64,
        block_size=_BLOCK,
        rank=_RANK,
        mlp_hidden=_MLP_HIDDEN,
    ).to(device=DEVICE, dtype=torch.bfloat16)
    with torch.no_grad():
        # At the default init the MLP adds only ~5% to its input, below what the
        # tolerance can tell apart; doubling its weights makes it ~45%.
        for w in (head.mlp_gate.weight, head.mlp_up.weight, head.mlp_down.weight):
            w.mul_(2)
    head.fold_from_raw_(torch.randn(_RANK, _BLOCK, _BLOCK, device=DEVICE) * 0.3)
    head.process_weights_after_loading()
    ref_head = copy.deepcopy(head).float()
    buf = head._fused_buf
    blk = torch.randint(0, v, (n, _BLOCK), device=DEVICE)
    tok_am1 = torch.randint(0, v, (n,), device=DEVICE)
    hcache = ref_head.hidden_cache(torch.randn(n, _BLOCK, 64, device=DEVICE))
    prev = torch.cat([tok_am1[:, None], blk[:, :-1]], dim=1)
    expected = ref_head._refine_latent(prev, hcache)[:, 1:]

    xh = (hcache @ ref_head.in_proj.weight[:, : 2 * _RANK].t()).bfloat16()
    lat = torch.empty(n, _BLOCK - 1, _RANK, dtype=torch.bfloat16, device=DEVICE)
    kernels.xpress_latent_pass(
        blk,
        tok_am1,
        xh,
        lat,
        head.w1.weight,
        buf["wlat_t"],
        buf["mix_kjc"],
        buf["wg_t"],
        buf["wu_t"],
        buf["wd_t"],
        # On ROCm this is the buffer process_weights_after_loading built, so the
        # concatenation the GEMM MLP actually runs on is covered here too.
        buf.get("wgu_t", torch.cat([buf["wg_t"], buf["wu_t"]], dim=1)),
        do_mlp=do_mlp,
        kc=kc,
        rc=rc,
        ht=ht,
        num_stages=num_stages,
    )

    # The latent is stored in bf16 and stays below 4, where one bf16 ulp is 2**-6.
    torch.testing.assert_close(lat.float(), expected, atol=2**-6, rtol=1.6e-2)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs CUDA, ROCm or XPU",
)
def test_fused_topc_argmax_nan_and_finite():
    # C=5 < BLOCK_C=8 exercises padded lanes in _xpress_topc_argmax_to_blk_kernel.
    n, bm1, c = 5, 1, 5
    dtype = torch.bfloat16
    base = torch.zeros((n, bm1, c), device=DEVICE, dtype=dtype)
    bias = torch.zeros_like(base)

    # Row 0: all NaN; must pick its own candidate and never leak row 1's sentinel.
    base[0, 0].fill_(float("nan"))
    # Row 1: mixed NaN + finite with finite max at index 2 (not index 0).
    base[1, 0] = torch.tensor(
        [float("nan"), -5.0, 4.0, float("nan"), -1.0], device=DEVICE, dtype=dtype
    )
    # Row 2: mixed NaN + finite with NaN placed after the finite max at index 0.
    base[2, 0] = torch.tensor(
        [10.0, float("nan"), 1.0, 2.0, float("nan")], device=DEVICE, dtype=dtype
    )
    bias[2, 0] = torch.tensor([0.0, 0.0, 3.0, 0.0, 0.0], device=DEVICE, dtype=dtype)
    # Row 3: all-finite control with a tie between indices 1 and 3 (tie-break left).
    base[3, 0] = torch.tensor([-2.0, 1.5, 0.5, 2.5, -1.0], device=DEVICE, dtype=dtype)
    bias[3, 0] = torch.tensor([0.0, 1.5, 0.5, 0.5, 0.0], device=DEVICE, dtype=dtype)
    # Row 4 (last row): NaN produced by (+inf) + (-inf) at the end of the buffer.
    base[4, 0].fill_(float("inf"))
    bias[4, 0].fill_(float("-inf"))

    cand = torch.arange(n * bm1 * c, device=DEVICE, dtype=torch.int64).view(n, bm1, c)
    sentinel = 999999
    cand[1, 0, 0] = sentinel
    anchors = torch.arange(100, 100 + n, device=DEVICE, dtype=torch.int64)
    blk = torch.full((n, bm1 + 1), -1, device=DEVICE, dtype=torch.int64)
    blk[:, 0] = anchors

    kernels.fused_topc_argmax_to_blk(base, bias, cand, blk)

    assert torch.equal(blk[:, 0], anchors)
    assert blk[0, 1].item() == cand[0, 0, 0].item()
    assert blk[0, 1].item() != sentinel
    assert blk[1, 1].item() == cand[1, 0, 2].item()
    assert blk[2, 1].item() == cand[2, 0, 0].item()
    expected_row3 = cand[3, 0, (base[3, 0] + bias[3, 0]).argmax().item()].item()
    assert blk[3, 1].item() == expected_row3
    assert blk[4, 1].item() == cand[4, 0, 0].item()


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs CUDA, ROCm or XPU",
)
@pytest.mark.parametrize(
    "v,block_v",
    [
        # V % BLOCK_V != 0 and num_v_blocks = 3 < BLOCK_N = 64.
        (150, 64),
        # V % BLOCK_V != 0 and num_v_blocks = 66 > BLOCK_N = 64 (multi-block tail).
        (1050, 16),
    ],
)
def test_fused_add_argmax_nan_and_finite(v: int, block_v: int):
    set_random_seed(0)
    n, bm1 = 3, 2
    rows = n * bm1
    dtype = torch.bfloat16
    num_v_blocks = (v + block_v - 1) // block_v

    base = torch.zeros((rows, v), device=DEVICE, dtype=dtype)
    bias = torch.zeros((rows, v), device=DEVICE, dtype=dtype)

    # Row 0: all NaN across every vocab chunk.
    base[0].fill_(float("nan"))
    # Row 1: all NaN except a single finite negative value in the last partial chunk.
    base[1].fill_(float("nan"))
    base[1, v - 1] = -100.0
    # Row 2: finite max in chunk 0 followed by NaN in the rest of the row.
    base[2].fill_(float("nan"))
    base[2, 5] = 12.0
    # Row 3: all-finite random logits control.
    base[3] = torch.randn(v, device=DEVICE, dtype=dtype)
    bias[3] = torch.randn(v, device=DEVICE, dtype=dtype)
    # Row 4: all-finite cross-chunk tie (tie-break left must pick index 3).
    base[4].fill_(-1.0)
    base[4, 3] = 5.0
    base[4, v - 1] = 5.0
    # Row 5 (last row): all NaN from (+inf) + (-inf).
    base[5].fill_(float("inf"))
    bias[5].fill_(float("-inf"))

    out_val = torch.empty((rows, num_v_blocks), device=DEVICE, dtype=torch.float32)
    out_idx = torch.empty((rows, num_v_blocks), device=DEVICE, dtype=torch.int64)
    anchors = torch.arange(200, 200 + n, device=DEVICE, dtype=torch.int64)
    blk = torch.full((n, bm1 + 1), -1, device=DEVICE, dtype=torch.int64)
    blk[:, 0] = anchors

    kernels.fused_add_argmax_to_blk(base, bias, out_val, out_idx, blk, block_v=block_v)

    assert torch.equal(blk[:, 0], anchors)
    assert not torch.isnan(out_val).any()
    assert ((out_idx >= 0) & (out_idx < v)).all()

    got = blk[:, 1:].reshape(rows)
    assert ((got >= 0) & (got < v)).all()
    assert got[0].item() == 0
    assert got[1].item() == v - 1
    assert got[2].item() == 5
    assert got[3].item() == (base[3] + bias[3]).argmax().item()
    assert got[4].item() == 3
    assert got[5].item() == 0


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs CUDA, ROCm or XPU",
)
@pytest.mark.parametrize("num_chunks", [5, 67])
def test_add_argmax_reduce_kernel_direct_nan(num_chunks: int):
    # Directly feed NaN into _xpress_add_argmax_reduce_to_blk_kernel with
    # num_chunks % BLOCK_N != 0 (BLOCK_N=64) to verify zero OOB cross-row leak.
    n, bm1 = 5, 1
    tail_start = (num_chunks // 64) * 64
    out_val = torch.full(
        (n, num_chunks), float("nan"), device=DEVICE, dtype=torch.float32
    )
    # Row 0: all NaN (out_idx starts at 1, so zero-init cannot pass by coincidence).
    # Row 1: finite value before trailing NaNs in the partial tail chunk;
    # unguarded tl.argmax would read and store row 2's sentinel at out_idx[2, 0].
    out_val[1, tail_start] = -5.0
    # Row 2: all NaN except a finite value at the final valid chunk.
    out_val[2, -1] = -5.0
    # Row 3: finite winner in iteration 0 followed by raw NaNs (including
    # iteration 1 when num_chunks=67) so later NaN chunks never clobber it.
    out_val[3, 0] = 3.0
    # Row 4 (last row): all NaN at the end of the buffer.

    out_idx = torch.arange(
        1, 1 + n * num_chunks, device=DEVICE, dtype=torch.int64
    ).view(n, num_chunks)
    sentinel = 999999
    out_idx[1, tail_start] = 42
    out_idx[2, 0] = sentinel
    out_idx[2, -1] = 55
    out_idx[3, 0] = 66
    out_idx[4, 0] = 77

    blk = torch.full((n, bm1 + 1), -1, device=DEVICE, dtype=torch.int64)
    kernels._xpress_add_argmax_reduce_to_blk_kernel[(n,)](
        out_val,
        out_idx,
        blk,
        num_chunks,
        bm1,
        out_val.stride(0),
        out_idx.stride(0),
        BLOCK_N=64,
        num_warps=1,
    )

    assert blk[0, 1].item() == out_idx[0, 0].item()
    assert blk[0, 1].item() != sentinel
    assert blk[1, 1].item() == 42
    assert blk[1, 1].item() != sentinel
    assert blk[2, 1].item() == 55
    assert blk[3, 1].item() == 66
    assert blk[4, 1].item() == 77


def _head(
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> XPressRefinerHead:
    torch.manual_seed(seed)
    head = XPressRefinerHead(
        vocab_size=V, hidden_size=H, block_size=B, rank=R, mlp_hidden=2 * R
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        for w in (
            head.w1.weight,
            head.w2.weight,
            head.down_h.weight,
            head.down_g.weight,
            head.in_proj.weight,
            head.mlp_gate.weight,
            head.mlp_up.weight,
            head.mlp_down.weight,
        ):
            w.normal_(0.0, 0.3)
    return head


def _inputs(n: int = 3, seed: int = 7):
    torch.manual_seed(seed)
    h = torch.randn(n, B, H, dtype=torch.float64)
    prev = torch.randint(0, V, (n, B))
    return h, prev


def _unfolded_refine_bias(head, raw_l, prev, hcache):
    """refine_bias written out in the training-time form.

    The mixer is applied as a residual around the raw, strictly causal L, which
    is what a training checkpoint stores. Everything else reuses the head's own
    submodules: the only thing under test is the fold.
    """
    tril = torch.tril(torch.ones(B, B, dtype=torch.float64))
    lat = head.w1(prev)
    x = head.in_proj(torch.cat([hcache, lat], dim=-1))
    mixed = torch.bmm((raw_l * tril), x.permute(2, 1, 0)).permute(2, 1, 0)
    x = x + mixed
    x = x + head.mlp_down(torch.nn.functional.silu(head.mlp_gate(x)) * head.mlp_up(x))
    return head.w2(x)
