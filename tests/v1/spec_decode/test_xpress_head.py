# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import math

import pytest
import torch

from vllm.model_executor.models.qwen3_xpress import DraftSampling, XPressRefinerHead
from vllm.platforms import current_platform
from vllm.utils.mem_utils import get_max_shared_memory_bytes
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import cache_candidate_logits
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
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

    first, no_logits, _ = head.jacobi_refine(base, h, anchor, tok_am1, 4)
    second, logits, _ = head.jacobi_refine(
        base, h, anchor, tok_am1, 4, return_logits=True
    )
    assert first.shape == (2, B - 1)
    assert torch.equal(first, second)
    assert no_logits is None
    assert logits is not None and logits.shape == (2 * (B - 1), topc or V)
    if not topc:
        picked = logits.gather(1, first.reshape(-1, 1)).squeeze(1)
        torch.testing.assert_close(picked, logits.max(dim=-1).values)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="needs CUDA, ROCm or XPU",
)
@pytest.mark.parametrize("use_block_verification", [False, True])
@pytest.mark.parametrize("num_passes", [1, B])
@pytest.mark.parametrize("topc", [0, 32])
def test_sampled_drafts_preserve_target_distribution(
    topc: int, num_passes: int, use_block_verification: bool
):
    """Verifying sampled drafts yields the target's tokens at every position,
    also when too few passes ran for the block to converge."""
    dtype, n, steps = torch.bfloat16, 1 << 16, B - 1
    head = _head(device=DEVICE, dtype=dtype, max_num_reqs=n)
    with torch.no_grad():
        head.w2.weight.mul_(0.5)
    head.fold_from_raw_(torch.randn(R, B, B, dtype=dtype, device=DEVICE) * 0.3)
    head.process_weights_after_loading()
    torch.manual_seed(13)
    # Every request drafts the same block with its own seed.
    base = 2 * torch.randn(1, B, V, dtype=dtype, device=DEVICE).expand(n, -1, -1)
    h = torch.randn(1, B, H, dtype=dtype, device=DEVICE).expand(n, -1, -1)
    anchor = torch.zeros(n, dtype=torch.int64, device=DEVICE)
    # Close to the draft, so that later positions are reached.
    head.topc = 0
    _, target, _ = head.jacobi_refine(
        base[:1], h[:1], anchor[:1], anchor[:1], B, return_logits=True
    )
    target = target.float() + 0.3 * torch.randn(steps, V, device=DEVICE)
    target = torch.cat([target, target[:1]])
    head.topc = topc

    reqs = torch.arange(n, device=DEVICE)
    temperature = torch.ones(n, device=DEVICE)
    draft_logits = DraftLogitsCache(
        n, steps, V, dtype=dtype, fill=-float("inf") if topc else 0.0, device=DEVICE
    )
    sampling = DraftSampling(
        pos=torch.arange(steps, device=DEVICE).repeat(n),
        idx_mapping=reqs.repeat_interleave(steps),
        draft_step=torch.arange(steps, dtype=torch.int32, device=DEVICE).repeat(n),
        temperature=temperature,
        seeds=reqs,
        use_fp64=False,
        logits_cache=draft_logits.values,
        logits_cache_row_mapping=None,
    )
    draft, logits, candidate_ids = head.jacobi_refine(
        base,
        h,
        anchor,
        anchor,
        num_passes,
        return_logits=bool(topc),
        sampling=sampling,
    )
    if topc:
        cached_ids = torch.zeros(n, steps, topc, dtype=torch.int64, device=DEVICE)
        cache_candidate_logits(
            draft_logits, cached_ids, candidate_ids, logits, sampling.idx_mapping, n
        )

    local_pos = torch.arange(B, dtype=torch.int32, device=DEVICE).repeat(n)
    sampled, num_sampled = rejection_sample(
        target.repeat(n, 1),
        draft_logits,
        torch.cat([anchor[:, None], draft], dim=1).flatten(),
        torch.arange(n + 1, dtype=torch.int32, device=DEVICE) * B,
        local_pos.long(),
        reqs,
        reqs.repeat_interleave(B),
        local_pos,
        temperature,
        reqs,
        steps,
        use_block_verification=use_block_verification,
    )

    assert (num_sampled > 2).sum() > n // 20, "later positions must be reached"
    for pos in range(B):
        tokens = sampled[num_sampled > pos, pos]
        if len(tokens) < 100 * V:
            break
        expected = target[pos].softmax(-1) * len(tokens)
        observed = tokens.bincount(minlength=V)
        chi2 = ((observed - expected) ** 2 / expected).sum().item()
        # About 10 sigma above the mean of a chi-squared with V - 1 degrees.
        assert chi2 < V - 1 + 10 * math.sqrt(2 * (V - 1)), f"position {pos}: {chi2}"


# Every launch config of the latent pass must compute the same latent, at the
# Qwen3-8B-XPress-b16 shapes the tile sizes were chosen for. Each pipeline stage of
# the in-kernel MLP holds its three [R, HT] weight tiles in shared memory (plus one
# more as headroom); per stage count, the largest HT that fits this device runs.
_RANK, _MLP_HIDDEN, _BLOCK = 256, 512, 16


def _fused_mlp_tiles() -> list[tuple[int, int]]:
    if not torch.accelerator.is_available():
        return []
    smem = get_max_shared_memory_bytes()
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


def _head(
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
    max_num_reqs: int = 256,
) -> XPressRefinerHead:
    torch.manual_seed(seed)
    head = XPressRefinerHead(
        vocab_size=V,
        hidden_size=H,
        block_size=B,
        rank=R,
        mlp_hidden=2 * R,
        max_num_reqs=max_num_reqs,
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
