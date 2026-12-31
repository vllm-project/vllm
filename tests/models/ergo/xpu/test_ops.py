# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The XPU Triton kernels of Ergo (`vllm/models/ergo/xpu/ops`) against fp32
torch references at Ergo's shapes, and the descriptor path against the
pointer path; and the MX expert GEMM of `vllm/models/ergo/xpu/mx_moe.py`."""

import pytest
import torch

from tests.models.ergo.xpu.utils import (
    DEVICE,
    EPS,
    HEAD_DIM,
    HIDDEN,
    NUM_HEADS,
    NUM_KV_HEADS,
    ROPE_THETA,
    mxfp4_weights,
    mxfp8_weights,
    ref_qk_norm_rope,
    ref_residual_norm,
    requires_xpu,
    residual_coefficients,
    rms_norm,
)

pytestmark = requires_xpu


def _cos_sin_cache(max_pos: int) -> torch.Tensor:
    """The fp32 (cos | sin) cache `get_rope` builds for Ergo's local layers."""
    from vllm.model_executor.layers.rotary_embedding import get_rope

    rope = get_rope(
        HEAD_DIM,
        max_position=max_pos,
        is_neox_style=False,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        dtype=torch.float32,
    )
    return rope.cos_sin_cache.to(DEVICE)


# TP 1 and TP 8 head counts per rank.
@pytest.mark.parametrize("heads", [(NUM_HEADS, NUM_KV_HEADS), (8, 1)])
# Shorter than one 16-token tile, one full tile, several tiles and a tail.
@pytest.mark.parametrize("num_tokens", [1, 16, 300])
@pytest.mark.parametrize("rope", [True, False])
@pytest.mark.parametrize("use_td", [True, False])
def test_qk_norm_rope(default_vllm_config, heads, num_tokens, rope, use_td):
    """In place on `qkv`: per-head fp32 RMSNorm with fp32 weights, then
    interleaved RoPE on the local layers (none on the global layers), one
    rounding to bf16; v untouched."""
    from vllm.models.ergo.xpu.ops.qk_norm_rope import qk_norm_rope

    hq, hkv = heads
    gen = torch.Generator().manual_seed(num_tokens * 7 + hq)
    width = (hq + 2 * hkv) * HEAD_DIM
    qkv = (torch.randn(num_tokens, width, generator=gen) * 3).bfloat16().to(DEVICE)
    q_w = (1 + 0.1 * torch.randn(HEAD_DIM, generator=gen)).to(DEVICE)
    k_w = (1 + 0.1 * torch.randn(HEAD_DIM, generator=gen)).to(DEVICE)
    max_pos = 4096
    positions = torch.randint(0, max_pos, (num_tokens,), generator=gen).to(DEVICE)
    cache = _cos_sin_cache(max_pos) if rope else None
    args = (positions, q_w, k_w, cache, EPS, hq, hkv, HEAD_DIM)

    ref = ref_qk_norm_rope(qkv, *args)
    out = qkv.clone()
    qk_norm_rope(out, *args, use_td=use_td)
    v0 = (hq + hkv) * HEAD_DIM
    assert torch.equal(out[:, v0:], qkv[:, v0:])
    # One bf16 rounding of an fp32 result: within bf16 resolution (2**-7).
    torch.testing.assert_close(out.float(), ref.float(), rtol=2**-7, atol=1e-6)


def test_qk_norm_rope_td_path_uses_block_io():
    """The descriptor path compiles to descriptor loads and stores that the
    Intel backend marks for 2D block IO; the pointer path has neither."""
    from vllm.models.ergo.xpu.ops import qk_norm_rope as m

    hq, hkv, t = 8, 1, 64
    qkv = torch.randn(t, (hq + 2 * hkv) * HEAD_DIM, device=DEVICE).bfloat16()
    w = torch.ones(HEAD_DIM, device=DEVICE)
    pos = torch.arange(t, device=DEVICE)
    ttgir = {}
    for use_td in (True, False):
        compiled = m._qk_norm_rope_kernel[(t // m._BLOCK_T, hq + hkv)](
            qkv,
            qkv.stride(0),
            pos,
            w,
            w,
            qkv,
            0,
            t,
            EPS,
            NUM_Q_HEADS=hq,
            NUM_KV_HEADS=hkv,
            HEAD_DIM=HEAD_DIM,
            APPLY_ROPE=False,
            USE_TD=use_td,
            BLOCK_T=m._BLOCK_T,
        )
        ttgir[use_td] = compiled.asm["ttgir"]
    assert "tt.descriptor_load" in ttgir[True] and "ttig.block_io" in ttgir[True]
    assert "tt.descriptor_load" not in ttgir[False]
    assert "ttig.block_io" not in ttgir[False]


@pytest.mark.parametrize("num_tokens", [1, 37, 512])
@pytest.mark.parametrize("with_shared", [True, False])
def test_residual_norm(num_tokens, with_shared):
    """The sublayer boundary at Ergo's hidden size: shared-expert add,
    post-norm, gated residual mix and the next projection's input norm."""
    from vllm.models.ergo.xpu.ops.norm import residual_norm

    gen = torch.Generator().manual_seed(num_tokens + with_shared)

    def rnd(*shape, std=1.0):
        return (torch.randn(shape, generator=gen) * std).to(DEVICE)

    branch = rnd(num_tokens, HIDDEN).bfloat16()
    residual = rnd(num_tokens, HIDDEN, std=4.0)
    post_w, next_w = 1 + 0.1 * rnd(HIDDEN), 1 + 0.1 * rnd(HIDDEN)
    branch_coef, residual_coef = residual_coefficients(rnd(HIDDEN))
    shared = rnd(num_tokens, HIDDEN).bfloat16() if with_shared else None
    shared_scale = 1 + 0.1 * rnd(HIDDEN) if with_shared else None
    args = (branch, residual, post_w, branch_coef, residual_coef, next_w, EPS)

    new_residual, next_input = residual_norm(
        *args, shared=shared, shared_scale=shared_scale
    )
    ref_residual, _ = ref_residual_norm(*args, shared=shared, shared_scale=shared_scale)
    assert new_residual.dtype == torch.float32 and next_input.dtype == torch.bfloat16
    bound = torch.full_like(ref_residual, 1e-5)
    if with_shared:
        # The kernel rounds the normalized shared term and the branch sum to
        # bf16; either may land one bf16 ulp (at most 2^-7 relative to that
        # term) from the reference's rounding. The post-norm and the branch
        # coefficient scale that error.
        assert shared is not None and shared_scale is not None
        sh = rms_norm(shared.float(), shared_scale, EPS)
        s = branch.float() + sh
        rstd = torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + EPS)
        bound += 2**-7 * (sh.abs() + s.abs()) * rstd * post_w.abs() * branch_coef
    assert ((new_residual - ref_residual).abs() <= bound).all()
    # The next projection's input from the kernel's own residual: one bf16
    # rounding of an fp32 result.
    ref_next = rms_norm(new_residual, next_w, EPS)
    torch.testing.assert_close(
        next_input.float(), ref_next.bfloat16().float(), rtol=2**-7, atol=1e-6
    )


@pytest.mark.parametrize("num_tokens", [1, 9, 200])
def test_pack_routes(num_tokens):
    """`[K + 1, T, H]`: the permuted route rows (zero for `-1`), then the
    shared row; a pure gather, so exact."""
    from vllm.models.ergo.xpu.ops.moe import pack_routes

    top_k, hidden = 8, 1024
    gen = torch.Generator().manual_seed(num_tokens)
    rows = torch.randn(num_tokens * top_k, hidden, generator=gen).bfloat16()
    perm = torch.randperm(num_tokens * top_k, generator=gen).view(num_tokens, top_k)
    perm = perm.masked_fill(torch.rand(perm.shape, generator=gen) < 0.2, -1)
    shared = torch.randn(num_tokens, hidden, generator=gen).bfloat16()
    out = pack_routes(
        rows.to(DEVICE), perm.to(torch.int32).to(DEVICE), shared.to(DEVICE)
    ).cpu()
    ref = torch.zeros(top_k + 1, num_tokens, hidden, dtype=torch.bfloat16)
    for t in range(num_tokens):
        for k in range(top_k):
            if perm[t, k] >= 0:
                ref[k, t] = rows[perm[t, k]]
    ref[top_k] = shared
    assert torch.equal(out, ref)


@pytest.mark.parametrize(
    "quant,split_dots", [("mxfp4", True), ("mxfp4", False), ("mxfp8", False)]
)
@pytest.mark.parametrize("use_td", [True, False])
# A whole number of 128-wide K tiles, and a tail of one scale group.
@pytest.mark.parametrize("k", [1024, 1056])
def test_mx_moe_w16(quant, split_dots, use_td, k):
    """Each local route's row is its token times the dequantized MXFP4 /
    MXFP8 weights of its expert (e2m1 / e4m3 times the e8m0 scale) times its
    routing weight, on both paths and both weight loads; routes to experts
    not on this rank (`expert_map` -1) are not computed."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.models.ergo.xpu.mx_moe import mx_moe_w16

    num_experts, local, n, tokens, top_k = 16, 8, 384, 40, 4
    gen = torch.Generator().manual_seed(k)
    weights = {"mxfp4": mxfp4_weights, "mxfp8": mxfp8_weights}[quant]
    w, scale, values = weights(local, n, k, -6, gen)
    a = torch.randn(tokens, k, generator=gen).bfloat16()
    ids = torch.stack(
        [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(tokens)]
    )
    route_weights = torch.rand(tokens * top_k, generator=gen)
    # Odd experts are local, in order.
    expert_map = torch.full((num_experts,), -1, dtype=torch.int32)
    expert_map[1::2] = torch.arange(local, dtype=torch.int32)
    config = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128}
    config["GROUP_SIZE_M"] = 1
    align = moe_align_block_size(
        ids.to(DEVICE, torch.int32), 16, num_experts, expert_map.to(DEVICE)
    )
    out = torch.empty(tokens, top_k, n, dtype=torch.bfloat16, device=DEVICE)
    mx_moe_w16(
        a.to(DEVICE),
        w.to(DEVICE),
        scale.to(DEVICE),
        out,
        *align[:3],
        top_k,
        config,
        split_dots=split_dots,
        use_td=use_td,
        topk_weights=route_weights.to(DEVICE),
    )
    local_ids = expert_map[ids].long()
    ref = torch.einsum("tc,tjcn->tjn", a.float(), values[local_ids.clamp(min=0)])
    ref *= route_weights.view(tokens, top_k, 1)
    is_local = local_ids >= 0
    # Exact bf16 weights and fp32 accumulation: one bf16 output rounding.
    torch.testing.assert_close(
        out.float().cpu()[is_local], ref[is_local], rtol=2**-8, atol=1e-5
    )


def test_mx_moe_tuned_launch_files():
    """Each entry of every shipped tuned launch file has the path and row
    block that `mx_moe_config` picks for its first token count (else
    `mx_moe_launch` ignores it). On the file's own device `tuned_launch_file`
    finds the file and a batch gets the entry's tiles and descriptor choice."""
    import json

    from vllm.models.ergo.xpu import mx_moe
    from vllm.utils.platform_utils import get_device_name_as_file_name

    files = sorted(mx_moe.TUNED_LAUNCH_DIR.glob("*.json"))
    assert files
    this_device = get_device_name_as_file_name()
    for path in files:
        fields = dict(f.split("=", 1) for f in path.stem.split(","))
        experts, width = int(fields["E"]), int(fields["N"])
        packed = fields["dtype"] == "mxfp4"
        own_device = fields["device_name"] == this_device
        if own_device:
            assert mx_moe.tuned_launch_file(experts, width, fields["dtype"]) == path
        with open(path) as f:
            doc = json.load(f)
        for key, entry in doc.items():
            if key == "triton_version":
                continue
            tokens = int(key)
            config, split = mx_moe.mx_moe_config(
                tokens, 8, experts, experts, HIDDEN, packed
            )
            launch = mx_moe.mx_moe_launch(
                tokens, 8, experts, experts, HIDDEN, width, packed
            )
            for got, name in zip(launch[2:], ("fc1", "fc2")):
                want = entry[name]
                assert (want["SPLIT_DOTS"], want["BLOCK_SIZE_M"]) == (
                    split,
                    config["BLOCK_SIZE_M"],
                ), (path.name, key, name)
                if own_device:
                    assert got == {
                        "tile": (
                            want["BLOCK_SIZE_N"],
                            want["BLOCK_SIZE_K"],
                            want["num_warps"],
                            want["num_stages"],
                        ),
                        "td": want["USE_TD"],
                    }
