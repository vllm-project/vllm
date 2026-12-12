# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flint's MoE block on XPU (`FlintSparseMoeBlock`: `GateLinear`, sigmoid
top-6 with renormalized weights, `XPUExperts`, ungated shared expert) against
an fp32 torch reference at Flint's expert shapes (hidden 2048, 256 experts,
top-6), for the per-rank expert widths of TP 1 and 8 (I = 512 / TP)."""

import pytest
import torch

from tests.models.flint.xpu.utils import (
    DEVICE,
    HIDDEN,
    TINY_CONFIG,
    requires_xpu,
    write_config,
)
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.platforms import current_platform

pytestmark = requires_xpu

NUM_EXPERTS, TOP_K, SHARED = 256, 6, 1024


def _route(tokens: int, hot: bool, gen: torch.Generator) -> torch.Tensor:
    """[tokens, 6] distinct expert ids per token: uniform, or `hot` (half of
    the picks from 8 experts, so a few experts get most tokens)."""
    ids = []
    for _ in range(tokens):
        if hot:
            picks = torch.randperm(8, generator=gen, device="cpu")[:3]
            rest = torch.randperm(NUM_EXPERTS - 8, generator=gen, device="cpu")[:3] + 8
            picks = torch.cat([picks, rest])
        else:
            picks = torch.randperm(NUM_EXPERTS, generator=gen, device="cpu")[:TOP_K]
        ids.append(picks)
    return torch.stack(ids)


def _inputs(gate_w: torch.Tensor, ids: torch.Tensor, gen: torch.Generator):
    """Tokens whose router logits are about `c in [2, 4]` for their chosen
    experts and about 0 elsewhere, so the top-6 set is unambiguous."""
    g = gate_w.float().cpu()
    dirs = g / g.pow(2).sum(-1, keepdim=True)
    coef = 2.0 + 2.0 * torch.rand(
        ids.shape, generator=gen, device="cpu", dtype=torch.float32
    )
    x = torch.einsum("tk,tkh->th", coef, dirs[ids])
    x += 0.01 * torch.randn(x.shape, generator=gen, device="cpu", dtype=torch.float32)
    return x.bfloat16().to(DEVICE)


def _reference(x, gate_w, w13, w2, sh_gate_up, sh_down, inter):
    """fp32 reference from the bf16 weights: sigmoid scores of the top-6
    logits, renormalized; SwiGLU experts; plus the ungated shared expert."""
    xf = x.float()
    scores = torch.sigmoid(xf @ gate_w.float().t())
    weights, ids = scores.topk(TOP_K, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True)

    def swiglu(h, gate_up, down, width):
        gu = h @ gate_up.float().t()
        act = torch.nn.functional.silu(gu[:, :width]) * gu[:, width:]
        return act @ down.float().t()

    out = swiglu(xf, sh_gate_up, sh_down, SHARED)
    for t in range(x.shape[0]):
        for j in range(TOP_K):
            e = int(ids[t, j])
            out[t] += weights[t, j] * swiglu(xf[t : t + 1], w13[e], w2[e], inter)[0]
    return out, ids


@pytest.mark.parametrize("inter", [512, 64])
@pytest.mark.parametrize("tokens,hot", [(1, False), (300, True)])
def test_moe_block_matches_torch(tmp_path, inter, tokens, hot):
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExperts
    from vllm.models.flint.xpu.model import FlintSparseMoeBlock
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    cfg = dict(
        TINY_CONFIG,
        hidden_size=HIDDEN,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=SHARED,
    )
    config = VllmConfig(
        model_config=ModelConfig(
            model=write_config(tmp_path, cfg),
            skip_tokenizer_init=True,
            dtype=torch.bfloat16,
            max_model_len=512,
        )
    )
    gen = torch.Generator().manual_seed(inter * 1000 + tokens)
    try:
        with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16):
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                backend=current_platform.dist_backend,
                distributed_init_method=f"file://{tmp_path / 'distributed'}",
            )
            initialize_model_parallel(1, 1)
            init_workspace_manager(torch.device(DEVICE))
            with torch.device(DEVICE):
                block = FlintSparseMoeBlock(
                    config.model_config.hf_config, prefix="model.layers.2.mlp"
                )
                params = dict(block.named_parameters())
                with torch.no_grad():
                    for name, p in params.items():
                        scale = 0.02 if "gate.weight" in name else 0.05
                        values = torch.randn(p.shape, generator=gen, device="cpu")
                        values *= scale
                        p.copy_(values.to(p.dtype))
                w13 = params["experts.routed_experts.w13_weight"].detach().clone()
                w2 = params["experts.routed_experts.w2_weight"].detach().clone()
                ref_weights = (
                    params["gate.weight"].detach().clone(),
                    w13,
                    w2,
                    params["shared_expert.gate_up_proj.weight"].detach().clone(),
                    params["shared_expert.down_proj.weight"].detach().clone(),
                )
                for layer in block.modules():
                    method = getattr(layer, "quant_method", None)
                    if method is not None:
                        method.process_weights_after_loading(layer)
                kernel = block.experts.routed_experts.quant_method.moe_kernel
                assert kernel is not None
                assert isinstance(kernel.fused_experts, XPUExperts)
                ids = _route(tokens, hot, gen)
                x = _inputs(ref_weights[0], ids, gen)
            with set_forward_context(None, config), torch.inference_mode():
                out = block(x)
            ref, ref_ids = _reference(x, *ref_weights, inter)
            assert (ref_ids.sort(-1).values.cpu() == ids.sort(-1).values).all()
            err = (out.float() - ref).norm() / ref.norm()
            # Two bf16 roundings (expert activations, output) in an fp32
            # accumulation: about 2 * 2^-9 relative.
            assert err < 1e-2, f"rel-L2 {err:.2e}"
    finally:
        reset_workspace_manager()
        cleanup_dist_env_and_memory()
