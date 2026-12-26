# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's MoE block on XPU (`ErgoMoE`: sigmoid + bias top-8 routing with
renormalized, scaled weights, ReLU² experts, each route RMS-normalized with
its expert's scale by the experts' `post_gemm2_hook`, and the shared expert)
against an fp32 torch reference, for both XPU experts kernels: `XPUExperts`
(the default; its hook runs through the vllm-xpu-kernels `output_hook`) and
`TritonExperts` (`moe_backend="triton"`), and for MXFP4 and MXFP8 experts,
whose GEMM1 input is rounded to MXFP8 as in training: `XPUExpertsMxFp4` and
`XPUExpertsMxFp8` where they run bf16 activations, else and with
`moe_backend="triton"` the Ergo Triton experts `ErgoXpuMxExperts`."""

from contextlib import contextmanager

import pytest
import torch

from tests.models.ergo.xpu.utils import (
    DEVICE,
    HIDDEN,
    TINY_CONFIG,
    mxfp4_weights,
    mxfp8_weights,
    ref_moe,
    requires_xpu,
    write_config,
)
from vllm.config import KernelConfig, ModelConfig, VllmConfig, set_current_vllm_config
from vllm.platforms import current_platform

pytestmark = requires_xpu

TOP_K, SHARED = 8, 1024


def _route(tokens: int, num_experts: int, gen: torch.Generator) -> torch.Tensor:
    return torch.stack(
        [
            torch.randperm(num_experts, generator=gen, device="cpu")[:TOP_K]
            for _ in range(tokens)
        ]
    )


def _inputs(gate_kernel: torch.Tensor, ids: torch.Tensor, gen: torch.Generator):
    """Tokens whose router logits are about `c in [2, 4]` for their chosen
    experts and about 0 elsewhere, so the top-8 set is unambiguous under the
    router bias (sigmoid margin >= 0.38 against a bias spread of about 0.2)."""
    g = gate_kernel.float().t()
    dirs = g / g.pow(2).sum(-1, keepdim=True)
    coef = 2.0 + 2.0 * torch.rand(ids.shape, generator=gen, dtype=torch.float32)
    x = torch.einsum("tk,tkh->th", coef, dirs[ids])
    x += 0.01 * torch.randn(x.shape, generator=gen, dtype=torch.float32)
    return x.bfloat16()


def _weights(num_experts, inter, gen):
    """Checkpoint-layout tensors of one MoE layer (`Amazon-FMR/Ergo-bf16`)."""

    def rnd(*shape, std=1.0):
        return torch.randn(shape, generator=gen) * std

    return {
        "gate_kernel": rnd(HIDDEN, num_experts, std=HIDDEN**-0.5).bfloat16(),
        "router_bias": rnd(num_experts, std=0.03),
        "up_proj": rnd(num_experts, HIDDEN, inter, std=HIDDEN**-0.5).bfloat16(),
        "down_proj": rnd(num_experts, inter, HIDDEN, std=inter**-0.5).bfloat16(),
        "expert_output_norm.scale": 1 + rnd(num_experts, HIDDEN, std=0.1),
        "shared_up_proj": rnd(HIDDEN, SHARED, std=HIDDEN**-0.5).bfloat16(),
        "shared_down_proj": rnd(SHARED, HIDDEN, std=SHARED**-0.5).bfloat16(),
        "shared_expert_output_norm.scale": 1 + rnd(HIDDEN, std=0.1),
    }


_QUANT = {"mxfp4": mxfp4_weights, "mxfp8": mxfp8_weights}


@contextmanager
def _ergo_moe(tmp_path, moe_backend, quant, num_experts, inter, gen, spread=False):
    """An `ErgoMoE` on one rank, loaded through `load_weights` with
    checkpoint-layout tensors (MX scales as `mxfp4_weights(spread=spread)`)
    and post-processed by its quant method; yields the config, the block, its
    reference weights and its config dict.
    `ErgoMoE.process_weights_after_loading` (the hook setup) is left to the
    caller."""
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.models.ergo.xpu.moe import ErgoMoE
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    cfg = dict(
        TINY_CONFIG,
        hidden_size=HIDDEN,
        num_experts=num_experts,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=inter,
        shared_intermediate_size=SHARED,
    )
    if quant:
        cfg["quantization_config"] = {"quant_method": quant}
    config = VllmConfig(
        model_config=ModelConfig(
            model=write_config(tmp_path, cfg),
            skip_tokenizer_init=True,
            dtype=torch.bfloat16,
            max_model_len=512,
        ),
        kernel_config=KernelConfig(moe_backend=moe_backend),
    )
    w = _weights(num_experts, inter, gen)
    experts = [("up_proj", w["up_proj"]), ("down_proj", w["down_proj"])]
    if quant:
        up, up_scale, w["up_proj"] = _QUANT[quant](
            num_experts, inter, HIDDEN, -8, gen, spread
        )
        down, down_scale, w["down_proj"] = _QUANT[quant](
            num_experts, HIDDEN, inter, -6, gen, spread
        )
        experts = [
            ("up_proj", up),
            ("up_proj_scale", up_scale),
            ("down_proj", down),
            ("down_proj_scale", down_scale),
        ]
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
                block = ErgoMoE(
                    config, config.model_config.hf_config, prefix="model.layers.1"
                )
                # Names after `ErgoForCausalLM`'s mapper and `[in, out]`
                # transposes, as `ErgoMoE.load_weights` receives them.
                block.load_weights(
                    [
                        ("gate.weight", w["gate_kernel"].t()),
                        ("router_bias", w["router_bias"]),
                        *experts,
                        (
                            "experts.routed_experts.expert_output_norm_scale",
                            w["expert_output_norm.scale"],
                        ),
                        ("shared_up_proj.weight", w["shared_up_proj"].t()),
                        ("shared_down_proj.weight", w["shared_down_proj"].t()),
                        (
                            "shared_expert_output_norm.scale",
                            w["shared_expert_output_norm.scale"],
                        ),
                    ]
                )
                for layer in block.modules():
                    method = getattr(layer, "quant_method", None)
                    if method is not None:
                        method.process_weights_after_loading(layer)
            yield config, block, w, cfg
    finally:
        reset_workspace_manager()
        cleanup_dist_env_and_memory()


@pytest.mark.parametrize(
    "moe_backend,quant",
    [
        ("auto", None),
        ("triton", None),
        ("auto", "mxfp4"),
        ("auto", "mxfp8"),
        ("triton", "mxfp4"),
        ("triton", "mxfp8"),
    ],
)
@pytest.mark.parametrize("num_experts,inter", [(256, 512), (64, 1024)])
@pytest.mark.parametrize("tokens", [1, 200])
def test_moe_block_matches_torch(
    tmp_path, moe_backend, quant, num_experts, inter, tokens
):
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.experts.xpu_moe import (
        XPUExperts,
        XPUExpertsMxFp4,
        XPUExpertsMxFp8,
    )
    from vllm.models.ergo.xpu.mx import ErgoXpuMxExperts, uses_triton_mx_experts

    gen = torch.Generator().manual_seed(num_experts * 1000 + tokens)
    with _ergo_moe(tmp_path, moe_backend, quant, num_experts, inter, gen) as (
        config,
        block,
        w,
        cfg,
    ):
        block.process_weights_after_loading()
        kernel = block.experts.routed_experts.quant_method.moe_kernel
        assert kernel is not None
        expected = {
            None: XPUExperts if moe_backend == "auto" else TritonExperts,
            "mxfp4": XPUExpertsMxFp4,
            "mxfp8": XPUExpertsMxFp8,
        }[quant]
        if quant and uses_triton_mx_experts(moe_backend):
            expected = ErgoXpuMxExperts
        assert isinstance(kernel.fused_experts, expected)
        assert kernel.fused_experts.post_gemm2_hook is not None
        x = _check_block(config, block, w, cfg, quant, tokens, num_experts, gen)
        if isinstance(kernel.fused_experts, XPUExperts):
            _check_hook_rows(block, kernel.fused_experts, x.to(DEVICE), config)


def _check_block(config, block, w, cfg, quant, tokens, num_experts, gen):
    """Runs `block` on `tokens` routed tokens and checks its routed and shared
    outputs against `ref_moe`; returns the input."""
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quant_dequant,
    )

    ids = _route(tokens, num_experts, gen)
    x = _inputs(w["gate_kernel"], ids, gen)
    with set_forward_context(None, config), torch.inference_mode():
        routed, shared = block(x.to(DEVICE))
    # The shared expert and the router see `x`; MX experts see its MXFP8
    # values.
    x8 = mxfp8_e4m3_quant_dequant(x.to(DEVICE)).cpu() if quant else x
    f = "layers.1.feed_forward."
    ref_routed, ref_shared, ref_ids = ref_moe(
        x.float(), {f + k: v for k, v in w.items()}, f, cfg, expert_x=x8.float()
    )
    assert (ref_ids.sort(-1).values == ids.sort(-1).values).all()
    for name, out, ref in (
        ("routed", routed, ref_routed),
        ("shared", shared, ref_shared),
    ):
        err = (out.float().cpu() - ref).norm() / ref.norm()
        # bf16 roundings (activations, routes, output) in fp32
        # accumulation: a few 2^-9 relative.
        assert err < 1e-2, f"{name} rel-L2 {err:.2e}"
    return x


@pytest.mark.parametrize("moe_backend", ["auto", "triton"])
@pytest.mark.parametrize("quant", ["mxfp4", "mxfp8"])
def test_moe_block_mx_scales_per_group_and_expert(tmp_path, moe_backend, quant):
    """MX block scales that differ between the K groups of a row and between
    experts (`2^-3` to `2^3`). The per-route RMSNorm cancels any scale error
    that is uniform over an expert's rows (the kernel test `test_mx_moe_w16`
    covers those); a scale read from the wrong group, row or expert, or decoded
    wrongly for some codes, changes the normalized routes and fails here."""
    gen = torch.Generator().manual_seed(7)
    with _ergo_moe(tmp_path, moe_backend, quant, 64, 1024, gen, spread=True) as (
        config,
        block,
        w,
        cfg,
    ):
        block.process_weights_after_loading()
        _check_block(config, block, w, cfg, quant, 200, 64, gen)


@pytest.mark.parametrize("quant", ["mxfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [1, 200])
def test_triton_mx_hook_gets_original_topk_ids(tmp_path, quant, tokens):
    """`ErgoXpuMxExperts` hands the per-route norm the router's own expert
    ids, which index the norm scales: renumbered ids (as the OCP MX
    emulation experts make for small batches) would pick other experts'
    scales."""
    from vllm.forward_context import set_forward_context

    gen = torch.Generator().manual_seed(tokens)
    with _ergo_moe(tmp_path, "triton", quant, 256, 512, gen) as (config, block, w, _):
        block.process_weights_after_loading()
        fused = block.experts.routed_experts.quant_method.moe_kernel.fused_experts
        seen = []
        ergo_hook = fused.post_gemm2_hook

        def spy(unfinalized, output):
            seen.append(unfinalized.topk_ids.clone())
            ergo_hook(unfinalized, output)

        ids = _route(tokens, 256, gen)
        x = _inputs(w["gate_kernel"], ids, gen)
        fused.post_gemm2_hook = spy
        try:
            with set_forward_context(None, config), torch.inference_mode():
                block(x.to(DEVICE))
        finally:
            fused.post_gemm2_hook = ergo_hook
    assert len(seen) == 1
    torch.testing.assert_close(
        seen[0].cpu().long().sort(-1).values, ids.sort(-1).values, rtol=0, atol=0
    )


def _auto_runs_xpu_mx_experts() -> bool:
    if not current_platform.is_xpu():
        return False
    from vllm.models.ergo.xpu.mx import uses_triton_mx_experts

    return not uses_triton_mx_experts("auto")


_XPU_MX_ONLY = pytest.mark.skipif(
    not _auto_runs_xpu_mx_experts(),
    reason="MX experts run on the Ergo Triton kernel on this GPU",
)


def _kernel_has_env(name: str) -> bool:
    if not current_platform.is_xpu():
        return False
    from vllm_xpu_kernels import fused_moe_interface

    return name in vars(fused_moe_interface).values()


@pytest.mark.parametrize(
    "env,value,quant",
    [
        ("VLLM_XPU_FUSED_MOE_USE_REF", "1", None),
        pytest.param(
            "VLLM_XPU_FUSED_MOE_NATIVE_MXFP8", "0", "mxfp8", marks=_XPU_MX_ONLY
        ),
        pytest.param("FORCE_XE3P_KERNEL", "1", "mxfp4", marks=_XPU_MX_ONLY),
        pytest.param("FORCE_XE3P_KERNEL", "1", "mxfp8", marks=_XPU_MX_ONLY),
        pytest.param(
            "VLLM_XPU_FUSED_MOE_USE_MXFP4_FP8",
            "1",
            "mxfp4",
            marks=[
                _XPU_MX_ONLY,
                pytest.mark.skipif(
                    not _kernel_has_env("VLLM_XPU_FUSED_MOE_USE_MXFP4_FP8"),
                    reason="vllm-xpu-kernels selects W4A8 by activation dtype",
                ),
            ],
        ),
    ],
)
def test_moe_block_rejects_kernel_paths_without_hooks(
    tmp_path, monkeypatch, env, value, quant
):
    """The vllm-xpu-kernels reference path and its quantized-activation
    recipes do not run Ergo's hook; loading fails instead of the first
    forward."""
    monkeypatch.setenv(env, value)
    gen = torch.Generator().manual_seed(0)
    with (
        _ergo_moe(tmp_path, "auto", quant, 64, 512, gen) as (_, block, _, _),
        pytest.raises(NotImplementedError, match="^Ergo"),
    ):
        block.process_weights_after_loading()


def _check_hook_rows(block, fused, x, config):
    """The `XPUExperts` hook contract on its own: the unweighted GEMM2 rows and
    the row map it hands to `post_gemm2_hook` reduce, with the routing weights,
    to the kernel's own weighted gather without a hook."""
    from vllm.forward_context import set_forward_context

    calls = []

    def reduce_routes(unfinalized, output):
        calls.append(1)
        idx = unfinalized.expanded_idx_to_permuted_idx.long()
        rows = unfinalized.gemm2_permuted[idx.clamp(min=0)].float()
        weights = unfinalized.expert_weights.float() * (idx >= 0)
        output.copy_((rows * weights.unsqueeze(-1)).sum(dim=1))

    # `post_gemm2_hook` is the public contract under test: swap in a plain
    # weighted sum, then compare with the kernel's own gather (no hook).
    ergo_hook = fused.post_gemm2_hook
    try:
        with set_forward_context(None, config), torch.inference_mode():
            logits, _ = block.gate(x)
            fused.post_gemm2_hook = reduce_routes
            hooked = block.experts(hidden_states=x, router_logits=logits)
            fused.post_gemm2_hook = None
            stock = block.experts(hidden_states=x, router_logits=logits)
    finally:
        fused.post_gemm2_hook = ergo_hook
    assert calls, "post_gemm2_hook was not called"
    # Both sum the same bf16 rows; they differ only in the order and precision
    # of the weighted sum, i.e. by bf16 output rounding.
    ulp = torch.finfo(torch.bfloat16).eps * stock.abs().max().item()
    torch.testing.assert_close(hooked, stock, atol=2 * ulp, rtol=0)
