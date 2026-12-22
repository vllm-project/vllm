# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Setup shared by the qwen4_mega_moe layer tests: one DEP rank's config, a
random ModelOpt NVFP4 checkpoint loaded through the layer's weight loader, and
the single-GPU FlashInfer CuTeDSL MoE as the stock reference."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import NamedTuple

import torch

from tests.distributed.eplb_utils import set_env_vars_and_device
from vllm import _custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.kernel import QWEN4_MEGA_MOE, bind_passthrough_all2all_backend
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    get_ep_group,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory, MoERunner
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
    nvfp4_swizzled_scale_to_cutedsl_mma_view,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    activation_to_flashinfer_int,
)
from vllm.model_executor.model_loader.reload import record_metadata_for_reloading
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.adapter import Qwen4MegaMoELayer
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.experts import (
    Qwen4MegaMoEExpertsMonolithic,
)
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.runtime import prepare_weights_
from vllm.utils.flashinfer import flashinfer_cute_dsl_fused_moe_nvfp4
from vllm.v1.worker.workspace import init_workspace_manager

HIDDEN, INTER, NUM_EXPERTS, TOP_K = 2560, 640, 512, 10


@contextmanager
def dep_rank(
    env: dict[str, str], port: int | None, capacity: int
) -> Generator[VllmConfig, None, None]:
    """One rank of a DEP deployment with `--moe-backend qwen4_mega_moe` and up
    to `capacity` tokens per rank; yields the VllmConfig. `env` / `port`
    complete the torch.distributed environment (empty under torchrun)."""
    if port is not None:
        env = {**env, "MASTER_PORT": str(port)}
    set_env_vars_and_device(env)
    vllm_config = VllmConfig()
    vllm_config.parallel_config.data_parallel_size = torch.distributed.get_world_size()
    vllm_config.parallel_config.enable_expert_parallel = True
    vllm_config.kernel_config.moe_backend = QWEN4_MEGA_MOE
    vllm_config.scheduler_config.max_num_batched_tokens = capacity
    bind_passthrough_all2all_backend(QWEN4_MEGA_MOE, vllm_config.parallel_config)
    with set_current_vllm_config(vllm_config):
        ensure_model_parallel_initialized(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )
        vllm_config.parallel_config.data_parallel_rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        init_workspace_manager(device)
        yield vllm_config


def quantize_nvfp4(weight: torch.Tensor):
    """ModelOpt NVFP4: E2M1 codes, linear E4M3 block scales, `weight_scale_2`."""
    global_scale = (448.0 * 6.0 / weight.abs().max().float()).reshape(1)
    codes, block_scales = ops.scaled_fp4_quant(
        weight, global_scale, is_sf_swizzled_layout=False
    )
    return codes, block_scales, (1.0 / global_scale).reshape(())


class NvFp4Expert(NamedTuple):
    """One expert of the checkpoint; w13 holds [gate (w1); up (w3)]."""

    w13: torch.Tensor
    w13_scale: torch.Tensor
    w13_scale_2: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    w2_scale_2: torch.Tensor


class RandomExperts:
    """A random ModelOpt NVFP4 checkpoint of a layer's 512 experts, the same on
    every rank: expert `e` is drawn from seed `seed + e` on first use.

    The input scales differ per expert, so the ranks agree on the activation
    quantization only if each one reduces over the scales of all experts.
    """

    def __init__(self, seed: int, device: torch.device):
        self.seed = seed
        self.device = device
        ramp = 2.0 - torch.arange(NUM_EXPERTS, device=device) / NUM_EXPERTS
        self.w13_input_scale, self.w2_input_scale = 1e-3 * ramp, 1e-2 * ramp
        self._experts: dict[int, NvFp4Expert] = {}

    def __getitem__(self, expert: int) -> NvFp4Expert:
        if expert not in self._experts:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(self.seed + expert)
            device = self.device
            w13 = 0.05 * torch.randn(
                2 * INTER, HIDDEN, generator=generator, device=device
            )
            w2 = 0.05 * torch.randn(HIDDEN, INTER, generator=generator, device=device)
            self._experts[expert] = NvFp4Expert(
                *quantize_nvfp4(w13.bfloat16()), *quantize_nvfp4(w2.bfloat16())
            )
        return self._experts[expert]


def load_experts(layer: MoERunner, experts: RandomExperts) -> None:
    """Load the checkpoint like the model loader does: through the weight
    loaders, one expert and shard at a time, the weights of local experts only
    (a weight reload wraps the parameters' loaders)."""
    routed = layer.routed_experts
    ep_rank = routed.moe_config.moe_parallel_config.ep_rank
    local_experts = routed.moe_config.num_local_experts
    for index in range(NUM_EXPERTS):

        def load(name: str, weight: torch.Tensor, shard: str, index=index) -> None:
            param = getattr(routed, name)
            param.weight_loader(param, weight, name, shard, index, False)

        for shard in ("w1", "w3"):
            load("w13_input_scale", experts.w13_input_scale[index], shard)
        load("w2_input_scale", experts.w2_input_scale[index], "w2")
        if index // local_experts != ep_rank:
            continue
        expert = experts[index]
        for shard, rows in (("w1", slice(0, INTER)), ("w3", slice(INTER, None))):
            load("w13_weight", expert.w13[rows], shard)
            load("w13_weight_scale", expert.w13_scale[rows], shard)
            load("w13_weight_scale_2", expert.w13_scale_2, shard)
        load("w2_weight", expert.w2, "w2")
        load("w2_weight_scale", expert.w2_scale, "w2")
        load("w2_weight_scale_2", expert.w2_scale_2, "w2")


def new_layer(index: int, device: torch.device) -> MoERunner:
    """MoE layer `index` of a ModelOpt NVFP4 model, before loading."""
    with torch.device(device):
        layer = FusedMoEFactory(
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            params_dtype=torch.bfloat16,
            renormalize=True,
            quant_config=ModelOptNvFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                kv_cache_quant_algo=None,
                exclude_modules=[],
            ),
            prefix=f"model.layers.{index}.mlp.experts",
        )
        record_metadata_for_reloading(layer)
    return layer


def make_layer(index: int, device: torch.device, experts: RandomExperts) -> MoERunner:
    """MoE layer `index` of a ModelOpt NVFP4 model, loaded from `experts`."""
    layer = new_layer(index, device)
    load_experts(layer, experts)
    layer.routed_experts.quant_method.process_weights_after_loading(
        layer.routed_experts
    )
    return layer


def mega_moe_of(layer: MoERunner) -> Qwen4MegaMoELayer:
    """The megakernel of a layer, which routes from the router logits (`route`)
    and also runs on given top-k ids and weights."""
    moe_kernel = layer.routed_experts.quant_method.moe_kernel
    assert moe_kernel is not None
    experts = moe_kernel.fused_experts
    assert isinstance(experts, Qwen4MegaMoEExpertsMonolithic)
    assert experts.mega_moe is not None
    return experts.mega_moe


def _gather_experts(tensor: torch.Tensor) -> torch.Tensor:
    raw = tensor.view(torch.uint8) if tensor.element_size() == 1 else tensor
    ep_group = get_ep_group()
    gathered = raw.new_empty((ep_group.world_size * raw.shape[0], *raw.shape[1:]))
    torch.distributed.all_gather_into_tensor(
        gathered, raw.contiguous(), group=ep_group.device_group
    )
    return gathered.view(tensor.dtype)


def make_flashinfer_reference(layer: MoERunner):
    """The single-GPU FlashInfer CuTeDSL MoE over all 512 kernel-format experts
    (collective: gathers the experts of every rank)."""
    experts = layer.routed_experts
    quant_config = experts.quant_method.moe_quant_config
    assert quant_config is not None
    assert quant_config.a1_gscale is not None and quant_config.a2_gscale is not None
    w13 = _gather_experts(experts.w13_weight)
    w13_sf = nvfp4_swizzled_scale_to_cutedsl_mma_view(
        _gather_experts(experts.w13_weight_scale)
    )
    w2 = _gather_experts(experts.w2_weight)
    prepare_weights_(w13, w2, inverse=True)
    w2_sf = nvfp4_swizzled_scale_to_cutedsl_mma_view(
        _gather_experts(experts.w2_weight_scale)
    )
    fc1_alpha = _gather_experts(quant_config.g1_alphas)
    fc2_alpha = _gather_experts(quant_config.g2_alphas)
    a1_gscale = quant_config.a1_gscale[:1]
    a2_gscale = quant_config.a2_gscale[:1]

    def reference(hidden_states, topk_ids, topk_weights):
        x, x_sf = ops.scaled_fp4_quant(
            hidden_states, a1_gscale, is_sf_swizzled_layout=False
        )
        output = torch.empty_like(hidden_states)
        flashinfer_cute_dsl_fused_moe_nvfp4(
            x=x,
            x_sf=x_sf.unsqueeze(-1),
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights,
            w1_weight=w13,
            w1_weight_sf=w13_sf,
            w1_alpha=fc1_alpha,
            fc2_input_scale=a2_gscale,
            w2_weight=w2,
            w2_weight_sf=w2_sf,
            w2_alpha=fc2_alpha,
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            num_local_experts=NUM_EXPERTS,
            local_expert_offset=0,
            output_dtype=torch.bfloat16,
            moe_output=output,
            activation_type=activation_to_flashinfer_int(MoEActivation.SILU),
        )
        return output

    return reference


def route(hidden_states: torch.Tensor, router_logits: torch.Tensor):
    """The layer's routing: (int32 top-k ids, fp32 renormalized weights)."""
    topk_weights, topk_ids, _ = fused_topk(
        hidden_states, router_logits, TOP_K, renormalize=True
    )
    return topk_ids.to(torch.int32).contiguous(), topk_weights.float().contiguous()


def logits_routing_to(topk_ids: torch.Tensor, seed: int) -> torch.Tensor:
    """bf16 router logits whose top-k are `topk_ids` (distinct per row): bf16-exact
    random values in [0, 8) for them (ties included), -8 for the other experts."""
    generator = torch.Generator(device=topk_ids.device).manual_seed(seed)
    values = torch.randint(
        0, 64, topk_ids.shape, generator=generator, device=topk_ids.device
    )
    logits = torch.full((topk_ids.shape[0], NUM_EXPERTS), -8.0, device=topk_ids.device)
    return logits.scatter_(1, topk_ids.long(), values / 8.0).bfloat16()
