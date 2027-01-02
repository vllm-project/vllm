# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron Shortcut's latent MoE.

The router reads the full hidden state; the routed experts run in a smaller
latent space between `fc1_latent_proj` and `fc2_norm` + `fc2_latent_proj`;
the shared experts read the full hidden state, which in a shortcut block is
a different tensor from the routed input.
"""

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import torch
from torch import nn

import vllm.envs as envs
from vllm import ir
from vllm.config.parallel import ParallelConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.model_executor.utils import refill_derived
from vllm.models.nemotron_shortcut.nvidia.mlp import NemotronShortcutMLP
from vllm.models.nemotron_shortcut.nvidia.moe.config import NemotronShortcutMoEConfig
from vllm.models.nemotron_shortcut.nvidia.moe.experts import (
    NemotronShortcutRoutedExperts,
)
from vllm.models.nemotron_shortcut.nvidia.moe.fused_topk import (
    fused_logit_bias_topk,
    fused_topk_supported,
)
from vllm.models.nemotron_shortcut.nvidia.moe.runner import (
    NemotronShortcutMoERunner,
    StagedDispatch,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import SdsaPagesMetadata

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

logger = init_logger(__name__)


class NemotronShortcutMoEOutput(nn.Module):
    """The routed output transform: RMSNorm, then the latent up-projection."""

    def __init__(self, norm: nn.Module, projection: ReplicatedLinear) -> None:
        super().__init__()
        self.norm = norm
        self.projection = projection
        # Not the projection's weight dtype: a quantized (e.g. MXFP8)
        # projection's weight dtype is not an activation dtype.
        self.activation_dtype = torch.get_default_dtype()
        # Set by resid_quant.prepare where the projection takes a static FP8
        # input: the norm and that quant then run as one kernel (bit-identical).
        self.norm_quant_fp8 = False
        # That kernel's scale, derived from the projection's input scale after
        # every load; None keeps the separate norm and quant.
        self.fused_quant_scale: torch.Tensor | None = None

    def process_weights_after_loading(self) -> None:
        # Every load path ends here, kernel-format reloads included. The refill
        # keeps the tensor's address, so CUDA graphs read the new scale.
        if self.norm_quant_fp8:
            from vllm.models.nemotron_shortcut.nvidia import resid_quant

            scale = resid_quant.fc2_c_scale(self.projection, self.fused_quant_scale)
            refill_derived(self, "fused_quant_scale", scale)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The runner reduces the FP32 latent partials before this nonlinear
        # transform; round them once, here.
        hidden_states = hidden_states.to(self.activation_dtype)
        if self.norm_quant_fp8 and not torch.compiler.is_compiling():
            from vllm.models.nemotron_shortcut.nvidia import resid_quant

            scale = self.fused_quant_scale
            if scale is not None and resid_quant.fc2_q8_input_ok(
                self.norm, hidden_states
            ):
                return resid_quant.fc2_norm_quant_project(
                    self.norm, self.projection, scale, hidden_states
                )
        # Inside the opaque staged-MoE op inductor can't fuse the native norm.
        with ir.ops.rms_norm.set_priority(["vllm_c", "native"]):
            hidden_states = self.norm(hidden_states)
        return self.projection(hidden_states)[0]


class NemotronShortcutMoE(nn.Module):
    """Latent MoE with shared experts, run in caller-placed stages.

    `begin_staged` routes and dispatches, `run_staged_experts` runs the routed
    experts once the caller's `current_path_output` exists, and
    `finish_staged` adds the shared experts' output. `forward` runs the three
    in a row. A caller that runs a mixer between the first two calls
    `receive_staged` before the mixer's attention or GDP op.
    """

    def __init__(
        self,
        config: "PreTrainedConfig",
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.routed_scaling_factor = config.routed_scaling_factor
        self.draft_prefill: tuple[str, torch.Tensor] | None = None
        self.top_k = config.num_experts_per_tok
        # route_logit_space as one kernel (bitwise equal); the batch-invariant
        # mode's sorted ids keep the torch ops.
        self.fused_topk = not envs.VLLM_BATCH_INVARIANT and fused_topk_supported(
            self.top_k, config.n_routed_experts
        )
        self.n_routed_experts = config.n_routed_experts
        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        self.fc1_latent_proj = ReplicatedLinear(
            config.hidden_size,
            config.moe_latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1_latent_proj",
        )
        self.fc2_norm = (
            RMSNorm(config.moe_latent_size, eps=config.rms_norm_eps)
            if config.moe_use_norm_before_up_proj
            else nn.Identity()
        )
        self.fc2_latent_proj = ReplicatedLinear(
            config.moe_latent_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2_latent_proj",
        )
        self.shared_experts = (
            NemotronShortcutMLP(
                config,
                config.hidden_size,
                config.moe_shared_expert_intermediate_size,
                quant_config=quant_config,
                # The runner reduces it with the routed output.
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )
            if config.moe_shared_expert_intermediate_size is not None
            else None
        )
        runner = FusedMoEFactory(
            num_experts=config.n_routed_experts,
            top_k=self.top_k,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            renormalize=self.top_k > 1,
            activation="relu2_no_mul",
            # Logit-space selection replaces the fused sigmoid top-k router
            # and applies the bias and routed_scaling_factor itself.
            custom_routing_function=(
                self.route_logit_space
                if getattr(config, "moe_router_bias_space", "score") == "logit"
                else None
            ),
            scoring_func="sigmoid",
            e_score_correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_input_transform=self.fc1_latent_proj,
            routed_output_transform=NemotronShortcutMoEOutput(
                self.fc2_norm, self.fc2_latent_proj
            ),
            router_logits_dtype=torch.float32,
            ckpt_names=("up_proj", "down_proj", None),
            moe_config_cls=NemotronShortcutMoEConfig,
            routed_experts_cls=NemotronShortcutRoutedExperts,
            routed_experts_args={
                "activation_clamp_value": config.activation_clamp_value
            },
            runner_cls=NemotronShortcutMoERunner,
        )
        assert isinstance(runner, NemotronShortcutMoERunner)
        self.experts = runner

    def route_logit_space(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select `topk(logits + bias)`; weight by the unbiased sigmoid scores.
        CUDA graph and DP padding rows get expert id -1 and weight 0, as the
        other routers give them (`VLLM_MOE_SKIP_PADDING`)."""
        num_tokens = gating_output.shape[0]
        pad = get_moe_padding_mask(num_tokens)
        if (
            self.draft_prefill is not None
            and envs.VLLM_MOE_SKIP_PADDING
            and self.runner.overlaps_transport
            and not self.runner.do_naive_dispatch_combine
        ):
            name, rows = self.draft_prefill
            metadata = get_forward_context().attn_metadata
            layer = metadata.get(name) if isinstance(metadata, dict) else None
            # Draft decode has one query token per request, even with graph padding.
            if (
                isinstance(layer, SdsaPagesMetadata)
                and layer.max_query_len > 1
                and num_tokens > rows.numel()
            ):
                unread = rows.new_ones((num_tokens,), dtype=torch.bool)
                unread.index_fill_(0, rows, False)
                pad = unread if pad is None else pad | unread
        if pad is not None:
            logger.info_once(
                "Nemotron Shortcut MoE: CUDA graph and DP padding rows are routed "
                "to no expert"
            )
        if self.fused_topk:
            logger.info_once("Nemotron Shortcut MoE: fused logit-space router top-k")
            # The ops below in one kernel: the same ids in the same order
            # (torch.topk(sorted=False)'s), bitwise equal weights, int32 ids
            # (the router's cast of them is then a no-op).
            return fused_logit_bias_topk(
                gating_output.float(),
                self.gate.e_score_correction_bias,
                topk,
                renormalize=renormalize,
                routed_scaling_factor=self.routed_scaling_factor,
                is_padding=pad,
            )
        logits = gating_output.float()
        topk_ids = torch.topk(
            logits + self.gate.e_score_correction_bias,
            k=topk,
            dim=-1,
            sorted=envs.VLLM_BATCH_INVARIANT,
        )[1]
        topk_weights = logits.gather(1, topk_ids).sigmoid()
        if renormalize:
            topk_weights = topk_weights / (
                topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            )
        topk_weights = topk_weights * self.routed_scaling_factor
        if pad is not None:
            topk_weights = topk_weights.masked_fill(pad.unsqueeze(1), 0.0)
            topk_ids = topk_ids.masked_fill(pad.unsqueeze(1), -1)
        return topk_weights, topk_ids

    @property
    def runner(self) -> NemotronShortcutMoERunner:
        # LoRA wraps the runner in a layer that only forwards `forward`.
        return getattr(self.experts, "base_layer", self.experts)

    def begin_staged(
        self,
        routed_hidden_states: torch.Tensor,
        fc1_input_fp8: torch.Tensor | None = None,
    ) -> StagedDispatch:
        """`fc1_input_fp8`: the routed input already quantized for the latent
        fc1's static FP8 input (resid_quant.py), else the fc1 quantizes it."""
        logits, _ = self.gate(routed_hidden_states)
        return self.runner.begin_staged(routed_hidden_states, logits, fc1_input_fp8)

    def receive_staged(
        self, dispatch: StagedDispatch, projections: Sequence[torch.Tensor]
    ) -> StagedDispatch:
        return self.runner.receive_staged(dispatch, projections)

    def run_staged_experts(
        self, dispatch: StagedDispatch, current_path_output: torch.Tensor
    ) -> torch.Tensor:
        return self.runner.run_staged_experts(dispatch, current_path_output)

    def finish_staged(
        self,
        combine: torch.Tensor,
        shared_hidden_states: torch.Tensor,
        output_template: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`output_template` gives the output's shape and dtype when the shared
        input is a pre-quantized activation (resid_quant.py)."""
        shared = (
            self.shared_experts(shared_hidden_states)
            if self.shared_experts is not None
            else None
        )
        if output_template is None:
            output_template = shared_hidden_states
        return self.runner.finish_staged(combine, output_template, shared)

    def finish_staged_split(
        self,
        combine: torch.Tensor,
        shared_hidden_states: torch.Tensor,
        output_template: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`finish_staged` without the final shared + routed add (resid_quant.py
        folds it into the next boundary kernel): returns (shared output, routed
        output), whose bf16 sum is the MoE output."""
        assert self.shared_experts is not None
        shared = self.shared_experts(shared_hidden_states)
        return self.runner.finish_staged_split(combine, output_template, shared)

    def forward(
        self,
        routed_hidden_states: torch.Tensor,
        shared_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        dispatch = self.begin_staged(routed_hidden_states)
        combine = self.run_staged_experts(dispatch, shared_hidden_states)
        return self.finish_staged(combine, shared_hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        experts = self.runner.routed_experts
        # Checkpoints store each projection fused over the experts:
        # "experts.{up,down}_proj" plus, when quantized, its scales.
        fused_names = {
            f"experts.{projection}{suffix}": (parameter + target, shard)
            for projection, parameter, shard in (
                ("up_proj", "w13", "w1"),
                ("down_proj", "w2", "w2"),
            )
            for suffix, target in (
                ("", "_weight"),
                ("_scale", "_weight_scale"),
                ("_scale_2", "_weight_scale_2"),
                ("_input_scale", "_input_scale"),
            )
        }
        loaded = set()
        other = []
        for name, weight in weights:
            if name not in fused_names:
                other.append((name, weight))
                continue
            param_name, shard_id = fused_names[name]
            param = getattr(experts, param_name)
            for expert_id, expert_weight in enumerate(weight):
                param.weight_loader(
                    param,
                    expert_weight,
                    param_name,
                    shard_id,
                    expert_id,
                    return_success=False,
                )
            loaded.add(f"experts.routed_experts.{param_name}")
        return loaded | AutoWeightsLoader(self).load_weights(other)
