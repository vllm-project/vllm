# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Transformers modeling backend mixin for Mixture of Experts (MoE) models."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedConfig

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config.utils import getattr_iter
from vllm.distributed import get_dp_group, get_ep_group
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    MoERunner,
    RoutedExperts,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.utils import (
    resolve_layer_fused_shared_expert,
)
from vllm.model_executor.models.interfaces import MixtureOfExperts
from vllm.model_executor.models.transformers.fuser import get_fuser
from vllm.model_executor.models.transformers.fusers.glu import (
    GLUFuser,
    get_act_names,
    get_situ_betas,
)
from vllm.model_executor.models.transformers.fusers.moe import MoEBlockFuser
from vllm.model_executor.models.utils import (
    WeightsMapper,
    WeightsTransformFn,
    extract_layer_index,
    get_fused_shared_expert_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.transformers_utils.config import CONFIG_FIELD_ALIASES
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, direct_register_custom_op

from .base import Base
from .utils import log_replacement, maybe_per_layer

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


@dataclass(slots=True)
class TransformersMoEState:
    topk_ids: torch.Tensor | None = None
    is_sequence_parallel: bool = False


# --8<-- [start:transformers_fused_moe]
@PluggableLayer.register("transformers_fused_moe")
class TransformersMoERunner(MoERunner):
    """Custom MoERunner for the Transformers modeling backend."""

    # --8<-- [end:transformers_fused_moe]
    def __init__(self, *args, moe_state: TransformersMoEState, **kwargs):
        super().__init__(*args, **kwargs)
        self._moe_state = moe_state
        self._moe_state.is_sequence_parallel = self.moe_config.is_sequence_parallel

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """In Transformers `experts.forward` will have this signature, which is why
        it deliberately does not match `MoERunner.forward`.

        We discard any extra kwargs because we cannot use them here."""
        # Note: we need to forward through a custom op so the topk_ids
        # can be transferred without interfering with cudagraphs.
        return torch.ops.vllm.transformers_moe_forward(
            hidden_states,
            topk_ids.to(torch.int32),
            topk_weights.to(torch.float32),
            self.layer_name,
        )

    def _forward_super(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        return super().forward(hidden_states, topk_weights)


def _transformers_moe_forward(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    """Store the `topk_ids` in the layer and call the actual forward."""
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self._moe_state.topk_ids = topk_ids
    return self._forward_super(hidden_states, topk_weights)


def _transformers_moe_forward_fake(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="transformers_moe_forward",
    op_func=_transformers_moe_forward,
    mutates_args=["hidden_states"],
    fake_impl=_transformers_moe_forward_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def _hf_topk_router_precomputed(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    moe_state: TransformersMoEState,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(topk_weights, topk_ids)` the HF block forward already computed:
    weights arrive as `gating_output`, ids via `moe_state`."""
    topk_weights = gating_output
    topk_ids = moe_state.topk_ids
    assert topk_ids is not None
    # Handle all gather in expert parallel
    if topk_ids.size(0) != hidden_states.size(0):
        dp_metadata = get_forward_context().dp_metadata
        assert dp_metadata is not None
        sizes = dp_metadata.get_chunk_sizes_across_dp_rank()
        assert sizes is not None
        is_sp = moe_state.is_sequence_parallel
        group = get_ep_group() if is_sp else get_dp_group()
        assert sizes[group.rank_in_group] == topk_ids.shape[0]
        (topk_ids,) = group.all_gatherv([topk_ids], 0, sizes)
    return topk_weights, topk_ids


def _hf_topk_router(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    gate: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route with a Transformers gate returning `(_, topk_weights, topk_ids)`."""
    _, topk_weights, topk_ids = gate(hidden_states)
    return topk_weights, topk_ids


def _fusable_shared_expert(
    shared: nn.Module, intermediate_size: int, num_shared_experts: int
) -> bool:
    """Can `shared` run as `num_shared_experts` extra routed experts?

    It must be a bias-free SiLU GLU as wide as that many routed experts, with the
    projection names the routed experts' checkpoint mapping loads."""
    glu = get_fuser(shared, GLUFuser)
    if glu is None or glu.down_name is None:
        return False
    names = (glu.gate_name, glu.up_name, glu.down_name)
    if names != ("gate_proj", "up_proj", "down_proj"):
        return False
    act = shared.get_submodule(glu.act_name)
    if not (isinstance(act, nn.SiLU) or type(act).__name__ == "SiLUActivation"):
        return False
    gate, up, down = (shared.get_submodule(name) for name in names)
    if any(getattr(linear, "bias", None) is not None for linear in (gate, up, down)):
        return False
    return gate.weight.shape[0] == intermediate_size * num_shared_experts


def moe_hidden_size(experts: nn.Module, is_transposed: bool, default: int) -> int:
    """Hidden size of Transformers `experts`, read from their stacked `down_proj`
    in the layout the loader uses, or from a naive expert's: latent MoEs (e.g.
    Nemotron-H) run their experts narrower than the model. `default` for experts
    without one."""
    if isinstance(experts, nn.ModuleList):
        down_proj = getattr_iter(experts[0], ("down_proj", "w2"), None)
        return getattr(down_proj, "out_features", default)
    if (down_proj := getattr(experts, "down_proj", None)) is None:
        return default
    return down_proj.shape[2 if is_transposed else 1]


def experts_moe_kwargs(experts: nn.Module, config: PreTrainedConfig) -> dict[str, Any]:
    """`FusedMoE` kwargs read from Transformers `experts`: the activation of their
    `act_fn`, on the gate if they have one (plus the checkpoint names of a lone
    `up_proj` if not), or a softcapped SwiGLU. The clamp and SwiGLU-OAI
    parameters of an overridden `_apply_gate` are read as Transformers' own
    `FP8Experts._apply_gate` reads them."""
    from transformers.integrations.moe import _default_apply_gate

    if not getattr(experts, "is_concatenated", True):
        return dict(activation="swigluoai")  # gpt-oss interleaves gate and up
    if isinstance(experts, nn.ModuleList):
        # Naive experts: the activation of a GLU, else SiLU
        expert, has_gate = experts[0], True
        glu = get_fuser(expert, GLUFuser)
        act_fn = expert.get_submodule(glu.act_name) if glu else F.silu
    else:
        expert, has_gate = experts, getattr(experts, "has_gate", True)
        act_fn = getattr(experts, "act_fn", F.silu)
    if (betas := get_situ_betas(act_fn)) is not None:
        beta, linear_beta = betas
        return dict(
            activation="situ",
            activation_situ_beta=beta,
            activation_situ_linear_beta=linear_beta,
        )
    limit, after_act = None, False
    if getattr(type(experts), "_apply_gate", None) not in (None, _default_apply_gate):
        config = getattr(experts, "config", config)
        limit = getattr_iter(
            experts, ("limit", "swiglu_limit"), getattr(config, "swiglu_limit", None)
        )
        alpha = getattr_iter(
            experts, ("swiglu_alpha", "alpha"), getattr(config, "swiglu_alpha", None)
        )
        if alpha is not None:
            return dict(
                activation="swigluoai_uninterleave",
                swiglu_limit=limit,
                swiglu_alpha=alpha,
                swiglu_beta=1.0,
            )
        after_act = getattr(config, "limit_after_act", False)
        if limit is None and not hasattr(experts, "act_fn"):
            raise ValueError(
                "The Transformers backend can't read the activation of "
                f"{type(experts).__name__}._apply_gate"
            )
    name = get_act_names(act_fn)[0]
    try:
        # "swish" is `nn.SiLU`'s Transformers name
        activation = MoEActivation.from_str("silu" if name == "swish" else name)
    except ValueError as e:
        raise ValueError(
            f"{type(expert).__name__} runs {name!r}, which `FusedMoE` doesn't have"
        ) from e
    if not has_gate:
        return dict(
            activation=activation.without_mul().value,
            ckpt_names=("up_proj", "down_proj", None),
        )
    if limit is None:
        return dict(activation=activation.value)
    if activation is not MoEActivation.SILU:
        raise ValueError(
            f"{type(expert).__name__} clips {name!r}, but `FusedMoE` only clips SiLU"
        )
    return dict(activation="swiglustep" if after_act else "silu", swiglu_limit=limit)


class TransformersRoutedExperts(RoutedExperts):
    _is_mixtral_format: bool | None = None
    """Does the checkpoint use Mixtral style naming. `None` until weights are loaded."""

    def get_expert_mapping(
        self,
        ckpt_gate_proj_name: str | None = None,
        ckpt_down_proj_name: str | None = None,
        ckpt_up_proj_name: str | None = None,
        include_fused: bool = False,
    ) -> list[tuple[str, str, int, str]]:
        common_map = super().get_expert_mapping(
            ckpt_gate_proj_name, ckpt_down_proj_name, ckpt_up_proj_name, include_fused
        )
        gated = self.moe_config.is_act_and_mul
        mixtral_map = super().get_expert_mapping(
            "w1", "w2", "w3" if gated else None, include_fused
        )
        if not include_fused:
            # LoRA expects each expert's names once, so only return the loaded naming
            if self._is_mixtral_format is not None:
                return mixtral_map if self._is_mixtral_format else common_map
            return common_map + mixtral_map
        # Gate and up, or up alone, then down
        n = 3 if gated else 2
        common_fused, common_unfused = common_map[:n], common_map[n:]
        mixtral_fused, mixtral_unfused = mixtral_map[:n], mixtral_map[n:]
        return common_fused + mixtral_fused + common_unfused + mixtral_unfused

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        return super().load_weights(self._detect_mixtral_format(weights))

    def _detect_mixtral_format(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        for name, weight in weights:
            uses_w123 = any(f".{w}." in f".{name}" for w in ("w1", "w2", "w3"))
            self._is_mixtral_format = bool(self._is_mixtral_format) or uses_w123
            yield name, weight


class MoEMixin(MixtureOfExperts, Base):
    mlp_layers: list[nn.Module]
    """MoE blocks whose experts were replaced, for the `MixtureOfExperts` methods."""

    # Redeclared because `replace_modules` assigns it below the first read
    num_local_physical_experts: int

    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        model_type = vllm_config.model_config.hf_config.model_type
        if model_type == "axk1":
            self.check_version("5.23.0", "A.X-K1")
        elif model_type == "param2moe":
            self.check_version("5.25.0", "Param2MoE")
        elif model_type == "step3p7":
            # Its experts declare clipping after the activation from 5.25
            self.check_version("5.25.0", "Step3p7")
        # Skip MixtureOfExperts.__init__ and call the next class in MRO
        super(MixtureOfExperts, self).__init__(vllm_config=vllm_config, prefix=prefix)

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ):
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe_block in self.mlp_layers:
            moe_block.n_local_physical_experts = num_local_physical_experts
            moe_block.n_physical_experts = num_physical_experts
            moe_block.n_redundant_experts = self.num_redundant_experts
            moe_block.experts.update_expert_map()

    def _fused_shared_expert_kwargs(
        self,
        fuser: MoEBlockFuser,
        moe_block: nn.Module,
        prefix: str,
        routed_kwargs: dict[str, Any],
        fused_layers: dict[tuple[str, str], set[int]],
    ) -> dict[str, Any] | None:
        """`FusedMoE` kwargs running the block's shared expert as extra routed
        experts (ROCm AITER), if it can: the routed experts run plain SiLU.

        Records the layer index in `fused_layers` under the block's
        `(shared expert, experts)` names, relative to the layer."""
        name = fuser.shared_name
        if name is None or fuser.scoring_func is None:
            return None
        # The shared expert would run the routed experts' activation
        if routed_kwargs["activation"] != "silu" or "swiglu_limit" in routed_kwargs:
            return None
        shared = getattr(moe_block, name)
        intermediate_size = routed_kwargs["intermediate_size"]
        if not _fusable_shared_expert(
            shared, intermediate_size, self.num_shared_experts
        ):
            return None
        # Checkpoint weights are matched to layers by their only index
        parts = prefix.split(".")
        indices = [i for i, part in enumerate(parts) if part.isdigit()]
        if len(indices) != 1:
            return None
        if not resolve_layer_fused_shared_expert(self.quant_config, prefix, name):
            return None
        idx = indices[0]
        block = ".".join(parts[idx + 1 :])
        key = (maybe_prefix(block, name), maybe_prefix(block, "experts"))
        fused_layers.setdefault(key, set()).add(int(parts[idx]))
        setattr(moe_block, name, None)
        moe_block.is_fused_shared_expert_enabled = True
        return dict(
            n_shared_experts=self.num_shared_experts,
            fuse_shared_experts=True,
            shared_expert_prefix=f"{prefix}.{name}",
            shared_expert_gate=fuser.shared_expert_gate(moe_block, prefix),
        )

    def replace_modules(self):
        """Initialize the MoE layers."""
        experts_name = "experts"
        text_config = self.text_config

        # Positional arguments
        num_experts_names = CONFIG_FIELD_ALIASES["num_experts"]
        num_experts = getattr_iter(text_config, num_experts_names, None)
        top_k_names = CONFIG_FIELD_ALIASES["num_experts_per_token"]
        top_k = getattr_iter(text_config, top_k_names, None)
        assert top_k is not None
        intermediate_size_names = CONFIG_FIELD_ALIASES["moe_intermediate_size"]
        intermediate_size = getattr_iter(text_config, intermediate_size_names, None)
        assert intermediate_size is not None

        num_shared_experts_names = CONFIG_FIELD_ALIASES["num_shared_experts"]
        num_shared_experts = getattr_iter(text_config, num_shared_experts_names, 0)

        # Common kwargs
        norm_topk_prob = getattr(text_config, "norm_topk_prob", None)

        # Routed scaling factor kwargs
        routed_scaling_factor = getattr(text_config, "routed_scaling_factor", 1.0)
        # aiter applies routed_scaling_factor internally
        routed_scale_mode = (
            RoutedScaleMode.ROUTER
            if rocm_aiter_ops.is_fused_moe_enabled()
            else RoutedScaleMode.OUTPUT
        )
        routed_scaling_factor_kwargs = dict(
            routed_scaling_factor=routed_scaling_factor,
            routed_scale_mode=routed_scale_mode,
        )

        # Dtype the router computes in, if it is not the activation dtype.
        config_router_dtype = getattr(text_config, "moe_router_dtype", None)
        if config_router_dtype is not None:
            config_router_dtype = STR_DTYPE_TO_TORCH_DTYPE.get(config_router_dtype)

        # Grouped topk routing kwargs
        num_expert_group = getattr(text_config, "n_group", None)
        topk_group = getattr(text_config, "topk_group", None)
        use_grouped_topk = num_expert_group is not None and topk_group is not None
        grouped_topk_routing_kwargs = dict(
            use_grouped_topk=use_grouped_topk,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
        )

        # Expert parallel load balancing kwargs
        enable_eplb = self.parallel_config.enable_eplb
        num_redundant_experts = self.parallel_config.eplb_config.num_redundant_experts

        # MixtureOfExperts mixin settings
        ep_size = get_ep_group().world_size

        self.mlp_layers = []
        self.moe_layers = []
        self.num_expert_groups = 1 if num_expert_group is None else num_expert_group
        self.num_logical_experts = num_experts
        self.num_physical_experts = num_experts + num_redundant_experts
        self.num_local_physical_experts = self.num_physical_experts // ep_size
        self.num_routed_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.num_redundant_experts = num_redundant_experts

        # Down projections of shared experts consumed by FusedMoE
        shared_down_projs: list[tuple[nn.Module, str]] = []
        fused_shared_layers: dict[tuple[str, str], set[int]] = {}

        # Recursively fuse MoE layers
        def _recursive_replace(module: nn.Module, prefix: str):
            # Decoder layers are fused later, in `_pre_decoder_layer_replace`
            if module is self._decoder_layers:
                return
            for child_name, child_module in module.named_children():
                qual_name = maybe_prefix(prefix, child_name)
                # Naive implementations will have experts as ModuleList
                is_modulelist = isinstance(child_module, nn.ModuleList)
                # Packed implementations will have experts as 3D tensors of shapes like:
                # gate_up_proj = (num_experts, 2 * intermediate_size, hidden_size)
                # down_proj = (num_experts, hidden_size, intermediate_size)
                params = list(child_module.parameters())
                is_3d = len(params) > 0 and all(p.ndim == 3 for p in params)
                if child_name == experts_name and (is_modulelist or is_3d):
                    # Alias for readability
                    moe_block = module
                    experts = child_module
                    # Class of the fused block (parent of gate/experts/shared)
                    moe_block_cls = type(moe_block).__name__
                    experts_cls = type(experts).__name__
                    # Do the experts have biases
                    has_bias = False
                    for experts_param_name, _ in experts.named_parameters():
                        if "bias" in experts_param_name:
                            has_bias = True
                            break
                    # Whether the expert weights are stored in transposed format.
                    # Comes from Transformers `use_experts_implementation` decorator.
                    is_transposed = getattr(experts, "is_transposed", False)
                    # If the config does not specify num_shared_experts, but
                    # the model has shared experts, we assume there is one.
                    if self.num_shared_experts == 0:
                        for moe_block_param_name, _ in moe_block.named_parameters():
                            if "shared_expert" in moe_block_param_name:
                                self.num_shared_experts = 1
                                break

                    # Only pay for the layer index if something is per-layer;
                    # `extract_layer_index` raises for unnumbered module paths.
                    per_layer = (top_k, intermediate_size, norm_topk_prob)
                    layer_idx = (
                        extract_layer_index(qual_name)
                        if any(isinstance(v, list) for v in per_layer)
                        else 0
                    )
                    layer_top_k = maybe_per_layer(top_k, layer_idx)
                    layer_renormalize = maybe_per_layer(norm_topk_prob, layer_idx)
                    if layer_renormalize is None:
                        layer_renormalize = layer_top_k > 1

                    kwargs: dict[str, Any] = dict(
                        num_experts=num_experts,
                        top_k=layer_top_k,
                        hidden_size=moe_hidden_size(
                            experts, is_transposed, text_config.hidden_size
                        ),
                        intermediate_size=maybe_per_layer(intermediate_size, layer_idx),
                        renormalize=layer_renormalize,
                        quant_config=self.quant_config,
                        prefix=qual_name,
                        enable_eplb=enable_eplb,
                        num_redundant_experts=num_redundant_experts,
                        has_bias=has_bias,
                        is_fused_checkpoint_transposed=is_transposed,
                        routed_experts_cls=TransformersRoutedExperts,
                        **experts_moe_kwargs(experts, text_config),
                    )
                    fuser = MoEBlockFuser.match(
                        moe_block, experts_name, routed_scaling_factor
                    )
                    if fuser is not None:
                        # MoE block forward is fully replaced.
                        # gate/router and shared expert (if any) runs in MoERunner.
                        shared_experts = None
                        fse_kwargs = self._fused_shared_expert_kwargs(
                            fuser, moe_block, prefix, kwargs, fused_shared_layers
                        )
                        if fse_kwargs is not None:
                            kwargs |= fse_kwargs
                        else:
                            shared_experts = fuser.shared_experts(moe_block, prefix)
                        # Store shared experts for later down projection adjustment
                        if shared_experts is not None:
                            hf_shared = shared_experts.shared_experts
                            glu_fuser = get_fuser(hf_shared, GLUFuser)
                            if glu_fuser is not None:
                                down_name = glu_fuser.down_name
                                if down_name is not None:
                                    shared_down_projs.append((hf_shared, down_name))
                        if scoring_func := fuser.scoring_func:
                            # Internal routing kwargs.
                            # Prefer config, otherwise read it from fuser.
                            router_dtype = config_router_dtype or fuser.router_dtype
                            gate = fuser.gate(moe_block, prefix, router_dtype)
                            kwargs |= dict(
                                scoring_func=scoring_func,
                                renormalize=(
                                    layer_renormalize
                                    if fuser.renormalize is None
                                    else fuser.renormalize
                                ),
                                gate=gate,
                            )
                            if router_dtype is not None:
                                kwargs["router_logits_dtype"] = router_dtype
                            if use_grouped_topk:
                                kwargs |= grouped_topk_routing_kwargs
                            if routed_scaling_factor != 1.0:
                                kwargs |= routed_scaling_factor_kwargs
                            bias = getattr(gate, "e_score_correction_bias", None)
                            if bias is not None:
                                kwargs["e_score_correction_bias"] = bias
                        else:
                            # External routing kwargs
                            kwargs |= dict(
                                num_expert_group=num_expert_group,
                                topk_group=topk_group,
                                custom_routing_function=partial(
                                    _hf_topk_router,
                                    gate=getattr(moe_block, fuser.gate_name),
                                ),
                            )

                        kwargs |= dict(
                            is_sequence_parallel=(
                                self.parallel_config.use_sequence_parallel_moe
                            ),
                            shared_experts=shared_experts,
                        )
                        fuser.rewrite_forward(moe_block)
                        logger.info_once(
                            "Fused: gate + experts%s (%s) -> MoERunner (%s routing)",
                            " + shared experts" if fuser.shared_name else "",
                            moe_block_cls,
                            "external" if fuser.scoring_func is None else "internal",
                        )
                    else:
                        # MoE block forward is unmodified.
                        # gate/router and shared expert (if any) runs in Transformers.
                        # We then smuggle the topk_ids in using a custom op.
                        moe_state = TransformersMoEState()

                        kwargs |= dict(
                            num_expert_group=num_expert_group,
                            topk_group=topk_group,
                            custom_routing_function=partial(
                                _hf_topk_router_precomputed, moe_state=moe_state
                            ),
                            runner_cls=TransformersMoERunner,
                            runner_args={"moe_state": moe_state},
                        )
                        logger.info_once(
                            "Fused: experts (%s) -> MoERunner (external routing)",
                            experts_cls,
                        )
                    fused_experts = FusedMoEFactory(**kwargs)
                    moe_block.experts = fused_experts
                    log_replacement(qual_name, experts, fused_experts)
                    # Update MixtureOfExperts mixin state
                    self.mlp_layers.append(moe_block)
                    self.moe_layers.append(fused_experts)
                else:
                    _recursive_replace(child_module, prefix=qual_name)

        _recursive_replace(self.model, prefix="model")
        self._pre_decoder_layer_replace = _recursive_replace
        # Continue with the replacement of layers in Base
        super().replace_modules()
        self.num_moe_layers = len(self.moe_layers)
        # Validates and logs the per-layer shared expert fusion
        moe_classes = tuple({type(moe_block) for moe_block in self.mlp_layers})
        get_fused_shared_expert_layers(self.model, moe_classes, enable_eplb)
        transforms: list[WeightsTransformFn] = [
            partial(
                maybe_fuse_shared_experts,
                n_routed_experts=self.num_logical_experts,
                n_shared_experts=self.num_shared_experts,
                fused_shared_expert_layers=frozenset(layers),
                ckpt_prefix=shared,
                experts_prefix=experts,
            )
            for (shared, experts), layers in fused_shared_layers.items()
        ]
        self.hf_to_vllm_mapper |= WeightsMapper(weights_transforms=transforms)
        # GLUFuser likely fused shared_experts. The down projection after the GLU
        # normally immediately reduces but we want FusedMoE to handle the reduction.
        for hf_shared, down_name in shared_down_projs:
            hf_shared.get_submodule(down_name).reduce_results = False
