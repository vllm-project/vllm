# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The vLLM team.
# Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
#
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
"""Gemma 4 model implementation for vLLM."""

import math
from collections.abc import Iterable
from dataclasses import replace
from itertools import islice
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

import vllm.envs as envs
from vllm._custom_ops import scaled_fp4_quant
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.config.utils import getattr_iter
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import get_act_and_mul_fn
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    _encode_layer_name,
    unified_kv_cache_update,
)
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    MoERunner,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.fusion.gelu_nvfp4_gemm_cute_dsl import (
    is_fused_gate_up_gelu_nvfp4_supported,
)
from vllm.model_executor.layers.fusion.gemma4_post_attn_nvfp4_fusion import (
    is_gemma4_post_attn_pre_ff_nvfp4_available,
    maybe_gemma4_post_attn_pre_ff_nvfp4,
)
from vllm.model_executor.layers.fusion.gemma4_qkv_fusion import (
    _load_qkv_single_store_launcher,
    is_gemma4_qkv_fusion_supported,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backends.utils import KVSharingFastPrefillMetadata

from .interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
    SupportsQuant,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    ShardIds,
    WeightsMapper,
    extract_layer_index,
    make_layers,
    maybe_prefix,
)

logger = init_logger(__name__)


def _gemma4_layer_weights_mapper(config) -> WeightsMapper:
    """Stack each decoder layer's projections the way its modules are built.

    gate/up pack into `mlp.gate_up_proj`. Layers with a qkv_proj pack q/k/v
    into it; `attention_k_eq_v` full-attention layers ship k_proj only, so K
    is loaded into both the K and V shards and no v_proj is expected. KV-shared
    layers only have q_proj; the K/V tensors original checkpoints still ship
    for them are dropped.
    """
    num_layers = config.num_hidden_layers
    first_kv_shared = num_layers - getattr(config, "num_kv_shared_layers", 0)
    tp_size = get_tensor_model_parallel_world_size()
    k_eq_v_layers = (
        {
            i
            for i, layer_type in enumerate(config.layer_types[:first_kv_shared])
            if layer_type == "full_attention"
        }
        if getattr(config, "attention_k_eq_v", False)
        else set()
    )
    qkv_shards: tuple[tuple[str, ShardIds], ...] = (("q", "q"), ("k", "k"), ("v", "v"))
    stacked: dict[str, tuple[str, ShardIds]] = {
        ".mlp.gate_proj.": (".mlp.gate_up_proj.", 0),
        ".mlp.up_proj.": (".mlp.gate_up_proj.", 1),
    }
    for i in range(first_kv_shared):
        if i in k_eq_v_layers:
            num_kv_heads = config.per_layer_config[i].num_key_value_heads
            shards: tuple[tuple[str, ShardIds], ...] = (
                (("q", 0), ("k", 1))
                if num_kv_heads >= tp_size
                else (("q", "q"), ("k", ["k", "v"]))
            )
        else:
            shards = qkv_shards
        for shard, shard_id in shards:
            stacked[f"layers.{i}.self_attn.{shard}_proj."] = (
                f"layers.{i}.self_attn.qkv_proj.",
                shard_id,
            )
    return WeightsMapper(
        orig_to_new_substr={
            f"layers.{i}.self_attn.{name}.": None
            for i in range(first_kv_shared, num_layers)
            for name in ("k_proj", "v_proj", "k_norm")
        },
        orig_to_new_stacked=stacked,
    )


# K == V single store (VLLM_GEMMA4_K_EQ_V_SINGLE_STORE) on k_eq_v full-attention
# layers: one FP8 row of head_dim + 2r bytes per KV head and token, written by
# the fused QKV kernel. With r = rope_angles, R = the rotated dims (pairs d and
# d + head_dim / 2 for d < r) and U = the others, V reads the row's first
# head_dim bytes in P_V = R ++ U order and K its last head_dim bytes in
# P_K = U ++ R order. Attention therefore takes q in P_K order and returns its
# output in P_V order, which o_proj's input columns absorb at load.
K_EQ_V_SINGLE_STORE_HEAD_DIM = 512
K_EQ_V_SINGLE_STORE_ROPE_ANGLES = 64


def k_eq_v_single_store_spans(
    head_dim: int, rope_angles: int
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """(P_V, P_K) of the K == V single store as contiguous [start, end) spans of
    natural head dims."""
    half = head_dim // 2
    r = rope_angles
    rotated = ((0, r), (half, half + r))
    unrotated = ((r, half), (half + r, head_dim))
    return rotated + unrotated, unrotated + rotated


def permute_head_dims(
    x: torch.Tensor, head_dim: int, spans: tuple[tuple[int, int], ...]
) -> torch.Tensor:
    """Reorder each head_dim-wide group of x's last dim by `spans`."""
    heads = x.unflatten(-1, (-1, head_dim))
    out = torch.cat([heads[..., start:end] for start, end in spans], dim=-1)
    return out.flatten(-2)


def _expected_k_eq_v_single_store_layout(
    vllm_config: VllmConfig | None = None,
    attn_backend: Any = None,
) -> str | None:
    """Return the KV cache layout expected for a K == V single-store layer.

    Mirrors ``resolve_kv_cache_layout``'s precedence before KV cache
    allocation: already-resolved ``cache_config.kv_cache_layout``, explicit
    ``VLLM_KV_CACHE_LAYOUT``, KV connector layout requirement, and finally the
    attention backend's preferred layout.
    """
    cache_config = getattr(vllm_config, "cache_config", None)
    if (layout := getattr(cache_config, "kv_cache_layout", None)) is not None:
        return layout
    if envs.VLLM_KV_CACHE_LAYOUT is not None:
        return envs.VLLM_KV_CACHE_LAYOUT
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        from vllm.distributed.kv_transfer.kv_connector.utils import (
            get_kv_connector_cache_layout,
        )

        if (connector_layout := get_kv_connector_cache_layout(vllm_config)) is not None:
            return connector_layout
    supported = getattr(attn_backend, "supported_kv_cache_layouts", None)
    if callable(supported):
        layouts = supported()
        if layouts:
            return layouts[0].name
    return None


def check_k_eq_v_single_store_layout(
    vllm_config: VllmConfig | None = None,
    attn_backend: Any = None,
) -> None:
    """The 640-byte row only saves memory when blocks pack layers of different
    page sizes (BLHNC); LBHNC pads it back to the sliding layers' page."""
    layout = _expected_k_eq_v_single_store_layout(vllm_config, attn_backend)
    if layout != "BLHNC":
        raise ValueError(
            "VLLM_GEMMA4_K_EQ_V_SINGLE_STORE=1 needs VLLM_KV_CACHE_LAYOUT=BLHNC, "
            f"got {layout}."
        )


def _check_o_proj_permutable(
    o_proj: RowParallelLinear, head_dim: int
) -> tuple[type[Exception], str] | None:
    """Return ``(exc_type, message)`` if ``o_proj`` cannot permute input
    columns on load, or ``None`` when supported."""
    prefix = o_proj.prefix
    weight = o_proj.weight
    load = weight.weight_loader
    if getattr(getattr(o_proj, "quant_method", None), "uses_meta_device", False) or (
        getattr(load, "__name__", None) == "online_process_loader"
    ):
        return (
            NotImplementedError,
            (
                f"{prefix}: online quantization is not supported with "
                "VLLM_GEMMA4_K_EQ_V_SINGLE_STORE."
            ),
        )
    for name, param in o_proj.named_parameters():
        if name != "weight" and getattr(param, "input_dim", None) is not None:
            return (
                NotImplementedError,
                (
                    f"{prefix}.{name} varies along the input dim; the K == V "
                    "single store permutes o_proj's input columns only."
                ),
            )
    if getattr(weight, "packed_dim", None) is not None:
        return (
            NotImplementedError,
            (
                f"{prefix}.weight is packed; the K == V single store "
                "permutes unpacked input columns only."
            ),
        )
    input_size = o_proj.input_size
    if input_size % head_dim or o_proj.input_size_per_partition % head_dim:
        return (
            ValueError,
            (
                f"{prefix}: input size {input_size} is not whole heads of "
                f"{head_dim} on every TP rank."
            ),
        )
    return None


def permute_o_proj_inputs_on_load(
    o_proj: RowParallelLinear, head_dim: int, rope_angles: int
) -> None:
    """Load o_proj with its input columns in P_V order per head, so it takes
    the attention output of a K == V single-store layer as is.

    Permutes the checkpoint tensor before TP sharding and quantization
    processing; each TP rank holds whole heads. Only weights whose scales do
    not vary along the input dim are supported.
    """
    if (err := _check_o_proj_permutable(o_proj, head_dim)) is not None:
        exc_type, msg = err
        raise exc_type(msg)
    p_v, _ = k_eq_v_single_store_spans(head_dim, rope_angles)
    prefix = o_proj.prefix
    weight = o_proj.weight
    load = weight.weight_loader
    input_size = o_proj.input_size

    def load_permuted(param, loaded_weight: torch.Tensor, *args, **kwargs):
        if loaded_weight.shape[-1] != input_size:
            raise ValueError(
                f"{prefix}.weight: expected {input_size} input columns, "
                f"got {tuple(loaded_weight.shape)}."
            )
        if loaded_weight.element_size() == 1 and loaded_weight.is_floating_point():
            permuted = permute_head_dims(
                loaded_weight.view(torch.uint8), head_dim, p_v
            ).view(loaded_weight.dtype)
        else:
            permuted = permute_head_dims(loaded_weight, head_dim, p_v)
        return load(param, permuted, *args, **kwargs)

    weight.weight_loader = load_permuted


def fold_k_norm_into_k_scale(
    attn: Attention, k_norm_weight: torch.Tensor, dummy_weights: bool
) -> float:
    """Set a K == V single-store layer's k_scale to its k_norm weight g, which
    the row stores unapplied; returns g. g must be one finite value for every
    dim."""
    w = k_norm_weight.data
    if dummy_weights:
        # Random dummy weights: give k_norm one value so the layer is consistent.
        w.fill_(w.float().mean().item())
    g = float(w.reshape(-1)[0].item())
    if not math.isfinite(g) or not torch.equal(w, torch.full_like(w, g)):
        raise ValueError(
            f"{attn.layer_name}: the K == V single store needs a finite k_norm "
            "weight with one value for every dim (it becomes the layer's "
            f"k_scale); this checkpoint's ranges from {w.min().item()} to "
            f"{w.max().item()}. Set VLLM_GEMMA4_K_EQ_V_SINGLE_STORE=0 to disable."
        )
    prev_folded_g = getattr(attn, "_k_eq_v_folded_g", None)
    allowed_k = (1.0, g) if prev_folded_g is None else (1.0, g, prev_folded_g)
    if attn._v_scale_float != 1.0 or attn._k_scale_float not in allowed_k:
        raise ValueError(
            f"{attn.layer_name}: the K == V single store writes K and V at scale "
            f"1.0, but the checkpoint sets k_scale={attn._k_scale_float} and "
            f"v_scale={attn._v_scale_float}. Set VLLM_GEMMA4_K_EQ_V_SINGLE_STORE=0 "
            "to disable."
        )
    attn._k_scale.fill_(g)
    attn._k_scale_float = g
    attn._k_scale_cpu.fill_(g)
    attn._k_eq_v_folded_g = g
    impl = getattr(attn, "impl", None)
    if impl is not None and hasattr(impl, "bmm1_scale"):
        impl.bmm1_scale = None
    return g


@triton.jit
def _gemma4_routing_kernel(
    gating_ptr,
    per_expert_scale_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    is_padding_ptr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    valid = offs_e < E

    logits = tl.load(
        gating_ptr + pid * E + offs_e,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)

    max_l = tl.max(logits, axis=0)

    # Float32 → ascending-sortable bijection
    MIN32 = -2147483648
    logit_bits = logits.to(tl.int32, bitcast=True)
    sign_b = logit_bits >> 31
    key = tl.where(sign_b == 0, logit_bits ^ -1, logit_bits ^ MIN32)
    key = tl.where(valid, key, 0x7FFFFFFF)
    sk64 = key.to(tl.int64) & 0x00000000FFFFFFFF
    packed = (sk64 << 32) | offs_e.to(tl.int64)
    sorted_p = tl.sort(packed, descending=False)

    # Vectorized extraction of ALL sorted elements — no K-loop, no cross-lane reductions
    all_keys = ((sorted_p >> 32) & 0x00000000FFFFFFFF).to(tl.int32)
    all_ids = (sorted_p & 0x00000000FFFFFFFF).to(tl.int32)

    # Inverse bijection: recover original logit bits
    sign_k = all_keys >> 31
    all_bits = tl.where(sign_k < 0, all_keys ^ -1, all_keys ^ MIN32)
    all_logits = all_bits.to(tl.float32, bitcast=True)

    # Compute raw_exp for ALL BLOCK_E elements — vectorized, ~2 VALU clocks
    all_raw_exp = tl.math.exp2((all_logits - max_l) * 1.4426950408889634)

    # Sum only top-K for renorm — ONE masked reduction
    top_mask = offs_e < K
    renorm_raw = tl.sum(tl.where(top_mask, all_raw_exp, 0.0), axis=0)
    renorm_raw = tl.where(renorm_raw > 0.0, renorm_raw, 1.0)
    inv_renorm = 1.0 / renorm_raw

    # Load scales for top-K only (masked gather; scale array is tiny → L1 cached)
    all_scales = tl.load(
        per_expert_scale_ptr + all_ids.to(tl.int64),
        mask=top_mask,
        other=1.0,
    ).to(tl.float32)

    # Final weights: vectorized multiply (only top-K will be stored)
    all_weights = (all_raw_exp * inv_renorm * all_scales).to(tl.float32)

    if HAS_PADDING:
        # CUDA-graph padding rows hold stale activations; route them to the
        # -1 skip sentinel so they don't pull real experts' weights.
        is_pad = tl.load(is_padding_ptr + pid).to(tl.int1)
        all_ids = tl.where(is_pad, -1, all_ids)
        all_weights = tl.where(is_pad, 0.0, all_weights)

    # Write results with TWO masked stores — replaces K × 2 serial scalar stores
    base_off = pid * K + offs_e
    tl.store(topk_ids_ptr + base_off, all_ids, mask=top_mask)
    tl.store(topk_weights_ptr + base_off, all_weights, mask=top_mask)


def gemma4_fused_routing_kernel_triton(
    gating_output: torch.Tensor,
    topk: int,
    per_expert_scale: torch.Tensor,
    num_warps: int = 1,
    *,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    gating_output = gating_output.contiguous()
    per_expert_scale = per_expert_scale.contiguous()
    T, E = gating_output.shape
    weights = torch.empty(T, topk, dtype=torch.float32, device=gating_output.device)
    ids = torch.empty(T, topk, dtype=torch.int32, device=gating_output.device)
    BLOCK_E = triton.next_power_of_2(E)
    _gemma4_routing_kernel[(T,)](
        gating_output,
        per_expert_scale,
        weights,
        ids,
        is_padding if is_padding is not None else ids,
        E,
        topk,
        BLOCK_E,
        is_padding is not None,
        num_warps=num_warps,
    )
    return weights, ids


def gemma4_routing_function_torch(
    gating_output: torch.Tensor,
    topk: int,
    per_expert_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, topk_ids = torch.topk(gating_output, k=topk, dim=-1)
    router_probabilities = torch.nn.functional.softmax(gating_output, dim=-1)
    indicator = torch.nn.functional.one_hot(
        topk_ids, num_classes=gating_output.size(-1)
    ).sum(dim=-2)
    gate_weights = indicator * router_probabilities
    renorm_factor = torch.sum(gate_weights, dim=-1, keepdim=True)
    renorm_factor = torch.where(renorm_factor > 0.0, renorm_factor, 1.0)
    dispatch_weights = gate_weights / renorm_factor

    topk_weights = dispatch_weights.gather(1, topk_ids)

    # Fold per_expert_scale into routing weights
    expert_scales = per_expert_scale[topk_ids].to(topk_weights.dtype)
    topk_weights = topk_weights * expert_scales
    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


def _get_text_config(config):
    """Dereference text_config if config is a nested Gemma4Config.

    Gemma4 checkpoints use architectures=["Gemma4ForConditionalGeneration"]
    which yields a Gemma4Config with nested text_config. This function
    transparently returns the text config regardless of nesting.
    """
    if hasattr(config, "text_config"):
        return config.text_config
    return config


class Gemma4MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_activation: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = get_act_and_mul_fn(hidden_activation)

        from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
            FlashInferCuteDslNvFp4LinearKernel,
        )

        gate_up_kernel = getattr(
            getattr(self.gate_up_proj, "quant_method", None), "kernel", None
        )
        if (
            hidden_activation == "gelu_pytorch_tanh"
            and is_fused_gate_up_gelu_nvfp4_supported()
            and isinstance(gate_up_kernel, FlashInferCuteDslNvFp4LinearKernel)
            and get_input_quant_key(self.down_proj) == kNvfp4Dynamic
            and self.gate_up_proj.output_size_per_partition % 128 == 0
            and self.gate_up_proj.input_size_per_partition % 128 == 0
        ):
            self.gate_up_proj._interleave_gate_up_16 = True

    def forward(self, x: torch.Tensor | QuantizedActivation) -> torch.Tensor:
        if getattr(self.gate_up_proj, "_gate_up_interleaved_16", False):
            qa_in = as_quantized_activation(x, kNvfp4Dynamic)
            if qa_in is not None:
                x_fp4 = qa_in.data.reshape(-1, qa_in.data.shape[-1])
                x_sf = qa_in.scale
                orig_dtype = qa_in.orig_dtype
                orig_shape = qa_in.orig_shape
            else:
                orig_dtype = x.dtype
                orig_shape = x.shape
                x_fp4, x_sf = scaled_fp4_quant(
                    x,
                    self.gate_up_proj.input_global_scale_inv,
                    is_sf_swizzled_layout=True,
                    backend="flashinfer-cutedsl",
                )
                x_fp4 = x_fp4.reshape(-1, x_fp4.shape[-1])
            d = self.gate_up_proj.output_size_per_partition // 2
            num_tokens = x_fp4.shape[0]
            packed = torch.empty(
                (num_tokens, d // 2), dtype=torch.uint8, device=x_fp4.device
            )
            sf = torch.empty(
                (round_up(num_tokens, 128), d // 16),
                dtype=current_platform.fp8_dtype(),
                device=x_fp4.device,
            )
            torch.ops.vllm.gemma4_gate_up_gelu_nvfp4(
                packed,
                sf,
                x_fp4,
                x_sf,
                self.gate_up_proj.weight,
                self.gate_up_proj.weight_scale,
                self.gate_up_proj.alpha,
                self.down_proj.input_global_scale_inv,
            )
            out_shape = (*orig_shape[:-1], d)
            qa_out = QuantizedActivation(
                data=packed.view(*orig_shape[:-1], d // 2),
                scale=sf,
                orig_dtype=orig_dtype,
                orig_shape=out_shape,
                quant_key=kNvfp4Dynamic,
            )
            out, _ = self.down_proj(qa_out)
            return out
        gate_up, _ = self.gate_up_proj(x)
        x = maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)
        x, _ = self.down_proj(x)
        return x


class Gemma4Router(nn.Module):
    """Router for Gemma4 MoE that preprocesses input before projection.

    Applies RMSNorm (no learned weight), root_size scaling
    (hidden_size^{-0.5}), then a learned per-dimension scale before
    projecting to expert logits.

    This preprocessing is applied ONLY to the router's input, not to
    the expert MLPs' input.
    """

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size

        # RMSNorm without learned weight — pure normalization only
        self.norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps, has_weight=False)
        # Per-dimension learned scale, applied after norm + root_size
        self.scale = nn.Parameter(torch.ones(self.hidden_size))
        # Per-expert output scale folded into routing weights so that
        # MoERunner's fused kernel computes: Σ_e (expert_e * w_e * scale_e)
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))
        # Constant 1/sqrt(hidden_size) scaling factor
        self.register_buffer(
            "root_size",
            torch.tensor(self.hidden_size**-0.5),
            persistent=False,
        )
        # Project to expert logits; replicated across TP for consistent routing
        # GateLinear supports bf16 W/A → fp32 output, which is important
        # because the topk kernel often needs fp32 for stable routing.
        self.proj = GateLinear(
            self.hidden_size,
            config.num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.proj",
        )

    def routing_function(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Softmax over ALL experts → top-k → renormalize.

        MoERunner's built-in fused_topk scopes softmax differently, so Gemma4
        needs its own routing for numerical correctness.

        NOTE: self.per_expert_scale is read at call time (not captured into a
        local) so that torch.func.functional_call parameter substitution
        reaches the routing function correctly.
        """
        if current_platform.is_cuda_alike() or current_platform.is_xpu():
            return gemma4_fused_routing_kernel_triton(
                gating_output,
                topk,
                self.per_expert_scale,
                is_padding=get_moe_padding_mask(gating_output.shape[0]),
            )

        return gemma4_routing_function_torch(gating_output, topk, self.per_expert_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw router logits [T, E]."""
        x = self.norm(x)
        x = x * self.root_size.to(x.dtype)
        x = x * self.scale.to(x.dtype)
        router_logits, _ = self.proj(x)
        return router_logits


class Gemma4Attention(nn.Module):
    def __init__(
        self,
        config,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_position_embeddings: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        attn_logits_soft_cap: float | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = hidden_size

        tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        # Gemma4 uses scaling=1.0.
        # Unlike Gemma2/3, query_pre_attn_scalar is NOT used here;
        # Q/K norms with learnable weights handle scaling implicitly.
        self.scaling = 1.0

        layer_idx = extract_layer_index(prefix)
        layer_type = config.layer_types[layer_idx]
        num_kv_shared_layers = getattr(config, "num_kv_shared_layers", 0)
        attention_k_eq_v = getattr(config, "attention_k_eq_v", False)
        first_kv_shared_layer_idx = config.num_hidden_layers - num_kv_shared_layers
        self.is_kv_shared_layer = (
            num_kv_shared_layers > 0 and layer_idx >= first_kv_shared_layer_idx
        )
        self.is_sliding = layer_type == "sliding_attention"
        self.is_k_eq_v = (
            attention_k_eq_v
            and not self.is_sliding
            and self.total_num_kv_heads >= tp_size
        )

        if self.is_kv_shared_layer:
            # K/V come from the target layer's cache, so like HF this layer
            # only has q_proj (and no k_norm/v_norm).
            self.q_proj = ColumnParallelLinear(
                hidden_size,
                self.total_num_heads * self.head_dim,
                bias=config.attention_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.q_proj",
            )
        else:
            if self.is_k_eq_v:
                # k_eq_v full-attention layers share k_proj for K and V; avoid
                # duplicating k_proj weights and GEMM compute.
                self.qkv_proj = MergedColumnParallelLinear(
                    hidden_size,
                    [
                        self.total_num_heads * self.head_dim,
                        self.total_num_kv_heads * self.head_dim,
                    ],
                    bias=config.attention_bias,
                    quant_config=quant_config,
                    prefix=f"{prefix}.qkv_proj",
                )
                self.qkv_proj.lora_packed_modules = ["q_proj", "k_proj"]
            else:
                self.qkv_proj = QKVParallelLinear(
                    hidden_size,
                    self.head_dim,
                    self.total_num_heads,
                    self.total_num_kv_heads,
                    bias=config.attention_bias,
                    quant_config=quant_config,
                    prefix=f"{prefix}.qkv_proj",
                )
                if attention_k_eq_v and not self.is_sliding:
                    # k_proj LoRA must be applied to the V slice when TP > num_kv_heads
                    self.qkv_proj.lora_packed_modules = ["q_proj", "k_proj", "k_proj"]
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            # V norm: no learnable scale (pure normalization only)
            self.v_norm = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, has_weight=False
            )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Q norm: output = norm(x) * weight (learnable per-head scale)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        sliding_window = config.sliding_window if self.is_sliding else None

        # Initialize RoPE based on layer type.
        # Gemma4 uses different RoPE parameters for sliding vs full attention.
        if layer_type in config.rope_parameters:
            # Per-layer-type rope config (dict format).
            # rope_parameters already contains the correct
            # partial_rotary_factor per layer type (1.0 for full
            # attention, 1.0 for sliding). Do NOT override with
            # global_partial_rotary_factor — that config key is
            # not needed for Gemma4 — config uses per-layer rope_parameters.
            rope_parameters = dict(config.rope_parameters[layer_type])
        else:
            # Legacy config format fallback.
            rope_parameters = dict(config.rope_parameters.copy())
            if self.is_sliding:
                rope_parameters["rope_theta"] = getattr(
                    config, "rope_local_base_freq", 10000.0
                )

        # KV sharing: layers in the last `num_kv_shared_layers` share KV
        # cache with earlier layers of the same type.
        kv_sharing_target_layer_name = None
        if self.is_kv_shared_layer:
            # Find the last non-shared layer of the same attention type
            prev_layers = config.layer_types[:first_kv_shared_layer_idx]
            current_layer_type = config.layer_types[layer_idx]
            kv_shared_layer_index = (
                len(prev_layers) - 1 - prev_layers[::-1].index(current_layer_type)
            )
            if kv_shared_layer_index >= 0:
                if ".layers." in prefix:
                    param_name_before_layers = prefix.split(".layers.")[0]
                else:
                    raise ValueError(
                        "Unexpected prefix format for Gemma4Attention: "
                        f"'{prefix}'. Expected to contain '.layers.'."
                    )
                kv_sharing_target_layer_name = (
                    f"{param_name_before_layers}.layers."
                    f"{kv_shared_layer_index}.self_attn.attn"
                )

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position_embeddings,
            rope_parameters=rope_parameters,
            is_neox_style=True,
        )

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            logits_soft_cap=attn_logits_soft_cap,
            per_layer_sliding_window=sliding_window,
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            # Gemma4 vision bidi: on sliding layers the bidirectional image
            # block must stay within the sliding window, matching HF's
            # (causal OR blockwise) AND sliding_window. Without this the image
            # span (~1100 soft tokens at max_soft_tokens=1120) exceeds the 1024
            # window; the runner keeps the full range and the kernel bounds it
            # per-query here.
            mm_prefix_clamp_sliding_window=self.is_sliding,
            prefix=f"{prefix}.attn",
        )
        self._rope_angles = getattr(self.rotary_emb, "rope_angles", self.head_dim // 2)
        nvfp4_trtllm = getattr(self.attn.impl, "nvfp4_trtllm", False)
        self._use_fused_qkv = not self.is_kv_shared_layer and (
            is_gemma4_qkv_fusion_supported(
                self.head_dim,
                self.attn.kv_cache_dtype,
                self.rotary_emb.is_neox_style,
                nvfp4_trtllm=nvfp4_trtllm,
            )
        )
        self._kv_nvfp4 = (
            self._use_fused_qkv and self.attn.kv_cache_dtype == "nvfp4" and nvfp4_trtllm
        )
        self._q_out_fp8 = (
            self._use_fused_qkv
            and current_platform.is_device_capability_family(100)
            and (self.attn.kv_cache_dtype in ("fp8", "fp8_e4m3") or self._kv_nvfp4)
            and getattr(self.attn.impl, "supports_quant_query_input", False)
        )
        self._encoded_attn_layer_name = _encode_layer_name(self.attn.layer_name)
        self.k_eq_v_single_store = False
        if envs.VLLM_GEMMA4_K_EQ_V_SINGLE_STORE and not self.is_sliding:
            strict = envs.is_set("VLLM_GEMMA4_K_EQ_V_SINGLE_STORE")
            self.k_eq_v_single_store = self._init_k_eq_v_single_store(
                prefix, strict=strict
            )

    def _init_k_eq_v_single_store(self, prefix: str, *, strict: bool = True) -> bool:
        vllm_config = get_current_vllm_config()
        layout = _expected_k_eq_v_single_store_layout(
            vllm_config, self.attn.attn_backend
        )
        if layout != "BLHNC":
            if strict:
                raise ValueError(
                    "VLLM_GEMMA4_K_EQ_V_SINGLE_STORE=1 needs "
                    f"VLLM_KV_CACHE_LAYOUT=BLHNC, got {layout}."
                )
            logger.debug(
                "%s: skipping K == V single store (expected layout %s != BLHNC).",
                prefix,
                layout,
            )
            return False
        load_format = str(vllm_config.load_config.load_format)
        missing = []
        if self.is_kv_shared_layer or not self.is_k_eq_v:
            missing.append("an attention_k_eq_v layer with num_kv_heads >= TP size")
        if self.head_dim != K_EQ_V_SINGLE_STORE_HEAD_DIM:
            missing.append(f"head_dim {K_EQ_V_SINGLE_STORE_HEAD_DIM}")
        if self._rope_angles != K_EQ_V_SINGLE_STORE_ROPE_ANGLES:
            missing.append(f"{2 * K_EQ_V_SINGLE_STORE_ROPE_ANGLES} rotated dims")
        if self.attn.kv_cache_dtype not in ("fp8", "fp8_e4m3"):
            missing.append("an FP8 E4M3 KV cache")
        if self.attn.attn_backend.get_name() != "FLASHINFER":
            missing.append("the FlashInfer attention backend")
        if not self._use_fused_qkv:
            missing.append("the fused QKV kernel (SM100 with nvcc)")
        if not self._q_out_fp8:
            missing.append("FP8 query quantization with TRTLLM FlashInfer")
        if vllm_config.parallel_config.decode_context_parallel_size != 1:
            missing.append("decode_context_parallel_size == 1")
        if vllm_config.lora_config is not None:
            missing.append("LoRA disabled")
        if load_format == "sharded_state":
            missing.append("a load format other than sharded_state")
        if missing:
            if strict:
                raise ValueError(
                    f"VLLM_GEMMA4_K_EQ_V_SINGLE_STORE on {prefix} needs "
                    + ", ".join(missing)
                    + "."
                )
            logger.debug(
                "%s: skipping K == V single store (missing: %s).",
                prefix,
                ", ".join(missing),
            )
            return False
        if (err := _check_o_proj_permutable(self.o_proj, self.head_dim)) is not None:
            exc_type, msg = err
            if strict:
                raise exc_type(msg)
            logger.debug("%s: skipping K == V single store (%s).", prefix, msg)
            return False
        if strict:
            _load_qkv_single_store_launcher()
        else:
            try:
                _load_qkv_single_store_launcher()
            except (RuntimeError, OSError) as exc:
                logger.debug(
                    "%s: skipping K == V single store (launcher unavailable: %s).",
                    prefix,
                    exc,
                )
                return False
        self.attn.k_eq_v_row_bytes = self.head_dim + 2 * self._rope_angles
        permute_o_proj_inputs_on_load(self.o_proj, self.head_dim, self._rope_angles)
        self._k_eq_v_dummy_weights = load_format == "dummy"
        return True

    def process_weights_after_loading(self) -> None:
        if self.k_eq_v_single_store:
            g = fold_k_norm_into_k_scale(
                self.attn, self.k_norm.weight, self._k_eq_v_dummy_weights
            )
            logger.debug("%s: K == V single store, k_scale %s", self.attn.layer_name, g)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if self.is_kv_shared_layer:
            # Shared KV: only Q is projected; K/V come from the target layer.
            q, _ = self.q_proj(hidden_states)
            q = q.unflatten(-1, (self.num_heads, self.head_dim))
            q = self.q_norm(q)
            q = q.flatten(-2, -1)
            q, _ = self.rotary_emb(positions, q, None)
            attn_output = self.attn(q, None, None)
        else:
            # Pre-allocate the 3D attention output before the fused QKV
            # splitting op so no non-splitting nodes sit between
            # gemma4_qkv_norm_rope_kv_scatter and unified_attention_with_output
            # in piecewise-compiled FX graphs.
            pre_attn_out = (
                self.attn.alloc_output(
                    hidden_states.shape[0],
                    hidden_states.dtype,
                    hidden_states.device,
                )
                if self._use_fused_qkv and hidden_states.dtype == torch.bfloat16
                else None
            )
            q, k, v, kv_dep = self._project_qkv(positions, hidden_states)
            if kv_dep is not None:
                attn_output = self.attn(
                    q,
                    None,
                    None,
                    output_dtype=hidden_states.dtype,
                    kv_cache_dummy_dep=kv_dep,
                    output=pre_attn_out,
                )
            else:
                attn_output = self.attn(q, k, v)

        output, _ = self.o_proj(attn_output)

        return output

    def _project_qkv(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None
    ]:
        """Normalized, rotated Q, K and V for every row.

        The fused kernel writes K and V to the KV cache itself and returns
        (q, None, None, its KV-write dependency); otherwise K and V come back
        unwritten with no dependency.
        """
        qkv, _ = self.qkv_proj(hidden_states)
        if self._use_fused_qkv and qkv.dtype == torch.bfloat16 and qkv.is_contiguous():
            q_dtype = current_platform.fp8_dtype() if self._q_out_fp8 else qkv.dtype
            q_out = torch.empty(
                (qkv.shape[0], self.num_heads, self.head_dim),
                dtype=q_dtype,
                device=qkv.device,
            )
            kv_dep = torch.ops.vllm.gemma4_qkv_norm_rope_kv_scatter(
                q_out,
                qkv,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.q_norm.weight,
                self.k_norm.weight,
                self._encoded_attn_layer_name,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self._rope_angles,
                self.is_k_eq_v,
                self._q_out_fp8,
                self.q_norm.variance_epsilon,
                self.k_eq_v_single_store,
                self._kv_nvfp4,
            )
            return q_out, None, None, kv_dep

        if self.k_eq_v_single_store:
            raise RuntimeError(
                f"{self.attn.layer_name}: the K == V single store is written only "
                "by the fused QKV kernel, which takes a contiguous BF16 qkv; got "
                f"{qkv.dtype}, contiguous={qkv.is_contiguous()}."
            )
        if self.is_k_eq_v:
            q, k = qkv.split([self.q_size, self.kv_size], dim=-1)
            v = k
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        q = q.unflatten(-1, (self.num_heads, self.head_dim))
        q = self.q_norm(q)
        q = q.flatten(-2, -1)

        k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
        k = self.k_norm(k)
        k = k.flatten(-2, -1)
        q, k = self.rotary_emb(positions, q, k)

        v = v.unflatten(-1, (self.num_kv_heads, self.head_dim))
        v = self.v_norm(v)
        v = v.flatten(-2, -1)
        return q, k, v, None

    def head_query_dtype(self, model_dtype: torch.dtype) -> torch.dtype:
        """The query dtype `forward_head` returns: FP8 when the fused
        kernel quantizes it, else the model dtype."""
        if self._use_fused_qkv and self._q_out_fp8 and model_dtype == torch.bfloat16:
            return current_platform.fp8_dtype()
        return model_dtype

    def forward_head(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Q/K projection and KV write for every row, as `forward` does them.

        Returns the attention query, [num_tokens, q_size], and the KV write's
        dependency, which the caller keeps as an output of its compiled graph
        so the write is not dropped as dead code.
        """
        q, k, v, kv_dep = self._project_qkv(positions, hidden_states)
        if kv_dep is None:
            assert k is not None and v is not None
            attn = self.attn
            assert not attn.attn_backend.forward_includes_kv_cache_update
            key = k.view(-1, attn.num_kv_heads, attn.head_size)
            value = v.view(-1, attn.num_kv_heads, attn.head_size_v)
            if attn.use_direct_call:
                kv_dep = unified_kv_cache_update(key, value, attn.layer_name)
            else:
                kv_dep = torch.ops.vllm.unified_kv_cache_update(
                    key, value, self._encoded_attn_layer_name
                )
        return q.view(q.shape[0], -1), kv_dep

    def forward_tail(self, query: torch.Tensor, output_dtype: torch.dtype):
        """Attention on the KV `forward_head` wrote, for the query rows given,
        then the output projection."""
        attn_output = self.attn(query, None, None, output_dtype=output_dtype)
        output, _ = self.o_proj(attn_output)
        return output


class Gemma4DecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hidden_size_per_layer_input = getattr(
            config, "hidden_size_per_layer_input", 0
        )

        layer_idx = extract_layer_index(prefix)
        self.layer_idx = layer_idx

        # Gemma4 uses different head dimensions for sliding vs full attention
        layer_config = config.per_layer_config[layer_idx]
        head_dim = layer_config.head_dim
        num_kv_heads = layer_config.num_key_value_heads

        self.self_attn = Gemma4Attention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=config.max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            attn_logits_soft_cap=getattr(config, "attn_logit_softcapping", None),
            prefix=f"{prefix}.self_attn",
        )

        # Compute per-layer intermediate_size from config.
        # When use_double_wide_mlp is set, intermediate_size doubles for
        # KV-shared layers (layers >= first_kv_shared_layer_idx).
        first_kv_shared_layer_idx = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )
        is_kv_shared_layer = layer_idx >= first_kv_shared_layer_idx > 0
        use_double_wide_mlp = (
            getattr(config, "use_double_wide_mlp", False) and is_kv_shared_layer
        )
        layer_intermediate_size = config.intermediate_size * (
            2 if use_double_wide_mlp else 1
        )

        self.mlp = Gemma4MLP(
            hidden_size=self.hidden_size,
            intermediate_size=layer_intermediate_size,
            hidden_activation=config.hidden_activation,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

        # Layer norms: output = norm(x) * weight
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        # MoE (Mixture of Experts) — router + expert block parallel to MLP
        self.enable_moe_block = getattr(config, "num_experts", None) is not None
        self.router: Gemma4Router | None
        self.experts: MoERunner | None
        self.post_feedforward_layernorm_1: RMSNorm | None
        self.post_feedforward_layernorm_2: RMSNorm | None
        self.pre_feedforward_layernorm_2: RMSNorm | None
        if self.enable_moe_block:
            self.router = Gemma4Router(
                config,
                quant_config=quant_config,
                prefix=f"{prefix}.router",
            )
            names = ("moe_intermediate_size", "expert_intermediate_size")
            intermediate_size = getattr_iter(config, names)
            if intermediate_size is None:
                raise ValueError("Gemma4 MoE requires an expert intermediate size")
            self.experts = FusedMoEFactory(
                num_experts=config.num_experts,
                top_k=config.top_k_experts,
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                renormalize=True,
                quant_config=quant_config,
                prefix=f"{prefix}.experts",
                custom_routing_function=self.router.routing_function,
                activation="gelu_tanh",
            )
            self.post_feedforward_layernorm_1 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_feedforward_layernorm_2 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.pre_feedforward_layernorm_2 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.router = None
            self.experts = None
            self.post_feedforward_layernorm_1 = None
            self.post_feedforward_layernorm_2 = None
            self.pre_feedforward_layernorm_2 = None

        # Per-Layer Embedding (PLE) components — present in each decoder layer
        self.per_layer_input_gate: ReplicatedLinear | None
        self.per_layer_projection: ReplicatedLinear | None
        self.post_per_layer_input_norm: RMSNorm | None
        if (
            self.hidden_size_per_layer_input is not None
            and self.hidden_size_per_layer_input > 0
        ):
            # Gate: projects hidden_states → per-layer dim for gating
            self.per_layer_input_gate = ReplicatedLinear(
                self.hidden_size,
                self.hidden_size_per_layer_input,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.per_layer_input_gate",
                return_bias=False,
            )
            # Projection: projects gated per-layer input back → hidden size
            self.per_layer_projection = ReplicatedLinear(
                self.hidden_size_per_layer_input,
                self.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.per_layer_projection",
                return_bias=False,
            )
            # Post-PLE norm: output = norm(x) * weight
            self.post_per_layer_input_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.per_layer_input_gate = None
            self.per_layer_projection = None
            self.post_per_layer_input_norm = None

        # Layer scalar (loaded from checkpoint) — applies to ALL text layers
        self.register_buffer("layer_scalar", torch.ones(1))
        # Resolve SM100 CUDA post-attn+pre-ff+NVFP4 kernel outside torch.compile.
        self._fuse_post_attn_nvfp4 = is_gemma4_post_attn_pre_ff_nvfp4_available(
            self.hidden_size
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        per_layer_input: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Gemma4 residual pattern:
        # 1. input_norm(x) → attn → post_attn_norm → ADD residual
        # 2. pre_ff_norm → mlp → post_ff_norm → ADD residual
        residual = hidden_states

        hidden_states = self.input_layernorm(residual)

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            **kwargs,
        )
        return self._forward_after_attention(
            hidden_states, residual, per_layer_input
        ), None

    def forward_head(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Input norm, Q/K projection and KV write for every row; returns the
        attention query and the KV write's dependency."""
        return self.self_attn.forward_head(
            positions, self.input_layernorm(hidden_states)
        )

    def forward_tail(self, query: torch.Tensor, residual: torch.Tensor):
        """The rest of the layer for the rows of `query`, whose layer inputs
        are `residual`."""
        hidden_states = self.self_attn.forward_tail(query, residual.dtype)
        return self._forward_after_attention(hidden_states, residual, None)

    def _forward_after_attention(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        per_layer_input: torch.Tensor | None,
    ) -> torch.Tensor:
        # MLP runs unconditionally (same inputs for MoE and non-MoE).
        if self._fuse_post_attn_nvfp4:
            mlp_input, residual = maybe_gemma4_post_attn_pre_ff_nvfp4(
                hidden_states,
                residual,
                self.post_attention_layernorm,
                self.pre_feedforward_layernorm,
                self.mlp.gate_up_proj,
            )
            hidden_states = self.mlp(mlp_input)
        else:
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states, residual = self.pre_feedforward_layernorm(
                hidden_states, residual
            )
            hidden_states = self.mlp(hidden_states)

        if self.enable_moe_block:
            assert self.post_feedforward_layernorm_1 is not None
            assert self.pre_feedforward_layernorm_2 is not None
            assert self.router is not None
            assert self.experts is not None
            assert self.post_feedforward_layernorm_2 is not None
            hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states)

            hidden_states_2 = self.pre_feedforward_layernorm_2(residual)
            router_logits = self.router(residual)
            hidden_states_2 = self.experts(hidden_states_2, router_logits)
            hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)

            # Combine MLP and MoE outputs
            hidden_states = hidden_states_1 + hidden_states_2

        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = hidden_states + residual

        # Apply PLE (Per-Layer Embedding) if configured
        if per_layer_input is not None and self.per_layer_input_gate is not None:
            assert self.per_layer_projection is not None
            assert self.post_per_layer_input_norm is not None
            gate = self.per_layer_input_gate(hidden_states)
            gate = torch.nn.functional.gelu(gate, approximate="tanh")
            gated_per_layer = gate * per_layer_input
            per_layer_contribution = self.per_layer_projection(gated_per_layer)
            per_layer_contribution = self.post_per_layer_input_norm(
                per_layer_contribution
            )
            hidden_states = hidden_states + per_layer_contribution

        # Apply layer scalar for full-attention layers
        # Apply per-layer scalar (all text layers)
        hidden_states = hidden_states * self.layer_scalar

        return hidden_states


def _run_decoder_layers(
    decoder_layers: list[Gemma4DecoderLayer],
    layer_idx_start: int,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    per_layer_inputs: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """Run a slice of decoder layers with PLE extraction."""
    residual = None
    for idx, layer in enumerate(decoder_layers):
        layer_idx = idx + layer_idx_start
        layer_per_input = (
            per_layer_inputs[:, layer_idx, :] if per_layer_inputs is not None else None
        )
        hidden_states, residual = layer(
            positions,
            hidden_states,
            residual,
            per_layer_input=layer_per_input,
            **kwargs,
        )
    return hidden_states


@support_torch_compile(
    enable_if=lambda vllm_config: vllm_config.cache_config.kv_sharing_fast_prefill
)
class Gemma4SelfDecoderLayers(nn.Module):
    """Compiled wrapper: embedding + non-KV-shared layers (YOCO first half).

    Owns the embedding and PLE modules so they are inside the compiled
    graph. Gemma4Model delegates embedding methods here.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        decoder_layers: list[Gemma4DecoderLayer],
        layer_idx_start: int,
        embed_tokens: VocabParallelEmbedding,
        normalizer: torch.Tensor,
        embed_tokens_per_layer: VocabParallelEmbedding | None,
        embed_scale_per_layer: torch.Tensor | None,
        per_layer_model_projection: ColumnParallelLinear | None,
        per_layer_projection_norm: RMSNorm | None,
        per_layer_input_scale: torch.Tensor | None,
        per_layer_projection_scale: torch.Tensor | None,
    ):
        super().__init__()
        self.decoder_layers = decoder_layers
        self.layer_idx_start = layer_idx_start

        config = _get_text_config(vllm_config.model_config.hf_config)
        self.config = config
        self.hidden_size_per_layer_input = getattr(
            config, "hidden_size_per_layer_input", 0
        )
        self.vocab_size_per_layer_input = getattr(
            config, "vocab_size_per_layer_input", config.vocab_size
        )

        # Shared references to modules owned by Gemma4Model — must be
        # inside this nn.Module so torch.compile captures them.
        self.embed_tokens = embed_tokens
        self.embed_tokens_per_layer = embed_tokens_per_layer
        self.per_layer_model_projection = per_layer_model_projection
        self.per_layer_projection_norm = per_layer_projection_norm

        # Register the shared scalars as buffers so they follow the model on
        # .to(device); plain attributes stay on CPU.
        self.register_buffer("normalizer", normalizer, persistent=False)
        self.register_buffer(
            "embed_scale_per_layer", embed_scale_per_layer, persistent=False
        )
        self.register_buffer(
            "per_layer_input_scale", per_layer_input_scale, persistent=False
        )
        self.register_buffer(
            "per_layer_projection_scale", per_layer_projection_scale, persistent=False
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids) * self.normalizer

    def get_per_layer_inputs(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        """Get per-layer embeddings from embed_tokens_per_layer.

        Returns:
            Per-layer embeddings (num_tokens, num_layers,
            hidden_size_per_layer_input)

        """
        if self.embed_tokens_per_layer is None:
            return None
        per_layer_inputs_mask = torch.logical_and(
            input_ids >= 0,
            input_ids < self.vocab_size_per_layer_input,
        )
        per_layer_inputs_tokens = torch.where(
            per_layer_inputs_mask, input_ids, torch.zeros_like(input_ids)
        )
        per_layer_embeds = self.embed_tokens_per_layer(per_layer_inputs_tokens)
        per_layer_embeds = per_layer_embeds * self.embed_scale_per_layer
        return per_layer_embeds.reshape(
            *input_ids.shape,
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )

    def project_per_layer_inputs(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_inputs: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Project inputs_embeds and combine with per_layer_inputs.

        Steps:
        1. Project inputs_embeds: hidden_size → total_ple_dim
        2. Scale by hidden_size^{-0.5}
        3. Reshape to (num_tokens, num_layers, per_layer_dim)
        4. Normalize with per_layer_projection_norm
        5. Combine: (projection + per_layer_inputs) * 1/sqrt(2)
        """
        if self.per_layer_model_projection is None:
            return None
        assert self.per_layer_projection_norm is not None
        per_layer_projection = self.per_layer_model_projection(inputs_embeds)
        per_layer_projection = per_layer_projection * self.per_layer_projection_scale
        per_layer_projection = per_layer_projection.reshape(
            *inputs_embeds.shape[:-1],
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )
        per_layer_projection = self.per_layer_projection_norm(per_layer_projection)
        if per_layer_inputs is None:
            return per_layer_projection
        return (per_layer_projection + per_layer_inputs) * self.per_layer_input_scale

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
            per_layer_inputs = self.project_per_layer_inputs(
                hidden_states, per_layer_inputs
            )
        else:
            hidden_states = self.embed_input_ids(input_ids)
            per_layer_embeds = self.get_per_layer_inputs(input_ids)
            per_layer_inputs = self.project_per_layer_inputs(
                hidden_states, per_layer_embeds
            )

        hidden_states = _run_decoder_layers(
            self.decoder_layers,
            self.layer_idx_start,
            positions,
            hidden_states,
            per_layer_inputs,
            **kwargs,
        )
        return hidden_states, per_layer_inputs


@support_torch_compile(
    enable_if=lambda vllm_config: vllm_config.cache_config.kv_sharing_fast_prefill
)
class Gemma4CrossDecoderLayers(nn.Module):
    """Cross-decoder layers (YOCO second half, KV-shared)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        decoder_layers: list[Gemma4DecoderLayer],
        layer_idx_start: int,
    ):
        super().__init__()
        self.decoder_layers = decoder_layers
        self.layer_idx_start = layer_idx_start

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return _run_decoder_layers(
            self.decoder_layers,
            self.layer_idx_start,
            positions,
            hidden_states,
            per_layer_inputs,
            **kwargs,
        )


def uses_last_layer_skip(vllm_config: VllmConfig) -> bool:
    """Whether Gemma4Model compiles its last layer apart so the layer can run
    on fewer rows than the step (VLLM_GEMMA4_LAST_LAYER_SKIP).

    Covered: the dense text model on one GPU without KV-sharing layers,
    per-layer inputs, or runner/connector features that need every row or
    layerwise KV hooks on the last layer.
    """
    if not envs.VLLM_GEMMA4_LAST_LAYER_SKIP:
        return False
    from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled

    config = _get_text_config(vllm_config.model_config.hf_config)
    parallel = vllm_config.parallel_config
    kv_transfer = vllm_config.kv_transfer_config
    spec_config = vllm_config.speculative_config
    supported = (
        not vllm_config.cache_config.kv_sharing_fast_prefill
        and not vllm_config.model_config.is_diffusion
        and vllm_config.model_config.runner_type != "pooling"
        and vllm_config.lora_config is None
        and not vllm_config.aux_output_config.enabled
        and not (spec_config is not None and spec_config.uses_aux_hidden_states)
        and not is_breakable_cudagraph_enabled(vllm_config.compilation_config)
        # SimpleCPUOffloadConnector transfers at step boundaries
        # (start_load_kv / wait_for_save); layerwise connectors hook
        # unified_attention_with_output, which R=0 steps skip on layer 59.
        and (
            kv_transfer is None
            or kv_transfer.kv_connector == "SimpleCPUOffloadConnector"
        )
        and getattr(config, "num_kv_shared_layers", 0) == 0
        and not getattr(config, "hidden_size_per_layer_input", 0)
        and getattr(config, "num_experts", None) is None
        and all(
            getattr(parallel, name) == 1
            for name in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        )
    )
    if not supported:
        msg = (
            "VLLM_GEMMA4_LAST_LAYER_SKIP covers dense Gemma 4 text models on one "
            "GPU without KV-sharing layers, per-layer inputs, LoRA, pooling, aux "
            "hidden states/outputs, breakable CUDA graphs, or layerwise KV "
            "connectors; running the whole last layer."
        )
        if envs.is_set("VLLM_GEMMA4_LAST_LAYER_SKIP"):
            logger.warning_once(msg)
        else:
            logger.debug(msg)
    return supported


@support_torch_compile(enable_if=uses_last_layer_skip)
class Gemma4LastLayerSkipTrunk(nn.Module):
    """Embedding, every decoder layer but the last, and the last layer's head:
    its input norm, Q/K projection and KV write, for every row."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        decoder_layers: nn.ModuleList,
        embed_tokens: VocabParallelEmbedding,
        normalizer: torch.Tensor,
    ):
        super().__init__()
        self.decoder_layers = decoder_layers
        self.embed_tokens = embed_tokens
        self.register_buffer("normalizer", normalizer, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the last layer's input, its attention query and its KV
        write's dependency."""
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_tokens(input_ids) * self.normalizer
        residual = None
        for layer in self.decoder_layers[:-1]:
            hidden_states, residual = layer(positions, hidden_states, residual)
        query, kv_dep = self.decoder_layers[-1].forward_head(positions, hidden_states)
        return hidden_states, query, kv_dep


@support_torch_compile(enable_if=uses_last_layer_skip)
class Gemma4LastLayerSkipTail(nn.Module):
    """The last decoder layer after its KV write, then the final norm."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer: Gemma4DecoderLayer,
        norm: RMSNorm,
    ):
        super().__init__()
        self.layer = layer
        self.norm = norm

    def forward(self, query: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.norm(self.layer.forward_tail(query, residual))


def _gather_rows(src: torch.Tensor, indices: torch.Tensor, out: torch.Tensor) -> None:
    if src.dtype.itemsize == 1:
        # Gather FP8 rows as bytes.
        src, out = src.view(torch.uint8), out.view(torch.uint8)
    torch.index_select(src, 0, indices, out=out)


@support_torch_compile(
    enable_if=lambda vllm_config: (
        not (
            vllm_config.cache_config.kv_sharing_fast_prefill
            or uses_last_layer_skip(vllm_config)
        )
    )
)
class Gemma4Model(nn.Module, EagleModelMixin, SupportsQuant):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = _get_text_config(vllm_config.model_config.hf_config)
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.hf_to_vllm_mapper = _gemma4_layer_weights_mapper(config)

        # PLE config values (default to 0 if not present — disables PLE)
        self.hidden_size_per_layer_input = getattr(
            config, "hidden_size_per_layer_input", 0
        )
        self.vocab_size_per_layer_input = getattr(
            config, "vocab_size_per_layer_input", config.vocab_size
        )

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )

        # Per-Layer Embedding (PLE) components
        self.embed_tokens_per_layer: VocabParallelEmbedding | None
        self.per_layer_model_projection: ColumnParallelLinear | None
        self.per_layer_projection_norm: RMSNorm | None
        if (
            self.hidden_size_per_layer_input is not None
            and self.hidden_size_per_layer_input > 0
        ):
            total_ple_dim = self.hidden_size_per_layer_input * config.num_hidden_layers
            self.embed_tokens_per_layer = VocabParallelEmbedding(
                self.vocab_size_per_layer_input,
                total_ple_dim,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens_per_layer",
            )
            # Scaled embedding factor (from config, not hardcoded)
            # Register as buffer so it moves to GPU with the model
            # and interacts correctly with torch.compile AOT caching.
            self.register_buffer(
                "embed_scale_per_layer",
                torch.tensor(self.hidden_size_per_layer_input**0.5),
                persistent=False,
            )
            # Projection: hidden_size → total_ple_dim
            # ColumnParallelLinear with gather_output=True
            self.per_layer_model_projection = ColumnParallelLinear(
                config.hidden_size,
                total_ple_dim,
                bias=False,
                gather_output=True,
                return_bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.per_layer_model_projection",
            )
            # PLE projection norm: output = norm(x) * weight
            self.per_layer_projection_norm = RMSNorm(
                self.hidden_size_per_layer_input,
                eps=config.rms_norm_eps,
            )
            # Scale factor for combining projection + per_layer_inputs
            # Register as buffer so it moves to GPU with the model
            # and interacts correctly with torch.compile AOT caching.
            self.register_buffer(
                "per_layer_input_scale",
                torch.rsqrt(torch.tensor(2.0)),
                persistent=False,
            )
            # Scaled projection: multiply output by hidden_size**-0.5.
            # Register as buffer for GPU placement and torch.compile.
            self.register_buffer(
                "per_layer_projection_scale",
                torch.tensor(config.hidden_size**-0.5),
                persistent=False,
            )
        else:
            self.embed_tokens_per_layer = None
            self.embed_scale_per_layer = None
            self.per_layer_model_projection = None
            self.per_layer_projection_norm = None
            self.per_layer_input_scale = None
            self.per_layer_projection_scale = None

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Gemma4DecoderLayer(
                config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        # Final norm: output = norm(x) * weight
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Embedding scale = sqrt(hidden_size), cast to model dtype to avoid
        # mixed-precision drift from bf16 * fp32 across deep stacks.
        self.register_buffer(
            "normalizer",
            torch.tensor(
                config.hidden_size**0.5,
                dtype=vllm_config.model_config.dtype,
            ),
            persistent=False,
        )

        # --- You Only Cache Once (YOCO) split for fast prefill ---
        first_kv_shared_layer_idx = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )

        from vllm.compilation.backends import set_model_tag

        # Layers 0..(K-1) are self-decoder layers in YOCO
        with set_model_tag("self_decoder"):
            self.self_decoder = Gemma4SelfDecoderLayers(
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_decoder",
                decoder_layers=self.layers[:first_kv_shared_layer_idx],
                layer_idx_start=0,
                embed_tokens=self.embed_tokens,
                normalizer=self.normalizer,
                embed_tokens_per_layer=getattr(self, "embed_tokens_per_layer", None),
                embed_scale_per_layer=getattr(self, "embed_scale_per_layer", None),
                per_layer_model_projection=getattr(
                    self, "per_layer_model_projection", None
                ),
                per_layer_projection_norm=getattr(
                    self, "per_layer_projection_norm", None
                ),
                per_layer_input_scale=getattr(self, "per_layer_input_scale", None),
                per_layer_projection_scale=getattr(
                    self, "per_layer_projection_scale", None
                ),
            )
        # Layers K..(N-1) are cross-decoder layers in YOCO
        with set_model_tag("cross_decoder"):
            self.cross_decoder = Gemma4CrossDecoderLayers(
                vllm_config=vllm_config,
                prefix=f"{prefix}.cross_decoder",
                decoder_layers=self.layers[first_kv_shared_layer_idx:],
                layer_idx_start=first_kv_shared_layer_idx,
            )

        self.fast_prefill_enabled = cache_config.kv_sharing_fast_prefill

        # Last-layer skip: the last layer's head (Q/K projection and KV write)
        # runs with the other layers on every row; its tail runs only on the
        # rows the step reads, gathered into static buffers so its piecewise
        # CUDA graphs replay at the padded row count.
        self.last_layer_skip = uses_last_layer_skip(vllm_config)
        self.last_layer_skip_attn_name: str | None = None
        if self.last_layer_skip:
            last_layer = self.layers[-1]
            with set_model_tag("last_layer_skip_trunk"):
                self.last_layer_skip_trunk = Gemma4LastLayerSkipTrunk(
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.last_layer_skip_trunk",
                    decoder_layers=self.layers,
                    embed_tokens=self.embed_tokens,
                    normalizer=self.normalizer,
                )
            with set_model_tag("last_layer_skip_tail"):
                self.last_layer_skip_tail = Gemma4LastLayerSkipTail(
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.last_layer_skip_tail",
                    layer=last_layer,
                    norm=self.norm,
                )
            self_attn = last_layer.self_attn
            self.last_layer_skip_attn_name = self_attn.attn.layer_name
            model_dtype = vllm_config.model_config.dtype
            max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            device = next(self.parameters()).device
            self.last_layer_skip_query = torch.zeros(
                (max_num_tokens, self_attn.q_size),
                dtype=self_attn.head_query_dtype(model_dtype),
                device=device,
            )
            self.last_layer_skip_residual = torch.zeros(
                (max_num_tokens, config.hidden_size), dtype=model_dtype, device=device
            )

        if self.fast_prefill_enabled:
            # Allocate static buffers for CUDAGraph
            max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            device = next(self.parameters()).device
            self.positions = torch.zeros(
                max_num_tokens, dtype=torch.int64, device=device
            )
            self.hidden_states = torch.zeros(
                (max_num_tokens, config.hidden_size),
                dtype=vllm_config.model_config.dtype,
                device=device,
            )
            if (
                self.hidden_size_per_layer_input
                and self.hidden_size_per_layer_input > 0
            ):
                self.per_layer_inputs = torch.zeros(
                    (
                        max_num_tokens,
                        config.num_hidden_layers,
                        self.hidden_size_per_layer_input,
                    ),
                    dtype=vllm_config.model_config.dtype,
                    device=device,
                )
            else:
                self.per_layer_inputs = None

        # Custom factory that includes per_layer_inputs for PLE-enabled PP.
        # per_layer_inputs has shape (batch, num_layers, per_layer_dim),
        # which differs from the standard (batch, hidden_size) shape,
        # so we can't use the default factory.
        ple_dim = self.hidden_size_per_layer_input
        num_layers = config.num_hidden_layers
        hidden_size = config.hidden_size

        def _make_empty_intermediate_tensors(
            batch_size: int,
            dtype: torch.dtype,
            device: torch.device,
        ) -> IntermediateTensors:
            tensors: dict[str, torch.Tensor] = {
                "hidden_states": torch.zeros(
                    (batch_size, hidden_size),
                    dtype=dtype,
                    device=device,
                ),
            }
            if ple_dim and ple_dim > 0:
                tensors["per_layer_inputs"] = torch.zeros(
                    (batch_size, num_layers, ple_dim),
                    dtype=dtype,
                    device=device,
                )
            return IntermediateTensors(tensors)

        self.make_empty_intermediate_tensors = _make_empty_intermediate_tensors

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.self_decoder.embed_input_ids(input_ids)

    def get_per_layer_inputs(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        """Get per-layer embeddings from embed_tokens_per_layer.

        Returns:
            Per-layer embeddings (num_tokens, num_layers,
            hidden_size_per_layer_input)

        """
        return self.self_decoder.get_per_layer_inputs(input_ids)

    def project_per_layer_inputs(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_inputs: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Project inputs_embeds and combine with per_layer_inputs.

        Steps:
        1. Project inputs_embeds: hidden_size → total_ple_dim
        2. Scale by hidden_size^{-0.5}
        3. Reshape to (num_tokens, num_layers, per_layer_dim)
        4. Normalize with per_layer_projection_norm
        5. Combine: (projection + per_layer_inputs) * 1/sqrt(2)
        """
        return self.self_decoder.project_per_layer_inputs(
            inputs_embeds, per_layer_inputs
        )

    def fast_prefill_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        logits_indices_padded, num_logits_indices = None, None
        attn_metadata = get_forward_context().attn_metadata

        if attn_metadata is not None:
            assert isinstance(attn_metadata, dict)
            layer_attn_metadata = attn_metadata[
                self.layers[-1].self_attn.attn.layer_name
            ]
            if isinstance(layer_attn_metadata, KVSharingFastPrefillMetadata):
                logits_indices_padded = layer_attn_metadata.logits_indices_padded
                num_logits_indices = layer_attn_metadata.num_logits_indices

        batch_size = positions.size(0)
        self.positions[:batch_size].copy_(positions)
        self_decoder_hidden_states, per_layer_inputs = self.self_decoder(
            input_ids=input_ids,
            positions=self.positions[:batch_size],
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            **kwargs,
        )

        if logits_indices_padded is None:
            logits_indices_padded = torch.arange(
                batch_size,
                dtype=positions.dtype,
                device=positions.device,
            )

        # NOTE: Keep .clone() until fix in
        # https://github.com/vllm-project/vllm/pull/22282
        hidden_states = self_decoder_hidden_states.clone()

        num_padded = logits_indices_padded.size(0)
        self.positions[:num_padded].copy_(positions[logits_indices_padded])
        self.hidden_states[:num_padded].copy_(
            self_decoder_hidden_states[logits_indices_padded]
        )
        if self.per_layer_inputs is not None and per_layer_inputs is not None:
            self.per_layer_inputs[:num_padded].copy_(
                per_layer_inputs[logits_indices_padded]
            )

        # Update batch_descriptor so the cross-decoder's piecewise
        # CUDAGraphWrapper dispatches to the correct (reduced) batch size.
        forward_context = get_forward_context()
        orig_batch_desc = forward_context.batch_descriptor
        if orig_batch_desc is not None:
            forward_context.batch_descriptor = replace(
                orig_batch_desc, num_tokens=num_padded
            )

        cross_per_layer = (
            self.per_layer_inputs[:num_padded]
            if self.per_layer_inputs is not None
            else None
        )
        cross_hidden_states = self.cross_decoder(
            self.positions[:num_padded],
            self.hidden_states[:num_padded],
            cross_per_layer,
            **kwargs,
        )

        # Restore the original batch_descriptor
        forward_context.batch_descriptor = orig_batch_desc

        if num_logits_indices is not None:
            assert num_logits_indices > 0
            hidden_states[logits_indices_padded[:num_logits_indices]] = (
                cross_hidden_states[:num_logits_indices]
            )
        else:
            hidden_states = cross_hidden_states

        return hidden_states

    def last_layer_skip_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        """Final hidden states of the rows the step reads.

        The runner arms the skip through the last layer's attention metadata:
        `logits_indices_padded` holds the rows read, padded to a captured
        size, and `num_logits_indices` their count, 0 when no row is read.
        Unarmed, the tail runs on every row. Rows not read keep the last
        layer's input.
        """
        hidden_states, query, _ = self.last_layer_skip_trunk(
            input_ids, positions, inputs_embeds
        )
        assert query.dtype == self.last_layer_skip_query.dtype
        rows, num_rows_read = None, 0
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if isinstance(attn_metadata, dict):
            layer_metadata = attn_metadata.get(self.last_layer_skip_attn_name)
            if isinstance(layer_metadata, KVSharingFastPrefillMetadata):
                rows = layer_metadata.logits_indices_padded
                num_rows_read = layer_metadata.num_logits_indices or 0

        # The tail's piecewise graphs read their inputs from these buffers.
        if rows is None:
            num_tokens = hidden_states.shape[0]
            query_buf = self.last_layer_skip_query[:num_tokens]
            residual_buf = self.last_layer_skip_residual[:num_tokens]
            query_buf.copy_(query)
            residual_buf.copy_(hidden_states)
            return self.last_layer_skip_tail(query_buf, residual_buf)
        if num_rows_read == 0:
            return hidden_states

        num_padded = rows.shape[0]
        query_buf = self.last_layer_skip_query[:num_padded]
        residual_buf = self.last_layer_skip_residual[:num_padded]
        _gather_rows(query, rows, query_buf)
        _gather_rows(hidden_states, rows, residual_buf)
        # The trunk's outputs live in the CUDA graph pool the tail's graphs
        # share; keep the unread rows in memory of our own.
        output = hidden_states.clone()
        batch_descriptor = forward_context.batch_descriptor
        if batch_descriptor is not None:
            forward_context.batch_descriptor = replace(
                batch_descriptor, num_tokens=num_padded
            )
        try:
            tail = self.last_layer_skip_tail(query_buf, residual_buf)
        finally:
            forward_context.batch_descriptor = batch_descriptor
        output.index_copy_(0, rows[:num_rows_read], tail[:num_rows_read])
        return output

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if self.fast_prefill_enabled:
            hidden_states = self.fast_prefill_forward(
                input_ids,
                positions,
                inputs_embeds,
                per_layer_inputs,
                **kwargs,
            )
            hidden_states = self.norm(hidden_states)
            return hidden_states

        if self.last_layer_skip:
            return self.last_layer_skip_forward(input_ids, positions, inputs_embeds)

        # Normal (non-fast-prefill) path with PP support
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
                # When called from the multimodal wrapper, raw PLE
                # embeddings are pre-computed and passed explicitly.
                # Project them through per_layer_model_projection.
                per_layer_inputs = self.project_per_layer_inputs(
                    hidden_states, per_layer_inputs
                )
            else:
                hidden_states = self.embed_input_ids(input_ids)
                # Compute per-layer inputs for PLE
                per_layer_embeds = self.get_per_layer_inputs(input_ids)
                per_layer_inputs = self.project_per_layer_inputs(
                    hidden_states, per_layer_embeds
                )
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            if "per_layer_inputs" in intermediate_tensors.tensors:
                per_layer_inputs = intermediate_tensors["per_layer_inputs"]
        residual = None
        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer)
        ):
            # Extract the per-layer embedding for this specific layer
            if per_layer_inputs is not None:
                actual_layer_idx = self.start_layer + layer_idx
                layer_per_input = per_layer_inputs[
                    :, actual_layer_idx, :
                ]  # (num_tokens, per_layer_dim)
            else:
                layer_per_input = None
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                per_layer_input=layer_per_input,
                **kwargs,
            )
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, residual
            )
        if not get_pp_group().is_last_rank:
            tensors: dict[str, torch.Tensor] = {
                "hidden_states": hidden_states,
            }
            if per_layer_inputs is not None:
                tensors["per_layer_inputs"] = per_layer_inputs
            return IntermediateTensors(tensors)
        # Gemma4 incorporates residual into hidden_states directly
        # Apply norm without residual fusion when possible.
        if residual is None:
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, _ = self.norm(hidden_states, residual)

        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


class Gemma4ForCausalLM(
    nn.Module, SupportsLoRA, SupportsPP, MixtureOfExperts, SupportsEagle3
):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            # Multimodal weights are handled by the multimodal wrapper.
            "audio_tower.": None,
            "vision_tower.": None,
            "embed_audio.": None,
            "embed_vision.": None,
        },
        orig_to_new_prefix={
            # Gemma4ForConditionalGeneration already loads the text stack
            # from `model.language_model.*`. We reuse that same checkpoint
            # and adapter naming for the text-only Gemma4ForCausalLM path,
            # so LoRA keys from the conditional wrapper map onto `model.*`.
            "model.language_model.": "model.",
        },
    )
    # KV-shared layers only have q_proj, so qkv_proj packing applies to
    # the other layers.
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = _get_text_config(vllm_config.model_config.hf_config)
        quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = Gemma4Model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        self.logits_processor = LogitsProcessor(
            config.vocab_size,
            soft_cap=getattr(config, "final_logit_softcapping", None),
        )
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # --- MixtureOfExperts protocol ---
        self.moe_layers: list[nn.Module] = [
            layer.experts
            for layer in self.model.layers
            if not isinstance(layer, PPMissingLayer) and layer.experts is not None
        ]
        self.num_moe_layers = len(self.moe_layers)

        num_experts = config.num_experts if self.num_moe_layers else 0
        self.num_logical_experts = num_experts
        self.num_physical_experts = num_experts
        self.num_local_physical_experts = num_experts
        self.num_routed_experts = num_experts

        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_redundant_experts = 0

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_before_soft_cap(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        """compute_logits without the final soft-cap, for a sampler that
        applies it to the logits it keeps."""
        return self.logits_processor(self.lm_head, hidden_states, skip_soft_cap=True)

    def compute_allowed_argmax(
        self,
        hidden_states: torch.Tensor,
        row_ids: torch.Tensor,
        row_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(hidden_states, self.lm_head.weight.index_select(0, row_ids))
        soft_cap = self.logits_processor.soft_cap
        if soft_cap is not None:
            logits = logits / soft_cap
            logits = torch.tanh(logits)
            logits = logits * soft_cap
        logits.masked_fill_(~row_mask, -torch.inf)
        return row_ids[logits.argmax(dim=-1)], logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
