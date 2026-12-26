# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
from collections.abc import Iterable

import regex as re
import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3Config

from vllm import _custom_ops as ops
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding, get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    make_attention_sink,
)
from vllm.model_executor.utils import (
    copy_weight_,
    refill_derived,
)
from vllm.models.common.ops.draft_context_kv import (
    ContextKVWriter,
    shared_slot_mapping,
)
from vllm.multimodal.inputs import NestedTensors
from vllm.platforms import current_platform
from vllm.transformers_utils.config import set_default_rope_theta
from vllm.transformers_utils.repo_utils import get_hf_file_bytes
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)

from .qwen3 import Qwen3ForCausalLM, Qwen3MLP
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    get_draft_quant_config,
    map_draft_quant_config,
    maybe_prefix,
    process_eagle_weight,
)

logger = init_logger(__name__)


_SLIDING_ATTENTION = "sliding_attention"


def _is_mxfp8_linear(layer: nn.Module) -> bool:
    return isinstance(
        getattr(layer, "quant_config", None), ModelOptMxFp8Config
    ) and not isinstance(layer.quant_method, UnquantizedLinearMethod)


_QKV_PARAM = re.compile(
    r"^layers\.(\d+)\.self_attn\.qkv_proj\.(weight|weight_scale|bias)$"
)


def _load_context_kv_rows(
    param: torch.Tensor, loaded_weight: torch.Tensor, row_offset: int
) -> None:
    """Weight loader of the MXFP8 context K/V projection: one layer's K or V
    rows, at their offset in the stacked projection."""
    copy_weight_(
        param.data.narrow(0, row_offset, loaded_weight.shape[0]), loaded_weight
    )


def _dflash_layer_causal(config: Qwen3Config, layer_idx: int) -> bool:
    """Resolve explicit causality before falling back to legacy layer defaults."""
    is_causal = getattr(config, "is_causal", None)
    if is_causal is not None:
        return bool(is_causal)
    override = (getattr(config, "dflash_config", None) or {}).get("causal")
    if override is not None:
        return bool(override)
    layer_types = getattr(config, "layer_types", None)
    if not layer_types:
        return False
    return layer_types[layer_idx] == _SLIDING_ATTENTION


def dflash_has_any_non_causal(config: Qwen3Config) -> bool:
    """Whether the draft needs a non-causal-capable backend, resolved from config
    (config mirror of the model's `get_draft_attn_causal`, usable pre-build)."""
    return not all(
        _dflash_layer_causal(config, i) for i in range(config.num_hidden_layers)
    )


def dflash_has_any_sliding(config: Qwen3Config) -> bool:
    """Whether any draft layer uses sliding-window attention, resolved from config
    (config mirror of `_resolve_layer_attention`, usable pre-build)."""
    dflash_config = getattr(config, "dflash_config", None) or {}
    layer_types = getattr(config, "layer_types", None) or ()
    return bool(dflash_config.get("use_swa", False)) or (
        _SLIDING_ATTENTION in layer_types
    )


def _reads_raw_weights(projs: list[nn.Module]) -> bool:
    """Whether post-load `.weight` is plain (not quantized, not CPU-repacked)."""
    return not current_platform.is_cpu() and all(
        isinstance(p.quant_method, UnquantizedLinearMethod) for p in projs
    )


# The fused projections of a draft layer, by parent module, and their
# checkpoint shards (as in `packed_modules_mapping`).
_FUSED_PROJECTIONS = {
    "self_attn": tuple(Qwen3ForCausalLM.packed_modules_mapping["qkv_proj"]),
    "mlp": tuple(Qwen3ForCausalLM.packed_modules_mapping["gate_up_proj"]),
}


def _needs_separate_projections(
    quant_config: QuantizationConfig | None, prefix: str
) -> bool:
    """Whether draft layer `prefix` runs its q/k/v and gate/up shards as
    separate linears rather than one fused GEMM each.

    True when the shards of either fused projection have different formats
    (`get_linear_format`, e.g. ModelOpt MIXED_PRECISION with a recipe per
    projection), which one fused linear cannot hold. The decision is per layer,
    so both projections split together, which keeps the layer to two variants.
    Layers whose fused projections each have one format stay fused.
    """
    if quant_config is None:
        return False
    return any(
        len(
            {
                quant_config.get_linear_format(f"{prefix}.{module}.{shard}")
                for shard in shards
            }
        )
        > 1
        for module, shards in _FUSED_PROJECTIONS.items()
    )


class DFlashSeparateProjections(nn.Module):
    """A fused projection run as one column-parallel linear per checkpoint shard.

    Stands in for `QKVParallelLinear` / `MergedColumnParallelLinear` when the
    shards cannot share a GEMM (see `_needs_separate_projections`). The output
    is the shards' outputs concatenated, which is the fused layer's per-rank
    layout, and `load_weights` takes the stacked weights the fused layer would.
    """

    # Read by the context K/V path. The biases, if any, live in the shards.
    bias = None
    quant_method = None

    def __init__(self, shards: dict[str | int, tuple[str, ColumnParallelLinear]]):
        super().__init__()
        self.shard_names: dict[str | int, str] = {}
        for shard_id, (name, layer) in shards.items():
            self.add_module(name, layer)
            self.shard_names[shard_id] = name

    def shards(self, shard_ids: Iterable[str | int]) -> list[nn.Module]:
        return [getattr(self, self.shard_names[s]) for s in shard_ids]

    def forward_shards(
        self, x: torch.Tensor, shard_ids: Iterable[str | int]
    ) -> torch.Tensor:
        """The outputs of the given shards only, concatenated."""
        return torch.cat([shard(x)[0] for shard in self.shards(shard_ids)], dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.forward_shards(x, self.shard_names), None

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        for name, loaded_weight in weights:
            shard_id = getattr(loaded_weight, "shard_id", None)
            if shard_id not in self.shard_names:
                raise ValueError(
                    f"Expected one of the shards {list(self.shard_names)} for "
                    f"{name!r}, got shard id {shard_id!r}."
                )
            shard_name = self.shard_names[shard_id]
            shard = getattr(self, shard_name)
            tensors = dict(shard.named_parameters(recurse=False))
            tensors.update(shard.named_buffers(recurse=False))
            if name not in tensors:
                if name == "bias" and shard.bias is None:
                    continue  # as the fused layer skips it
                raise ValueError(
                    f"There is no parameter or buffer named {name!r} in "
                    f"{shard.prefix!r}. Its available tensors are: "
                    f"{sorted(tensors)}"
                )
            param = tensors[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            yield f"{shard_name}.{name}"


def _separate_qkv_proj(
    hidden_size: int,
    head_dim: int,
    total_num_heads: int,
    total_num_kv_heads: int,
    *,
    bias: bool,
    quant_config: QuantizationConfig | None,
    prefix: str,
) -> DFlashSeparateProjections:
    """q, k and v of attention `prefix` as separate linears, sharded as
    `QKVParallelLinear` shards them: with fewer KV heads than ranks, each KV
    head is replicated on `tp_size // total_num_kv_heads` ranks."""
    tp_rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()
    kv_replicas = max(1, tp_size // total_num_kv_heads)
    kv = (total_num_kv_heads, tp_rank // kv_replicas, tp_size // kv_replicas)
    shards = {"q": (total_num_heads, tp_rank, tp_size), "k": kv, "v": kv}
    return DFlashSeparateProjections(
        {
            shard_id: (
                f"{shard_id}_proj",
                ColumnParallelLinear(
                    hidden_size,
                    num_heads * head_dim,
                    bias=bias,
                    quant_config=quant_config,
                    prefix=f"{prefix}.{shard_id}_proj",
                    tp_rank=rank,
                    tp_size=size,
                ),
            )
            for shard_id, (num_heads, rank, size) in shards.items()
        }
    )


class DFlashSeparateGateUpMLP(nn.Module):
    """`Qwen3MLP` with gate and up as separate linears."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = DFlashSeparateProjections(
            {
                i: (
                    name,
                    ColumnParallelLinear(
                        hidden_size,
                        intermediate_size,
                        bias=False,
                        quant_config=quant_config,
                        prefix=f"{prefix}.{name}",
                    ),
                )
                for i, name in enumerate(_FUSED_PROJECTIONS["mlp"])
            }
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


def _get_dflash_fc_input_size(vllm_config: VllmConfig) -> int:
    spec_config = vllm_config.speculative_config
    assert spec_config is not None
    config = spec_config.draft_model_config.hf_config
    aux_layers = get_eagle3_aux_layers_from_config(spec_config)
    num_features_to_use = len(aux_layers) if aux_layers else config.num_hidden_layers
    target_hidden_size = (
        getattr(config, "target_hidden_size", None) or config.hidden_size
    )
    return target_hidden_size * num_features_to_use


def dflash_context_fc(
    input_size: int,
    output_size: int,
    quant_config: QuantizationConfig | None,
    prefix: str,
    params_dtype: torch.dtype | None = None,
) -> LinearBase:
    """The context projection `fc` (concatenated target aux states -> draft
    hidden). Every TP rank holds the same rows, so on ROCm with TP > 1 an
    unquantized fc is column-parallel: each rank loads and computes its slice of
    the output features, which are all-gathered. A quantized fc stays
    replicated, as its weight blocks need not align with the TP slices."""
    tp_size = get_tensor_model_parallel_world_size()
    if (
        current_platform.is_rocm()
        and quant_config is None
        and tp_size > 1
        and output_size % tp_size == 0
    ):
        return ColumnParallelLinear(
            input_size,
            output_size,
            bias=False,
            gather_output=True,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            return_bias=False,
        )
    return ReplicatedLinear(
        input_size,
        output_size,
        bias=False,
        params_dtype=params_dtype,
        quant_config=quant_config,
        prefix=prefix,
        return_bias=False,
    )


def _resolve_layer_attention(
    config: Qwen3Config, layer_idx: int
) -> tuple[int | None, bool]:
    """Resolve `(sliding_window, causal)` for one DFlash draft layer.

    +----------------------+-------------------------+--------------------------------+
    | Config               | `layer_type`          | *`causal`                    |
    +======================+=========================+================================+
    | `layer_types`      | SWA if `use_swa`      | True if `layer_types[i]=SWA` |
    |                      | else `layer_types[i]` | else False                     |
    +----------------------+-------------------------+--------------------------------+
    | `layer_types=None` | SWA                     | False                          |
    | + `use_swa=True`   |                         |                                |
    +----------------------+-------------------------+--------------------------------+
    | `layer_types=None` | Full                    | False                          |
    | + `use_swa=False`  |                         |                                |
    +----------------------+-------------------------+--------------------------------+
    * If `dflash_config.causal` is set, its value overrides `causal` for all layers.

    This is to support a varied ecosystem of checkpoints, including:
    - XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash (sets "use_swa", assumes non-causal)
    - z-lab/gemma-4-31B-it-DFlash (has mixed layer types, assumes causal only for SWA)
    - z-lab/Qwen3.5-9B-DFlash ("standard" DFlash, all full attn, assumes non-causal)
    """
    dflash_config = getattr(config, "dflash_config", None) or {}
    layer_types = getattr(config, "layer_types", None)
    use_swa = dflash_config.get("use_swa", False)

    any_sliding = False
    if layer_types is not None:
        num_sliding = sum(lt == _SLIDING_ATTENTION for lt in layer_types)
        any_sliding = num_sliding > 0

    # ``use_swa`` forces SWA on every layer, even an all-full ``layer_types``.
    if layer_types is None or (use_swa and not any_sliding):
        is_sliding = use_swa
    else:
        is_sliding = layer_types[layer_idx] == _SLIDING_ATTENTION

    sliding_window = None
    if is_sliding:
        sliding_window = dflash_config.get(
            "swa_window_size", getattr(config, "sliding_window", None)
        )
        if sliding_window is None:
            raise ValueError(
                "DFlash sliding attention requires a window size configured in "
                "dflash_config.swa_window_size or the top-level sliding_window."
            )

    return sliding_window, _dflash_layer_causal(config, layer_idx)


def dflash_qknorm_rope_kv_insert(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    eps: float,
    layer_name: LayerNameType,
) -> torch.Tensor:
    """Returns q after per-head QK RMSNorm and NeoX RoPE of `qkv`, also storing
    k/v into the layer's FlashInfer cache, in one `fused_qknorm_rope_cache`.

    A custom op so the slot mapping is read when it runs: read in the compiled
    forward, it is fixed at trace time, when the draft layers have none.
    """
    _, layer, kv_cache, slot_mapping = get_attention_context(
        _resolve_layer_name(layer_name)
    )
    head_dim, cache_dtype = layer.head_size, layer.kv_cache_dtype
    if slot_mapping is None or kv_cache.numel() == 0:  # no cache to write yet
        slot_mapping, cache_dtype = positions[:0], "auto"
        kv_cache = qkv.new_empty(1, layer.num_kv_heads, 1, 2 * head_dim)
    # FlashInfer's (blocks, heads, block_size, 2 * head_dim) cache.
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    q, _, _ = ops.fused_qknorm_rope_cache(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        slot_mapping,
        key_cache,
        value_cache,
        q_size // head_dim,
        layer.num_kv_heads,
        head_dim,
        cos_sin_cache.shape[-1],
        eps,
        kv_cache_dtype=cache_dtype,
        k_scale=layer._k_scale,
        v_scale=layer._v_scale,
    )
    return q


def dflash_qknorm_rope_kv_insert_fake(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    eps: float,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return qkv.new_empty(qkv.shape[0], q_size)


direct_register_custom_op(
    op_name="dflash_qknorm_rope_kv_insert",
    op_func=dflash_qknorm_rope_kv_insert,
    mutates_args=[],
    fake_impl=dflash_qknorm_rope_kv_insert_fake,
)


class DFlashQwen3Attention(nn.Module):
    """Attention for DFlash speculative decoding.

    Context KVs are pre-inserted into the KV cache before the forward pass.
    This layer handles only query tokens via standard attention.
    Adapted from Qwen3Attention."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_parameters: dict,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        attention_bias: bool = False,
        add_swa_attention_sink_bias: bool = False,
        v_scale: float | None = None,
        sliding_window: int | None = None,
        causal: bool = False,
        is_neox_style: bool = True,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_type: str = AttentionType.DECODER,
        query_pre_quantized: bool = False,
        separate_projections: bool = False,
    ) -> None:
        super().__init__()
        self.layer_name = prefix
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.v_scale = v_scale

        if separate_projections:
            self.qkv_proj = _separate_qkv_proj(
                hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=attention_bias,
                quant_config=quant_config,
                prefix=prefix,
            )
        else:
            self.qkv_proj = QKVParallelLinear(
                hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=attention_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=attention_bias,  # DFlash has o_proj bias when using attention bias
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=max_position,
            is_neox_style=is_neox_style,
            rope_parameters=rope_parameters,
        )

        self.attention_sink_bias = (
            make_attention_sink(self.num_heads) if add_swa_attention_sink_bias else None
        )

        self.sliding_window = sliding_window
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
            attn_type=attn_type,
            sinks=self.attention_sink_bias,
            query_pre_quantized=query_pre_quantized,
        )
        self.causal = causal
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx1x
            from vllm.v1.attention.backends.rocm_segmented_attn import (
                RocmSegmentedAttentionImpl,
            )

            if on_gfx1x() and isinstance(self.attn.impl, RocmSegmentedAttentionImpl):
                # Startup segmented tuning needs the draft's actual attention mode.
                # Causality is normally supplied later through attention metadata.
                self.attn.segmented_causal = causal
                speculative_config = get_current_vllm_config().speculative_config
                if (
                    speculative_config is not None
                    and speculative_config.num_speculative_tokens is not None
                ):
                    self.attn.segmented_query_limit = (
                        speculative_config.num_speculative_tokens + 1
                    )
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        # Set after loading (`DFlashQwen3Model._build_fused_kv_buffers`).
        self.fuse_qknorm_rope_kv_insert = False

    def can_fuse_qknorm_rope_kv_insert(self) -> bool:
        """Whether `dflash_qknorm_rope_kv_insert` implements this layer's QK norm,
        RoPE and KV cache write (the stock ops on a FlashInfer cache)."""
        attn, rope = self.attn, self.rotary_emb
        return (
            current_platform.is_cuda()
            and attn.attn_backend.get_name() == "FLASHINFER"
            and attn.kv_sharing_target_layer_name is None
            and attn.impl.dcp_world_size == 1
            and attn.kv_cache_dtype in ("auto", "bfloat16", "fp8", "fp8_e4m3")
            and self.v_scale is None
            and all(
                type(norm) is RMSNorm and norm.has_weight
                for norm in (self.q_norm, self.k_norm)
            )
            and isinstance(rope, RotaryEmbedding)
            and type(rope).forward_cuda is RotaryEmbedding.forward_cuda
            and rope.is_neox_style
            and rope.rotary_dim % 8 == 0
            and self.head_dim in (64, 128, 192, 256)
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """DFlash attention assumes that the KV cache is already populated
        with the context K/V from the target model's hidden states. This forward op
        computes attention for the query tokens only.
        See also: precompute_and_store_context_kv"""
        qkv, _ = self.qkv_proj(hidden_states)
        if self.fuse_qknorm_rope_kv_insert:
            q = torch.ops.vllm.dflash_qknorm_rope_kv_insert(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rotary_emb.cos_sin_cache,
                positions,
                self.q_size,
                self.q_norm.variance_epsilon,
                _encode_layer_name(self.attn.layer_name),
            )
            output, _ = self.o_proj(self.attn(q, None, None))
            return output
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # Per-head RMSNorm
        q_shape, k_shape = q.shape, k.shape
        q = self.q_norm(
            q.view(*q_shape[:-1], q_shape[-1] // self.head_dim, self.head_dim)
        ).view(q_shape)
        k = self.k_norm(
            k.view(*k_shape[:-1], k_shape[-1] // self.head_dim, self.head_dim)
        ).view(k_shape)

        q, k = self.rotary_emb(positions, q, k)

        if self.v_scale is not None:
            v = v * self.v_scale
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class DFlashQwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config: Qwen3Config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        set_default_rope_theta(config, default_theta=1000000)
        attn_type = AttentionType.DECODER

        # DFlash drafts store the sink-bias flag inside dflash_config; fall back
        # to the top-level attribute used by other (e.g. MiMo) configs.
        dflash_config = getattr(config, "dflash_config", None) or {}
        add_swa_attention_sink_bias = dflash_config.get(
            "attention_sink_bias",
            getattr(config, "add_swa_attention_sink_bias", False),
        )

        # Resolve this layer's attention mode (full vs sliding window, causal vs
        # non-causal) from the draft config.
        sliding_window, causal = _resolve_layer_attention(config, layer_idx)

        # RoPE layout. The rotation applies to the draft's own Q/K, so this is
        # fixed by how the head was distilled, not by the target: a neox-trained
        # head on an interleaved target still needs neox. A mismatch is silent --
        # acceptance collapses and nothing errors -- so a checkpoint that was
        # distilled the other way has to say so here.
        is_neox_style = getattr(config, "is_neox_style", True)

        separate_projections = _needs_separate_projections(quant_config, prefix)
        self.separate_projections = separate_projections
        self.self_attn = DFlashQwen3Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            max_position=config.max_position_embeddings,
            num_kv_heads=config.num_key_value_heads,
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=getattr(config, "attention_bias", False),
            add_swa_attention_sink_bias=add_swa_attention_sink_bias,
            v_scale=dflash_config.get("attention_value_scale"),
            sliding_window=sliding_window,
            causal=causal,
            is_neox_style=is_neox_style,
            head_dim=getattr(config, "head_dim", None),
            cache_config=cache_config,
            quant_config=quant_config,
            rope_parameters=config.rope_parameters,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
            separate_projections=separate_projections,
        )
        mlp_cls = DFlashSeparateGateUpMLP if separate_projections else Qwen3MLP
        self.mlp = mlp_cls(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        else:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile
class DFlashQwen3Model(nn.Module):
    decoder_layer_cls = DFlashQwen3DecoderLayer
    # Set after loading (`_build_fused_kv_buffers`).
    _fused_context_kv_writer: ContextKVWriter | None = None

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_regex={
            # Match a complete module name, including bare names and trailing
            # wildcards in quantization configs, but not e.g. midlayer_extra.
            re.compile(r"(?<![A-Za-z0-9_])midlayer(?=\.|\*|$)"): "layers.0",
            # Muse-Glimmer-30B-assistant names the aux-hidden-state encoder
            # `encoder.fc` / `encoder.output_norm_enc`; this head calls them
            # `fc` / `hidden_norm`. Same tensors and shapes, different names.
            re.compile(r"(?<![A-Za-z0-9_])encoder\.output_norm_enc(?=\.|\*|$)"): (
                "hidden_norm"
            ),
            re.compile(r"(?<![A-Za-z0-9_])encoder\.fc(?=\.|\*|$)"): "fc",
        },
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        },
    )
    # Maps module paths in the draft checkpoint's quantization exclusions to
    # this model's module paths.
    quant_config_mapper: WeightsMapper | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        # derived from the weights after loading, refilled in place on reloads
        self._fused_kv_weight: torch.Tensor | None = None
        self._fused_kv_bias: torch.Tensor | None = None
        self._k_norm_weights: torch.Tensor
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.config = speculative_config.draft_model_config.hf_config
        self.vocab_size = self.config.vocab_size
        self.quant_config = get_draft_quant_config(vllm_config)
        if self.quant_config is not None and self.quant_config_mapper is not None:
            self.quant_config.apply_vllm_mapper(self.quant_config_mapper)
        map_draft_quant_config(
            self.quant_config,
            self.hf_to_vllm_mapper,
            prefix,
            start_layer_id,
            self.config.num_hidden_layers,
        )

        drafter_config = getattr(self.config, "eagle_config", {})
        drafter_config.update(getattr(self.config, "dflash_config", {}))

        self.use_aux_hidden_state = drafter_config.get(
            "use_aux_hidden_state",
            getattr(self.config, "use_aux_hidden_state", True),
        )

        current_vllm_config = get_current_vllm_config()

        self.embed_tokens = VocabParallelEmbedding(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        # Masked query slots are fed to the draft as `mask_token_id`. Most DFlash
        # checkpoints will have the mask embedding in the vocabulary embedding table
        # at that slot id. Some checkpoints (XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash) ship
        # with a separate mask embedding tensor to use instead. When present, we load it
        # and substitute it for embed_tokens[mask_token_id] when computing embeddings.
        self.mask_token_id = drafter_config.get(
            "mask_token_id", getattr(self.config, "mask_token_id", None)
        )
        self.mask_embedding = nn.Parameter(
            torch.zeros(self.config.hidden_size, dtype=vllm_config.model_config.dtype),
            requires_grad=False,
        )
        self.has_separate_mask_embedding = False

        self.layers = nn.ModuleList(
            [
                self.decoder_layer_cls(
                    current_vllm_config,
                    config=self.config,
                    layer_idx=layer_idx,
                    cache_config=current_vllm_config.cache_config,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, f"layers.{layer_idx + start_layer_id}"),
                )
                for layer_idx in range(self.config.num_hidden_layers)
            ]
        )
        if self.use_aux_hidden_state:
            self.fc = dflash_context_fc(
                _get_dflash_fc_input_size(vllm_config),
                self.config.hidden_size,
                self.quant_config,
                maybe_prefix(prefix, "fc"),
                params_dtype=vllm_config.model_config.dtype,
            )
        # getattr: subclasses may build layers that do not set this.
        num_separate = sum(
            getattr(layer, "separate_projections", False) for layer in self.layers
        )
        if num_separate:
            logger.info(
                "DFlash draft model: %d of %d layers run q/k/v and gate/up as "
                "separate linears, since the shards of a fused projection have "
                "different quantization formats.",
                num_separate,
                len(self.layers),
            )
        self.hidden_norm = RMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
        )
        self.norm = RMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
        )
        layers_attn = [getattr(layer, "self_attn", None) for layer in self.layers]
        self._context_kv_proj: ReplicatedLinear | None = None
        if all(_is_mxfp8_linear(getattr(a, "qkv_proj", None)) for a in layers_attn):
            self._context_kv_proj = self._make_mxfp8_context_kv_proj(layers_attn)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        # A shared target embedding may be wider (Ergo embeds in fp32).
        embeds = self.embed_tokens(input_ids).to(self.mask_embedding.dtype)
        if self.has_separate_mask_embedding and self.mask_token_id is not None:
            # Replace masked slots with the dedicated mask embedding.
            is_mask = (input_ids == self.mask_token_id).unsqueeze(-1)
            embeds = torch.where(is_mask, self.mask_embedding.to(embeds.dtype), embeds)
        return embeds

    def _build_context_kv_buffers(
        self,
        layers_attn: list[nn.Module],
        has_bias: bool,
    ) -> None:
        self._hidden_norm_weight = self.hidden_norm.weight.data
        self._context_qkv_projs = [a.qkv_proj for a in layers_attn]
        self._context_q_sizes = [a.q_size for a in layers_attn]

        # Quantized linear weights may use packed storage that cannot be
        # consumed by F.linear; then each projection runs through its quant
        # method (or the MXFP8 context projection, when there is one) and the
        # fused buffers stay None.
        kv_weight = kv_bias = None
        if _reads_raw_weights(self._context_qkv_projs):
            # KV projection weights: [num_layers * 2 * kv_size, hidden_size]
            kv_weights = [a.qkv_proj.weight[a.q_size :] for a in layers_attn]
            kv_weight = torch.cat(kv_weights, dim=0)
            if has_bias:
                kv_biases = [a.qkv_proj.bias[a.q_size :] for a in layers_attn]
                kv_bias = torch.cat(kv_biases, dim=0)
        refill_derived(self, "_fused_kv_weight", kv_weight)
        refill_derived(self, "_fused_kv_bias", kv_bias)

        # K-norm weights stacked into one contiguous [num_layers, head_dim]
        # tensor so the per-layer K-norm runs as a single grouped kernel.
        k_norm = torch.stack([a.k_norm.weight.data for a in layers_attn], dim=0)
        refill_derived(self, "_k_norm_weights", k_norm.contiguous())

    def _make_mxfp8_context_kv_proj(
        self, layers_attn: list[nn.Module]
    ) -> ReplicatedLinear:
        """One MXFP8 GEMM over the K/V rows of every layer's QKV projection.

        MXFP8 block scales are per output row, so it holds the K/V rows of the
        checkpoint's weights and scales as-is. They are loaded from the
        checkpoint's K/V tensors (`load_weights`), so the projection goes
        through post-load processing and weight reloads like any other layer.
        """
        first = layers_attn[0].qkv_proj
        proj = ReplicatedLinear(
            first.input_size,
            sum(2 * a.kv_size for a in layers_attn),
            bias=first.bias is not None,
            params_dtype=first.params_dtype,
            quant_config=first.quant_config,
            prefix=first.prefix,
            return_bias=False,
            disable_tp=True,  # holds this rank's K/V rows
        )
        for param in proj.parameters():
            param.weight_loader = _load_context_kv_rows
        offsets = [0]
        for a in layers_attn:
            offsets.append(offsets[-1] + 2 * a.kv_size)
        self._context_kv_offsets = offsets
        return proj

    def _load_context_kv(
        self, layer_idx: int, shard_id: str, param_name: str, weight: torch.Tensor
    ) -> None:
        """Load this rank's rows of a layer's K or V checkpoint tensor into the
        MXFP8 context projection, sharded as the layer's QKV projection does."""
        assert self._context_kv_proj is not None
        attn = self.layers[layer_idx].self_attn
        qkv = attn.qkv_proj
        rank = qkv.tp_rank // qkv.num_kv_head_replicas
        rows = weight.narrow(0, rank * attn.kv_size, attn.kv_size)
        offset = self._context_kv_offsets[layer_idx]
        if shard_id == "v":
            offset += attn.kv_size
        param = getattr(self._context_kv_proj, param_name)
        param.weight_loader(param, rows, offset)

    def _build_fused_kv_buffers(self) -> None:
        """Build fused weight buffers for precompute_and_store_context_kv.

        Must be called after weights are loaded. Stacks the KV-projection
        weights, K-norm weights, and RoPE parameters from every attention
        layer so that precompute_and_store_context_kv can run one fused
        GEMM for all layers at once. Also aliases the weight of the hidden_norm.
        """
        layers_attn = [layer.self_attn for layer in self.layers]
        attn0 = layers_attn[0]
        has_bias = attn0.qkv_proj.bias is not None

        self._build_context_kv_buffers(layers_attn, has_bias)

        # RoPE parameters
        self._rope_head_size = attn0.rotary_emb.head_size
        self._rope_cos_sin_cache = attn0.rotary_emb.cos_sin_cache
        self._rope_is_neox = attn0.rotary_emb.is_neox_style
        # Validation that RoPE params are the same across all layers
        for attn in layers_attn[1:]:
            assert (
                attn.rotary_emb.head_size == self._rope_head_size
                and attn.rotary_emb.is_neox_style == self._rope_is_neox
            ), "All layers must have the same RoPE parameters for DFlash precomputation"

        # Layer metadata
        self._num_attn_layers = len(layers_attn)
        self._kv_size = attn0.kv_size
        self._head_dim = attn0.head_dim
        self._num_kv_heads = attn0.num_kv_heads
        self._rms_norm_eps = attn0.q_norm.variance_epsilon
        # Validation that all layers have the same attention config
        for attn in layers_attn[1:]:
            assert (
                attn.kv_size == self._kv_size
                and attn.head_dim == self._head_dim
                and attn.num_kv_heads == self._num_kv_heads
                and attn.q_norm.variance_epsilon == self._rms_norm_eps
            ), "All layers must have the same attn config for DFlash precomputation"

        # References to inner Attention layers for direct cache writes
        self._attn_layers = [layer.self_attn.attn for layer in self.layers]

        # The fused QK-norm/RoPE/KV-write kernels, where they implement the
        # stock ops: per layer, and for the context chain below unless a
        # subclass changes it.
        for attn in layers_attn:
            if isinstance(attn, DFlashQwen3Attention):
                attn.fuse_qknorm_rope_kv_insert = attn.can_fuse_qknorm_rope_kv_insert()
        cls, base = type(self), DFlashQwen3Model
        fuse_context = (
            cls._project_context_kv is base._project_context_kv
            and cls._normalize_context_k is base._normalize_context_k
            and cls._apply_context_rope is base._apply_context_rope
            and all(
                getattr(attn, "fuse_qknorm_rope_kv_insert", False)
                for attn in layers_attn
            )
            and all(a.rotary_emb.rotary_dim == self._head_dim for a in layers_attn)
            and len({attn.attn.kv_cache_dtype for attn in layers_attn}) == 1
        )
        self._fused_context_kv_writer = ContextKVWriter() if fuse_context else None

    def context_kv_modules(self) -> list[nn.Module]:
        """The modules whose weights the context K/V path (`combine_hidden_states`
        and `precompute_and_store_context_kv`) reads once loaded. A subclass that
        changes that path must override this."""
        modules: list[nn.Module] = [self.hidden_norm, *self._attn_layers]
        if self.use_aux_hidden_state:
            modules.append(self.fc)
        if self._fused_kv_weight is None:  # e.g. quantized: no fused K/V copy
            if self._context_kv_proj is not None:
                modules.append(self._context_kv_proj)
            else:
                for proj in self._context_qkv_projs:
                    if isinstance(proj, DFlashSeparateProjections):
                        modules.extend(proj.shards(("k", "v")))  # q is not read
                    else:
                        modules.append(proj)
        return modules

    def _normalize_context_states(self, context_states: torch.Tensor) -> torch.Tensor:
        normed_context_states = torch.empty_like(context_states)
        ops.rms_norm(
            normed_context_states,
            context_states,
            self._hidden_norm_weight,
            self._rms_norm_eps,
        )
        return normed_context_states

    def _project_context_kv_token_major(
        self,
        context_states: torch.Tensor,
        num_ctx: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> torch.Tensor:
        """Context K/V of every layer, `[num_ctx, L, 2, nkv, hd]`."""
        # --- Fused KV projection (one GEMM for all layers) ---
        normed_context_states = self._normalize_context_states(context_states)
        if self._fused_kv_weight is not None:
            all_kv_flat = F.linear(
                normed_context_states, self._fused_kv_weight, self._fused_kv_bias
            )
            all_kv = all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
        elif self._context_kv_proj is not None:
            all_kv = self._context_kv_proj(normed_context_states).view(
                num_ctx, num_layers, 2, num_kv_heads, head_dim
            )
        else:
            layer_kv = []
            for proj, q_size in zip(
                self._context_qkv_projs, self._context_q_sizes, strict=True
            ):
                if isinstance(proj, DFlashSeparateProjections):
                    kv = proj.forward_shards(normed_context_states, ("k", "v"))
                else:
                    kv = proj(normed_context_states)[0][:, q_size:]
                layer_kv.append(kv.view(num_ctx, 2, num_kv_heads, head_dim))
            all_kv = torch.stack(layer_kv, dim=1)
        return all_kv

    def _project_context_kv(
        self,
        context_states: torch.Tensor,
        num_ctx: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        all_kv = self._project_context_kv_token_major(
            context_states, num_ctx, num_layers, num_kv_heads, head_dim
        )
        # Single contiguous copy that separates K/V and transposes to
        # layer-major layout. Result: [2, L, num_ctx, nkv, hd] contiguous.
        # Indexing dim-0 gives contiguous [L, num_ctx, nkv, hd] for K and V.
        all_kv = all_kv.permute(2, 1, 0, 3, 4).contiguous()
        all_k = all_kv[0]  # [L, num_ctx, nkv, hd], contiguous
        all_v = all_kv[1]  # [L, num_ctx, nkv, hd], contiguous
        return all_k, all_v

    def _apply_context_rope(
        self, all_k: torch.Tensor, context_positions: torch.Tensor
    ) -> None:
        """Apply RoPE in place to the context K of every layer, one fused call."""
        num_layers, num_ctx = all_k.shape[:2]
        # View as [L * num_ctx, kv] so RoPE sees one big batch (no copy).
        # In-place RoPE: pass K as the "query" arg with key=None.
        all_k_flat = all_k.view(num_layers * num_ctx, -1)
        cos_sin_cache = self._rope_cos_sin_cache
        if cos_sin_cache.dtype != all_k_flat.dtype:
            cos_sin_cache = cos_sin_cache.to(dtype=all_k_flat.dtype)
        ops.rotary_embedding(
            context_positions.repeat(num_layers),
            all_k_flat,
            None,
            self._rope_head_size,
            cos_sin_cache,
            self._rope_is_neox,
        )

    def _normalize_context_k(self, all_k: torch.Tensor) -> torch.Tensor:
        # --- Grouped RMSNorm K across all layers ([L, num_ctx, nkv, hd]) ---
        # The weight is selected per layer by the outermost (layer) index.
        all_k_normed = torch.empty_like(all_k)
        ops.rms_norm(
            all_k_normed,
            all_k,
            self._k_norm_weights,
            self._rms_norm_eps,
        )
        return all_k_normed

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        """Precompute K/V for context states write them into each layer's KV cache.

        Input context states are projected to K/V, normed, and have RoPE applied.
        Since the context shape is different than the query shape, we can't rely on the
        regular forward pass to apply torch.compile and CUDA graphs to this section.
        As such, this function is optimized to minimize the number of torch ops present:
        we use fused vLLM kernels for RMSNorm and RoPE, fuse the GEMM into one
        large projection, and avoid cloning buffers (with .contiguous()) where possible.

        When context_slot_mapping is None (e.g. during dummy_run) only
        the computation runs, and no K/V is written to cache.
        """
        num_ctx = context_states.shape[0]
        L = self._num_attn_layers
        hd = self._head_dim
        nkv = self._num_kv_heads

        writer = self._fused_context_kv_writer
        slots = shared_slot_mapping(context_slot_mapping)
        if (
            writer is not None
            and slots is not None
            and context_states.dtype == torch.bfloat16
        ):
            # One launch for every layer's K norm, RoPE and cache insert.
            all_kv = self._project_context_kv_token_major(
                context_states, num_ctx, L, nkv, hd
            )
            writer(
                self._attn_layers,
                all_kv,
                self._k_norm_weights,
                context_positions,
                self._rope_cos_sin_cache.to(all_kv.dtype),
                slots,
                self._rms_norm_eps,
            )
            return

        all_k, all_v = self._project_context_kv(context_states, num_ctx, L, nkv, hd)
        all_k_normed = self._normalize_context_k(all_k)

        self._apply_context_rope(all_k_normed, context_positions)

        if context_slot_mapping is None:
            return

        v_scale = getattr(self.layers[0].self_attn, "v_scale", None)
        if v_scale is not None:
            all_v.mul_(v_scale)

        # --- Per-layer cache insert ---
        all_k_final = all_k_normed.view(L, num_ctx, nkv, hd)
        per_layer = isinstance(context_slot_mapping, (list, tuple))
        for i in range(L):
            slot_mapping = (
                context_slot_mapping[i] if per_layer else context_slot_mapping
            )
            if slot_mapping is None:
                continue  # dummy run: skip cache ops
            attn = self._attn_layers[i]
            kv_cache = attn.kv_cache
            attn.impl.do_kv_cache_update(
                attn,
                all_k_final[i],
                all_v[i],
                kv_cache,
                slot_mapping,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)

        hidden_states = input_embeds

        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        proj = self._context_kv_proj
        if proj is not None:
            weights = self._tee_context_kv(weights)
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if proj is not None:
            loaded |= {
                f"_context_kv_proj.{name}" for name, _ in proj.named_parameters()
            }
        return loaded

    def _tee_context_kv(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        for name, weight in weights:
            mapped = self.hf_to_vllm_mapper._map_name_with_shard(name)
            if mapped is not None and mapped[1] in ("k", "v"):
                match = _QKV_PARAM.match(mapped[0])
                if match is not None:
                    self._load_context_kv(
                        int(match[1]), str(mapped[1]), match[2], weight
                    )
            yield name, weight


class DFlashQwen3ForCausalLM(Qwen3ForCausalLM):
    # The speculator this is a draft model of (see SpeculativeDraftModel).
    speculator_config_class = DFlashSpeculatorConfig

    model_cls = DFlashQwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.draft_model_config = speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        if getattr(self.config, "draft_vocab_size", None) is None:
            self.config.draft_vocab_size = getattr(self.config, "vocab_size", None)
        target_layer_num = vllm_config.model_config.get_total_num_hidden_layers()
        self.model = self.model_cls(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            start_layer_id=target_layer_num,
        )

        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.lm_head = ParallelLMHead(
            self.config.draft_vocab_size,
            self.config.hidden_size,
            quant_config=(
                get_draft_quant_config(vllm_config)
                if getattr(self.config, "has_own_lm_head", False)
                else None
            ),
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            self.config.draft_vocab_size, scale=logit_scale
        )
        target_vocab_size = vllm_config.model_config.get_vocab_size()
        if self.config.draft_vocab_size != target_vocab_size:
            self.draft_id_to_target_id = nn.Parameter(
                torch.zeros(self.config.draft_vocab_size, dtype=torch.long),
                requires_grad=False,
            )
        else:
            self.draft_id_to_target_id = None

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: NestedTensors | None = None,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.attn.layer_name for layer in self.model.layers]

    def get_draft_attn_causal(self) -> list[bool]:
        """Per-layer attention causality, aligned with
        get_draft_kv_cache_layer_names."""
        return [layer.self_attn.causal for layer in self.model.layers]

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if self.draft_id_to_target_id is None:
            return logits

        base = torch.arange(self.config.draft_vocab_size, device=logits.device)
        targets = base + self.draft_id_to_target_id
        logits_new = logits.new_full(
            (logits.shape[0], self.config.vocab_size),
            float("-inf"),
        )
        logits_new[:, targets] = logits
        return logits_new

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        """Precompute projected + RoPE'd K/V and write to cache."""
        self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mapping
        )

    def context_kv_modules(self) -> list[nn.Module]:
        """The modules whose weights `combine_hidden_states` and
        `precompute_and_store_context_kv` read once loaded. With
        `SpeculativeConfig.prefill_context_kv_only`, the other draft weights
        are freed (see `DFlashSpeculator.free_unused_weights`)."""
        return self.model.context_kv_modules()

    def combine_hidden_states(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if not self.model.use_aux_hidden_state:
            return hidden_states
        needs_squeeze = hidden_states.dim() == 1
        if needs_squeeze:
            hidden_states = hidden_states.unsqueeze(0)
        expected = self.model.fc.input_size
        if hidden_states.shape[-1] != expected:
            raise ValueError(
                f"DFlash drafter expects {expected} concatenated aux hidden "
                f"features but received {hidden_states.shape[-1]}. This usually "
                "means the draft model's target_layer_ids reference layers that "
                "do not exist in the target model (incompatible draft/target pair)."
            )
        # The target may keep its residual stream in FP32 (e.g. Muse Spark).
        result = self.model.fc(hidden_states.to(self.model.fc.params_dtype))
        if needs_squeeze:
            result = result.squeeze(0)
        return result

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        model_weights = {}
        includes_draft_id_mapping = False
        includes_embed_tokens = False
        for name, loaded_weight in weights:
            assert "mask_hidden" not in name, (
                "DFlash embeds masked slots via mask_token_id (optionally "
                "overridden by a mask_embedding.pt file); it should not ship a "
                "mask_hidden weight."
            )
            if "t2d" in name:
                continue
            if "d2t" in name:
                name = name.replace("d2t", "draft_id_to_target_id")
                includes_draft_id_mapping = True
            elif "lm_head" not in name:
                name = "model." + name
            if "embed_tokens" in name:
                includes_embed_tokens = True
            model_weights[name] = loaded_weight
            process_eagle_weight(self, name)

        # Route the separately-trained mask embedding (if shipped) through the
        # standard weight loader alongside the rest of the draft weights.
        mask_embedding = self._read_mask_embedding()
        if mask_embedding is not None:
            model_weights["model.mask_embedding"] = mask_embedding
            self.model.has_separate_mask_embedding = True

        orig_to_new_substr: dict[str, None] = {}
        if not includes_draft_id_mapping:
            orig_to_new_substr["draft_id_to_target_id"] = None
        if not includes_embed_tokens:
            orig_to_new_substr["embed_tokens"] = None
        if not self.model.use_aux_hidden_state:
            orig_to_new_substr["fc."] = None
        if not self.model.has_separate_mask_embedding:
            orig_to_new_substr["mask_embedding"] = None
        mapper = WeightsMapper(orig_to_new_substr=orig_to_new_substr)
        loader = AutoWeightsLoader(self)
        loader.load_weights(model_weights.items(), mapper=mapper)

    def process_weights_after_loading(self) -> None:
        self.model._build_fused_kv_buffers()

    def _read_mask_embedding(self) -> torch.Tensor | None:
        """Checks for an override mask embedding in `mask_embedding.pt` and returns it.

        Some checkpoints ship a separately-trained mask embedding for the mask token,
        which we use to overwrite the embedding for `mask_token_id`. This helper
        checks for the file, loads the pytorch tensor, and returns the embedding to use.

        Returns None if the override file is not present.
        """
        mask_token_id = self.model.mask_token_id
        if mask_token_id is None:
            return None

        MASK_EMBEDDING_FILENAME = "mask_embedding.pt"
        data = get_hf_file_bytes(
            MASK_EMBEDDING_FILENAME,
            self.draft_model_config.model,
            self.draft_model_config.revision,
        )
        if data is None:
            return None

        state = torch.load(io.BytesIO(data), weights_only=True)
        if isinstance(state, dict):
            if state.get("mask_token_id", mask_token_id) != mask_token_id:
                raise ValueError(
                    f"{MASK_EMBEDDING_FILENAME} mask_token_id does not match "
                    f"dflash_config.mask_token_id ({mask_token_id}). "
                    f"Got {state.get('mask_token_id')}."
                )
            state = state["embedding"]

        logger.info(
            "Loaded DFlash mask embedding for mask_token_id %s from %s",
            mask_token_id,
            MASK_EMBEDDING_FILENAME,
        )
        return state.reshape(-1)
