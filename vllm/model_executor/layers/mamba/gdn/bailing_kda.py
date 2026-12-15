# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi Delta Attention for Bailing MoE V3."""

from typing import Any

import torch
import torch.nn as nn
from einops import rearrange
from transformers.configuration_utils import PreTrainedConfig

from vllm.config import (
    CacheConfig,
    ModelConfig,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    _make_fused_conv1d_weight_loader,
    a_log_weight_loader,
)
from vllm.model_executor.layers.mamba.kda_checkpoint import (
    FlashKDAPrefillCheckpointExporter,
    TritonKDACheckpointSpec,
    get_triton_kda_checkpoint_buffer,
    kda_prefill_checkpoint_alignment,
    reserve_triton_kda_checkpoint_buffer,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    create_conv_temporal_state_spec,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops import kda
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
)
from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import refill_derived, set_weight_attrs
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.kda import (
    FusedRMSNormGated,
    chunk_kda,
    fused_kda_gate,
)
from vllm.utils.flashinfer import (
    flashinfer_fused_kda_decode,
    flashinfer_packed_fused_kda_decode,
    has_flashinfer_fused_kda_decode,
    has_flashinfer_packed_fused_kda_decode,
)
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

logger = init_logger(__name__)


def resolve_bailing_kda_prefill_backend(
    backend: str, head_dim: int, dtype: torch.dtype, lower_bound: float | None
) -> str:
    if backend == "triton":
        return backend
    if backend not in ("auto", "flashkda"):
        raise ValueError(f"Unsupported Bailing V3 KDA prefill backend: {backend}")
    capability = (
        current_platform.get_device_capability() if current_platform.is_cuda() else None
    )
    if (
        capability is not None
        and capability.major in (9, 10, 12)
        and head_dim == 128
        and dtype == torch.bfloat16
        and lower_bound is not None
        and -5.0 <= lower_bound < 0
    ):
        try:
            import vllm._flashkda_C  # noqa: F401
        except (ImportError, OSError) as exc:
            if backend == "flashkda":
                raise RuntimeError("Failed to load vllm._flashkda_C") from exc
            logger.warning_once("FlashKDA unavailable, using Triton: %s", exc)
        else:
            return "flashkda"
    if backend == "flashkda":
        raise ValueError(
            "Bailing V3 FlashKDA requires SM90/SM10x/SM12x, bfloat16, "
            "head_dim=128 and a gate lower bound in [-5, 0)."
        )
    return "triton"


def bailing_v3_kda_attention(
    mixed_qkv: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: str,
    output_gate: torch.Tensor | None = None,
) -> None:
    """Run Bailing V3's KDA state update outside the compiled graph."""
    forward_context: ForwardContext = get_forward_context()
    layer = forward_context.no_compile_layers[layer_name]
    layer._forward(mixed_qkv, raw_g, raw_beta, core_attn_out, output_gate)


direct_register_custom_op(
    op_name="bailing_v3_kda_attention",
    op_func=bailing_v3_kda_attention,
    mutates_args=["core_attn_out"],
)


def _load_a_log(param: torch.nn.Parameter, loaded_weight: torch.Tensor) -> None:
    # Preserve Bailing's [1, 1, H, 1] parameter layout across checkpoint formats.
    a_log_weight_loader(0)(param.view(-1), loaded_weight)


# --8<-- [start:bailing_moe_v3_kimi_delta_attention]
@PluggableLayer.register("bailing_moe_v3_kimi_delta_attention")
class BailingMoeV3KimiDeltaAttention(PluggableLayer, MambaBase):
    # --8<-- [end:bailing_moe_v3_kimi_delta_attention]

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MambaSpec:
        spec = super().get_kv_cache_spec(vllm_config)
        # The conv state is `Q | K | V`, each this rank's projection.
        size = self.num_heads * self.head_dim // self.tp_size
        return create_conv_temporal_state_spec(spec, {"q": size, "k": size, "v": size})

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_dtype(
        self,
    ) -> tuple[torch.dtype, torch.dtype]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("model_config and cache_config must be set")
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype
        )

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp_size,
            self.num_heads,
            self.head_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_speculative_tokens,
        )

    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        layer_id: int = 0,
        prefix: str = "attention",
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        num_speculative_tokens: int = 0,
    ) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.local_num_heads = self.num_heads // self.tp_size
        self.conv_size = config.short_conv_kernel_size
        self.layer_id = layer_id
        self.prefix = prefix
        self.model_config = model_config
        self.cache_config = cache_config
        self.num_speculative_tokens = num_speculative_tokens
        self.lower_bound = (
            getattr(config, "kda_lower_bound", -5.0)
            if getattr(config, "kda_safe_gate", True)
            else None
        )
        if not getattr(config, "no_kda_lora", False):
            raise ValueError("BailingMoeV3 KDA currently expects no_kda_lora=True")

        projection_size = self.head_dim * self.num_heads
        self.projection_size_per_partition = projection_size // self.tp_size
        self.separate_b_proj = (
            isinstance(quant_config, Fp8Config)
            and quant_config.weight_block_size is not None
            and is_layer_skipped(
                prefix=f"{prefix}.b_proj",
                ignored_layers=quant_config.ignored_layers,
                fused_mapping=quant_config.packed_modules_mapping,
                match_mode=quant_config.ignored_layers_match_mode,
            )
        )
        self.qkv_proj: MergedColumnParallelLinear | None
        self.b_proj: ColumnParallelLinear | None
        self.qkvb_proj: MergedColumnParallelLinear | None
        if self.separate_b_proj:
            self.qkv_proj = MergedColumnParallelLinear(
                self.hidden_size,
                [projection_size, projection_size, projection_size],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
            self.b_proj = ColumnParallelLinear(
                self.hidden_size,
                self.num_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.b_proj",
            )
            self.qkvb_proj = None
        else:
            self.qkvb_proj = MergedColumnParallelLinear(
                self.hidden_size,
                [projection_size, projection_size, projection_size, self.num_heads],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkvb_proj",
            )
            self.qkv_proj = None
            self.b_proj = None
        self.f_proj = ColumnParallelLinear(
            self.hidden_size,
            projection_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.f_proj",
        )
        self.dt_bias = nn.Parameter(
            torch.empty(projection_size // self.tp_size, dtype=torch.float32)
        )
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        self.conv1d = ColumnParallelLinear(
            self.conv_size,
            3 * projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.conv1d",
        )
        weight = self.conv1d.get_parameter("weight")
        weight.data = weight.data.unsqueeze(1)
        delattr(weight, "weight_loader")
        set_weight_attrs(
            weight,
            {
                "weight_loader": _make_fused_conv1d_weight_loader(
                    [projection_size] * 3, self.tp_size, self.conv1d.tp_rank
                )
            },
        )

        self.A_log = nn.Parameter(
            torch.empty(1, 1, self.local_num_heads, 1, dtype=torch.float32)
        )
        set_weight_attrs(self.A_log, {"weight_loader": _load_a_log})

        self.g_proj = ColumnParallelLinear(
            self.hidden_size,
            projection_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.g_proj",
        )
        self.o_norm = FusedRMSNormGated(
            self.head_dim, eps=config.rms_norm_eps, activation="sigmoid"
        )
        self.o_proj = RowParallelLinear(
            projection_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        vllm_config = get_current_vllm_config()
        scatter_states.register_warmup(
            state_shape=self.get_state_shape()[1],
            state_dtype=self.get_state_dtype()[1],
            indices_dtype=torch.int32,
            max_num_tokens=vllm_config.scheduler_config.max_num_seqs,
        )
        self._checkpoint_exporter = FlashKDAPrefillCheckpointExporter(
            state_len=self.conv_size - 1
        )
        extra = vllm_config.additional_config
        extra = extra if isinstance(extra, dict) else {}
        self.kda_decode_backend = self._resolve_decode_backend(
            extra.get("kda_decode_backend", "auto")
        )
        self._fi_conv_weight: torch.Tensor | None = None
        self._fi_norm_weight: torch.Tensor | None = None
        self.kda_prefill_backend = resolve_bailing_kda_prefill_backend(
            extra.get("kda_prefill_backend", "auto"),
            self.head_dim,
            self.f_proj.params_dtype,
            self.lower_bound,
        )
        logger.info_once(
            "Bailing V3 KDA prefill=%s, decode=%s",
            self.kda_prefill_backend,
            self.kda_decode_backend,
        )
        self._triton_checkpoint_spec: TritonKDACheckpointSpec | None = None
        self._flashkda_buffer_specs: (
            tuple[tuple[tuple[int, ...], torch.dtype], ...] | None
        ) = None
        if self.kda_prefill_backend == "flashkda":
            scheduler = vllm_config.scheduler_config
            n = scheduler.max_num_seqs
            h, d = self.local_num_heads, self.head_dim
            size = torch.ops._flashkda_C.get_workspace_size(
                scheduler.max_num_batched_tokens, h, n
            )
            state_dtype = self.get_state_dtype()[1]
            num_checkpoints = n if vllm_config.cache_config.enable_prefix_caching else 0
            self._flashkda_buffer_specs = (
                ((n, h, d, d), state_dtype),
                ((num_checkpoints, h, d, d), state_dtype),
                ((size,), torch.uint8),
            )
            if is_workspace_manager_initialized():
                current_workspace_manager().get_simultaneous(
                    *self._flashkda_buffer_specs
                )
        elif vllm_config.cache_config.enable_prefix_caching:
            self._triton_checkpoint_spec = reserve_triton_kda_checkpoint_buffer(
                vllm_config,
                self.local_num_heads,
                self.head_dim,
                self.get_state_dtype()[1],
            )

        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        splitting_op = "vllm::bailing_v3_kda_attention"
        if (
            compilation_config.splitting_ops is not None
            and splitting_op not in compilation_config.splitting_ops
        ):
            compilation_config.splitting_ops.append(splitting_op)

    def _resolve_decode_backend(self, backend: str) -> str:
        if backend == "triton":
            return backend
        if backend not in ("auto", "flashinfer"):
            raise ValueError(f"Unsupported Bailing V3 KDA decode backend: {backend}")

        spec = self.num_speculative_tokens
        conv_dtype, state_dtype = self.get_state_dtype()
        supported = (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
            and self.f_proj.params_dtype == conv_dtype == torch.bfloat16
            and state_dtype in (torch.float32, torch.bfloat16)
            and self.head_dim == 128
            and self.conv_size == 4
            and self.lower_bound is not None
            and self.lower_bound < 0
            and self.local_num_heads in (8, 12, 16, 24, 32, 48, 64, 96)
            and has_flashinfer_fused_kda_decode()
        )
        if spec:
            supported = (
                supported
                and self.local_num_heads != 8
                and spec <= 7
                and not is_conv_state_dim_first()
                and has_flashinfer_packed_fused_kda_decode()
            )
        if backend == "flashinfer" and not supported:
            raise ValueError(
                "FlashInfer KDA decode requires SM10x, BF16 activations and conv "
                "state, head_dim=128, width=4, a bounded gate, and 8/12/16/24/"
                "32/48/64/96 local heads. Speculation requires the packed API, "
                "SD layout, at least 12 heads and at most 7 speculative tokens."
            )
        return "flashinfer" if supported else "triton"

    def process_weights_after_loading(self) -> None:
        if self.kda_decode_backend != "flashinfer":
            return
        # Keep the addresses captured by CUDA graphs stable across reloads.
        weight = self.conv1d.get_parameter("weight").view(3, -1, self.conv_size)
        refill_derived(self, "_fi_conv_weight", weight.transpose(1, 2).contiguous())
        refill_derived(self, "_fi_norm_weight", self.o_norm.weight.float().contiguous())

    def get_cache_checkpoint_alignment(self) -> int | None:
        return kda_prefill_checkpoint_alignment(self.kda_prefill_backend)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        del positions
        num_tokens = hidden_states.size(0)
        if self.separate_b_proj:
            assert self.qkv_proj is not None and self.b_proj is not None
            qkv = self.qkv_proj(hidden_states)[0]
            beta_logits = self.b_proj(hidden_states)[0]
        else:
            assert self.qkvb_proj is not None
            qkvb = self.qkvb_proj(hidden_states)[0]
            qkv, beta_logits = qkvb.split(
                [3 * self.projection_size_per_partition, self.local_num_heads], dim=-1
            )
        raw_g = rearrange(
            self.f_proj(hidden_states)[0], "n (h d) -> 1 n h d", d=self.head_dim
        )
        g2 = rearrange(
            self.g_proj(hidden_states)[0], "... (h d) -> ... h d", d=self.head_dim
        )

        core_attn_out = torch.zeros(
            (1, num_tokens, self.local_num_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        # Keep the norm on the same side of the graph boundary for every batch.
        fused = self.kda_decode_backend == "flashinfer"
        torch.ops.vllm.bailing_v3_kda_attention(
            qkv,
            raw_g,
            beta_logits.unsqueeze(0),
            core_attn_out,
            self.prefix,
            g2 if fused else None,
        )
        if not fused:
            core_attn_out = self.o_norm(core_attn_out, g2)
        core_attn_out = rearrange(core_attn_out, "1 n h d -> n (h d)")
        output[:] = self.o_proj(core_attn_out)[0]

    def _forward(
        self,
        mixed_qkv: torch.Tensor,
        raw_g: torch.Tensor,
        raw_beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        output_gate: torch.Tensor | None = None,
    ) -> None:
        forward_context = get_forward_context()
        attn_metadata_map = forward_context.attn_metadata
        if attn_metadata_map is None:
            return

        assert isinstance(attn_metadata_map, dict)
        attn_metadata = attn_metadata_map.get(self.prefix)
        if attn_metadata is None:
            # Profile/warmup dummy runs skip mamba-family metadata.
            return
        assert isinstance(attn_metadata, GDNAttentionMetadata)
        m = attn_metadata
        n = m.num_actual_tokens
        qkv, g, beta = mixed_qkv[:n], raw_g[:, :n], raw_beta[:, :n]
        output = core_attn_out[:, :n]

        # A speculative engine has a longer conv history even on plain rows.
        if output_gate is not None and not m.num_prefills and n:
            rows = m.num_spec_decodes if self.num_speculative_tokens else m.num_decodes
            if rows:
                self._flashinfer_decode(m, qkv, g, beta, output_gate[:n], output)
                return

        # GDN folds ordinary decodes into prefill rows when verifying drafts.
        if m.spec_sequence_masks is not None and m.num_prefills:
            for idx, run in (
                (m.spec_token_indx, self._decode),
                (m.non_spec_token_indx, self._prefill),
            ):
                assert idx is not None
                part = run(
                    m,
                    qkv.index_select(0, idx),
                    g.index_select(1, idx),
                    beta.index_select(1, idx),
                    None,
                )
                output.index_copy_(1, idx, part)
        else:
            run = self._prefill if m.num_prefills else self._decode
            result = run(m, qkv, g, beta, output)
            if result is not output:
                output.copy_(result)
        if output_gate is not None:
            output.copy_(self.o_norm(output, output_gate[:n]))

    def _flashinfer_decode(
        self,
        m: GDNAttentionMetadata,
        qkv: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        output_gate: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        assert self._fi_conv_weight is not None and self._fi_norm_weight is not None
        args = dict(
            x=qkv,
            weight=self._fi_conv_weight,
            conv_state=self._conv_state,
            raw_gate=g,
            raw_beta=beta,
            A_log=self.A_log.view(-1),
            dt_bias=self.dt_bias,
            state=self.kv_cache[1],
            output_gate=output_gate,
            norm_weight=self._fi_norm_weight,
            lower_bound=self.lower_bound,
            norm_eps=self.o_norm.eps,
            output=output,
        )
        if self.num_speculative_tokens:
            indices = m.spec_state_indices_tensor
            assert indices is not None
            flashinfer_packed_fused_kda_decode(
                state_indices=indices.contiguous(),
                query_start_loc=m.spec_query_start_loc,
                num_accepted_tokens=m.num_accepted_tokens,
                **args,
            )
        else:
            indices = m.non_spec_state_indices_tensor
            assert indices is not None
            flashinfer_fused_kda_decode(
                state_indices=indices[: qkv.shape[0]].contiguous(), **args
            )

    @property
    def _conv_state(self) -> torch.Tensor:
        state = self.kv_cache[0]
        return state if is_conv_state_dim_first() else state.transpose(-1, -2)

    def _update_conv(
        self,
        qkv: torch.Tensor,
        indices: torch.Tensor,
        spec: GDNAttentionMetadata | None = None,
    ) -> torch.Tensor:
        loc = accepted = None
        max_len = -1
        if spec is not None:
            loc, accepted = spec.spec_query_start_loc, spec.num_accepted_tokens
            max_len = indices.size(-1)
            indices = indices[: spec.num_spec_decodes, 0]
        # QKV can share storage with the live beta logits.
        return causal_conv1d_update(
            qkv,
            self._conv_state,
            self.conv1d.get_parameter("weight").squeeze(1),
            activation="silu",
            conv_state_indices=indices,
            num_accepted_tokens=accepted,
            query_start_loc=loc,
            max_query_len=max_len,
            validate_data=spec is None,
            out=torch.empty_like(qkv),
        )

    def _decode(
        self,
        m: GDNAttentionMetadata,
        qkv: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        recurrent: dict[str, Any] = dict(
            raw_g=g,
            raw_beta=beta,
            A_log=self.A_log.view(-1),
            dt_bias=self.dt_bias,
            lower_bound=self.lower_bound,
            initial_state=self.kv_cache[1],
        )
        if m.spec_sequence_masks is None:
            indices = m.non_spec_state_indices_tensor
            assert indices is not None
            indices = indices[: qkv.shape[0]]
            return kda.fused_recurrent_kda_packed_decode(
                mixed_qkv=self._update_conv(qkv, indices),
                state_indices=indices,
                out=out,
                **recurrent,
            )[0]

        indices = m.spec_state_indices_tensor
        loc = m.spec_query_start_loc
        assert indices is not None and loc is not None
        convolved = self._update_conv(qkv, indices, m)
        q, k, v = convolved.chunk(3, dim=-1)
        return kda.fused_recurrent_kda(
            q.view_as(g),
            k.view_as(g),
            v.view_as(g),
            cu_seqlens=loc[: m.num_spec_decodes + 1],
            ssm_state_indices=indices,
            num_accepted_tokens=m.num_accepted_tokens,
            out=out,
            **recurrent,
        )[0]

    def _prefill_conv(
        self,
        qkv: torch.Tensor,
        m: GDNAttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        weights = self.conv1d.get_parameter("weight").squeeze(1)
        conv_state = self._conv_state
        indices = m.non_spec_state_indices_tensor
        has_state = m.has_initial_state
        # Batch-invariant metadata excludes leading decodes from prefill conv.
        split = m.num_decode_tokens if m.convolve_decodes_separately else 0
        loc = m.prefill_query_start_loc if split else m.non_spec_query_start_loc
        assert indices is not None and has_state is not None and loc is not None
        part = self.projection_size_per_partition

        if (
            current_platform.is_cuda()
            and not split
            and kda.packed_causal_conv1d_supported(qkv, weights, conv_state, part)
        ):
            q, k, v = kda.packed_causal_conv1d_fn(
                qkv, weights, None, conv_state, loc, indices, has_state, part
            ).unbind(0)
            return q, k, v

        decoded = self._update_conv(qkv[:split], indices[:split]) if split else None
        convolved = causal_conv1d_fn(
            qkv[split:].transpose(0, 1),
            weights,
            None,
            activation="silu",
            conv_states=conv_state,
            has_initial_state=has_state[split:],
            cache_indices=indices[split:],
            query_start_loc=loc,
            metadata=m,
        ).transpose(0, 1)
        if decoded is not None:
            convolved = torch.cat((decoded, convolved))
        q, k, v = convolved.split(part, dim=-1)
        return q, k, v

    def _prefill(
        self,
        m: GDNAttentionMetadata,
        qkv: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        loc = m.non_spec_query_start_loc
        indices = m.non_spec_state_indices_tensor
        assert loc is not None and indices is not None
        assert m.has_initial_state is not None
        q, k, v = self._prefill_conv(qkv, m)
        q, k, v = q.view_as(g), k.view_as(g), v.view_as(g)
        recurrent_state = self.kv_cache[1]
        initial_state = gather_initial_states(
            recurrent_state, indices, m.has_initial_state
        )
        count = initial_state.shape[0]
        checkpoint = m.checkpoint
        if self._flashkda_buffer_specs is not None:
            buffers = current_workspace_manager()
            last_state, checkpoints, workspace = buffers.get_simultaneous(
                *self._flashkda_buffer_specs
            )
            last_state = last_state[:count]
            checkpoint_state = checkpoints[:count] if checkpoint is not None else None
            if out is None:
                out = torch.empty_like(g)
            offsets = checkpoint.checkpoint_offsets if checkpoint is not None else None
            torch.ops._flashkda_C.fwd(
                q,
                k,
                v,
                g.contiguous(),
                beta,
                self.head_dim**-0.5,
                out,
                workspace,
                self.A_log.view(-1),
                self.dt_bias.view(-1, self.head_dim),
                self.lower_bound,
                cu_seqlens=loc.contiguous(),
                initial_state=initial_state,
                final_state=last_state,
                checkpoint_state=checkpoint_state,
                checkpoint_offsets=offsets.contiguous()
                if offsets is not None
                else None,
            )
        else:
            checkpoint_state, offsets = get_triton_kda_checkpoint_buffer(
                checkpoint, self._triton_checkpoint_spec, count
            )
            gate = fused_kda_gate(
                g.flatten(-2),
                self.A_log,
                self.head_dim,
                g_bias=self.dt_bias,
                lower_bound=self.lower_bound,
            )
            out, last_state = chunk_kda(
                q=q,
                k=k,
                v=v,
                g=gate,
                beta=beta.float().sigmoid(),
                initial_state=initial_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=loc,
                checkpoint_state=checkpoint_state,
                checkpoint_offsets=offsets,
            )
        if checkpoint is not None:
            self._checkpoint_exporter.export(
                checkpoint,
                raw_qkv=qkv,
                conv_state=self._conv_state,
                cu_seqlens=loc,
                recurrent_checkpoint=checkpoint_state,
                recurrent_state=recurrent_state,
            )
        scatter_states(recurrent_state, last_state, indices)
        return out
