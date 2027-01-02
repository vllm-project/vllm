# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi KDA attention layers on XPU.

Both gate forms run the KDA functions that `get_kda_ops` selects once, at layer
construction: the full-rank gate (Kimi-K3) in `KimiK3DeltaAttention` and the
low-rank gate (Kimi-Linear) in `KimiLinearGatedDeltaNetAttention`.
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Literal

import torch
from einops import rearrange
from torch import nn
from torch.nn.parameter import Parameter

from vllm import envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.distributed import divide
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    _KDA_GATE_LOGBOUND_MIN,
    KimiGatedDeltaNetAttention,
    _make_fused_conv1d_weight_loader,
    a_log_weight_loader,
)
from vllm.model_executor.layers.mamba.kda_checkpoint import (
    FlashKDAPrefillCheckpointExporter,
    get_triton_kda_checkpoint_buffer,
    kda_prefill_checkpoint_alignment,
    reserve_triton_kda_checkpoint_buffer,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.parameter import BasevLLMParameter, BlockQuantScaleParameter
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.kimi_k3.nvidia.kda_metadata import (
    KimiK3KDAAttentionBackend,
    KimiK3KDAMetadata,
)
from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
    KDARecoverSSMRecords,
    kda_recoverssm_verify,
)
from vllm.models.kimi_k3.xpu.ops.kda import KDAOps, get_kda_ops
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.v1.attention.backend import AttentionBackend

logger = init_logger(__name__)

# Per-stage options the XPU layers honor, mapped to `get_kda_ops` keywords.
# Speculative verify runs the recurrent stage, so it follows kda_decode_backend;
# kda_spec_decode_backend only selects NVIDIA kernels and has no XPU choice.
_STAGE_OPTIONS = {
    "kda_prefill_backend": "prefill_backend",
    "kda_decode_backend": "recurrent_backend",
}
_STAGE_CHOICES = ("auto", "triton")
_SPEC_DECODE_OPTIONS = ("auto", "native")


def _resolve_kda_backends(vllm_config: VllmConfig) -> dict[str, str]:
    """The KDA backend of each stage, as `get_kda_ops` keywords.

    Per stage, an explicit additional_config option (`--kda-prefill-backend`,
    `--kda-decode-backend`) wins over VLLM_XPU_KDA_BACKEND, which wins over
    "auto". Options XPU cannot honor (anything but "auto" and "triton"), and
    an option that names a different non-auto backend than
    VLLM_XPU_KDA_BACKEND, raise.
    """
    additional_config = vllm_config.additional_config
    if not isinstance(additional_config, dict):
        additional_config = {}
    env_backend = envs.VLLM_XPU_KDA_BACKEND
    spec_backend = additional_config.get("kda_spec_decode_backend") or "auto"
    if spec_backend not in _SPEC_DECODE_OPTIONS:
        raise ValueError(
            "Kimi KDA on XPU does not support "
            f"kda_spec_decode_backend={spec_backend!r}; supported: "
            f"{_SPEC_DECODE_OPTIONS}. Speculative decoding follows "
            "kda_decode_backend."
        )
    backends = {}
    for key, stage in _STAGE_OPTIONS.items():
        value = additional_config.get(key) or "auto"
        if value not in _STAGE_CHOICES:
            raise ValueError(
                f"Kimi KDA on XPU does not support {key}={value!r}; supported: "
                f"{_STAGE_CHOICES}. Select the SYCL kernels with "
                "VLLM_XPU_KDA_BACKEND=sycl."
            )
        if "auto" not in (value, env_backend) and value != env_backend:
            raise ValueError(
                f"Conflicting XPU KDA backends: {key}={value!r} but "
                f"VLLM_XPU_KDA_BACKEND={env_backend!r}. Unset one of them or "
                "make them agree."
            )
        backends[stage] = env_backend if value == "auto" else value
    logger.info_once(
        "XPU KDA backends: prefill=%s, recurrent=%s.",
        backends["prefill_backend"],
        backends["recurrent_backend"],
    )
    return backends


class _KimiK3MergedColumnParallelLinear(MergedColumnParallelLinear):
    """Merged projection with one output replicated across TP ranks.

    Block scales too coarse to split across the TP ranks are replicated too.
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        replicated_shard_id: int,
        tp_size: int,
        **kwargs,
    ) -> None:
        self.replicated_shard_id = replicated_shard_id
        output_sizes = output_sizes.copy()
        output_sizes[replicated_shard_id] *= tp_size
        super().__init__(input_size, output_sizes, **kwargs)

    @contextmanager
    def _maybe_load_as_rank0(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None,
    ) -> Generator[None]:
        replicate = loaded_shard_id == self.replicated_shard_id or (
            isinstance(param, BlockQuantScaleParameter)
            and loaded_weight.shape[param.output_dim] < self.tp_size
        )
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if replicate:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            yield
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        with self._maybe_load_as_rank0(param, loaded_weight, loaded_shard_id):
            super().weight_loader(param, loaded_weight, loaded_shard_id)

    def weight_loader_v2(
        self,
        param: BasevLLMParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        with self._maybe_load_as_rank0(param, loaded_weight, loaded_shard_id):
            super().weight_loader_v2(param, loaded_weight, loaded_shard_id)


class KimiK3DeltaAttention(GatedDeltaNetAttention):
    """KDA with the full-rank gate (Kimi-K3).

    Checkpoint names, TP sharding and the cache layout match the NVIDIA layer,
    so the same weights and metadata (`KimiK3KDAMetadata`) serve both.
    """

    def get_attn_backend(self) -> type[AttentionBackend]:
        return KimiK3KDAAttentionBackend

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("model_config and cache_config must be set")
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp_size,
            self.num_heads,
            self.head_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_spec,
        )

    def get_cache_checkpoint_alignment(self) -> int | None:
        return kda_prefill_checkpoint_alignment("triton")

    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__(config, vllm_config, prefix)
        self.use_recoverssm = self.cache_config.use_kda_recoverssm
        if self.cache_config.use_replayssm and not self.use_recoverssm:
            raise ValueError(
                "Kimi-K3 supports --use-replayssm only with speculative decoding"
            )
        self.spec_query_len = 1 + self.num_spec

        kda_config = config.linear_attn_config  # type: ignore[attr-defined]
        assert kda_config is not None, "linear_attn_config must be set"
        assert kda_config.get("use_full_rank_gate", False), (
            "KimiK3DeltaAttention requires a full-rank gate"
        )
        self.head_dim = kda_config["head_dim"]
        self.num_heads = kda_config["num_heads"]
        assert self.num_heads % self.tp_size == 0
        self.local_num_heads = divide(self.num_heads, self.tp_size)
        self.projection_size = self.head_dim * self.num_heads
        self.local_projection_size = divide(self.projection_size, self.tp_size)
        self.conv_size = kda_config["short_conv_kernel_size"]
        self.gate_lower_bound: float | None = kda_config.get("gate_lower_bound", None)
        if self.gate_lower_bound is not None:
            assert _KDA_GATE_LOGBOUND_MIN <= self.gate_lower_bound < 0, (
                "KDA gate lower bound must be in "
                f"[{_KDA_GATE_LOGBOUND_MIN}, 0). "
                f"Got {self.gate_lower_bound}."
            )
        self._kda_ops: KDAOps = get_kda_ops(
            bounded_gate=self.gate_lower_bound is not None,
            **_resolve_kda_backends(vllm_config),
        )

        # Q/K/V/G/f_a/beta. Keep f_a before the narrow beta shard, then align
        # each TP-local row.
        in_proj_output_sizes = [self.projection_size] * 4 + [
            self.head_dim,
            self.num_heads,
        ]
        local_output_size = (
            4 * self.local_projection_size + self.head_dim + self.local_num_heads
        )
        in_proj_prefix = f"{prefix}.in_proj_qkvgfab"
        alignment = (
            128
            if isinstance(self.quant_config, ModelOptMixedPrecisionConfig)
            and self.quant_config._resolve_quant_algo(in_proj_prefix) == "FP8_PB_WO"
            else 16
        )
        self.in_proj_padding = -local_output_size % alignment
        self.in_proj_qkvgfab = _KimiK3MergedColumnParallelLinear(
            self.hidden_size,
            in_proj_output_sizes,
            replicated_shard_id=4,
            tp_size=self.tp_size,
            padding_size=self.in_proj_padding,
            bias=False,
            quant_config=self.quant_config,
            prefix=in_proj_prefix,
        )
        self.f_b_proj = ColumnParallelLinear(
            self.head_dim,
            self.projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_projection_size, dtype=torch.float32)
        )
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        # One packed parameter and cache let decode run a single conv update.
        # Prefill slices them back into Q/K/V.
        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=3 * self.projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        delattr(self.conv1d.weight, "weight_loader")
        set_weight_attrs(
            self.conv1d.weight,
            {
                "weight_loader": _make_fused_conv1d_weight_loader(
                    [self.projection_size] * 3, self.tp_size, self.tp_rank
                )
            },
        )
        self.A_log = nn.Parameter(
            torch.empty(self.local_num_heads, dtype=torch.float32)
        )
        set_weight_attrs(self.A_log, {"weight_loader": a_log_weight_loader(0)})

        # RecoverSSM keeps per-layer verify records outside the KV cache; the
        # metadata builder's commit folds the accepted tokens in.
        self.recoverssm_backend: Literal["triton"] | None = None
        self.recoverssm_records: KDARecoverSSMRecords | None = None
        if self.use_recoverssm:
            self.recoverssm_backend = "triton"
            max_num_seqs = vllm_config.scheduler_config.max_num_seqs
            self.recoverssm_records = KDARecoverSSMRecords.allocate(
                max_num_seqs,
                self.local_num_heads,
                self.spec_query_len,
                self.head_dim,
                vllm_config.model_config.dtype,
                self.conv1d.weight.device,
            )
            records_bytes = len(kda_config["kda_layers"]) * sum(
                t.numel() * t.element_size()
                for t in (
                    self.recoverssm_records.correction,
                    self.recoverssm_records.key_gate,
                )
            )
            logger.info_once(
                "Allocated the KDA RecoverSSM verify records: %.2f GiB in total "
                "for %d requests (%.2f MiB per request).",
                records_bytes / 2**30,
                max_num_seqs,
                records_bytes / max_num_seqs / 2**20,
            )

        self._checkpoint_exporter = FlashKDAPrefillCheckpointExporter(
            state_len=self.conv_size - 1
        )
        self._triton_checkpoint_spec = reserve_triton_kda_checkpoint_buffer(
            vllm_config,
            self.local_num_heads,
            self.head_dim,
            self.get_state_dtype()[1],
        )

        self.o_norm = FusedRMSNormGated(self.head_dim, activation="sigmoid")
        self.o_proj = RowParallelLinear(
            self.projection_size,
            self.hidden_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.o_proj",
        )
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        split_sizes = [
            3 * self.local_projection_size,
            self.local_projection_size,
            self.head_dim,
            self.local_num_heads,
        ]
        if self.in_proj_padding:
            split_sizes.append(self.in_proj_padding)
        projected = self.in_proj_qkvgfab(hidden_states)[0].split(split_sizes, dim=-1)
        mixed_qkv, g_proj_states, f_a, beta = projected[:4]
        g1 = self.f_b_proj(f_a)[0]

        beta = beta.unsqueeze(0)
        g1 = rearrange(g1, "n (h d) -> 1 n h d", d=self.head_dim)
        g2 = rearrange(g_proj_states, "... (h d) -> ... h d", d=self.head_dim)
        core_attn_out = torch.empty(
            (1, num_tokens, self.local_num_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self._forward(
            mixed_qkv=mixed_qkv,
            g1=g1,
            g2=g2,
            beta=beta,
            core_attn_out=core_attn_out,
        )
        core_attn_out = rearrange(core_attn_out, "1 n h d -> n (h d)")
        return self.o_proj(core_attn_out)[0]

    def _split_qkv(self, mixed_qkv: torch.Tensor) -> list[torch.Tensor]:
        return [
            rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim)
            for x in mixed_qkv.split(self.local_projection_size, dim=-1)
        ]

    def _recoverssm_verify(
        self,
        m: KimiK3KDAMetadata,
        mixed_qkv: torch.Tensor,
        raw_g: torch.Tensor,
        raw_beta: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """RecoverSSM verify of the speculative requests from each request's
        checkpoint, which is left unchanged; `conv_state` is (..., dim, width).
        """
        assert m.spec_state_indices_tensor is not None
        assert m.num_accepted_tokens is not None
        assert self.recoverssm_records is not None
        if out is None:
            out = mixed_qkv.new_empty(
                (1, mixed_qkv.shape[0], self.local_num_heads, self.head_dim)
            )
        state_indices = m.spec_state_indices_tensor[: m.num_spec_decodes, 0]
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weight,
            self.conv1d.bias,
            activation="silu",
            conv_state_indices=state_indices,
            num_accepted_tokens=m.num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=self.spec_query_len,
            validate_data=False,
            out=torch.empty_like(mixed_qkv),
        )
        q, k, v = self._split_qkv(mixed_qkv)
        return kda_recoverssm_verify(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.gate_lower_bound,
            checkpoint_state=self.kv_cache[1],
            records=self.recoverssm_records,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            spec_query_len=self.spec_query_len,
            out=out,
        )

    @eager_break_during_capture
    def _forward(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None:
            # Profiling runs carry no metadata.
            return
        assert isinstance(attn_metadata, dict)
        m = attn_metadata.get(self.prefix)
        if m is None:
            return
        assert isinstance(m, KimiK3KDAMetadata)
        ops = self._kda_ops

        num_actual_tokens = m.num_actual_tokens
        mixed_qkv = mixed_qkv[:num_actual_tokens]
        g1 = g1[:, :num_actual_tokens]
        beta = beta[:, :num_actual_tokens]

        conv_state, recurrent_state = self.kv_cache[:2]
        # The convolution kernels consume (..., dim, width - 1).
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )

        # Split speculative multi-token requests from prefill / plain decode.
        # Contiguous groups are sliced and written in place; interleaved ones
        # are gathered here and scattered back after the kernels.
        has_spec = m.num_spec_decodes > 0
        has_non_spec = m.num_prefills > 0 or m.num_decodes > 0
        spec_out = non_spec_out = None
        if not has_spec:
            mixed_qkv_ns, g1_ns, beta_ns = mixed_qkv, g1, beta
        elif not has_non_spec:
            mixed_qkv_spec, g1_spec, beta_spec = mixed_qkv, g1, beta
            spec_out = core_attn_out[:, : mixed_qkv.shape[0]]
        elif m.spec_token_start is not None:
            assert m.non_spec_token_start is not None
            spec_slice = slice(
                m.spec_token_start, m.spec_token_start + m.num_spec_decode_tokens
            )
            non_spec_slice = slice(
                m.non_spec_token_start,
                m.non_spec_token_start + m.num_prefill_tokens + m.num_decode_tokens,
            )
            mixed_qkv_spec = mixed_qkv[spec_slice]
            g1_spec, beta_spec = g1[:, spec_slice], beta[:, spec_slice]
            mixed_qkv_ns = mixed_qkv[non_spec_slice]
            g1_ns, beta_ns = g1[:, non_spec_slice], beta[:, non_spec_slice]
            spec_out = core_attn_out[:, spec_slice]
            non_spec_out = core_attn_out[:, non_spec_slice]
        else:
            spec_idx, non_spec_idx = m.spec_token_indx, m.non_spec_token_indx
            assert spec_idx is not None and non_spec_idx is not None
            mixed_qkv_spec = mixed_qkv.index_select(0, spec_idx)
            g1_spec = g1.index_select(1, spec_idx)
            beta_spec = beta.index_select(1, spec_idx)
            mixed_qkv_ns = mixed_qkv.index_select(0, non_spec_idx)
            g1_ns = g1.index_select(1, non_spec_idx)
            beta_ns = beta.index_select(1, non_spec_idx)

        core_attn_out_spec = None
        if has_spec:
            core_attn_out_spec = self._forward_spec(
                m,
                ops,
                mixed_qkv_spec,
                g1_spec,
                beta_spec,
                conv_state,
                recurrent_state,
                conv_weights,
                spec_out,
            )

        core_attn_out_non_spec = None
        if has_non_spec:
            if m.num_prefills > 0:
                core_attn_out_non_spec = self._forward_prefill(
                    m,
                    ops,
                    mixed_qkv_ns,
                    g1_ns,
                    beta_ns,
                    conv_state,
                    recurrent_state,
                    conv_weights,
                    non_spec_out,
                )
            else:
                core_attn_out_non_spec = self._forward_decode(
                    m,
                    ops,
                    mixed_qkv_ns,
                    g1_ns,
                    beta_ns,
                    conv_state,
                    recurrent_state,
                    conv_weights,
                    non_spec_out,
                )

        # Restore the scheduler's token order.
        if has_spec and has_non_spec:
            if m.spec_token_start is None:
                assert core_attn_out_spec is not None
                assert core_attn_out_non_spec is not None
                core_attn_out.index_copy_(1, m.spec_token_indx, core_attn_out_spec)
                core_attn_out.index_copy_(
                    1, m.non_spec_token_indx, core_attn_out_non_spec
                )
        elif has_non_spec:
            assert core_attn_out_non_spec is not None
            core_attn_out[0, :num_actual_tokens] = core_attn_out_non_spec[
                0, :num_actual_tokens
            ]
        # The Triton norm works in place, the SYCL one out of place.
        core_attn_out.copy_(self.o_norm(core_attn_out, g2))

    def _forward_spec(
        self,
        m: KimiK3KDAMetadata,
        ops: KDAOps,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        conv_weights: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        state_indices = m.spec_state_indices_tensor
        query_start_loc = m.spec_query_start_loc
        assert state_indices is not None and query_start_loc is not None
        cu_seqlens = query_start_loc[: m.num_spec_decodes + 1]
        if self.use_recoverssm:
            return self._recoverssm_verify(
                m, mixed_qkv, g1, beta, conv_state, conv_weights, cu_seqlens, out
            )
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights,
            self.conv1d.bias,
            activation="silu",
            conv_state_indices=state_indices[:, 0][: m.num_spec_decodes],
            num_accepted_tokens=m.num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=state_indices.size(-1),
            validate_data=False,
            out=torch.empty_like(mixed_qkv),
        )
        q, k, v = self._split_qkv(mixed_qkv)
        core_attn_out, _ = ops.fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            raw_g=g1,
            raw_beta=beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.gate_lower_bound,
            initial_state=recurrent_state,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=state_indices,
            num_accepted_tokens=m.num_accepted_tokens,
            out=out,
        )
        return core_attn_out

    def _forward_prefill(
        self,
        m: KimiK3KDAMetadata,
        ops: KDAOps,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        conv_weights: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        state_indices = m.non_spec_state_indices_tensor
        query_start_loc = m.non_spec_query_start_loc
        has_initial_state = m.has_initial_state
        assert state_indices is not None and has_initial_state is not None

        # Separate convolution calls accept the row-strided packed input and
        # produce dense Q/K/V.
        def conv(x: torch.Tensor, state: torch.Tensor, weight: torch.Tensor):
            return causal_conv1d_fn(
                x.transpose(0, 1),
                weight,
                None,
                activation="silu",
                conv_states=state,
                has_initial_state=has_initial_state,
                cache_indices=state_indices,
                query_start_loc=query_start_loc,
                metadata=m,
            ).transpose(0, 1)

        q, k, v = (
            rearrange(conv(x, s, w), "n (h d) -> 1 n h d", d=self.head_dim)
            for x, s, w in zip(
                mixed_qkv.split(self.local_projection_size, dim=-1),
                conv_state.split(self.local_projection_size, dim=-2),
                conv_weights.split(self.local_projection_size, dim=0),
            )
        )
        initial_state = gather_initial_states(
            recurrent_state, state_indices, has_initial_state
        )
        checkpoint = m.checkpoint
        checkpoint_state, checkpoint_offsets = get_triton_kda_checkpoint_buffer(
            checkpoint, self._triton_checkpoint_spec, initial_state.shape[0]
        )
        core_attn_out, last_recurrent_state = ops.chunk_kda_with_fused_gate(
            q=q,
            k=k,
            v=v,
            raw_g=g1,
            raw_beta=beta,
            A_log=self.A_log,
            g_bias=self.dt_bias,
            lower_bound=self.gate_lower_bound,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=query_start_loc,
            out=out,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
        )
        if checkpoint is not None:
            self._checkpoint_exporter.export(
                checkpoint,
                raw_qkv=mixed_qkv,
                conv_state=conv_state,
                recurrent_checkpoint=checkpoint_state,
                recurrent_state=recurrent_state,
                cu_seqlens=query_start_loc,
            )
        recurrent_state[state_indices] = last_recurrent_state.to(recurrent_state.dtype)
        return core_attn_out

    def _forward_decode(
        self,
        m: KimiK3KDAMetadata,
        ops: KDAOps,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        conv_weights: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        assert m.non_spec_state_indices_tensor is not None
        state_indices = m.non_spec_state_indices_tensor[: mixed_qkv.size(0)]
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights,
            self.conv1d.bias,
            activation="silu",
            conv_state_indices=state_indices,
            validate_data=True,
            out=torch.empty_like(mixed_qkv),
        )
        core_attn_out, _ = ops.fused_recurrent_kda_packed_decode(
            mixed_qkv=mixed_qkv,
            raw_g=g1,
            raw_beta=beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.gate_lower_bound,
            initial_state=recurrent_state,
            state_indices=state_indices,
            out=out,
        )
        return core_attn_out


class KimiLinearGatedDeltaNetAttention(KimiGatedDeltaNetAttention):
    """KDA with the low-rank gate (Kimi-Linear) running the XPU KDA functions.

    Everything else, including the GDN metadata it reads, is the shared layer.
    """

    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        # Resolved first: the shared layer only checks kda_prefill_backend
        # against its own Triton default.
        backends = _resolve_kda_backends(vllm_config)
        super().__init__(config, vllm_config, prefix)
        self._kda_ops: KDAOps = get_kda_ops(
            bounded_gate=self.gate_lower_bound is not None, **backends
        )

    def _get_kda_ops(self) -> KDAOps:
        return self._kda_ops
