# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.distributed._symmetric_memory import (
    _pipelined_multi_all_gather_and_consume,
)

import vllm.envs as envs
from vllm.config import CompilationMode, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import (
    FP8BlockParams,
)
from vllm.model_executor.kernels.linear.scaled_mm.xpu import (
    XPUFp8BlockScaledMMKernel,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import (  # noqa: E501
    CompressedTensorsW8A8Fp8,
)
from vllm.models.common.ops.sequence_parallel import (
    is_sequence_parallel_active,
    sp_all_gather,
)
from vllm.models.common.ops.sequence_parallel_linear import (
    BF16SPLinearKernel,
    SPLinearKernel,
    init_sp_linear_kernel,
)


class XPUBF16SPLinearKernel(BF16SPLinearKernel):
    # B60 TP4, Qwen3.5-27B: the fused all-gather wins from 512 tokens per
    # rank, while the fused GEMM + reduce-scatter is slower at every size.
    all_gather_min_tokens = 512
    reduce_scatter_min_tokens = sys.maxsize


def _resolve_fp8_linear(layer: LinearBase) -> object | None:
    """The FP8 GEMM kernel of `Fp8LinearMethod` or a compressed-tensors FP8
    scheme, else `None`."""
    quant_method = layer.quant_method
    if isinstance(quant_method, CompressedTensorsLinearMethod):
        scheme = getattr(layer, "scheme", None)
        if isinstance(scheme, CompressedTensorsW8A8Fp8):
            return scheme.fp8_linear
        return None
    return getattr(quant_method, "fp8_linear", None)


class XPUBlockFP8SPLinearKernel(SPLinearKernel):
    """Block-scaled FP8 linears: each rank quantizes its own token shard, so
    the FP8 activation and its row-major scale cross the wire instead of the
    BF16 input. B60 TP4, Qwen3.5-27B-FP8: pipelining the all-gather with the
    GEMM wins from 512 tokens per rank; fused GEMM + reduce-scatter never
    does, so the row-parallel path stays unfused."""

    all_gather_min_tokens = 512

    def __init__(
        self, layer: LinearBase, sp_num_tokens: Callable[[], int | None]
    ) -> None:
        super().__init__(layer, sp_num_tokens)
        fp8_linear = _resolve_fp8_linear(layer)
        assert isinstance(fp8_linear, XPUFp8BlockScaledMMKernel)
        self.fp8_linear = fp8_linear

    @classmethod
    def can_implement(cls, layer: LinearBase) -> tuple[bool, str | None]:
        fp8_linear = _resolve_fp8_linear(layer)
        if fp8_linear is None:
            return False, (
                "requires Fp8LinearMethod or a compressed-tensors FP8 scheme"
            )
        if not isinstance(fp8_linear, XPUFp8BlockScaledMMKernel):
            return False, "requires XPUFp8BlockScaledMMKernel"
        return True, None

    def all_gather_matmul(self, x: torch.Tensor, num_tokens: int) -> Any:
        fp8_linear = self.fp8_linear
        params = fp8_linear._get_layer_params(self.layer)
        x_q, x_scale = fp8_linear.quant_fp8(
            x, params.input_scale, params.input_scale_ub
        )
        x_scale = x_scale.contiguous()
        if (
            x.shape[0] < self.all_gather_min_tokens
            or torch.xpu.is_current_stream_capturing()
        ):
            output = fp8_linear.apply_block_scaled_mm(
                A=sp_all_gather(x_q),
                B=params.weight,
                As=sp_all_gather(x_scale),
                Bs=params.block_scale,
            )
        else:
            output = self._pipelined_all_gather_mm(params, x_q, x_scale)
        return self._finish(output[:num_tokens], add_bias=True)

    def _pipelined_all_gather_mm(
        self, params: FP8BlockParams, x_q: torch.Tensor, x_scale: torch.Tensor
    ) -> torch.Tensor:
        """Run the GEMM on each shard as its symmetric-memory all-gather
        arrives, writing straight into the output."""
        weight_t = params.weight.t()  # [K, N] view
        weight_scale_t = params.block_scale.t()  # [k_blocks, n_blocks]
        out_dtype = self.fp8_linear.config.out_dtype
        world_size = get_tensor_model_parallel_world_size()
        gathered_tokens = x_q.shape[0] * world_size
        output = x_q.new_empty(gathered_tokens, weight_t.shape[1], dtype=out_dtype)
        output_shards = output.chunk(world_size)

        def consume(shards: list[torch.Tensor], rank: int) -> None:
            torch.ops.aten._scaled_mm.out(
                shards[0],
                weight_t,
                scale_a=shards[1],
                scale_b=weight_scale_t,
                out_dtype=out_dtype,
                out=output_shards[rank],
            )

        _pipelined_multi_all_gather_and_consume(
            [x_q, x_scale],
            consume,
            [
                x_q.new_empty(gathered_tokens, x_q.shape[1]),
                x_scale.new_empty(gathered_tokens, x_scale.shape[1]),
            ],
            get_tp_group().device_group.group_name,
            False,
        )
        return output


# Priority order: new quant formats add their kernels ahead of the generic one.
_SP_LINEAR_KERNELS: tuple[type[SPLinearKernel], ...] = (
    XPUBlockFP8SPLinearKernel,
    XPUBF16SPLinearKernel,
    SPLinearKernel,
)


def _use_residual_sequence_parallel(vllm_config: VllmConfig) -> bool:
    """Whether dense Qwen3.5 may shard its residual stream; other setups run
    plain TP."""
    parallel_config = vllm_config.parallel_config
    speculative_config = vllm_config.speculative_config
    return (
        envs.VLLM_RESIDUAL_SP_MIN_TOKENS > 0
        and parallel_config.tensor_parallel_size > 1
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and vllm_config.model_config.hf_text_config.model_type == "qwen3_5_text"
        and vllm_config.compilation_config.mode == CompilationMode.NONE
        # LoRA wrappers bypass the base linear's patched `forward`.
        and vllm_config.lora_config is None
        and (
            speculative_config is None or not speculative_config.uses_aux_hidden_states
        )
        and not envs.VLLM_BATCH_INVARIANT
    )


class ResidualSPModelMixin:
    """Residual SP state for a dense Qwen3.5 decoder stack. Call
    `_init_residual_sp` after `make_layers`, and `_update_residual_sp` at the
    start of every forward."""

    layers: nn.ModuleList
    start_layer: int
    end_layer: int

    def _init_residual_sp(self, vllm_config: VllmConfig) -> None:
        self.use_residual_sequence_parallel = _use_residual_sequence_parallel(
            vllm_config
        )
        self.residual_sp_min_tokens = envs.VLLM_RESIDUAL_SP_MIN_TOKENS
        # Token count of the in-flight forward while it runs residual SP.
        self.residual_sp_num_tokens: int | None = None
        if self.use_residual_sequence_parallel:
            self._wrap_sp_linears()

    def _wrap_sp_linears(self) -> None:
        """Wrap each layer's TP linears so the norms and residual adds between
        them run on a token shard. A GDN layer's input feeds both
        `in_proj_qkvz` and `in_proj_ba`, so a pre-hook on `linear_attn`
        gathers it once instead of a wrapped linear."""
        sp_num_tokens = lambda: self.residual_sp_num_tokens  # noqa: E731
        for layer in self.layers[self.start_layer : self.end_layer]:
            if layer.layer_type == "linear_attention":
                layer.linear_attn.register_forward_pre_hook(
                    self._gather_gdn_input, with_kwargs=True
                )
                attn_linears = [layer.linear_attn.out_proj]
            else:
                attn_linears = [layer.self_attn.qkv_proj, layer.self_attn.o_proj]
            for linear in (*attn_linears, layer.mlp.gate_up_proj, layer.mlp.down_proj):
                linear.forward = init_sp_linear_kernel(  # type: ignore[method-assign,assignment]
                    linear, sp_num_tokens, _SP_LINEAR_KERNELS
                )

    def _gather_gdn_input(
        self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        num_tokens = self.residual_sp_num_tokens
        if num_tokens is None:
            return None
        assert not args, "GDN input must be passed as `hidden_states=`"
        kwargs["hidden_states"] = sp_all_gather(kwargs["hidden_states"])[:num_tokens]
        return args, kwargs

    def _update_residual_sp(self, num_tokens: int) -> None:
        """Decide whether this forward runs residual SP."""
        active = is_sequence_parallel_active(
            self.use_residual_sequence_parallel,
            num_tokens,
            self.residual_sp_min_tokens,
        )
        self.residual_sp_num_tokens = num_tokens if active else None
