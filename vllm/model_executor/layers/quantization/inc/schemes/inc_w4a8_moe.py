# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.quantization.moe_wna16 import MoeWNA16Config
from vllm.model_executor.utils import replace_parameter

from .inc_wna16_moe import INCARKWNA16MoEMethod

if TYPE_CHECKING:
    from ..config_parser import INCLayerConfig

logger = init_logger(__name__)

W4A8_MOE_SYMBOLS = ("moe_w4a8_prepack", "moe_gemm_w4a8")
W4A16_DECODE_SYMBOLS = ("moe_gemm_decode",)
_MOE_AUTO_DECODE_MAX_TOTAL_TOKENS = 128
_EAGER_PREPACK_VALUES = {"1", "true", "yes", "on"}
_EAGER_PREPACK_FORCE_VALUES = {"force", "always"}


def _has_ark_symbols(is_ark_available: bool, ark, symbols: tuple[str, ...]) -> bool:
    xpu_lib = getattr(ark, "xpu_lib", None) if ark is not None else None
    return (
        is_ark_available
        and ark is not None
        and xpu_lib is not None
        and all(hasattr(ark, symbol) and hasattr(xpu_lib, symbol) for symbol in symbols)
    )


def has_ark_w4a8_moe_kernel(is_ark_available: bool, ark) -> bool:
    return _has_ark_symbols(
        is_ark_available,
        ark,
        W4A8_MOE_SYMBOLS + W4A16_DECODE_SYMBOLS,
    )


def _tensor_parallel_world_size() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        return get_tensor_model_parallel_world_size()
    except (AssertionError, RuntimeError, ValueError):
        return 1


def _w4a8_eager_prepack_enabled() -> bool:
    value = envs.ARK_MOE_W4A8_EAGER_PREPACK
    normalized = value.strip().lower()
    if normalized in _EAGER_PREPACK_FORCE_VALUES:
        return True
    if normalized not in _EAGER_PREPACK_VALUES:
        return False

    if _tensor_parallel_world_size() > 1:
        return True

    logger.info_once(
        "ARK W4A8 MoE eager prepack is disabled for "
        "tensor_parallel_size=1; use "
        "ARK_MOE_W4A8_EAGER_PREPACK=force to override."
    )
    return False


def _moe_auto_decode_max_total_tokens() -> int:
    value = envs.ARK_MOE_AUTO_DECODE_MAX_TOKENS
    try:
        threshold = int(value.strip())
    except ValueError:
        return _MOE_AUTO_DECODE_MAX_TOTAL_TOKENS
    if threshold <= 0:
        return _MOE_AUTO_DECODE_MAX_TOTAL_TOKENS
    return threshold


def _first_attention_metadata():
    if not is_forward_context_available():
        return None

    attn_metadata = get_forward_context().attn_metadata
    entries = attn_metadata if isinstance(attn_metadata, list) else [attn_metadata]

    for entry in entries:
        if isinstance(entry, dict):
            for metadata in entry.values():
                if metadata is not None:
                    return metadata
        elif entry is not None:
            return entry
    return None


def _moe_phase_rows(num_rows: int, top_k: int) -> tuple[tuple[int, int, bool], ...]:
    if (
        is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
    ):
        return ((0, num_rows, False),)
    metadata = _first_attention_metadata()
    num_decode_tokens = getattr(metadata, "num_decode_tokens", None)
    num_prefill_tokens = getattr(metadata, "num_prefill_tokens", None)
    if num_decode_tokens is not None and num_prefill_tokens is not None:
        split = int(num_decode_tokens)
        if 0 <= split <= num_rows and int(num_prefill_tokens) == num_rows - split:
            return tuple(
                (start, end, prefill)
                for start, end, prefill in (
                    (0, split, False),
                    (split, num_rows, True),
                )
                if end > start
            )
    return ((0, num_rows, num_rows * top_k > _moe_auto_decode_max_total_tokens()),)


def _effective_moe_group_size(
    layer_config: "INCLayerConfig",
    hidden_size: int,
    intermediate_size: int,
    prefix: str,
) -> int:
    group_size = layer_config.group_size
    assert isinstance(group_size, int), "WNA16 only supports integer group_size."
    while intermediate_size % group_size or hidden_size % group_size:
        group_size //= 2
        if group_size < 32:
            raise NotImplementedError(
                "VLLM_XPU_INC_WNA16_BACKEND=w4a8 requires hidden and "
                "intermediate sizes divisible by a derived group size of at "
                f"least 32. Layer: {prefix}."
            )
    return group_size


def check_xpu_moe_w4a8_supported(
    layer: "torch.nn.Module",
    layer_config: "INCLayerConfig",
    prefix: str,
) -> int:
    moe_config = layer.moe_config
    hidden_size = moe_config.hidden_dim
    intermediate_size = moe_config.intermediate_size_per_partition
    group_size = _effective_moe_group_size(
        layer_config,
        hidden_size,
        intermediate_size,
        prefix,
    )

    if group_size <= 0 or group_size % 8 != 0:
        raise NotImplementedError(
            "VLLM_XPU_INC_WNA16_BACKEND=w4a8 requires a MoE group size that "
            f"is a positive multiple of 8, got {group_size}. Layer: {prefix}."
        )

    gemm_shapes = (
        (
            "w13",
            moe_config.w13_num_shards * intermediate_size,
            hidden_size,
        ),
        ("w2", hidden_size, intermediate_size),
    )
    for name, out_features, in_features in gemm_shapes:
        if out_features % 16 != 0 or in_features % 64 != 0:
            raise NotImplementedError(
                "VLLM_XPU_INC_WNA16_BACKEND=w4a8 requires MoE GEMM shapes "
                "with N multiple of 16 and K multiple of 64, got "
                f"{name}: N={out_features}, K={in_features}. Layer: {prefix}."
            )
        if in_features % group_size != 0:
            raise NotImplementedError(
                "VLLM_XPU_INC_WNA16_BACKEND=w4a8 requires K to be divisible "
                f"by group_size, got {name}: K={in_features}, "
                f"group_size={group_size}. Layer: {prefix}."
            )
    return group_size


class INCARKW4A8MoEMethod(INCARKWNA16MoEMethod):
    kernel_name = "W4A8"
    log_message = "Selected ARK XPU mixed W4A8/W4A16 MoE method."
    prefill_kernel_log_message = "Using ARK XPU W4A8 MoE kernel."
    decode_kernel_log_message = "Using ARK XPU W4A16 MoE kernel."

    def __init__(
        self,
        quant_config: MoeWNA16Config,
        moe: FusedMoEConfig,
    ) -> None:
        super().__init__(quant_config, moe)
        self.w13_moe_w4a8_prepacked: tuple[torch.Tensor, torch.Tensor, int] | None = (
            None
        )
        self.w2_moe_w4a8_prepacked: tuple[torch.Tensor, torch.Tensor, int] | None = None
        self._use_w4a8_for_current_apply = False

    def _has_ark_moe_kernel(self, is_available, ark, xpu_lib) -> bool:
        del xpu_lib
        return has_ark_w4a8_moe_kernel(is_available, ark)

    def create_weights(self, layer, *args, **kwargs) -> None:
        super().create_weights(layer, *args, **kwargs)
        layer.process_weights_after_loading = partial(self._refresh_prepacks, layer)

    def process_weights_after_loading(self, layer) -> None:
        if self.activation is None:
            self._setup_common_moe_state(layer)

        for prefix in ("w13", "w2"):
            weight_name, scale_name = f"{prefix}_qweight", f"{prefix}_scales"
            qweight = layer.get_parameter(weight_name).detach().contiguous()
            scales = layer.get_parameter(scale_name).detach().contiguous()
            replace_parameter(layer, weight_name, qweight.bitwise_xor_(0x88))
            replace_parameter(layer, scale_name, scales)

    def _refresh_prepacks(self, layer) -> None:
        """Build eager packs or refresh existing packs after either reload format."""
        eager = _w4a8_eager_prepack_enabled()
        if eager or self.w13_moe_w4a8_prepacked is not None:
            self.w13_moe_w4a8_prepacked = self._refresh_w4a8_prepack(
                (layer.w13_qweight, layer.w13_scales, layer.group_size),
                self.w13_moe_w4a8_prepacked,
            )
        if eager or self.w2_moe_w4a8_prepacked is not None:
            self.w2_moe_w4a8_prepacked = self._refresh_w4a8_prepack(
                (layer.w2_qweight, layer.w2_scales, layer.group_size),
                self.w2_moe_w4a8_prepacked,
            )

    def _refresh_w4a8_prepack(
        self,
        packed: tuple[torch.Tensor, torch.Tensor, int],
        previous: tuple[torch.Tensor, torch.Tensor, int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        fresh = self._prepack_w4a8_moe_weight(packed)
        if previous is None:
            return fresh
        if previous[2] != fresh[2] or any(
            (old.shape, old.stride(), old.dtype, old.device)
            != (new.shape, new.stride(), new.dtype, new.device)
            for old, new in zip(previous[:2], fresh[:2])
        ):
            raise RuntimeError("ARK W4A8 MoE reload cannot change the prepack layout.")
        previous[0].copy_(fresh[0])
        previous[1].copy_(fresh[1])
        return previous

    def _prepack_w4a8_moe_weight(
        self,
        packed: tuple[torch.Tensor, torch.Tensor, int],
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        qweight, scales, group_size = packed
        return self.ark.moe_w4a8_prepack(
            qweight,
            scales,
            group_size=group_size,
        )

    def _apply_w4a8_moe_prefill(
        self,
        x: torch.Tensor,
        rows_per_expert: torch.Tensor,
        prepacked: tuple[torch.Tensor, torch.Tensor, int],
    ) -> torch.Tensor:
        logger.info_once(self.prefill_kernel_log_message)
        weights_s8, wscales, block = prepacked
        return self.ark.moe_gemm_w4a8(
            x,
            weights_s8,
            wscales,
            rows_per_expert,
            rescale_block_size=block,
            phase="prefill",
        )

    def _apply_w4a16_moe_decode(
        self,
        x: torch.Tensor,
        rows_per_expert: torch.Tensor,
        packed: tuple[torch.Tensor, torch.Tensor, int],
    ) -> torch.Tensor:
        logger.info_once(self.decode_kernel_log_message)
        qweight, scales, group_size = packed
        return self.ark.moe_gemm_decode(
            x,
            qweight,
            rows_per_expert,
            scales=scales,
            weight_bits=4,
            group_size=group_size,
        )

    def _apply_expert_gemm(
        self,
        layer,
        x: torch.Tensor,
        rows_per_expert: torch.Tensor,
        *,
        gate_up: bool,
    ) -> torch.Tensor:
        qweight, scales = (
            (layer.w13_qweight, layer.w13_scales)
            if gate_up
            else (layer.w2_qweight, layer.w2_scales)
        )
        packed = qweight, scales, layer.group_size
        if not self._use_w4a8_for_current_apply:
            return self._apply_w4a16_moe_decode(x, rows_per_expert, packed)
        prepack_name = "w13_moe_w4a8_prepacked" if gate_up else "w2_moe_w4a8_prepacked"
        prepacked = getattr(self, prepack_name)
        if prepacked is None:
            prepacked = self._prepack_w4a8_moe_weight(packed)
            if x.device.type != "xpu" or not torch.xpu.is_current_stream_capturing():
                setattr(self, prepack_name, prepacked)
        return self._apply_w4a8_moe_prefill(x, rows_per_expert, prepacked)

    def _apply_with_prefill_kernel(
        self,
        use_w4a8_prefill: bool,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        previous = self._use_w4a8_for_current_apply
        self._use_w4a8_for_current_apply = use_w4a8_prefill
        try:
            return super().apply(
                layer,
                x,
                topk_weights,
                topk_ids,
                shared_experts,
                shared_experts_input,
            )
        finally:
            self._use_w4a8_for_current_apply = previous

    def apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        num_rows = x.shape[0]
        if num_rows == 0:
            return torch.empty_like(x)
        phase_rows = _moe_phase_rows(num_rows, topk_ids.shape[1])
        if len(phase_rows) == 1:
            return self._apply_with_prefill_kernel(
                phase_rows[0][2],
                layer,
                x,
                topk_weights,
                topk_ids,
                shared_experts,
                shared_experts_input,
            )

        output = torch.empty_like(x)
        for start, end, prefill in phase_rows:
            output[start:end] = self._apply_with_prefill_kernel(
                prefill,
                layer,
                x[start:end],
                topk_weights[start:end],
                topk_ids[start:end],
                shared_experts,
                shared_experts_input,
            )
        return output
