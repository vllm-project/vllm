# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import cast

import torch

from vllm.distributed import get_pcp_group, get_tp_group
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig


def can_use_pcp_o_proj(
    quant_config: QuantizationConfig | None,
    prefix: str,
    input_size: int,
    parallel_size: int,
    *,
    load_format: str = "auto",
) -> bool:
    if load_format in ("sharded_state", "runai_streamer_sharded", "tensorizer"):
        return False
    if input_size % parallel_size:
        return False
    if quant_config is None:
        return True

    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        is_layer_skipped,
    )
    from vllm.model_executor.layers.quantization.w4afp8 import W4AFP8Config

    if type(quant_config) not in (Fp8Config, W4AFP8Config):
        return False
    quant_config = cast(Fp8Config, quant_config)
    if quant_config.online_quantization_config is not None:
        return False
    if is_layer_skipped(
        prefix,
        quant_config.ignored_layers,
        quant_config.packed_modules_mapping,
        match_mode=quant_config.ignored_layers_match_mode,
    ):
        return True
    return (
        quant_config.is_checkpoint_fp8_serialized
        and quant_config.activation_scheme == "dynamic"
        and tuple(quant_config.weight_block_size or ()) == (128, 128)
        and input_size // parallel_size % 128 == 0
    )


class PCPOProj(RowParallelLinear):
    """Shard O's input features across PCP while preserving local token ownership."""

    requires_unquantized_input = True
    supports_tp_rank_weight_export = False

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        bias: bool = False,
        reduce_results: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        if bias or reduce_results:
            raise ValueError("PCPOProj requires bias=False and reduce_results=False")
        self.pcp_group = get_pcp_group()
        tp_group = get_tp_group()
        super().__init__(
            input_size,
            output_size,
            bias=False,
            reduce_results=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            tp_rank=tp_group.rank_in_group * self.pcp_group.world_size
            + self.pcp_group.rank_in_group,
            tp_size=tp_group.world_size * self.pcp_group.world_size,
        )

    def forward(self, input_: torch.Tensor) -> tuple[torch.Tensor, None]:
        pcp_size = self.pcp_group.world_size
        gathered = self.pcp_group.all_gather(input_.contiguous(), dim=0)
        gathered = gathered.view(-1, pcp_size, self.input_size_per_partition)[
            :, self.pcp_group.rank_in_group
        ].contiguous()
        partial, _ = super().forward(gathered)
        return self.pcp_group.reduce_scatter(partial, dim=0), None
