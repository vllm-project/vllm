# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence as GenericSequence
from dataclasses import dataclass
from typing import cast

import torch
import torch.types

from vllm.lora.peft_helper import PEFTHelper
from vllm.utils.torch_utils import PIN_MEMORY


class LoRALayerWeights:
    """LoRA weights for a layer composed of two low rank matrixes."""

    def __init__(
        self,
        module_name: str,
        rank: int,
        lora_alpha: int,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float | None = None,
    ) -> None:
        self.module_name = module_name
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.lora_a = lora_a
        self.lora_b = lora_b

        if scaling is None:
            self.scaling = self.lora_alpha / self.rank
        else:
            self.scaling = scaling

    def optimize(self) -> "LoRALayerWeights":
        """Optimize the LoRA by merging the scaling into lora_b."""
        if self.scaling == 1:
            return self
        self.lora_b = self.lora_b * self.scaling
        self.scaling = 1
        return self

    @property
    def input_dim(self) -> int:
        return self.lora_a.shape[1]

    @property
    def output_dim(self) -> int:
        return self.lora_b.shape[0]

    @property
    def is_packed(self) -> bool:
        return False

    @classmethod
    def from_config(
        cls,
        module_name: str,
        peft_helper: PEFTHelper,
        peft_module_name: str | None = None,
    ) -> "LoRALayerWeights":
        """`peft_module_name` is the module name in the adapter checkpoint, used
        to resolve `rank_pattern` / `alpha_pattern`. Defaults to `module_name`.
        """
        rank, scaling = peft_helper.get_rank_and_scaling(
            peft_module_name or module_name
        )
        # lora_a and lora_b are set to None for config-based construction
        return cls(
            module_name,
            rank,
            peft_helper.lora_alpha,
            None,
            None,
            scaling,
        )

    @classmethod
    def create_dummy_lora_weights(
        cls,
        module_name: str,
        input_dim: int,
        output_dim: int,
        rank: int,
        dtype: torch.dtype,
        device: torch.types.Device,
    ) -> "LoRALayerWeights":
        pin_memory = str(device) == "cpu" and PIN_MEMORY
        lora_a = torch.zeros(
            [rank, input_dim], dtype=dtype, device=device, pin_memory=pin_memory
        )
        lora_b = torch.zeros(
            [output_dim, rank], dtype=dtype, device=device, pin_memory=pin_memory
        )

        return cls(
            module_name,
            rank=rank,
            lora_alpha=1,
            lora_a=lora_a,
            lora_b=lora_b,
        )


class PackedLoRALayerWeights(LoRALayerWeights):
    """LoRA used for packed layers (eg. qkv_proj)."""

    def __init__(
        self,
        module_name: str,
        rank: int,
        lora_alphas: list[int | None],
        lora_a: list[torch.Tensor | None],
        lora_b: list[torch.Tensor | None],
        scaling: list[float] | None = None,
    ) -> None:
        super().__init__(
            module_name=module_name,
            rank=rank,
            lora_alpha=0,
            lora_a=lora_a,
            lora_b=lora_b,
            scaling=scaling,
        )
        self.lora_alphas = lora_alphas
        if scaling is None:
            self.scaling = [
                lora_alpha / self.rank  # noqa
                for lora_alpha in self.lora_alphas
            ]

    @classmethod
    def pack(
        cls, loras: GenericSequence["LoRALayerWeights | None"]
    ) -> "PackedLoRALayerWeights":
        """Pack a list of LoRAs into a single LoRA.

        If LoRA is None, it signifies that the submodule does not have a LoRA.
        """
        first_lora = next(lora for lora in loras if lora is not None)
        for lora in loras:
            if lora is None:
                continue
            lora.optimize()
        rank = first_lora.rank
        module_name = first_lora.module_name
        obj = cls(
            module_name,
            rank,
            [lora.lora_alpha if lora is not None else None for lora in loras],
            [lora.lora_a if lora is not None else None for lora in loras],
            [lora.lora_b if lora is not None else None for lora in loras],
            scaling=[1 if lora is not None else None for lora in loras],
        )
        return obj

    @classmethod
    def pack_moe(
        cls,
        loras: GenericSequence["LoRALayerWeights | None"],
        module_name: str,
        is_non_gated_moe: bool = False,
    ) -> "PackedLoRALayerWeights":
        """Pack expert-major (w1, w2, w3) triples, allowing untargeted projections."""
        assert len(loras) % 3 == 0
        num_experts = len(loras) // 3
        first_lora = next((lora for lora in loras[:3] if lora is not None), None)
        if first_lora is None:
            raise ValueError(f"{module_name} is missing LoRA weights for expert 0.")
        for lora in loras:
            if lora is not None and (lora.lora_a is None or lora.lora_b is None):
                raise ValueError(f"Incomplete LoRA A/B pair for {lora.module_name}.")

        lora_a: list[torch.Tensor | None] = []
        lora_b: list[torch.Tensor | None] = []
        scaling: list[float] = []
        for i in range(3):
            if is_non_gated_moe and i == 2:
                # Reuse w1 without applying its scaling twice.
                lora_a.append(lora_a[0])
                lora_b.append(lora_b[0])
                scaling.append(1.0)
                continue

            experts = [lora for lora in loras[i::3] if lora is not None]
            if not experts and not is_non_gated_moe:
                # set_lora resets the slot before copying. Rank-zero factors
                # leave it zero without allocating full-size dummy weights.
                in_dim, out_dim = first_lora.input_dim, first_lora.output_dim
                if i == 1 or first_lora is loras[1]:
                    # w2 reverses the input/output dimensions of w1 and w3.
                    in_dim, out_dim = out_dim, in_dim
                lora_a.append(first_lora.lora_a.new_empty((num_experts, 0, in_dim)))
                lora_b.append(first_lora.lora_b.new_empty((num_experts, out_dim, 0)))
                scaling.append(1.0)
                continue
            if len(experts) != num_experts:
                raise ValueError(
                    f"{module_name} is missing LoRA weights for w{i + 1} "
                    f"on {num_experts - len(experts)} of {num_experts} experts."
                )
            if len({lora.lora_a.shape[0] for lora in experts}) > 1:
                raise ValueError(
                    f"The experts of {module_name} have different LoRA ranks for "
                    "the same projection, which is not supported."
                )
            # The packed LoRA has one scaling per projection, so fold it into
            # lora_b where the experts differ (e.g. from alpha_pattern).
            if len({lora.scaling for lora in experts}) > 1:
                for lora in experts:
                    lora.optimize()
            lora_a.append(torch.stack([lora.lora_a for lora in experts]))
            lora_b.append(torch.stack([lora.lora_b for lora in experts]))
            scaling.append(experts[0].scaling)

        return cls(
            module_name,
            first_lora.rank,
            [first_lora.lora_alpha] * 3,
            lora_a,
            lora_b,
            scaling=scaling,
        )

    @classmethod
    def pack_moe_stacked(
        cls,
        loras: GenericSequence["LoRALayerWeights | None"],
        module_name: str,
    ) -> "PackedLoRALayerWeights":
        """Pack pre-stacked (3D) w1/w2/w3 expert LoRAs into a single LoRA.

        Unlike `pack_moe`, which stacks one 2D tensor per expert, this
        expects each of the three input LoRAs to already carry the expert
        dimension (`experts.w{1,2,3}`). It is used for "shared-outer"
        adapters where some factors are shared across experts (expert-dim 1)
        and cannot be reconstructed by stacking per-expert tensors. The
        produced `lora_a`/`lora_b` are the `[w1, w2, w3]` lists that
        `FusedMoEWithLoRA.set_lora` consumes directly.
        """
        assert len(loras) == 3, (
            "shared-outer expert LoRA expects exactly w1/w2/w3 stacked tensors"
        )
        w1_lora, w2_lora, w3_lora = loras
        assert w1_lora is not None and w2_lora is not None and w3_lora is not None
        rank = w1_lora.rank
        lora_alpha = w1_lora.lora_alpha
        return cls(
            module_name,
            rank,
            [lora_alpha, lora_alpha, lora_alpha],
            [w1_lora.lora_a, w2_lora.lora_a, w3_lora.lora_a],
            [w1_lora.lora_b, w2_lora.lora_b, w3_lora.lora_b],
            scaling=[w1_lora.scaling, w2_lora.scaling, w3_lora.scaling],
        )

    def optimize(self) -> "PackedLoRALayerWeights":
        """Optimize the LoRA by merging the scaling into lora_b."""
        scaling = cast("list[float | None]", self.scaling)
        for i in range(len(self.lora_b)):
            lora_b = self.lora_b[i]
            scale = scaling[i]
            if scale == 1 or lora_b is None:
                continue
            assert scale is not None
            self.lora_b[i] = lora_b * scale
            scaling[i] = 1
        return self

    @property
    def input_dim(self) -> int:
        raise NotImplementedError()

    @property
    def output_dim(self) -> int:
        raise NotImplementedError()

    @property
    def is_packed(self) -> bool:
        return True


@dataclass(slots=True)
class LoRAFullModuleWeights:
    """LoRA weights for classification layers."""

    module_name: str
    weight: torch.Tensor
    bias: torch.Tensor | None = None

    def pin_memory(self) -> None:
        self.weight = self.weight.pin_memory()
        if self.bias is not None:
            self.bias = self.bias.pin_memory()
