# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec adapter and the linear layers of the draft model that apply it.

The draft model runs the target's own modules and their forward. A module with
adapted linear layers runs as a shallow copy (`with_lora`) in which these
layers add the adapter's low-rank product to their output, so the target's
modules and graphs stay unchanged.
"""

import copy
import os
from collections.abc import Collection
from itertools import accumulate
from typing import NamedTuple

import safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.lora.lora_model import LoRAModel
from vllm.lora.peft_helper import PEFTHelper
from vllm.model_executor.layers.quantization.online.nvfp4 import _quantize_nvfp4
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    prepare_fp4_layer_for_marlin,
)


class LoRAFactors(NamedTuple):
    """The factors of one adapter module, and where its product goes."""

    lora_a: torch.Tensor
    """A, [rank, input size]."""
    lora_b: torch.Tensor
    """B with the adapter's scale, [output rows, rank]."""
    offset: int
    """The first output column of the target layer that B's rows update."""


class SoloSpecLoRA:
    """The SoloSpec adapter: a PEFT LoRA adapter for linear layers of `model`,
    loaded with vLLM's LoRA loader. `targets` names the modules that the draft
    model can adapt, as the model names them before packing (for example
    `model.layers.1.mixer.q_proj`). A module of a packed layer
    (`packed_modules_mapping`) maps onto its slice of the packed layer's
    outputs. The factors stay on the CPU in `dtype`, with the adapter's scale
    in B."""

    def __init__(
        self,
        adapter_dir: str,
        model: nn.Module,
        targets: Collection[str],
        dtype: torch.dtype,
    ) -> None:
        peft = PEFTHelper.from_local_dir(adapter_dir, max_position_embeddings=None)
        errors = peft._validate_features()
        if peft.bias != "none":
            errors.append("SoloSpec does not support an adapter bias.")
        if errors:
            raise ValueError(" ".join(errors))
        # vLLM's loader skips saved embedding and LM head weights; SoloSpec
        # refuses every tensor that is not a LoRA factor, so that it never
        # applies only part of an adapter.
        path = os.path.join(adapter_dir, "adapter_model.safetensors")
        if not os.path.isfile(path):
            raise ValueError(f"SoloSpec reads the adapter's factors from {path}.")
        with safetensors.safe_open(path, framework="pt") as f:
            keys = f.keys()
        if other := sorted(
            key
            for key in keys
            if not key.endswith((".lora_A.weight", ".lora_B.weight"))
        ):
            raise ValueError(
                "SoloSpec takes LoRA factors (lora_A and lora_B weights) only. "
                f"The adapter in {adapter_dir} also holds {len(other)} other "
                f"tensors, for example {other[:3]}."
            )
        mapper = getattr(model, "hf_to_vllm_mapper", None)
        expected = {name.rsplit(".", 1)[-1] for name in targets}
        adapter = LoRAModel.from_local_checkpoint(
            adapter_dir,
            expected_lora_modules=expected,
            peft_helper=peft,
            device="cpu",
            weights_mapper=mapper.get_rename_mapper() if mapper else None,
        )
        if other := sorted(set(adapter.loras) - set(targets)) + sorted(
            adapter.modules_to_save
        ):
            raise ValueError(
                f"SoloSpec cannot apply the adapter in {adapter_dir} to {other}: "
                f"the draft model adapts {sorted(expected)} only, in the layers "
                "that have them."
            )

        packed = {
            module: (packed_name, index)
            for packed_name, modules in model.packed_modules_mapping.items()
            for index, module in enumerate(modules)
        }
        self.factors: dict[str, list[LoRAFactors]] = {}
        """The factors of each adapted linear layer, by its name in the model,
        in the order of their output columns."""
        for name, lora in sorted(adapter.loras.items()):
            if lora.lora_a is None or lora.lora_b is None:
                raise ValueError(f"The SoloSpec adapter's {name} lacks A or B.")
            parent, leaf = name.rsplit(".", 1)
            packed_name, index = packed.get(leaf, (leaf, None))
            layer_name = f"{parent}.{packed_name}"
            layer = model.get_submodule(layer_name)
            if index is None:
                offset, rows = 0, layer.output_size_per_partition
            else:
                sizes = layer.output_partition_sizes
                offset, rows = sum(sizes[:index]), sizes[index]
            inputs = layer.input_size_per_partition
            shapes = (tuple(lora.lora_a.shape), tuple(lora.lora_b.shape))
            if shapes != ((lora.rank, inputs), (rows, lora.rank)):
                raise ValueError(
                    f"The SoloSpec adapter's {name} has A {shapes[0]} and B "
                    f"{shapes[1]}, but its rank is {lora.rank} and the target's "
                    f"{name} maps {inputs} to {rows} features."
                )
            # Scaled in FP32 and rounded once to `dtype`.
            lora_b = (lora.scaling * lora.lora_b.float()).to(dtype)
            self.factors.setdefault(layer_name, []).append(
                LoRAFactors(lora.lora_a.to(dtype), lora_b, offset)
            )
        for factors in self.factors.values():
            factors.sort(key=lambda factor: factor.offset)


class LoRALinear(nn.Module):
    """A linear layer of the target with the adapter's update: the layer's own
    product, plus (x Aᵀ) Bᵀ of each adapter module in the output columns that
    the module updates. The layer computes its product with its own weight and
    kernel, in its own format; the update reads the same plain input. The A of
    all modules are stacked, so x Aᵀ is one product. With `nvfp4`, the factors
    are `NVFP4Factor`s and no copy in the model dtype stays."""

    def __init__(
        self, linear: nn.Module, factors: list[LoRAFactors], nvfp4: bool = False
    ) -> None:
        super().__init__()
        self.linear = linear
        device = next(linear.parameters()).device
        self.nvfp4 = nvfp4 and bool(factors)
        lora_a, factors_b = None, []
        if self.nvfp4:
            # The stacked A has one global scale: each module's A is scaled up
            # by a power of 2 towards the largest A, and its B's global scale
            # by the inverse, so B A is kept and no value outgrows the largest.
            dtype = factors[0].lora_a.dtype
            peaks = torch.stack([f.lora_a.abs().amax().float() for f in factors])
            ups = (peaks.amax() / peaks.clamp(min=1e-30)).log2().floor().exp2()
            self.lora_a_nvfp4 = NVFP4Factor(
                torch.cat([f.lora_a.to(device) * up for f, up in zip(factors, ups)]),
                dtype,
            )
            self.lora_b_nvfp4 = nn.ModuleList(
                NVFP4Factor(f.lora_b.to(device), dtype, 1 / up)
                for f, up in zip(factors, ups.tolist())
            )
        elif factors:
            lora_a = torch.cat([f.lora_a for f in factors]).to(device)
            factors_b = [f.lora_b for f in factors]
        self.register_buffer("lora_a", lora_a, persistent=False)
        for i, lora_b in enumerate(factors_b):
            self.register_buffer(f"lora_b_{i}", lora_b.to(device), persistent=False)
        ranks = [0, *accumulate(f.lora_a.shape[0] for f in factors)]
        # (first and last column of x Aᵀ, first output column) of each module.
        self.parts = tuple(
            (ranks[i], ranks[i + 1], f.offset) for i, f in enumerate(factors)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The layer's output with the adapter's update added in place, and the
        layer's output bias, as vLLM's linear layers return them."""
        output, bias = self.linear(x)
        if self.nvfp4:
            projected = self.lora_a_nvfp4(x)
            for (start, end, offset), lora_b in zip(self.parts, self.lora_b_nvfp4):
                output[:, offset : offset + lora_b.size_n] += lora_b(
                    projected[:, start:end]
                )
            return output, bias
        if self.lora_a is None:
            return output, bias
        projected = F.linear(x, self.lora_a)
        for i, (start, end, offset) in enumerate(self.parts):
            lora_b = getattr(self, f"lora_b_{i}")
            output[:, offset : offset + lora_b.shape[0]].addmm_(
                projected[:, start:end], lora_b.t()
            )
        return output, bias


class NVFP4Factor(nn.Module):
    """A factor of the adapter (outputs x inputs, inputs a multiple of 16) in
    NVFP4, for inputs in `dtype`: E2M1 codes, an E4M3 scale for each 16 inputs
    and an FP32 scale for the factor, times `scale`. Marlin's weight-only GEMM
    multiplies it with the plain input."""

    def __init__(
        self, weight: torch.Tensor, dtype: torch.dtype, scale: float = 1.0
    ) -> None:
        super().__init__()
        self.size_n, self.size_k = weight.shape
        if self.size_k % 16:
            raise ValueError(
                "SoloSpec's adapter_format nvfp4 needs factors with a multiple of "
                f"16 inputs (the adapter rank too), not {self.size_k}."
            )
        # The attributes that `prepare_fp4_layer_for_marlin` reads.
        self.output_size_per_partition = self.size_n
        self.input_size_per_partition = self.size_k
        self.params_dtype = dtype
        codes, scales, global_scale = _quantize_nvfp4(weight, weight.abs().amax())
        self.weight = nn.Parameter(codes, requires_grad=False)
        self.weight_scale = nn.Parameter(scales, requires_grad=False)
        self.weight_global_scale = nn.Parameter(
            global_scale * scale, requires_grad=False
        )
        prepare_fp4_layer_for_marlin(self)
        self.register_buffer(
            "workspace", marlin_make_workspace_new(weight.device), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_fp4_marlin_linear(
            x,
            self.weight,
            self.weight_scale,
            self.weight_global_scale,
            self.workspace,
            self.size_n,
            self.size_k,
        )


def with_lora(
    module: nn.Module,
    name: str,
    factors: dict[str, list[LoRAFactors]],
    nvfp4: bool = False,
) -> nn.Module:
    """`module`, named `name` in the model, with the adapter's update on its
    adapted linear layers (`factors`, as in `SoloSpecLoRA`; in NVFP4 with
    `nvfp4`). A module without adapted layers comes back as it is. Otherwise
    the result is a shallow copy of the module, with its own forward and the
    module's parameters, buffers and attributes, whose submodules are treated
    the same way. The module stays unchanged."""
    if name in factors:
        return LoRALinear(module, factors[name], nvfp4)
    if not any(key.startswith(f"{name}.") for key in factors):
        return module
    adapted = copy.copy(module)
    adapted._modules = {
        child_name: None
        if child is None
        else with_lora(child, f"{name}.{child_name}", factors, nvfp4)
        for child_name, child in module._modules.items()
    }
    return adapted
