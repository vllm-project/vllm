# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 routed experts on CPU, computed in BF16.

Takes either checkpoint form:

* the released NVFP4 / MXFP8 experts (as declared per tensor in
  `hf_quant_config.json`), dequantized to BF16 after loading;
* BF16 experts (a checkpoint without the Inkling2 quantization config).

The resident weights are BF16 `w13 [E, 2I, H]` as `[gate | up]` halves and
`w2 [E, H, I]`. Released checkpoints interleave the w13 gate/up rows (row
`2i` gate, `2i + 1` up); BF16 checkpoints may declare
`"inkling2_cpu": {"w13_layout": "halves"}` in `config.json` for rows that
are already split.
"""

import torch
from torch import nn

from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.utils import replace_parameter, set_weight_attrs

# e2m1 code -> value (bit 3: sign).
_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)  # fmt: skip


def dequant_nvfp4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    amax: torch.Tensor,
    denominator: torch.Tensor,
) -> torch.Tensor:
    """fp32 `[E, N, K]` of packed e2m1 `[E, N, K / 2]` (low nibble first),
    e4m3 block scales `[E, N, K / 16]` and the per-expert outer scale
    `amax[E] / denominator` (ModelOpt NVFP4)."""
    e, n, half_k = packed.shape
    k = 2 * half_k
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32)
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(e, n, k)
    values = lut[codes.long()].view(e, n, k // 16, 16)
    outer = (amax.float() / denominator.float()).view(e, 1, 1, 1)
    return (values * scale.float().unsqueeze(-1) * outer).view(e, n, k)


def dequant_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """fp32 `[E, N, K]` of e4m3 `[E, N, K]` with ue8m0 scales `[E, N, K / 32]`."""
    e, n, k = weight.shape
    exponent = scale.to(torch.int32)
    factor = torch.exp2((exponent - 127).float())
    factor = torch.where(exponent == 255, float("nan"), factor)
    return (weight.float().view(e, n, k // 32, 32) * factor.unsqueeze(-1)).view(e, n, k)


def interleaved_to_halves(w13: torch.Tensor) -> torch.Tensor:
    """`[E, 2I, H]` interleaved (gate, up) rows -> `[gate rows; up rows]`."""
    return torch.cat((w13[:, 0::2], w13[:, 1::2]), dim=1)


class Inkling2CPUExperts(nn.Module):
    """Routed experts for the CPU forward (`cpu.ops.moe_bf16`)."""

    supports_lora = False

    def __init__(self, config, quant_format: str = "nvfp4") -> None:
        super().__init__()
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("Inkling2 on CPU supports tensor_parallel_size=1 only")
        vllm_config = get_current_vllm_config()
        e, h, i = config.n_routed_experts, config.hidden_size, config.intermediate_size
        self.num_experts, self.hidden_size, self.intermediate_size = e, h, i
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap
        # Released checkpoints carry the Inkling2 quantization config; BF16
        # ones have none.
        self.source = quant_format if vllm_config.quant_config is not None else "bf16"
        meta = getattr(vllm_config.model_config.hf_config, "inkling2_cpu", None)
        layout = meta.get("w13_layout") if isinstance(meta, dict) else None
        self.w13_interleaved = layout != "halves"
        if self.source == "bf16":
            self._register("w13_weight", (e, 2 * i, h), torch.bfloat16)
            self._register("w2_weight", (e, h, i), torch.bfloat16)
        elif self.source == "nvfp4":
            for name, (n, k) in (("w13", (2 * i, h)), ("w2", (h, i))):
                self._register(f"{name}_weight", (e, n, k // 2), torch.uint8)
                self._register(
                    f"{name}_weight_scale", (e, n, k // 16), torch.float8_e4m3fn
                )
                self._register(f"{name}_weight_amax", (e,), torch.float32)
                self._register(
                    f"{name}_weight_outer_scale_denominator", (1,), torch.float32
                )
        elif self.source == "mxfp8":
            for name, (n, k) in (("w13", (2 * i, h)), ("w2", (h, i))):
                self._register(f"{name}_weight", (e, n, k), torch.float8_e4m3fn)
                self._register(f"{name}_weight_scale", (e, n, k // 32), torch.uint8)
        else:
            raise ValueError(f"Unknown Inkling2 expert format {quant_format!r}")

    def _register(self, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
        set_weight_attrs(param, {"weight_loader": self._load})
        self.register_parameter(name, param)

    @staticmethod
    def _load(param: nn.Parameter, loaded: torch.Tensor) -> None:
        if loaded.shape != param.shape or loaded.dtype != param.dtype:
            raise ValueError(
                f"Inkling2 CPU experts: checkpoint tensor {tuple(loaded.shape)} "
                f"{loaded.dtype} != expected {tuple(param.shape)} {param.dtype}"
            )
        param.data.copy_(loaded)

    def process_weights_after_loading(self) -> None:
        """Make `w13_weight` / `w2_weight` BF16 (`[gate | up]` halves) and
        drop the quantized storage."""
        if self.source == "bf16":
            if self.w13_interleaved:
                w13 = self.get_parameter("w13_weight")
                w13.data = interleaved_to_halves(w13.data)
            return
        for name in ("w13", "w2"):
            weight = self.get_parameter(f"{name}_weight").data
            scale = self.get_parameter(f"{name}_weight_scale").data
            out = torch.empty(weight.shape[:2] + (self._k(name),), dtype=torch.bfloat16)
            # Per-expert chunks bound the fp32 temporaries.
            for e0 in range(0, weight.shape[0], 16):
                e1 = min(e0 + 16, weight.shape[0])
                if self.source == "nvfp4":
                    w = dequant_nvfp4(
                        weight[e0:e1],
                        scale[e0:e1],
                        self.get_parameter(f"{name}_weight_amax").data[e0:e1],
                        self.get_parameter(
                            f"{name}_weight_outer_scale_denominator"
                        ).data,
                    )
                else:
                    w = dequant_mxfp8(weight[e0:e1], scale[e0:e1])
                out[e0:e1] = w.to(torch.bfloat16)
            if name == "w13":
                out = interleaved_to_halves(out)
            replace_parameter(self, f"{name}_weight", out)
            suffixes = ["_weight_scale"]
            if self.source == "nvfp4":
                suffixes += ["_weight_amax", "_weight_outer_scale_denominator"]
            for suffix in suffixes:
                delattr(self, f"{name}{suffix}")

    def _k(self, name: str) -> int:
        return self.hidden_size if name == "w13" else self.intermediate_size
