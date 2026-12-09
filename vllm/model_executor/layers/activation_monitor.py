# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Linear and MLP probes over residual-stream activations.

A probe reads the residual stream at one or more layer boundaries ("taps") and
returns a small vector of scores for each token. The model runner feeds it the
aux hidden states at the rows used for sampling, so each score row lines up
with the token predicted from that position.
"""

import hashlib
from itertools import chain

import torch
import torch.nn.functional as F
from safetensors.torch import load
from torch import nn

import vllm.envs as envs
from vllm.config.activation_monitor import (
    ActivationMonitorConfig,
    PerTapStandardization,
    ProbeSpec,
    RMSNormalization,
    resolve_probe_file,
)
from vllm.model_executor.determinism.batch_invariant import (
    addmm_batch_invariant,
    linear_batch_invariant,
)
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE

_WEIGHT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _batch_invariant(x: torch.Tensor) -> bool:
    # Hopper and Blackwell keep cuBLAS for aten matmuls in this mode, and
    # cuBLAS is not batch invariant for narrow projections like probe readouts.
    # The Triton kernels multiply float32 inputs at TF32 precision.
    return envs.VLLM_BATCH_INVARIANT and x.device.type in ("cuda", "xpu")


def _linear(x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
    if _batch_invariant(x):
        return linear_batch_invariant(x, layer.weight, layer.bias)
    return layer(x)


class _ProbeRMSNorm(nn.Module):
    """RMSNorm with the probe's training-time dtype round trips. `gain` is
    `[hidden_size]`, or `[num_taps, hidden_size]` for stacked taps."""

    def __init__(self, gain: torch.Tensor, normalization: RMSNormalization) -> None:
        super().__init__()
        self.register_buffer("gain", gain, persistent=False)
        self.epsilon = normalization.epsilon
        self.input_dtype = STR_DTYPE_TO_TORCH_DTYPE[normalization.input_dtype]
        self.output_dtype = STR_DTYPE_TO_TORCH_DTYPE[normalization.output_dtype]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.input_dtype).float()
        x = F.rms_norm(x, (x.shape[-1],), eps=self.epsilon) * self.gain
        return x.to(self.input_dtype).to(self.output_dtype)


class LinearProbe(nn.Module):
    """`bias + sum_t norm_t(x_t) @ W_t`, accumulated in float32.

    The taps are stacked and projected with one matmul; the runner still
    gathers each tap's rows separately.
    """

    def __init__(
        self,
        weights: list[torch.Tensor],
        bias: torch.Tensor,
        norm: _ProbeRMSNorm | None,
    ) -> None:
        super().__init__()
        # [num_taps * hidden_size, num_outputs]
        self.register_buffer(
            "weight", torch.cat([w.t() for w in weights]), persistent=False
        )
        self.register_buffer("bias", bias, persistent=False)
        self.norm = norm

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        x = torch.stack(taps, dim=1)
        if self.norm is not None:
            x = self.norm(x)
        x = x.flatten(1).float()
        if _batch_invariant(x):
            return addmm_batch_invariant(self.bias, x, self.weight)
        return torch.addmm(self.bias, x, self.weight)


class MLPProbe(nn.Module):
    """`readout(gelu(feature(norm(x))))` over a single tap."""

    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        compute_dtype: torch.dtype,
        norm: _ProbeRMSNorm | None,
    ) -> None:
        super().__init__()
        self.norm = norm
        self.compute_dtype = compute_dtype
        # Explicit dtypes, so neither layer follows torch's default dtype.
        self.feature = nn.Linear(
            *tensors["feature.weight"].shape[::-1], dtype=compute_dtype
        )
        self.readout = nn.Linear(
            *tensors["readout.weight"].shape[::-1], dtype=torch.float32
        )
        self.feature.load_state_dict(
            {"weight": tensors["feature.weight"], "bias": tensors["feature.bias"]}
        )
        self.readout.load_state_dict(
            {"weight": tensors["readout.weight"], "bias": tensors["readout.bias"]}
        )

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        (x,) = taps
        if self.norm is not None:
            x = self.norm(x)
        features = _linear(x.to(self.compute_dtype), self.feature)
        return _linear(F.gelu(features).float(), self.readout)


class ActivationMonitor(nn.Module):
    """A loaded probe and the aux hidden state layers it reads."""

    def __init__(
        self, spec: ProbeSpec, probe: nn.Module, tap_layers: tuple[int, ...]
    ) -> None:
        super().__init__()
        self.spec = spec
        self.probe = probe
        # The decoder returns aux hidden states in ascending layer order.
        self.aux_layers = tuple(sorted(tap_layers))

    @torch.inference_mode()
    def forward(self, aux_hidden_states: list[torch.Tensor]) -> torch.Tensor:
        """Score `[num_rows, hidden_size]` aux hidden states, ordered as
        `aux_layers`. Returns float32 `[num_rows, num_outputs]`."""
        with torch.autocast(aux_hidden_states[0].device.type, enabled=False):
            return self.probe(aux_hidden_states)


def _check_shape(
    tensors: dict[str, torch.Tensor], name: str, shape: tuple[int, ...]
) -> torch.Tensor:
    tensor = tensors[name]
    if tuple(tensor.shape) != shape:
        raise ValueError(
            f"Activation monitor tensor {name!r} has shape {tuple(tensor.shape)}, "
            f"expected {shape}"
        )
    return tensor


def _check_tensor_names(
    tensors: dict[str, torch.Tensor],
    required: set[str],
    optional: set[str],
    context: str = "",
) -> None:
    # Also reject tensors the probe would not use: ignoring one, such as
    # `input_norm.weight` without rms_norm, would silently change the scores.
    missing = sorted(required - tensors.keys())
    unexpected = sorted(tensors.keys() - required - optional)
    problems = [f"missing {missing}"] if missing else []
    if unexpected:
        problems.append(f"unexpected {unexpected}")
    if problems:
        raise ValueError(
            "Activation monitor tensors do not match its config: "
            f"{', '.join(problems)}{context}"
        )


def _build_linear_probe(
    spec: ProbeSpec,
    tensors: dict[str, torch.Tensor],
    tap_layers: tuple[int, ...],
    hidden_size: int,
) -> LinearProbe:
    normalization = spec.normalization
    kind = normalization.kind
    # Linear checkpoints key their tensors by tap layer; the final-residual
    # tap is the model's layer count.
    parts = {
        "none": ("weight",),
        "rms_norm": ("weight", "gain"),
        "per_tap_standardization": ("weight", "mean", "scale"),
    }[kind]
    required = {f"layers.{layer}.{part}" for layer in tap_layers for part in parts}
    _check_tensor_names(
        tensors,
        required,
        optional={"bias"},
        context=(
            f"; taps {list(spec.tap_ids)} read layers {list(tap_layers)} with "
            f"{kind} normalization"
        ),
    )

    num_outputs = len(spec.outputs)
    hidden = (hidden_size,)
    bias = torch.zeros(num_outputs, dtype=torch.float64)
    if "bias" in tensors:
        bias = _check_shape(tensors, "bias", (num_outputs,)).double()
    weights: list[torch.Tensor] = []
    gains: list[torch.Tensor] = []
    # Stack in aux_layers order, the order the decoder returns the taps in.
    for key in sorted(tap_layers):
        layer = f"layers.{key}"
        weight = _check_shape(tensors, f"{layer}.weight", (num_outputs, hidden_size))
        weight = weight.double()
        if isinstance(normalization, PerTapStandardization):
            # Fold (x - mean) * scale into the weight and bias.
            weight = weight * _check_shape(tensors, f"{layer}.scale", hidden).double()
            mean = _check_shape(tensors, f"{layer}.mean", hidden).double()
            bias = bias - weight @ mean
        elif isinstance(normalization, RMSNormalization):
            gains.append(_check_shape(tensors, f"{layer}.gain", hidden))
        weights.append(weight.float())
    norm = None
    if isinstance(normalization, RMSNormalization):
        norm = _ProbeRMSNorm(torch.stack(gains), normalization)
    return LinearProbe(weights, bias.float(), norm)


def load_activation_monitor(
    config: ActivationMonitorConfig,
    hidden_size: int,
    num_hidden_layers: int,
    device: torch.device,
) -> ActivationMonitor:
    spec = config.spec
    tap_layers = spec.tap_layers(num_hidden_layers)
    # Hash and deserialize the same bytes.
    weights = resolve_probe_file(config, spec.weights).read_bytes()
    if spec.weights_sha256 is not None:
        digest = hashlib.sha256(weights).hexdigest()
        if digest != spec.weights_sha256.lower():
            raise ValueError(
                f"Activation monitor weights have SHA-256 {digest}, but its "
                f"config.json declares {spec.weights_sha256}"
            )
    tensors = load(weights)
    for name, tensor in sorted(tensors.items()):
        if tensor.dtype not in _WEIGHT_DTYPES:
            raise ValueError(
                f"Activation monitor tensor {name!r} has dtype {tensor.dtype}; "
                "expected float16, bfloat16, float32 or float64"
            )
        if (
            spec.weights_dtype is not None
            and tensor.dtype != STR_DTYPE_TO_TORCH_DTYPE[spec.weights_dtype]
        ):
            raise ValueError(
                f"Activation monitor tensor {name!r} has dtype {tensor.dtype}, but "
                f"its config.json declares weights_dtype {spec.weights_dtype}"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Activation monitor tensor {name!r} is not finite")

    num_outputs = len(spec.outputs)
    if spec.architecture == "linear":
        probe: nn.Module = _build_linear_probe(spec, tensors, tap_layers, hidden_size)
    else:
        normalization = spec.normalization
        required = {"feature.weight", "feature.bias", "readout.weight", "readout.bias"}
        if isinstance(normalization, RMSNormalization):
            required.add("input_norm.weight")
        _check_tensor_names(
            tensors,
            required,
            optional=set(),
            context=(
                f"; MLP probes with {normalization.kind} normalization "
                f"expect {sorted(required)}"
            ),
        )
        feature = tensors["feature.weight"]
        if feature.dim() != 2:
            raise ValueError("MLP probes need a 2-D 'feature.weight' tensor")
        feature_size = feature.shape[0]
        if spec.feature_size is not None and spec.feature_size != feature_size:
            raise ValueError(
                f"Activation monitor declares feature_size {spec.feature_size}, "
                f"but its weights have {feature_size}"
            )
        _check_shape(tensors, "feature.weight", (feature_size, hidden_size))
        _check_shape(tensors, "feature.bias", (feature_size,))
        _check_shape(tensors, "readout.weight", (num_outputs, feature_size))
        _check_shape(tensors, "readout.bias", (num_outputs,))
        norm = None
        if isinstance(normalization, RMSNormalization):
            gain = _check_shape(tensors, "input_norm.weight", (hidden_size,))
            norm = _ProbeRMSNorm(gain, normalization)
        probe = MLPProbe(tensors, STR_DTYPE_TO_TORCH_DTYPE[spec.compute_dtype], norm)
    # Casting to the compute dtype or folding normalization can overflow.
    for name, tensor in chain(probe.named_parameters(), probe.named_buffers()):
        if not torch.isfinite(tensor).all():
            raise ValueError(
                f"Activation monitor tensor {name!r} is not finite in {tensor.dtype}"
            )
    return ActivationMonitor(spec, probe, tap_layers).to(device)
