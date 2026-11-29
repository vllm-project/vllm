# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Linear and MLP probes over residual-stream activations, and the feature
projection of minGRU probes.

A probe reads the residual stream at one or more layer boundaries ("taps") and
returns a small vector of scores for each token. The model runner feeds it the
aux hidden states at the rows used for sampling, so each score row lines up
with the token predicted from that position. A minGRU probe instead returns
features for every position, and the activation monitor scorer runs its
recurrence. See `docs/features/activation_monitors.md` for the checkpoint
format.
"""

import hashlib
from itertools import chain
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load
from torch import nn

import vllm.envs as envs
from vllm.config.activation_monitor import (
    ActivationMonitorConfig,
    ProbeSpec,
    resolve_probe_file,
)
from vllm.model_executor.determinism.batch_invariant import (
    addmm_batch_invariant,
    linear_batch_invariant,
)

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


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

    def __init__(self, gain: torch.Tensor, normalization: dict[str, Any]) -> None:
        super().__init__()
        self.register_buffer("gain", gain, persistent=False)
        self.epsilon = float(normalization["epsilon"])
        self.input_dtype = _DTYPES[normalization["input_dtype"]]
        self.output_dtype = _DTYPES[normalization["output_dtype"]]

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


class FeatureProbe(nn.Module):
    """`gelu(feature(norm(x)))` over a single tap, in `compute_dtype`.

    This is the stateless half of a minGRU probe: the engine exports these
    features and the activation monitor scorer runs the recurrence.
    """

    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        compute_dtype: torch.dtype,
        norm: _ProbeRMSNorm | None,
    ) -> None:
        super().__init__()
        self.norm = norm
        self.compute_dtype = compute_dtype
        self.feature = nn.Linear(*tensors["feature.weight"].shape[::-1])
        self.feature.load_state_dict(
            {"weight": tensors["feature.weight"], "bias": tensors["feature.bias"]}
        )
        self.feature.to(compute_dtype)

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        (x,) = taps
        if self.norm is not None:
            x = self.norm(x)
        return F.gelu(_linear(x.to(self.compute_dtype), self.feature))


class MLPProbe(FeatureProbe):
    """`readout(gelu(feature(norm(x))))` over a single tap."""

    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        compute_dtype: torch.dtype,
        norm: _ProbeRMSNorm | None,
    ) -> None:
        super().__init__(tensors, compute_dtype, norm)
        self.readout = nn.Linear(*tensors["readout.weight"].shape[::-1])
        self.readout.load_state_dict(
            {"weight": tensors["readout.weight"], "bias": tensors["readout.bias"]}
        )

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        return _linear(super().forward(taps).float(), self.readout)


class ActivationMonitor(nn.Module):
    """A loaded probe and the aux hidden state layers it reads."""

    def __init__(self, spec: ProbeSpec, probe: nn.Module, tap_layers: tuple[int, ...]):
        super().__init__()
        self.spec = spec
        self.probe = probe
        # The decoder returns aux hidden states in ascending layer order.
        self.aux_layers = tuple(sorted(tap_layers))
        self.tap_order = [self.aux_layers.index(layer) for layer in tap_layers]

    @property
    def exports_features(self) -> bool:
        """Whether `forward` returns minGRU features rather than scores."""
        return type(self.probe) is FeatureProbe

    @torch.inference_mode()
    def forward(self, aux_hidden_states: list[torch.Tensor]) -> torch.Tensor:
        """Score `[num_rows, hidden_size]` aux hidden states, ordered as
        `aux_layers`. Returns float32 `[num_rows, num_outputs]`, or
        `[num_rows, feature_size]` features in the probe's `compute_dtype`
        when `exports_features`."""
        with torch.autocast(aux_hidden_states[0].device.type, enabled=False):
            return self.probe([aux_hidden_states[i] for i in self.tap_order])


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


def _build_linear_probe(
    spec: ProbeSpec,
    tensors: dict[str, torch.Tensor],
    tap_layers: tuple[int, ...],
    hidden_size: int,
) -> LinearProbe:
    kind = spec.normalization_type
    if kind not in ("none", "rms_norm", "per_tap_standardization"):
        raise ValueError(f"Unsupported linear probe normalization: {kind!r}")

    # Linear checkpoints key their tensors by tap layer; the final-residual
    # tap is the model's layer count.
    layer_keys = sorted({int(k.split(".")[1]) for k in tensors if k != "bias"})
    if layer_keys != sorted(tap_layers):
        raise ValueError(
            f"Linear probe tensors for layers {layer_keys} do not match its "
            f"taps {spec.tap_ids}, which read layers {sorted(tap_layers)}"
        )

    num_outputs = len(spec.outputs)
    hidden = (hidden_size,)
    bias = torch.zeros(num_outputs, dtype=torch.float64)
    if "bias" in tensors:
        bias = _check_shape(tensors, "bias", (num_outputs,)).double()
    weights: list[torch.Tensor] = []
    gains: list[torch.Tensor] = []
    for key in tap_layers:
        layer = f"layers.{key}"
        weight = _check_shape(tensors, f"{layer}.weight", (num_outputs, hidden_size))
        weight = weight.double()
        if kind == "per_tap_standardization":
            # Fold (x - mean) * scale into the weight and bias.
            weight = weight * _check_shape(tensors, f"{layer}.scale", hidden).double()
            mean = _check_shape(tensors, f"{layer}.mean", hidden).double()
            bias = bias - weight @ mean
        elif kind == "rms_norm":
            gains.append(_check_shape(tensors, f"{layer}.gain", hidden))
        weights.append(weight.float())
    norm = _ProbeRMSNorm(torch.stack(gains), spec.normalization) if gains else None
    return LinearProbe(weights, bias.float(), norm)


def _build_feature_probe(
    spec: ProbeSpec,
    tensors: dict[str, torch.Tensor],
    hidden_size: int,
    num_outputs: int,
) -> FeatureProbe:
    """Check every minGRU tensor, but keep only the feature projection: the
    `memory.*` and `readout.*` tensors belong to the scorer."""
    assert spec.feature_size is not None and spec.memory_size is not None
    assert spec.input_dtype is not None
    h, f, m = hidden_size, spec.feature_size, spec.memory_size
    shapes = {
        "input_norm.weight": (h,),
        "feature.weight": (f, h),
        "feature.bias": (f,),
        "memory.input_norm.weight": (f,),
        "memory.gate.weight": (m, f),
        "memory.gate.bias": (m,),
        "memory.candidate.weight": (m, f),
        "memory.candidate.bias": (m,),
        "readout.weight": (num_outputs, m),
        "readout.bias": (num_outputs,),
    }
    if tensors.keys() != shapes.keys():
        raise ValueError(
            f"minGRU activation monitor tensors {sorted(tensors)} do not match "
            f"{sorted(shapes)}"
        )
    for name, shape in shapes.items():
        _check_shape(tensors, name, shape)
    norm = _ProbeRMSNorm(
        tensors["input_norm.weight"],
        {
            "epsilon": spec.rms_epsilon,
            "input_dtype": spec.input_dtype,
            "output_dtype": spec.input_dtype,
        },
    )
    return FeatureProbe(tensors, _DTYPES[spec.compute_dtype], norm)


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
    for name, tensor in tensors.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Activation monitor tensor {name!r} is not finite")

    if spec.hidden_size is not None and spec.hidden_size != hidden_size:
        raise ValueError(
            f"Activation monitor declares hidden_size {spec.hidden_size}, but "
            f"the model has {hidden_size}"
        )
    num_outputs = len(spec.outputs)
    if spec.architecture == "linear":
        probe: nn.Module = _build_linear_probe(spec, tensors, tap_layers, hidden_size)
    elif spec.architecture == "mingru":
        probe = _build_feature_probe(spec, tensors, hidden_size, num_outputs)
    else:
        if len(tap_layers) != 1:
            raise ValueError("MLP probes read exactly one tap")
        if spec.normalization_type not in ("none", "rms_norm"):
            raise ValueError(
                f"Unsupported MLP probe normalization: {spec.normalization_type!r}"
            )
        feature_size = tensors["feature.weight"].shape[0]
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
        if spec.normalization_type == "rms_norm":
            gain = _check_shape(tensors, "input_norm.weight", (hidden_size,))
            norm = _ProbeRMSNorm(gain, spec.normalization)
        probe = MLPProbe(tensors, _DTYPES[spec.compute_dtype], norm)
    # Casting to the compute dtype or folding normalization can overflow.
    for name, tensor in chain(probe.named_parameters(), probe.named_buffers()):
        if not torch.isfinite(tensor).all():
            raise ValueError(
                f"Activation monitor tensor {name!r} is not finite in {tensor.dtype}"
            )
    return ActivationMonitor(spec, probe, tap_layers).to(device)
