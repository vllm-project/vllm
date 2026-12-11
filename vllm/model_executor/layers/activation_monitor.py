# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Linear and MLP probes over residual-stream activations.

A probe reads the residual stream at one or more layer boundaries ("taps") and
returns a small vector of scores for each token. The model runner feeds it the
aux hidden states at the rows used for sampling, so each score row lines up
with the token predicted from that position. See
`docs/features/activation_monitors.md` for the checkpoint format.
"""

import hashlib
import itertools

import safetensors.torch
import torch
import torch.nn.functional as F
from torch import nn

import vllm.envs as envs
from vllm.config import activation_monitor as monitor_config
from vllm.model_executor.determinism import batch_invariant
from vllm.utils import torch_utils

_WEIGHT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _batch_invariant(x: torch.Tensor) -> bool:
    # Hopper and Blackwell keep cuBLAS for aten matmuls in this mode, and
    # cuBLAS is not batch invariant for narrow projections like probe readouts.
    # The Triton kernels multiply float32 inputs at TF32 precision.
    return envs.VLLM_BATCH_INVARIANT and x.device.type in ("cuda", "xpu")


def _linear(x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
    if _batch_invariant(x):
        return batch_invariant.linear_batch_invariant(
            x,
            layer.weight,
            layer.bias,
        )
    return layer(x)


def _dtype(name: monitor_config.ProbeDtype) -> torch.dtype:
    return torch_utils.STR_DTYPE_TO_TORCH_DTYPE[name]


class _ProbeRMSNorm(nn.Module):
    """RMSNorm with the probe's training-time dtype round trips.

    `gain` is `[hidden_size]` for one tap, or `[num_taps, hidden_size]` for
    stacked taps.
    """

    def __init__(
        self,
        gain: torch.Tensor,
        normalization: monitor_config.RMSNormalization,
    ) -> None:
        super().__init__()
        self.register_buffer("gain", gain, persistent=False)
        self.epsilon = normalization.epsilon
        self.input_dtype = _dtype(normalization.input_dtype)
        self.output_dtype = _dtype(normalization.output_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.input_dtype).float()
        x = F.rms_norm(x, (x.shape[-1],), eps=self.epsilon) * self.gain
        return x.to(self.input_dtype).to(self.output_dtype)


class _ProbeStandardization(nn.Module):
    """Per-tap `(x - mean) * scale` in float32.

    The mean is subtracted from the activations rather than folded into the
    probe's bias: folded, `bias - weight @ mean` rounds to float32 and can lose
    the bias entirely when the mean is large.
    """

    def __init__(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        super().__init__()
        # [num_taps, hidden_size]
        self.register_buffer("mean", mean.float(), persistent=False)
        self.register_buffer("scale", scale.float(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mean) * self.scale


class LinearProbe(nn.Module):
    """`bias + sum_t norm_t(x_t) @ W_t`, accumulated in float32.

    The taps are stacked and projected with one matmul; the runner still
    gathers each tap's rows separately.
    """

    def __init__(
        self,
        weights: list[torch.Tensor],
        bias: torch.Tensor,
        norm: nn.Module | None,
    ) -> None:
        super().__init__()
        # [num_taps * hidden_size, num_outputs]
        weight = torch.cat([w.t() for w in weights]).float()
        self.register_buffer("weight", weight, persistent=False)
        self.register_buffer("bias", bias.float(), persistent=False)
        self.norm = norm

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        """Scores the rows of every tap.

        Args:
            taps: One `[num_rows, hidden_size]` tensor per tap, in ascending
                layer order.

        Returns:
            Float32 scores of shape `[num_rows, num_outputs]`.

        """
        x = torch.stack(taps, dim=1)
        if self.norm is not None:
            x = self.norm(x)
        x = x.flatten(1).float()
        if _batch_invariant(x):
            return batch_invariant.addmm_batch_invariant(
                self.bias,
                x,
                self.weight,
            )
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
        layers = {"feature": self.feature, "readout": self.readout}
        for name, layer in layers.items():
            layer.load_state_dict(
                {
                    "weight": tensors[f"{name}.weight"],
                    "bias": tensors[f"{name}.bias"],
                }
            )

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        """Scores the rows of the probe's one tap.

        Args:
            taps: A single `[num_rows, hidden_size]` tensor.

        Returns:
            Float32 scores of shape `[num_rows, num_outputs]`.

        """
        (x,) = taps
        if self.norm is not None:
            x = self.norm(x)
        features = _linear(x.to(self.compute_dtype), self.feature)
        return _linear(F.gelu(features).float(), self.readout)


class ActivationMonitor(nn.Module):
    """A loaded probe and the aux hidden state layers it reads."""

    def __init__(
        self,
        spec: monitor_config.ProbeSpec,
        probe: nn.Module,
        tap_layers: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.spec = spec
        self.probe = probe
        # The decoder returns aux hidden states in ascending layer order.
        self.aux_layers = tuple(sorted(tap_layers))

    @torch.inference_mode()
    def forward(self, aux_hidden_states: list[torch.Tensor]) -> torch.Tensor:
        """Scores the aux hidden states of the rows used for sampling.

        Args:
            aux_hidden_states: One `[num_rows, hidden_size]` tensor per layer
                in `aux_layers`, in that order.

        Returns:
            Float32 scores of shape `[num_rows, num_outputs]`, one column per
            output of the probe.

        """
        with torch.autocast(aux_hidden_states[0].device.type, enabled=False):
            return self.probe(aux_hidden_states)


def _check_shape(
    tensors: dict[str, torch.Tensor],
    name: str,
    shape: tuple[int, ...],
) -> torch.Tensor:
    tensor = tensors[name]
    if tuple(tensor.shape) != shape:
        raise ValueError(
            f"Activation monitor tensor {name!r} has shape "
            f"{tuple(tensor.shape)}, expected {shape}"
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


def _read_tensors(
    config: monitor_config.ActivationMonitorConfig,
) -> dict[str, torch.Tensor]:
    """Reads the probe's weights and checks their digest, dtypes and values."""
    spec = config.spec
    # Hash and deserialize the same bytes.
    path = monitor_config.resolve_probe_file(config, spec.weights)
    weights = path.read_bytes()
    if spec.weights_sha256 is not None:
        digest = hashlib.sha256(weights).hexdigest()
        if digest != spec.weights_sha256.lower():
            raise ValueError(
                f"Activation monitor weights have SHA-256 {digest}, but its "
                f"config.json declares {spec.weights_sha256}"
            )
    tensors = safetensors.torch.load(weights)
    for name, tensor in sorted(tensors.items()):
        if tensor.dtype not in _WEIGHT_DTYPES:
            raise ValueError(
                f"Activation monitor tensor {name!r} has dtype {tensor.dtype}; "
                "expected float16, bfloat16, float32 or float64"
            )
        if spec.weights_dtype is not None and tensor.dtype != _dtype(
            spec.weights_dtype
        ):
            raise ValueError(
                f"Activation monitor tensor {name!r} has dtype "
                f"{tensor.dtype}, but its config.json declares weights_dtype "
                f"{spec.weights_dtype}"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(
                f"Activation monitor tensor {name!r} is not finite",
            )
    return tensors


def _build_linear_probe(
    spec: monitor_config.ProbeSpec,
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
    required: set[str] = set()
    for layer in tap_layers:
        required.update(f"layers.{layer}.{part}" for part in parts)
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
    bias = torch.zeros(num_outputs)
    if "bias" in tensors:
        bias = _check_shape(tensors, "bias", (num_outputs,))
    weights: list[torch.Tensor] = []
    stats: dict[str, list[torch.Tensor]] = {"gain": [], "mean": [], "scale": []}
    # Stack in aux_layers order, the order the decoder returns the taps in.
    for key in sorted(tap_layers):
        layer = f"layers.{key}"
        weights.append(
            _check_shape(
                tensors,
                f"{layer}.weight",
                (num_outputs, hidden_size),
            )
        )
        for part in parts[1:]:
            stats[part].append(_check_shape(tensors, f"{layer}.{part}", hidden))
    norm: nn.Module | None = None
    if isinstance(normalization, monitor_config.RMSNormalization):
        norm = _ProbeRMSNorm(torch.stack(stats["gain"]), normalization)
    elif isinstance(normalization, monitor_config.PerTapStandardization):
        norm = _ProbeStandardization(
            torch.stack(stats["mean"]), torch.stack(stats["scale"])
        )
    return LinearProbe(weights, bias, norm)


def _build_mlp_probe(
    spec: monitor_config.ProbeSpec,
    tensors: dict[str, torch.Tensor],
    hidden_size: int,
) -> MLPProbe:
    normalization = spec.normalization
    required = {
        "feature.weight",
        "feature.bias",
        "readout.weight",
        "readout.bias",
    }
    if isinstance(normalization, monitor_config.RMSNormalization):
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
    # An empty feature layer loads, but fails once it scores a batch.
    if feature_size == 0:
        raise ValueError(
            "Activation monitor tensor 'feature.weight' has no rows; MLP "
            "probes need a positive feature size"
        )
    if spec.feature_size is not None and spec.feature_size != feature_size:
        raise ValueError(
            f"Activation monitor declares feature_size {spec.feature_size}, "
            f"but its weights have {feature_size}"
        )
    num_outputs = len(spec.outputs)
    _check_shape(tensors, "feature.weight", (feature_size, hidden_size))
    _check_shape(tensors, "feature.bias", (feature_size,))
    _check_shape(tensors, "readout.weight", (num_outputs, feature_size))
    _check_shape(tensors, "readout.bias", (num_outputs,))
    norm = None
    if isinstance(normalization, monitor_config.RMSNormalization):
        gain = _check_shape(tensors, "input_norm.weight", (hidden_size,))
        norm = _ProbeRMSNorm(gain, normalization)
    return MLPProbe(tensors, _dtype(spec.compute_dtype), norm)


def load_activation_monitor(
    config: monitor_config.ActivationMonitorConfig,
    hidden_size: int,
    num_hidden_layers: int,
    device: torch.device,
) -> ActivationMonitor:
    """Loads a probe's weights and checks them against its config and model.

    Args:
        config: The probe to load.
        hidden_size: The served model's hidden size.
        num_hidden_layers: The served model's layer count, which is the layer
            the `model.final_residual` tap reads.
        device: The device to load the probe onto.

    Returns:
        The probe, with all its weights on `device`.

    Raises:
        ValueError: The weights do not match their declared SHA-256 or dtype,
            are not finite (also after casting to the dtypes the probe
            computes in), or their tensor names or shapes do not match the
            probe's config and the model. Errors reading the weights file,
            locally or from the Hugging Face Hub, are raised as they are.

    """
    spec = config.spec
    tap_layers = spec.tap_layers(num_hidden_layers)
    tensors = _read_tensors(config)
    probe: nn.Module
    if spec.architecture == "linear":
        probe = _build_linear_probe(spec, tensors, tap_layers, hidden_size)
    else:
        probe = _build_mlp_probe(spec, tensors, hidden_size)
    # Casting to the dtypes the probe computes in can overflow.
    named_tensors = itertools.chain(
        probe.named_parameters(),
        probe.named_buffers(),
    )
    for name, tensor in named_tensors:
        if not torch.isfinite(tensor).all():
            raise ValueError(
                f"Activation monitor tensor {name!r} is not finite in {tensor.dtype}"
            )
    return ActivationMonitor(spec, probe, tap_layers).to(device)
