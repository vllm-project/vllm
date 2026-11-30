# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for activation monitors."""

import hashlib
import math
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

import msgspec
import regex as re
from pydantic import Field

from vllm.config.utils import CompileFactors, config, get_compile_factors
from vllm.transformers_utils.repo_utils import hf_api, resolve_revision

if TYPE_CHECKING:
    from vllm.config.model import ModelConfig

FINAL_RESIDUAL_TAP = "model.final_residual"
_LAYER_TAP = re.compile(r"layer\.(\d+)\.input")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_RMS_DTYPES = ("float32", "float16", "bfloat16")


class ProbeOutput(msgspec.Struct, frozen=True):
    name: str
    score_type: str


class ProbeModelIdentity(msgspec.Struct, frozen=True):
    id: str | None = None
    revision: str | None = None


class ProbeSpec(msgspec.Struct, frozen=True, kw_only=True):
    """The `config.json` of a probe directory."""

    format_version: Literal[1]
    architecture: Literal["linear", "mlp", "mingru"]
    weights: str
    tap_ids: tuple[str, ...]
    outputs: tuple[ProbeOutput, ...]
    weights_sha256: str | None = None
    base_model: ProbeModelIdentity | None = None
    hidden_size: int | None = None
    feature_size: int | None = None
    compute_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    normalization: dict[str, Any] | None = None
    memory_size: int | None = None
    input_dtype: Literal["float32", "bfloat16"] | None = None
    rms_epsilon: float = 1e-6
    pool_window: int = 1

    def __post_init__(self) -> None:
        weights = PurePosixPath(self.weights)
        if (
            not self.weights
            or "\\" in self.weights
            or weights.is_absolute()
            or ".." in weights.parts
        ):
            raise ValueError(
                f"Activation monitor weights {self.weights!r} must be a relative "
                "path inside the probe directory"
            )
        if self.weights_sha256 is not None and not _SHA256.fullmatch(
            self.weights_sha256
        ):
            raise ValueError(
                "Activation monitor weights_sha256 must be a SHA-256 digest"
            )
        names = [output.name for output in self.outputs]
        if not names or len(set(names)) != len(names):
            raise ValueError(
                f"Activation monitor outputs must have unique names: {names}"
            )
        if self.normalization_type == "rms_norm":
            _check_rms_normalization(self.normalization)
        if self.architecture == "mingru":
            self._check_mingru()

    def _check_mingru(self) -> None:
        sizes = (self.hidden_size, self.feature_size, self.memory_size)
        if any(size is None or size <= 0 for size in sizes):
            raise ValueError(
                "minGRU activation monitors need positive hidden_size, "
                "feature_size and memory_size"
            )
        if self.input_dtype is None or self.compute_dtype == "float16":
            raise ValueError(
                "minGRU activation monitors need input_dtype and a float32 or "
                "bfloat16 compute_dtype"
            )
        if self.pool_window <= 0:
            raise ValueError("Activation monitor pool_window must be positive")
        if not math.isfinite(self.rms_epsilon) or self.rms_epsilon <= 0:
            raise ValueError(
                "Activation monitor rms_epsilon must be finite and positive"
            )
        if len(self.tap_ids) != 1:
            raise ValueError("minGRU activation monitors read exactly one tap")

    @property
    def normalization_type(self) -> str:
        return (self.normalization or {}).get("type", "none")

    def tap_layers(self, num_hidden_layers: int) -> tuple[int, ...]:
        """The aux hidden state layer index of each tap, in tap order."""
        layers = []
        for tap in self.tap_ids:
            if tap == FINAL_RESIDUAL_TAP:
                layers.append(num_hidden_layers)
            elif (match := _LAYER_TAP.fullmatch(tap)) is not None:
                # The residual at the model's depth is `model.final_residual`.
                if int(match[1]) >= num_hidden_layers:
                    raise ValueError(
                        f"Activation monitor tap {tap!r} exceeds the model's "
                        f"{num_hidden_layers} layers; use {FINAL_RESIDUAL_TAP!r} "
                        "for the final residual"
                    )
                layers.append(int(match[1]))
            else:
                raise ValueError(f"Unsupported activation monitor tap: {tap!r}")
        if not layers or len(set(layers)) != len(layers):
            raise ValueError(f"Activation monitor taps must be unique: {self.tap_ids}")
        return tuple(layers)


def _check_rms_normalization(normalization: dict[str, Any]) -> None:
    # Like the probe format's reference loader, require the training-time
    # dtypes rather than guess them: a wrong guess silently shifts scores.
    missing = [
        key
        for key in ("epsilon", "input_dtype", "output_dtype")
        if key not in normalization
    ]
    if missing:
        raise ValueError(f"Activation monitor rms_norm normalization needs {missing}")
    epsilon = normalization["epsilon"]
    if (
        not isinstance(epsilon, (int, float))
        or isinstance(epsilon, bool)
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError(
            "Activation monitor rms_norm epsilon must be finite and positive"
        )
    for key in ("input_dtype", "output_dtype"):
        if normalization[key] not in _RMS_DTYPES:
            raise ValueError(
                f"Activation monitor rms_norm {key} must be one of {_RMS_DTYPES}, "
                f"not {normalization[key]!r}"
            )


@config
class ActivationMonitorConfig:
    """A probe that scores the residual stream of every sampled token."""

    model: str = Field(min_length=1)
    """Local probe directory or Hugging Face repository ID. The directory must
    contain a `config.json` describing the probe and its safetensors weights."""

    revision: str | None = None
    """Hugging Face revision of the probe. Resolved to a commit at startup so
    every process loads the same files."""

    name: str = Field(default="probe", min_length=1)
    """Name of the probe in score pages, as the scorer's `--name`."""

    sidecar: str | None = None
    """ZeroMQ address the activation monitor scorer listens on, such as
    `ipc:///run/vllm/iris.sock`. Required for stateful (`mingru`) probes: the
    engine exports their per-token features and the scorer runs the
    recurrence. Every generation request is then monitored."""

    def __post_init__(self) -> None:
        if not Path(self.model).expanduser().is_dir():
            self.revision = _resolve_commit(self.model, self.revision)
        self._spec = msgspec.json.decode(
            resolve_probe_file(self, "config.json").read_bytes(), type=ProbeSpec
        )
        if self.stateful != (self.sidecar is not None):
            raise ValueError(
                "Activation monitor `sidecar` is required for minGRU probes and "
                f"unsupported for {self._spec.architecture} probes, which the "
                "engine scores inline"
            )

    @property
    def spec(self) -> ProbeSpec:
        return self._spec

    @property
    def stateful(self) -> bool:
        """Whether the probe keeps state across tokens, so the engine exports
        features to the sidecar scorer instead of scoring."""
        return self._spec.architecture == "mingru"

    @property
    def outputs(self) -> list[dict[str, str]]:
        """Name and score type of each score column, in column order."""
        return [msgspec.structs.asdict(output) for output in self._spec.outputs]

    def verify_with_model_config(self, model_config: "ModelConfig") -> None:
        base = self._spec.base_model
        if base is not None and base.id is not None:
            served = model_config.model
            cached = "models--" + base.id.replace("/", "--")
            if served != base.id and cached not in Path(served).parts:
                raise ValueError(
                    f"Activation monitor {self.model} was trained on {base.id}, "
                    f"but the served model is {served}"
                )
        if base is not None and base.revision is not None:
            served_commit = _served_commit(model_config)
            if served_commit is None or served_commit != base.revision.lower():
                raise ValueError(
                    f"Activation monitor {self.model} was trained on revision "
                    f"{base.revision} of its base model, but the served model's "
                    f"revision is {served_commit or 'unknown'}. Set "
                    "base_model.revision to null to skip this check."
                )
        hf_config = model_config.hf_text_config
        self._spec.tap_layers(hf_config.num_hidden_layers)

    def compile_factors(self) -> CompileFactors:
        # The taps decide which aux hidden states the compiled model returns.
        factors = get_compile_factors(self, {"model", "revision", "name", "sidecar"})
        factors["tap_ids"] = list(self._spec.tap_ids)
        return factors


def _served_commit(model_config: "ModelConfig") -> str | None:
    """The commit of the served weights: the resolved Hub revision, or the
    snapshot directory of a local Hugging Face cache path."""
    revision = model_config.revision
    commit = getattr(revision, "resolved", revision)
    if commit is not None and _COMMIT.fullmatch(commit):
        return commit
    parts = Path(model_config.model).parts
    for name, child in zip(parts, parts[1:]):
        if name == "snapshots" and _COMMIT.fullmatch(child):
            return child
    return None


def _resolve_commit(repo_id: str, revision: str | None) -> str:
    if revision is not None and _COMMIT.fullmatch(revision):
        return revision
    resolved = resolve_revision(repo_id, revision)
    commit = getattr(resolved, "resolved", None)
    if commit is None or not _COMMIT.fullmatch(commit):
        raise ValueError(
            f"Could not resolve revision {revision or 'main'!r} of activation "
            f"monitor {repo_id} to a commit. Check the repository and revision, "
            "or download it and pass the local directory."
        )
    return commit


def resolve_probe_file(config: ActivationMonitorConfig, filename: str) -> Path:
    local = Path(config.model).expanduser()
    if local.is_dir():
        return local / filename
    return Path(
        hf_api().hf_hub_download(config.model, filename, revision=config.revision)
    )


# Spec fields that name or describe the probe without changing its scores.
_UNSCORED_SPEC_FIELDS = ("weights", "weights_sha256", "base_model")


def probe_digest(spec: ProbeSpec, weights: bytes) -> str:
    """SHA-256 of the probe weights and of every spec field that changes the
    features or scores, such as `pool_window`, `compute_dtype` and `outputs`.
    The engine and the sidecar scorer compare it whether they name the probe
    by Hub ID or local path."""
    fields = msgspec.to_builtins(spec)
    for key in _UNSCORED_SPEC_FIELDS:
        del fields[key]
    digest = hashlib.sha256(weights)
    digest.update(msgspec.json.encode(fields, order="sorted"))
    return digest.hexdigest()
