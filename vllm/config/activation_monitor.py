# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for activation monitors."""

from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Literal

import huggingface_hub
import msgspec
import regex as re
from huggingface_hub import ResolvedRevision
from pydantic import Field

from vllm.config.utils import CompileFactors, config, get_compile_factors
from vllm.transformers_utils.repo_utils import hf_api

if TYPE_CHECKING:
    from vllm.config.model import ModelConfig

FINAL_RESIDUAL_TAP = "model.final_residual"
_LAYER_TAP = re.compile(r"layer\.(\d+)\.input")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
ProbeDtype = Literal["float32", "float16", "bfloat16"]


class ProbeOutput(msgspec.Struct, frozen=True, forbid_unknown_fields=True):  # type: ignore[call-arg]
    name: str
    score_type: str


class ProbeModelIdentity(msgspec.Struct, frozen=True, forbid_unknown_fields=True):  # type: ignore[call-arg]
    id: str | None = None
    revision: str | None = None


class _Normalization(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True, tag_field="type"
):
    """A probe's `normalization`, tagged by its `type`."""

    @property
    def kind(self) -> str:
        """The normalization's `type` in config.json."""
        return str(self.__struct_config__.tag)


class NoNormalization(_Normalization, frozen=True, tag="none"):
    """No normalization: `{"type": "none"}`, `{}`, `null` or no field."""


class PerTapStandardization(_Normalization, frozen=True, tag="per_tap_standardization"):
    """`(x - mean) * scale` per tap, folded into a linear probe's weights."""


class RMSNormalization(_Normalization, frozen=True, tag="rms_norm"):
    """`rms_norm` normalization. The training-time dtypes are required, not
    guessed: a wrong guess silently shifts scores."""

    epsilon: Annotated[float, msgspec.Meta(gt=0)]
    input_dtype: ProbeDtype
    output_dtype: ProbeDtype


Normalization = NoNormalization | PerTapStandardization | RMSNormalization


class ProbeSpec(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):  # type: ignore[call-arg]
    """The `config.json` of a probe directory."""

    format_version: Literal[1]
    architecture: Literal["linear", "mlp"]
    weights: str
    tap_ids: tuple[str, ...]
    outputs: tuple[ProbeOutput, ...]
    weights_sha256: str | None = None
    weights_dtype: ProbeDtype | None = None
    base_model: ProbeModelIdentity | None = None
    hidden_size: int | None = None
    feature_size: int | None = None
    compute_dtype: ProbeDtype = "float32"
    normalization: Normalization = msgspec.field(default_factory=NoNormalization)

    @classmethod
    def decode(cls, raw: bytes) -> "ProbeSpec":
        """Decode a probe's `config.json`, where a `normalization` of `null`
        or `{}` also means none, which the tagged union cannot decode."""
        obj = msgspec.json.decode(raw)
        if isinstance(obj, dict) and obj.get("normalization") in (None, {}):
            obj.pop("normalization", None)
        return msgspec.convert(obj, cls)

    def __post_init__(self) -> None:
        weights = PurePosixPath(self.weights)
        if (
            not weights.parts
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
        if self.architecture == "mlp":
            if len(self.tap_ids) != 1:
                raise ValueError("MLP probes read exactly one tap")
            if isinstance(self.normalization, PerTapStandardization):
                raise ValueError(
                    f"Unsupported MLP probe normalization: {self.normalization.kind!r}"
                )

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


@config
class ActivationMonitorConfig:
    """A probe that scores the residual stream of every sampled token.

    Creating the config reads the probe's `config.json`. For a Hugging Face
    repository, it first resolves `revision` to a commit, which may access the
    Hub."""

    model: str = Field(min_length=1)
    """Local probe directory or Hugging Face repository ID. The directory must
    contain a `config.json` describing the probe and its safetensors weights."""

    revision: str | None = None
    """Hugging Face revision of the probe. Resolved to a commit at startup so
    every process loads the same files."""

    def __post_init__(self) -> None:
        if not Path(self.model).expanduser().is_dir():
            self.revision = _resolve_commit(self.model, self.revision)
        try:
            raw = resolve_probe_file(self, "config.json").read_bytes()
        except Exception as e:
            raise ValueError(
                f"Could not read config.json of activation monitor {self.model} ({e})"
            ) from e
        self._spec = ProbeSpec.decode(raw)

    @property
    def spec(self) -> ProbeSpec:
        return self._spec

    def verify_with_model_config(self, model_config: "ModelConfig") -> None:
        base = self._spec.base_model
        if base is not None and base.id is not None:
            served = model_config.model
            cached = "models--" + base.id.replace("/", "--")
            if served != base.id and cached not in Path(served).parts:
                raise ValueError(
                    f"Activation monitor {self.model} was trained on {base.id}, "
                    f"but the served model is {served}. Set base_model.id to "
                    "null to skip this check."
                )
        if base is not None and base.revision is not None:
            if not _COMMIT.fullmatch(base.revision.lower()):
                raise ValueError(
                    f"Activation monitor {self.model} pins base_model.revision "
                    f"{base.revision!r}, which is not a commit. Pin the base "
                    "model's commit, or set base_model.revision to null to skip "
                    "this check."
                )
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
        declared = self._spec.hidden_size
        if declared is not None and declared != hf_config.hidden_size:
            raise ValueError(
                f"Activation monitor declares hidden_size {declared}, but the model "
                f"has {hf_config.hidden_size}"
            )

    def compile_factors(self) -> CompileFactors:
        # The taps decide which aux hidden states the compiled model returns.
        factors = get_compile_factors(self, {"model", "revision"})
        factors["tap_ids"] = list(self._spec.tap_ids)
        return factors


def _served_commit(model_config: "ModelConfig") -> str | None:
    """The commit of the served weights: the resolved Hub revision, or the
    snapshot directory of a local Hugging Face cache path."""
    revision = model_config.revision
    if isinstance(revision, ResolvedRevision):
        revision = revision.resolved
    if revision is not None and _COMMIT.fullmatch(revision):
        return revision
    parts = Path(model_config.model).parts
    for name, child in zip(parts, parts[1:]):
        if name == "snapshots" and _COMMIT.fullmatch(child):
            return child
    return None


def _resolve_commit(repo_id: str, revision: str | None) -> str:
    if revision is not None and _COMMIT.fullmatch(revision):
        return revision
    # Not repo_utils.resolve_revision, which hides why resolution failed.
    try:
        commit = (
            hf_api()
            .resolve_revision(
                repo_id,
                revision=revision,
                local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
            )
            .resolved
        )
    except Exception as e:
        raise ValueError(
            f"Could not resolve revision {revision or 'main'!r} of activation "
            f"monitor {repo_id} to a commit ({str(e).rstrip('.')}). Check the "
            "repository and revision, or download it and pass the local directory."
        ) from e
    # Offline, or when the Hub is unreachable or failing, huggingface_hub
    # returns the cached refs/ entry unchecked.
    if not _COMMIT.fullmatch(commit):
        raise ValueError(
            f"Revision {revision or 'main'!r} of activation monitor {repo_id} "
            f"resolved to {commit!r}, which is not a commit"
        )
    return commit


def resolve_probe_file(config: ActivationMonitorConfig, filename: str) -> Path:
    local = Path(config.model).expanduser()
    if local.is_dir():
        return local / filename
    return Path(
        hf_api().hf_hub_download(config.model, filename, revision=config.revision)
    )
