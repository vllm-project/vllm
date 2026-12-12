# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for activation monitors."""

import pathlib
from typing import TYPE_CHECKING, Annotated, Literal, TypeAlias

import huggingface_hub
import msgspec
import pydantic
import regex as re

# `config` stays a bare name: tools/pre_commit/validate_config.py finds config
# classes by a decorator named `config`.
from vllm.config.utils import CompileFactors, config, get_compile_factors
from vllm.transformers_utils import repo_utils

if TYPE_CHECKING:
    from vllm.config.model import ModelConfig
    from vllm.config.speculative import SpeculativeConfig

FINAL_RESIDUAL_TAP = "model.final_residual"
_LAYER_TAP = re.compile(r"layer\.(\d+)\.input")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
ProbeDtype: TypeAlias = Literal["float32", "float16", "bfloat16"]
# Errors from reading a probe file, locally or from the Hugging Face Hub.
_FILE_ERRORS = (
    OSError,
    huggingface_hub.errors.EntryNotFoundError,
    huggingface_hub.errors.HFValidationError,
    huggingface_hub.errors.RevisionResolutionError,
)


class ProbeOutput(
    msgspec.Struct,
    frozen=True,
    forbid_unknown_fields=True,
):
    """One score the probe emits for every token.

    Attributes:
        name: The score's name in the output, unique within the probe.
        score_type: What the score means, such as `logit`. vLLM passes it
            through and does not interpret it.

    """

    name: str
    score_type: str


class ProbeModelIdentity(
    msgspec.Struct,
    frozen=True,
    forbid_unknown_fields=True,
):
    """The base model the probe was trained on.

    Attributes:
        id: Hugging Face repository ID of the base model, or `None` to skip
            the model check.
        revision: Commit of the base model, or `None` to skip the revision
            check.

    """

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


class PerTapStandardization(
    _Normalization,
    frozen=True,
    tag="per_tap_standardization",
):
    """`(x - mean) * scale` per tap, applied before a linear probe's weights."""


class RMSNormalization(_Normalization, frozen=True, tag="rms_norm"):
    """`rms_norm` normalization with the probe's training-time dtypes.

    The dtypes are required, not guessed: a wrong guess silently shifts scores.
    """

    epsilon: Annotated[float, msgspec.Meta(gt=0)]
    input_dtype: ProbeDtype
    output_dtype: ProbeDtype


Normalization: TypeAlias = NoNormalization | PerTapStandardization | RMSNormalization


class ProbeSpec(
    msgspec.Struct,
    frozen=True,
    kw_only=True,
    forbid_unknown_fields=True,
):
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
    feature_size: Annotated[int, msgspec.Meta(gt=0)] | None = None
    compute_dtype: ProbeDtype = "float32"
    normalization: Normalization = msgspec.field(
        default_factory=NoNormalization,
    )

    @classmethod
    def decode(cls, raw: bytes) -> "ProbeSpec":
        """Decodes a probe's `config.json`.

        A `normalization` of `null` or `{}` also means none, which the tagged
        union cannot decode.
        """
        obj = msgspec.json.decode(raw)
        if isinstance(obj, dict) and obj.get("normalization") in (None, {}):
            obj.pop("normalization", None)
        return msgspec.convert(obj, cls)

    def __post_init__(self) -> None:
        weights = pathlib.PurePosixPath(self.weights)
        if (
            not weights.parts
            or "\\" in self.weights
            or weights.is_absolute()
            or ".." in weights.parts
        ):
            raise ValueError(
                f"Activation monitor weights {self.weights!r} must be a "
                "relative path inside the probe directory"
            )
        if self.weights_sha256 is not None and not _SHA256.fullmatch(
            self.weights_sha256
        ):
            raise ValueError(
                "Activation monitor weights_sha256 must be a SHA-256 digest"
            )
        names = [output.name for output in self.outputs]
        if not names:
            raise ValueError("Activation monitor needs at least one output")
        if len(set(names)) != len(names):
            raise ValueError(
                f"Activation monitor outputs have duplicate names: {names}"
            )
        if self.architecture == "mlp":
            if len(self.tap_ids) != 1:
                raise ValueError("MLP probes read exactly one tap")
            if isinstance(self.normalization, PerTapStandardization):
                raise ValueError(
                    f"Unsupported MLP probe normalization: {self.normalization.kind!r}"
                )

    def tap_layers(self, num_hidden_layers: int) -> tuple[int, ...]:
        """Returns the aux hidden state layer index of each tap, in tap order.

        Raises:
            ValueError: A tap is unknown or past the model's last layer, there
                are no taps, or two taps read the same layer.

        """
        layers = []
        for tap in self.tap_ids:
            if tap == FINAL_RESIDUAL_TAP:
                layers.append(num_hidden_layers)
            elif (match := _LAYER_TAP.fullmatch(tap)) is not None:
                # The residual at the model's depth is `model.final_residual`.
                if int(match[1]) >= num_hidden_layers:
                    raise ValueError(
                        f"Activation monitor tap {tap!r} exceeds the "
                        f"model's {num_hidden_layers} layers; use "
                        f"{FINAL_RESIDUAL_TAP!r} for the final residual"
                    )
                layers.append(int(match[1]))
            else:
                raise ValueError(f"Unsupported activation monitor tap: {tap!r}")
        if not layers:
            raise ValueError("Activation monitor needs at least one tap")
        if len(set(layers)) != len(layers):
            raise ValueError(
                f"Activation monitor taps read the same layer more than once: "
                f"{self.tap_ids}"
            )
        return tuple(layers)


@config
class ActivationMonitorConfig:
    """A probe that scores the residual stream of every sampled token.

    Creating the config reads the probe's `config.json`. For a Hugging Face
    repository, it first resolves `revision` to a commit, which may access the
    Hub."""

    model: str = pydantic.Field(min_length=1)
    """Local probe directory or Hugging Face repository ID. The directory must
    contain a `config.json` describing the probe and its safetensors weights."""

    revision: str | None = None
    """Hugging Face revision of the probe. Resolved to a commit at startup so
    every process loads the same files."""

    def __post_init__(self) -> None:
        if not pathlib.Path(self.model).expanduser().is_dir():
            self.revision = _resolve_commit(self.model, self.revision)
        try:
            raw = resolve_probe_file(self, "config.json").read_bytes()
        except _FILE_ERRORS as e:
            raise ValueError(
                f"Could not read config.json of activation monitor {self.model} ({e})"
            ) from e
        try:
            self._spec = ProbeSpec.decode(raw)
        except msgspec.DecodeError as e:
            raise ValueError(
                f"Invalid config.json of activation monitor {self.model}: {e}"
            ) from e

    @property
    def spec(self) -> ProbeSpec:
        return self._spec

    def verify_with_model_config(self, model_config: "ModelConfig") -> None:
        """Checks that the probe fits the served model.

        Args:
            model_config: The served model's config.

        Raises:
            ValueError: The served model is not the probe's `base_model.id`,
                `base_model.revision` is not a commit or not the served
                commit, a tap is past the model's last layer, or the declared
                `hidden_size` differs from the model's.

        """
        base = self._spec.base_model
        if base is not None and base.id is not None:
            served = model_config.model
            cached = "models--" + base.id.replace("/", "--")
            if served != base.id and cached not in pathlib.Path(served).parts:
                raise ValueError(
                    f"Activation monitor {self.model} was trained on "
                    f"{base.id}, but the served model is {served}. Set "
                    "base_model.id to null to skip this check."
                )
        if base is not None and base.revision is not None:
            if not _COMMIT.fullmatch(base.revision.lower()):
                raise ValueError(
                    f"Activation monitor {self.model} pins "
                    f"base_model.revision {base.revision!r}, which is not a "
                    "commit. Pin the base model's commit, or set "
                    "base_model.revision to null to skip this check."
                )
            served_commit = _served_commit(model_config)
            if served_commit is None or served_commit != base.revision.lower():
                raise ValueError(
                    f"Activation monitor {self.model} was trained on "
                    f"revision {base.revision} of its base model, but the "
                    "served model's revision is "
                    f"{served_commit or 'unknown'}. Set base_model.revision "
                    "to null to skip this check."
                )
        hf_config = model_config.hf_text_config
        self._spec.tap_layers(hf_config.num_hidden_layers)
        declared = self._spec.hidden_size
        if declared is not None and declared != hf_config.hidden_size:
            raise ValueError(
                f"Activation monitor declares hidden_size {declared}, but "
                f"the model has {hf_config.hidden_size}"
            )

    def verify_with_speculative_config(self, spec_config: "SpeculativeConfig") -> None:
        """Checks that the probe can run alongside the speculator.

        Args:
            spec_config: The speculative decoding config.

        Raises:
            NotImplementedError: Adaptive verification is enabled, or the
                speculator reads aux hidden states and is not plain DFlash,
                DSpark or EAGLE-3.

        """
        if spec_config.enable_adaptive_verification:
            # Trims logits rows on the device only, so the host cu_num_logits_np
            # that lays out the scores would be an upper bound.
            raise NotImplementedError(
                "Activation monitors do not support adaptive verification"
            )
        # Only plain DFlash, DSpark and EAGLE-3 are validated with a monitor.
        # Speculators that extend them (such as DFlash2, which also runs with
        # method "dflash") or custom ones may read the aux hidden states
        # differently. Imported here because these modules import vllm.config.
        from vllm.v1.worker.gpu.spec_decode.dflash.config import (
            DFlashSpeculatorConfig,
        )
        from vllm.v1.worker.gpu.spec_decode.dspark.config import (
            DSparkSpeculatorConfig,
        )
        from vllm.v1.worker.gpu.spec_decode.eagle.config import (
            Eagle3SpeculatorConfig,
        )

        speculator_config = spec_config.speculator_config
        if speculator_config.uses_aux_hidden_states and (
            spec_config.custom_method is not None
            or type(speculator_config)
            not in (
                DFlashSpeculatorConfig,
                DSparkSpeculatorConfig,
                Eagle3SpeculatorConfig,
            )
        ):
            method = spec_config.custom_method or spec_config.method
            raise NotImplementedError(
                "Activation monitors support only DFlash, DSpark and EAGLE-3 "
                "among speculators that use aux hidden states, not "
                f"{type(speculator_config).__name__} (speculative method "
                f"{method!r})"
            )

    def compile_factors(self) -> CompileFactors:
        # The taps decide which aux hidden states the compiled model returns.
        factors = get_compile_factors(self, {"model", "revision"})
        factors["tap_ids"] = list(self._spec.tap_ids)
        return factors


def _served_commit(model_config: "ModelConfig") -> str | None:
    """Returns the commit of the served weights, or `None` if it is unknown.

    vLLM loads a local directory as it is and ignores `revision` for it, so
    the commit of a local model comes only from its path: a Hugging Face cache
    snapshot is named after its commit, and any other directory has no known
    commit. A model loaded from the Hub has the resolved `revision`.
    """
    model = pathlib.Path(model_config.model)
    if model.is_dir():
        parts = model.parts
        for name, child in zip(parts, parts[1:]):
            if name == "snapshots" and _COMMIT.fullmatch(child):
                return child
        return None
    revision = model_config.revision
    if isinstance(revision, huggingface_hub.ResolvedRevision):
        revision = revision.resolved
    if revision is not None and _COMMIT.fullmatch(revision):
        return revision
    return None


def _resolve_commit(repo_id: str, revision: str | None) -> str:
    if revision is not None and _COMMIT.fullmatch(revision):
        return revision
    # Not repo_utils.resolve_revision, which hides why resolution failed.
    try:
        commit = (
            repo_utils.hf_api()
            .resolve_revision(
                repo_id,
                revision=revision,
                local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
            )
            .resolved
        )
    except _FILE_ERRORS as e:
        raise ValueError(
            f"Could not resolve revision {revision or 'main'!r} of activation "
            f"monitor {repo_id} to a commit ({str(e).rstrip('.')}). Check "
            "the repository and revision, or download it and pass the local "
            "directory."
        ) from e
    # Offline, or when the Hub is unreachable or failing, huggingface_hub
    # returns the cached refs/ entry unchecked.
    if not _COMMIT.fullmatch(commit):
        raise ValueError(
            f"Revision {revision or 'main'!r} of activation monitor {repo_id} "
            f"resolved to {commit!r}, which is not a commit"
        )
    return commit


def resolve_probe_file(
    config: ActivationMonitorConfig,
    filename: str,
) -> pathlib.Path:
    """Returns the local path of a file in the probe directory.

    A local probe directory is used as it is. For a Hugging Face repository,
    the file is downloaded at the pinned `config.revision`, unless it is
    already cached.

    Args:
        config: The probe's config.
        filename: The file's path relative to the probe directory.

    Returns:
        The file's local path. For a local probe directory it may not exist.

    """
    local = pathlib.Path(config.model).expanduser()
    if local.is_dir():
        return local / filename
    return pathlib.Path(
        repo_utils.hf_api().hf_hub_download(
            config.model,
            filename,
            revision=config.revision,
        )
    )
