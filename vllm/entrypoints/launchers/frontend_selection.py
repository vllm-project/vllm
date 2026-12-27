# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Choose between the Python and Rust frontends for `vllm serve`.

`VLLM_USE_RUST_FRONTEND=1` forces Rust, `0` forces Python, and `auto` uses Rust
when it can serve the configuration. What the Rust frontend reads, it judges
itself through `vllm-rs frontend --dry-run`; this module only gates what the
Rust frontend never sees (Python-only features) and the rollout scope.
"""

import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from inspect import getattr_static
from typing import TYPE_CHECKING, Literal

from packaging.utils import canonicalize_name

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from importlib.metadata import EntryPoint

    from vllm.config import ModelConfig

logger = init_logger(__name__)

# A warm dry run takes under a second; a cold Hugging Face cache adds the
# download of the tokenizer files. Past this, fall back rather than hold the start.
DRY_RUN_TIMEOUT_S = 120

# General plugins that leave the frontend alone, as (canonical distribution name,
# entry point). `amd-quark` (in the ROCm requirements) only turns an
# `online_quant_config` in `--additional-config` into the quantization method and
# HF config overrides before the model config is built.
_FRONTEND_NEUTRAL_GENERAL_PLUGINS = frozenset({("amd-quark", "quark_online_quant")})

# `Platform` hooks that only the Python frontend calls.
_PYTHON_ONLY_PLATFORM_HOOKS = ("validate_request", "get_max_output_tokens")


class FrontendUnsupported(ValueError):
    """The Rust frontend is forced or required, but cannot serve the
    configuration or is not installed."""


class DryRunError(RuntimeError):
    """The Rust dry run broke, rather than judging the configuration."""


@dataclass(frozen=True)
class FrontendDecision:
    frontend: Literal["rust", "python"]
    mode: Literal["forced", "required", "auto"]
    # Why Rust is required, or why `auto` chose Python.
    reason: str | None = None
    # The dry run broke, which hides a Rust bug behind the fallback.
    warn: bool = False
    # The resolved `--mm-device-do-normalize` under the Rust frontend, or None to
    # leave it to the model config.
    mm_device_do_normalize: bool | None = None


@dataclass(frozen=True)
class ModelFacts:
    """What the decision needs to know about the model."""

    runner_type: str
    supports_transcription: bool
    supports_multimodal_inputs: bool
    # Declared by the model's multimodal processor, and only while media input
    # is on.
    requires_rust_frontend: bool
    # Whether the model can normalize image and video pixels on device, whether or
    # not media input is on.
    supports_mm_device_do_normalize: bool = False
    # Python would render with `mistral_common`, which Rust does not implement.
    mistral_tokenizer: bool = False
    # For the dry run's arguments.
    model_config: "ModelConfig | None" = None


def _as_served(args: argparse.Namespace) -> argparse.Namespace:
    """A copy of `args` with the positional model applied, which
    `ServeSubcommand.cmd` does only after the decision."""
    args = argparse.Namespace(**vars(args))
    args.model = getattr(args, "model_tag", None) or args.model
    return args


def lookup_model_facts(args: argparse.Namespace) -> ModelFacts:
    """Look the model up with a throwaway `ModelConfig`; the real one is built
    after the decision."""
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.tokenizers.registry import tokenizer_args_from_config

    args = _as_served(args)
    model_config = AsyncEngineArgs.from_cli_args(args).create_model_config()
    supports_mm = model_config.supports_multimodal_inputs
    return ModelFacts(
        runner_type=model_config.runner_type,
        supports_transcription=model_config._model_info.supports_transcription,
        supports_multimodal_inputs=supports_mm,
        requires_rust_frontend=(
            supports_mm and MULTIMODAL_REGISTRY.requires_rust_frontend(model_config)
        ),
        supports_mm_device_do_normalize=(
            model_config._model_info.supports_mm_device_do_normalize
        ),
        mistral_tokenizer=(
            not model_config.skip_tokenizer_init
            and tokenizer_args_from_config(model_config)[0] == "mistral"
        ),
        model_config=model_config,
    )


def requires_rust(args: argparse.Namespace, facts: ModelFacts) -> str | None:
    """An input only the Rust frontend implements."""
    if getattr(args, "grpc_port", None) is not None:
        return "grpc-port"
    if facts.requires_rust_frontend:
        return "rust-only-model"
    return None


def _third_party_plugins(group: str) -> "list[EntryPoint]":
    """The plugins of `group` that would load, other than vLLM's own."""
    from vllm.plugins import plugins_to_load

    return [
        plugin
        for plugin in plugins_to_load(group)
        if plugin.dist is None or plugin.dist.name != "vllm"
    ]


def _frontend_neutral(plugin: "EntryPoint") -> bool:
    return (
        plugin.dist is not None
        and (canonicalize_name(plugin.dist.name), plugin.name)
        in _FRONTEND_NEUTRAL_GENERAL_PLUGINS
    )


def _overridden_platform_hooks() -> list[str]:
    from vllm.platforms import Platform, current_platform

    # Static lookup: accessing a classmethod creates a new bound method each time.
    return [
        hook
        for hook in _PYTHON_ONLY_PLATFORM_HOOKS
        if getattr_static(current_platform, hook) is not getattr_static(Platform, hook)
    ]


def python_only_feature(args: argparse.Namespace, facts: ModelFacts) -> str | None:
    """A feature the Rust frontend never reads, so it cannot refuse it (rule
    2)."""
    from vllm.plugins import ENDPOINT_PLUGINS_GROUP, STAT_LOGGER_PLUGINS_GROUP

    # `ServeSubcommand.cmd` starts the Python gRPC server before any frontend.
    if getattr(args, "grpc", False):
        return "grpc"
    if facts.runner_type != "generate":
        return f"runner-{facts.runner_type}"
    if facts.supports_transcription:
        return "transcription-model"
    if any(name.startswith("SAGEMAKER_") for name in os.environ):
        return "sagemaker"
    if plugins := _third_party_plugins(ENDPOINT_PLUGINS_GROUP):
        return f"endpoint-plugin: {', '.join(p.name for p in plugins)}"
    if plugins := _third_party_plugins(STAT_LOGGER_PLUGINS_GROUP):
        return f"stat-logger-plugin: {', '.join(p.name for p in plugins)}"
    return None


def outside_rollout_scope(args: argparse.Namespace, facts: ModelFacts) -> str | None:
    """A configuration the Rust frontend could serve but `auto` does not route
    to it yet (rule 3).

    Scale-out (`--enable-scale-out`, `--tokens-only`) is deliberately not gated:
    disaggregated deployments are expected to choose the frontend explicitly,
    and the routes Rust does not serve there answer 501 with a hint to set
    `VLLM_USE_RUST_FRONTEND=0`."""
    from vllm.plugins import DEFAULT_PLUGINS_GROUP

    if (args.api_server_count or 0) > 1:
        return "api-server-count"
    if hooks := _overridden_platform_hooks():
        return f"platform-hook: {', '.join(hooks)}"
    plugins = _third_party_plugins(DEFAULT_PLUGINS_GROUP)
    if plugins := [p for p in plugins if not _frontend_neutral(p)]:
        return f"general-plugin: {', '.join(p.name for p in plugins)}"
    if facts.supports_multimodal_inputs:
        return "multimodal"
    if facts.mistral_tokenizer:
        return "mistral-tokenizer"
    return None


def rust_dry_run(args: argparse.Namespace, facts: ModelFacts) -> str | None:
    """Ask the Rust frontend whether it can serve `args`: None if it can, else
    its reason. Raise `DryRunError` if the dry run itself breaks."""
    from vllm.v1.utils import rust_frontend_args

    binary = envs.VLLM_RUST_FRONTEND_PATH
    if binary is None:
        raise DryRunError("the vllm-rs binary was not found")
    args_dict = rust_frontend_args(_as_served(args), facts.model_config)
    args_json = json.dumps(args_dict, sort_keys=True)
    try:
        result = subprocess.run(
            [binary, "frontend", "--dry-run", "--args-json", args_json],
            capture_output=True,
            text=True,
            timeout=DRY_RUN_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as e:
        # Not `e` itself, whose message holds the command and so the arguments,
        # credentials included.
        raise DryRunError(f"timed out after {DRY_RUN_TIMEOUT_S} s") from e
    except OSError as e:
        raise DryRunError(e) from e
    if result.returncode != 0:
        error = f"exit status {result.returncode}"
        if stderr := result.stderr.strip().splitlines():
            error += f": {stderr[-1]}"
        raise DryRunError(error)
    try:
        verdict = json.loads(result.stdout)
        return None if verdict["supported"] else verdict["reason"]
    except (ValueError, KeyError, TypeError) as e:
        raise DryRunError(f"unreadable verdict {result.stdout!r}") from e


def rust_mm_device_do_normalize(
    args: argparse.Namespace, facts: ModelFacts
) -> bool | None:
    """`--mm-device-do-normalize` under the Rust frontend: by default, on if both
    the model and the Rust frontend's processors support it. None if the model
    does not."""
    if not facts.supports_mm_device_do_normalize:
        return None
    if args.mm_device_do_normalize is not None:
        return args.mm_device_do_normalize
    args = argparse.Namespace(**vars(args))
    args.mm_device_do_normalize = True
    try:
        reason = rust_dry_run(args, facts)
    except DryRunError as e:
        reason = f"dry-run-error: {e}"
    if reason is not None:
        logger.info("Rust frontend: mm_device_do_normalize=False reason=%s", reason)
    return reason is None


def resolve_frontend(args: argparse.Namespace) -> FrontendDecision:
    forced = envs.VLLM_USE_RUST_FRONTEND
    if forced is False:
        return FrontendDecision("python", "forced")
    facts = lookup_model_facts(args)
    required = requires_rust(args, facts)
    if forced or required:
        why = "VLLM_USE_RUST_FRONTEND=1" if forced else f"required by {required}"
        if reason := python_only_feature(args, facts):
            raise FrontendUnsupported(
                f"The Rust frontend ({why}) cannot serve this configuration: "
                f"{reason}. Set VLLM_USE_RUST_FRONTEND=0 to use the Python frontend."
            )
        if envs.VLLM_RUST_FRONTEND_PATH is None:
            raise FrontendUnsupported(
                f"The Rust frontend ({why}) is not installed: the vllm-rs binary "
                "was not found next to the vllm package. Build vLLM with "
                "setuptools-rust, or set VLLM_RUST_FRONTEND_PATH."
            )
        return FrontendDecision(
            "rust",
            "forced" if forced else "required",
            None if forced else required,
            mm_device_do_normalize=rust_mm_device_do_normalize(args, facts),
        )
    if reason := python_only_feature(args, facts):
        return FrontendDecision("python", "auto", reason)
    if reason := outside_rollout_scope(args, facts):
        return FrontendDecision("python", "auto", reason)
    try:
        reason = rust_dry_run(args, facts)
    except DryRunError as e:
        return FrontendDecision("python", "auto", f"dry-run-error: {e}", warn=True)
    if reason is not None:
        return FrontendDecision("python", "auto", reason)
    return FrontendDecision(
        "rust", "auto", mm_device_do_normalize=rust_mm_device_do_normalize(args, facts)
    )


def select_frontend(args: argparse.Namespace, *, headless: bool) -> None:
    """Resolve the frontend once and write it back to `VLLM_USE_RUST_FRONTEND`
    as `0` or `1`, which every later reader and child process sees, and the
    Rust frontend's `mm_device_do_normalize` to `args`. `headless` is whether the
    start launches no frontend."""
    if headless:
        # No frontend to choose: whatever starts the frontend that serves these
        # engines decides, such as `vllm-rs serve`, which passes
        # `VLLM_USE_RUST_FRONTEND=1` to its engine. Under `auto`, only an engine
        # processor that leaves media to the Rust frontend reads the value.
        forced = envs.VLLM_USE_RUST_FRONTEND
        if forced is False or (forced and args.mm_device_do_normalize is not None):
            return
        facts = lookup_model_facts(args)
        if forced is None:
            requires = facts.requires_rust_frontend
            os.environ["VLLM_USE_RUST_FRONTEND"] = "1" if requires else "0"
        if envs.VLLM_USE_RUST_FRONTEND:
            # As on the node that starts the frontend, which must agree.
            args.mm_device_do_normalize = rust_mm_device_do_normalize(args, facts)
        return
    decision = resolve_frontend(args)
    os.environ["VLLM_USE_RUST_FRONTEND"] = "1" if decision.frontend == "rust" else "0"
    if decision.frontend == "rust":
        args.mm_device_do_normalize = decision.mm_device_do_normalize
    log = logger.warning if decision.warn else logger.info
    log(
        "Frontend selection: frontend=%s mode=%s%s",
        decision.frontend,
        decision.mode,
        f" reason={decision.reason}" if decision.reason else "",
    )
