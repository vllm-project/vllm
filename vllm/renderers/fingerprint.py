# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-language `render_fingerprint` (layout `rf1`, RFC #65502).

`rf1:<sha256 of the canonical manifest>:<renderer tag>`. The manifest is a
fixed inventory of tokenizer/template/config file hashes and render flags, so
any implementation given the same files and flags produces the same digest.
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from importlib.metadata import version as package_version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import huggingface_hub
import regex as re

import vllm.envs as envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.renderers.base import BaseRenderer

logger = init_logger(__name__)

LAYOUT_VERSION = 1

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "vocab.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "spm.model",
    "tekken.json",
    "tiktoken.model",
    "chat_template.jinja",
    "chat_template.json",
)
CONFIG_FILES = ("config.json", "params.json")
PROCESSOR_FILES = (
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
)

_TOKENIZER_GLOBS = (
    re.compile(r"tokenizer\.model\.v\d+"),
    re.compile(r"[^/]+\.tiktoken"),
    re.compile(r"[^/]+\.jinja"),
)
_ADDITIONAL_TEMPLATES_DIR = "additional_chat_templates"
_FIXED = frozenset(TOKENIZER_FILES + CONFIG_FILES + PROCESSOR_FILES)

_MAX_SAFE_INTEGER = 2**53 - 1


def _format_number(value: float) -> str:
    """Serialize a float as ECMAScript `Number::toString` does."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite number in render manifest: {value!r}")
    if value == 0:
        return "0"

    sign, digit_tuple, exponent = Decimal(repr(value)).as_tuple()
    assert isinstance(exponent, int)
    digits = "".join(map(str, digit_tuple)).rstrip("0")
    exponent += len(digit_tuple) - len(digits)
    k = len(digits)
    n = k + exponent

    if k <= n <= 21:
        body = digits + "0" * (n - k)
    elif 0 < n <= 21:
        body = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        body = "0." + "0" * -n + digits
    else:
        mantissa = digits[0] + (f".{digits[1:]}" if k > 1 else "")
        body = f"{mantissa}e{'+' if n > 0 else '-'}{abs(n - 1)}"
    return f"-{body}" if sign else body


def _canonicalize(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        if abs(value) > _MAX_SAFE_INTEGER:
            raise ValueError(f"Integer outside ±(2^53 - 1) in render manifest: {value}")
        return str(value)
    if isinstance(value, float):
        return _format_number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Render manifest object keys must be strings")
        keys = sorted(value, key=lambda key: key.encode("utf-16-be"))
        members = (f"{_canonicalize(key)}:{_canonicalize(value[key])}" for key in keys)
        return "{" + ",".join(members) + "}"
    if isinstance(value, Sequence):
        return "[" + ",".join(map(_canonicalize, value)) + "]"
    raise TypeError(f"Unsupported type in render manifest: {type(value).__name__}")


def canonical_json(value: Any) -> bytes:
    """Serialize `value` per RFC 8785 (JSON Canonicalization Scheme).

    Raises:
        ValueError: On a non-finite float or an integer outside ±(2^53 - 1).
        TypeError: On a value JSON cannot represent.

    """
    return _canonicalize(value).encode("utf-8")


def _hash_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_files(
    tokenizer_dir: Path, config_dir: Path, model_dir: Path
) -> dict[str, str | None]:
    """Hash the fixed file list and the glob matches of layout `rf1`.

    Args:
        tokenizer_dir: Resolved snapshot of the tokenizer source.
        config_dir: Resolved snapshot of the model config source.
        model_dir: Resolved snapshot of the model, which holds the processor
            configs.

    Returns:
        File name to lowercase hex SHA-256 of its bytes, or None when absent.

    """
    files = {name: _hash_file(tokenizer_dir / name) for name in TOKENIZER_FILES}
    files.update({name: _hash_file(config_dir / name) for name in CONFIG_FILES})
    files.update({name: _hash_file(model_dir / name) for name in PROCESSOR_FILES})

    if tokenizer_dir.is_dir():
        for path in tokenizer_dir.iterdir():
            name = path.name
            if name not in files and any(p.fullmatch(name) for p in _TOKENIZER_GLOBS):
                files[name] = _hash_file(path)

    templates_dir = tokenizer_dir / _ADDITIONAL_TEMPLATES_DIR
    if templates_dir.is_dir():
        for path in templates_dir.glob("*.jinja"):
            files[f"{_ADDITIONAL_TEMPLATES_DIR}/{path.name}"] = _hash_file(path)

    return {name: digest for name, digest in files.items() if name in _FIXED or digest}


def build_manifest(
    files: Mapping[str, str | None], flags: Mapping[str, Any]
) -> dict[str, Any]:
    return {"schema": LAYOUT_VERSION, "files": dict(files), "flags": dict(flags)}


def renderer_tag(*, version: str, renderer: str, tokenizer: str) -> str:
    """Build `vllm-py/<version>;renderer=<name>;tokenizer=<lib>/<version>`."""
    tag = f"vllm-py/{version};renderer={renderer};tokenizer={tokenizer}"
    if ":" in tag or " " in tag or not tag.isascii():
        raise ValueError(f"Invalid renderer tag: {tag!r}")
    return tag


def render_fingerprint(manifest: Mapping[str, Any], tag: str) -> str:
    digest = hashlib.sha256(canonical_json(manifest)).hexdigest()
    return f"rf{LAYOUT_VERSION}:{digest}:{tag}"


Presence = Literal["hub", "local"]


@dataclass(frozen=True)
class RenderFingerprint:
    render_fingerprint: str
    presence: Presence
    manifest: dict[str, Any]


def raw_chat_template(chat_template: str | None) -> str | None:
    """Text of a `--chat-template` file as given, without newline translation.

    Returns:
        None for no template, an inline template or a built-in template name:
        the loaded template is then the text as given.

    """
    if not chat_template:
        return None
    try:
        return Path(chat_template).read_bytes().decode("utf-8")
    except OSError:
        return None


@dataclass(frozen=True)
class RenderFingerprintSettings:
    """Server settings in the manifest that a renderer does not hold.

    Flags are recorded as the operator configured them, not as the model
    config resolved them.
    """

    tokenizer_mode: str
    config_format: str
    trust_remote_code: bool
    reasoning_parser: str | None
    exclude_tools_when_tool_choice_none: bool
    hf_overrides: Any
    mm_processor_kwargs: dict[str, Any] | None
    media_io_kwargs: dict[str, Any] | None
    anthropic_disabled_thinking_effort: str
    """`none` unless the effort in use renders a prompt as `none` does not."""


def _resolve_snapshot(
    source: str, revision: str | None, token: bool | str | None
) -> tuple[Path, Presence]:
    """Local directory of a source's non-weight files.

    For a Hub repo this is the snapshot the tokenizer and processor loaders
    use, so it costs no further download.
    """
    from vllm.transformers_utils.repo_utils import get_non_weight_snapshot_path

    local = Path(source)
    if local.is_dir():
        return local, "local"
    if local.exists():
        # A single tokenizer file: the fixed file list would hash none of it.
        raise OSError(f"{source} is a file, not a directory of model files")

    # Returns the repo ID when the files cannot be fetched.
    path = Path(get_non_weight_snapshot_path(source, revision=revision, token=token))
    if not path.is_dir():
        raise OSError(f"no local snapshot of {source}")
    offline = huggingface_hub.constants.HF_HUB_OFFLINE
    return path, "local" if offline else "hub"


def _renderer_name(model_config: "ModelConfig", renderer: "BaseRenderer[Any]") -> str:
    if model_config.hf_config.model_type == "gpt_oss":
        return "harmony"
    renderer_cls = type(renderer)
    if renderer_cls.__name__ == "DeepseekV41Renderer":
        return "deepseek_v41"
    return renderer_cls.__module__.rsplit(".", 1)[-1]


def _tokenizer_library(renderer: "BaseRenderer[Any]") -> str:
    from vllm.utils.mistral import is_mistral_tokenizer

    tokenizer = renderer.get_tokenizer()
    if is_mistral_tokenizer(tokenizer):
        return f"mistral-common/{package_version('mistral_common')}"
    if getattr(tokenizer, "is_fast", False):
        return f"tokenizers/{package_version('tokenizers')}"
    return f"transformers/{package_version('transformers')}"


def _builtin_chat_template(renderer: "BaseRenderer[Any]") -> str | None:
    """Text of the built-in template the HF renderer uses, if it uses one."""
    from vllm.renderers.chat_utils import load_chat_template
    from vllm.renderers.hf import HfRenderer, resolve_chat_template
    from vllm.transformers_utils.chat_templates import (
        get_chat_template_fallback_path,
        get_chat_template_override_path,
    )

    if not isinstance(renderer, HfRenderer):
        return None

    model_config = renderer.model_config
    tokenizer = renderer.get_tokenizer()
    model_type = model_config.hf_config.model_type
    override = get_chat_template_override_path(model_type, tokenizer.name_or_path)
    if override is not None:
        return load_chat_template(override)

    fallback = get_chat_template_fallback_path(model_type, tokenizer.name_or_path)
    if fallback is None:
        return None
    text = load_chat_template(fallback)
    resolved = resolve_chat_template(tokenizer, None, None, model_config=model_config)
    return text if resolved == text else None


def _flags(
    renderer: "BaseRenderer[Any]", settings: RenderFingerprintSettings
) -> dict[str, Any]:
    from vllm.renderers.chat_utils import ChatTemplateConfig
    from vllm.renderers.constitution import constitution_sha256

    # The template settings as the renderer applies them.
    template = renderer.chat_template_config or ChatTemplateConfig()
    model_config = renderer.model_config
    mm_config = model_config.multimodal_config
    language_model_only = bool(mm_config and mm_config.language_model_only)
    multimodal_active = mm_config is not None and not language_model_only
    pruning_rate = (mm_config.video_pruning_rate if mm_config else None) or None

    return {
        "tokenizer_mode": settings.tokenizer_mode,
        "config_format": settings.config_format,
        "trust_remote_code": settings.trust_remote_code,
        "chat_template": template.raw_chat_template or template.chat_template,
        "chat_template_fallback": (
            _builtin_chat_template(renderer) if template.chat_template is None else None
        ),
        "chat_template_content_format": template.chat_template_content_format,
        "default_chat_template_kwargs": template.default_chat_template_kwargs or None,
        "constitution_sha256": (
            constitution_sha256(template.constitution)
            if getattr(template, "constitution", None)
            else None
        ),
        "constitution_mode": getattr(template, "constitution_mode", None) or None,
        "reasoning_parser": settings.reasoning_parser,
        "reasoning_effort_map": template.reasoning_effort_map or None,
        "anthropic_disabled_thinking_effort": (
            settings.anthropic_disabled_thinking_effort
        ),
        "exclude_tools_when_tool_choice_none": (
            settings.exclude_tools_when_tool_choice_none
        ),
        "hf_overrides": settings.hf_overrides or None,
        "mm_processor_kwargs": settings.mm_processor_kwargs or None,
        "media_io_kwargs": settings.media_io_kwargs or None,
        "language_model_only": language_model_only,
        "interleave_mm_strings": bool(mm_config and mm_config.interleave_mm_strings),
        "video_pruning_rate": pruning_rate,
        "video_pruning_method": (
            mm_config.video_pruning_method if mm_config and pruning_rate else None
        ),
        "max_model_len": model_config.max_model_len if multimodal_active else None,
        "trust_request_chat_template": template.trust_request_chat_template,
    }


def compute_render_fingerprint(
    renderer: "BaseRenderer[Any]", settings: RenderFingerprintSettings
) -> RenderFingerprint | None:
    """Build the manifest from the resolved sources and the render flags.

    Returns:
        The fingerprint, or None when it cannot be computed: the server has
        no tokenizer, the sources are not on the Hugging Face Hub or a local
        path, a source cannot be fetched, or a flag value has no canonical
        encoding. The server then runs without one.

    """
    if envs.VLLM_USE_MODELSCOPE:
        logger.info("render_fingerprint is not computed with VLLM_USE_MODELSCOPE.")
        return None
    if renderer.tokenizer is None:
        logger.info("render_fingerprint is not computed without a tokenizer.")
        return None

    try:
        return _compute(renderer, settings)
    except (OSError, ValueError, TypeError) as e:
        logger.warning("render_fingerprint is not available: %s", e)
        return None


def _compute(
    renderer: "BaseRenderer[Any]", settings: RenderFingerprintSettings
) -> RenderFingerprint:
    from vllm.version import __version__ as VLLM_VERSION

    model_config = renderer.model_config
    token = model_config.hf_token
    tokenizer_dir, tokenizer_presence = _resolve_snapshot(
        model_config.tokenizer, model_config.tokenizer_revision, token
    )
    config_dir, config_presence = _resolve_snapshot(
        model_config.hf_config_path or model_config.model,
        model_config.hf_config_revision,
        token,
    )
    model_dir, model_presence = _resolve_snapshot(
        model_config.model, model_config.revision, token
    )

    manifest = build_manifest(
        collect_files(tokenizer_dir, config_dir, model_dir),
        _flags(renderer, settings),
    )
    tag = renderer_tag(
        version=VLLM_VERSION,
        renderer=_renderer_name(model_config, renderer),
        tokenizer=_tokenizer_library(renderer),
    )
    hub = "hub" in (tokenizer_presence, config_presence, model_presence)
    return RenderFingerprint(
        render_fingerprint=render_fingerprint(manifest, tag),
        presence="hub" if hub else "local",
        manifest=manifest,
    )
