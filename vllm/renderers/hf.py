# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import asyncio
import copy
import inspect
import itertools
import weakref
from collections import defaultdict, deque
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final, Literal, TypeVar, cast, overload

import jinja2
import jinja2.ext
import jinja2.meta
import jinja2.nodes
import jinja2.parser
import jinja2.sandbox
import torch
from typing_extensions import override

from vllm import envs
from vllm.exceptions import ChatTemplateResolutionError, VLLMValidationError
from vllm.inputs import EmbedsPrompt, TokensPrompt
from vllm.inputs.engine import MultiModalInput
from vllm.logger import init_logger
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.inputs import (
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    MultiModalSharedField,
    PlaceholderRange,
)
from vllm.multimodal.processing.processor import (
    PromptReplacement,
    apply_token_matches,
    find_mm_placeholders,
)
from vllm.renderers.chat_utils import (
    PROMPT_EMBEDS_PLACEHOLDER_TOKEN,
    load_chat_template,
    parse_chat_messages,
    parse_chat_messages_async,
    validate_chat_template,
)
from vllm.renderers.chat_utils.content_parser import (
    PROMPT_EMBEDS_PLACEHOLDER_ID_PREFIX,
)
from vllm.renderers.chat_utils.item_tracker import (
    get_prompt_embeds_budget,
    use_media_request_budgets_if_needed,
)
from vllm.tokenizers.hf import (
    HfTokenizer,
    encode_with_special_tokens_mask,
    get_encoding_added_token_mask,
    get_encoding_offsets,
)
from vllm.tokenizers.protocol import TokenizerLike
from vllm.transformers_utils.chat_templates import (
    get_chat_template_fallback_path,
    get_chat_template_override_path,
)
from vllm.transformers_utils.processor import cached_get_processor
from vllm.utils.async_utils import make_async
from vllm.utils.func_utils import supports_kw
from vllm.utils.sparse_utils import TensorDecodeBudget

from .base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS, BaseRenderer
from .inputs.preprocess import parse_dec_only_prompt
from .types import LiteralChatTemplate

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Set

    from vllm.config import ModelConfig, VllmConfig
    from vllm.inputs import (
        MultiModalDataDict,
        MultiModalUUIDDict,
        TextPrompt,
    )
    from vllm.inputs.engine import TokensInput
    from vllm.multimodal.processing.processor import (
        MultiModalPromptUpdates,
        ResolvedPromptUpdate,
    )
    from vllm.renderers.chat_utils import (
        ChatCompletionMessageParam,
        ChatTemplateContentFormat,
        ChatTemplateContentFormatOption,
        ConversationMessage,
    )

    from .inputs import DictPrompt, SingletonDictPrompt, SingletonTokPrompt
    from .params import ChatParams, TokenizeParams

logger = init_logger(__name__)


# Cache of `tokenizer -> prompt_embeds placeholder token ID`. Keyed by the
# tokenizer object (not `id(tokenizer)`) so a fresh tokenizer landing at a
# recycled memory address can't pick up a stale tid. Entries evict atomically
# with the tokenizer's garbage-collection.
_PROMPT_EMBEDS_PLACEHOLDER_TOKEN_ID_CACHE: Final[
    weakref.WeakKeyDictionary[HfTokenizer, int]
] = weakref.WeakKeyDictionary()
_PROMPT_EMBEDS_PLACEHOLDER_TOKEN_ID_ERROR: Final[str] = (
    "Expected {token!r} to tokenize to exactly 1 token, got {num_ids} ({ids!r})."
)
_PROMPT_EMBEDS_PLACEHOLDER_SPAN_MISMATCH_ERROR: Final[str] = (
    "Expected {expected} prompt_embeds placeholder spans in the "
    "tokenized prompt, found {actual}."
)
_MISSING_PROMPT_TOKEN_IDS_ERROR: Final[str] = (
    "Expected prompt_token_ids in rendered prompt when prompt_embeds "
    "are present. This indicates the chat template was invoked with "
    "tokenize=False."
)
_TOKENIZE_OVERRIDE_WARNING: Final[str] = (
    "Overriding `tokenize=False` to `True` because `prompt_embeds` "
    "post-processing requires tokenized IDs."
)


def _filter_prompt_embeds_by_template(
    conversation: list[ConversationMessage],
    prompt_embeds_tensors: list[torch.Tensor],
    rendered: str,
) -> tuple[list[torch.Tensor], list[ConversationMessage]]:
    """Drop embeddings whose placeholders are omitted by the chat template."""
    markers = [
        f"{PROMPT_EMBEDS_PLACEHOLDER_ID_PREFIX}{index}__"
        for index in range(len(prompt_embeds_tensors))
    ]

    def normalize_placeholders(value: Any) -> Any:
        if isinstance(value, str):
            for marker in markers:
                value = value.replace(marker, PROMPT_EMBEDS_PLACEHOLDER_TOKEN)
            return value
        if isinstance(value, list):
            return [normalize_placeholders(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize_placeholders(item) for key, item in value.items()}
        return value

    visible_markers: list[tuple[int, torch.Tensor]] = []
    for marker, tensor in zip(markers, prompt_embeds_tensors, strict=True):
        occurrences = rendered.count(marker)
        if occurrences > 1:
            raise ValueError(
                f"Chat template rendered prompt_embeds placeholder {marker!r} "
                f"{occurrences} times; each placeholder must appear at most once."
            )
        if occurrences == 1:
            visible_markers.append((rendered.index(marker), tensor))
    visible_tensors = [
        tensor for _, tensor in sorted(visible_markers, key=lambda item: item[0])
    ]
    normalized_conversation = normalize_placeholders(copy.deepcopy(conversation))
    return visible_tensors, normalized_conversation


def _ensure_prompt_embeds_placeholder_token(tokenizer: HfTokenizer) -> int:
    """Register `PROMPT_EMBEDS_PLACEHOLDER_TOKEN` as a special token and return
    its token ID."""
    cached = _PROMPT_EMBEDS_PLACEHOLDER_TOKEN_ID_CACHE.get(tokenizer)
    if cached is not None:
        return cached

    tokenizer.add_special_tokens(
        {"additional_special_tokens": [PROMPT_EMBEDS_PLACEHOLDER_TOKEN]}
    )

    ids = tokenizer.encode(PROMPT_EMBEDS_PLACEHOLDER_TOKEN, add_special_tokens=False)
    if len(ids) != 1:
        raise RuntimeError(
            _PROMPT_EMBEDS_PLACEHOLDER_TOKEN_ID_ERROR.format(
                token=PROMPT_EMBEDS_PLACEHOLDER_TOKEN,
                num_ids=len(ids),
                ids=ids,
            )
        )

    token_id = ids[0]
    _PROMPT_EMBEDS_PLACEHOLDER_TOKEN_ID_CACHE[tokenizer] = token_id
    return token_id


def _build_prompt_embeds_updates(
    prompt_embeds_tensors: Sequence[torch.Tensor],
    placeholder_token_id: int,
) -> MultiModalPromptUpdates:
    """Build `MultiModalPromptUpdates` for `prompt_embeds` expansion.

    Each tensor produces a `PromptReplacement` that maps
    `[placeholder_token_id]` -> `[placeholder_token_id] x N`
    (where `N = tensor.shape[0]`).
    """
    updates: list[Sequence[ResolvedPromptUpdate]] = []
    for i, tensor in enumerate(prompt_embeds_tensors):
        update = PromptReplacement(
            modality="prompt_embeds",
            target=[placeholder_token_id],
            replacement=[placeholder_token_id] * tensor.shape[0],
        )
        updates.append([update.resolve(item_idx=i)])
    return {"prompt_embeds": updates}


def _expand_prompt_embeds_placeholders(
    token_ids: list[int],
    mm_prompt_updates: MultiModalPromptUpdates,
) -> list[int]:
    """Expand each 1-token `prompt_embeds` sentinel into an N-token span.

    Uses `apply_token_matches`.  Each single placeholder token in
    `token_ids` is replaced with a consecutive span of
    `tensor.shape[0]` copies, following tensors in order.
    """
    expanded, _ = apply_token_matches(token_ids, mm_prompt_updates)
    return expanded


def _build_prompt_embeds_positions(
    token_ids: list[int],
    num_tensors: int,
    mm_prompt_updates: MultiModalPromptUpdates,
) -> list[tuple[int, int]]:
    """Locate each prompt_embeds placeholder span in `token_ids`.

    Expects `token_ids` to already contain expanded N-token spans.
    Returns `[(start_idx, length), ...]` aligned with the tensors.
    """
    placeholders = find_mm_placeholders(token_ids, mm_prompt_updates)
    features = placeholders.get("prompt_embeds", [])

    if len(features) != num_tensors:
        raise ValueError(
            _PROMPT_EMBEDS_PLACEHOLDER_SPAN_MISMATCH_ERROR.format(
                expected=num_tensors,
                actual=len(features),
            )
        )

    return [(f.start_idx, f.length) for f in features]


def _build_mixed_prompt_embeds(
    token_ids: list[int],
    prompt_embeds_tensors: Sequence[torch.Tensor],
    positions: list[tuple[int, int]],
    budget: TensorDecodeBudget | None = None,
) -> tuple[torch.Tensor, list[bool]]:
    """Build the full-length `prompt_embeds` tensor and the `is_token_ids`
    mask aligned to `token_ids`."""
    total_len = len(token_ids)
    hidden_size = prompt_embeds_tensors[0].shape[1]
    dtype = prompt_embeds_tensors[0].dtype

    max_bytes = envs.VLLM_MAX_EMBED_DECODE_BYTES
    if max_bytes > 0:
        tensor_bytes = sum(
            tensor.untyped_storage().nbytes() for tensor in prompt_embeds_tensors
        )
        combined_bytes = total_len * hidden_size * dtype.itemsize
        total_bytes = tensor_bytes + combined_bytes
        if budget is not None:
            budget.reserve(combined_bytes, parameter="prompt_embeds")
        elif total_bytes > max_bytes:
            raise VLLMValidationError(
                f"`prompt_embeds` parts and the combined prompt would allocate "
                f"{total_bytes} bytes, exceeding the {max_bytes} byte request "
                "limit. Set VLLM_MAX_EMBED_DECODE_BYTES to increase this limit.",
                parameter="prompt_embeds",
                value=total_bytes,
            )

    full_embeds = torch.zeros(total_len, hidden_size, dtype=dtype)
    is_token_ids = torch.ones(total_len, dtype=torch.bool)

    for (start, length), tensor in zip(positions, prompt_embeds_tensors, strict=True):
        full_embeds[start : start + length] = tensor
        is_token_ids[start : start + length] = False

    return full_embeds, is_token_ids.tolist()


_PROCESSOR_CHAT_TEMPLATES = dict[tuple[str, str | None, str | None, bool], str | None]()
"""
Used in `_try_get_processor_chat_template` to avoid calling
`cached_get_processor` again if the processor fails to be loaded.

This is needed because `lru_cache` does not cache when an exception happens.
"""


def _try_get_processor_chat_template(
    tokenizer: HfTokenizer,
    *,
    revision: str | None,
    code_revision: str | None,
    trust_remote_code: bool,
) -> str | None:
    cache_key = (
        tokenizer.name_or_path,
        revision,
        code_revision,
        trust_remote_code,
    )
    if cache_key in _PROCESSOR_CHAT_TEMPLATES:
        return _PROCESSOR_CHAT_TEMPLATES[cache_key]

    from transformers import ProcessorMixin, PythonBackend, TokenizersBackend

    try:
        processor = cached_get_processor(
            tokenizer.name_or_path,
            processor_cls=(PythonBackend, TokenizersBackend, ProcessorMixin),
            revision=revision,
            code_revision=code_revision,
            trust_remote_code=trust_remote_code,
        )
        if (
            isinstance(processor, ProcessorMixin)
            and hasattr(processor, "chat_template")
            and (chat_template := processor.chat_template) is not None
        ):
            if isinstance(chat_template, dict) and "default" in chat_template:
                chat_template = chat_template["default"]
            if not isinstance(chat_template, str):
                raise TypeError(
                    "Expected a str or a dict with a 'default' entry, "
                    f"got {type(chat_template).__name__}"
                )
            _PROCESSOR_CHAT_TEMPLATES[cache_key] = chat_template
            return chat_template
    except Exception:
        logger.debug(
            "Failed to load AutoProcessor chat template for %s",
            tokenizer.name_or_path,
            exc_info=True,
        )

    _PROCESSOR_CHAT_TEMPLATES[cache_key] = None
    return None


def resolve_chat_template(
    tokenizer: HfTokenizer,
    chat_template: str | None,
    tools: list[dict[str, Any]] | None,
    *,
    model_config: ModelConfig,
) -> str | None:
    # 1st priority: The given chat template
    if chat_template is not None:
        validate_chat_template(chat_template, check_path=False)
        if isinstance(chat_template, LiteralChatTemplate):
            templates = getattr(tokenizer, "chat_template", None)
            if isinstance(templates, dict):
                # HF also looks up names inside apply_chat_template.
                while chat_template in templates:
                    chat_template = "{{ '' }}" + chat_template
        # Resolve template names (e.g. "tool_use") to actual Jinja content
        # so that downstream kwargs detection can parse template variables.
        return tokenizer.get_chat_template(chat_template, tools=tools)

    # Predefined templates that replace the ones shipped on HF Hub
    path = get_chat_template_override_path(
        model_type=model_config.hf_config.model_type,
        tokenizer_name_or_path=tokenizer.name_or_path,
    )
    if path is not None:
        return load_chat_template(path)

    # 2nd priority: AutoProcessor chat template, unless tool calling is enabled
    if tools is None:
        chat_template = _try_get_processor_chat_template(
            tokenizer,
            revision=model_config.tokenizer_revision,
            code_revision=(
                model_config.code_revision
                if model_config.tokenizer == model_config.model
                else None
            ),
            trust_remote_code=model_config.trust_remote_code,
        )
        if chat_template is not None:
            return chat_template

    # 3rd priority: AutoTokenizer chat template
    try:
        return tokenizer.get_chat_template(chat_template, tools=tools)
    except Exception:
        logger.debug(
            "Failed to load AutoTokenizer chat template for %s",
            tokenizer.name_or_path,
            exc_info=True,
        )

    # 4th priority: Predefined fallbacks
    path = get_chat_template_fallback_path(
        model_type=model_config.hf_config.model_type,
        tokenizer_name_or_path=tokenizer.name_or_path,
    )
    if path is not None:
        logger.info_once(
            "Loading chat template fallback for %s as there isn't one "
            "defined on HF Hub.",
            tokenizer.name_or_path,
        )
        chat_template = load_chat_template(path)
    else:
        logger.debug_once(
            "There is no chat template fallback for %s", tokenizer.name_or_path
        )

    return chat_template


def _is_var_access(node: jinja2.nodes.Node, varname: str) -> bool:
    if isinstance(node, jinja2.nodes.Name):
        return node.ctx == "load" and node.name == varname

    # `ns.rest` matches the dotted alias "ns.rest".
    if isinstance(node, jinja2.nodes.Getattr) and "." in varname:
        base, _, attr = varname.rpartition(".")
        return node.attr == attr and _is_var_access(node.node, base)

    return False


def _is_attr_access(node: jinja2.nodes.Node, varname: str, key: str) -> bool:
    if isinstance(node, jinja2.nodes.Getitem):
        return (
            _is_var_access(node.node, varname)
            and isinstance(node.arg, jinja2.nodes.Const)
            and node.arg.value == key
        )

    if isinstance(node, jinja2.nodes.Getattr):
        return _is_var_access(node.node, varname) and node.attr == key

    return False


def _is_var_or_elems_access(
    node: jinja2.nodes.Node,
    varname: str,
    key: str | None = None,
) -> bool:
    if isinstance(node, jinja2.nodes.Filter):
        return node.node is not None and _is_var_or_elems_access(
            node.node, varname, key
        )
    if isinstance(node, jinja2.nodes.Test):
        return _is_var_or_elems_access(node.node, varname, key)

    if isinstance(node, jinja2.nodes.Getitem) and isinstance(
        node.arg, jinja2.nodes.Slice
    ):
        return _is_var_or_elems_access(node.node, varname, key)

    return _is_attr_access(node, varname, key) if key else _is_var_access(node, varname)


def _attr_dotted_name(node: jinja2.nodes.Node) -> str | None:
    """Render an attribute-assignment target like `ns.rest` as a dotted name."""
    if isinstance(node, jinja2.nodes.NSRef):
        return f"{node.name}.{node.attr}"
    parts = []
    while isinstance(node, jinja2.nodes.Getattr):
        parts.append(node.attr)
        node = node.node
    if isinstance(node, jinja2.nodes.Name):
        parts.append(node.name)
        return ".".join(reversed(parts))
    return None


def _iter_nodes_assign_var_or_elems(root: jinja2.nodes.Node, varname: str):
    # Global variable that is implicitly defined at the root
    yield root, varname

    # Iterative BFS
    seen = {varname}
    related_varnames = deque([varname])
    while related_varnames:
        related_varname = related_varnames.popleft()

        for assign_ast in root.find_all(jinja2.nodes.Assign):
            lhs = assign_ast.target
            rhs = assign_ast.node

            if isinstance(lhs, jinja2.nodes.Name) and _is_var_or_elems_access(
                rhs, related_varname
            ):
                yield assign_ast, lhs.name

                # Avoid infinite looping for self-assignment
                if lhs.name != related_varname and lhs.name not in seen:
                    seen.add(lhs.name)
                    related_varnames.append(lhs.name)

            # Namespace aliases: `namespace(rest=messages)` or `ns.rest = messages`.
            aliases: list[str] = []
            if (
                isinstance(lhs, jinja2.nodes.Name)
                and isinstance(rhs, jinja2.nodes.Call)
                and isinstance(rhs.node, jinja2.nodes.Name)
                and rhs.node.name == "namespace"
            ):
                aliases = [
                    f"{lhs.name}.{kwarg.key}"
                    for kwarg in rhs.kwargs
                    if _is_var_or_elems_access(kwarg.value, related_varname)
                ]
            elif isinstance(
                lhs, (jinja2.nodes.Getattr, jinja2.nodes.NSRef)
            ) and _is_var_or_elems_access(rhs, related_varname):
                dotted = _attr_dotted_name(lhs)
                aliases = [dotted] if dotted is not None else []

            for alias in aliases:
                yield assign_ast, alias
                if alias != related_varname and alias not in seen:
                    seen.add(alias)
                    related_varnames.append(alias)


# NOTE: The proper way to handle this is to build a CFG so that we can handle
# the scope in which each variable is defined, but that is too complicated
def _iter_nodes_assign_messages_item(root: jinja2.nodes.Node):
    messages_varnames = [
        varname for _, varname in _iter_nodes_assign_var_or_elems(root, "messages")
    ]

    # Search for {%- for message in messages -%} loops
    for loop_ast in root.find_all(jinja2.nodes.For):
        loop_iter = loop_ast.iter
        loop_target = loop_ast.target

        for varname in messages_varnames:
            if _is_var_or_elems_access(loop_iter, varname):
                assert isinstance(loop_target, jinja2.nodes.Name)
                yield loop_ast, loop_target.name
                break


def _iter_nodes_assign_content_item(root: jinja2.nodes.Node):
    """Yield loops that iterate over message content or macro-bound content."""
    message_varnames = [
        varname for _, varname in _iter_nodes_assign_messages_item(root)
    ]

    # Track macro parameters that receive message.content as an argument.
    # Some templates pass message.content through a macro parameter whose
    # name is not literally "content".
    macro_content_params_by_loop: dict[int, set[str]] = {}
    loops_in_macros: set[int] = set()
    for macro_node in root.find_all(jinja2.nodes.Macro):
        macro_param_names = {arg.name for arg in macro_node.args}
        macro_content_params: set[str] = set()
        for call_node in root.find_all(jinja2.nodes.Call):
            if (
                isinstance(call_node.node, jinja2.nodes.Name)
                and call_node.node.name == macro_node.name
            ):
                for i, arg in enumerate(call_node.args):
                    if i < len(macro_node.args) and any(
                        _is_var_or_elems_access(arg, varname, "content")
                        for varname in message_varnames
                    ):
                        macro_content_params.add(macro_node.args[i].name)
                for kwarg in call_node.kwargs:
                    if (
                        isinstance(kwarg, jinja2.nodes.Keyword)
                        and kwarg.key in macro_param_names
                        and any(
                            _is_var_or_elems_access(kwarg.value, varname, "content")
                            for varname in message_varnames
                        )
                    ):
                        macro_content_params.add(kwarg.key)

        for loop_ast in macro_node.find_all(jinja2.nodes.For):
            loops_in_macros.add(id(loop_ast))
            if macro_content_params:
                macro_content_params_by_loop[id(loop_ast)] = macro_content_params

    # Search for {%- for content in message['content'] -%} loops
    # or {%- for item in content -%} loops
    for loop_ast in root.find_all(jinja2.nodes.For):
        loop_iter = loop_ast.iter
        loop_target = loop_ast.target

        for varname in message_varnames:
            if _is_var_or_elems_access(loop_iter, varname, "content"):
                assert isinstance(loop_target, jinja2.nodes.Name)
                yield loop_ast, loop_target.name
                break
        else:
            macro_content_params_for_loop = macro_content_params_by_loop.get(
                id(loop_ast)
            )
            if (
                isinstance(loop_iter, jinja2.nodes.Name)
                and macro_content_params_for_loop is not None
                and loop_iter.name in macro_content_params_for_loop
            ):
                assert isinstance(loop_target, jinja2.nodes.Name)
                yield loop_ast, loop_target.name
                continue

            if (
                id(loop_ast) not in loops_in_macros
                and isinstance(loop_iter, jinja2.nodes.Name)
                and loop_iter.name == "content"
            ):
                assert isinstance(loop_target, jinja2.nodes.Name)
                yield loop_ast, loop_target.name


def _try_extract_ast(chat_template: str) -> jinja2.nodes.Template | None:
    import transformers.utils.chat_template_utils as hf_chat_utils

    try:
        jinja_compiled = hf_chat_utils._compile_jinja_template(chat_template)
        return jinja_compiled.environment.parse(chat_template)
    except Exception:
        logger.exception("Error when compiling Jinja template")
        return None


@lru_cache(maxsize=32)
def _detect_content_format(
    chat_template: str,
    *,
    default: ChatTemplateContentFormat,
) -> ChatTemplateContentFormat:
    jinja_ast = _try_extract_ast(chat_template)
    if jinja_ast is None:
        return default

    try:
        next(_iter_nodes_assign_content_item(jinja_ast))
    except StopIteration:
        return "string"
    except Exception:
        logger.exception("Error when parsing AST of Jinja template")
        return default
    else:
        return "openai"


@lru_cache(maxsize=32)
def _detect_developer_role_support(chat_template: str) -> bool:
    return '"developer"' in chat_template or "'developer'" in chat_template


def _convert_developer_to_system(
    conversation: list[ConversationMessage],
) -> list[ConversationMessage]:
    converted: list[ConversationMessage] = []
    for msg in conversation:
        if msg["role"] == "developer":
            new_msg = dict(msg)
            new_msg["role"] = "system"
            new_msg.pop("tools", None)
            converted.append(new_msg)  # type: ignore[arg-type]
        else:
            converted.append(msg)
    return converted


def _consolidate_system_messages(
    conversation: list[ConversationMessage],
) -> list[ConversationMessage]:
    """Merge all system messages into one at position 0.

    Some chat templates (e.g. Qwen 3.6) require the system message to be the
    very first message.  After developer-to-system conversion, system messages
    may appear at non-first positions; this merges them into a single message.
    """
    system_contents: list[str] = []
    non_system: list[ConversationMessage] = []
    needs_consolidation = False
    for i, msg in enumerate(conversation):
        if msg["role"] == "system":
            if i > 0 or system_contents:
                needs_consolidation = True
            content = msg.get("content", "")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and "text" in part:
                        parts.append(part["text"])
                    elif isinstance(part, str):
                        parts.append(part)
                content = "\n".join(parts)
            if content:
                system_contents.append(content)
        else:
            non_system.append(msg)

    if not needs_consolidation:
        return conversation

    merged: ConversationMessage = {
        "role": "system",
        "content": "\n\n".join(system_contents),
    }
    return [merged, *non_system]


_CONTENT_FORMATS_MAXSIZE = 32
_CONTENT_FORMATS = dict[
    tuple[str | None, bool, bool, str, str | None, str | None, bool],
    "ChatTemplateContentFormat",
]()
"""
Used in `_resolve_chat_template_content_format` to avoid resolving and parsing
the chat template on every request.

`lru_cache` cannot be used because `tools` is a list and `ModelConfig` defines
`__eq__` without `__hash__`, so the key holds the fields `resolve_chat_template`
selects the template by. Only the presence of `tools` is part of it: it decides
whether the processor template is tried, and its contents never reach the AST.
"""


def _resolve_chat_template_content_format(
    chat_template: str | None,
    tools: list[dict[str, Any]] | None,
    tokenizer: HfTokenizer,
    *,
    model_config: ModelConfig,
) -> ChatTemplateContentFormat:
    cache_key = (
        chat_template,
        isinstance(chat_template, LiteralChatTemplate),
        tools is None,
        tokenizer.name_or_path,
        model_config.revision,
        model_config.code_revision,
        model_config.trust_remote_code,
    )
    if (cached_format := _CONTENT_FORMATS.get(cache_key)) is not None:
        return cached_format

    resolved_chat_template = resolve_chat_template(
        tokenizer,
        chat_template=chat_template,
        tools=tools,
        model_config=model_config,
    )

    jinja_text = (
        resolved_chat_template
        if isinstance(resolved_chat_template, str)
        else load_chat_template(chat_template, is_literal=True)
    )

    detected_format = (
        "string"
        if jinja_text is None
        else _detect_content_format(jinja_text, default="string")
    )

    # Requests may carry their own chat template, so bound the cache.
    if len(_CONTENT_FORMATS) >= _CONTENT_FORMATS_MAXSIZE:
        _CONTENT_FORMATS.clear()
    _CONTENT_FORMATS[cache_key] = detected_format

    return detected_format


def resolve_chat_template_content_format(
    chat_template: str | None,
    tools: list[dict[str, Any]] | None,
    given_format: ChatTemplateContentFormatOption,
    tokenizer: HfTokenizer,
    *,
    model_config: ModelConfig,
) -> ChatTemplateContentFormat:
    detected_format = _resolve_chat_template_content_format(
        chat_template,
        tools,
        tokenizer,
        model_config=model_config,
    )

    if given_format == "auto":
        logger.info_once(
            "Detected the chat template content format to be '%s'. "
            "You can set `--chat-template-content-format` to override this.",
            detected_format,
        )
    elif given_format != detected_format:
        logger.warning_once(
            "You specified `--chat-template-content-format %s` "
            "which is different from the detected format '%s'. "
            "If our automatic detection is incorrect, please consider "
            "opening a GitHub issue so that we can improve it: "
            "https://github.com/vllm-project/vllm/issues/new/choose",
            given_format,
            detected_format,
        )

    return detected_format if given_format == "auto" else given_format


# adapted from https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/utils/chat_template_utils.py#L398-L412
# only preserve the parse function used to resolve chat template kwargs
class AssistantTracker(jinja2.ext.Extension):
    tags = {"generation"}

    def parse(self, parser: jinja2.parser.Parser) -> jinja2.nodes.Node:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        call = self.call_method("_generation_support")
        call_block = jinja2.nodes.CallBlock(call, [], [], body)
        return call_block.set_lineno(lineno)


def _resolve_chat_template_kwargs(chat_template: str) -> Set[str]:
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[AssistantTracker, jinja2.ext.loopcontrols],
    )
    parsed_content = env.parse(chat_template)
    template_vars = jinja2.meta.find_undeclared_variables(parsed_content)
    return template_vars


_cached_resolve_chat_template_kwargs = lru_cache(_resolve_chat_template_kwargs)


@lru_cache
def _get_hf_base_chat_template_params() -> frozenset[str]:
    from transformers import PythonBackend

    # Get standard parameters from HuggingFace's base tokenizer class.
    # This dynamically extracts parameters from PythonBackend's
    # apply_chat_template method, ensuring compatibility with tokenizers
    # that use **kwargs to receive standard parameters.

    # Read signature from HF's base class - the single source of truth
    base_sig = inspect.signature(PythonBackend.apply_chat_template)

    # Exclude VAR_KEYWORD (**kwargs) and VAR_POSITIONAL (*args) placeholders
    return frozenset(
        p.name
        for p in base_sig.parameters.values()
        if p.kind
        not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    )


def resolve_chat_template_kwargs(
    tokenizer: HfTokenizer,
    chat_template: str,
    chat_template_kwargs: dict[str, Any],
    raise_on_unexpected: bool = True,
) -> dict[str, Any]:
    # We exclude chat_template from kwargs here, because
    # chat template has been already resolved at this stage
    unexpected_vars = {"chat_template", "tokenize"}
    if raise_on_unexpected and (
        unexpected_in_kwargs := unexpected_vars & chat_template_kwargs.keys()
    ):
        raise ValueError(
            "Found unexpected chat template kwargs from request: "
            f"{unexpected_in_kwargs}"
        )

    fn_kw = {
        k
        for k in chat_template_kwargs
        if supports_kw(tokenizer.apply_chat_template, k, allow_var_kwargs=False)
    }
    template_vars = _cached_resolve_chat_template_kwargs(chat_template)

    # Allow standard HF parameters even if tokenizer uses **kwargs to receive them
    hf_base_params = _get_hf_base_chat_template_params()

    accept_vars = (fn_kw | template_vars | hf_base_params) - unexpected_vars
    return {k: v for k, v in chat_template_kwargs.items() if k in accept_vars}


def _template_error_reason(exc: BaseException) -> str:
    # Extract the most specific reason from a chat template error chain.
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, jinja2.TemplateError):
            return str(current)
        current = current.__cause__ or current.__context__
    return str(exc)


@overload
def safe_apply_chat_template(
    model_config: ModelConfig,
    tokenizer: HfTokenizer,
    conversation: list[ConversationMessage],
    *,
    tools: list[dict[str, Any]] | None = ...,
    chat_template: str | None = ...,
    tokenize: Literal[True] = ...,
    **kwargs,
) -> list[int]: ...
@overload
def safe_apply_chat_template(
    model_config: ModelConfig,
    tokenizer: HfTokenizer,
    conversation: list[ConversationMessage],
    *,
    tools: list[dict[str, Any]] | None = ...,
    chat_template: str | None = ...,
    tokenize: Literal[False] = ...,
    **kwargs,
) -> str: ...
def safe_apply_chat_template(
    model_config: ModelConfig,
    tokenizer: HfTokenizer,
    conversation: list[ConversationMessage],
    *,
    tools: list[dict[str, Any]] | None = None,
    chat_template: str | None = None,
    tokenize: bool = True,
    **kwargs,
) -> str | list[int]:
    chat_template = resolve_chat_template(
        tokenizer,
        chat_template=chat_template,
        tools=tools,
        model_config=model_config,
    )
    if chat_template is None:
        raise ChatTemplateResolutionError(
            "As of transformers v4.44, default chat template is no longer "
            "allowed, so you must provide a chat template if the tokenizer "
            "does not define one."
        )
    if any(
        msg["role"] == "developer" for msg in conversation
    ) and not _detect_developer_role_support(chat_template):
        conversation = _convert_developer_to_system(conversation)
        conversation = _consolidate_system_messages(conversation)
        logger.info_once(
            "Chat template does not support the 'developer' message role. "
            "Converting developer messages to 'system' role.",
        )
    resolved_kwargs = resolve_chat_template_kwargs(
        tokenizer=tokenizer,
        chat_template=chat_template,
        chat_template_kwargs=kwargs,
    )

    # transformers v5 changed the default of `return_dict` to True, which
    # makes `apply_chat_template(tokenize=True)` return a `BatchEncoding`
    # instead of `list[int]`. Force `return_dict=False` so downstream code
    # that expects a flat token list (e.g. `parse_dec_only_prompt`) works
    # consistently across v4 and v5.
    if tokenize and "return_dict" not in resolved_kwargs:
        resolved_kwargs["return_dict"] = False

    try:
        plain = tokenizer.apply_chat_template(
            conversation=conversation,  # type: ignore[arg-type]
            tools=tools,  # type: ignore[arg-type]
            chat_template=chat_template,
            tokenize=tokenize,
            **resolved_kwargs,
        )
    except Exception as e:
        # Chat templates reject invalid user input (e.g. an unsupported
        # `reasoning_effort` value) by raising from within the template.
        # Surface those as a 400 Bad Request carrying the template's own
        # reason (which typically lists the supported values) instead of a
        # 500 or any generic upstream wrapper message.
        logger.warning("Chat template rejected the request: %s", e)
        raise VLLMValidationError(_template_error_reason(e)) from e

    return plain


def rebuild_mm_uuids_from_mm_data(
    mm_uuids: MultiModalUUIDDict,
    mm_data: MultiModalDataDict,
) -> MultiModalUUIDDict:
    """Rebuild mm_uuids after vision_chunk processing.

    When videos are split into chunks, the original UUIDs need to be updated
    to reflect the new UUIDs generated for each chunk.

    Args:
        mm_uuids: Original UUIDs dictionary
        mm_data: Processed multimodal data with vision_chunk items

    Returns:
        Updated UUIDs dictionary with chunk UUIDs

    """
    vision_chunks = mm_data.get("vision_chunk")
    if vision_chunks is None:
        return mm_uuids

    assert all(isinstance(item, dict) for item in vision_chunks), (
        "Expected all vision_chunk items to be dicts"
    )
    vision_chunks = cast(list[dict[str, Any]], vision_chunks)

    # One entry per item; None means the item is hashed by content.
    mm_uuids = dict(mm_uuids)
    mm_uuids["vision_chunk"] = [item.get("uuid") for item in vision_chunks]

    return mm_uuids


def build_video_prompts_from_mm_data(
    mm_data: MultiModalDataDict,
) -> list[str]:
    """Build video prompts from vision_chunk data.

    Collects prompts from video chunks and groups them by video_idx.

    Args:
        mm_data: Processed multimodal data with vision_chunk items

    Returns:
        List of video prompts, one per video.

    """
    vision_chunks = mm_data.get("vision_chunk")
    if vision_chunks is None:
        return []

    # Group chunks by video_idx
    video_prompts_dict: dict[int, list[str]] = defaultdict(list)

    for item in vision_chunks:
        # vision_chunk items are always dicts (VisionChunkImage/VisionChunkVideo)
        assert isinstance(item, dict)
        if item.get("type") == "video_chunk":
            video_idx = item.get("video_idx", 0)
            prompt = item.get("prompt", "")
            video_prompts_dict[video_idx].append(prompt)

    # Build prompts in video order
    video_prompts = [
        "".join(video_prompts_dict[video_idx])
        for video_idx in sorted(video_prompts_dict.keys())
    ]

    return video_prompts


def replace_vision_chunk_video_placeholder(
    prompt_raw: str | list[int],
    mm_data: MultiModalDataDict,
    video_placeholder: str | None,
) -> str | list[int]:
    # get video placeholder, replace it with runtime video-chunk prompts
    if video_placeholder and isinstance(prompt_raw, str):
        video_prompts = build_video_prompts_from_mm_data(mm_data)

        # replace in order
        prompt_raw_parts = prompt_raw.split(video_placeholder)
        if len(prompt_raw_parts) == len(video_prompts) + 1:
            prompt_raw = "".join(
                itertools.chain.from_iterable(zip(prompt_raw_parts, video_prompts))
            )
            prompt_raw += prompt_raw_parts[-1]
        else:
            logger.warning(
                "Number of video placeholders (%d) does not match "
                "number of videos (%d) in the request.",
                len(prompt_raw_parts) - 1,
                len(video_prompts),
            )
    return prompt_raw


class HfTokensPrompt(TokensPrompt, total=False):
    """Tokenized HF prompt with metadata for rebuilding echoed text."""

    prompt_special_tokens_mask: list[int]
    """Encoding mask, sliced alongside prompt tokens before any padding."""


def tokenize_prompt(
    tokenizer: TokenizerLike,
    prompt: TextPrompt,
    params: TokenizeParams,
    *,
    want_offsets: bool = False,
) -> HfTokensPrompt:
    """Tokenize text, preserving an optional mask for truncation and echoes."""
    # With an explicit side, `TokenizeParams` truncates the prompt instead of
    # the tokenizer and keeps the tokens that the mask marks as added, so the
    # mask is needed only if the tokenizer adds special tokens. Echoes use it
    # with or without a side: it identifies truncated text inputs even when no
    # tokens were added.
    want_special_tokens_mask = params.truncate_prompt_tokens is not None and (
        params.needs_detokenization
        or (params.truncation_side is not None and params.add_special_tokens)
    )
    text = prompt["prompt"]
    explicit = want_offsets and params.return_token_offsets
    kwargs = params.get_encode_kwargs()
    if explicit:
        kwargs["return_offsets_mapping"] = True
    if want_special_tokens_mask:
        encoding = encode_with_special_tokens_mask(
            tokenizer, text, allow_value_error=want_offsets and not explicit, **kwargs
        )
    else:
        encoding = tokenizer(text, **kwargs)
    offsets = (
        get_encoding_offsets(encoding, tokenizer, text, required=explicit)
        if want_offsets
        else None
    )
    tokenized = cast(
        HfTokensPrompt,
        BaseRenderer._build_tokens_prompt(
            encoding["input_ids"], prompt, offset_mapping=offsets
        ),
    )
    token_ids = tokenized["prompt_token_ids"]
    if (
        want_offsets
        and params.retain_token_offsets
        and (added := get_encoding_added_token_mask(encoding))
        and any(added)
    ):
        tokenized["prompt_added_token_mask"] = added
    if (
        want_special_tokens_mask
        and (mask := encoding.get("special_tokens_mask")) is not None
        and len(mask) == len(token_ids)
    ):
        tokenized["prompt_special_tokens_mask"] = mask
    return tokenized


def _get_detokenization_tokens(prompt: TokensPrompt) -> list[int]:
    token_ids = prompt["prompt_token_ids"]
    special_tokens_mask = cast(HfTokensPrompt, prompt).pop(
        "prompt_special_tokens_mask", None
    )
    if special_tokens_mask is None or not any(special_tokens_mask):
        return token_ids
    # The mask already follows truncation; TokenizeParams pads only token_ids.
    # IDs beyond the mask are therefore padding tokens.
    echo_mask = [
        index >= len(special_tokens_mask) or not special_tokens_mask[index]
        for index in range(len(token_ids))
    ]
    prompt["prompt_echo_mask"] = echo_mask
    return [token_id for token_id, visible in zip(token_ids, echo_mask) if visible]


def detokenize_prompt(tokenizer: TokenizerLike, prompt: TokensPrompt) -> TokensPrompt:
    """Rebuild prompt text without tokenizer-added special tokens."""
    prompt["prompt"] = tokenizer.decode(_get_detokenization_tokens(prompt))
    return prompt


async def detokenize_prompt_async(
    decode: Callable[[list[int]], Awaitable[str]], prompt: TokensPrompt
) -> TokensPrompt:
    """Rebuild prompt text using the renderer's asynchronous decoder."""
    prompt["prompt"] = await decode(_get_detokenization_tokens(prompt))
    return prompt


_T = TypeVar("_T", bound=TokenizerLike)


class BaseHfRenderer(BaseRenderer[_T]):
    """Shared tokenization and echo reconstruction for HF-family renderers."""

    def _tokenize_prompt(
        self, prompt: TextPrompt, params: TokenizeParams
    ) -> TokensPrompt:
        return tokenize_prompt(
            self.get_tokenizer(),
            prompt,
            params,
            want_offsets=self._wants_offsets(prompt, params),
        )

    def _detokenize_prompt(self, prompt: TokensPrompt) -> TokensPrompt:
        return detokenize_prompt(self.get_tokenizer(), prompt)

    async def _detokenize_prompt_async(self, prompt: TokensPrompt) -> TokensPrompt:
        return await detokenize_prompt_async(self._async_tokenizer_decode, prompt)


class HfRenderer(BaseHfRenderer[HfTokenizer]):
    _server_owned_chat_template_kwargs = HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def resolve_chat_template(
        self, tools: list[dict[str, Any]] | None = None
    ) -> str | None:
        """Resolve the configured HF template for the given tool definitions."""
        return resolve_chat_template(
            self.get_tokenizer(),
            self.chat_template_config.chat_template,
            tools,
            model_config=self.model_config,
        )

    def __init__(
        self,
        config: VllmConfig,
        tokenizer: HfTokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        self.use_unified_vision_chunk = getattr(
            config.model_config.hf_config, "use_unified_vision_chunk", False
        )

        self._apply_chat_template_async = make_async(
            safe_apply_chat_template, executor=self._executor
        )

    def _prepare_tokenizer(self, tokenizer: HfTokenizer) -> None:
        # Skip for mock configs
        if getattr(self.model_config, "enable_prompt_embeds", False):
            _ensure_prompt_embeds_placeholder_token(tokenizer)

    @override
    def _render_messages_with_budget(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
        tok_params: TokenizeParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        return self.render_messages(
            messages,
            params,
            tokenize_params=tok_params,
        )

    @override
    async def _render_messages_async_with_budget(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
        tok_params: TokenizeParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        return await self.render_messages_async(
            messages,
            params,
            tokenize_params=tok_params,
        )

    def _replace_executor(self) -> None:
        """Replace the inner render pool after a stuck worker.

        Called after a render timeout so that the stuck thread (which CPython
        cannot interrupt) does not permanently block all subsequent renders.
        The executor *object* is kept so `make_async` wrappers bound at
        init (tokenize, decode, pooling, derender) keep submitting work.
        The old inner pool is abandoned with wait=False — its thread will
        eventually finish or be reaped on process exit.
        """
        self._executor.replace_inner()
        logger.warning(
            "Chat template render timed out — executor pool replaced "
            "(%d worker(s)). The stuck thread may continue consuming "
            "CPU until the process exits.",
            self.model_config.renderer_num_workers,
        )

    async def _render_with_timeout(self, coro):
        """Run a template-rendering coroutine with a timeout.

        On timeout, replaces the executor so subsequent renders are not
        permanently blocked by the stuck thread.
        """
        timeout = envs.VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT
        if timeout <= 0:
            return await coro
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except TimeoutError:
            self._replace_executor()
            raise TimeoutError(
                f"Chat template rendering timed out after "
                f"{timeout}s. This may indicate a malicious or "
                f"excessively complex template. Adjust "
                f"VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT to override."
            ) from None

    def _can_produce_offsets(self) -> bool:
        # Only fast tokenizers expose offset_mapping.
        return self.tokenizer is not None and self.tokenizer.is_fast

    def supports_tool_reference(self, params: ChatParams) -> bool:
        """String content flattens tool references before the template sees them."""
        if self.tokenizer is None:
            return False
        template = resolve_chat_template(
            self.tokenizer,
            params.chat_template,
            params.chat_template_kwargs.get("tools"),
            model_config=self.model_config,
        )
        return (
            template is not None
            and "tool_reference" in template
            and self._resolve_content_format(params) != "string"
        )

    def _resolve_content_format(self, params: ChatParams) -> ChatTemplateContentFormat:
        return resolve_chat_template_content_format(
            chat_template=params.chat_template,
            tools=params.chat_template_kwargs.get("tools"),
            given_format=params.chat_template_content_format,
            tokenizer=self.get_tokenizer(),
            model_config=self.model_config,
        )

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
        *,
        tokenize_params: TokenizeParams | None = None,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        model_config = self.model_config
        tokenizer = self.get_tokenizer()

        prompt_embeds_placeholder_token_id: int | None = None
        if model_config.enable_prompt_embeds:
            prompt_embeds_placeholder_token_id = (
                _ensure_prompt_embeds_placeholder_token(tokenizer)
            )

        with use_media_request_budgets_if_needed():
            conversation, mm_data, mm_uuids = parse_chat_messages(
                messages,
                model_config,
                content_format=self._resolve_content_format(params),
                media_io_kwargs=params.media_io_kwargs,
                mm_processor_kwargs=params.mm_processor_kwargs,
            )
            prompt_embeds_budget = get_prompt_embeds_budget()
            assert prompt_embeds_budget is not None

        # prompt_embeds tensors are carried by the tracker through mm_data,
        # but they must NOT be fed to the MM processor (which would reject
        # the unknown key). Extract them here.
        prompt_embeds_tensors: list[torch.Tensor] | None = None
        if mm_data is not None and "prompt_embeds" in mm_data:
            prompt_embeds_tensors = list(
                cast(Sequence[torch.Tensor], mm_data["prompt_embeds"])
            )
            mm_data = {k: v for k, v in mm_data.items() if k != "prompt_embeds"}
            if not mm_data:
                mm_data = None

        chat_template_kwargs = params.get_apply_chat_template_kwargs()
        if prompt_embeds_tensors:
            visibility_check_kwargs = chat_template_kwargs.copy()
            visibility_check_kwargs["tokenize"] = False
            rendered = safe_apply_chat_template(
                model_config,
                tokenizer,
                conversation,
                **visibility_check_kwargs,
            )
            assert isinstance(rendered, str)
            prompt_embeds_tensors, conversation = _filter_prompt_embeds_by_template(
                conversation,
                prompt_embeds_tensors,
                rendered,
            )

        if prompt_embeds_tensors:
            # prompt_embeds post-processing requires prompt_token_ids.
            if chat_template_kwargs.get("tokenize") is False:
                logger.warning_once(_TOKENIZE_OVERRIDE_WARNING)
            chat_template_kwargs["tokenize"] = True

        prompt_raw = safe_apply_chat_template(
            model_config,
            tokenizer,
            conversation,
            **chat_template_kwargs,
        )

        # NOTE: use_unified_vision_chunk is currently specific to Kimi-K2.5
        # model which uses unified vision chunks for both images and videos.
        if (
            self.use_unified_vision_chunk
            and mm_uuids is not None
            and mm_data is not None
        ):
            mm_uuids = rebuild_mm_uuids_from_mm_data(mm_uuids, mm_data)

            # get video placeholder, replace it with runtime video-chunk prompts
            video_placeholder = getattr(
                model_config.hf_config, "video_placeholder", None
            )
            prompt_raw = cast(
                list[int],
                replace_vision_chunk_video_placeholder(
                    prompt_raw,
                    mm_data,
                    video_placeholder,
                ),
            )

        prompt = parse_dec_only_prompt(prompt_raw)

        # When `prompt_embeds` is mixed with other modality data,
        # `_process_tokens` runs `_process_multimodal` first (expanding
        # `<|AUDIO|>` / `<|IMAGE|>` placeholders) and then
        # `_apply_prompt_embeds_to_engine_input` augments the result.
        # Stash the tensors and placeholder ID for that override to consume.
        if prompt_embeds_tensors and mm_data:
            assert prompt_embeds_placeholder_token_id is not None
            cast(dict, prompt)["_prompt_embeds"] = (
                prompt_embeds_tensors,
                prompt_embeds_placeholder_token_id,
            )
            if params.mm_processor_kwargs:
                cast(dict, prompt)["mm_processor_kwargs"] = params.mm_processor_kwargs
        elif prompt_embeds_tensors:
            assert prompt_embeds_placeholder_token_id is not None
            if tokenize_params is None:
                self._apply_prompt_embeds_to_prompt(
                    prompt,
                    prompt_embeds_tensors,
                    prompt_embeds_placeholder_token_id,
                    prompt_embeds_budget,
                )
            else:
                cast(dict, prompt)["_deferred_prompt_embeds"] = (
                    prompt_embeds_tensors,
                    prompt_embeds_placeholder_token_id,
                    prompt_embeds_budget,
                )

        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
        *,
        tokenize_params: TokenizeParams | None = None,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        model_config = self.model_config
        tokenizer = self.get_tokenizer()

        prompt_embeds_placeholder_token_id: int | None = None
        if model_config.enable_prompt_embeds:
            prompt_embeds_placeholder_token_id = (
                _ensure_prompt_embeds_placeholder_token(tokenizer)
            )

        with use_media_request_budgets_if_needed():
            conversation, mm_data, mm_uuids = await parse_chat_messages_async(
                messages,
                model_config,
                content_format=self._resolve_content_format(params),
                media_io_kwargs=params.media_io_kwargs,
                mm_processor_kwargs=params.mm_processor_kwargs,
            )
            prompt_embeds_budget = get_prompt_embeds_budget()
            assert prompt_embeds_budget is not None

        prompt_embeds_tensors: list[torch.Tensor] | None = None
        if mm_data is not None and "prompt_embeds" in mm_data:
            prompt_embeds_tensors = list(
                cast(Sequence[torch.Tensor], mm_data["prompt_embeds"])
            )
            mm_data = {k: v for k, v in mm_data.items() if k != "prompt_embeds"}
            if not mm_data:
                mm_data = None

        chat_template_kwargs = params.get_apply_chat_template_kwargs()
        if prompt_embeds_tensors:
            visibility_check_kwargs = chat_template_kwargs.copy()
            visibility_check_kwargs["tokenize"] = False
            rendered = await self._render_with_timeout(
                self._apply_chat_template_async(
                    model_config,
                    tokenizer,
                    conversation,
                    **visibility_check_kwargs,
                )
            )
            assert isinstance(rendered, str)
            prompt_embeds_tensors, conversation = _filter_prompt_embeds_by_template(
                conversation,
                prompt_embeds_tensors,
                rendered,
            )

        if prompt_embeds_tensors:
            # prompt_embeds post-processing requires prompt_token_ids.
            if chat_template_kwargs.get("tokenize") is False:
                logger.warning_once(_TOKENIZE_OVERRIDE_WARNING)
            chat_template_kwargs["tokenize"] = True

        prompt_raw = await self._render_with_timeout(
            self._apply_chat_template_async(
                model_config,
                tokenizer,
                conversation,
                **chat_template_kwargs,
            )
        )

        # NOTE: use_unified_vision_chunk is currently specific to Kimi-K2.5
        # model which uses unified vision chunks for both images and videos.
        if (
            self.use_unified_vision_chunk
            and mm_uuids is not None
            and mm_data is not None
        ):
            mm_uuids = rebuild_mm_uuids_from_mm_data(mm_uuids, mm_data)

            # get video placeholder, replace it with runtime video-chunk prompts
            video_placeholder = getattr(
                model_config.hf_config, "video_placeholder", None
            )
            prompt_raw = cast(
                list[int],
                replace_vision_chunk_video_placeholder(
                    prompt_raw,
                    mm_data,
                    video_placeholder,
                ),
            )

        prompt = parse_dec_only_prompt(prompt_raw)

        # See `render_messages` for the rationale.
        if prompt_embeds_tensors and mm_data:
            assert prompt_embeds_placeholder_token_id is not None
            cast(dict, prompt)["_prompt_embeds"] = (
                prompt_embeds_tensors,
                prompt_embeds_placeholder_token_id,
            )
            if params.mm_processor_kwargs:
                cast(dict, prompt)["mm_processor_kwargs"] = params.mm_processor_kwargs
        elif prompt_embeds_tensors:
            assert prompt_embeds_placeholder_token_id is not None
            if tokenize_params is None:
                self._apply_prompt_embeds_to_prompt(
                    prompt,
                    prompt_embeds_tensors,
                    prompt_embeds_placeholder_token_id,
                    prompt_embeds_budget,
                )
            else:
                cast(dict, prompt)["_deferred_prompt_embeds"] = (
                    prompt_embeds_tensors,
                    prompt_embeds_placeholder_token_id,
                    prompt_embeds_budget,
                )

        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt

    @override
    def _process_tokens(
        self,
        prompt: TokensPrompt,
        *,
        skip_mm_cache: bool = False,
    ) -> TokensInput | MultiModalInput:
        """Pre-expand `prompt_embeds` sentinels before delegating to the MM
        processor, then attach `prompt_embeds` modality data to the result.

        Mixed mode only: the `_prompt_embeds` stash is set by
        `render_messages` when `prompt_embeds` co-exist with other MM data
        (images, audio, …).  We expand each 1-token sentinel to an N-token
        span *before* calling `super()._process_tokens()` so the MM
        processor records all placeholder offsets in the final (post-expansion)
        coordinate space, no offset shifting needed afterwards.
        """
        prompt_embeds_info = cast(dict, prompt).pop("_prompt_embeds", None)
        if prompt_embeds_info is None:
            return super()._process_tokens(prompt, skip_mm_cache=skip_mm_cache)

        tensors, placeholder_token_id = prompt_embeds_info
        mm_updates = _build_prompt_embeds_updates(tensors, placeholder_token_id)
        cast(dict, prompt)["prompt_token_ids"] = _expand_prompt_embeds_placeholders(
            list(prompt["prompt_token_ids"]), mm_updates
        )
        engine_input = super()._process_tokens(prompt, skip_mm_cache=skip_mm_cache)
        self._apply_prompt_embeds_to_engine_input(
            cast(MultiModalInput, engine_input),
            tensors,
            mm_updates,
        )

        return engine_input

    @override
    async def _process_tokens_async(
        self,
        prompt: TokensPrompt,
        *,
        skip_mm_cache: bool = False,
    ) -> TokensInput | MultiModalInput:
        """Async equivalent of `_process_tokens`."""
        prompt_embeds_info = cast(dict, prompt).pop("_prompt_embeds", None)
        if prompt_embeds_info is None:
            return await super()._process_tokens_async(
                prompt, skip_mm_cache=skip_mm_cache
            )

        tensors, placeholder_token_id = prompt_embeds_info
        mm_updates = _build_prompt_embeds_updates(tensors, placeholder_token_id)
        cast(dict, prompt)["prompt_token_ids"] = _expand_prompt_embeds_placeholders(
            list(prompt["prompt_token_ids"]), mm_updates
        )
        engine_input = await super()._process_tokens_async(
            prompt, skip_mm_cache=skip_mm_cache
        )
        self._apply_prompt_embeds_to_engine_input(
            cast(MultiModalInput, engine_input),
            tensors,
            mm_updates,
        )

        return engine_input

    @override
    def _tokenize_singleton_prompt(
        self,
        prompt: SingletonDictPrompt,
        params: TokenizeParams,
    ) -> SingletonTokPrompt:
        # Deferred prompt embeddings expand after the base tokenization step.
        # Padding here would be computed from the compressed placeholder
        # sequence and could be kept instead of real prompt content by later
        # truncation. Apply it after expansion in _expand_deferred_prompt_embeds.
        if "_deferred_prompt_embeds" in prompt and params.pad_prompt_tokens is not None:
            params = params.with_kwargs(pad_prompt_tokens=None)
        return super()._tokenize_singleton_prompt(prompt, params)

    @override
    def _process_singleton(
        self,
        prompt: SingletonTokPrompt,
        *,
        skip_mm_cache: bool = False,
        tok_params: TokenizeParams | None = None,
    ) -> Any:
        self._expand_deferred_prompt_embeds(prompt, tok_params)
        return super()._process_singleton(
            prompt, skip_mm_cache=skip_mm_cache, tok_params=tok_params
        )

    @override
    async def _process_singleton_async(
        self,
        prompt: SingletonTokPrompt,
        *,
        skip_mm_cache: bool = False,
        tok_params: TokenizeParams | None = None,
    ) -> Any:
        self._expand_deferred_prompt_embeds(prompt, tok_params)
        return await super()._process_singleton_async(
            prompt, skip_mm_cache=skip_mm_cache, tok_params=tok_params
        )

    def _expand_deferred_prompt_embeds(
        self,
        prompt: SingletonTokPrompt,
        tok_params: TokenizeParams | None,
    ) -> None:
        prompt_embeds_info = cast(dict, prompt).pop("_deferred_prompt_embeds", None)
        if prompt_embeds_info is None:
            return

        tensors, placeholder_token_id, budget = prompt_embeds_info
        token_ids = cast(list[int] | None, prompt.get("prompt_token_ids"))
        if token_ids is None:
            raise RuntimeError(_MISSING_PROMPT_TOKEN_IDS_ERROR)

        num_placeholders = token_ids.count(placeholder_token_id)
        if num_placeholders == 0:
            return
        if num_placeholders > len(tensors):
            raise ValueError(
                f"Expected at most {len(tensors)} prompt_embeds placeholder "
                f"tokens in the rendered prompt, found {num_placeholders}."
            )

        if num_placeholders < len(tensors):
            side = (tok_params.truncation_side if tok_params else None) or (
                self.tokenizer.truncation_side
            )
            tensors = (
                tensors[-num_placeholders:]
                if side == "left"
                else tensors[:num_placeholders]
            )

        if tok_params is not None and tok_params.truncate_prompt_tokens is not None:
            expanded_length = (
                len(token_ids)
                - num_placeholders
                + sum(tensor.shape[0] for tensor in tensors)
            )
            truncation = tok_params._truncation_slice(self.tokenizer, expanded_length)
            if truncation is not None:
                keep_start, keep_stop, _ = truncation.indices(expanded_length)
                new_token_ids: list[int] = []
                new_tensors: list[torch.Tensor] = []
                tensor_index = 0
                expanded_offset = 0
                for token_id in token_ids:
                    if token_id != placeholder_token_id:
                        if keep_start <= expanded_offset < keep_stop:
                            new_token_ids.append(token_id)
                        expanded_offset += 1
                        continue

                    tensor = tensors[tensor_index]
                    tensor_index += 1
                    span_end = expanded_offset + tensor.shape[0]
                    span_start = max(expanded_offset, keep_start)
                    span_stop = min(span_end, keep_stop)
                    if span_start < span_stop:
                        new_token_ids.append(token_id)
                        new_tensors.append(
                            tensor[
                                span_start - expanded_offset : span_stop
                                - expanded_offset
                            ]
                        )
                    expanded_offset = span_end

                token_ids[:] = new_token_ids
                tensors = new_tensors

        if tok_params is not None:
            expanded_length = (
                len(token_ids)
                - token_ids.count(placeholder_token_id)
                + sum(tensor.shape[0] for tensor in tensors)
            )
            tok_params.validate_token_count(expanded_length)

            pad_length = tok_params.pad_prompt_tokens
            if pad_length is not None and pad_length < 0:
                pad_length = tok_params.max_input_tokens
            if pad_length is not None and pad_length > expanded_length:
                # Pad the expanded token sequence before building its embedding
                # matrix so padding is included in the size check and allocation.
                pad_count = pad_length - expanded_length
                token_ids.extend([self.tokenizer.pad_token_id] * pad_count)

        if not tensors:
            return

        self._apply_prompt_embeds_to_prompt(
            prompt, list(tensors), placeholder_token_id, budget
        )

    @staticmethod
    def _apply_prompt_embeds_to_prompt(
        prompt: DictPrompt,
        prompt_embeds_tensors: list[torch.Tensor],
        placeholder_token_id: int,
        budget: TensorDecodeBudget | None = None,
    ) -> None:
        """Mutate `prompt` from `TokensPrompt` to `EmbedsPrompt` shape.

        Pure `prompt_embeds` path only (no other MM modalities).  Expands
        each `<prompt_embeds>` sentinel token into an N-token span and builds
        the full-length `prompt_embeds` tensor + `prompt_is_token_ids` mask
        that the engine's `enable_prompt_embeds` worker branch consumes.
        """
        token_ids = cast(list[int] | None, prompt.get("prompt_token_ids"))
        if token_ids is None:
            raise RuntimeError(_MISSING_PROMPT_TOKEN_IDS_ERROR)

        embeds_orig_positions: list[int] = [
            i for i, tok in enumerate(token_ids) if tok == placeholder_token_id
        ]
        if len(embeds_orig_positions) != len(prompt_embeds_tensors):
            raise ValueError(
                f"Expected {len(prompt_embeds_tensors)} prompt_embeds "
                f"placeholder tokens in the rendered prompt, found "
                f"{len(embeds_orig_positions)}."
            )

        mm_updates = _build_prompt_embeds_updates(
            prompt_embeds_tensors, placeholder_token_id
        )
        expanded = _expand_prompt_embeds_placeholders(token_ids, mm_updates)
        positions = _build_prompt_embeds_positions(
            expanded, len(prompt_embeds_tensors), mm_updates
        )

        embeds_prompt = cast(EmbedsPrompt, prompt)
        embeds_prompt["prompt_token_ids"] = expanded
        full_embeds, is_token_ids_mask = _build_mixed_prompt_embeds(
            expanded,
            prompt_embeds_tensors,
            positions,
            budget,
        )
        embeds_prompt["prompt_embeds"] = full_embeds
        embeds_prompt["prompt_is_token_ids"] = is_token_ids_mask

    def _apply_prompt_embeds_to_engine_input(
        self,
        engine_input: MultiModalInput,
        prompt_embeds_tensors: list[torch.Tensor],
        mm_updates: MultiModalPromptUpdates,
    ) -> None:
        """Augment `engine_input` in-place with a `prompt_embeds` modality.

        Mixed mode: called after `_process_multimodal` has already run on the
        pre-expanded token IDs (expansion was done in `_process_tokens` before
        calling `super()`).  Locates the already-expanded `prompt_embeds` spans
        and adds `prompt_embeds` entries to `mm_kwargs`, `mm_hashes`, and
        `mm_placeholders`.
        """
        # token_ids already contain the pre-expanded N-token spans.
        token_ids = list(engine_input["prompt_token_ids"])

        positions = _build_prompt_embeds_positions(
            token_ids, len(prompt_embeds_tensors), mm_updates
        )

        pe_kwargs_items: list[MultiModalKwargsItem] = []
        pe_hashes: list[str] = []
        pe_placeholders: list[PlaceholderRange] = []
        mm_config = self.model_config.get_multimodal_config()
        for tensor, (start, length) in zip(
            prompt_embeds_tensors, positions, strict=True
        ):
            token_ids[start : start + length] = [0] * length
            pe_kwargs_items.append(
                MultiModalKwargsItem(
                    {
                        "embedding": MultiModalFieldElem(
                            data=tensor,
                            field=MultiModalSharedField(batch_size=1),
                        )
                    }
                )
            )
            pe_hashes.append(
                MultiModalHasher.hash_kwargs(
                    mm_config.mm_hasher_algorithm, prompt_embeds=tensor
                )
            )
            # `is_embed=None` matches the existing image_embeds-style
            # "no encoder, just splice the tensor directly" semantics.
            pe_placeholders.append(
                PlaceholderRange(offset=start, length=length, is_embed=None)
            )

        engine_input["prompt_token_ids"] = token_ids
        cast(
            MultiModalKwargsItems[MultiModalKwargsItem | None],
            engine_input["mm_kwargs"],
        )["prompt_embeds"] = pe_kwargs_items
        engine_input["mm_hashes"] = {
            **engine_input["mm_hashes"],
            "prompt_embeds": pe_hashes,
        }
        cast(dict, engine_input["mm_placeholders"])["prompt_embeds"] = pe_placeholders
