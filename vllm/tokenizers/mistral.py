# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, overload

from mistral_common.guidance.grammar_factory import GrammarFactory
from mistral_common.guidance.tokenizer import from_mistral_tokenizer
from mistral_common.protocol.instruct.request import (
    ChatCompletionRequest as MistralChatCompletionRequest,
)
from mistral_common.protocol.instruct.request import (
    ReasoningEffort,
)
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.base import (
    SpecialTokenPolicy,
    SpecialTokens,
    Tokenizer,
)
from mistral_common.tokens.tokenizers.instruct import (
    InstructTokenizerBase,
)
from mistral_common.tokens.tokenizers.mistral import (
    MistralTokenizer as MistralCommonTokenizer,
)
from mistral_common.tokens.tokenizers.sentencepiece import (
    SentencePieceTokenizer,
)
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from pydantic import ValidationError
from sentencepiece import SentencePieceProcessor
from transformers.tokenization_mistral_common import MistralCommonBackend

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.multimodal.image import normalize_image
from vllm.multimodal.utils import encode_image_url
from vllm.renderers.chat_utils import ChatCompletionMessageParam
from vllm.tokenizers.detokenizer_utils import (
    decode_sentencepiece_with_offsets,
    decode_utf8_with_offsets,
)
from vllm.tokenizers.protocol import SupportsPromptOffsets, TokenizerLike

if TYPE_CHECKING:
    import llguidance
    from transformers import BatchEncoding

logger = init_logger(__name__)


def maybe_serialize_tool_calls(request: "MistralChatCompletionRequest"):
    # SEE: https://github.com/vllm-project/vllm/pull/9951
    # Credits go to: @gcalmettes
    # NOTE: There is currently a bug in pydantic where attributes
    # declared as iterables are replaced in the instances by
    # pydantic-core ValidatorIterator instance. In particular, this
    # affects tool_calls defined in ChatCompletionAssistantMessageParam
    # model:
    # see:
    #   - https://github.com/pydantic/pydantic/issues/9467
    # As a result, tool_calls from assistant messages are never
    # deserialized in the request object if the tool_calls iterator is
    # not consumed. This affect messages passed to the MistralTokenizer
    # since no chat template is applied and therefore the tools_calls
    # iterator is not directly consumed.
    # Issue is tracked on Pydantic side, with resolution planned for
    # v2.11 release. In the meantime, the official workaround is to
    # consume the iterator so the tool_calls are correctly deserialized
    # in the OpenAI ChatCompletionAssistantMessageParam object
    # https://github.com/pydantic/pydantic/issues/9467#issuecomment-2442097291
    # Official Pydantic Issues:
    #   - https://github.com/pydantic/pydantic/issues/9541
    # TODO: remove when pydantic v2.11 is released
    for i, message in enumerate(request.messages):
        if message.get("role") == "assistant":
            if (tool_calls_validator := message.get("tool_calls", None)) is not None:
                try:
                    validated_tool_calls = list(tool_calls_validator)
                except ValidationError as e:
                    raise ValueError(
                        "Validating messages' `tool_calls` raised an error. "
                        "Please ensure `tool_calls` are iterable of tool calls."
                    ) from e
            else:
                validated_tool_calls = []

            request.messages[i]["tool_calls"] = validated_tool_calls


def truncate_tool_call_ids(request: "MistralChatCompletionRequest"):
    """Truncates tool call IDs for Mistral's ID requirements."""
    for i, message in enumerate(request.messages):
        if message.get("role") == "assistant":
            tool_calls = message.get("tool_calls", [])
            for tool_call in tool_calls:
                if len(tool_call["id"]) > 9:
                    logger.warning(
                        "Truncating tool call ID: %s to %s",
                        tool_call["id"],
                        tool_call["id"][-9:],
                    )
                    tool_call["id"] = tool_call["id"][-9:]

            request.messages[i]["tool_calls"] = tool_calls

        elif message.get("role") in {"tool_results", "tool"}:
            if "tool_call_id" in message:
                tool_call_id = message["tool_call_id"]

                if len(tool_call_id) > 9:
                    logger.warning(
                        "Truncating tool_call_id: %s to %s",
                        tool_call_id,
                        tool_call_id[-9:],
                    )
                    tool_call_id = tool_call_id[-9:]
                request.messages[i]["tool_call_id"] = tool_call_id


def _image_pil_parts_to_urls(
    messages: list["ChatCompletionMessageParam"],
) -> list["ChatCompletionMessageParam"]:
    """Send `image_pil` parts as data URLs, which mistral-common accepts."""

    def convert(part: Any) -> Any:
        if (
            isinstance(part, dict)
            and part.get("type") in (None, "image_pil")
            and (image := part.get("image_pil")) is not None
        ):
            # Apply EXIF orientation so mistral-common counts image tokens for
            # the same size vLLM's vision processor sees.
            url = encode_image_url(normalize_image(image))
            return {"type": "image_url", "image_url": {"url": url}}
        return part

    converted = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, (list, tuple)):
            message = cast(
                "ChatCompletionMessageParam",
                {**message, "content": [convert(part) for part in content]},
            )
        converted.append(message)
    return converted


def _validate_apply_chat_template_args(
    messages: list["ChatCompletionMessageParam"],
    continue_final_message: bool = False,
    add_generation_prompt: bool = False,
) -> None:
    if add_generation_prompt and continue_final_message:
        raise ValueError(
            "Cannot set both `add_generation_prompt` and "
            "`continue_final_message` to True."
        )

    last_message = cast(dict[str, Any], messages[-1])
    # add_generation_prompt is directly handled by the tokenizer but we
    # check if the user is trying to use it with a final assistant message
    # which is probably not what they want.
    # If add_generation_prompt is False, we don't need to check anything.
    if add_generation_prompt and last_message["role"] == "assistant":
        raise ValueError(
            "Cannot set `add_generation_prompt` to True when "
            "the last message is from the assistant. Consider "
            "using `continue_final_message` instead."
        )
    if continue_final_message and last_message["role"] != "assistant":
        raise ValueError(
            "Cannot set `continue_final_message` to True when "
            "the last message is not from the assistant."
        )


def validate_request_params(request: "ChatCompletionRequest"):
    chat_template_kwargs = request.chat_template_kwargs or {}
    if (
        request.chat_template is not None
        or chat_template_kwargs.get("chat_template") is not None
    ):
        raise VLLMValidationError(
            "chat_template is not supported for Mistral tokenizers.",
            parameter="chat_template",
        )

    reasoning_effort = request.reasoning_effort
    nested_effort = chat_template_kwargs.get("reasoning_effort")
    if nested_effort is not None:
        if reasoning_effort is None:
            reasoning_effort = request.reasoning_effort = nested_effort
        elif reasoning_effort != nested_effort:
            raise VLLMValidationError(
                f"reasoning_effort={reasoning_effort!r} conflicts with "
                f"chat_template_kwargs.reasoning_effort={nested_effort!r}.",
                parameter="reasoning_effort",
            )

    if reasoning_effort is not None and reasoning_effort not in list(ReasoningEffort):
        raise VLLMValidationError(
            f"reasoning_effort={reasoning_effort} is not supported by "
            "Mistral models. Supported values are: "
            f"{[e.value for e in ReasoningEffort]}.",
            parameter="reasoning_effort",
        )


def _tekken_token_to_id(tokenizer: "Tekkenizer", t: str | bytes) -> int:
    assert isinstance(tokenizer, Tekkenizer), type(tokenizer)

    t_bytes = t.encode("utf-8") if not isinstance(t, bytes) else t
    shift = tokenizer.num_special_tokens
    try:
        return shift + tokenizer._tekken_token2id_nospecial[t_bytes]
    except KeyError:
        t_str = t_bytes.decode("utf-8")
        if t_str in tokenizer._special_tokens_reverse_vocab:
            return tokenizer._special_tokens_reverse_vocab[t_str]
        logger.warning(
            "Failed to convert token %s to id, replacing with <unk>", t_bytes
        )
        return tokenizer.unk_id


def tekken_convert_tokens_to_string(
    tokenizer: "Tekkenizer", tokens: Sequence[str | bytes]
) -> str:
    if any(isinstance(t, bytes) for t in tokens):
        ids = [_tekken_token_to_id(tokenizer, t) for t in tokens]
        return tokenizer.decode(ids, SpecialTokenPolicy.KEEP)
    return "".join(cast(Sequence[str], tokens))


# Chat-template kwargs that vLLM injects for HF/Cohere templates. They are not
# mistral-common request fields, so don't forward them to `from_openai`.
_TEMPLATE_ONLY_KWARGS = ("cohere_format",)

# Chat-template kwargs that reach `ChatCompletionRequest.from_openai` unchanged.
_MISTRAL_REQUEST_KWARGS = frozenset(MistralChatCompletionRequest.model_fields) | {
    "chat_template",
    "seed",
}

_REASONING_EFFORT_ORDER = tuple(e.value for e in ReasoningEffort)


def _resolve_enable_thinking(
    enable_thinking: object,
    reasoning_effort: object,
    effort_builder: Any,
) -> str | None:
    """Translate an HF-style `enable_thinking` flag to a Mistral effort."""
    if not isinstance(enable_thinking, bool):
        raise ValueError("enable_thinking must be a boolean or null")
    if reasoning_effort is not None:
        return None
    if effort_builder is None or not effort_builder.values:
        logger.warning(
            "Ignoring enable_thinking=%s: this Mistral model does not "
            "support reasoning_effort.",
            enable_thinking,
        )
        return None

    effort_rank = {effort: rank for rank, effort in enumerate(_REASONING_EFFORT_ORDER)}
    efforts = sorted(
        (getattr(effort, "value", effort) for effort in effort_builder.values),
        key=lambda effort: effort_rank.get(effort, len(effort_rank)),
    )
    if not enable_thinking:
        return efforts[0]

    default = getattr(effort_builder.default, "value", effort_builder.default)
    if default not in (None, "none"):
        return None
    enabled = [effort for effort in efforts if effort != "none"]
    if not enabled:
        logger.warning(
            "Ignoring enable_thinking=True: this Mistral model only accepts "
            "reasoning_effort=none."
        )
        return None
    return enabled[0]


class MistralTokenizer(TokenizerLike, SupportsPromptOffsets):
    IS_MISTRAL_TOKENIZER = True  # used by vllm.utils.mistral

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path,
        *args,
        trust_remote_code: bool = False,
        revision: str | None = None,
        download_dir: str | None = None,
        **kwargs,
    ) -> "MistralTokenizer":
        tokenizer = MistralCommonBackend.from_pretrained(
            path_or_repo_id,
            *args,
            mode=ValidationMode.test,
            cache_dir=download_dir,
            revision="main" if revision is None else revision,
            **kwargs,
        )

        return cls(tokenizer)

    def __init__(self, tokenizer: MistralCommonBackend) -> None:
        super().__init__()

        self.transformers_tokenizer: MistralCommonBackend = tokenizer
        self.mistral: MistralCommonTokenizer = tokenizer.tokenizer
        self.instruct: InstructTokenizerBase = self.mistral.instruct_tokenizer
        self.tokenizer: Tokenizer = self.instruct.tokenizer

        mode = self.mistral._chat_completion_request_validator._mode
        if mode != ValidationMode.test:
            raise ValueError(
                "Mistral tokenizer must be in test mode. Make sure to "
                "set `mode='ValidationMode.test'` when creating the "
                "Mistral tokenizer."
            )

        _mistral_version_str = str(self.tokenizer.version.value)
        self.version: int = int(_mistral_version_str.split("v")[-1])

        self.is_tekken = isinstance(self.tokenizer, Tekkenizer)
        self.is_spm = isinstance(self.tokenizer, SentencePieceTokenizer)
        if not (self.is_tekken or self.is_spm):
            raise TypeError(f"Unsupported tokenizer: {type(self.tokenizer)}")

        # Reverse order to ensure that the lowest token id is kept.
        self._vocab_dict = {
            self.tokenizer.id_to_piece(i): i for i in range(self.vocab_size - 1, -1, -1)
        }
        # Sort the dict for convenience
        self._vocab_dict = dict(sorted(self._vocab_dict.items(), key=lambda x: x[1]))

        # Vocab sorted by token id.
        self._vocab = self.tokenizer.vocab()
        self._max_token_id = self.vocab_size - 1
        self._max_chars_per_token = max(len(tok) for tok in self._vocab)

        # Cache special tokens for faster access.
        self._special_token_ids = self._get_special_token_ids()
        self._special_token_ids_set = set(self._special_token_ids)
        self._special_tokens = self._get_special_tokens(self._special_token_ids)
        self._special_tokens_set = set(self._special_tokens)

    def _get_special_token_ids(self) -> list[int]:
        return [i for i in range(len(self._vocab)) if self.tokenizer.is_special(i)]

    def _get_special_tokens(self, all_special_ids: list[int]) -> list[str]:
        return [
            self.tokenizer.decode([i], special_token_policy=SpecialTokenPolicy.KEEP)
            for i in all_special_ids
        ]

    def num_special_tokens_to_add(self) -> int:
        return len(self.encode(""))

    # the following attributes are set to fit vLLM's design and are used
    # by the structured output backends.
    @property
    def all_special_tokens(self) -> list[str]:
        return self._special_tokens

    @property
    def all_special_ids(self) -> list[int]:
        return self._special_token_ids

    @property
    def bos_token_id(self) -> int:
        return self.tokenizer.bos_id

    @property
    def eos_token_id(self) -> int:
        return self.tokenizer.eos_id

    @property
    def pad_token_id(self) -> int:
        return self.tokenizer.pad_id

    @property
    def is_fast(self) -> bool:
        return True

    @property
    def vocab_size(self) -> int:
        return self.transformers_tokenizer.vocab_size

    @property
    def max_token_id(self) -> int:
        return self._max_token_id

    @property
    def max_chars_per_token(self) -> int:
        return self._max_chars_per_token

    @property
    def truncation_side(self) -> str:
        return self.transformers_tokenizer.truncation_side

    def _is_special_token_id(self, token_id: int) -> bool:
        return token_id in self._special_token_ids_set

    def __hash__(self) -> int:
        return hash(id(self))

    def __len__(self) -> int:
        return self.vocab_size

    def __call__(
        self,
        text: str | list[str],
        text_pair: str | None = None,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        return_special_tokens_mask: bool = False,
    ) -> "BatchEncoding":
        if text_pair is not None:
            raise ValueError(
                "`text_pair` is not supported by `MistralTokenizer.__call__`."
            )

        return self.transformers_tokenizer(
            text=text,
            text_pair=text_pair,
            add_special_tokens=add_special_tokens,
            truncation=truncation,
            max_length=max_length,
            return_special_tokens_mask=return_special_tokens_mask,
        )

    @property
    def vocab(self) -> list[str]:
        return self._vocab

    def get_vocab(self) -> dict[str, int]:
        return self._vocab_dict

    def get_added_vocab(self) -> dict[str, int]:
        # Mistral tokenizers have no added vocabulary
        return {}

    def encode(
        self,
        text: str,
        truncation: bool | None = None,
        max_length: int | None = None,
        add_special_tokens: bool = True,
    ) -> list[int]:
        # NOTE: transformers guards truncation with `if max_length and ...`, so
        # `max_length=0` returns the full sequence instead of an empty one. vLLM
        # treats `truncate_prompt_tokens=0` as an empty prompt, so keep slicing
        # here until that is fixed upstream.
        encoded = self.tokenizer.encode(text, bos=add_special_tokens, eos=False)

        if truncation is not False and max_length is not None:
            return encoded[:max_length]
        else:
            return encoded

    def apply_chat_template(
        self,
        messages: list["ChatCompletionMessageParam"],
        tools: list[dict[str, Any]] | None = None,
        **kwargs,
    ) -> list[int]:
        add_generation_prompt = kwargs.pop("add_generation_prompt", False)
        continue_final_message = kwargs.pop("continue_final_message", False)
        tokenize = kwargs.pop("tokenize", True)
        padding = kwargs.pop("padding", False)
        truncation = kwargs.pop("truncation", False)
        max_length = kwargs.pop("max_length", None)
        kwargs.pop("return_tensors", None)
        kwargs.pop("return_dict", None)
        enable_thinking = kwargs.pop("enable_thinking", None)
        for key in _TEMPLATE_ONLY_KWARGS:
            kwargs.pop(key, None)

        if enable_thinking is not None:
            model_settings_builder = getattr(
                self.tokenizer, "model_settings_builder", None
            )
            effort_builder = getattr(model_settings_builder, "reasoning_effort", None)
            effort = _resolve_enable_thinking(
                enable_thinking, kwargs.get("reasoning_effort"), effort_builder
            )
            if effort is not None:
                kwargs["reasoning_effort"] = effort

        unsupported = sorted(set(kwargs) - _MISTRAL_REQUEST_KWARGS)
        if unsupported:
            logger.warning(
                "Ignoring unsupported chat_template_kwargs for Mistral tokenizers: %s",
                ", ".join(unsupported),
            )
            for key in unsupported:
                kwargs.pop(key)

        _validate_apply_chat_template_args(
            messages, continue_final_message, add_generation_prompt
        )

        return self.transformers_tokenizer.apply_chat_template(
            conversation=_image_pil_parts_to_urls(messages),
            tools=tools,
            continue_final_message=continue_final_message,
            tokenize=tokenize,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors=None,
            return_dict=False,
            **kwargs,
        )

    def decode(
        self, ids: Sequence[int] | int, skip_special_tokens: bool = False
    ) -> str:
        return self.transformers_tokenizer.decode(
            ids, skip_special_tokens=skip_special_tokens
        )

    @cached_property
    def _sentencepiece_offset_decoder(self):
        assert isinstance(self.tokenizer, SentencePieceTokenizer)
        return SentencePieceProcessor(model_file=str(self.tokenizer.file_path))

    def decode_prompt_with_offsets(
        self, ids: list[int]
    ) -> tuple[str, list[int]] | None:
        """Return native decode spans; callers must verify the echoed text."""
        if self.is_spm:
            try:
                return decode_sentencepiece_with_offsets(
                    self._sentencepiece_offset_decoder, ids
                )
            except (OSError, RuntimeError):
                return None
        assert isinstance(self.tokenizer, Tekkenizer)
        return decode_utf8_with_offsets(
            [
                self.tokenizer.id_to_byte_piece(token_id, SpecialTokenPolicy.KEEP)
                for token_id in ids
            ]
        )

    def batch_decode(
        self, ids: list[list[int]] | list[int], skip_special_tokens: bool = False
    ) -> str:
        return self.transformers_tokenizer.batch_decode(
            ids, skip_special_tokens=skip_special_tokens
        )

    @overload
    def convert_tokens_to_ids(self, tokens: str) -> int: ...

    @overload
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]: ...

    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int]:
        return self.transformers_tokenizer.convert_tokens_to_ids(tokens)

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        to_decode_special_tokens = {
            SpecialTokens.tool_calls,
            SpecialTokens.args,
            SpecialTokens.begin_think,
            SpecialTokens.end_think,
        }
        if self.is_tekken:
            assert isinstance(self.tokenizer, Tekkenizer), type(self.tokenizer)
            tokens = [
                t
                for t in tokens
                if (t in to_decode_special_tokens or t not in self._special_tokens_set)
            ]

            # We filtered unwanted special tokens before so we can decode the rest.
            decoded = tekken_convert_tokens_to_string(self.tokenizer, tokens)
        else:
            # make sure certain special tokens like Tool calls are
            # not decoded
            assert isinstance(self.tokenizer, SentencePieceTokenizer), type(
                self.tokenizer
            )

            regular_tokens: list[str] = []
            decoded_list: list[str] = []
            decoded = ""

            for token in tokens:
                if token in to_decode_special_tokens:
                    if regular_tokens:
                        decoded_list.append(
                            self.tokenizer.decode(
                                regular_tokens, SpecialTokenPolicy.IGNORE
                            )
                        )
                        regular_tokens = []
                    decoded_list.append(token)
                else:
                    regular_tokens.append(token)

            if regular_tokens:
                decoded_list.append(
                    self.tokenizer.decode(regular_tokens, SpecialTokenPolicy.IGNORE)
                )
            decoded = "".join(decoded_list)

        return decoded

    def convert_ids_to_tokens(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        if skip_special_tokens:
            non_skip_special_tokens_ids = {
                self.tokenizer.get_special_token(SpecialTokens.tool_calls),
            }
            # [ARGS] only exists in v11+ tool-call tokenizers; older tokenizers
            # raise (Tekken) or return unk (SPM) for it.
            if self.tokenizer.is_special(SpecialTokens.args):
                non_skip_special_tokens_ids.add(
                    self.tokenizer.get_special_token(SpecialTokens.args)
                )
            # [THINK]/[/THINK] only exist in v13+ reasoning tokenizers; use the
            # same is_special gate as [ARGS] above so newer versions are covered
            # without an isinstance check on the instruct tokenizer.
            for think_token in (SpecialTokens.begin_think, SpecialTokens.end_think):
                if self.tokenizer.is_special(think_token):
                    non_skip_special_tokens_ids.add(
                        self.tokenizer.get_special_token(think_token)
                    )

            ids_kept = [
                i
                for i in ids
                if i in non_skip_special_tokens_ids or not self._is_special_token_id(i)
            ]
        else:
            ids_kept = list(ids)

        # We filtered unwanted special tokens so we can decode the rest.
        tokens = [self.tokenizer.id_to_piece(token_id) for token_id in ids_kept]

        if any("�" in t for t in tokens) and self.is_tekken:
            # if a decoded token contains the replacement character, then the
            # token has an incomplete UTF-8 character so we must use bytes
            # See: https://github.com/vllm-project/vllm/pull/8640
            #      https://github.com/vllm-project/vllm/pull/9625
            # if underlying tokenizer is sentencepiece, we just add "�".
            # We filtered unwanted special tokens so we can decode the rest.
            tokens = [
                self.tokenizer.id_to_byte_piece(token_id, SpecialTokenPolicy.KEEP)
                if token_id not in self._special_token_ids_set
                else self.tokenizer.decode([token_id], SpecialTokenPolicy.KEEP)
                for token_id in ids_kept
            ]

        return tokens

    @property
    def supports_grammar(self) -> bool:
        return GrammarFactory.is_supported(self.mistral)

    @cached_property
    def grammar_factory(self) -> GrammarFactory:
        if not self.supports_grammar:
            raise AttributeError(
                "This tokenizer does not support `grammar_factory`. "
                "This is only supported for tekken tokenizers with "
                "version >= 11."
            )
        # Cache grammar factory to avoid creating a llguidance tokenizer at every usage.
        return GrammarFactory(self.mistral)

    @cached_property
    def llg_tokenizer(self) -> "llguidance.LLTokenizer":
        if not self.is_tekken:
            raise ValueError("`llg_tokenizer` is only supported for Tekkenizers.")
        return from_mistral_tokenizer(self.mistral)
