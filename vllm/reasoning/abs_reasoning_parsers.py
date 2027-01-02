# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
from abc import abstractmethod
from collections.abc import Callable, Iterable, Sequence
from functools import cached_property
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.utils.collection_utils import is_list_of
from vllm.utils.import_utils import import_plugin

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.entrypoints.generate.base.protocol import DeltaMessage
    from vllm.entrypoints.mcp.tool_server import ToolServer
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.parser.engine.parser_engine import ReasoningEnd
    from vllm.tokenizers import TokenizerLike

logger = init_logger(__name__)


class ReasoningParser:
    """Abstract reasoning parser class that should not be used directly.
    Provided and methods should be used in derived classes.

    It is used to extract reasoning content from the model output.
    """

    engine_based_streaming: bool = False

    def __init__(self, tokenizer: "TokenizerLike", *args, **kwargs):
        self.model_tokenizer = tokenizer
        # Optional vLLM ModelConfig from the server. Use get (not pop) so composite
        # parsers can forward **kwargs to nested parsers.
        self._model_config: ModelConfig | None = kwargs.get("model_config")

    @cached_property
    def vocab(self) -> dict[str, int]:
        # NOTE: Only TokenizersBackend is guaranteed to have .vocab
        # whereas all tokenizers have .get_vocab()
        return self.model_tokenizer.get_vocab()

    @property
    def reasoning_start_str(self) -> str | None:
        """Set `reasoning_start_str` to the strings that delimit
        the reasoning block (e.g. `""<seed:think>""` and `"<think>"`).
        """
        return None

    @property
    def reasoning_end_str(self) -> str | None:
        """Set `reasoning_end_str` to the strings that delimit
        the reasoning block (e.g. `""</seed:think>""` and `"</think>"`).
        """
        return None

    @property
    def reasoning_end_token_ids(self) -> frozenset[int]:
        """Every token id that alone ends reasoning.

        Empty if reasoning can also end in a way that is not a single token.
        """
        return frozenset()

    @property
    def implicit_reasoning_end_token_ids(self) -> frozenset[int]:
        """Reasoning-end tokens that are also content, e.g. a tool-call start."""
        return frozenset()

    def find_reasoning_end(self, token_ids: Sequence[int]) -> "ReasoningEnd | None":
        """Find the first reasoning end in `token_ids`.

        Returns its offset and whether its token is content, or
        `ReasoningEnd(len(token_ids), False)` if there is none. Returns `None`
        if the parser cannot locate reasoning ends by token id.
        """
        return None

    def has_engine_confirmed_reasoning_end(self) -> bool:
        """Whether the engine has confirmed the reasoning end transition.

        Engine-based parsers may defer terminal processing when the
        detokenizer holds back text.  This method returns the engine's
        *processed* state, not a raw token-ID check.

        Only called for parsers with `engine_based_streaming = True`.
        """
        return False

    @abstractmethod
    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        """Check if the reasoning content ends in the input_ids.

        It is used in structured engines like `xgrammar` to check if the
        reasoning content ends in the model output.

        Args:
            input_ids: The input_ids of the model output.

        Returns:
            True if the reasoning content ends in the input_ids.

        """

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        """Check if the reasoning content ends in the input_ids on a
        decode step.

        It is used in structured engines like `xgrammar` to check if the
        reasoning content ends in the model output during a decode step.
        `input_ids` the entire model output and `delta_ids` are the last few
        computed tokens of the model output (like during a decode step).

        Args:
            input_ids: The entire model output.
            delta_ids: The last few computed tokens of the model output at the
                current decode step.

        Returns:
            True if the reasoning content ends in the `delta_ids` on a
            decode step.

        """
        return self.is_reasoning_end(input_ids)

    def is_structured_output_start(self, input_ids: Sequence[int]) -> bool:
        """Check whether structured-output grammar constraints should be active.

        Defaults to ``is_reasoning_end``. Parsers where ``is_reasoning_end``
        only fires for tool-call handoffs can override this so structured-output
        constraints also activate when user-facing content begins.
        """
        return self.is_reasoning_end(input_ids)

    def is_structured_output_start_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        """Streaming counterpart to :meth:`is_structured_output_start`.

        Defaults to ``is_reasoning_end_streaming`` so subclasses that only
        override ``is_reasoning_end_streaming`` preserve their behavior.
        """
        return self.is_reasoning_end_streaming(input_ids, delta_ids)

    @abstractmethod
    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        """Extract content token ids from the input_ids.

        Args:
            input_ids: The input_ids of the model output.

        Returns:
            The extracted content from the input_ids.

        """

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        """Count the number of reasoning tokens in a sequence.

        Text-based reasoning models typically wrap their chain-of-thought
        between special start/end tokens (e.g., `<think> ... </think>`).
        Implementations that support reasoning token counting should override
        this method. The default implementation returns `0` so existing
        parsers remain unchanged unless they explicitly opt in.

        Args:
            token_ids: Sequence of generated token ids (excluding prompt).

        Returns:
            int: Number of tokens that belong to reasoning content.

        """
        # By default, assume the parser cannot detect reasoning spans.
        return 0

    @abstractmethod
    def extract_reasoning(
        self,
        model_output: str,
        request: "ChatCompletionRequest | ResponsesRequest",
    ) -> tuple[str | None, str | None]:
        """Extract reasoning content from a complete model-generated string.

        Used for non-streaming responses where we have the entire model response
        available before sending to the client.

        Args:
            model_output: The model-generated string to extract reasoning content from.
            request: The request object that was used to generate the model_output.

        Returns:
            A tuple containing the reasoning content and the content.

        """

    @abstractmethod
    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> "DeltaMessage | None":
        """Instance method that should be implemented for extracting reasoning
        from an incomplete response; for use when handling reasoning calls and
        streaming. Has to be an instance method because  it requires state -
        the current tokens/diffs, but also the information about what has
        previously been parsed and extracted (see constructor)
        """

    def adjust_request(
        self, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> "ChatCompletionRequest | ResponsesRequest":
        """Adjust request parameters; override in subclasses as needed."""
        return request

    def set_prompt_token_ids(self, prompt_token_ids: Sequence[int]) -> None:
        """Provide the rendered prompt before the output is parsed.

        Parsers that can tell whether the prompt already closes reasoning
        (e.g. continue_final_message) use it to classify the output.
        Default is a no-op; override in subclasses as needed.
        """
        return

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        """Hook called once at the start of streaming with the prompt tokens.

        Gives parsers a chance to adjust their initial parsing state based on
        the prompt — for example, when the chat template leaves the prompt
        inside an open reasoning channel and the engine's default initial
        state would otherwise misclassify the first generated tokens.

        Default is a no-op; override in subclasses as needed.
        """
        return

    def prepare_structured_tag(
        self,
        original_tag: str | None,
        tool_server: "ToolServer | None",
    ) -> str | None:
        """Instance method that is implemented for preparing the structured tag"""
        return original_tag


class ReasoningParserManager:
    """Central registry for ReasoningParser implementations.

    Supports two registration modes:
      - Eager registration via `register_module`
      - Lazy registration via `register_lazy_module`

    Each reasoning parser must inherit from `ReasoningParser`.
    """

    reasoning_parsers: dict[str, type[ReasoningParser]] = {}
    lazy_parsers: dict[str, tuple[str, str]] = {}  # name -> (module_path, class_name)

    @classmethod
    def get_reasoning_parser(cls, name: str) -> type[ReasoningParser]:
        """Retrieve a registered or lazily registered ReasoningParser class.

        If the parser is lazily registered, it will be imported and cached
        on first access.

        Raises:
            KeyError: if no parser is found under the given name.

        """
        if name in cls.reasoning_parsers:
            return cls.reasoning_parsers[name]

        if name in cls.lazy_parsers:
            return cls._load_lazy_parser(name)

        registered = ", ".join(cls.list_registered())
        raise KeyError(
            f"Reasoning parser '{name}' not found. Available parsers: {registered}"
        )

    @classmethod
    def list_registered(cls) -> list[str]:
        """Return names of all eagerly and lazily registered reasoning parsers."""
        return sorted(set(cls.reasoning_parsers.keys()) | set(cls.lazy_parsers.keys()))

    @classmethod
    def _load_lazy_parser(cls, name: str) -> type[ReasoningParser]:
        """Import and register a lazily loaded reasoning parser."""
        module_path, class_name = cls.lazy_parsers[name]
        try:
            mod = importlib.import_module(module_path)
            parser_cls = getattr(mod, class_name)
            if not issubclass(parser_cls, ReasoningParser):
                raise TypeError(
                    f"{class_name} in {module_path} is not a ReasoningParser subclass."
                )

            cls.reasoning_parsers[name] = parser_cls  # cache
            return parser_cls
        except Exception as e:
            logger.exception(
                "Failed to import lazy reasoning parser '%s' from %s: %s",
                name,
                module_path,
                e,
            )
            raise

    @classmethod
    def _register_module(
        cls,
        module: type[ReasoningParser],
        module_name: str | list[str] | None = None,
        force: bool = True,
    ) -> None:
        """Register a ReasoningParser class immediately."""
        if not issubclass(module, ReasoningParser):
            raise TypeError(
                f"module must be subclass of ReasoningParser, but got {type(module)}"
            )

        if module_name is None:
            module_names = [module.__name__]
        elif isinstance(module_name, str):
            module_names = [module_name]
        elif is_list_of(module_name, str):
            module_names = module_name
        else:
            raise TypeError("module_name must be str, list[str], or None.")

        for name in module_names:
            if not force and name in cls.reasoning_parsers:
                existed = cls.reasoning_parsers[name]
                raise KeyError(f"{name} is already registered at {existed.__module__}")
            cls.reasoning_parsers[name] = module

    @classmethod
    def register_lazy_module(cls, name: str, module_path: str, class_name: str) -> None:
        """Register a lazy module mapping for delayed import.

        Example:
            ReasoningParserManager.register_lazy_module(
                name="qwen3",
                module_path="vllm.reasoning.qwen3_engine_reasoning_parser",
                class_name="Qwen3ParserReasoningAdapter",
            )

        """
        cls.lazy_parsers[name] = (module_path, class_name)

    @classmethod
    def register_module(
        cls,
        name: str | list[str] | None = None,
        force: bool = True,
        module: type[ReasoningParser] | None = None,
    ) -> (
        type[ReasoningParser] | Callable[[type[ReasoningParser]], type[ReasoningParser]]
    ):
        """Register module with the given name or name list. it can be used as a
        decoder(with module as None) or normal function(with module as not
        None).
        """
        if not isinstance(force, bool):
            raise TypeError(f"force must be a boolean, but got {type(force)}")

        # Immediate registration (explicit call)
        if module is not None:
            cls._register_module(module=module, module_name=name, force=force)
            return module

        # Decorator usage
        def _decorator(obj: type[ReasoningParser]) -> type[ReasoningParser]:
            module_path = obj.__module__
            class_name = obj.__name__

            if isinstance(name, str):
                names = [name]
            elif is_list_of(name, str):
                names = name
            else:
                names = [class_name]

            for n in names:
                cls.lazy_parsers[n] = (module_path, class_name)

            return obj

        return _decorator

    @classmethod
    def import_reasoning_parser(cls, plugin_path: str) -> None:
        """Import a user-defined reasoning parser."""
        import_plugin(plugin_path)
