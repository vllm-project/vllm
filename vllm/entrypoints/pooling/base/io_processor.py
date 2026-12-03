# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import replace
from typing import Any, cast

from vllm import PoolingParams, PoolingRequestOutput
from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.renderers import BaseRenderer, ChatParams, TokenizeParams
from vllm.renderers.chat_utils import ChatTemplateConfig
from vllm.renderers.chat_utils.item_tracker import (
    MediaRequestBudgets,
    use_media_request_budgets,
)
from vllm.renderers.hf import (
    HfRenderer,
    resolve_chat_template,
    safe_apply_chat_template,
)
from vllm.renderers.inputs.preprocess import (
    DictPrompt,
    EncoderDecoderDictPrompt,
    parse_model_prompt,
    prompt_to_seq,
)
from vllm.transformers_utils.config import (
    get_sentence_transformers_chat_template_kwargs,
)
from vllm.utils.async_utils import make_async

from ..types import (
    AnyOfflineInputsContext,
    AnyRenderParam,
    EncodeChatRenderParams,
    EncodeCMPLRenderParams,
    OfflineEncodeInputsContext,
    OfflineOutputsContext,
    PoolingChatLikeRequest,
    PoolingCompletionLikeRequest,
    PoolingEngineInput,
    PoolingServeContext,
    RequestFactory,
    RequestGenerator,
    ScoringRenderParams,
)

logger = init_logger(__name__)


class PoolingIOProcessor:
    """Processor for handling preprocessing & postprocessing ops for pooling requests.

    This class manages both online (serving) and offline (batch) processing of pooling
    requests, handling chat and completion formats.
    """

    name: str

    st_chat_template_kwargs: dict[str, Any] | None = None
    """Chat template kwargs saved in the Sentence Transformers config of an
    embedding model with message inputs, or `None` for other models."""

    st_add_special_tokens: bool = False
    """Whether chat requests that use the model's chat template add the
    tokenizer's special tokens by default, as Sentence Transformers does."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        renderer: BaseRenderer,
        chat_template_config: ChatTemplateConfig | None,
    ):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.renderer = renderer
        self._chat_template_config_override = chat_template_config
        self.st_chat_template_kwargs = self._load_st_chat_template_kwargs()
        self.st_add_special_tokens = self._probe_st_add_special_tokens()

        # Shared thread pool executor for preprocessing
        self._executor: Executor = self.renderer._executor
        self.render_async = make_async(
            self._render_with_media_budgets, executor=self._executor
        )

    #######################################
    # online APIs

    def create_pooling_params(self, request):
        return request.to_pooling_params()

    def get_request_factory_online(
        self, ctx: PoolingServeContext
    ) -> Sequence[AnyRenderParam]:
        request = ctx.request
        requests: Sequence[AnyRenderParam]

        if isinstance(request, PoolingChatLikeRequest):
            chat_params = self._resolve_chat_params(request.build_chat_params())
            num_requests = 1
            chat_tok_params = request.build_tok_params(
                self.model_config, self._default_chat_tok_params(chat_params)
            )

            params_seq = self._params_to_seq(ctx.pooling_params, num_requests)
            seq_lora_requests = self._lora_request_to_seq(
                ctx.lora_request, num_requests
            )
            seq_priority = self._priority_to_seq(ctx.priorities, num_requests)

            requests = [
                EncodeChatRenderParams(
                    conversations=request.messages,
                    chat_params=chat_params,
                    tok_params=chat_tok_params,
                    prompt_extras=ctx.prompt_extras,
                    params=params_seq[i],
                    lora_requests=seq_lora_requests[i],
                    priorities=seq_priority[i],
                )
                for i in range(num_requests)
            ]

            return requests

        elif isinstance(request, PoolingCompletionLikeRequest):
            model_config = self.model_config
            prompts_seq = prompt_to_seq(request.input)
            num_requests = len(prompts_seq)

            parsed_prompts = [
                (
                    prompt
                    if isinstance(prompt, bytes)
                    else parse_model_prompt(model_config, prompt)
                )
                for prompt in prompts_seq
            ]
            cmpl_tok_params = request.build_tok_params(
                self.model_config, self.renderer.default_cmpl_tok_params
            )

            params_seq = self._params_to_seq(ctx.pooling_params, num_requests)
            seq_lora_requests = self._lora_request_to_seq(
                ctx.lora_request, num_requests
            )
            seq_priority = self._priority_to_seq(ctx.priorities, num_requests)

            requests = [
                EncodeCMPLRenderParams(
                    prompts=parsed_prompts[i],
                    tok_params=cmpl_tok_params,
                    prompt_extras=ctx.prompt_extras,
                    params=params_seq[i],
                    lora_requests=seq_lora_requests[i],
                    priorities=seq_priority[i],
                )
                for i in range(num_requests)
            ]

            return requests
        else:
            raise ValueError(f"Invalid {self.name} request type")

    def post_process_online(
        self,
        ctx: PoolingServeContext,
    ):
        pass

    #######################################
    # offline APIs

    def get_request_factory_offline(
        self, ctx: AnyOfflineInputsContext
    ) -> tuple[RequestFactory, int]:
        assert isinstance(ctx, OfflineEncodeInputsContext)

        prompts_seq = prompt_to_seq(ctx.prompts)
        num_requests = len(prompts_seq)
        pooling_task = ctx.pooling_task

        parsed_prompts = [
            (
                prompt
                if isinstance(prompt, bytes)
                else parse_model_prompt(self.model_config, prompt)
            )
            for prompt in prompts_seq
        ]

        cmpl_tok_params = ctx.build_tok_params(self.renderer.default_cmpl_tok_params)

        pooling_params: PoolingParams | Sequence[PoolingParams]
        if ctx.pooling_params is None:
            pooling_params = PoolingParams()
        else:
            pooling_params = ctx.pooling_params

        if isinstance(pooling_params, Sequence):
            logger.warning(
                "Received a Sequence of PoolingParams; skipping prompt_extras"
                "construction because per-item pooling params are not supported here."
            )
            target_params = None
        else:
            target_params = pooling_params
        prompt_extras = ctx.build_prompt_extras(target_params)

        # Clone to avoid modifying the caller's pooling parameters.
        params_seq = [
            param.clone() for param in self._params_to_seq(pooling_params, num_requests)
        ]

        for param in params_seq:
            if param.task is None:
                param.task = pooling_task
            elif pooling_task == "plugin":
                # `plugin` task uses io_processor.parse_data to verify inputs.
                # We actually allow plugin to overwrite pooling_task.
                pass
            elif param.task != pooling_task:
                msg = f"You cannot overwrite {param.task=!r} with {pooling_task=!r}!"
                raise VLLMValidationError(msg)

        seq_lora_requests = self._lora_request_to_seq(ctx.lora_request, num_requests)
        seq_priority = self._priority_to_seq(ctx.priorities, num_requests)

        def request_factory() -> RequestGenerator:
            for i in range(num_requests):
                yield EncodeCMPLRenderParams(
                    prompts=parsed_prompts[i],
                    tok_params=cmpl_tok_params,
                    prompt_extras=prompt_extras,
                    params=params_seq[i],
                    lora_requests=seq_lora_requests[i],
                    priorities=seq_priority[i],
                )

        return request_factory, num_requests

    def post_process_offline(
        self,
        ctx: OfflineOutputsContext,
    ) -> list[PoolingRequestOutput]:
        return ctx.outputs

    #######################################
    # helpers

    def render(
        self,
        render_params: EncodeCMPLRenderParams
        | EncodeChatRenderParams
        | ScoringRenderParams,
    ) -> PoolingEngineInput:
        if "conversations" in render_params:
            render_params = cast(EncodeChatRenderParams, render_params)
            (_,), engine_input = self.renderer.render_chat(
                conversations=[render_params["conversations"]],
                chat_params=render_params["chat_params"],
                tok_params=render_params["tok_params"],
                prompt_extras=render_params["prompt_extras"],
            )
        elif "prompts" in render_params:
            render_params = cast(EncodeCMPLRenderParams, render_params)
            prompt = render_params["prompts"]
            if isinstance(prompt, dict):
                prompts = [self._copy_prompt_for_render(prompt)]
            else:
                prompts = [prompt]
            engine_input = self.renderer.render_cmpl(
                prompts=prompts,
                tok_params=render_params["tok_params"],
                prompt_extras=render_params["prompt_extras"],
            )
        else:
            raise ValueError(
                f"Unsupported render_params type {render_params.__class__.__name__}"
            )

        return PoolingEngineInput(
            prompts=engine_input[0],
            params=render_params["params"],
            lora_requests=render_params["lora_requests"],
            priorities=render_params["priorities"],
        )

    def _render_with_media_budgets(
        self, render_params: AnyRenderParam, budgets: MediaRequestBudgets
    ) -> PoolingEngineInput:
        # Executor threads need the request scope installed explicitly.
        with use_media_request_budgets(budgets):
            return self.render(render_params)

    @property
    def chat_template_config(self) -> ChatTemplateConfig:
        return (
            self._chat_template_config_override
            or self.renderer.chat_template_config
            or ChatTemplateConfig()
        )

    @property
    def has_chat_template(self) -> bool:
        config = self.chat_template_config
        return (
            resolve_chat_template(
                self.renderer.tokenizer,
                chat_template=config.chat_template,
                tools=None,
                model_config=self.model_config,
            )
            is not None
        )

    def _resolve_chat_params(self, chat_params: ChatParams) -> ChatParams:
        renderer = self.renderer
        config = self.chat_template_config
        renderer.validate_chat_template(
            chat_params.chat_template,
            chat_params.chat_template_kwargs,
            template_config=config,
        )
        renderer.validate_request_chat_template_kwargs(chat_params.chat_template_kwargs)
        chat_params = renderer.resolve_chat_params(
            chat_params,
            template_config=config,
            template_kwargs={"tokenize": renderer.is_mistral_tokenizer},
        )
        defaults: dict[str, Any] = {
            "add_generation_prompt": False,
            "continue_final_message": False,
        }
        if self.st_chat_template_kwargs and _uses_model_chat_template(chat_params):
            # The Sentence Transformers settings of the model's own chat
            # template give way to the request and server settings.
            defaults |= self.st_chat_template_kwargs
            if chat_params.chat_template_kwargs.get("continue_final_message"):
                # Only one of the two flags can be on.
                defaults["add_generation_prompt"] = False
        return chat_params.with_defaults(defaults)

    def _default_chat_tok_params(self, chat_params: ChatParams) -> TokenizeParams:
        # Chat templates usually add the special tokens themselves.
        return replace(
            self.renderer.default_chat_tok_params,
            add_special_tokens=(
                self.st_add_special_tokens and _uses_model_chat_template(chat_params)
            ),
        )

    def _load_st_chat_template_kwargs(self) -> dict[str, Any] | None:
        if self.chat_template_config.chat_template is not None:
            # The settings belong to the model's own chat template.
            return None
        kwargs = get_sentence_transformers_chat_template_kwargs(
            self.model_config.model,
            self.model_config.revision,
            model_type="SentenceTransformer",
        )
        if kwargs is None or kwargs.get("chat_template", "default") != "default":
            return None
        kwargs = {k: v for k, v in kwargs.items() if k != "chat_template"}
        if kwargs:
            logger.info_once(
                "Chat requests that use the model's chat template follow the "
                "Sentence Transformers config: chat_template_kwargs=%s",
                str(kwargs),
            )
        return kwargs

    def _probe_st_add_special_tokens(self) -> bool:
        """Sentence Transformers tokenizes the message inputs of a multimodal
        model with its processor, which keeps its default for the tokenizer's
        special tokens unless the rendered prompt already starts with BOS."""
        renderer = self.renderer
        if (
            self.st_chat_template_kwargs is None
            or not self.model_config.is_multimodal_model
            or not isinstance(renderer, HfRenderer)
            or (tokenizer := renderer.tokenizer) is None
            or not renderer.default_chat_tok_params.add_special_tokens
        ):
            return False
        prompt = safe_apply_chat_template(
            self.model_config,
            tokenizer,
            [{"role": "user", "content": [{"type": "text", "text": "x"}]}],
            tokenize=False,
            **self.st_chat_template_kwargs,
        )
        bos_token = tokenizer.bos_token
        return bos_token is None or not prompt.startswith(bos_token)

    @staticmethod
    def _copy_prompt_for_render(prompt: DictPrompt) -> DictPrompt:
        # Copy top-level and nested dicts to avoid mutating caller arguments.
        if "encoder_prompt" in prompt:
            enc_dec_prompt = cast(EncoderDecoderDictPrompt, prompt)
            copied = dict(enc_dec_prompt)
            copied["encoder_prompt"] = dict(enc_dec_prompt["encoder_prompt"])
            decoder_prompt = enc_dec_prompt["decoder_prompt"]
            if decoder_prompt is not None:
                copied["decoder_prompt"] = dict(decoder_prompt)
            return copied  # type: ignore[return-value]

        return dict(prompt)  # type: ignore[return-value]

    def _params_to_seq(
        self,
        params: PoolingParams | Sequence[PoolingParams],
        num_requests: int,
    ) -> Sequence[PoolingParams]:
        if isinstance(params, Sequence):
            if len(params) != num_requests:
                raise VLLMValidationError(
                    f"The lengths of prompts ({num_requests}) "
                    f"and params ({len(params)}) must be the same."
                )

            return params

        return [params] * num_requests

    def _lora_request_to_seq(
        self,
        lora_request: LoRARequest | None | Sequence[LoRARequest | None],
        num_requests: int,
    ) -> Sequence[LoRARequest | None]:
        if isinstance(lora_request, Sequence):
            if len(lora_request) != num_requests:
                raise VLLMValidationError(
                    f"The lengths of prompts ({num_requests}) "
                    f"and lora_request ({len(lora_request)}) must be the same."
                )

            return lora_request

        return [lora_request] * num_requests

    def _priority_to_seq(
        self,
        priority: int | Sequence[int] | None,
        num_requests: int,
    ) -> Sequence[int]:
        if priority is not None:
            if isinstance(priority, int):
                return [priority] * num_requests

            if len(priority) != num_requests:
                raise ValueError(
                    f"The lengths of prompts ({num_requests}) "
                    f"and priority ({len(priority)}) must be the same."
                )

            return priority

        return [0] * num_requests


def _uses_model_chat_template(chat_params: ChatParams) -> bool:
    return (
        chat_params.chat_template is None
        and chat_params.chat_template_kwargs.get("chat_template") is None
    )
