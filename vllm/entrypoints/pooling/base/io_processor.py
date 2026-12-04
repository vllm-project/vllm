# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence
from concurrent.futures import Executor
from typing import Any, Final, cast

from vllm import (
    PoolingParams,
    PoolingRequestOutput,
)
from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.renderers import BaseRenderer, merge_kwargs
from vllm.renderers.chat_utils import ChatTemplateConfig
from vllm.renderers.chat_utils.chat_template import has_request_chat_template
from vllm.renderers.chat_utils.item_tracker import (
    MediaRequestBudgets,
    use_media_request_budgets,
)
from vllm.renderers.inputs import EncoderDecoderDictPrompt
from vllm.renderers.inputs.preprocess import (
    DictPrompt,
    parse_model_prompt,
    prompt_to_seq,
)
from vllm.utils.async_utils import make_async
from vllm.utils.mistral import is_mistral_tokenizer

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
    input_to_seq,
    is_conversations,
)

logger = init_logger(__name__)


class PoolingIOProcessor:
    """Processor for handling preprocessing & postprocessing ops for pooling requests.

    This class manages both online (serving) and offline (batch) processing of pooling
    requests, handling chat and completion formats.
    """

    name: str

    def __init__(
        self,
        vllm_config: VllmConfig,
        renderer: BaseRenderer,
        chat_template_config: ChatTemplateConfig,
    ):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.renderer = renderer

        self.chat_template = chat_template_config.chat_template
        self.chat_template_content_format: Final = (
            chat_template_config.chat_template_content_format
        )
        self.trust_request_chat_template = (
            chat_template_config.trust_request_chat_template
        )

        self.template_kwargs = chat_template_config.default_chat_template_kwargs
        self.tool_dicts = None

        # Shared thread pool executor for preprocessing
        self._executor: Executor = self.renderer._executor
        self.render_async = make_async(
            self._render_with_media_budgets, executor=self._executor
        )

    def _render_with_media_budgets(
        self, render_params: AnyRenderParam, budgets: MediaRequestBudgets
    ) -> PoolingEngineInput:
        # Executor threads need the request scope installed explicitly.
        with use_media_request_budgets(budgets):
            return self.render(render_params)

    #######################################
    # online APIs

    def create_pooling_params(self, request):
        return request.to_pooling_params()

    def get_request_factory_online(
        self, ctx: PoolingServeContext
    ) -> Sequence[AnyRenderParam]:
        request = ctx.request
        renderer = self.renderer
        requests: Sequence[AnyRenderParam]

        if isinstance(request, PoolingChatLikeRequest):
            self._validate_chat_template(
                request_chat_template=request.chat_template,
                chat_template_kwargs=request.chat_template_kwargs,
                trust_request_chat_template=self.trust_request_chat_template,
            )

            num_requests = 1
            default_template_kwargs = merge_kwargs(
                self.template_kwargs,
                dict(
                    tools=self.tool_dicts,
                    tokenize=is_mistral_tokenizer(renderer.tokenizer),
                ),
            )

            chat_tok_params = request.build_tok_params(
                self.model_config, self.renderer.default_chat_tok_params
            )
            chat_params = request.build_chat_params(
                self.chat_template, self.chat_template_content_format
            ).with_defaults(default_template_kwargs)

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

        prompts_seq = input_to_seq(ctx.prompts)
        num_requests = len(prompts_seq)
        pooling_task = ctx.pooling_task

        parsed_prompts = [
            (
                prompt
                if isinstance(prompt, bytes) or is_conversations(prompt)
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
            if any(not is_conversations(prompt) for prompt in parsed_prompts):
                logger.warning(
                    "Per-item prompt extras are only supported for chat inputs."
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

        chat_options = {
            i: (
                ctx.build_chat_params(
                    params,
                    self.chat_template,
                    self.template_kwargs,
                    tokenize=(
                        is_mistral_tokenizer(self.renderer.tokenizer)
                        or self.model_config.enable_prompt_embeds
                    ),
                ),
                ctx.build_prompt_extras(params)
                if isinstance(pooling_params, Sequence)
                else prompt_extras,
            )
            for i, (prompt, params) in enumerate(
                zip(parsed_prompts, params_seq, strict=True)
            )
            if is_conversations(prompt)
        }
        chat_tok_params = (
            ctx.build_tok_params(
                self.renderer.default_chat_tok_params.with_kwargs(
                    add_special_tokens=False
                )
            )
            if chat_options
            else None
        )

        def request_factory() -> RequestGenerator:
            for i, prompt in enumerate(parsed_prompts):
                if is_conversations(prompt):
                    assert chat_tok_params is not None
                    chat_params, chat_prompt_extras = chat_options[i]
                    yield EncodeChatRenderParams(
                        conversations=list(prompt),
                        chat_params=chat_params,
                        tok_params=chat_tok_params,
                        prompt_extras=chat_prompt_extras,
                        params=params_seq[i],
                        lora_requests=seq_lora_requests[i],
                        priorities=seq_priority[i],
                    )
                    continue
                yield EncodeCMPLRenderParams(
                    prompts=prompt,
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

    def _validate_chat_template(
        self,
        request_chat_template: str | None,
        chat_template_kwargs: dict[str, Any] | None,
        trust_request_chat_template: bool,
    ):
        if has_request_chat_template(request_chat_template, chat_template_kwargs):
            if not trust_request_chat_template:
                raise VLLMValidationError(
                    "Chat template is passed with request, but "
                    "--trust-request-chat-template is not set. "
                    "Refused request with untrusted chat template."
                )
            self.renderer.validate_request_chat_template()
        self.renderer.validate_request_chat_template_kwargs(chat_template_kwargs)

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
