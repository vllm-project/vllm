# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from collections.abc import Callable, Sequence
from functools import cached_property
from typing import Any, TypeAlias, cast

import torch.nn.functional as F

from vllm import PoolingParams, PoolingRequestOutput, TokensPrompt
from vllm.exceptions import ChatTemplateResolutionError, VLLMValidationError
from vllm.logger import init_logger
from vllm.multimodal.media.connector import merge_media_io_kwargs
from vllm.renderers import RawChatParams, TokenizeParams, merge_kwargs
from vllm.renderers.chat_utils import (
    ChatTemplateContentFormat,
    ChatTemplateContentFormatOption,
    ConversationMessage,
)
from vllm.renderers.hf import (
    resolve_chat_template,
    resolve_chat_template_content_format,
    safe_apply_chat_template,
)
from vllm.renderers.inputs.preprocess import (
    extract_target_prompt,
    parse_model_prompt,
    prompt_to_seq,
)
from vllm.tasks import PoolingTask
from vllm.transformers_utils.config import (
    get_sentence_transformers_chat_template_kwargs,
)

from ..base.io_processor import PoolingIOProcessor
from ..pooling.protocol import PoolingCompletionRequest
from ..types import (
    AnyOfflineInputsContext,
    AnyPoolingRequest,
    AnyRenderParam,
    EncodeChatRenderParams,
    EncodeCMPLRenderParams,
    OfflineEncodeInputsContext,
    OfflineOutputsContext,
    OfflineScoringInputsContext,
    PoolingEngineInput,
    PoolingServeContext,
    RequestFactory,
    RequestGenerator,
    ScoringRenderParams,
)
from ..utils import reserve_tokens
from .protocol import RerankRequest, ScoreRequest, ScoringRequest
from .types import ScoreData, ScoreInput, ScoringData
from .utils import (
    compress_token_type_ids,
    compute_maxsim_score,
    get_num_special_tokens_for_pair,
    parse_score_messages,
    score_data_to_prompts,
    truncate_score_content,
    truncate_text_to_tokens,
    validate_score_input,
)

logger = init_logger(__name__)

ScoringServeContext: TypeAlias = PoolingServeContext[ScoringRequest]


def _apply_post_tokenization_to_token_type_ids(
    tokenizer: Any,
    tok_params: TokenizeParams,
    token_type_ids: list[int],
) -> list[int]:
    # Must stay in the same order as `TokenizeParams._validate_tokens`, which
    # truncates before padding. These ids are parallel to the prompt tokens
    # and locate the query/document boundary for the cross-encoder; applying
    # the two steps in a different order silently misplaces that boundary.
    max_length = tok_params.truncate_prompt_tokens
    if max_length is not None and max_length < 0:
        max_length = tok_params.max_input_tokens

    if max_length is not None and max_length < len(token_type_ids):
        if max_length == 0:
            token_type_ids = token_type_ids[:0]
        else:
            side = tok_params.truncation_side or (
                tokenizer.truncation_side if tokenizer is not None else None
            )
            token_type_ids = (
                token_type_ids[-max_length:]
                if side == "left"
                else token_type_ids[:max_length]
            )

    pad_length = tok_params.pad_prompt_tokens
    if pad_length is not None and pad_length < 0:
        pad_length = tok_params.max_input_tokens

    if pad_length is not None and pad_length > len(token_type_ids):
        pad_token_type_id = getattr(tokenizer, "pad_token_type_id", 0) or 0
        token_type_ids = token_type_ids + [pad_token_type_id] * (
            pad_length - len(token_type_ids)
        )

    return token_type_ids


class ScoringIOProcessor(PoolingIOProcessor):
    name: str
    pooling_task: PoolingTask

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.tokenizer = self.renderer.get_tokenizer()
        self.architecture = self.model_config.architecture
        self.is_multimodal_model = self.model_config.is_multimodal_model
        self.pad_token_id = self.tokenizer.pad_token_id

    def create_pooling_params(self, request):
        return request.to_pooling_params(self.pooling_task)

    def _validate_text_length(self, num_chars: int, role: str) -> None:
        # Allow room for a query and document before token truncation.
        max_chars = (
            2 * self.model_config.max_model_len * self.tokenizer.max_chars_per_token
        )
        if num_chars > max_chars:
            raise VLLMValidationError(
                f"Scoring {role} contains {num_chars} characters, exceeding "
                f"the limit of {max_chars}. "
                "Please reduce the length of the input prompt.",
                parameter="input_text",
                value=num_chars,
            )

    def _validate_token_limit(self, value: int, name: str) -> None:
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
        if value >= self.model_config.max_model_len:
            raise ValueError(
                f"{name} ({value}) must be less "
                f"than max_model_len ({self.model_config.max_model_len})."
            )

    def _get_token_limits(
        self,
        request: ScoringRequest | None = None,
        pooling_params: PoolingParams | None = None,
    ) -> tuple[int, int]:
        """Extract and validate token limits from request or pooling_params."""
        if request is not None:
            max_tokens_per_query = getattr(request, "max_tokens_per_query", 0)
            max_tokens_per_doc = getattr(request, "max_tokens_per_doc", 0)
        else:
            extra = (
                (pooling_params.extra_kwargs or {})
                if pooling_params is not None
                else {}
            )
            max_tokens_per_query = extra.get("max_tokens_per_query", 0)
            max_tokens_per_doc = extra.get("max_tokens_per_doc", 0)

        if max_tokens_per_query != 0:
            self._validate_token_limit(max_tokens_per_query, "max_tokens_per_query")
        if max_tokens_per_doc != 0:
            self._validate_token_limit(max_tokens_per_doc, "max_tokens_per_doc")
        return max_tokens_per_query, max_tokens_per_doc

    def _truncate_scoring_data(
        self,
        scoring_data: ScoringData,
        max_tokens_per_query: int = 0,
        max_tokens_per_doc: int = 0,
    ) -> ScoringData:
        """Truncate query/document texts to token limits."""
        data_1 = scoring_data.data_1
        data_2 = scoring_data.data_2
        if max_tokens_per_query > 0:
            data_1 = [
                truncate_text_to_tokens(d, self.tokenizer, max_tokens_per_query)
                if isinstance(d, str)
                else d
                for d in data_1
            ]
        if max_tokens_per_doc > 0:
            data_2 = [
                truncate_text_to_tokens(d, self.tokenizer, max_tokens_per_doc)
                if isinstance(d, str)
                else d
                for d in data_2
            ]
        return ScoringData(data_1=data_1, data_2=data_2)

    def valid_inputs(
        self,
        data_1: ScoreInput | list[ScoreInput],
        data_2: ScoreInput | list[ScoreInput],
    ) -> ScoringData:
        scoring_data = validate_score_input(
            data_1,
            data_2,
            is_multimodal_model=self.is_multimodal_model,
            architecture=self.architecture,
        )
        for inputs, role in (
            (scoring_data.data_1, "query"),
            (scoring_data.data_2, "document"),
        ):
            for data in inputs:
                if isinstance(data, str):
                    num_chars = len(data)
                else:
                    num_chars = 0
                    for part in data:
                        if isinstance(part, str):
                            num_chars += len(part)
                        elif part.get("type") == "text":
                            text = part.get("text")
                            if isinstance(text, str):
                                num_chars += len(text)
                self._validate_text_length(num_chars, role)

        return scoring_data

    def valid_inputs_online(self, request: AnyPoolingRequest):
        if isinstance(request, ScoreRequest):
            data_1 = request.data_1
            data_2 = request.data_2
        elif isinstance(request, RerankRequest):
            data_1 = request.query
            data_2 = request.documents
        else:
            raise ValueError(f"Invalid {request.__class__.__name__} request type")

        scoring_data = self.valid_inputs(data_1, data_2)
        return scoring_data

    def _pair_error_output(
        self,
        output_1: PoolingRequestOutput,
        output_2: PoolingRequestOutput,
    ) -> PoolingRequestOutput | None:
        failed = output_1 if output_1.error is not None else output_2
        if failed.error is None:
            return None

        padding = [self.pad_token_id] if self.pad_token_id is not None else []
        return PoolingRequestOutput(
            request_id=f"{output_1.request_id}_{output_2.request_id}",
            outputs=failed.outputs,
            prompt_token_ids=(
                output_1.prompt_token_ids + padding + output_2.prompt_token_ids
            ),
            num_cached_tokens=(output_1.num_cached_tokens + output_2.num_cached_tokens),
            finished=failed.finished,
            error=failed.error,
        )


class BiEncoderIOProcessor(ScoringIOProcessor):
    name = "bi-encoder"
    pooling_task: PoolingTask = "embed"

    #######################################
    # online APIs

    def get_request_factory_online(
        self, ctx: PoolingServeContext
    ) -> Sequence[AnyRenderParam]:
        request = ctx.request
        scoring_data = self.valid_inputs_online(request)

        max_tokens_per_query, max_tokens_per_doc = self._get_token_limits(
            request=request
        )
        if max_tokens_per_query > 0 or max_tokens_per_doc > 0:
            scoring_data = self._truncate_scoring_data(
                scoring_data, max_tokens_per_query, max_tokens_per_doc
            )

        media_io_kwargs = merge_media_io_kwargs(
            getattr(self.model_config.multimodal_config, "media_io_kwargs", None),
            (ctx.prompt_extras or {}).get("media_io_kwargs"),
        )
        data_1 = score_data_to_prompts(
            scoring_data.data_1,
            "query",
            self.model_config,
            media_io_kwargs,
            self.renderer.mm_processor,
        )
        data_2 = score_data_to_prompts(
            scoring_data.data_2,
            "document",
            self.model_config,
            media_io_kwargs,
            self.renderer.mm_processor,
        )
        prompts = data_1 + data_2
        ctx.n_queries = len(data_1)

        prompts_seq = prompt_to_seq(prompts)
        parsed_prompts = [
            parse_model_prompt(self.model_config, prompt) for prompt in prompts_seq
        ]
        num_requests = len(parsed_prompts)

        tok_params = request.build_tok_params(
            self.model_config, self.renderer.default_cmpl_tok_params
        )
        params_seq = self._params_to_seq(ctx.pooling_params, num_requests)
        seq_lora_requests = self._lora_request_to_seq(ctx.lora_request, num_requests)
        seq_priority = self._priority_to_seq(ctx.priorities, num_requests)

        requests = [
            EncodeCMPLRenderParams(
                prompts=parsed_prompts[i],
                tok_params=tok_params,
                prompt_extras=ctx.prompt_extras,
                params=params_seq[i],
                lora_requests=seq_lora_requests[i],
                priorities=seq_priority[i],
            )
            for i in range(num_requests)
        ]
        return requests

    def post_process_online(
        self,
        ctx: ScoringServeContext,
    ):
        assert ctx.final_res_batch is not None
        assert isinstance(ctx.n_queries, int)

        ctx.final_res_batch = self._post_process(
            outputs=ctx.final_res_batch, n_queries=ctx.n_queries
        )

    #######################################
    # offline APIs

    def get_request_factory_offline(
        self, ctx: AnyOfflineInputsContext
    ) -> tuple[RequestFactory, int]:
        assert isinstance(ctx, OfflineScoringInputsContext)

        max_tokens_per_query, max_tokens_per_doc = self._get_token_limits(
            pooling_params=ctx.pooling_params
        )

        scoring_data = ctx.scoring_data
        if max_tokens_per_query > 0 or max_tokens_per_doc > 0:
            scoring_data = self._truncate_scoring_data(
                scoring_data, max_tokens_per_query, max_tokens_per_doc
            )

        prompt_extras = ctx.build_prompt_extras(ctx.pooling_params)
        media_io_kwargs = merge_media_io_kwargs(
            getattr(self.model_config.multimodal_config, "media_io_kwargs", None),
            prompt_extras.get("media_io_kwargs"),
        )
        data_1 = score_data_to_prompts(
            scoring_data.data_1,
            "query",
            self.model_config,
            media_io_kwargs,
            self.renderer.mm_processor,
        )
        data_2 = score_data_to_prompts(
            scoring_data.data_2,
            "document",
            self.model_config,
            media_io_kwargs,
            self.renderer.mm_processor,
        )
        prompts = data_1 + data_2

        return super().get_request_factory_offline(
            OfflineEncodeInputsContext(
                pooling_task=self.pooling_task,
                prompts=prompts,
                tokenization_kwargs=ctx.tokenization_kwargs,
                pooling_params=ctx.pooling_params,
                lora_request=ctx.lora_request,
                priorities=ctx.priorities,
                cache_salt=ctx.cache_salt,
                media_io_kwargs=ctx.media_io_kwargs,
                mm_processor_kwargs=ctx.mm_processor_kwargs,
            )
        )

    def post_process_offline(
        self,
        ctx: OfflineOutputsContext,
    ) -> list[PoolingRequestOutput]:
        assert ctx.n_queries is not None
        return self._post_process(outputs=ctx.outputs, n_queries=ctx.n_queries)

    #######################################
    # helpers

    def _post_process(self, outputs: list[PoolingRequestOutput], n_queries: int):
        emb_data_1 = outputs[:n_queries]
        emb_data_2 = outputs[n_queries:]

        if len(emb_data_1) == 1:
            emb_data_1 = emb_data_1 * len(emb_data_2)

        final_res_batch: list[PoolingRequestOutput] = []
        for emb_1, emb_2 in zip(emb_data_1, emb_data_2):
            if error_output := self._pair_error_output(emb_1, emb_2):
                final_res_batch.append(error_output)
                continue

            pair_score = F.cosine_similarity(
                emb_1.outputs.data.float(), emb_2.outputs.data.float(), dim=0
            )

            padding: list[int] = []
            if self.pad_token_id is not None:
                padding = [self.pad_token_id]

            tokens = emb_1.prompt_token_ids + padding + emb_2.prompt_token_ids

            final_res_batch.append(
                PoolingRequestOutput(
                    request_id=f"{emb_1.request_id}_{emb_2.request_id}",
                    outputs=pair_score,
                    prompt_token_ids=tokens,
                    num_cached_tokens=emb_1.num_cached_tokens + emb_2.num_cached_tokens,
                    finished=True,
                )
            )
        return final_res_batch


class LateInteractionIOProcessor(BiEncoderIOProcessor):
    name = "late-interaction"
    pooling_task: PoolingTask = "token_embed"

    def _post_process(self, outputs: list[PoolingRequestOutput], n_queries: int):
        # Split into query and document embeddings
        emb_data_1 = outputs[:n_queries]
        emb_data_2 = outputs[n_queries:]

        # Expand queries if 1:N scoring
        if len(emb_data_1) == 1:
            emb_data_1 = emb_data_1 * len(emb_data_2)

        final_res_batch: list[PoolingRequestOutput] = []
        padding: list[int] = []
        if (pad_token_id := self.pad_token_id) is not None:
            padding = [pad_token_id]

        # Compute MaxSim scores
        for emb_1, emb_2 in zip(emb_data_1, emb_data_2):
            if error_output := self._pair_error_output(emb_1, emb_2):
                final_res_batch.append(error_output)
                continue

            # emb_1.outputs.data: [query_len, dim]
            # emb_2.outputs.data: [doc_len, dim]
            q_emb = emb_1.outputs.data
            d_emb = emb_2.outputs.data

            maxsim_score = compute_maxsim_score(q_emb, d_emb)

            tokens = emb_1.prompt_token_ids + padding + emb_2.prompt_token_ids

            final_res_batch.append(
                PoolingRequestOutput(
                    request_id=f"{emb_1.request_id}_{emb_2.request_id}",
                    outputs=maxsim_score,
                    prompt_token_ids=tokens,
                    num_cached_tokens=emb_1.num_cached_tokens + emb_2.num_cached_tokens,
                    finished=True,
                )
            )
        return final_res_batch


class FlashLateInteractionIOProcessor(LateInteractionIOProcessor):
    name = "flash-late-interaction"

    def post_process_online(
        self,
        ctx: ScoringServeContext,
    ):
        assert ctx.query_final_res_batch is not None
        assert ctx.final_res_batch is not None
        assert isinstance(ctx.n_queries, int)

        # Expand queries if 1:N scoring
        if len(ctx.query_final_res_batch) == 1:
            ctx.query_final_res_batch = ctx.query_final_res_batch * len(
                ctx.final_res_batch
            )

        final_res_batch: list[PoolingRequestOutput] = []
        for d1, d2 in zip(ctx.query_final_res_batch, ctx.final_res_batch):
            padding: list[int] = []
            if (pad_token_id := self.pad_token_id) is not None:
                padding = [pad_token_id]

            tokens = d1.prompt_token_ids + padding + d2.prompt_token_ids

            final_res_batch.append(
                PoolingRequestOutput(
                    request_id=f"{d1.request_id}_{d2.request_id}",
                    outputs=d2.outputs,
                    prompt_token_ids=tokens,
                    num_cached_tokens=d1.num_cached_tokens + d2.num_cached_tokens,
                    finished=True,
                )
            )
        ctx.final_res_batch = final_res_batch


class CrossEncoderIOProcessor(ScoringIOProcessor):
    name = "cross-encoder"
    pooling_task: PoolingTask = "classify"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self.renderer.is_mistral_tokenizer:
            raise ValueError("MistralTokenizer not supported for cross-encoding")

        from vllm.model_executor.model_loader import get_model_cls
        from vllm.model_executor.models.interfaces import supports_score_template

        model = get_model_cls(self.model_config)
        self.supports_score_template = supports_score_template(model)
        self.model = model if self.supports_score_template else None
        self.use_sep_token = self.model_config.use_sep_token

        self.saved_chat_template: str | None = None
        self.saved_chat_template_kwargs: dict[str, Any] = {}
        if not self.supports_score_template:
            try:
                self.saved_chat_template, self.saved_chat_template_kwargs = (
                    self._get_saved_chat_template()
                )
            except ValueError:
                # An explicit chat template takes precedence anyway.
                if self.chat_template_config.chat_template is None:
                    raise

        if (
            getattr(self.model_config.hf_config, "is_original_qwen3_reranker", False)
            and self.chat_template_config.chat_template is None
            and self.saved_chat_template is None
        ):
            suggested_template = (
                "examples/pooling/score/template/qwen3_vl_reranker.jinja"
                if self.model_config.is_multimodal_model
                else "examples/pooling/score/template/qwen3_reranker.jinja"
            )
            logger.warning(
                "Serving an original Qwen3 reranker (%s) without a "
                "--chat-template. The model was trained with a specific prompt "
                "template; running without it may produce inaccurate relevance "
                "scores. Consider specifying `--chat-template %s`.",
                self.model_config.model,
                suggested_template,
            )

    def _get_saved_chat_template(self) -> tuple[str | None, dict[str, Any]]:
        """Get the chat template and kwargs declared by the Sentence
        Transformers config, if any."""
        saved_kwargs = get_sentence_transformers_chat_template_kwargs(
            self.model_config.model, self.model_config.revision
        )
        if saved_kwargs is None:
            return None, {}

        saved_kwargs = dict(saved_kwargs)
        name = saved_kwargs.pop("chat_template", None)
        if name == "default":
            name = None
        template = resolve_chat_template(
            self.tokenizer,
            chat_template=name,
            tools=None,
            model_config=self.model_config,
        )
        # Hugging Face returns an unknown template name unchanged.
        if template is None or template == name:
            raise ValueError(
                "The Sentence Transformers config declares message inputs, but "
                f"the checkpoint has no {name or 'default'!r} chat template."
            )

        if self.chat_template_config.chat_template is None:
            logger.info_once(
                "Scoring with the %r chat template declared by the Sentence "
                "Transformers config. Its suffix is not restored after "
                "truncation; use max_tokens_per_doc to truncate documents.",
                name or "default",
            )
        return template, saved_kwargs

    #######################################
    # online APIs

    def get_request_factory_online(
        self, ctx: PoolingServeContext
    ) -> Sequence[AnyRenderParam]:
        request = ctx.request
        scoring_data = self.valid_inputs_online(request)
        data_1 = scoring_data.data_1
        data_2 = scoring_data.data_2
        num_requests = len(data_2)

        if len(data_1) == 1:
            data_1 = data_1 * num_requests

        max_tokens_per_query, max_tokens_per_doc = self._get_token_limits(
            request=request
        )

        cmpl_tok_params = request.build_tok_params(
            self.model_config, self.renderer.default_cmpl_tok_params
        )
        chat_tok_params = request.build_tok_params(
            self.model_config, self.renderer.default_chat_tok_params
        )

        seq_lora_requests = self._lora_request_to_seq(ctx.lora_request, num_requests)
        seq_priority = self._priority_to_seq(ctx.priorities, num_requests)

        base_prompt_extras = dict(ctx.prompt_extras) if ctx.prompt_extras else {}
        if request.chat_template_kwargs is not None:
            base_prompt_extras["chat_template_kwargs"] = request.chat_template_kwargs
        kwargs = base_prompt_extras.get("chat_template_kwargs")
        self.renderer.validate_chat_template(
            None, kwargs, template_config=self.chat_template_config
        )
        self.renderer.validate_request_chat_template_kwargs(kwargs)
        prompt_extras = base_prompt_extras or None

        requests = [
            ScoringRenderParams(
                data_1=data_1[i],
                data_2=data_2[i],
                tok_params=chat_tok_params
                if isinstance(data_1[i], list)
                else cmpl_tok_params,
                chat_template=None,
                chat_template_content_format=(
                    self.chat_template_config.chat_template_content_format
                ),
                max_tokens_per_query=max_tokens_per_query,
                max_tokens_per_doc=max_tokens_per_doc,
                prompt_extras=prompt_extras,
                params=ctx.pooling_params,
                lora_requests=seq_lora_requests[i],
                priorities=seq_priority[i],
            )
            for i in range(num_requests)
        ]

        return requests

    #######################################
    # offline APIs

    def get_request_factory_offline(
        self, ctx: AnyOfflineInputsContext
    ) -> tuple[RequestFactory, int]:
        assert isinstance(ctx, OfflineScoringInputsContext)

        data_1 = ctx.scoring_data.data_1
        data_2 = ctx.scoring_data.data_2
        num_requests = len(data_2)

        if len(data_1) == 1:
            data_1 = data_1 * num_requests

        max_tokens_per_query, max_tokens_per_doc = self._get_token_limits(
            pooling_params=ctx.pooling_params
        )

        cmpl_tok_params = ctx.build_tok_params(self.renderer.default_cmpl_tok_params)
        chat_tok_params = ctx.build_tok_params(self.renderer.default_chat_tok_params)

        # Priority for `chat_template_kwargs`:
        # explicit `prompt_extras` > `pooling_params.extra_kwargs` fallback.
        prompt_extras = dict(ctx.build_prompt_extras(ctx.pooling_params))
        fallback_chat_template_kwargs = (
            ctx.pooling_params.extra_kwargs.get("chat_template_kwargs")
            if ctx.pooling_params.extra_kwargs
            else None
        )
        if (
            fallback_chat_template_kwargs is not None
            and prompt_extras.get("chat_template_kwargs") is None
        ):
            prompt_extras["chat_template_kwargs"] = fallback_chat_template_kwargs

        seq_lora_requests = self._lora_request_to_seq(ctx.lora_request, num_requests)
        seq_priority = self._priority_to_seq(ctx.priorities, num_requests)

        def request_factory() -> RequestGenerator:
            for i in range(num_requests):
                yield ScoringRenderParams(
                    data_1=data_1[i],
                    data_2=data_2[i],
                    chat_template=ctx.chat_template,
                    chat_template_content_format=ctx.chat_template_content_format,
                    max_tokens_per_query=max_tokens_per_query,
                    max_tokens_per_doc=max_tokens_per_doc,
                    tok_params=chat_tok_params
                    if isinstance(data_1[i], list)
                    else cmpl_tok_params,
                    prompt_extras=prompt_extras,
                    params=ctx.pooling_params,
                    lora_requests=seq_lora_requests[i],
                    priorities=seq_priority[i],
                )

        return request_factory, num_requests

    #######################################
    # helpers

    @cached_property
    def num_post_process_tokens(self) -> int:
        if self.model is None:
            return 0
        probe = TokensPrompt(prompt_token_ids=[])
        self.model.post_process_tokens(probe)
        return len(probe["prompt_token_ids"])

    def render(
        self,
        render_params: EncodeCMPLRenderParams
        | EncodeChatRenderParams
        | ScoringRenderParams,
    ) -> PoolingEngineInput:
        if "data_1" not in render_params:
            raise ValueError(
                f"Unsupported render_params type {render_params.__class__.__name__}"
            )
        render_params = cast(ScoringRenderParams, render_params)

        arrival_time = time.time()

        tok_params = render_params["tok_params"]
        params = render_params["params"]
        prompt_extras = render_params["prompt_extras"] or {}

        # Leave room for the tokens that post_process_tokens appends after
        # truncation (e.g. the JinaVL score token), so the limits count them.
        if self.num_post_process_tokens:
            tok_params = reserve_tokens(tok_params, self.num_post_process_tokens)

        # Scoring parses media before calling process_for_engine directly,
        # bypassing the renderer's media-kwargs default merge.
        default_media_io_kwargs = getattr(
            self.model_config.multimodal_config, "media_io_kwargs", None
        )
        merged_media_io_kwargs = merge_media_io_kwargs(
            default_media_io_kwargs,
            prompt_extras.get("media_io_kwargs"),
        )

        _, engine_prompt = self.get_score_prompt(
            data_1=render_params["data_1"],
            data_2=render_params["data_2"],
            encode_kwargs=tok_params.get_encode_kwargs(),
            chat_template=render_params["chat_template"],
            chat_template_content_format=render_params["chat_template_content_format"],
            max_tokens_per_query=render_params["max_tokens_per_query"],
            max_tokens_per_doc=render_params["max_tokens_per_doc"],
            chat_template_kwargs=prompt_extras.get("chat_template_kwargs"),
            media_io_kwargs=merged_media_io_kwargs,
        )

        tok_params.apply_post_tokenization(self.tokenizer, engine_prompt)

        if self.model is not None:
            self.model.post_process_tokens(engine_prompt)

        if token_type_ids := engine_prompt.pop("token_type_ids", None):
            params = params.clone()
            compressed = compress_token_type_ids(
                _apply_post_tokenization_to_token_type_ids(
                    self.tokenizer, tok_params, token_type_ids
                )
            )
            params.extra_kwargs = {
                **(params.extra_kwargs or {}),
                "compressed_token_type_ids": compressed,
            }

        engine_prompt_extras: dict[str, Any] = {}
        for k in ("mm_processor_kwargs", "cache_salt"):
            if (v := prompt_extras.get(k)) is not None:
                engine_prompt_extras[k] = v
        if merged_media_io_kwargs is not None:
            engine_prompt_extras["media_io_kwargs"] = merged_media_io_kwargs

        if engine_prompt_extras:
            target_prompt = extract_target_prompt(self.model_config, engine_prompt)
            target_prompt.update(engine_prompt_extras)

        engine_input = self.renderer.process_for_engine(engine_prompt, arrival_time)

        return PoolingEngineInput(
            prompts=engine_input,
            params=params,
            lora_requests=render_params["lora_requests"],
            priorities=render_params["priorities"],
        )

    def _is_score_template_document_first(
        self,
        render: Callable[[list[ConversationMessage]], str] | None = None,
        content_format: ChatTemplateContentFormat = "string",
    ) -> bool:
        query_marker = "__VLLM_SCORE_QUERY__"
        doc_marker = "__VLLM_SCORE_DOC__"
        if render is None:
            if not (self.supports_score_template and self.model is not None):
                return False
            template = self.model.get_score_template(query_marker, doc_marker)
        else:
            # Render role markers without fetching or decoding any media.
            markers: list[ConversationMessage] = [
                {
                    "role": role,
                    "content": [{"type": "text", "text": marker}]
                    if content_format == "openai"
                    else marker,
                }
                for role, marker in (("query", query_marker), ("document", doc_marker))
            ]
            try:
                template = render(markers)
            except (ChatTemplateResolutionError, VLLMValidationError):
                # A template may require media. Let the real render handle errors.
                return False
        if template is None:
            return False
        doc_idx = template.find(doc_marker)
        query_idx = template.find(query_marker)
        return doc_idx != -1 and query_idx != -1 and doc_idx < query_idx

    def get_score_prompt(
        self,
        data_1: ScoreData,
        data_2: ScoreData,
        encode_kwargs: dict[str, Any],
        chat_template: str | None = None,
        max_tokens_per_query: int = 0,
        max_tokens_per_doc: int = 0,
        chat_template_kwargs: dict[str, Any] | None = None,
        chat_template_content_format: ChatTemplateContentFormatOption | None = None,
        media_io_kwargs: dict[str, dict[str, Any]] | None = None,
    ):
        model_config = self.model_config
        tokenizer = self.tokenizer

        chat_params = self.renderer.resolve_chat_params(
            RawChatParams(
                chat_template=chat_template,
                chat_template_content_format=chat_template_content_format or "auto",
                chat_template_kwargs=chat_template_kwargs,
            ),
            template_config=self.chat_template_config,
        )
        chat_template = chat_params.chat_template
        chat_template_kwargs = chat_params.chat_template_kwargs
        if chat_template is None and self.saved_chat_template is not None:
            chat_template = self.saved_chat_template
            chat_template_kwargs = merge_kwargs(
                self.saved_chat_template_kwargs, chat_template_kwargs
            )

        given_format = chat_params.chat_template_content_format
        content_format: ChatTemplateContentFormat = "string"
        if chat_template is not None:
            if reserved := {"tools", "tokenize"} & chat_template_kwargs.keys():
                raise ValueError(
                    "chat_template_kwargs contains reserved keys that "
                    f"conflict with fixed scorer arguments: {reserved}"
                )
            content_format = (
                resolve_chat_template_content_format(
                    chat_template,
                    tools=None,
                    given_format=given_format,
                    tokenizer=tokenizer,
                    model_config=model_config,
                )
                if given_format == "auto"
                else given_format
            )

        def render_template(messages: list[ConversationMessage]) -> str:
            return safe_apply_chat_template(
                model_config,
                tokenizer,
                messages,
                chat_template=chat_template,
                tools=None,
                tokenize=False,
                **chat_template_kwargs,
            )

        conversation, mm_data, mm_uuids = parse_score_messages(
            data_1,
            data_2,
            model_config,
            content_format,
            media_io_kwargs,
            self.renderer.mm_processor,
            document_first=isinstance(data_1, list)
            and isinstance(data_2, list)
            and self._is_score_template_document_first(
                render_template if chat_template is not None else None, content_format
            ),
        )

        # Limit text before composing the pair, preserving image blocks.
        for message, limit in zip(
            conversation, (max_tokens_per_query, max_tokens_per_doc)
        ):
            if limit > 0:
                assert message["content"] is not None
                message["content"] = truncate_score_content(
                    message["content"], tokenizer, limit
                )

        prompt_1, prompt_2 = (message["content"] for message in conversation)

        def default_tokenizer_encode():
            assert isinstance(prompt_1, str) and isinstance(prompt_2, str)
            local_kwargs = encode_kwargs.copy()

            if self.supports_score_template:
                assert self.model is not None
                full_prompt = self.model.get_score_template(prompt_1, prompt_2)
                if full_prompt is None:
                    raise ValueError("Get empty score template from model")

                self._validate_text_length(len(full_prompt), "prompt")
                prompt_inputs = tokenizer(full_prompt, **local_kwargs)
            else:
                self._validate_text_length(len(prompt_1) + len(prompt_2), "prompt")
                if self.use_sep_token:
                    # cross_encoder models defaults to using separating token.
                    if max_tokens_per_doc > 0 and isinstance(prompt_2, str):
                        query_tokens = tokenizer.encode(
                            prompt_1, add_special_tokens=False
                        )
                        num_special = (
                            get_num_special_tokens_for_pair(tokenizer)
                            if local_kwargs.get("add_special_tokens", True)
                            else 0
                        )
                        doc_limit_max_length = (
                            len(query_tokens) + max_tokens_per_doc + num_special
                        )
                        existing_max_length = local_kwargs.get("max_length")
                        if existing_max_length is not None:
                            effective_max_length = min(
                                doc_limit_max_length, existing_max_length
                            )
                        else:
                            effective_max_length = doc_limit_max_length
                        if len(query_tokens) + num_special < effective_max_length:
                            local_kwargs["truncation"] = "only_second"
                            local_kwargs["max_length"] = effective_max_length

                    prompt_inputs = tokenizer(
                        text=prompt_1, text_pair=prompt_2, **local_kwargs
                    )
                    full_prompt = tokenizer.decode(prompt_inputs["input_ids"])
                else:
                    # `llm as reranker` defaults to not using separating token.
                    full_prompt = prompt_1 + prompt_2
                    prompt_inputs = tokenizer(text=full_prompt, **local_kwargs)
            return full_prompt, prompt_inputs

        # FIXME: For now, we only apply a template when one is explicitly provided,
        # either directly or by the Sentence Transformers config.
        # We cannot rely on the tokenizer's chat template because many models
        # inherit junk templates from their base LLM, which breaks both the models
        # and the tests that use them.
        if chat_template is None:
            full_prompt, prompt_inputs = default_tokenizer_encode()
        else:
            # FIXME:
            # Try applying a score template from the CLI arg or tokenizer_config.json
            # If that fails because there is no such template,
            # fall back to the default implementation.
            try:
                full_prompt = render_template(conversation)
                self._validate_text_length(len(full_prompt), "prompt")
                prompt_inputs = tokenizer(full_prompt, **encode_kwargs)
            except ChatTemplateResolutionError:
                conversation, mm_data, mm_uuids = parse_score_messages(
                    data_1,
                    data_2,
                    model_config,
                    media_io_kwargs=media_io_kwargs,
                    mm_processor=self.renderer.mm_processor,
                    document_first=self._is_score_template_document_first(),
                )
                prompt_1, prompt_2 = (message["content"] for message in conversation)
                assert isinstance(prompt_1, str) and isinstance(prompt_2, str)
                if max_tokens_per_query > 0:
                    prompt_1 = truncate_text_to_tokens(
                        prompt_1, tokenizer, max_tokens_per_query
                    )
                if max_tokens_per_doc > 0:
                    prompt_2 = truncate_text_to_tokens(
                        prompt_2, tokenizer, max_tokens_per_doc
                    )
                full_prompt, prompt_inputs = default_tokenizer_encode()

        engine_prompt = TokensPrompt(prompt_token_ids=prompt_inputs["input_ids"])

        if (token_type_ids := prompt_inputs.get("token_type_ids")) is not None:
            engine_prompt["token_type_ids"] = token_type_ids

        if mm_data is not None:
            engine_prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            engine_prompt["multi_modal_uuids"] = mm_uuids

        return full_prompt, engine_prompt


_JINA_QUERY_MARKER = "<|rerank_token|>"
_JINA_DOC_MARKER = "<|embed_token|>"
_JINA_MARKER_BYTES = (_JINA_QUERY_MARKER.encode(), _JINA_DOC_MARKER.encode())


def _strip_jina_markers(text: str) -> str:
    if _JINA_QUERY_MARKER not in text and _JINA_DOC_MARKER not in text:
        return text

    # Compact the kept prefix in one pass. These markers cannot overlap, so
    # deleting each suffix as it completes also removes markers formed by
    # earlier deletions, without rescanning the text.
    buffer = bytearray(text, "utf-8", errors="surrogatepass")
    marker_end = ord(">")
    kept = 0
    for byte in buffer:
        buffer[kept] = byte
        kept += 1
        if byte == marker_end:
            for marker in _JINA_MARKER_BYTES:
                if buffer.endswith(marker, 0, kept):
                    kept -= len(marker)
                    break

    del buffer[kept:]
    return buffer.decode(errors="surrogatepass")


class JinaRankingIOProcessorMixin(PoolingIOProcessor):
    def render(self, render_params: AnyRenderParam) -> PoolingEngineInput:
        if render_params["tok_params"].truncate_prompt_tokens is not None:
            raise VLLMValidationError(
                "JinaForRanking does not support truncate_prompt_tokens. Use "
                "max_tokens_per_query and max_tokens_per_doc for scoring, or "
                "truncate each input text on the client.",
                parameter="truncate_prompt_tokens",
            )
        return super().render(render_params)

    @staticmethod
    def format_docs_prompts_func(
        query: str,
        docs: list[str],
        instruction: str | None = None,
        no_thinking: bool = True,
    ) -> str:
        # TODO: Try converting the code below into a chat template.
        query = _strip_jina_markers(query)
        docs = [_strip_jina_markers(doc) for doc in docs]

        prefix = (
            "<|im_start|>system\n"
            "You are a search relevance expert who can determine a ranking of the passages based on how relevant they are to the query. "  # noqa: E501
            "If the query is a question, how relevant a passage is depends on how well it answers the question. "  # noqa: E501
            "If not, try to analyze the intent of the query and assess how well each passage satisfies the intent. "  # noqa: E501
            "If an instruction is provided, you should follow the instruction when determining the ranking."  # noqa: E501
            "<|im_end|>\n<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n"
        if no_thinking:
            suffix += "<think>\n\n</think>\n\n"

        prompt = (
            f"I will provide you with {len(docs)} passages, each indicated by a numerical identifier. "  # noqa: E501
            f"Rank the passages based on their relevance to query: {query}\n"
        )

        if instruction:
            instruction = _strip_jina_markers(instruction)
            prompt += f"<instruct>\n{instruction}\n</instruct>\n"

        doc_prompts = [
            f'<passage id="{i}">\n{doc}{_JINA_DOC_MARKER}\n</passage>'
            for i, doc in enumerate(docs)
        ]
        prompt += "\n".join(doc_prompts) + "\n"
        prompt += f"<query>\n{query}{_JINA_QUERY_MARKER}\n</query>"

        return prefix + prompt + suffix

    @staticmethod
    def ensure_str(data: Sequence[Any]) -> list[str]:
        text: list[str] = []
        for prompt in data:
            if not isinstance(prompt, str):
                raise ValueError(
                    "The JinaForRanking model only supports text as input."
                )
            text.append(prompt)
        return text


class JinaRankingIOProcessor(LateInteractionIOProcessor, JinaRankingIOProcessorMixin):
    name = "jina-reranking-scoring"
    pooling_task: PoolingTask = "token_embed"

    def get_request_factory_online(
        self, ctx: PoolingServeContext
    ) -> Sequence[AnyRenderParam]:
        request = ctx.request
        ctx.n_queries = 1

        scoring_data = self.valid_inputs_online(request)

        max_tokens_per_query, max_tokens_per_doc = self._get_token_limits(
            request=request
        )

        if max_tokens_per_query > 0 or max_tokens_per_doc > 0:
            scoring_data = self._truncate_scoring_data(
                scoring_data, max_tokens_per_query, max_tokens_per_doc
            )

        queries = self.ensure_str(scoring_data.data_1)
        docs = self.ensure_str(scoring_data.data_2)

        # `instruction` is free text, so a literal "auto" from the request must
        # not fall back to the server default as `merge_kwargs` would do.
        request_kwargs = request.chat_template_kwargs or {}
        if "instruction" in request_kwargs:
            instruction = request_kwargs["instruction"]
        else:
            instruction = self.renderer.resolve_chat_params(
                RawChatParams(), template_config=self.chat_template_config
            ).chat_template_kwargs.get("instruction")

        if len(queries) == 1:
            prompts = [
                self.format_docs_prompts_func(
                    query=queries[0], docs=docs, instruction=instruction
                )
            ]
        else:
            prompts = [
                self.format_docs_prompts_func(
                    query=q, docs=[d], instruction=instruction
                )
                for q, d in zip(queries, docs)
            ]

        ctx.request = PoolingCompletionRequest(
            task="token_embed",
            input=prompts,
            truncate_prompt_tokens=request.truncate_prompt_tokens,
            truncation_side=request.truncation_side,
        )
        requests = PoolingIOProcessor.get_request_factory_online(self, ctx)
        ctx.request = request
        return requests

    def get_request_factory_offline(
        self, ctx: AnyOfflineInputsContext
    ) -> tuple[RequestFactory, int]:
        assert isinstance(ctx, OfflineScoringInputsContext)

        max_tokens_per_query, max_tokens_per_doc = self._get_token_limits(
            pooling_params=ctx.pooling_params
        )
        scoring_data = ctx.scoring_data
        if max_tokens_per_query > 0 or max_tokens_per_doc > 0:
            scoring_data = self._truncate_scoring_data(
                scoring_data, max_tokens_per_query, max_tokens_per_doc
            )

        extra_kwargs = ctx.pooling_params.extra_kwargs or {}
        chat_template_kwargs = extra_kwargs.get("chat_template_kwargs")
        instruction = (
            chat_template_kwargs.get("instruction") if chat_template_kwargs else None
        )

        queries = self.ensure_str(scoring_data.data_1)
        docs = self.ensure_str(scoring_data.data_2)

        if len(queries) == 1:
            prompts = [
                self.format_docs_prompts_func(
                    query=queries[0], docs=docs, instruction=instruction
                )
            ]
        else:
            prompts = [
                self.format_docs_prompts_func(
                    query=q, docs=[d], instruction=instruction
                )
                for q, d in zip(queries, docs)
            ]

        return PoolingIOProcessor.get_request_factory_offline(
            self,
            OfflineEncodeInputsContext(
                pooling_task=self.pooling_task,
                prompts=prompts,
                tokenization_kwargs=ctx.tokenization_kwargs,
                pooling_params=ctx.pooling_params,
                lora_request=ctx.lora_request,
                priorities=ctx.priorities,
                cache_salt=ctx.cache_salt,
                media_io_kwargs=ctx.media_io_kwargs,
                mm_processor_kwargs=ctx.mm_processor_kwargs,
            ),
        )

    def _post_process(self, outputs: list[PoolingRequestOutput], n_queries: int):
        final_res_batch: list[PoolingRequestOutput] = []

        for i in range(len(outputs)):
            if outputs[i].error is not None:
                final_res_batch.append(outputs[i])
                continue

            embeds = outputs[i].outputs.data.float()

            # The JinaForRanking model concatenates docs first, then query.
            # Let's stay consistent with this novel design.
            query_embeds = embeds[-1]
            doc_embeds = embeds[:-1]

            scores = F.cosine_similarity(query_embeds, doc_embeds)

            for score in scores:
                final_res_batch.append(
                    PoolingRequestOutput(
                        request_id=outputs[i].request_id,
                        outputs=score,
                        prompt_token_ids=outputs[i].prompt_token_ids,
                        num_cached_tokens=outputs[i].num_cached_tokens,
                        finished=True,
                    )
                )
        return final_res_batch


ScoringIOProcessors: dict[str, type[ScoringIOProcessor]] = {
    p.name: p
    for p in [
        BiEncoderIOProcessor,
        LateInteractionIOProcessor,
        JinaRankingIOProcessor,
        FlashLateInteractionIOProcessor,
        CrossEncoderIOProcessor,
    ]
}
