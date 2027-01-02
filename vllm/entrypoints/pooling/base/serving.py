# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Sequence
from http import HTTPStatus
from threading import Event
from typing import ClassVar

import torch
from fastapi import Request
from fastapi.responses import Response

from vllm import PoolingRequestOutput, envs
from vllm.config import VllmConfig
from vllm.engine.protocol import EncodeInput, EngineClient
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.serving import BaseServing
from vllm.entrypoints.serve.engine.types import AnyRequest
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.exceptions import GenerationError
from vllm.lora.request import LoRARequest
from vllm.renderers.base import BaseRenderer
from vllm.renderers.chat_utils import ChatTemplateConfig
from vllm.renderers.chat_utils.item_tracker import (
    MediaRequestBudgets,
    use_media_request_budgets,
)
from vllm.utils.async_utils import make_async, merge_async_iterators

from ...serve.engine.protocol import ErrorResponse
from ..embed.protocol import EmbeddingCompletionRequest
from ..pooling.protocol import IOProcessorRequest, PoolingCompletionRequest
from ..types import AnyPoolingRequest, PoolingServeContext
from .io_processor import PoolingIOProcessor, PreparedRequests


class PoolingBaseServing(ABC, BaseServing):
    request_id_prefix: ClassVar[str]

    def __init__(
        self,
        engine_client: EngineClient,
        models: OpenAIServingModels,
        *,
        request_logger: RequestLogger | None,
        chat_template_config: ChatTemplateConfig | None = None,
        return_tokens_as_token_ids: bool = False,
        log_error_stack: bool = False,
    ):
        super().__init__(
            models=models,
            model_config=models.model_config,
            request_logger=request_logger,
        )

        self.engine_client = engine_client
        self.renderer = engine_client.renderer
        self.vllm_config = engine_client.vllm_config
        self.return_tokens_as_token_ids = return_tokens_as_token_ids
        self.log_error_stack = log_error_stack
        self.chat_template_config = chat_template_config

        self._executor = self.renderer._executor
        self._byte_render_lock = asyncio.Lock()
        postprocessing_executor = (
            self.renderer.pooling_postprocessing_executor
            if envs.VLLM_POOLING_PREPROCESSING_TIMEOUT_S > 0
            else self._executor
        )
        self._postprocessing_async = make_async(
            self._postprocessing, executor=postprocessing_executor
        )

    async def __call__(
        self,
        request: AnyPoolingRequest,
        raw_request: Request | None = None,
    ) -> Response:
        io_processor = self.get_io_processor(request)
        ctx = await self._init_ctx(io_processor, request, raw_request)
        await self._preprocess_request(io_processor, ctx)
        generators = await self._prepare_generators(ctx)
        ctx.result_generator = merge_async_iterators(*generators)
        await self._collect_batch(ctx)
        return await self._postprocessing_async(io_processor, ctx)

    @abstractmethod
    def get_io_processor(self, request: AnyPoolingRequest) -> PoolingIOProcessor:
        raise NotImplementedError

    async def _preprocess_request(
        self, io_processor: PoolingIOProcessor, ctx: PoolingServeContext
    ) -> None:
        timeout = envs.VLLM_POOLING_PREPROCESSING_TIMEOUT_S
        if timeout <= 0:
            await self._preprocessing(io_processor, ctx)
            return

        loop = asyncio.get_running_loop()
        expires_at = loop.time() + timeout
        deadline = asyncio.timeout_at(expires_at)
        try:
            async with deadline:
                await self._preprocessing(io_processor, ctx)
        except TimeoutError:
            if not deadline.expired():
                raise
        else:
            if loop.time() < expires_at:
                return

        raise GenerationError(
            f"Pooling preprocessing timed out after {timeout:g} seconds."
        )

    @staticmethod
    def _get_render_requests(
        io_processor: PoolingIOProcessor,
        ctx: PoolingServeContext,
        budgets: MediaRequestBudgets,
    ) -> PreparedRequests:
        with use_media_request_budgets(budgets):
            return io_processor.prepare_requests(ctx)

    async def _preprocessing(
        self, io_processor: PoolingIOProcessor, ctx: PoolingServeContext
    ):
        budgets = MediaRequestBudgets()
        # Plugin preprocessing runs serially on the serving thread.
        if envs.VLLM_POOLING_PREPROCESSING_TIMEOUT_S > 0 and not isinstance(
            ctx.request, IOProcessorRequest
        ):
            requests = await asyncio.get_running_loop().run_in_executor(
                self._executor, self._get_render_requests, io_processor, ctx, budgets
            )
        else:
            requests = self._get_render_requests(io_processor, ctx, budgets)
        if not isinstance(requests, Sequence):
            with use_media_request_budgets(budgets):
                requests = await requests()

        if len(requests) == 0:
            raise ValueError("You must pass at least one prompt")

        if (
            len(requests) > 1
            and self.model_config.renderer_num_workers == 1
            and isinstance(
                ctx.request, (EmbeddingCompletionRequest, PoolingCompletionRequest)
            )
            and ctx.request.encoding_format in ("bytes", "bytes_only")
        ):
            # Limit outstanding byte batch submissions per serving instance.
            cancelled = Event()

            try:
                ctx.engine_inputs = await self._executor.run_batch(
                    self._byte_render_lock,
                    io_processor.render_batch,
                    requests,
                    budgets,
                    cancelled,
                )
            except (asyncio.CancelledError, GenerationError):
                cancelled.set()
                raise
            return

        ctx.engine_inputs = await asyncio.gather(
            *(io_processor.render_async(request, budgets) for request in requests)
        )

    @torch.inference_mode()
    def _postprocessing(
        self, io_processor: PoolingIOProcessor, ctx: PoolingServeContext
    ):
        io_processor.post_process_online(ctx)
        return self._build_response(ctx)

    async def _init_ctx(
        self,
        io_processor: PoolingIOProcessor,
        request: AnyPoolingRequest,
        raw_request: Request | None = None,
    ):
        self.renderer.validate_request_mm_kwargs(
            mm_processor_kwargs=getattr(request, "mm_processor_kwargs", None),
            media_io_kwargs=getattr(request, "media_io_kwargs", None),
        )
        base_request_id = self._base_request_id(
            raw_request, getattr(request, "request_id", None)
        )
        request_id = f"{self.request_id_prefix}-{base_request_id}"
        await self._check_model(request)

        pooling_params = io_processor.create_pooling_params(request)
        lora_request = self._maybe_get_adapters(request)
        model_name = self.models.model_name(lora_request)
        priorities = getattr(request, "priority", 0)
        prompt_extras = request.build_prompt_extras()

        ctx = PoolingServeContext(
            request=request,
            raw_request=raw_request,
            model_name=model_name,
            pooling_params=pooling_params,
            request_id=request_id,
            lora_request=lora_request,
            priorities=priorities,
            prompt_extras=prompt_extras,
        )

        return ctx

    async def _prepare_generators(
        self,
        ctx: PoolingServeContext,
    ) -> list[AsyncGenerator[PoolingRequestOutput, None]]:
        if ctx.engine_inputs is None:
            raise ValueError("Engine inputs not available")

        inputs: list[EncodeInput] = []

        trace_headers = (
            None
            if ctx.raw_request is None
            else await self._get_trace_headers(ctx.raw_request.headers)
        )

        assert ctx.pooling_params is not None
        pooling_params = ctx.pooling_params
        pooling_params.verify(self.model_config)

        for i, engine_input in enumerate(ctx.engine_inputs):
            prompt_request_id = (
                f"{ctx.request_id}-{i}"
                if ctx.prompt_request_ids is None
                else ctx.prompt_request_ids[i]
            )

            self._log_inputs(
                prompt_request_id,
                engine_input["prompts"],
                params=engine_input["params"],
                lora_request=ctx.lora_request,
            )

            inputs.append(
                EncodeInput(
                    prompt=engine_input["prompts"],
                    pooling_params=engine_input["params"],
                    request_id=prompt_request_id,
                    lora_request=engine_input["lora_requests"],
                    priority=engine_input["priorities"],
                )
            )

        if len(inputs) > 1:
            # One engine message for all inputs.
            return await self.engine_client.encode_batch(inputs, trace_headers)
        return [
            self.engine_client.encode(
                request_id=x.request_id,
                prompt=x.prompt,
                pooling_params=x.pooling_params,
                lora_request=x.lora_request,
                priority=x.priority,
                trace_headers=trace_headers,
            )
            for x in inputs
        ]

    async def _collect_batch(
        self,
        ctx: PoolingServeContext,
    ):
        if ctx.engine_inputs is None:
            raise ValueError("Engine prompts not available")

        if ctx.result_generator is None:
            raise ValueError("Result generator not available")

        num_inputs = len(ctx.engine_inputs)
        final_res_batch: list[PoolingRequestOutput | None]
        final_res_batch = [None] * num_inputs

        async for i, res in ctx.result_generator:
            if res.error is not None:
                raise res.error.to_exception()
            final_res_batch[i] = res

        if None in final_res_batch:
            raise ValueError("Failed to generate results for all prompts")

        ctx.final_res_batch = [res for res in final_res_batch if res is not None]

    @abstractmethod
    def _build_response(
        self,
        ctx: PoolingServeContext,
    ) -> Response:
        raise NotImplementedError

    async def _check_model(
        self,
        request: AnyRequest | AnyPoolingRequest,
    ) -> ErrorResponse | None:
        if self._is_model_supported(request.model):
            return None
        if request.model in self.models.lora_requests:
            return None
        if (
            envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING
            and request.model
            and (load_result := await self.models.resolve_lora(request.model))
        ):
            if isinstance(load_result, LoRARequest):
                return None
            if (
                isinstance(load_result, ErrorResponse)
                and load_result.error.code == HTTPStatus.BAD_REQUEST.value
            ):
                raise ValueError(load_result.error.message)
        return None


class PoolingServing(PoolingBaseServing, ABC):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.io_processor = self.init_io_processor(
            vllm_config=self.vllm_config,
            renderer=self.renderer,
            chat_template_config=self.chat_template_config,
        )

    @abstractmethod
    def init_io_processor(
        self,
        vllm_config: VllmConfig,
        renderer: BaseRenderer,
        chat_template_config: ChatTemplateConfig | None,
    ) -> PoolingIOProcessor:
        raise NotImplementedError

    def get_io_processor(self, request: AnyPoolingRequest) -> PoolingIOProcessor:
        return self.io_processor
