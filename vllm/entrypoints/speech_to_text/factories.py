# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from typing import TYPE_CHECKING

from fastapi import FastAPI

if TYPE_CHECKING:
    from argparse import Namespace

    from starlette.datastructures import State

    from vllm.engine.protocol import EngineClient
    from vllm.entrypoints.serve.utils.request_logger import RequestLogger
    from vllm.tasks import SupportedTask
else:
    RequestLogger = object


def register_speech_to_text_api_routers(
    app: FastAPI,
    supported_tasks: tuple["SupportedTask", ...],
):
    if "realtime" in supported_tasks:
        from .realtime.api_router import router as realtime_router

        app.include_router(realtime_router)

    if "transcription" in supported_tasks:
        from .transcription.api_router import router as transcription_router

        app.include_router(transcription_router)

        from .translation.api_router import router as translation_router

        app.include_router(translation_router)


def init_speech_to_text_state(
    engine_client: "EngineClient",
    state: "State",
    args: "Namespace",
    request_logger: RequestLogger | None,
    supported_tasks: tuple["SupportedTask", ...],
):
    if "transcription" in supported_tasks:
        from vllm.entrypoints.common.cli_args import (
            resolve_max_audio_preprocess_workers,
        )

        from .transcription.serving import OpenAIServingTranscription

        max_audio_preprocess_workers = resolve_max_audio_preprocess_workers(
            args.max_audio_preprocess_workers
        )
        state.openai_serving_transcription = OpenAIServingTranscription(
            engine_client,
            state.openai_serving_models,
            request_logger=request_logger,
            max_audio_preprocess_workers=max_audio_preprocess_workers,
            enable_force_include_usage=args.enable_force_include_usage,
        )

        from .translation.serving import OpenAIServingTranslation

        state.openai_serving_translation = OpenAIServingTranslation(
            engine_client,
            state.openai_serving_models,
            request_logger=request_logger,
            max_audio_preprocess_workers=max_audio_preprocess_workers,
            enable_force_include_usage=args.enable_force_include_usage,
        )

    if "realtime" in supported_tasks:
        from .realtime.serving import OpenAIServingRealtime

        state.openai_serving_realtime = OpenAIServingRealtime(
            engine_client,
            state.openai_serving_models,
            request_logger=request_logger,
        )
