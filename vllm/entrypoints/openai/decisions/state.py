# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from starlette.datastructures import State

from vllm.engine.protocol import EngineClient
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.logger import init_logger
from vllm.tasks import SupportedTask

from .serving import OpenAIServingDecisions
from .strategies import ReadContext, ReadStrategy, select_read_strategy

logger = init_logger(__name__)


def init_decisions_state(
    engine_client: EngineClient,
    state: State,
    request_logger: RequestLogger | None,
    supported_tasks: tuple[SupportedTask, ...],
) -> ReadStrategy | None:
    state.openai_serving_decisions = None
    try:
        strategy_cls = select_read_strategy(engine_client.model_config, supported_tasks)
    except ValueError as e:
        logger.info("Decisions endpoints disabled: %s", e)
        return None
    try:
        strategy = strategy_cls(
            ReadContext(
                engine_client=engine_client,
                online_renderer=state.online_renderer,
            )
        )
    except ValueError as e:
        # The model has a strategy that cannot start: a misconfiguration.
        logger.warning("Decisions endpoints disabled: %s", e)
        return None

    if strategy.task == "generate":
        state.openai_serving_decisions = OpenAIServingDecisions(
            state.openai_serving_models,
            strategy,
            request_logger=request_logger,
        )
    return strategy
