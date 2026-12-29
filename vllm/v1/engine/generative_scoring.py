# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-token label reads sharing a prompt prefix and a completion future."""

import asyncio
from collections.abc import Iterator

from msgspec.structs import replace

from vllm.config import VllmConfig
from vllm.exceptions import GenerationError
from vllm.outputs import PoolingRequestOutput, RequestOutput
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.outputs import LogprobsLists
from vllm.v1.token_buffer import TokenBuffer


def supports_shared_prefix_scoring(config: VllmConfig) -> bool:
    """Only group plain text requests handled by a single engine."""
    return (
        config.parallel_config.world_size == 1
        and config.parallel_config.data_parallel_size == 1
        and config.kv_transfer_config is None
        and config.ec_transfer_config is None
        and not config.aux_output_config.enabled
        and config.speculative_config is None
        and not config.model_config.is_encoder_decoder
        and not config.model_config.supports_multimodal_inputs
        and config.scheduler_config.max_num_queued_tokens is None
    )


def get_shared_prefix_request_id(request_id: str, item_idx: int) -> str:
    # Preprocessing errors arrive under the original ID.
    return request_id if item_idx == 0 else f"{request_id}/{item_idx}"


def expand_shared_prefix_request(
    request: EngineCoreRequest,
) -> Iterator[EngineCoreRequest]:
    """Reconstruct one ordinary input per item before EngineCore preprocessing."""
    assert request.prompt_token_ids is not None
    assert request.prompt_suffix_token_ids is not None
    for item_idx, suffix in enumerate(request.prompt_suffix_token_ids):
        prompt_token_ids = TokenBuffer(request.prompt_token_ids)
        prompt_token_ids.extend(suffix)
        yield replace(
            request,
            request_id=get_shared_prefix_request_id(request.request_id, item_idx),
            prompt_token_ids=prompt_token_ids,
            prompt_suffix_token_ids=None,
        )


class ScoringOutputCollector:
    """Shared output destination for a batch of one-token scoring requests."""

    def __init__(self, label_token_ids: list[int], num_items: int):
        self.label_token_ids = label_token_ids
        self.item_logprobs: list[list[float]] = [[] for _ in range(num_items)]
        self.num_pending_items = num_items
        self.future: asyncio.Future[list[list[float]]] = (
            asyncio.get_running_loop().create_future()
        )

    def put(self, output: RequestOutput | PoolingRequestOutput | Exception) -> None:
        # The standard abort and error paths push to each child's queue.
        if not self.future.done():
            error = (
                output
                if isinstance(output, Exception)
                else GenerationError("Scoring request aborted")
            )
            self.future.set_exception(error)

    def collect_item(
        self,
        item_idx: int,
        engine_core_output: EngineCoreOutput,
        packed_logprobs: LogprobsLists | None,
        output_idx: int,
    ) -> None:
        if self.future.done():
            return
        if (
            engine_core_output.finish_reason
            not in (FinishReason.LENGTH, FinishReason.STOP)
            or len(engine_core_output.new_token_ids) != 1
            or packed_logprobs is None
        ):
            self.put(GenerationError(f"Failed to generate score for item {item_idx}"))
            return

        # The packed row follows engine output order, which may differ from item order.
        item_logprobs = packed_logprobs.slice_request(output_idx)
        if len(item_logprobs.logprobs) != 1:
            self.put(GenerationError(f"Missing logprobs for item {item_idx}"))
            return
        # The sampled token may also be a label. Use the same width and
        # duplicate handling as LogprobsProcessor.
        width = len(self.label_token_ids) + 1
        token_ids = item_logprobs.logprob_token_ids[0, :width].tolist()
        logprobs = item_logprobs.logprobs[0, :width].tolist()
        logprobs_by_token_id = dict(zip(token_ids, logprobs))
        try:
            self.item_logprobs[item_idx] = [
                logprobs_by_token_id[token_id] for token_id in self.label_token_ids
            ]
        except KeyError:
            self.put(GenerationError(f"Missing label logprobs for item {item_idx}"))
            return
        self.num_pending_items -= 1
        if not self.num_pending_items:
            self.future.set_result(self.item_logprobs)
