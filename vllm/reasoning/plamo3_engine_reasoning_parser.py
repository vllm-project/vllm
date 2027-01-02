# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable, Sequence

from vllm.parser.engine.registered_adapters import Plamo3ParserReasoningAdapter
from vllm.v1.token_buffer import rfind_token_sequences


class Plamo3EngineReasoningParser(Plamo3ParserReasoningAdapter):  # type: ignore[valid-type, misc]  # ty: ignore[unsupported-base]
    @property
    def implicit_reasoning_end_sequences(self) -> tuple[tuple[int, ...], ...]:
        return (self._parser_engine.tool_requests_start_ids,)

    def is_reasoning_end_streaming(
        self, input_ids: Sequence[int], delta_ids: Iterable[int]
    ) -> bool:
        # A tool block ends reasoning only if its opener completes in this delta.
        opener = self._parser_engine.tool_requests_start_ids
        start = len(input_ids) - len(list(delta_ids)) - len(opener) + 1
        _, k = rfind_token_sequences(input_ids, (opener,), start=max(start, 0))
        return k == 0 or super().is_reasoning_end_streaming(input_ids, delta_ids)
