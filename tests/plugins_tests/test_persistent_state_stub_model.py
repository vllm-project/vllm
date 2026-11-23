# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request GPU state held by a standard state layer, end to end.

The dummy-model plugin's `StubPersistentStateForCausalLM` emits a function of
every token the request has fed it, so a lost, shared or uncleared slot changes
the tokens.
"""

from vllm import SamplingParams
from vllm.engine.protocol import StreamingInput
from vllm.inputs import TokensPrompt
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM

INPUTS = [[10, 20, 30], [40, 50], [60]]
MAX_TOKENS = 3
ENGINE_KWARGS = dict(
    model="facebook/opt-125m",
    hf_overrides={"architectures": ["StubPersistentStateForCausalLM"]},
    load_format="dummy",
    max_model_len=256,
    max_num_seqs=2,
    # The null block plus one 8-byte state page per running request.
    num_gpu_blocks_override=3,
)


async def _stream(llm: AsyncLLM, request_id: str) -> list[list[int]]:
    async def inputs():
        for prompt in INPUTS:
            # Copies: the output processor extends a request's prompt in place.
            yield StreamingInput(prompt=TokensPrompt(prompt_token_ids=list(prompt)))

    params = SamplingParams(
        temperature=0, max_tokens=MAX_TOKENS, output_kind=RequestOutputKind.DELTA
    )
    turns: list[list[int]] = [[]]
    async for output in llm.generate(inputs(), params, request_id):
        completion = output.outputs[0]
        turns[-1].extend(completion.token_ids)
        if completion.finish_reason is not None and not output.finished:
            turns.append([])
    return [turn for turn in turns if turn]
