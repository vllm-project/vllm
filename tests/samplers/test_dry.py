# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Make sure DRY sampling works end to end."""

from vllm import SamplingParams
from vllm.sampling_params import DRYParams

MODEL = "vllm/tiny-random-LlamaForCausalLM"


def test_dry_never_extends_a_repeated_bigram(vllm_runner):
    """With allowed_length=2 and an overwhelming multiplier, greedy decoding
    must never emit a trigram that already occurred in the context."""
    dry = DRYParams(multiplier=100.0, allowed_length=2, sequence_breakers=[])
    params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, dry=dry)
    prompt = "one two three one two three one two three one two"
    with vllm_runner(MODEL) as llm:
        output = llm.llm.generate([prompt], params)[0]
    prompt_ids = output.prompt_token_ids
    token_ids = prompt_ids + list(output.outputs[0].token_ids)

    for t in range(len(prompt_ids), len(token_ids)):
        trigram = token_ids[t - 2 : t + 1]
        earlier = [token_ids[s - 2 : s + 1] for s in range(2, t)]
        assert trigram not in earlier, f"repeated trigram at {t}: {trigram}"
