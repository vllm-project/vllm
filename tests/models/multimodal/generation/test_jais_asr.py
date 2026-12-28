# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Jais-ASR must reproduce the transcript of its reference HF implementation.

The transcript is pinned because the checkpoint's remote modeling code does not
generate correctly on the Transformers version that vLLM tests against.
"""

from vllm.assets.audio import AudioAsset

from ....conftest import VllmRunner

PROMPT = (
    "<|ifm|im_start|>user\n<|ifm|audio|><|ifm|im_end|>"
    "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>"
)
HF_TRANSCRIPT = (
    "[en] The first words I spoke in the regional congress. A little piece of "
    "practical poetry. Mary had a little lamb, it bleats quite as slow, and "
    "everywhere that Mary went the lamb was sure to go."
)


def test_transcript_matches_hf(vllm_runner: type[VllmRunner]):
    audio, sample_rate = AudioAsset("mary_had_lamb").audio_and_sample_rate
    # A second clip of another length checks that clips stay separate when batched.
    audios = [(audio, sample_rate), (audio[: 3 * int(sample_rate)], sample_rate)]
    with vllm_runner(
        "IFM/Jais-ASR",
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=2,
        limit_mm_per_prompt={"audio": 1},
    ) as model:
        outputs = model.generate_greedy_logprobs(
            [PROMPT] * len(audios), max_tokens=96, num_logprobs=1, audios=audios
        )

    texts = [text for _, text, _ in outputs]
    assert texts[0] == HF_TRANSCRIPT
    assert texts[1].startswith("[en] The first words I spoke")
