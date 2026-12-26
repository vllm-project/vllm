# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompts of Qwen-Audio-Jev audio decision models.

Mirrors `qwen_audio_jev.protocol` and `hf/processing_jev.py` of
https://github.com/QwenAudio/Qwen-Audio-Jev (MIT). A prompt holds one question:
a system turn with the request as compact JSON, then a user turn with
`<|audio_start|><|audio_pad|><|audio_end|>` per audio and `<decide>`. The
model's processor expands each `<|audio_pad|>`. Streaming is not supported.
"""

import json
from collections.abc import Sequence
from typing import Any

from vllm.tokenizers import TokenizerLike

SYSTEM_PROMPT = (
    "You are an audio decision model. Base each answer on the supplied audio."
)
MODEL_NAME = "qwen-audio-jev"
DECIDE = "<decide>"
DECIDE_STREAMING = "<decide_streaming>"
AUDIO_START, AUDIO_PAD, AUDIO_END = "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>"
#: Tokens that would change the prompt's structure if a request carried them.
RESERVED = (
    DECIDE,
    DECIDE_STREAMING,
    AUDIO_START,
    AUDIO_PAD,
    AUDIO_END,
    "<|im_start|>",
    "<|im_end|>",
)
AUDIO_ROLES = frozenset({"input", "reference", "comparison"})
#: What a noul question's sides mean when the request does not say.
NOUL_CRITERIA = {
    "true": "The proposition in the question is true.",
    "false": "The proposition in the question is false.",
}


def question_criteria(task: str, criteria: Any) -> Any:
    """The criteria as the prompt writes them. `criteria` is a choice's
    `{name: description | None}`, a noul's `{"true", "false"}` descriptions or
    None, or a score's ordered level names."""
    if task == "noul" and criteria is None:
        return dict(NOUL_CRITERIA)
    return criteria


def request_text(
    audios: Sequence[dict[str, str]], qid: str, question: dict[str, Any]
) -> str:
    """The request in the system turn. `question` holds `type`,
    `instructions` and the prompt's `criteria`."""
    request = {
        "state": {"audio": list(audios)},
        "model": MODEL_NAME,
        "questions": {qid: question},
    }
    text = json.dumps(
        request, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    if found := [token for token in RESERVED if token in text]:
        raise ValueError(
            f"the request must not contain the model's decision tokens {found}"
        )
    return text


def prompt_ids(tokenizer: TokenizerLike, text: str, num_audios: int) -> list[int]:
    """The prompt's token ids, with one `<|audio_pad|>` per audio."""

    def encode(s: str) -> list[int]:
        return tokenizer.encode(s, add_special_tokens=False)

    pad = tokenizer.get_vocab()[AUDIO_PAD]
    ids = encode(f"<|im_start|>system\n{SYSTEM_PROMPT}\n\n{text}<|im_end|>\n")
    ids += encode("<|im_start|>user\n")
    for n in range(num_audios):
        ids += encode(AUDIO_START if n == 0 else AUDIO_END + AUDIO_START)
        ids.append(pad)
    return ids + encode(AUDIO_END + DECIDE)
