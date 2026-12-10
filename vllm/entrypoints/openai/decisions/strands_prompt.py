# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prompt of Strands Decider models ("strands-chat"), as the reference
runtime's `strands_decider.core.prompt` renders it.

Each question is its own prompt: the state part, which every question of a
request shares and which is the PrefixLM prefix, then the question part. Gemma
4's chat turn is written out rather than taken from the chat template, since
some sizes' templates add an empty thought channel that the model was not
trained with.
"""

import json
from itertools import groupby
from typing import Any

from tokenizers import Tokenizer


class Control(str):
    """A control token, encoded by its id. Every other string in a prompt is
    text, encoded with special-token matching off."""


BOS, TURN_OPEN, TURN_CLOSE = Control("<bos>"), Control("<|turn>"), Control("<turn|>")
#: One placeholder per image. Gemma 4's processor replaces it with `<|image>`,
#: one soft token per pooled patch and `<image|>`.
IMAGE = Control("<|image|>")

HEADERS = {
    "noul": "Decide whether the statement is true of the state.",
    "choice": "Select exactly one option.",
    "score": "Rate the state against the ordered levels below (lowest first).",
}
#: What a noul's options say when its criteria do not describe them, in code
#: order: false, then true.
NOUL_DEFAULTS = {
    "false": "the statement does not hold for this state",
    "true": "the statement holds for this state",
}


def render_content(content: Any) -> str:
    """A string stripped, and structured content as indented JSON."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    return json.dumps(content, indent=2, ensure_ascii=False)


def state_part(state: str, num_images: int) -> list[str]:
    return [
        BOS, TURN_OPEN, "user\n<state>\n",
        *[p for _ in range(num_images) for p in (IMAGE, "\n")],
        f"{state}\n" if state else "",
        "</state>\n",
    ]  # fmt: skip


def option_line(code: str, name: str, description: str) -> str:
    # Each on one line.
    name, description = " ".join(name.split()), " ".join(description.split())
    return (
        f"{code}."
        + (f" {name}" if name else "")
        + (f" — {description}" if description else "")
        + "\n"
    )


def question_part(kind: str, instructions: str, options: list[str]) -> list[str]:
    return [
        f'<question type="{kind}">\n{HEADERS[kind]}\n',
        f"{instructions}\n" if instructions else "",
        "<options>\n", *options, "</options>\n",
        "Answer with the code of one option.\n</question>",
        TURN_CLOSE, "\n", TURN_OPEN, "model\n",
    ]  # fmt: skip


def encode(tokenizer: Tokenizer, prompt: list[str]) -> list[int]:
    """Control tokens by id, and each run of text as one encode. `tokenizer`
    encodes with special-token matching off, so request text that spells a
    control token stays text."""
    ids: list[int] = []
    for is_control, run in groupby(prompt, key=lambda p: isinstance(p, Control)):
        if is_control:
            ids += [tokenizer.token_to_id(c) for c in run]
        else:
            ids += tokenizer.encode("".join(run), add_special_tokens=False).ids
    return ids
