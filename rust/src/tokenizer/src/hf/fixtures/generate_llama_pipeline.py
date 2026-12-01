# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regenerate `llama_pipeline.txt` from the Llama tokenizers of Transformers.

The Rust test `llama_pipeline::tests::encodes_and_decodes_like_transformers` builds the
same tiny vocabulary in the layout of a legacy `tokenizer.json` and must reproduce this
output. The expected values in the checked-in file were produced with Transformers
5.24.1.

    python generate_llama_pipeline.py > llama_pipeline.txt
"""

import json

from transformers import CodeLlamaTokenizer, LlamaTokenizer

VOCAB = [
    "<unk>",
    "<s>",
    "</s>",
    "<0x0A>",
    "▁",
    "h",
    "e",
    "l",
    "o",
    "w",
    "r",
    "d",
    "he",
    "ll",
    "hell",
    "hello",
    "wo",
    "rl",
    "worl",
    "world",
    "▁hello",
    "▁world",
]
MERGES = [
    ("h", "e"),
    ("l", "l"),
    ("he", "ll"),
    ("hell", "o"),
    ("w", "o"),
    ("r", "l"),
    ("wo", "rl"),
    ("worl", "d"),
    ("▁", "hello"),
    ("▁", "world"),
]
TEXTS = [
    "hello world",
    "hello</s>world",
    "hello</s>\nworld",
    "<s>hello</s><s>world",
    " hello",
    "hello </s> world",
]
CASES = [
    (
        "llama(legacy=false, add_prefix_space=true)",
        LlamaTokenizer,
        {"legacy": False, "add_prefix_space": True},
    ),
    (
        "llama(legacy=true, add_prefix_space=true)",
        LlamaTokenizer,
        {"legacy": True, "add_prefix_space": True},
    ),
    (
        "llama(legacy=false, add_prefix_space=false)",
        LlamaTokenizer,
        {"legacy": False, "add_prefix_space": False},
    ),
    (
        "code_llama(add_prefix_space=true)",
        CodeLlamaTokenizer,
        {"add_prefix_space": True},
    ),
    (
        "code_llama(add_prefix_space=false)",
        CodeLlamaTokenizer,
        {"add_prefix_space": False},
    ),
]


def dumps(value: str | list[str]) -> str:
    return json.dumps(value, ensure_ascii=False)


def main() -> None:
    vocab = {token: token_id for token_id, token in enumerate(VOCAB)}
    for name, tokenizer_class, options in CASES:
        tokenizer = tokenizer_class(vocab=vocab, merges=MERGES, **options)
        print(name)
        for text in TEXTS:
            ids = tokenizer.encode(text, add_special_tokens=False)
            print(f"  {dumps(text)} -> {dumps(tokenizer.convert_ids_to_tokens(ids))}")
        ids = tokenizer.encode(TEXTS[2], add_special_tokens=False)
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        print(f"  decode: {dumps(decoded)}")


if __name__ == "__main__":
    main()
