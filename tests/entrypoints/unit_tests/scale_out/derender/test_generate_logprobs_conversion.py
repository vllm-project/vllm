# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the generate -> OpenAI logprob conversion in derender.

These exercise `_resolve_logprobs` directly. A stub tokenizer covers the
byte-fallback correction path; a real SentencePiece tokenizer covers the
leading-space restoration.
"""

from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    GenerateLogProb,
    GenerateLogProbs,
    GenerateLogProbsContent,
)
from vllm.renderers.online_derenderer import (
    _convert_chat_logprobs_to_completion_logprobs,
    _resolve_logprobs,
)
from vllm.tokenizers import get_tokenizer
from vllm.tokenizers.detokenizer_utils import convert_ids_list_to_tokens

# A two-byte character split across two byte-fallback tokens: neither decodes
# to anything printable on its own, but the pair decodes to "é".
FIRST_BYTE = 10
SECOND_BYTE = 11
PLAIN = 12

VOCAB = {FIRST_BYTE: "<0xC3>", SECOND_BYTE: "<0xA9>", PLAIN: "ok"}


class _StubTokenizer:
    """Decodes byte-fallback tokens only when both halves are present."""

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str | None]:
        return [VOCAB.get(i) for i in ids]

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return self.decode([k for t in tokens for k, v in VOCAB.items() if v == t])

    def decode(self, ids: list[int], **kwargs) -> str:
        out = ""
        i = 0
        while i < len(ids):
            if ids[i] == FIRST_BYTE and i + 1 < len(ids) and ids[i + 1] == SECOND_BYTE:
                out += "é"
                i += 2
            elif ids[i] in (FIRST_BYTE, SECOND_BYTE):
                out += "�"
                i += 1
            else:
                out += VOCAB.get(ids[i], "")
                i += 1
        return out


def test_token_ids_are_decoded_with_bytes_and_order_preserved():
    logprobs = GenerateLogProbs(
        content=[
            GenerateLogProbsContent(
                token_id=PLAIN,
                logprob=-0.5,
                rank=1,
                top_logprobs=[
                    GenerateLogProb(token_id=PLAIN, logprob=-0.5, rank=1),
                    GenerateLogProb(token_id=FIRST_BYTE, logprob=-2.0, rank=2),
                ],
            )
        ]
    )

    resolved = _resolve_logprobs(logprobs, _StubTokenizer())

    assert resolved.content is not None
    entry = resolved.content[0]
    assert entry.token == "ok"
    assert entry.logprob == -0.5
    assert entry.bytes == list(b"ok")
    # Rank order survives the conversion (the OpenAI shape has no rank field).
    assert [t.logprob for t in entry.top_logprobs] == [-0.5, -2.0]
    assert entry.top_logprobs[0].token == "ok"


def test_byte_fallback_second_half_uses_preceding_token_as_context():
    """U+FFFD correction needs the preceding sampled ids, which the integer
    shape carries directly (no placeholder parsing)."""
    logprobs = GenerateLogProbs(
        content=[
            GenerateLogProbsContent(token_id=FIRST_BYTE, logprob=-0.1),
            GenerateLogProbsContent(token_id=SECOND_BYTE, logprob=-0.2),
        ]
    )

    resolved = _resolve_logprobs(logprobs, _StubTokenizer())

    assert resolved.content is not None
    # The first half has no preceding context to repair it with, so it stays
    # empty (existing `_correct_decoded_token` behaviour). The second resolves
    # to the complete character once the first is used as context.
    assert resolved.content[0].token == ""
    assert resolved.content[0].bytes == []
    assert resolved.content[1].token == "é"
    assert resolved.content[1].bytes == list("é".encode())


def test_content_none_is_not_an_error():
    resolved = _resolve_logprobs(GenerateLogProbs(), _StubTokenizer())
    assert resolved.content is None


def test_repeated_byte_fragment_uses_the_context_at_each_position():
    tokenizer = get_tokenizer("Qwen/Qwen3-0.6B")
    # The same trailing byte (0xA9) completes both é and ©.
    ids = tokenizer.convert_tokens_to_ids(["Ã", "©", "Â", "©"])
    rows = [
        GenerateLogProbsContent(
            token_id=tid,
            logprob=-0.1,
            top_logprobs=[GenerateLogProb(token_id=tid, logprob=-0.1)],
        )
        for tid in ids
    ]
    resolved = _resolve_logprobs(GenerateLogProbs(content=rows), tokenizer)
    assert resolved.content is not None
    for entry, text in zip(resolved.content, ["", "é", "", "©"], strict=True):
        (top,) = entry.top_logprobs
        assert (
            (entry.token, entry.bytes)
            == (top.token, top.bytes)
            == (text, list(text.encode()))
        )


def test_wide_top_logprobs_preserve_order_across_decode_batches():
    tokenizer = get_tokenizer("Qwen/Qwen3-0.6B")
    ids = list(range(1000, 5200))
    expected = convert_ids_list_to_tokens(tokenizer, ids)
    row = GenerateLogProbsContent(
        token_id=ids[0],
        logprob=-0.1,
        top_logprobs=[GenerateLogProb(token_id=tid, logprob=-0.1) for tid in ids],
    )
    resolved = _resolve_logprobs(GenerateLogProbs(content=[row]), tokenizer)
    assert resolved.content is not None
    # With no preceding tokens, incomplete byte sequences resolve to "".
    assert [t.token for t in resolved.content[0].top_logprobs] == [
        "" if text.endswith("�") else text for text in expected
    ]


def test_sentencepiece_leading_space_matches_engine():
    """`▁true` and `true` are distinct tokens and must stay distinct: the
    strings match the engine's per-token detokenization (leading space
    restored), so `/v1/completions/derender` top_logprobs keys do not collide.
    Regression test for #59241."""
    tokenizer = get_tokenizer("vllm/tiny-random-LlamaForCausalLM")
    spaced = tokenizer.convert_tokens_to_ids("▁true")
    bare = tokenizer.convert_tokens_to_ids("true")
    assert spaced != bare
    logprobs = GenerateLogProbs(
        content=[
            GenerateLogProbsContent(
                token_id=spaced,
                logprob=-0.5,
                rank=1,
                top_logprobs=[
                    GenerateLogProb(token_id=spaced, logprob=-0.5, rank=1),
                    GenerateLogProb(token_id=bare, logprob=-1.5, rank=2),
                ],
            )
        ]
    )

    resolved = _resolve_logprobs(logprobs, tokenizer)

    assert resolved.content is not None
    entry = resolved.content[0]
    assert entry.token == " true"
    assert entry.bytes == list(b" true")
    assert [t.token for t in entry.top_logprobs] == convert_ids_list_to_tokens(
        tokenizer, [spaced, bare]
    )
    completion = _convert_chat_logprobs_to_completion_logprobs(resolved, logprobs)
    assert completion.top_logprobs == [{" true": -0.5, "true": -1.5}]


def test_unknown_top_id_does_not_shift_the_other_candidates():
    """An id with no vocab entry becomes an empty token without shifting its peers."""
    unknown = 99
    logprobs = GenerateLogProbs(
        content=[
            GenerateLogProbsContent(
                token_id=PLAIN,
                logprob=-0.5,
                rank=1,
                top_logprobs=[
                    GenerateLogProb(token_id=unknown, logprob=-1.0, rank=1),
                    GenerateLogProb(token_id=PLAIN, logprob=-0.5, rank=2),
                ],
            )
        ]
    )

    resolved = _resolve_logprobs(logprobs, _StubTokenizer())

    assert resolved.content is not None
    entry = resolved.content[0]
    assert entry.token == "ok"
    assert [(t.token, t.bytes) for t in entry.top_logprobs] == [
        ("", None),
        ("ok", list(b"ok")),
    ]


def test_token_id_placeholders_preserve_sampled_and_top_logprobs():
    logprobs = GenerateLogProbs(
        content=[
            GenerateLogProbsContent(
                token_id=SECOND_BYTE,
                logprob=-0.5,
                top_logprobs=[
                    GenerateLogProb(token_id=FIRST_BYTE, logprob=-1.5),
                ],
            )
        ]
    )
    resolved = _resolve_logprobs(
        logprobs, _StubTokenizer(), return_tokens_as_token_ids=True
    )
    assert resolved.content is not None
    entry = resolved.content[0]
    assert (entry.token, entry.bytes, entry.logprob) == ("token_id:11", None, -0.5)
    assert [(top.token, top.bytes, top.logprob) for top in entry.top_logprobs] == [
        ("token_id:10", None, -1.5)
    ]
