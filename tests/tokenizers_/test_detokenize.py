# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Generator
from typing import Any, cast

import pybase64 as base64
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models
from transformers import AutoTokenizer, PythonBackend, TokenizersBackend
from transformers.convert_slow_tokenizer import bytes_to_unicode

from vllm.sampling_params import SamplingParams
from vllm.tokenizers.detokenizer_utils import (
    _convert_tokens_to_string_with_added_encoders,
    convert_ids_list_to_tokens,
    convert_prompt_ids_to_tokens,
    decode_token_ids_with_offsets,
    detokenize_incrementally,
)
from vllm.tokenizers.hf import (
    batch_decode_singleton_tokens,
    get_cached_tokenizer,
    maybe_make_thread_pool,
)
from vllm.tokenizers.kimi_audio import KimiAudioTokenizer
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.tokenizers.protocol import TokenizerLike
from vllm.transformers_utils.repo_utils import with_retry
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import (
    FastIncrementalDetokenizer,
    IncrementalDetokenizer,
    SlowIncrementalDetokenizer,
)

SPECIAL_TOKS_TRUTH = [
    "Some text with adjacent special tokens                <|padding|><|padding|><fim_prefix><fim_middle><fim_suffix>other text<fim_pad>",  # noqa
]

TRUTH = [
    "Hello here, this is a simple test",
    "vLLM is a high-throughput and memory-efficient inference and serving engine for LLMs. It is designed to be used in production environments, where inference and serving",  # noqa
    "我很感谢你的热情",
    # Burmese text triggers an edge-case for Mistral's V3-Tekken tokenizer (eg.
    # for mistralai/Pixtral-12B-2409) where tokens may map to bytes with
    # incomplete UTF-8 characters
    # see https://github.com/vllm-project/vllm/pull/9625
    "ပုံပြင်လေးပြောပြပါ်",
] + SPECIAL_TOKS_TRUTH

TOKENIZERS = [
    "facebook/opt-125m",
    "openai-community/gpt2",
    "bigcode/tiny_starcoder_py",
    "EleutherAI/gpt-j-6b",
    "EleutherAI/pythia-70m",
    "bigscience/bloom-560m",
    "tiiuae/falcon-7b",
    "meta-llama/Llama-3.2-1B-Instruct",
    "codellama/CodeLlama-7b-hf",
    "mistralai/Pixtral-12B-2409",
]


def _byte_tokenizer(byte_fallback=False):
    pieces = (
        [f"<0x{b:02X}>" for b in range(256)]
        if byte_fallback
        else [bytes_to_unicode()[b] for b in range(256)]
    )
    backend = Tokenizer(
        models.BPE(vocab={p: i for i, p in enumerate(pieces)}, merges=[])
    )
    backend.decoder = (
        decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
        if byte_fallback
        else decoders.ByteLevel()
    )
    return TokenizersBackend(tokenizer_object=backend)


@pytest.mark.parametrize(
    "byte_fallback,wrap_bytelevel",
    [(False, False), (False, True), (True, False)],
    ids=["bytelevel", "bytelevel-fuse", "fallback"],
)
@pytest.mark.parametrize(
    "raw,expected,starts",
    [
        (b"\xc3\xa9x", "éx", [0, 0, 1]),
        (b"\xf0\x90\x8d\x88x", "𐍈x", [0, 0, 0, 0, 1]),
        (b"\xef\xbf\xbdx", "�x", [0, 0, 0, 1]),
        (b"x\xc3\xa9", "xé", [0, 1, 1]),
        (b"", "", []),
    ],
)
def test_decode_offsets_for_split_unicode(
    byte_fallback, wrap_bytelevel, raw, expected, starts
):
    tokenizer = _byte_tokenizer(byte_fallback)
    if wrap_bytelevel:
        backend = tokenizer.backend_tokenizer
        backend.decoder = decoders.Sequence([backend.decoder, decoders.Fuse()])
    ids = list(raw)
    assert tokenizer.decode(ids) == expected
    assert decode_token_ids_with_offsets(tokenizer, ids) == (expected, starts)


def test_decode_offsets_preserve_added_tokens_and_special_slots():
    tokenizer = _byte_tokenizer()
    tokenizer.add_tokens([AddedToken("🦄")])
    tokenizer.add_special_tokens({"bos_token": "<s>", "eos_token": "</s>"})
    added = tokenizer.convert_tokens_to_ids("🦄")
    ids = [tokenizer.bos_token_id, 195, 169, added, 120, tokenizer.eos_token_id]
    assert tokenizer.decode(ids, skip_special_tokens=True) == "é🦄x"
    assert decode_token_ids_with_offsets(tokenizer, ids, skip_special_tokens=True) == (
        "é🦄x",
        [0, 0, 0, 1, 2, 3],
    )


@pytest.mark.parametrize("bpe", [False, True])
@pytest.mark.parametrize(
    "cleanup,force_bpe", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("pooled", [False, True])
def test_batch_decode_singleton_tokens_preserves_hf_policies(
    bpe, cleanup, force_bpe, pooled
):
    backend = (
        _byte_tokenizer().backend_tokenizer
        if bpe
        else Tokenizer(models.WordLevel({"é": 0, " .": 1}))
    )
    bpe_option = (
        "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output"
    )
    tokenizer = TokenizersBackend(
        tokenizer_object=backend,
        clean_up_tokenization_spaces=cleanup,
        **{bpe_option: force_bpe},
    )
    tokenizer.add_tokens([AddedToken(" .")])
    tokenizer.add_special_tokens({"bos_token": "<s>"})
    ids = [*tokenizer.get_vocab().values()]
    expected = [tokenizer.decode([token_id]) for token_id in ids]
    tokenizer = get_cached_tokenizer(tokenizer)
    if pooled:
        tokenizer = maybe_make_thread_pool(tokenizer)
    assert batch_decode_singleton_tokens(tokenizer, ids) == expected


def test_decode_offsets_leave_unknown_decoder_unsupported():
    backend = Tokenizer(models.WordPiece(vocab={"[UNK]": 0, "x": 1}))
    backend.decoder = decoders.WordPiece()
    tokenizer = TokenizersBackend(tokenizer_object=backend)
    assert decode_token_ids_with_offsets(tokenizer, [1]) is None


@pytest.mark.parametrize("byte_fallback", [False, True])
def test_decode_offsets_respect_invalid_byte_runs(byte_fallback):
    tokenizer = _byte_tokenizer(byte_fallback)
    ids = [0xE4, 0xBD]
    expected = "��" if byte_fallback else "�"
    starts = [0, 1] if byte_fallback else [0, 0]
    assert tokenizer.decode(ids) == expected
    assert decode_token_ids_with_offsets(tokenizer, ids) == (expected, starts)


@pytest.mark.parametrize("skip_special_tokens", [False, True])
@pytest.mark.parametrize(
    "raw,text,starts",
    [
        (b"\xf0\x90\x8d\x88x", "𐍈x", [0, 0, 0, 0, 1]),
        (b"\xef\xbf\xbdx", "�x", [0, 0, 0, 1]),
        (b"\xe4\xbd", "�", [0, 0]),
        (b"", "", []),
    ],
)
def test_decode_offsets_kimi_audio(tmp_path, raw, text, starts, skip_special_tokens):
    prefix, suffix = "<|im_kimia_user_msg_start|>", "<|im_kimia_assistant_msg_start|>"
    (tmp_path / "tiktoken.model").write_text(
        "".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256))
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": {
                    "151670": {"content": prefix},
                    "151671": {"content": suffix},
                }
            }
        )
    )
    tokenizer = KimiAudioTokenizer.from_pretrained(tmp_path)
    ids = [151670, *raw, 151671]
    if skip_special_tokens:
        expected = text, [0, *starts, len(text)]
    else:
        expected = (
            prefix + text + suffix,
            [0, *(len(prefix) + start for start in starts), len(prefix) + len(text)],
        )
    assert tokenizer.decode(ids, skip_special_tokens=skip_special_tokens) == expected[0]
    assert (
        decode_token_ids_with_offsets(
            tokenizer, ids, skip_special_tokens=skip_special_tokens
        )
        == expected
    )


def _run_incremental_decode(
    tokenizer,
    all_input_ids,
    skip_special_tokens: bool,
    starting_index: int,
    spaces_between_special_tokens: bool = True,
    fast: bool | None = None,
):
    prompt_token_ids = all_input_ids[:starting_index]

    params = SamplingParams(
        skip_special_tokens=skip_special_tokens,
        spaces_between_special_tokens=spaces_between_special_tokens,
    )
    request = EngineCoreRequest(
        request_id="",
        prompt_token_ids=prompt_token_ids,
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )

    if fast is None:
        detokenizer = IncrementalDetokenizer.from_new_request(tokenizer, request)
    elif fast:
        detokenizer = FastIncrementalDetokenizer(tokenizer, request)
    else:
        detokenizer = SlowIncrementalDetokenizer(tokenizer, request)

    output_text = ""
    for i, token_id in enumerate(all_input_ids[starting_index:]):
        detokenizer.update([token_id], False)
        finished = i == len(all_input_ids) - 1
        output_text += detokenizer.get_next_output_text(finished, delta=True)

    return output_text, detokenizer.output_token_ids


@pytest.fixture
def tokenizer(tokenizer_name):
    return with_retry(
        lambda: (
            MistralTokenizer.from_pretrained(tokenizer_name)
            if "mistral" in tokenizer_name
            else AutoTokenizer.from_pretrained(tokenizer_name)
        ),
        log_msg=f"Error loading tokenizer {tokenizer_name}",
    )


@pytest.mark.parametrize(
    "tokenizer_name", ["openai-community/gpt2", "mistralai/Pixtral-12B-2409"]
)
def test_slow_decode_long_history_preserves_text_and_token_ids(tokenizer):
    truth = "A map.  我很感谢你的热情 🙂🌶️\n" * 32
    ids = tokenizer.encode(truth, add_special_tokens=False)
    text, output_ids = _run_incremental_decode(
        tokenizer, ids, skip_special_tokens=True, starting_index=0, fast=False
    )
    assert text == tokenizer.decode(ids, skip_special_tokens=True)
    assert output_ids == ids


@pytest.mark.parametrize(
    "tokenizer_name", ["openai-community/gpt2", "mistralai/Pixtral-12B-2409"]
)
def test_first_incremental_decode_returns_the_prompt_window(tokenizer):
    ids = tokenizer.encode("A map in a library. " * 8, add_special_tokens=False)
    prompt_tokens, _, _ = convert_prompt_ids_to_tokens(
        tokenizer, ids[:-1], skip_special_tokens=True
    )
    new_token = tokenizer.convert_ids_to_tokens([ids[-1]], skip_special_tokens=True)
    tokens, _, _, _ = detokenize_incrementally(
        tokenizer, ids, None, 0, 0, skip_special_tokens=True
    )
    assert tokens == prompt_tokens + new_token


@pytest.mark.parametrize(
    "tokenizer_name", ["openai-community/gpt2", "mistralai/Pixtral-12B-2409"]
)
def test_incremental_decode_past_the_window_emits_no_text(tokenizer):
    ids = tokenizer.encode("A map in a library.", add_special_tokens=False)
    tokens = tokenizer.convert_ids_to_tokens(ids[:-1], skip_special_tokens=True)
    offset = len(tokens) + 1
    _, text, prefix_offset, read_offset = detokenize_incrementally(
        tokenizer, ids, tokens, offset, offset, skip_special_tokens=True
    )
    assert text == ""
    assert (prefix_offset, read_offset) == (offset, offset)


@pytest.mark.parametrize("tokenizer_name", ["mistralai/Pixtral-12B-2409"])
@pytest.mark.parametrize(
    "truth",
    [
        # Burmese text triggers an edge-case where tokens may map to bytes with
        # incomplete UTF-8 characters
        "ပုံပြင်လေးပြောပြပါ",
        # Using "URGENCY" since "CY" has token id 130282
        "URGENCY🌶️",
        # Characters encoded as raw bytes by Tekken (emoji, CJK)
        # See https://github.com/vllm-project/vllm/issues/67755
        "Hi 🤖 数学 ok",
    ],
)
@pytest.mark.parametrize("skip_special_tokens", [True, False])
def test_mistral_edge_case(tokenizer, truth, skip_special_tokens):
    """Test for a specific edge cases with V3-Tekken MistralTokenizer.

    See https://github.com/vllm-project/vllm/pull/9625
        https://github.com/vllm-project/vllm/issues/67755
    """
    starting_index = 0
    all_input_ids = tokenizer(truth, add_special_tokens=False).input_ids

    decoded_text, out_ids = _run_incremental_decode(
        tokenizer,
        all_input_ids,
        skip_special_tokens=skip_special_tokens,
        starting_index=starting_index,
    )
    assert decoded_text == truth
    assert out_ids == all_input_ids[starting_index:]


@pytest.fixture
def skip_special_tokens(request, tokenizer_name) -> Generator[bool, Any, None]:
    if "mistral" in tokenizer_name:
        yield (
            True
            if request.param
            else pytest.skip("mistral doesn't support skip_special_tokens=False")
        )
    else:
        yield bool(request.param)


@pytest.mark.parametrize("truth", TRUTH)
@pytest.mark.parametrize("with_prompt", [True, False])
@pytest.mark.parametrize("tokenizer_name", TOKENIZERS)
@pytest.mark.parametrize("skip_special_tokens", (True, False), indirect=True)
@pytest.mark.parametrize("spaces_between_special_tokens", (True, False))
@pytest.mark.parametrize("fast", (True, False))
def test_decode_streaming(
    tokenizer,
    truth,
    with_prompt,
    skip_special_tokens,
    spaces_between_special_tokens,
    fast,
):
    if fast and not isinstance(tokenizer, TokenizersBackend):
        pytest.skip()

    if skip_special_tokens and not spaces_between_special_tokens:
        pytest.skip()

    if not fast and isinstance(tokenizer, TokenizersBackend):
        # Fix up inconsistency in fast/slow tokenizer behaviour.
        tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    at
                    for at in tokenizer._tokenizer.get_added_tokens_decoder().values()
                    if at.special
                ]
            }
        )

    extra_decode_args = (
        {}
        if not isinstance(tokenizer, PythonBackend)
        else {"spaces_between_special_tokens": spaces_between_special_tokens}
    )

    truth_tokens = tokenizer(truth, add_special_tokens=False).input_ids
    if tokenizer.bos_token_id is not None:
        truth_tokens.insert(0, tokenizer.bos_token_id)
    truth_tokens.append(tokenizer.eos_token_id)

    new_truth = tokenizer.decode(
        truth_tokens, skip_special_tokens=skip_special_tokens, **extra_decode_args
    )

    if with_prompt:
        num_prompt_tokens = len(
            tokenizer(truth[: len(truth) // 2], add_special_tokens=False).input_ids
        )
        if tokenizer.bos_token_id is not None:
            num_prompt_tokens += 1

        prompt_input_ids = truth_tokens[:num_prompt_tokens]
        generated_input_ids = truth_tokens[num_prompt_tokens:]
        all_input_ids = prompt_input_ids + generated_input_ids
        starting_index = len(prompt_input_ids)
        prompt = tokenizer.decode(
            prompt_input_ids,
            skip_special_tokens=skip_special_tokens,
            **extra_decode_args,
        )

        generated = new_truth[len(prompt) :]
    else:
        generated = new_truth
        starting_index = 0
        all_input_ids = truth_tokens

    decoded_text, out_ids = _run_incremental_decode(
        tokenizer,
        all_input_ids,
        skip_special_tokens=skip_special_tokens,
        starting_index=starting_index,
        spaces_between_special_tokens=spaces_between_special_tokens,
        fast=fast,
    )

    assert decoded_text == generated
    assert out_ids == all_input_ids[starting_index:]


@pytest.mark.parametrize("tokenizer_name", TOKENIZERS)
@pytest.mark.parametrize("fast", (True, False))
def test_oov_decode(tokenizer, fast):
    if fast and not isinstance(tokenizer, TokenizersBackend):
        pytest.skip()

    decoded_text, out_ids = _run_incremental_decode(
        tokenizer,
        [len(tokenizer)],
        skip_special_tokens=True,
        starting_index=0,
        spaces_between_special_tokens=True,
        fast=fast,
    )

    assert decoded_text == ""
    assert out_ids == [len(tokenizer)]


# ---------- convert_ids_list_to_tokens collision tests ----------


class _MockBackend:
    """Fake backend_tokenizer that exposes pre_tokenizer config."""

    def __init__(self, pre_tokenizer_type, replacement=None):
        pre: dict = {"type": pre_tokenizer_type}
        if replacement is not None:
            pre["replacement"] = replacement
        self._config = json.dumps({"pre_tokenizer": pre})

    def to_str(self):
        return self._config


class _MockTokenizer:
    """Minimal tokenizer mock for testing convert_ids_list_to_tokens."""

    def __init__(
        self,
        raw_tokens: dict[int, str],
        decoded_tokens: dict[int, str],
        pre_tokenizer_type: str = "Metaspace",
        replacement: str | None = "▁",
    ):
        self._raw = raw_tokens
        self._decoded = decoded_tokens
        self.backend_tokenizer = _MockBackend(pre_tokenizer_type, replacement)

    def convert_ids_to_tokens(
        self, ids: list[int], skip_special_tokens: bool = False
    ) -> list[str]:
        return [self._raw[tid] for tid in ids]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._decoded[tid] for tid in ids)


def _mock_tokenizer(
    raw_tokens: dict[int, str],
    decoded_tokens: dict[int, str],
    pre_tokenizer_type: str = "Metaspace",
    replacement: str | None = "▁",
) -> TokenizerLike:
    return cast(
        TokenizerLike,
        _MockTokenizer(
            raw_tokens=raw_tokens,
            decoded_tokens=decoded_tokens,
            pre_tokenizer_type=pre_tokenizer_type,
            replacement=replacement,
        ),
    )


def test_sentencepiece_leading_space_preserved():
    """▁true and true must produce distinct strings."""
    tok = _mock_tokenizer(
        raw_tokens={0: "▁true", 1: "true", 2: "▁false", 3: "false"},
        decoded_tokens={0: "true", 1: "true", 2: "false", 3: "false"},
    )
    result = convert_ids_list_to_tokens(tok, [0, 1, 2, 3])
    assert result == [" true", "true", " false", "false"]

    # No dict collision when used as top_logprobs keys
    logprobs = dict(zip(result, [-0.1, -0.2, -0.3, -0.4]))
    assert len(logprobs) == 4


def test_whitespace_run_tokens_stay_distinct():
    """▁, ▁▁, ▁▁▁ must produce different-length space strings."""
    tok = _mock_tokenizer(
        raw_tokens={0: "▁", 1: "▁▁", 2: "▁▁▁"},
        decoded_tokens={0: "", 1: " ", 2: "  "},
    )
    result = convert_ids_list_to_tokens(tok, [0, 1, 2])
    assert result == [" ", "  ", "   "]


def test_bpe_leading_space_already_preserved():
    """GPT-2 BPE: Ġtrue already decodes to ' true', no fix needed."""
    tok = _mock_tokenizer(
        raw_tokens={0: "Ġtrue", 1: "true"},
        decoded_tokens={0: " true", 1: "true"},
        pre_tokenizer_type="ByteLevel",
        replacement=None,
    )
    result = convert_ids_list_to_tokens(tok, [0, 1])
    assert result == [" true", "true"]


def test_logprobs_count_stable_across_k():
    """logprobs=4 and logprobs=10 must return 4 and 10 entries."""
    tok = _mock_tokenizer(
        raw_tokens={
            0: "▁true",
            1: "a",
            2: "b",
            3: "c",
            4: "true",
            5: "d",
            6: "e",
            7: "f",
            8: "g",
            9: "h",
        },
        decoded_tokens={
            0: "true",
            1: "a",
            2: "b",
            3: "c",
            4: "true",
            5: "d",
            6: "e",
            7: "f",
            8: "g",
            9: "h",
        },
    )
    ids = list(range(10))
    lps = [-0.1 * (i + 1) for i in range(10)]

    tokens4 = convert_ids_list_to_tokens(tok, ids[:4])
    top4 = dict(zip(tokens4, lps[:4]))

    tokens10 = convert_ids_list_to_tokens(tok, ids)
    top10 = dict(zip(tokens10, lps))

    assert len(top4) == 4
    assert len(top10) == 10
    assert top4[" true"] == top10[" true"]


class _CountingSlowTokenizer(PythonBackend):
    def __init__(self, vocab: dict[str, int], **kwargs):
        self._vocab = dict(vocab)
        self._inv_vocab = {v: k for k, v in self._vocab.items()}
        self.added_vocab_calls = 0
        self.special_tokens_calls = 0
        super().__init__(**kwargs)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab, **self.added_tokens_encoder)

    def get_added_vocab(self) -> dict[str, int]:
        self.added_vocab_calls += 1
        return super().get_added_vocab()

    @property
    def all_special_tokens(self) -> list[str]:
        self.special_tokens_calls += 1
        return super().all_special_tokens

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        return text.split()

    def _convert_token_to_id(self, token: str) -> int:
        return self._vocab.get(token, 0)

    def _convert_id_to_token(self, index: int) -> str:
        return self._inv_vocab.get(index, "<unk>")

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens).replace("▁", " ")

    def save_vocabulary(self, save_directory: str, filename_prefix=None):
        return ()


def _make_counting_slow_tokenizer(with_added: bool = True) -> _CountingSlowTokenizer:
    tok = _CountingSlowTokenizer(
        {"<unk>": 0, "▁hello": 1, "▁world": 2, "foo": 3},
        unk_token="<unk>" if with_added else None,
    )
    if with_added:
        tok.add_tokens([AddedToken("<|added|>", special=False)])
        tok.add_special_tokens(
            {
                "bos_token": "<s>",
                "eos_token": "</s>",
                "extra_special_tokens": ["<|sp1|>"],
            }
        )
    tok.added_vocab_calls = 0
    tok.special_tokens_calls = 0
    return tok


def _step_incremental(
    tokenizer: Any,
    prompt_id: int,
    gen_ids: list[int],
    skip_special_tokens: bool = False,
    spaces_between_special_tokens: bool = True,
) -> str:
    all_ids = [prompt_id]
    prev_tokens: list[str] | None = None
    prefix_offset = read_offset = 0
    chunks: list[str] = []
    for tid in gen_ids:
        all_ids.append(tid)
        new_tokens, delta, prefix_offset, read_offset = detokenize_incrementally(
            tokenizer,
            all_ids,
            prev_tokens,
            prefix_offset,
            read_offset,
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens,
        )
        prev_tokens = new_tokens if prev_tokens is None else prev_tokens + new_tokens
        chunks.append(delta)
    return "".join(chunks)


@pytest.mark.parametrize(
    ("skip_special_tokens", "spaces_between_special_tokens", "expected"),
    [
        (False, False, "<s> hello<|added|><|sp1|> world</s>"),
        (False, True, " <s>  hello <|added|> <|sp1|>  world </s>"),
        (True, False, " hello<|added|> world"),
        (True, True, " hello <|added|>  world"),
    ],
)
@pytest.mark.parametrize("use_cached_wrapper", [False, True])
def test_detokenizer_token_set_cache_parity(
    skip_special_tokens: bool,
    spaces_between_special_tokens: bool,
    expected: str,
    use_cached_wrapper: bool,
):
    tok = _make_counting_slow_tokenizer()
    wrapped = get_cached_tokenizer(tok) if use_cached_wrapper else tok
    seq = ["<s>", "▁hello", "<|added|>", "<|sp1|>", "▁world", "</s>"]
    result = _step_incremental(
        wrapped,
        wrapped.convert_tokens_to_ids("foo"),
        [wrapped.convert_tokens_to_ids(t) for t in seq],
        skip_special_tokens=skip_special_tokens,
        spaces_between_special_tokens=spaces_between_special_tokens,
    )
    assert result == expected


def test_detokenizer_token_set_cache_avoids_recomputation():
    tok = _make_counting_slow_tokenizer()
    _step_incremental(tok, 1, [1, 2, 3, 1, 2, 3], skip_special_tokens=False)
    assert tok.added_vocab_calls == 1
    assert tok.special_tokens_calls == 0

    for _ in range(5):
        _convert_tokens_to_string_with_added_encoders(
            tok, ["<s>", "▁hello", "<|added|>", "</s>"], True, True
        )
    assert tok.added_vocab_calls == 1
    assert tok.special_tokens_calls == 1

    empty_tok = _make_counting_slow_tokenizer(with_added=False)
    _step_incremental(empty_tok, 1, [1, 2, 3], skip_special_tokens=False)
    assert empty_tok.added_vocab_calls == 1
    assert empty_tok.special_tokens_calls == 0


def test_detokenizer_token_set_cache_skips_fast_tokenizer():
    backend = Tokenizer(
        models.WordLevel(vocab={"<unk>": 0, "hello": 1, "world": 2}, unk_token="<unk>")
    )
    tok = TokenizersBackend(tokenizer_object=backend, unk_token="<unk>")
    tok.add_tokens([AddedToken("<|tag|>", special=False)])
    tok.add_special_tokens({"eos_token": "</s>"})

    assert (
        _convert_tokens_to_string_with_added_encoders(
            tok, ["hello", "<|tag|>", "</s>"], True, True
        )
        == "hello <|tag|>"
    )
    tok.add_tokens(["<|new|>"])
    tok.add_special_tokens({"bos_token": "<s>"})
    assert (
        _convert_tokens_to_string_with_added_encoders(
            tok, ["<s>", "hello", "<|new|>", "</s>"], True, True
        )
        == "hello <|new|>"
    )
