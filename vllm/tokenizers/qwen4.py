# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tokenizer used for the Qwen4 chat encoding protocol.

Adapted from https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenization_qwen4.py.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from shutil import copyfile
from typing import Any, cast

import tiktoken
from tiktoken.load import load_tiktoken_bpe
from tokenizers import AddedToken
from transformers import PythonBackend
from transformers.convert_slow_tokenizer import bytes_to_unicode
from transformers.models.auto.tokenization_auto import REGISTERED_TOKENIZER_CLASSES

from vllm.logger import init_logger

from .hf import HfTokenizer, get_cached_tokenizer
from .qwen4_encoding import EncodeSegment, Qwen4ChatEncoder, ReasoningEffortType

logger = init_logger(__name__)

VOCAB_FILES_NAMES = {"vocab_file": "tiktoken.model"}


class Qwen4Tokenizer(PythonBackend):
    """Qwen4 BPE tokenizer with native segment-based chat encoding."""

    vocab_files_names = VOCAB_FILES_NAMES  # unref: ignore[unused-attribute]
    model_input_names = ["input_ids", "attention_mask"]

    # 248044 base tokens + 276 special/reserved slots = config vocab_size.
    num_reserved_special_tokens = 276
    expected_vocab_size = 248320

    pat_str = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike,
        *init_inputs,
        download_dir: str | None = None,
        cache_dir: str | os.PathLike | None = None,
        **kwargs,
    ) -> HfTokenizer:
        if download_dir is not None and cache_dir is None:
            cache_dir = download_dir
        # Strip vLLM/HF-only kwargs so they do not persist into init_kwargs.
        kwargs.pop("code_revision", None)
        kwargs.pop("mistral_format", None)
        tokenizer = super().from_pretrained(
            pretrained_model_name_or_path,
            *init_inputs,
            cache_dir=cache_dir,
            **kwargs,
        )
        return get_cached_tokenizer(tokenizer)

    def __init__(
        self,
        vocab_file: str | None = None,
        bos_token: str | AddedToken | None = None,
        eos_token: str | AddedToken | None = "<|im_end|>",
        unk_token: str | AddedToken | None = None,
        pad_token: str | AddedToken | None = "<|endoftext|>",
        additional_special_tokens: list[str] | None = None,
        added_tokens_decoder: dict | None = None,
        **kwargs,
    ):
        if not vocab_file or not os.path.isfile(vocab_file):
            raise ValueError(
                f"Qwen4Tokenizer requires a tiktoken.model vocabulary file "
                f"(got {vocab_file!r}). If this checkpoint uses a converted "
                f"Hugging Face tokenizer (e.g. tokenizer.json), pass "
                f"`--tokenizer-mode hf`."
            )

        known_specials: dict[int, str] = {}
        for token_id, token in (added_tokens_decoder or {}).items():
            content = token.content if hasattr(token, "content") else str(token)
            known_specials[int(token_id)] = content

        self.vocab_file = vocab_file
        mergeable_ranks = load_tiktoken_bpe(vocab_file)
        self.num_base_tokens = len(mergeable_ranks)
        first_special = self.num_base_tokens
        final_vocab_size = first_special + self.num_reserved_special_tokens
        self.special_tokens: dict[str, int] = {
            known_specials.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
            for token_id in range(first_special, final_vocab_size)
        }

        self.model = tiktoken.Encoding(
            name=Path(vocab_file).name,
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.n_words = self.model.n_vocab
        if self.n_words != self.expected_vocab_size:
            raise ValueError(f"unexpected Qwen4 vocabulary size: {self.n_words}")

        self.bos_id = (
            self.special_tokens.get(str(bos_token)) if bos_token is not None else None
        )
        self.eos_id = (
            self.special_tokens.get(str(eos_token)) if eos_token is not None else None
        )
        self.pad_id = (
            self.special_tokens.get(str(pad_token)) if pad_token is not None else None
        )
        self.unk_id = (
            self.special_tokens.get(str(unk_token)) if unk_token is not None else None
        )

        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {value: key for key, value in self.byte_encoder.items()}
        self.decoder: dict[int, str] = {}
        for token_id in range(self.n_words):
            raw = self.model.decode_single_token_bytes(token_id)
            self.decoder[token_id] = "".join(self.byte_encoder[byte] for byte in raw)
        self.encoder = {token: token_id for token_id, token in self.decoder.items()}

        super().__init__(
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            additional_special_tokens=additional_special_tokens,
            added_tokens_decoder=added_tokens_decoder,
            **kwargs,
        )

    def xgrammar_tokenizer_info(self, vocab_size: int) -> Any:
        """Build XGrammar's `TokenizerInfo` directly from raw tiktoken bytes.

        `get_vocab` returns GPT-2 byte-escaped surface forms for
        `PythonBackend` compatibility; passing raw tiktoken bytes
        prevents `TokenizerInfo.from_huggingface` from corrupting byte tokens.
        """
        from xgrammar import TokenizerInfo

        token_items = sorted(
            {**self.model._mergeable_ranks, **self.model._special_tokens}.items(),
            key=lambda item: item[1],
        )
        token_ids = [token_id for _, token_id in token_items]
        if token_ids != list(range(self.n_words)):
            raise ValueError("Qwen4 vocabulary token IDs must be contiguous")

        encoded_vocab = [token for token, _ in token_items]
        # XGrammar treats leading b"\x00" as its own special-token sentinel;
        # leave b"\x00"-prefixed byte tokens masked as special tokens.
        nul_prefixed = {
            token_id
            for token, token_id in token_items
            if isinstance(token, bytes) and token.startswith(b"\x00")
        }

        override_stop_tokens = list(
            dict.fromkeys(
                token_id
                for token_id in (self.pad_token_id, self.eos_token_id)
                if token_id is not None
            )
        )
        tokenizer_info = TokenizerInfo(
            encoded_vocab,
            vocab_size=vocab_size,
            stop_token_ids=override_stop_tokens,
        )
        if tokenizer_info.vocab_size != vocab_size:
            raise ValueError(
                f"XGrammar vocabulary size mismatch: {tokenizer_info.vocab_size} "
                f"!= {vocab_size}"
            )
        unexpected = sorted(
            token_id
            for token_id in tokenizer_info.special_token_ids
            if token_id < self.n_words and token_id not in nul_prefixed
        )
        if unexpected:
            raise ValueError(f"Unexpected XGrammar special token IDs: {unexpected}")
        return tokenizer_info

    def _encode_text_piece(self, text: str, *, allow_special: bool) -> list[int]:
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        return self._encode_text_piece(text, allow_special=allow_special)

    def encode(
        self, text: str, *, allow_special_tokens: bool = True, **kwargs
    ) -> list[int]:
        if not kwargs:
            return self._encode_text_piece(text, allow_special=allow_special_tokens)
        if allow_special_tokens:
            return super().encode(text, **kwargs)

        # Encode literal text first; HF then handles padding, truncation and tensors.
        ids = self._encode_text_piece(text, allow_special=False)
        text_pair = kwargs.pop("text_pair", None)
        pair_ids = None
        if text_pair is not None:
            pair_ids = self._encode_text_piece(text_pair, allow_special=False)

        kwargs.setdefault("truncation", None)
        return self.prepare_for_model(
            ids, pair_ids=pair_ids, prepend_batch_axis=True, **kwargs
        )["input_ids"]

    def decode(self, token_ids: int | Sequence[int], **kwargs) -> str:
        if kwargs:
            return super().decode(token_ids, **kwargs)
        values = [token_ids] if isinstance(token_ids, int) else token_ids
        return self.model.decode(cast(Sequence[int], values))

    @property
    def vocab_size(self) -> int:
        return self.n_words

    def get_vocab(self) -> dict[str, int]:
        return dict(self.encoder)

    def _tokenize(  # unref: ignore[unused-method]
        self, text: str, **kwargs
    ) -> list[str]:
        return [
            self.decoder[token_id]
            for token_id in self._encode_text_piece(text, allow_special=True)
        ]

    def _convert_token_to_id(  # unref: ignore[unused-method]
        self, token: str
    ) -> int | None:
        return self.encoder.get(token, self.unk_id)

    def _convert_id_to_token(self, index: int) -> str | None:
        return self.decoder.get(index)

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        text = "".join(tokens)
        return bytearray(self.byte_decoder[character] for character in text).decode(
            "utf-8", "replace"
        )

    @staticmethod
    def clean_up_tokenization(out_string: str) -> str:
        return out_string

    def save_vocabulary(
        self,
        save_directory: str,
        filename_prefix: str | None = None,
    ) -> tuple[str]:
        if not os.path.isdir(save_directory):
            raise ValueError(f"vocabulary path must be a directory: {save_directory}")
        filename = (f"{filename_prefix}-" if filename_prefix else "") + "tiktoken.model"
        destination = os.path.join(save_directory, filename)
        if os.path.abspath(self.vocab_file) != os.path.abspath(destination):
            copyfile(self.vocab_file, destination)
        return (destination,)

    def _encode_chat_segments(self, segments: list[EncodeSegment]) -> list[int]:
        token_ids: list[int] = []
        for segment in segments:
            if segment.text:
                token_ids.extend(
                    self.tokenize_segment(
                        segment.text, allow_special=segment.allow_special
                    )
                )
        return token_ids

    @staticmethod
    def _is_batched_conversation(conversation: Any) -> bool:
        return bool(
            isinstance(conversation, (list, tuple))
            and conversation
            and isinstance(conversation[0], (list, tuple))
        )

    @staticmethod
    def _truncate(
        ids: list[int], truncation: bool, max_length: int | None
    ) -> list[int]:
        return ids[:max_length] if truncation and max_length is not None else ids

    def _format_chat_token_output(
        self,
        encoded_inputs: list[list[int]],
        *,
        is_batched: bool,
        padding=False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors=None,
        return_dict: bool = False,
    ):
        encoded_inputs = [
            self._truncate(ids, truncation=truncation, max_length=max_length)
            for ids in encoded_inputs
        ]
        needs_batch = (
            is_batched or bool(padding) or return_tensors is not None or return_dict
        )
        if needs_batch:
            features = [
                {"input_ids": ids, "attention_mask": [1] * len(ids)}
                for ids in encoded_inputs
            ]
            batch = self.pad(
                features,
                padding=padding,
                max_length=max_length if padding else None,
                return_attention_mask=True,
                return_tensors=return_tensors,
            )
            if return_dict:
                return batch
            if is_batched or return_tensors is not None:
                return batch["input_ids"]
            return batch["input_ids"][0]
        return encoded_inputs[0]

    def apply_chat_template(
        self,
        conversation,
        tools: list[dict] | None = None,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        padding=False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors=None,
        return_dict: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: ReasoningEffortType = None,
        preserve_thinking: bool | None = True,
        **kwargs,
    ):
        """Render and tokenize a conversation."""
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            logger.warning(
                "Ignoring unsupported apply_chat_template arguments: %s", unknown
            )

        is_batched = self._is_batched_conversation(conversation)
        conversations = list(conversation) if is_batched else [conversation]
        encoder = Qwen4ChatEncoder()
        segment_batches = [
            encoder.encode(
                list(messages),
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking,
            )
            for messages in conversations
        ]
        if not tokenize:
            rendered = [
                "".join(segment.text for segment in segments)
                for segments in segment_batches
            ]
            return rendered if is_batched else rendered[0]

        encoded_inputs = [
            self._encode_chat_segments(segments) for segments in segment_batches
        ]
        return self._format_chat_token_output(
            encoded_inputs,
            is_batched=is_batched,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors=return_tensors,
            return_dict=return_dict,
        )


REGISTERED_TOKENIZER_CLASSES.setdefault("Qwen4Tokenizer", Qwen4Tokenizer)
