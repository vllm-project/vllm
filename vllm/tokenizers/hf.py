# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import copy
import json
import queue
from pathlib import Path
from typing import TypeAlias, TypeGuard, TypeVar

from transformers import AutoTokenizer, BatchEncoding, PythonBackend, TokenizersBackend

from vllm.logger import init_logger
from vllm.transformers_utils.config import get_sentence_transformer_tokenizer_config

from .protocol import TokenizerLike

HfTokenizer: TypeAlias = PythonBackend | TokenizersBackend
_T = TypeVar("_T", bound=TokenizerLike)
logger = init_logger(__name__)


def encode_with_special_tokens_mask(
    tokenizer: TokenizerLike, text: str, *, prefer_offsets: bool = False, **kwargs
) -> BatchEncoding:
    """Encode text with a best-effort mask of tokenizer-added special tokens."""
    kwargs["return_special_tokens_mask"] = True
    if prefer_offsets:
        try:
            return tokenizer(text, **{**kwargs, "return_offsets_mapping": True})
        except (NotImplementedError, TypeError, ValueError):
            # A tokenizer can supply a BOS/EOS mask without source spans.
            pass
    try:
        return tokenizer(text, **kwargs)
    except (TypeError, NotImplementedError):
        kwargs.pop("return_special_tokens_mask")
        encoding = copy.copy(tokenizer(text, **kwargs))
        encoding.pop("special_tokens_mask", None)
        return encoding


class ThreadSafeHFTokenizerMixin:
    """Mixin class for thread-safe HF fast tokenizers."""

    pass


def _has_standard_hf_decode(tokenizer: TokenizerLike) -> TypeGuard[TokenizersBackend]:
    cls = type(tokenizer)
    if isinstance(tokenizer, ThreadSafeHFTokenizerMixin):
        # TokenizerPool only adds forwarding methods to the original class.
        cls = cls.__bases__[0]
    return (
        isinstance(tokenizer, TokenizersBackend)
        and cls.decode is TokenizersBackend.decode
        and getattr(cls, "_decode", None) is TokenizersBackend._decode
    )


def hf_singleton_text_mismatch(
    tokenizer: TokenizerLike, token_ids: list[int], text: str
) -> bool:
    """Prove literal singleton decodes cannot match without decoding each token."""
    if not _has_standard_hf_decode(tokenizer):
        return False
    if callable(getattr(tokenizer, "decode_prompt_with_offsets", None)) or (
        getattr(tokenizer.clean_up_tokenization, "__func__", None)
        is not TokenizersBackend.clean_up_tokenization
    ):
        return False
    backend = tokenizer.backend_tokenizer
    try:
        steps = [json.loads(backend.decoder.__getstate__())]
    except (AttributeError, TypeError, ValueError):
        return False
    ignored = {" "}
    while steps:
        step = steps.pop()
        if step["type"] == "Sequence":
            steps.extend(step["decoders"])
        elif step["type"] == "WordPiece":
            # Cleanup can change letters (" do not" -> " don't"), not just spaces.
            if step.get("cleanup", True):
                return False
            ignored.update(step["prefix"])
        elif step["type"] != "Fuse":
            return False
    # Fuse preserves pieces; WordPiece only adds spaces/removes prefixes.
    # Standard HF cleanup removes spaces. Any other mismatch survives
    # singleton decoding, so it cannot take priority over verified spans.
    translation = dict.fromkeys(map(ord, ignored))
    translated_text = text.translate(translation)
    decoded = backend.decode(token_ids, skip_special_tokens=False)
    return decoded.translate(translation) != translated_text


def batch_decode_singleton_tokens(
    tokenizer: TokenizerLike, token_ids: list[int]
) -> list[str] | None:
    """Batch HF singleton decodes without bypassing custom decoding policies."""
    if _has_standard_hf_decode(tokenizer):
        backend = tokenizer.backend_tokenizer
        pieces = backend.decode_batch(
            [[token_id] for token_id in token_ids], skip_special_tokens=False
        )
        if tokenizer.clean_up_tokenization_spaces and (
            type(backend.model).__name__ != "BPE"
            or getattr(
                tokenizer,
                "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output",
                True,
            )
        ):
            pieces = [tokenizer.clean_up_tokenization(piece) for piece in pieces]
        return pieces
    return None


def maybe_make_thread_pool(tokenizer: _T, copies: int = 1):
    """If `tokenizer` is a `TokenizersBackend`, modify the tokenizer
    in-place to make the public interface thread-safe by routing calls
    through a deep-copied tokenizer pool.

    Note that:
    - Only `TokenizerLike`'s public interface is thread-safe.
      This doesn't include `_tokenizer` property nor any mutation
      methods like `add_special_tokens` or `add_tokens`.
    - Adjacent method calls could happen on different deep copies.
    """
    if not isinstance(tokenizer, TokenizersBackend) or isinstance(
        tokenizer, ThreadSafeHFTokenizerMixin
    ):
        return tokenizer

    og_tokenizer = copy.copy(tokenizer)

    tokenizer_pool: queue.Queue[TokenizersBackend] = queue.Queue()
    for _ in range(copies):
        tokenizer_pool.put(copy.deepcopy(og_tokenizer))

    @contextlib.contextmanager
    def _borrow_from_pool():
        try:
            tok = tokenizer_pool.get_nowait()
            yield tok
        except queue.Empty:
            tok = copy.deepcopy(og_tokenizer)
            yield tok
        finally:
            tokenizer_pool.put(tok)

    class TokenizerPool(tokenizer.__class__, ThreadSafeHFTokenizerMixin):  # type: ignore
        def apply_chat_template(self, *args, **kwargs):
            with _borrow_from_pool() as tok:
                return tok.apply_chat_template(*args, **kwargs)

        def batch_decode(self, *args, **kwargs):
            with _borrow_from_pool() as tok:
                return tok.batch_decode(*args, **kwargs)

        def batch_encode(self, *args, **kwargs):
            with _borrow_from_pool() as tok:
                return tok.batch_encode(*args, **kwargs)

        def convert_tokens_to_ids(self, *args, **kwargs):
            with _borrow_from_pool() as tok:
                return tok.convert_tokens_to_ids(*args, **kwargs)

        def convert_ids_to_tokens(self, *args, **kwargs):
            with _borrow_from_pool() as tok:
                return tok.convert_ids_to_tokens(*args, **kwargs)

        def convert_tokens_to_string(self, *args, **kwargs):
            with _borrow_from_pool() as tok:
                return tok.convert_tokens_to_string(*args, **kwargs)

        def decode(self, *args, **kwargs):
            with _borrow_from_pool() as tok:
                return tok.decode(*args, **kwargs)

        def encode(self, *args, **kwargs):
            with _borrow_from_pool() as tok:
                return tok.encode(*args, **kwargs)

        def __call__(self, *args, **kwargs):
            with _borrow_from_pool() as tok:
                return tok(*args, **kwargs)

        def __reduce__(self):
            return maybe_make_thread_pool, (og_tokenizer, copies)

    TokenizerPool.__name__ = f"TokenizerPool{og_tokenizer.__class__.__name__}"

    tokenizer.__class__ = TokenizerPool
    # Return the tokenizer: TokenizerPool.__reduce__ reconstructs through this
    # function, so falling off the end would unpickle to None (issue #45433).
    return tokenizer


def get_cached_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """By default, transformers will recompute multiple tokenizer properties
    each time they are called, leading to a significant slowdown.
    This proxy caches these properties for faster access.
    """
    cached_tokenizer = copy.copy(tokenizer)

    tokenizer_all_special_ids = tokenizer.all_special_ids
    tokenizer_all_special_tokens = tokenizer.all_special_tokens
    tokenizer_vocab = tokenizer.get_vocab()
    tokenizer_len = len(tokenizer)
    # The underlying tokenizer class could be a specific backend,
    # which does not always implement is_fast in Transformers
    tokenizer_is_fast = getattr(tokenizer, "is_fast", True)

    max_token_id = max(tokenizer_vocab.values())
    max_chars_per_token = max(len(tok) for tok in tokenizer_vocab)

    # Some tokenizers (e.g., QwenTokenizer) have special tokens that
    # are added and included in the implementation of the vocab_size
    # property, but not in get_vocab(); if there is an implementation
    # of vocab size, we should take the greater value. vocab_size is a
    # count, so the largest id it implies is vocab_size - 1.
    if hasattr(tokenizer, "vocab_size"):
        with contextlib.suppress(NotImplementedError):
            max_token_id = max(max_token_id, tokenizer.vocab_size - 1)

    class CachedTokenizer(tokenizer.__class__):  # type: ignore
        @property
        def all_special_ids(self) -> list[int]:
            return tokenizer_all_special_ids

        @property
        def all_special_tokens(self) -> list[str]:
            return tokenizer_all_special_tokens

        @property
        def max_token_id(self) -> int:
            return max_token_id

        @property
        def max_chars_per_token(self) -> int:
            return max_chars_per_token

        @property
        def is_fast(self) -> bool:
            return tokenizer_is_fast

        def get_vocab(self) -> dict[str, int]:
            return tokenizer_vocab

        def __len__(self) -> int:
            return tokenizer_len

        def __reduce__(self):
            return get_cached_tokenizer, (tokenizer,)

    CachedTokenizer.__name__ = f"Cached{tokenizer.__class__.__name__}"

    cached_tokenizer.__class__ = CachedTokenizer
    return cached_tokenizer


class CachedHfTokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path,
        *args,
        trust_remote_code: bool = False,
        revision: str | None = None,
        download_dir: str | None = None,
        **kwargs,
    ) -> HfTokenizer:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                path_or_repo_id,
                *args,
                trust_remote_code=trust_remote_code,
                revision=revision,
                cache_dir=download_dir,
                **kwargs,
            )
        except ValueError as e:
            # If the error pertains to the tokenizer class not existing or not
            # currently being imported,
            # suggest using the --trust-remote-code flag.
            if not trust_remote_code and (
                "does not exist or is not currently imported." in str(e)
                or "requires you to execute the tokenizer file" in str(e)
            ):
                err_msg = (
                    "Failed to load the tokenizer. If the tokenizer "
                    "is a custom tokenizer not yet available in the "
                    "HuggingFace transformers library, consider "
                    "setting `trust_remote_code=True` in LLM or using "
                    "the `--trust-remote-code` flag in the CLI. If the "
                    "model was created with a newer version of "
                    "transformers, consider upgrading: "
                    "`uv pip install --upgrade transformers`"
                )
                raise RuntimeError(err_msg) from e
            else:
                raise e

        # The special_tokens in tokenizer should also be
        # controlled by do_lower_case in encoder_config
        encoder_config = get_sentence_transformer_tokenizer_config(
            path_or_repo_id, revision
        )
        if isinstance(encoder_config, dict) and encoder_config.get(
            "do_lower_case", False
        ):
            special_tokens_map = {
                k: v.lower() for k, v in tokenizer.special_tokens_map.items()
            }
            tokenizer.add_special_tokens(special_tokens_map)

        return get_cached_tokenizer(tokenizer)
