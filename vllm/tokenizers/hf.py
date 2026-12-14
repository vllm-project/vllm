# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import copy
import json
import queue
from pathlib import Path
from typing import Any, TypeAlias, TypeGuard, TypeVar

from tokenizers import Encoding
from transformers import (
    AutoTokenizer,
    BatchEncoding,
    CodeLlamaTokenizer,
    PythonBackend,
    TokenizersBackend,
)
from transformers.models.auto.tokenization_auto import get_tokenizer_config

from vllm.transformers_utils.config import get_sentence_transformer_tokenizer_config

from .protocol import TokenizerLike, supports_prompt_offsets

HfTokenizer: TypeAlias = PythonBackend | TokenizersBackend
_T = TypeVar("_T", bound=TokenizerLike)


def encode_with_special_tokens_mask(
    tokenizer: TokenizerLike, text: str, *, allow_value_error: bool = False, **kwargs
) -> BatchEncoding:
    """Encode text with a best-effort mask of tokenizer-added special tokens."""
    kwargs["return_special_tokens_mask"] = True
    try:
        return tokenizer(text, **kwargs)
    except (TypeError, NotImplementedError, ValueError) as exc:
        if isinstance(exc, ValueError) and not allow_value_error:
            raise
        kwargs.pop("return_special_tokens_mask")
        encoding = copy.copy(tokenizer(text, **kwargs))
        encoding.pop("special_tokens_mask", None)
        return encoding


def get_encoding_added_token_mask(encoding: BatchEncoding) -> list[int] | None:
    """An encoding can identify added tokens even without character offsets."""
    ids = encoding["input_ids"]
    mask = encoding.get("special_tokens_mask")
    if mask is None:
        try:
            natives = encoding.encodings
            if not natives or len(natives) != 1 or natives[0].ids != ids:
                return None
            mask = natives[0].special_tokens_mask
        except (AttributeError, NotImplementedError, TypeError, ValueError):
            return None
    if not isinstance(mask, list) or len(mask) != len(ids):
        return None
    return mask if all(bit in (0, 1) for bit in mask) else None


def get_encoding_offsets(
    encoding: BatchEncoding,
    tokenizer: TokenizerLike,
    text: str,
    *,
    required: bool = False,
) -> list[tuple[int, int]] | None:
    """Read source spans from the encoding that supplied the model inputs."""
    if required:
        return encoding["offset_mapping"]
    ids = encoding["input_ids"]
    spans = encoding.get("offset_mapping")
    match getattr(encoding, "encodings", None):
        case [Encoding() as native] if native.n_sequences == 2:
            # Pair offsets are local to each sequence, not to the echoed prompt.
            # HF Code Llama encodes " " + prefix and suffix separately.
            if (
                not isinstance(tokenizer, CodeLlamaTokenizer)
                or type(tokenizer)._encode_plus is not CodeLlamaTokenizer._encode_plus
                or native.ids != ids
                or not (marker := tokenizer.fill_token)
                or text.count(marker) != 1
            ):
                return None
            suffix_start = text.index(marker) + len(marker)
            offsets = []
            for sequence, (start, end) in zip(native.sequence_ids, native.offsets):
                if sequence == 0:
                    offsets.append((max(0, start - 1), max(0, end - 1)))
                elif sequence == 1:
                    offsets.append((suffix_start + start, suffix_start + end))
                else:
                    offsets.append((0, 0))  # tokenizer-added special token
            return offsets
        case [Encoding() as native] if spans is None and native.ids == ids:
            return native.offsets

    # Custom tokenizers can attach their own mapping to the returned IDs.
    if not isinstance(spans, (list, tuple)) or len(spans) != len(ids):
        return None
    for span in spans:
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            return None
        if not all(isinstance(value, int) for value in span):
            return None
    return list(spans)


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
        and getattr(cls, "decode", None) is TokenizersBackend.decode
        and getattr(cls, "_decode", None) is TokenizersBackend._decode
    )


def get_tokenizer_component_config(component) -> dict | None:
    """Native tokenizer components expose JSON state; custom ones need not."""
    try:
        config = json.loads(component.__getstate__())
    except Exception:
        # tokenizers raises a plain Exception for non-serializable Python decoders.
        return None
    return config if isinstance(config, dict) else None


def hf_singleton_text_mismatch(
    tokenizer: TokenizerLike,
    token_ids: list[int],
    text: str,
    slots: list[int],
) -> bool:
    """Rule out literal matches both with and without zero-width source slots."""
    if not _has_standard_hf_decode(tokenizer):
        return False
    if supports_prompt_offsets(tokenizer) or (
        getattr(tokenizer.clean_up_tokenization, "__func__", None)
        is not TokenizersBackend.clean_up_tokenization
    ):
        return False
    backend = tokenizer.backend_tokenizer
    config = get_tokenizer_component_config(getattr(backend, "decoder", None))
    if config is None:
        return False
    steps = [config]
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

    def mismatches(ids: list[int]) -> bool:
        return (
            backend.decode(ids, skip_special_tokens=False).translate(translation)
            != translated_text
        )

    return mismatches(token_ids) and (
        not any(slots)
        or mismatches([tid for tid, hide in zip(token_ids, slots) if not hide])
    )


def batch_decode_singleton_tokens(
    tokenizer: TokenizerLike, token_ids: list[int]
) -> list[str] | None:
    """Batch HF singleton decodes without bypassing custom decoding policies."""
    if _has_standard_hf_decode(tokenizer):
        backend = tokenizer.backend_tokenizer
        decode_batch = getattr(backend, "decode_batch", None)
        if not callable(decode_batch):
            return None
        pieces = decode_batch(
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

    class CachedTokenizer(tokenizer.__class__):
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


def _maybe_restore_add_eos_token(
    tokenizer: HfTokenizer,
    path_or_repo_id: str | Path,
    *,
    revision: str | None,
    download_dir: str | None,
    kwargs: dict[str, Any],
) -> None:
    """Restore `add_eos_token=True` when `tokenizer_config.json` enables it
    but Transformers v5's `TokenizersBackend` leaves it disabled.

    Tokenizers whose post-processor already appends EOS are left untouched,
    since rebuilding the template would drop the other tokens it adds.
    """
    if (
        "add_eos_token" in kwargs
        or not isinstance(tokenizer, TokenizersBackend)
        or tokenizer.add_eos_token
        or tokenizer.eos_token_id is None
    ):
        return
    probe = tokenizer.encode("a")
    if probe[-1] == tokenizer.eos_token_id:
        return
    cfg_kwargs = {
        k: kwargs[k] for k in ("local_files_only", "token", "subfolder") if k in kwargs
    }
    tokenizer_config = get_tokenizer_config(
        path_or_repo_id,
        revision=revision,
        cache_dir=download_dir,
        **cfg_kwargs,
    )
    if tokenizer_config.get("add_eos_token") is True:
        if probe[0] == tokenizer.bos_token_id:
            tokenizer.add_bos_token = True
        tokenizer.add_eos_token = True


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
        except AttributeError as e:
            # Legacy custom tokenizers (e.g. BAAI/bge-code-v1) assign attributes
            # like `add_eos_token` before `super().__init__`, raising
            # `AttributeError: ... has no attribute verbose` on Transformers v5.
            if trust_remote_code and "verbose" in str(e):
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        path_or_repo_id,
                        *args,
                        trust_remote_code=False,
                        revision=revision,
                        cache_dir=download_dir,
                        **kwargs,
                    )
                except Exception:
                    raise e from None
            else:
                raise e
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

        _maybe_restore_add_eos_token(
            tokenizer,
            path_or_repo_id,
            revision=revision,
            download_dir=download_dir,
            kwargs=kwargs,
        )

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
