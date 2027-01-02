# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import copy
import json
import queue
import sys
import types
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeAlias, TypeGuard, TypeVar

import regex as re
from tokenizers import Encoding
from tokenizers import Tokenizer as RustTokenizer
from transformers import (
    AutoTokenizer,
    BatchEncoding,
    CodeLlamaTokenizer,
    PythonBackend,
    TokenizersBackend,
)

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


_PARALLEL_MIN_CHARS = 16384
_PARALLEL_MAX_CHUNKS = 64
_PARALLEL_MIN_CHUNK_CHARS = 4096
_MISSING_ATTR = object()
_VLLM_PARALLEL_ENCODE_FNS: weakref.WeakSet[types.FunctionType] = weakref.WeakSet()
_VLLM_PARALLEL_HELPER_FNS: weakref.WeakSet[types.FunctionType] = weakref.WeakSet()
_PARALLEL_STRUCT_CACHES: weakref.WeakKeyDictionary[Any, tuple[Any, bool, bool]] = (
    weakref.WeakKeyDictionary()
)
_PARALLEL_PAT_CACHES: weakref.WeakKeyDictionary[
    Any, tuple[Any, re.Pattern[str] | None]
] = weakref.WeakKeyDictionary()

_SAFE_PRE_TOKENIZER_TYPES = frozenset(
    {"Split", "Digits", "Punctuation", "WhitespaceSplit"}
)
_SAFE_NORMALIZER_TYPES = frozenset({"NFC", "NFD", "NFKC", "NFKD"})
_STANDARD_HF_ENCODE_HOOKS = (
    "__call__",
    "__getattr__",
    "__getattribute__",
    "_encode_plus",
    "_batch_encode_plus",
    "_convert_encoding",
    "_eventual_warn_about_too_long_sequence",
    "_get_padding_truncation_strategies",
    "set_truncation_and_padding",
    "_switch_to_input_mode",
    "prepare_for_model",
)
_STANDARD_HF_ENCODE_METHODS = ("encode", *_STANDARD_HF_ENCODE_HOOKS)


def _getattr_on_mro(cls: type, name: str) -> Any:
    """Look up `name` along `cls.__mro__` without invoking descriptors."""
    for base in cls.__mro__:
        if name in base.__dict__:
            return base.__dict__[name]
    return _MISSING_ATTR


def _instance_dict(obj: Any) -> dict[str, Any] | None:
    """Return the native instance `__dict__` if reliably inspectable, else `None`."""
    if type(_getattr_on_mro(type(obj), "__dict__")) is not types.GetSetDescriptorType:
        return None
    try:
        inst_dict = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        return None
    return inst_dict if type(inst_dict) is dict else None


_ORIG_HF_ENCODE = _getattr_on_mro(TokenizersBackend, "encode")
_ORIG_HF_ENCODE_HOOKS: dict[str, Any] = {
    name: _getattr_on_mro(TokenizersBackend, name) for name in _STANDARD_HF_ENCODE_HOOKS
}
_VLLM_PARALLEL_ENCODE_HELPER = "_vllm_parallel_encode_input_ids"
_PARALLEL_ENCODE_KWARGS = frozenset(
    {
        "text_pair",
        "add_special_tokens",
        "padding",
        "truncation",
        "max_length",
        "stride",
        "return_tensors",
        "split_special_tokens",
    }
)


class _CachedHFTokenizerMixin:
    """Marker mixin for cached HF tokenizers."""


class ThreadSafeHFTokenizerMixin:
    """Mixin class for thread-safe HF fast tokenizers."""


def get_vllm_parallel_encode_ids_fn(
    tokenizer: Any,
) -> Callable[..., list[int]] | None:
    """Return the vLLM-installed `_vllm_parallel_encode_input_ids` function on
    the concrete tokenizer class, or `None` if not installed by vLLM."""
    inst_dict = _instance_dict(tokenizer)
    if inst_dict is None or _VLLM_PARALLEL_ENCODE_HELPER in inst_dict:
        return None
    fn = vars(type(tokenizer)).get(_VLLM_PARALLEL_ENCODE_HELPER)
    if isinstance(fn, types.FunctionType) and fn in _VLLM_PARALLEL_HELPER_FNS:
        return fn
    return None


def _has_standard_hf_encode(tokenizer: TokenizerLike) -> TypeGuard[TokenizersBackend]:
    # Never wrap an outer cache around a TokenizerPool: calls must go through
    # the pool's borrow/return wrapper instead of touching self._tokenizer.
    if (
        not isinstance(tokenizer, TokenizersBackend)
        or isinstance(tokenizer, ThreadSafeHFTokenizerMixin)
        or _instance_dict(tokenizer) is None
    ):
        return False
    cls = type(tokenizer)
    while issubclass(cls, _CachedHFTokenizerMixin):
        cls = cls.__bases__[0]
    return _getattr_on_mro(cls, "encode") is _ORIG_HF_ENCODE and all(
        _getattr_on_mro(cls, name) is expected
        for name, expected in _ORIG_HF_ENCODE_HOOKS.items()
    )


def _has_live_standard_hf_encode(tokenizer: Any) -> bool:
    """Revalidate effective class and instance hooks against original HF
    implementations before parallel execution."""
    if not isinstance(tokenizer, TokenizersBackend) or isinstance(
        tokenizer, ThreadSafeHFTokenizerMixin
    ):
        return False
    inst_dict = _instance_dict(tokenizer)
    if inst_dict is None or any(
        name in inst_dict for name in _STANDARD_HF_ENCODE_METHODS
    ):
        return False
    cls = type(tokenizer)
    enc = _getattr_on_mro(cls, "encode")
    if enc is not _ORIG_HF_ENCODE and not (
        isinstance(enc, types.FunctionType)
        and enc in _VLLM_PARALLEL_ENCODE_FNS
        and issubclass(cls, _CachedHFTokenizerMixin)
        and _getattr_on_mro(cls.__bases__[0], "encode") is _ORIG_HF_ENCODE
    ):
        return False
    return all(
        _getattr_on_mro(cls, name) is expected
        for name, expected in _ORIG_HF_ENCODE_HOOKS.items()
    )


def _read_component_state(
    inner_rust: Any, attr: str
) -> tuple[bool, str | bytes | None]:
    if not hasattr(inner_rust, attr):
        return False, None
    comp = getattr(inner_rust, attr)
    if comp is None:
        return True, None
    try:
        state = comp.__getstate__()
    except Exception:
        return False, None
    if not isinstance(state, (str, bytes)):
        return False, None
    return True, state


def _parse_component_state(
    state: str | bytes | None,
) -> tuple[bool, dict[str, Any] | None]:
    if state is None:
        return True, None
    try:
        cfg = json.loads(state)
    except Exception:
        return False, None
    if not isinstance(cfg, dict) or not isinstance(cfg.get("type"), str):
        return False, None
    return True, cfg


def _is_safe_pre_tokenizer(config: Any) -> bool:
    if config is None:
        return True
    if not isinstance(config, dict):
        return False
    kind = config.get("type")
    if kind == "ByteLevel":
        return config.get("add_prefix_space") is False
    if kind in _SAFE_PRE_TOKENIZER_TYPES:
        return True
    if kind == "Sequence":
        children = config.get("pretokenizers")
        return isinstance(children, list) and all(
            _is_safe_pre_tokenizer(child) for child in children
        )
    return False


def _is_safe_normalizer(config: Any) -> bool:
    if config is None:
        return True
    if not isinstance(config, dict):
        return False
    kind = config.get("type")
    if kind in _SAFE_NORMALIZER_TYPES:
        return True
    if kind == "Sequence":
        children = config.get("normalizers")
        return isinstance(children, list) and all(
            _is_safe_normalizer(child) for child in children
        )
    return False


def _post_processor_modes(config: Any) -> tuple[bool, bool]:
    """Return `(safe_when_add_special_false, safe_when_add_special_true)`.

    When `add_special_tokens=False`, Rust `TemplateProcessing` still executes
    all `Sequence` items per chunk (only skipping `SpecialToken` items), so we
    require exactly one `$A` sequence after removing special tokens.
    """
    if config is None:
        return True, True
    if not isinstance(config, dict):
        return False, False
    kind = config.get("type")
    if kind == "ByteLevel":
        return True, True
    if kind == "TemplateProcessing":
        single = config.get("single")
        if not isinstance(single, list):
            return False, False
        seq_items: list[Any] = []
        for item in single:
            if not isinstance(item, dict) or len(item) != 1:
                return False, False
            if "Sequence" in item:
                seq_items.append(item["Sequence"])
            elif "SpecialToken" not in item:
                return False, False
        if seq_items != [{"id": "A", "type_id": 0}]:
            return False, False
        is_identity = len(single) == 1 and not config.get("special_tokens")
        return True, is_identity
    if kind == "Sequence":
        children = config.get("processors")
        if not isinstance(children, list):
            return False, False
        allow_false, allow_true = True, True
        for child in children:
            c_false, c_true = _post_processor_modes(child)
            allow_false = allow_false and c_false
            allow_true = allow_true and c_true
        return allow_false, allow_true
    return False, False


def _inspect_parallel_states(
    inner_rust: Any,
    pre_state: str | bytes | None,
    norm_state: str | bytes | None,
    post_state: str | bytes | None,
) -> tuple[bool, bool]:
    """Return `(allow_add_special_false, allow_add_special_true)`."""
    if not (
        callable(getattr(inner_rust, "encode_batch_fast", None))
        and callable(getattr(inner_rust, "get_added_tokens_decoder", None))
    ):
        return False, False

    ok_pre, pre_cfg = _parse_component_state(pre_state)
    ok_norm, norm_cfg = _parse_component_state(norm_state)
    ok_post, post_cfg = _parse_component_state(post_state)
    if not (ok_pre and ok_norm and ok_post):
        return False, False

    if not (_is_safe_pre_tokenizer(pre_cfg) and _is_safe_normalizer(norm_cfg)):
        return False, False

    allow_false, allow_true = _post_processor_modes(post_cfg)
    if allow_true:
        try:
            allow_true = inner_rust.encode("", add_special_tokens=True).ids == []
        except Exception:
            allow_true = False
    return allow_false, allow_true


def _try_parallel_encode_ids(
    tokenizer: Any,
    text: str,
    kwargs: dict[str, Any],
) -> list[int] | None:
    """Split long text on safe added-token boundaries and call `encode_batch_fast`."""
    if len(text) < _PARALLEL_MIN_CHARS or not kwargs.keys() <= _PARALLEL_ENCODE_KWARGS:
        return None
    if not _has_live_standard_hf_encode(tokenizer):
        return None
    if (
        kwargs.get("text_pair") is not None
        or kwargs.get("return_tensors") is not None
        or getattr(tokenizer, "split_special_tokens", False)
    ):
        return None
    split_special = kwargs.get("split_special_tokens")
    if split_special is not None and split_special is not False:
        return None
    if "padding" in kwargs and kwargs["padding"] is not False:
        return None
    if "stride" in kwargs and (
        type(kwargs["stride"]) is not int or kwargs["stride"] != 0
    ):
        return None

    add_special_tokens = kwargs.get("add_special_tokens", True)
    if type(add_special_tokens) is not bool:
        return None

    truncation = kwargs.get("truncation", False)
    max_length = kwargs.get("max_length")
    if truncation is False or truncation is None:
        if max_length is not None:
            return None
        do_truncate, trunc_side = False, None
    elif truncation is True or truncation in ("longest_first", "only_first"):
        if type(max_length) is not int or max_length <= 0 or max_length > sys.maxsize:
            return None
        trunc_side = getattr(tokenizer, "truncation_side", None)
        if trunc_side not in ("left", "right"):
            return None
        do_truncate = True
    else:
        return None

    inner_rust = getattr(tokenizer, "_tokenizer", None)
    if inner_rust is None or type(inner_rust) is not RustTokenizer:
        return None
    # A prior fallback call with `split_special_tokens=True` leaves the Rust
    # `encode_special_tokens` bit set; fall back so HF re-synchronizes it.
    if getattr(inner_rust, "encode_special_tokens", True) is not False:
        return None

    ok_pre, pre_state = _read_component_state(inner_rust, "pre_tokenizer")
    ok_norm, norm_state = _read_component_state(inner_rust, "normalizer")
    ok_post, post_state = _read_component_state(inner_rust, "post_processor")
    if not (ok_pre and ok_norm and ok_post):
        return None

    if getattr(inner_rust, "padding", None) is not None:
        no_padding = getattr(inner_rust, "no_padding", None)
        if not callable(no_padding):
            return None
        no_padding()
    if getattr(inner_rust, "truncation", None) is not None:
        no_truncation = getattr(inner_rust, "no_truncation", None)
        if not callable(no_truncation):
            return None
        no_truncation()

    struct_key = (inner_rust, pre_state, norm_state, post_state)
    try:
        struct_cache = _PARALLEL_STRUCT_CACHES.get(tokenizer)
    except TypeError:
        struct_cache = None
    if struct_cache is None or struct_cache[0] != struct_key:
        allow_false, allow_true = _inspect_parallel_states(
            inner_rust, pre_state, norm_state, post_state
        )
        struct_cache = (struct_key, allow_false, allow_true)
        with contextlib.suppress(TypeError):
            _PARALLEL_STRUCT_CACHES[tokenizer] = struct_cache
    _, allow_false, allow_true = struct_cache
    if not (allow_true if add_special_tokens else allow_false):
        return None

    decoder = inner_rust.get_added_tokens_decoder()
    if not decoder:
        return None
    sig = tuple(
        (
            tid,
            at.content,
            at.single_word,
            at.lstrip,
            at.rstrip,
            at.normalized,
            at.special,
        )
        for tid, at in sorted(decoder.items())
    )
    try:
        pat_cache = _PARALLEL_PAT_CACHES.get(tokenizer)
    except TypeError:
        pat_cache = None
    if pat_cache is None or pat_cache[0] != sig:
        if any(e[1] == "" or e[2] or e[3] or e[4] or e[5] for e in sig):
            pat: re.Pattern[str] | None = None
        else:
            tokens = sorted({e[1] for e in sig}, key=len, reverse=True)
            pat = re.compile("|".join(re.escape(tok) for tok in tokens))
        pat_cache = (sig, pat)
        with contextlib.suppress(TypeError):
            _PARALLEL_PAT_CACHES[tokenizer] = pat_cache
    pat = pat_cache[1]
    if pat is None:
        return None

    target_chunks = min(
        _PARALLEL_MAX_CHUNKS, max(8, len(text) // _PARALLEL_MIN_CHUNK_CHARS)
    )
    step_chars = max(_PARALLEL_MIN_CHUNK_CHARS, len(text) // target_chunks)
    chunks: list[str] = []
    start = 0
    for match in pat.finditer(text):
        pos = match.start()
        if pos - start >= step_chars:
            chunks.append(text[start:pos])
            start = pos
    if start < len(text):
        chunks.append(text[start:])
    if len(chunks) < 2:
        return None

    out: list[int] = []
    for enc in inner_rust.encode_batch_fast(chunks, add_special_tokens=False):
        out.extend(enc.ids)
    if do_truncate and max_length is not None and len(out) > max_length:
        out = out[-max_length:] if trunc_side == "left" else out[:max_length]
    return out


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

    _pool_call = TokenizerPool.__call__
    tok_dict = _instance_dict(tokenizer)
    og_dict = _instance_dict(og_tokenizer)
    _can_install_pool_helper = (
        tok_dict is not None
        and og_dict is not None
        and _VLLM_PARALLEL_ENCODE_HELPER not in tok_dict
        and _VLLM_PARALLEL_ENCODE_HELPER not in og_dict
        and (
            _getattr_on_mro(type(tokenizer), _VLLM_PARALLEL_ENCODE_HELPER)
            is _MISSING_ATTR
            or get_vllm_parallel_encode_ids_fn(tokenizer) is not None
        )
        and (
            _getattr_on_mro(type(og_tokenizer), _VLLM_PARALLEL_ENCODE_HELPER)
            is _MISSING_ATTR
            or get_vllm_parallel_encode_ids_fn(og_tokenizer) is not None
        )
    )
    if _can_install_pool_helper:

        def _pool_encode_input_ids(self, text, **kwargs):
            inst_dict = _instance_dict(self)
            if (
                inst_dict is None
                or _getattr_on_mro(type(self), "__call__") is not _pool_call
                or "__call__" in inst_dict
            ):
                return self(text, **kwargs)["input_ids"]
            with _borrow_from_pool() as tok:
                fn = get_vllm_parallel_encode_ids_fn(tok)
                if fn is not None:
                    return fn(tok, text, **kwargs)
                return tok(text, **kwargs)["input_ids"]

        _VLLM_PARALLEL_HELPER_FNS.add(_pool_encode_input_ids)
        setattr(TokenizerPool, _VLLM_PARALLEL_ENCODE_HELPER, _pool_encode_input_ids)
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

    enable_parallel = _has_standard_hf_encode(tokenizer) and not isinstance(
        tokenizer, _CachedHFTokenizerMixin
    )

    class CachedTokenizer(  # type: ignore[misc,valid-type]
        tokenizer.__class__, _CachedHFTokenizerMixin
    ):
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

    if enable_parallel:

        def _parallel_encode(self, *args: Any, **kwargs: Any):
            if len(args) == 1 and isinstance(args[0], str) and "text" not in kwargs:
                ids = _try_parallel_encode_ids(self, args[0], kwargs)
                if ids is not None:
                    return ids
            return super(CachedTokenizer, self).encode(*args, **kwargs)

        def _encode_input_ids_only(self, text: Any, **kwargs: Any) -> list[int]:
            if isinstance(text, str):
                ids = _try_parallel_encode_ids(self, text, kwargs)
                if ids is not None:
                    return ids
            return self(text, **kwargs)["input_ids"]

        _VLLM_PARALLEL_ENCODE_FNS.add(_parallel_encode)
        CachedTokenizer.encode = _parallel_encode  # type: ignore[method-assign]
        tok_dict = _instance_dict(tokenizer)
        if (
            tok_dict is not None
            and _VLLM_PARALLEL_ENCODE_HELPER not in tok_dict
            and _getattr_on_mro(type(tokenizer), _VLLM_PARALLEL_ENCODE_HELPER)
            is _MISSING_ATTR
        ):
            _VLLM_PARALLEL_HELPER_FNS.add(_encode_input_ids_only)
            setattr(
                CachedTokenizer, _VLLM_PARALLEL_ENCODE_HELPER, _encode_input_ids_only
            )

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
