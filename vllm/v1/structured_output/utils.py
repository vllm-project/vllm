# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import os
import queue
import signal
import sqlite3
import tempfile
import threading
import time
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

import regex as re
import torch
from cachetools import LRUCache

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.import_utils import LazyLoader

if TYPE_CHECKING:
    import outlines_core as oc
    import transformers.convert_slow_tokenizer as convert_slow_tokenizer
    import transformers.file_utils as file_utils
    import xgrammar as xgr

    from vllm.tokenizers import TokenizerLike
else:
    xgr = LazyLoader("xgr", globals(), "xgrammar")
    oc = LazyLoader("oc", globals(), "outlines_core")
    file_utils = LazyLoader("file_utils", globals(), "transformers.file_utils")
    convert_slow_tokenizer = LazyLoader(
        "convert_slow_tokenizer", globals(), "transformers.convert_slow_tokenizer"
    )


logger = init_logger(__name__)

_T = TypeVar("_T")

CACHE = None

# Separate from the compile deadline so interpreter startup is not counted
# against a legitimate pattern. The worker is reused after the first start.
_WORKER_STARTUP_TIMEOUT_S = 120
_xgr_tokenizer_cache: LRUCache = LRUCache(maxsize=2)
_compile_pool: _RegexCompilePool | None = None
_compile_pool_lock = threading.Lock()


def allocate_token_bitmask(num_rows: int, vocab_size: int) -> torch.Tensor:
    """Allocate a CPU token bitmask for structured output grammars.

    Args:
        num_rows: Number of grammar-mask rows to allocate.
        vocab_size: Model/logit vocabulary width.

    Returns:
        A contiguous, int32 CPU tensor initialized to allow every token.

    """
    shape = (num_rows, (vocab_size + 31) // 32)
    return torch.full(shape, -1, dtype=torch.int32, device="cpu")


def strip_speculative_padding(token_ids: list[int]) -> list[int]:
    """Drop speculative-decoding padding from a token block.

    ngram and other speculative backends pad rejected draft positions with a
    -1 sentinel. Structured-output grammars treat every entry as a real token
    id, so the sentinels (and everything after the first one) are removed here,
    before tokens reach any backend, rather than inside a single backend.
    """
    for i, token_id in enumerate(token_ids):
        if token_id < 0:
            return token_ids[:i]
    return token_ids


def _pattern_excerpt(pattern: str) -> str:
    return pattern[:200]


def _timeout_error(timeout: float, pattern: str) -> str:
    excerpt = _pattern_excerpt(pattern)
    return (
        f"Regex compilation timed out after {timeout}s. "
        "The pattern may be too complex or contain constructs that "
        "cause exponential state-space explosion (e.g. nested "
        f"quantifiers). Pattern: {excerpt}"
    )


def _process_exit_error(exitcode: int | None, pattern: str) -> str:
    excerpt = _pattern_excerpt(pattern)
    return f"Regex compilation process exited with code {exitcode}. Pattern: {excerpt}"


def _regex_compile_worker_main(job_queue: Any, result_queue: Any) -> None:
    """Run compilation jobs until the parent kills this process."""
    result_queue.put(("ready", None))
    while True:
        item = job_queue.get()
        if item is None:
            return
        fn, args = item
        try:
            payload: tuple[str, Any] = ("ok", fn(*args))
        except Exception as exc:
            payload = ("err", exc)
        try:
            result_queue.put(payload)
        except Exception as exc:
            result_queue.put(("err", RuntimeError(f"{type(exc).__name__}: {exc}")))


class _CompileWorker:
    """One long-lived compiler process and the queues that talk to it."""

    def __init__(self) -> None:
        self.process: Any = None
        self.job_queue: Any = None
        self.result_queue: Any = None
        self.last_pid: int | None = None
        self.start_method: str | None = None

    def is_alive(self) -> bool:
        return self.process is not None and self.process.is_alive()

    @property
    def exitcode(self) -> int | None:
        if self.process is None:
            return None
        return self.process.exitcode

    def start(self) -> None:
        self.kill()
        try:
            self._start()
        except BaseException:
            self.kill()
            raise

    def _start(self) -> None:
        # Resolve the start method at process creation. Caching an earlier
        # fork context would ignore a CUDA init that happened since then.
        from vllm.utils.system_utils import get_mp_context

        ctx = get_mp_context()
        self.start_method = ctx.get_start_method()
        self.job_queue = ctx.Queue()
        self.result_queue = ctx.Queue()
        self.process = ctx.Process(
            target=_regex_compile_worker_main,
            args=(self.job_queue, self.result_queue),
            daemon=True,
            name="RegexCompileWorker",
        )
        self.process.start()
        self.last_pid = self.process.pid
        try:
            status, _payload = self.result_queue.get(timeout=_WORKER_STARTUP_TIMEOUT_S)
        except queue.Empty:
            raise ValueError(
                "Regex compilation worker failed to start within "
                f"{_WORKER_STARTUP_TIMEOUT_S}s."
            ) from None
        if status != "ready":
            raise ValueError(
                "Regex compilation worker sent an unexpected startup message."
            )

    def kill(self) -> None:
        """SIGKILL the child and drop its queues so they cannot be reused."""
        proc = self.process
        job_queue = self.job_queue
        result_queue = self.result_queue
        self.process = None
        self.job_queue = None
        self.result_queue = None
        if proc is not None and proc.pid is not None and proc.is_alive():
            os.kill(proc.pid, signal.SIGKILL)
            proc.join(timeout=5)
        elif proc is not None and proc.pid is not None:
            proc.join(timeout=1)
        for worker_queue in (job_queue, result_queue):
            if worker_queue is None:
                continue
            worker_queue.cancel_join_thread()
            with contextlib.suppress(ValueError, OSError):
                worker_queue.close()


def _kill_compile_workers(workers: list[_CompileWorker]) -> None:
    for worker in workers:
        worker.kill()


class _RegexCompilePool:
    """Bounded pool of reusable regex-compilation workers."""

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError(
                f"VLLM_REGEX_COMPILATION_MAX_CONCURRENT must be at least 1, got {size}."
            )
        self._workers = [_CompileWorker() for _ in range(size)]
        self._idle = self._workers.copy()
        self._available = threading.Condition()
        self._starting = 0
        self._finalizer = weakref.finalize(self, _kill_compile_workers, self._workers)

    def submit(
        self,
        fn: Callable[..., _T],
        args: tuple[Any, ...],
        timeout: float,
        pattern: str,
    ) -> _T:
        with self._available:
            # When all slots are starting, no compilation can free a slot yet.
            self._available.wait_for(
                lambda: self._starting < len(self._workers),
                timeout=_WORKER_STARTUP_TIMEOUT_S,
            )
            if not self._available.wait_for(lambda: self._idle, timeout=timeout):
                raise ValueError(
                    "Regex compilation could not acquire a compile slot within "
                    f"{timeout}s (max concurrent: {len(self._workers)}). "
                    f"Pattern: {_pattern_excerpt(pattern)}"
                )
            worker = self._idle.pop()
            starting = not worker.is_alive()
            if starting:
                self._starting += 1
        try:
            if starting:
                try:
                    worker.start()
                finally:
                    with self._available:
                        self._starting -= 1
                        self._available.notify_all()
            return self._run(worker, fn, args, timeout, pattern)
        finally:
            with self._available:
                self._idle.append(worker)
                self._available.notify()

    def _run(
        self,
        worker: _CompileWorker,
        fn: Callable[..., _T],
        args: tuple[Any, ...],
        timeout: float,
        pattern: str,
    ) -> _T:
        assert worker.job_queue is not None
        assert worker.result_queue is not None
        worker.job_queue.put((fn, args))
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                worker.kill()
                raise ValueError(_timeout_error(timeout, pattern)) from None
            try:
                status, payload = worker.result_queue.get(timeout=min(remaining, 0.2))
            except queue.Empty:
                if not worker.is_alive():
                    exitcode = worker.exitcode
                    worker.kill()
                    raise ValueError(_process_exit_error(exitcode, pattern)) from None
                continue
            except (EOFError, OSError, BrokenPipeError):
                exitcode = worker.exitcode
                worker.kill()
                raise ValueError(_process_exit_error(exitcode, pattern)) from None
            if status == "ok":
                return payload
            if status == "err":
                raise payload
            worker.kill()
            raise ValueError(
                "Regex compilation process produced no result. "
                f"Pattern: {_pattern_excerpt(pattern)}"
            ) from None

    def shutdown(self) -> None:
        if self._finalizer.alive:
            self._finalizer()


def _get_compile_pool() -> _RegexCompilePool:
    global _compile_pool
    if _compile_pool is None:
        with _compile_pool_lock:
            if _compile_pool is None:
                _compile_pool = _RegexCompilePool(
                    envs.VLLM_REGEX_COMPILATION_MAX_CONCURRENT
                )
    return _compile_pool


def shutdown_regex_compile_pool() -> None:
    """Stop compiler workers and drop the pool so the next compile starts fresh."""
    global _compile_pool
    with _compile_pool_lock:
        pool = _compile_pool
        _compile_pool = None
    if pool is not None:
        pool.shutdown()


def compile_regex_with_timeout(fn: Callable[..., _T], *args: Any, pattern: str) -> _T:
    """Run a regex compilation callable with a timeout in a killable process.

    The compile runs in a worker started via `get_mp_context()`, so the
    start method follows vLLM's multiprocessing policy (spawn once CUDA is
    initialized). Workers are reused across compiles. On timeout the worker
    is SIGKILL'd and a replacement is started on the next job, so the work
    cannot keep running after the error is returned.

    A timeout of 0 or less runs `fn` in-process and does not start a worker.

    Args:
        fn: Picklable callable that performs the compilation.
        *args: Picklable arguments passed to `fn`.
        pattern: Regex text included in timeout error messages. Not passed
            to `fn` unless it is also one of `args`.

    Raises:
        ValueError: If compilation exceeds the configured timeout or a
            worker cannot be acquired in time.

    """
    timeout = envs.VLLM_REGEX_COMPILATION_TIMEOUT_S
    if timeout <= 0:
        return fn(*args)
    return _get_compile_pool().submit(fn, args, timeout, pattern)


def _xgr_grammar_from_regex(pattern: str) -> str:
    """Picklable worker: compile regex via xgrammar, return serialized JSON."""
    import xgrammar as xgr

    return xgr.Grammar.from_regex(pattern).serialize_json()


def _xgr_compile_regex(tokenizer_info_json: str, pattern: str) -> str:
    """Picklable worker: rebuild compiler in subprocess and compile regex."""
    import xgrammar as xgr

    info = _xgr_tokenizer_cache.get(tokenizer_info_json)
    if info is None:
        info = xgr.TokenizerInfo.deserialize_json(tokenizer_info_json)
        _xgr_tokenizer_cache[tokenizer_info_json] = info
    compiler = xgr.GrammarCompiler(info, max_threads=1)
    return compiler.compile_regex(pattern).serialize_json()


def _outlines_compile_index(pattern: str, vocabulary: Any) -> Any:
    """Picklable worker: build outlines Index from pattern + vocabulary."""
    import outlines_core as oc

    return oc.Index(pattern, vocabulary)


class OutlinesVocabulary:
    """Wrapper class for `outlines_core.Vocabulary`,
    which allows us to store a hash with the vocabulary
    """

    def __init__(self, vocabulary: oc.Vocabulary) -> None:
        # Actual vocabulary object
        self.inner = vocabulary
        # Have to do abs(hash()) because python hashes can
        # be negative, and we are using hash as a cache key.
        hex_str = hashlib.sha256(vocabulary.__repr__().encode("utf-8")).hexdigest()
        hash_int = int(hex_str, 16)
        self._hash = hash_int


def get_outlines_cache_path() -> str:
    """Get the context object that contains previously-computed return values."""
    outlines_cache_dir = os.getenv("OUTLINES_CACHE_DIR")
    xdg_cache_home = os.getenv("XDG_CACHE_HOME")
    home_dir = os.path.expanduser("~")

    if outlines_cache_dir:
        # OUTLINES_CACHE_DIR takes precedence
        return outlines_cache_dir
    if xdg_cache_home:
        return os.path.join(xdg_cache_home, ".cache", "outlines")
    # If homedir is "/", we may be inside a container, and thus writing to
    # root would be problematic, so we fall back to using a tempfile.
    # Also validate the path exists, since os.path.expanduser does
    # not guarantee existence.
    if os.path.isdir(home_dir) and home_dir != "/":
        # Default Unix fallback: ~/.cache/outlines
        return os.path.join(home_dir, ".cache", "outlines")

    # home_dir may be / inside a docker container without existing user
    tempdir = tempfile.gettempdir()
    return os.path.join(tempdir, ".cache", "outlines")


class OutlinesDiskCache:
    """SQLite-backed cache for outlines_core.Index objects.

    Uses outlines_core's native binary serialization (via Rust serde)
    instead of pickle, eliminating arbitrary code execution risk on
    deserialization.
    """

    _TYPE_INDEX = "I"
    _TYPE_STRING = "S"

    def __init__(self, path: str):
        os.makedirs(path, exist_ok=True)
        db_path = os.path.join(path, "outlines_cache.db")
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS cache "
            "(key TEXT PRIMARY KEY, type_tag TEXT NOT NULL, value BLOB NOT NULL)"
        )
        self._db.commit()

    def __contains__(self, key: str) -> bool:
        row = self._db.execute("SELECT 1 FROM cache WHERE key=?", (key,)).fetchone()
        return row is not None

    def __getitem__(self, key: str):
        row = self._db.execute(
            "SELECT type_tag, value FROM cache WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            raise KeyError(key)
        type_tag, data = row
        if type_tag == self._TYPE_STRING:
            return data.decode("utf-8")
        return oc.Index.from_binary(data)

    def __setitem__(self, key: str, value):
        if isinstance(value, str):
            type_tag = self._TYPE_STRING
            data = value.encode("utf-8")
        else:
            type_tag = self._TYPE_INDEX
            data = value.__reduce__()[1][0]
        self._db.execute(
            "INSERT OR REPLACE INTO cache (key, type_tag, value) VALUES (?, ?, ?)",
            (key, type_tag, data),
        )
        self._db.commit()

    def get(self, key: str, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def set(self, key: str, value):
        self[key] = value

    def clear(self):
        self._db.execute("DELETE FROM cache")
        self._db.commit()


def get_outlines_cache():
    """Get the Cache instance to be used for index caching."""
    cache_dir = get_outlines_cache_path()
    if envs.VLLM_V1_USE_OUTLINES_CACHE:
        logger.warning(
            "Enabling outlines cache. This is an unbounded on-disk "
            "cache. It may consume a lot of disk space and should "
            "not be used with untrusted clients."
        )
        cache = OutlinesDiskCache(cache_dir)
        outlines_version = importlib.metadata.version("outlines_core")

        cached_version = cache.get("__version__", None)
        if cached_version != outlines_version:
            cache.clear()
        cache.set("__version__", outlines_version)
        return cache

    return LRUCache(maxsize=128)


re_llama_byte_token = re.compile(r"^<0x[0-9A-F]{2}>$")
re_replacement_seq = re.compile(r"^.{0,6}�+.{0,6}$")


def _reduced_vocabulary(tokenizer: TokenizerLike) -> dict[bytes, list[int]]:
    """Create a map from vocabulary tokens to lists of equivalent token ids.

    Returns:
        A Dict of token string -> equivalent token ids

    """
    eos_token_id = tokenizer.eos_token_id

    unicode_to_bytes = {
        v: k for k, v in convert_slow_tokenizer.bytes_to_unicode().items()
    }

    def convert_token_to_string(token: str) -> str:
        string = tokenizer.convert_tokens_to_string([token])

        # A hack to handle missing spaces to HF's Llama tokenizers
        if (
            type(token) is str
            and token.startswith(file_utils.SPIECE_UNDERLINE)
            or token == "<0x20>"
        ):
            return " " + string

        return string

    vocabulary: dict[bytes, list[int]] = {}
    empty_token_ids: list[int] = []
    for token, token_idx in tokenizer.get_vocab().items():
        if token in tokenizer.all_special_tokens:
            continue

        token_str = convert_token_to_string(token)
        if token_str:
            if isinstance(token, (bytes, bytearray)):
                # For BPE tokenizers where tokens are stored as bytes.

                # safe to ignore since token_str is of type (bytearray, bytes)
                # by this point.
                token_bytes = bytes(token_str)  # type: ignore[arg-type]

            elif (token_str == "\ufffd" and token != "\ufffd") or (
                "\ufffd" in token_str and not re_replacement_seq.match(token_str)
            ):
                # Handle tokens with invalid UTF-8 sequences.
                if re_llama_byte_token.match(token):
                    # Llama-like tokenizers use <0xXX> for incomplete sequences.
                    token_bytes = bytes([int(token[3:5], 16)])
                else:
                    # GPT2 tokenizers: map each byte back using unicode_to_bytes
                    byte_vals = [unicode_to_bytes.get(c) for c in token]
                    if None in byte_vals:
                        raise RuntimeError(
                            f"Cannot convert token `{token}`"
                            f" ({token_idx}) to bytes: {token_str}"
                        )
                    # safe to ignore, since if None in byte_vals,
                    # an error is thrown.
                    token_bytes = bytes(byte_vals)  # type: ignore[arg-type]
            else:
                token_bytes = token_str.encode("utf-8")

            if token_idx != eos_token_id:
                vocabulary.setdefault(token_bytes, []).append(token_idx)
        else:
            empty_token_ids.append(token_idx)

    return vocabulary


def get_outlines_vocabulary(tokenizer: TokenizerLike) -> oc.Vocabulary:
    """Get the `Vocabulary` object for a given tokenizer."""
    if hasattr(tokenizer, "_outlines_vocabulary"):
        return tokenizer._outlines_vocabulary

    reduced_vocab = _reduced_vocabulary(tokenizer)
    vocabulary = OutlinesVocabulary(
        oc.Vocabulary(tokenizer.eos_token_id, reduced_vocab)
    )
    tokenizer._outlines_vocabulary = vocabulary

    return vocabulary


def grammar_is_likely_lark(grammar_str: str) -> bool:
    """Check if grammar appears to use Lark syntax.

    Args:
        grammar_str: Input grammar string

    Returns:
        bool: True if grammar appears to be in Lark format, False otherwise

    Examples:
        >>> grammar_is_likely_lark("rule: 'abc'")
        True
        >>> grammar_is_likely_lark("rule ::= 'abc'")
        False

    """
    if not grammar_str or not isinstance(grammar_str, str):
        return False

    for line in grammar_str.split("\n"):
        # Remove both comment styles
        line = re.sub(r"(#|//).*$", "", line).strip()
        if not line:
            continue

        # Look for EBNF rule definition
        if "::=" in line:
            return False

    return True


def choice_as_grammar(choice: list[str]) -> str:
    def escape_ebnf_string(s: str) -> str:
        """Escape EBNF literals, including raw LF, CR, and NUL terminators."""
        escapes = {"\\": r"\\", '"': r"\"", "\n": r"\n", "\r": r"\r", "\t": r"\t"}

        def escape_char(ch: str) -> str:
            if ch in escapes:
                return escapes[ch]
            # Escape remaining C0 controls (U+0000-U+001F) and DEL (U+007F).
            if ord(ch) < 0x20 or ord(ch) == 0x7F:
                return f"\\u{ord(ch):04x}"
            return ch

        return "".join(escape_char(ch) for ch in s)

    escaped_choices = (escape_ebnf_string(c) for c in choice)
    grammar = "root ::= " + " | ".join(f'"{c}"' for c in escaped_choices)
    return grammar
