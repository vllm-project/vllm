# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process-wide record of the environment variables code reads through
``os.environ`` (``os.getenv``, ``os.environ.get``, ``[]``, ``in``, ``setdefault``,
``pop``), for compile caches that must key on the environment a trace depends on
without keying on every variable that happens to be set.

Installed by ``vllm/__init__.py`` before any other vllm module runs: the class of
the ``os.environ`` instance is swapped for a subclass that notes each read of a
watched name (``WATCHED_PREFIXES``) with no other change of behavior. Every module
that holds ``os.environ`` (``from os import environ`` included) sees the same
object, so its reads are noted too.

- ``reads()``: the watched names read so far in this process (set or unset).
- An enumeration of the environment (``for k in os.environ``, ``.items()``,
  ``.copy()``, ``dict(os.environ)``) by code under ``vllm/models/kimi_k3`` sets
  ``enumerated()``: such code may depend on every watched name, so a consumer keys
  on all of them. Enumerations by other code (environment forwarding to
  subprocesses or Ray workers, logging) do not count as reads of the names they
  copy.
- ``paused()``: a block whose reads are not noted (a cache reading its own
  location or policy variables).
- ``scope()``: the watched names read on this thread inside the block (nested
  blocks all receive a read), e.g. during one kernel's trace.
- ``file_reads(paths)``: the watched names read so far by code of those files. A
  read is attributed to the file of the code that made it and to the file of the
  nearest module body on the stack within a few frames (a module-level value
  computed through a helper in another file).

Not seen: reads before ``import vllm``, reads through ``os.environb`` or C-level
``getenv``, and reads in other processes (each process records its own).
"""

import contextlib
import os
import sys
import threading

# K3 / vLLM knobs, plus the vendored MegaMoE and prefill-CP kernel knobs (MEGA_*,
# PFCP_*, PFXK_*: read inside Kimi K3 traces, e.g. MEGA_USE_NCU).
WATCHED_PREFIXES = ("VLLM_", "K3", "KIMI", "MEGA_", "PFCP_", "PFXK_")

_reads: set[str] = set()
_file_reads: dict[str, set[str]] = {}  # code file -> watched names it read
_file_lock = threading.Lock()  # readers copy the sets while other threads add
_enumerated = False
_generation = 0  # bumped by every write through os.environ
_local = threading.local()
_THIS = os.path.abspath(__file__)
# Kimi K3 model code of this vllm package (not any path containing models/kimi_k3:
# the package's own tests live under tests/models/kimi_k3 and copy the environment
# for their subprocesses).
_K3_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "kimi_k3") + os.sep
# Frames between a read and the code that made it. os and _collections_abc are
# frozen modules on recent Pythons: their code objects name "<frozen os>".
_PASS_THROUGH = frozenset((
    os.path.abspath(os.__file__), _THIS, "<frozen os>", "<frozen _collections_abc>",
))  # fmt: skip


def _pass_through(name: str) -> bool:
    return name in _PASS_THROUGH or name.endswith("_collections_abc.py")


def _caller_file() -> str:
    """File of the first frame outside os / collections.abc / this module."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if not _pass_through(name):
            return name
        frame = frame.f_back
    return ""


# A module body computing a value through helpers: how far up the stack (from the
# reading frame) its frame is looked for.
_MODULE_FRAME_DEPTH = 8


def _note_read(key: str) -> None:
    """Attribute a read of ``key`` to this thread's open scopes and to the files
    of the reading code (``file_reads``)."""
    for names in getattr(_local, "scopes", ()):
        names.add(key)
    frame = sys._getframe(2)
    while frame is not None and _pass_through(frame.f_code.co_filename):
        frame = frame.f_back
    if frame is None:
        return
    code = frame.f_code
    files = [code.co_filename]
    depth = 0
    while code.co_name != "<module>" and depth < _MODULE_FRAME_DEPTH:
        frame = frame.f_back
        if frame is None:
            break
        code = frame.f_code
        depth += 1
    if code.co_name == "<module>":
        files.append(code.co_filename)
    with _file_lock:
        for path in files:
            _file_reads.setdefault(path, set()).add(key)


def _note_enumeration() -> None:
    global _enumerated
    if not _enumerated and not getattr(_local, "paused", 0):
        if os.path.abspath(_caller_file() or os.sep).startswith(_K3_DIR):
            _enumerated = True


def _bulk_read(key: str) -> bool:
    """``key`` is the next key of a keys() copy, read from the frame that took it."""
    pending = getattr(_local, "pending", None)
    if pending is None or pending[0] is not sys._getframe(2):
        return False
    frame, keys, index = pending
    if index >= len(keys) or keys[index] != key:
        return False
    pending[2] += 1
    if pending[2] == len(keys):
        _local.pending = None
    return True


class _RecordingEnviron(type(os.environ)):  # type: ignore[misc]
    def __getitem__(self, key):
        bulk = getattr(_local, "pending", None) is not None and _bulk_read(key)
        if (
            not bulk
            and isinstance(key, str)
            and key.startswith(WATCHED_PREFIXES)
            and not getattr(_local, "paused", 0)
            and getattr(_local, "bulk_key", None) != key
        ):
            _reads.add(key)
            _note_read(key)
        return super().__getitem__(key)

    def keys(self):
        # dict(os.environ), os.environ.copy() and ``|`` take keys() and then read
        # every key in that order from the same frame: those reads are a copy, not
        # reads of the copied names (``_bulk_read``).
        caller = sys._getframe(1)
        _note_enumeration()
        _local.pending = [caller, list(super().__iter__()), 0]
        return super().keys()

    def __setitem__(self, key, value):
        global _generation
        super().__setitem__(key, value)
        _generation += 1

    def __delitem__(self, key):
        global _generation
        try:
            super().__delitem__(key)
        finally:
            _generation += 1

    def __iter__(self):
        _note_enumeration()
        previous = getattr(_local, "bulk_key", None)
        try:
            for key in super().__iter__():
                _local.bulk_key = key
                yield key
        finally:
            _local.bulk_key = previous


def install() -> bool:
    """Swap the class of ``os.environ`` (idempotent). False when it cannot."""
    env = os.environ
    if isinstance(env, _RecordingEnviron):
        return True
    try:
        env.__class__ = _RecordingEnviron
    except TypeError:
        return False
    return True


def installed() -> bool:
    return isinstance(os.environ, _RecordingEnviron)


def reads() -> frozenset[str]:
    return frozenset(_reads)


def enumerated() -> bool:
    return _enumerated


def by_file() -> dict[str, frozenset[str]]:
    """Code file (absolute, as code objects name it) -> watched names it read."""
    with _file_lock:
        return {path: frozenset(names) for path, names in _file_reads.items()}


def file_reads(paths) -> frozenset[str]:
    """The watched names read so far by code of the files ``paths`` (as code
    objects name them: absolute paths)."""
    found: set[str] = set()
    with _file_lock:
        for path in paths:
            found |= _file_reads.get(path, set())
    return frozenset(found)


@contextlib.contextmanager
def scope():
    """Collect the watched names read on this thread inside the block."""
    names: set[str] = set()
    stack = getattr(_local, "scopes", None)
    if stack is None:
        stack = _local.scopes = []
    stack.append(names)
    try:
        yield names
    finally:
        for i in range(len(stack) - 1, -1, -1):
            if stack[i] is names:
                del stack[i]
                break


def generation() -> int:
    """Changes whenever a variable is set or removed through ``os.environ``."""
    return _generation


@contextlib.contextmanager
def paused():
    _local.paused = getattr(_local, "paused", 0) + 1
    try:
        yield
    finally:
        _local.paused -= 1
