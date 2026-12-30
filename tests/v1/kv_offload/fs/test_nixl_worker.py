# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for NIXLOffloadingWorker with the NIXL agent replaced by a fake that
opens path-mode file registrations and does POSIX I/O on them.

The fake checks what a real agent requires (every descriptor covered by a
registration, release only after a transfer is done), so the tests cover the
worker's own logic: descriptors and direction, job completion and failure,
temp-file publishing, the startup probe, and resource release.
"""

import os
import threading
import time
from collections.abc import Callable, Iterator

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils import nixl as nixl_utils
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    make_offload_key,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.factory import FSWorkerFactory
from vllm.v1.kv_offload.fs.nixl import worker as nixl_worker
from vllm.v1.kv_offload.fs.nixl.worker import NIXLOffloadingWorker
from vllm.v1.kv_offload.fs.worker import AbandonedIOError, FileOp
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

pytestmark = [
    pytest.mark.skipif(
        not current_platform.is_cuda(), reason="NIXL offloading requires CUDA"
    ),
    pytest.mark.timeout(60),
]

_PAGE_SIZE = 4096
_BLOCKS_PER_FILE = 2
_TIMEOUT_S = 10


class FakeXfer:
    def __init__(self, op: str, pairs: list[tuple[tuple, tuple]]):
        self.op = op
        self.pairs = pairs
        self.done = False
        self.error: str | None = None
        self.polls = 0
        self.releases = 0


class FakeNixlAgent:
    """POSIX stand-in for a NIXL agent with one local storage backend.

    A WRITE fills each op's file range with the op's block number (its device
    address over the page size), so tests can tell which block landed where;
    a READ only checks that the file holds each range. With `hold`, posted
    transfers stay in flight until `complete()`.
    """

    def __init__(self) -> None:
        self.name = ""
        self.backends: dict[str, dict[str, str]] = {}
        self.regs: list[tuple[str, list[tuple]]] = []
        # File registrations: devId -> fd that the agent opened and owns.
        self.files: dict[int, int] = {}
        # Every devId ever registered -> its path.
        self.paths: dict[int, str] = {}
        self.posted: list[FakeXfer] = []
        self.live: list[FakeXfer] = []
        self.fail: str | None = None
        self.hold = False
        # State reported while a transfer is not done.
        self.in_flight_state = "PROC"
        self.on_post: Callable[[FakeXfer], None] | None = None
        self.on_check: Callable[[FakeXfer], None] | None = None
        # Deregistrations of memory or files that a live transfer still uses.
        self.violations: list[tuple] = []
        # Whether the worker dropped its agent, destroying the backends.
        self.dropped = False

    def get_plugin_list(self) -> list[str]:
        return ["GDS", "GDS_MT"]

    def create_backend(self, backend: str, params: dict[str, str]) -> None:
        if self.fail == "create_backend":
            raise RuntimeError("NIXL_ERR_NOT_FOUND")
        self.backends[backend] = params

    def register_memory(self, descs: list[tuple], mem_type: str):
        if self.fail == f"register_{mem_type}":
            raise RuntimeError("NIXL_ERR_BACKEND")
        if mem_type == "FILE":
            # Path mode ("<ro|rw>[,flag]*:<path>"), all or nothing like NIXL.
            opened: list[int] = []
            try:
                for _, _, file_id, meta in descs:
                    modes, path = meta.split(":", 1)
                    access, *flags = modes.split(",")
                    assert file_id not in self.files, "devId reused"
                    assert set(flags) <= {"direct", "create"}, meta
                    # The fake does plain POSIX I/O (tmpfs rejects O_DIRECT).
                    mode = os.O_RDONLY if access == "ro" else os.O_RDWR
                    if "create" in flags:
                        mode |= os.O_CREAT
                    self.files[file_id] = os.open(path, mode, 0o644)
                    self.paths[file_id] = path
                    opened.append(file_id)
            except OSError as e:
                for file_id in opened:
                    os.close(self.files.pop(file_id))
                raise RuntimeError("NIXL_ERR_BACKEND") from e
        reg = (mem_type, list(descs))
        self.regs.append(reg)
        return reg

    def deregister_memory(self, reg) -> None:
        if self.fail == "deregister" and reg[0] == "FILE":
            raise RuntimeError("NIXL_ERR_BACKEND")
        busy = [pair for x in self.live if not x.done for pair in x.pairs]
        for base, n, dev_id, _ in reg[1]:
            for (ptr, _, _), (_, _, file_id) in busy:
                if (reg[0] == "VRAM" and base <= ptr < base + n) or (
                    reg[0] == "FILE" and file_id == dev_id
                ):
                    self.violations.append(reg)
            if reg[0] == "FILE":
                os.close(self.files.pop(dev_id))
        self.regs.remove(reg)

    def get_xfer_descs(self, descs: list[tuple], mem_type: str):
        return mem_type, [tuple(int(x) for x in d) for d in descs]

    def _registered(self, mem_type: str) -> list[tuple]:
        return [d for t, descs in self.regs if t == mem_type for d in descs]

    def initialize_xfer(self, op: str, local, remote, agent_name: str) -> FakeXfer:
        if self.fail == "dispatcher_bug":
            raise _DispatcherBug
        assert agent_name == self.name, "storage transfers loop back to self"
        assert local[0] == "VRAM" and remote[0] == "FILE"
        assert len(local[1]) == len(remote[1])
        vram = self._registered("VRAM")
        file_ids = {file_id for _, _, file_id, _ in self._registered("FILE")}
        for (ptr, size, dev), (_, file_size, file_id) in zip(local[1], remote[1]):
            assert size == file_size
            assert any(
                base <= ptr and ptr + size <= base + n and dev == d
                for base, n, d, _ in vram
            ), "unregistered device memory"
            assert file_id in file_ids, "unregistered file"
        return FakeXfer(op, list(zip(local[1], remote[1])))

    def transfer(self, xfer: FakeXfer) -> str:
        if self.fail == "transfer":
            raise RuntimeError("NIXL_ERR_BACKEND")
        self.posted.append(xfer)
        self.live.append(xfer)
        if self.on_post is not None:
            self.on_post(xfer)
        if not self.hold:
            self.complete(xfer)
        return self.in_flight_state

    def complete(self, xfer: FakeXfer | None = None) -> None:
        for x in [xfer] if xfer is not None else list(self.live):
            for (ptr, size, _), (offset, _, file_id) in x.pairs:
                fd = self.files[file_id]
                if self.fail == f"io_{x.op}":
                    x.error = "NIXL_ERR_BACKEND"
                elif x.op == "WRITE":
                    os.pwrite(fd, bytes([_tag(ptr)]) * size, offset)
                elif len(os.pread(fd, size, offset)) < size:
                    x.error = "NIXL_ERR_BACKEND"
            x.done = True

    def check_xfer_state(self, xfer: FakeXfer) -> str:
        assert xfer.releases == 0, "polled a released transfer"
        if xfer not in self.posted:
            raise RuntimeError("NIXL_ERR_NOT_POSTED")
        xfer.polls += 1
        if self.fail == "poll":
            raise RuntimeError("NIXL_ERR_BACKEND")
        if self.on_check is not None:
            self.on_check(xfer)
        if not xfer.done:
            return self.in_flight_state
        return "DONE" if xfer.error is None else "ERR"

    def release_xfer_handle(self, xfer: FakeXfer) -> None:
        if self.fail == "release":
            raise RuntimeError("NIXL_ERR_BACKEND")
        xfer.releases += 1
        if xfer in self.live:
            assert xfer.done, "released an in-flight transfer"
            self.live.remove(xfer)


class _AgentRef:
    """The worker's agent: forwards to the fake and records when dropped."""

    def __init__(self, fake: FakeNixlAgent):
        self._fake = fake

    def __getattr__(self, name: str):
        return getattr(self._fake, name)

    def __del__(self) -> None:
        self._fake.dropped = True


@pytest.fixture(autouse=True)
def kept_alive(monkeypatch) -> list:
    monkeypatch.setattr(nixl_worker, "_KEPT_ALIVE", kept := [])
    return kept


@pytest.fixture
def nixl(monkeypatch) -> FakeNixlAgent:
    fake = FakeNixlAgent()

    def make_agent(name: str, config: dict) -> _AgentRef:
        fake.name = name
        return _AgentRef(fake)

    monkeypatch.setattr(nixl_utils, "NixlWrapper", make_agent)
    monkeypatch.setattr(nixl_utils, "nixl_agent_config", lambda **kw: kw)
    # The fake stands for the pinned NIXL, not the one installed in the env.
    monkeypatch.setattr(nixl_utils, "get_nixl_version", lambda: "1.6.0")
    return fake


def _kv_caches(num_tensors: int = 1) -> CanonicalKVCaches:
    tensors = [
        torch.zeros(8, _PAGE_SIZE, dtype=torch.int8, device="cuda")
        for _ in range(num_tensors)
    ]
    return CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(t, _PAGE_SIZE) for t in tensors],
        group_data_refs=[
            [CanonicalKVCacheRef(i, _PAGE_SIZE) for i in range(num_tensors)]
        ],
    )


@pytest.fixture
def kv_caches() -> CanonicalKVCaches:
    return _kv_caches()


@pytest.fixture
def mapper(tmp_path) -> FileMapper:
    return FileMapper(
        root_dir=str(tmp_path / "kv"),
        model_name="test",
        tokens_per_hash=16,
        blocks_per_file=_BLOCKS_PER_FILE,
        tp_size=1,
        pp_size=1,
        pcp_size=1,
        dcp_size=1,
        rank=0,
        dtype="float16",
        kv_cache_layout="LBNHC",
    )


def _make_worker(mapper, kv_caches, root_dir, **extra) -> NIXLOffloadingWorker:
    w = FSWorkerFactory.create_worker(
        {"fs_backend": "nixl", **extra},
        file_mapper=mapper,
        blocks_per_file=_BLOCKS_PER_FILE,
        device=kv_caches.tensors[0].tensor.device,
        kv_caches=kv_caches,
        root_dir=str(root_dir),
    )
    assert isinstance(w, NIXLOffloadingWorker)
    return w


@pytest.fixture
def make_worker(nixl, mapper, tmp_path) -> Iterator[Callable]:
    """Builds workers that are always shut down, after held transfers finish,
    and checks that nothing in use was deregistered."""
    workers: list[NIXLOffloadingWorker] = []

    def make(kv_caches: CanonicalKVCaches, **extra) -> NIXLOffloadingWorker:
        workers.append(_make_worker(mapper, kv_caches, tmp_path, **extra))
        nixl.posted.clear()
        return workers[-1]

    yield make
    nixl.hold = False
    nixl.complete()
    for w in workers:
        w.shutdown()
    assert nixl.violations == []


@pytest.fixture
def worker(make_worker, kv_caches) -> NIXLOffloadingWorker:
    return make_worker(kv_caches)


def _files_under(root) -> list[str]:
    return sorted(
        os.path.relpath(os.path.join(d, f), root)
        for d, _, files in os.walk(root)
        for f in files
    )


def _open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


def _block_ptr(kv_caches: CanonicalKVCaches, block: int, tensor: int = 0) -> int:
    return kv_caches.tensors[tensor].tensor[block].data_ptr()


def _tag(ptr: int) -> int:
    return ptr // _PAGE_SIZE & 0xFF


def _keys(n: int):
    return [make_offload_key(f"key{i}".encode(), 0) for i in range(n)]


def _ptrs(kv_caches: CanonicalKVCaches, blocks: list[int], block_index: int = 0):
    spec = GPULoadStoreSpec(blocks, [len(blocks)], [block_index])
    return resolve_device_pointers(spec, kv_caches)


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + _TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(1e-3)


def _submit(worker, file_ops, is_store: bool):
    event = torch.Event()
    event.record()
    return worker.submit_io(file_ops, is_store, event)


def _dispatcher_alive() -> bool:
    return any(t.name == "nixl-fs-io" for t in threading.enumerate())


def test_init_registers_each_kv_allocation_and_probes_an_interior_block(
    nixl, mapper, tmp_path
):
    """KV tensors are registered once per underlying allocation, up to its last
    block, so views of one allocation share a registration, transfers can use
    interior pointers, and the uncommitted addresses that an extensible KV
    cache's storage also spans stay unregistered. The probe stores and loads
    an interior block, like real transfers, and leaves no file behind;
    shutdown releases everything."""
    shared = torch.zeros(6, 2 * _PAGE_SIZE, dtype=torch.int8, device="cuda")
    other = torch.zeros(6, _PAGE_SIZE, dtype=torch.int8, device="cuda")
    kv_caches = CanonicalKVCaches(
        tensors=[
            CanonicalKVCacheTensor(shared[:4, :_PAGE_SIZE], _PAGE_SIZE),
            CanonicalKVCacheTensor(shared[:4, _PAGE_SIZE:], _PAGE_SIZE),
            CanonicalKVCacheTensor(other[:4], _PAGE_SIZE),
        ],
        group_data_refs=[],
    )
    w = _make_worker(
        mapper, kv_caches, tmp_path, nixl_backend_params={"thread_count": 8}
    )

    dev = shared.device.index
    assert nixl.backends == {"GDS_MT": {"thread_count": "8"}}
    assert nixl.regs == [
        (
            "VRAM",
            [
                (shared.data_ptr(), 4 * 2 * _PAGE_SIZE, dev, ""),
                (other.data_ptr(), 4 * _PAGE_SIZE, dev, ""),
            ],
        )
    ]
    probe = (shared[3].data_ptr(), _PAGE_SIZE, dev)
    assert [(x.op, [p[0] for p in x.pairs]) for x in nixl.posted] == [
        ("WRITE", [probe]),
        ("READ", [probe]),
    ]
    assert _files_under(tmp_path) == []

    w.shutdown()
    assert nixl.regs == [] and nixl.live == [] and not _dispatcher_alive()
    assert nixl.dropped


@pytest.mark.parametrize(
    "fail, error",
    [
        ("create_backend", r"'GDS_MT' \(plugins: \['GDS', 'GDS_MT'\]\)"),
        ("register_VRAM", "NIXL_ERR_BACKEND"),
        ("io_WRITE", "probe failed"),
        ("io_READ", "probe failed"),
    ],
)
def test_init_failure_raises_and_releases_everything(
    nixl, mapper, kv_caches, tmp_path, fail, error
):
    """A missing backend, a failed registration, or a probe that cannot do
    I/O under root_dir fails init without leaking registrations, transfers,
    file descriptors, the dispatcher thread, or probe files."""
    nixl.fail = fail
    fds = _open_fds()

    with pytest.raises(RuntimeError, match=error):
        _make_worker(mapper, kv_caches, tmp_path)

    assert nixl.regs == [] and nixl.live == [] and not _dispatcher_alive()
    assert _open_fds() == fds and _files_under(tmp_path) == []


def test_hung_probe_fails_init_and_keeps_what_it_uses(
    nixl, mapper, kv_caches, tmp_path, kept_alive
):
    """A probe transfer that never finishes is abandoned and fails init
    instead of hanging it. The agent and the KV cache stay alive, and the
    KV cache stays registered, because the transfer may still use them."""
    nixl.hold = True

    try:
        with pytest.raises(RuntimeError, match="not done after"):
            _make_worker(mapper, kv_caches, tmp_path, nixl_xfer_timeout_s=0.1)
        _wait_until(lambda: not _dispatcher_alive())
        assert [t for t, _ in nixl.regs] == ["VRAM", "FILE"]
        assert len(kept_alive) == 1
    finally:
        nixl.complete()
    assert _files_under(tmp_path) == []


def test_null_backend_params_mean_none(nixl, make_worker, kv_caches):
    make_worker(kv_caches, nixl_backend_params=None)
    assert nixl.backends == {"GDS_MT": {}}


def test_none_backend_params_are_skipped(nixl, make_worker, kv_caches):
    make_worker(kv_caches, nixl_backend_params={"a": None, "b": 1})
    assert nixl.backends == {"GDS_MT": {"b": "1"}}


def test_backend_params_booleans_are_lowercase(nixl, make_worker, kv_caches):
    make_worker(kv_caches, nixl_backend_params={"a": True, "b": False})
    assert nixl.backends == {"GDS_MT": {"a": "true", "b": "false"}}


def test_backend_params_must_be_a_mapping(nixl, make_worker, kv_caches):
    with pytest.raises(ValueError, match="nixl_backend_params must be a mapping"):
        make_worker(kv_caches, nixl_backend_params="thread_count=8")


def test_missing_nixl_raises(monkeypatch, mapper, kv_caches, tmp_path):
    monkeypatch.setattr(nixl_utils, "NixlWrapper", None)

    with pytest.raises(RuntimeError, match="requires the nixl package"):
        _make_worker(mapper, kv_caches, tmp_path)


@pytest.mark.parametrize("installed", ["1.5.2", None, "1.6.0"])
def test_gds_batch_backend_needs_nixl_1_6(
    nixl, monkeypatch, mapper, kv_caches, tmp_path, installed
):
    """NIXL's GDS (batch) backend before 1.6 reports failed and short I/O as
    successful, so it is refused, also when the version is unknown, rather
    than risk publishing corrupt blocks."""
    monkeypatch.setattr(nixl_utils, "get_nixl_version", lambda: installed)

    if installed == "1.6.0":
        _make_worker(mapper, kv_caches, tmp_path, nixl_backend="GDS").shutdown()
        assert nixl.backends == {"GDS": {}}
    else:
        with pytest.raises(RuntimeError, match="requires NIXL >= 1.6.0"):
            _make_worker(mapper, kv_caches, tmp_path, nixl_backend="GDS")
        assert nixl.backends == {}


def test_read_mode_skips_the_write_probe(nixl, mapper, kv_caches, tmp_path):
    """A read-only connector may point at a read-only root_dir."""
    w = _make_worker(mapper, kv_caches, tmp_path, access_mode="read")

    assert nixl.posted == []
    w.shutdown()


def test_store_and_load_put_every_layer_at_its_file_offset(
    nixl, make_worker, mapper, tmp_path
):
    """One WRITE carries every (layer, block) op of a job at its offset in the
    file layout (here two layers, the job starting at file position 1), files
    are published whole, and a load into other blocks reads the same pages."""
    kv_caches = _kv_caches(num_tensors=2)
    w = make_worker(kv_caches)
    keys = _keys(2)
    fds = _open_fds()

    w.submit_store(1, _ptrs(kv_caches, [3, 1, 6], 1), FSLoadStoreSpec(keys))
    w.wait({1})
    (result,) = w.get_finished()

    assert result.success and result.transfer_size == 6 * _PAGE_SIZE
    (store,) = nixl.posted
    assert store.op == "WRITE"
    pages = {
        (fd, offset // _PAGE_SIZE): ptr for (ptr, _, _), (offset, _, fd) in store.pairs
    }
    first, second = sorted({fd for fd, _ in pages})
    # Layer d, block b of a file sits at page d * blocks_per_file + b.
    assert pages == {
        (first, 1): _block_ptr(kv_caches, 3, 0),
        (first, 3): _block_ptr(kv_caches, 3, 1),
        (second, 0): _block_ptr(kv_caches, 1, 0),
        (second, 1): _block_ptr(kv_caches, 6, 0),
        (second, 2): _block_ptr(kv_caches, 1, 1),
        (second, 3): _block_ptr(kv_caches, 6, 1),
    }
    with open(mapper.get_file_name(keys[1]), "rb") as f:
        assert f.read() == b"".join(
            bytes([_tag(pages[(second, p)])]) * _PAGE_SIZE for p in range(4)
        )
    assert not [f for f in _files_under(tmp_path) if f.endswith(".tmp")]

    w.submit_load(2, FSLoadStoreSpec(keys), _ptrs(kv_caches, [5, 7, 2], 1))
    w.wait({2})
    (result,) = w.get_finished()

    (load,) = nixl.posted[1:]
    assert result.success and load.op == "READ"
    # Stores wrote "<path>_<uuid>.tmp"; each load page reads its final path.
    stored = {(nixl.paths[fd].rsplit("_", 1)[0], page) for fd, page in pages}
    loaded = {
        (nixl.paths[file_id], offset // _PAGE_SIZE)
        for _, (offset, _, file_id) in load.pairs
    }
    assert loaded == stored and len(load.pairs) == len(pages)
    assert _open_fds() == fds and nixl.regs[1:] == [] and nixl.live == []


def test_store_skips_existing_file(worker, nixl, kv_caches, tmp_path):
    """File names are content hashes, so an existing file is not rewritten."""
    existing = tmp_path / "existing.bin"
    existing.write_bytes(b"existing")
    ops = [FileOp(_block_ptr(kv_caches, 2), _PAGE_SIZE, 0)]

    (completion,) = _submit(
        worker, [(str(existing), ops), (str(tmp_path / "new.bin"), ops)], True
    )
    completion.result(timeout=_TIMEOUT_S)

    assert existing.read_bytes() == b"existing"
    (xfer,) = nixl.posted
    assert len(xfer.pairs) == 1
    assert (tmp_path / "new.bin").stat().st_size == _PAGE_SIZE


def test_file_without_ops_is_neither_stored_nor_registered(
    worker, nixl, kv_caches, tmp_path
):
    """A pipeline stage without a cache group yields a file with no ops."""
    ops = [FileOp(_block_ptr(kv_caches, 2), _PAGE_SIZE, 0)]

    (completion,) = _submit(
        worker,
        [(str(tmp_path / "empty.bin"), []), (str(tmp_path / "new.bin"), ops)],
        True,
    )
    completion.result(timeout=_TIMEOUT_S)

    assert _files_under(tmp_path) == ["new.bin"]
    (xfer,) = nixl.posted
    assert len(xfer.pairs) == 1


@pytest.mark.parametrize(
    "fail", ["mkdir", "open", "register_FILE", "transfer", "io_WRITE"]
)
def test_failed_store_publishes_nothing_and_closes_its_files(
    worker, nixl, kv_caches, tmp_path, fail
):
    """A store that fails to create a directory, to open (register) a file
    after its first one was created, to register, to post, or in flight
    raises, publishes no file, removes its temp files (also those of files
    whose ops may have landed) and leaves no file open."""
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    paths = [tmp_path / "b0.bin", tmp_path / "sub" / "b1.bin"]
    if fail == "mkdir":
        # A file where the second file's directory should be.
        paths[1].parent.write_bytes(b"")
    elif fail == "open":
        # Its temp file name exceeds NAME_MAX.
        paths[1] = tmp_path / ("b" * 230 + ".bin")
    else:
        nixl.fail = fail
    fds = _open_fds()

    (completion,) = _submit(worker, [(str(p), ops) for p in paths], True)

    with pytest.raises((RuntimeError, OSError)):
        completion.result(timeout=_TIMEOUT_S)
    assert [f for f in _files_under(tmp_path) if f != "sub"] == []
    assert _open_fds() == fds and nixl.regs[1:] == [] and nixl.live == []


@pytest.mark.parametrize("missing", [False, True])
def test_load_of_missing_or_short_file_fails(
    worker, nixl, kv_caches, tmp_path, missing
):
    """A missing file (e.g. deleted after lookup) or a short one (e.g.
    truncated) fails the job, which the connector reports as a failed load,
    and the files it did open are closed. Stores skip existing files, so the
    short file is removed for the block to be stored again, and the complete
    file is kept."""
    complete = tmp_path / "complete.bin"
    complete.write_bytes(bytes(2 * _PAGE_SIZE))
    other = tmp_path / "other.bin"
    if not missing:
        other.write_bytes(bytes(_PAGE_SIZE))
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, _PAGE_SIZE)]
    fds = _open_fds()

    (completion,) = _submit(worker, [(str(complete), ops), (str(other), ops)], False)

    with pytest.raises(RuntimeError):
        completion.result(timeout=_TIMEOUT_S)
    assert complete.exists() and not other.exists()
    assert _open_fds() == fds and nixl.regs[1:] == [] and nixl.live == []


def test_transfer_waits_for_ready_event(worker, nixl, kv_caches, tmp_path):
    """Device data is only valid once the ready event completes, so the
    transfer must not be posted before it."""
    event_done_at_post: list[bool] = []
    event = torch.Event()
    nixl.on_post = lambda xfer: event_done_at_post.append(event.query())
    torch.cuda._sleep(100_000_000)
    event.record()
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]

    (completion,) = worker.submit_io([(str(tmp_path / "b.bin"), ops)], True, event)
    completion.result(timeout=_TIMEOUT_S)

    assert event_done_at_post == [True]


def test_transfers_finish_independently_within_the_file_limit(
    nixl, make_worker, kv_caches, tmp_path
):
    """A large job is split into transfers of at most 32 files, each with one
    file registration call, transfers are posted only while
    nixl_max_inflight_files allows, a later transfer can finish first, and no
    transfer is released before it is done."""
    w = make_worker(kv_caches, nixl_max_inflight_files=32)
    nixl.hold = True
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    big = _submit(w, [(str(tmp_path / f"a{i}.bin"), ops) for i in range(40)], True)
    (small,) = _submit(w, [(str(tmp_path / "b.bin"), ops)], True)

    assert len(big) == 2
    _wait_until(lambda: len(nixl.posted) == 1)
    # The dispatcher has polled the first transfer, yet held back the next.
    _wait_until(lambda: nixl.posted[0].polls >= 2)
    assert len(nixl.posted) == 1
    assert len(nixl.posted[0].pairs) == 32 and not big[0].done()
    assert [len(descs) for t, descs in nixl.regs if t == "FILE"] == [32]
    nixl.complete()
    _wait_until(lambda: len(nixl.posted) == 3)
    nixl.complete(nixl.posted[2])
    small.result(timeout=_TIMEOUT_S)
    assert not big[1].done()
    nixl.complete()
    for f in big:
        f.result(timeout=_TIMEOUT_S)
    assert len(_files_under(tmp_path)) == 41


def test_shutdown_drains_in_flight_transfers(nixl, make_worker, kv_caches, tmp_path):
    """Shutdown waits for in-flight transfers before releasing the files and
    the device memory registration they use."""
    w = make_worker(kv_caches)
    nixl.hold = True
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    (completion,) = _submit(w, [(str(tmp_path / "b.bin"), ops)], True)
    _wait_until(lambda: len(nixl.live) == 1)
    (xfer,) = nixl.live

    shutdown = threading.Thread(target=w.shutdown)
    shutdown.start()
    polls = xfer.polls
    _wait_until(lambda: xfer.polls > polls + 2)
    assert shutdown.is_alive() and nixl.regs[0][0] == "VRAM"

    nixl.complete()
    shutdown.join(timeout=_TIMEOUT_S)
    assert not shutdown.is_alive() and completion.result() is None
    assert nixl.regs == [] and nixl.live == [] and nixl.violations == []
    assert not _dispatcher_alive()


def test_unreleasable_transfer_is_abandoned_and_keeps_the_kv_cache(
    nixl, make_worker, kv_caches, tmp_path
):
    """A transfer NIXL cannot release may still be in flight, so its job is
    abandoned (fatal) and the KV cache stays registered after shutdown."""
    w = make_worker(kv_caches)
    path = str(tmp_path / "a.bin")
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    (store,) = _submit(w, [(path, ops)], True)
    assert store.result(timeout=_TIMEOUT_S) is None
    nixl.fail = "release"

    (load,) = _submit(w, [(path, ops)], False)

    with pytest.raises(AbandonedIOError, match="could not be released"):
        load.result(timeout=_TIMEOUT_S)
    w.shutdown()
    assert [t for t, _ in nixl.regs] == ["VRAM", "FILE"] and not nixl.dropped


@pytest.mark.parametrize("how", ["unpollable", "stuck"])
def test_unpollable_or_stuck_store_is_abandoned_without_its_temp_files(
    nixl, make_worker, kv_caches, tmp_path, how
):
    """A store whose state cannot be read, or that does not finish in time,
    may still be in flight: its job is abandoned (fatal), the KV cache stays
    registered, and its temp files are removed."""
    w = make_worker(kv_caches, nixl_xfer_timeout_s=0.1)
    nixl.hold = True
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    (store,) = _submit(w, [(str(tmp_path / "a.bin"), ops)], True)
    _wait_until(lambda: len(nixl.live) == 1)
    if how == "unpollable":
        nixl.fail = "poll"

    with pytest.raises(AbandonedIOError, match="state unknown|not done after"):
        store.result(timeout=_TIMEOUT_S)
    w.shutdown()
    assert [t for t, _ in nixl.regs] == ["VRAM", "FILE"] and not nixl.dropped
    assert _files_under(tmp_path) == []


def test_pending_transfer_is_in_flight(nixl, make_worker, kv_caches, tmp_path):
    """A transfer NIXL reports as PEND may still read or write its blocks, so
    it is neither released nor deregistered until it is done."""
    w = make_worker(kv_caches)
    nixl.hold = True
    nixl.in_flight_state = "PEND"
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    (store,) = _submit(w, [(str(tmp_path / "a.bin"), ops)], True)
    _wait_until(lambda: len(nixl.live) == 1)
    (xfer,) = nixl.posted
    _wait_until(lambda: xfer.polls > 2)

    assert not store.done() and xfer.releases == 0

    nixl.complete()
    assert store.result(timeout=_TIMEOUT_S) is None


def test_failed_deregistration_stops_posting_without_pinning_the_kv_cache(
    nixl, make_worker, kv_caches, tmp_path, kept_alive
):
    """If NIXL cannot close a released transfer's files, its job fails
    (not fatal) and its temp files are removed. No further transfer is
    posted, but the KV cache is not kept alive, as no transfer uses it."""
    w = make_worker(kv_caches)
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    nixl.fail = "deregister"

    (store,) = _submit(w, [(str(tmp_path / "a.bin"), ops)], True)
    with pytest.raises(RuntimeError, match="could not be released") as e:
        store.result(timeout=_TIMEOUT_S)
    assert not isinstance(e.value, AbandonedIOError)
    assert _files_under(tmp_path) == []
    (next_store,) = _submit(w, [(str(tmp_path / "b.bin"), ops)], True)
    with pytest.raises(RuntimeError, match="stopped"):
        next_store.result(timeout=_TIMEOUT_S)
    w.shutdown()
    assert kept_alive == []


@pytest.mark.parametrize("access_mode", ["readwrite", "read"])
def test_short_file_is_removed_even_if_the_release_fails(
    nixl, make_worker, kv_caches, tmp_path, access_mode
):
    """A failed release must not leave the short file of a failed load, which
    stores would skip forever, also for an instance that only reads."""
    w = make_worker(kv_caches, access_mode=access_mode)
    short = tmp_path / "short.bin"
    short.write_bytes(bytes(_PAGE_SIZE))
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, _PAGE_SIZE)]
    nixl.fail = "release"

    (load,) = _submit(w, [(str(short), ops)], False)

    with pytest.raises(AbandonedIOError):
        load.result(timeout=_TIMEOUT_S)
    assert not short.exists()


def test_stuck_load_removes_its_short_file(nixl, make_worker, kv_caches, tmp_path):
    """A load given up as stuck must not leave its short file either."""
    w = make_worker(kv_caches, nixl_xfer_timeout_s=0.1)
    nixl.hold = True
    short = tmp_path / "short.bin"
    short.write_bytes(bytes(_PAGE_SIZE))
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, _PAGE_SIZE)]

    (load,) = _submit(w, [(str(short), ops)], False)

    with pytest.raises(AbandonedIOError, match="not done after"):
        load.result(timeout=_TIMEOUT_S)
    assert not short.exists()


def test_stopped_worker_refuses_new_jobs(nixl, make_worker, kv_caches, tmp_path):
    """After a transfer is abandoned, jobs are refused instead of failing as
    I/O errors, so a refused load is recomputed."""
    w = make_worker(kv_caches)
    path = str(tmp_path / "a.bin")
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    (store,) = _submit(w, [(path, ops)], True)
    assert store.result(timeout=_TIMEOUT_S) is None
    assert w.submit_load(1, FSLoadStoreSpec(_keys(1)), _ptrs(kv_caches, [1]))
    nixl.fail = "release"
    (load,) = _submit(w, [(path, ops)], False)
    with pytest.raises(AbandonedIOError):
        load.result(timeout=_TIMEOUT_S)

    assert not w.submit_load(2, FSLoadStoreSpec(_keys(1)), _ptrs(kv_caches, [1]))
    assert not w.submit_store(3, _ptrs(kv_caches, [1]), FSLoadStoreSpec(_keys(1)))


def test_abandoned_transfer_is_released_once_nixl_finishes_it(
    nixl, make_worker, kv_caches, tmp_path, monkeypatch, kept_alive
):
    """What an abandoned transfer uses is kept only until NIXL reports it
    finished: then its handle, files and the KV cache registration go."""
    monkeypatch.setattr(nixl_worker, "_REAPER_POLL_S", 0.01)
    w = make_worker(kv_caches, nixl_xfer_timeout_s=0.1)
    nixl.hold = True
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    (store,) = _submit(w, [(str(tmp_path / "a.bin"), ops)], True)
    with pytest.raises(AbandonedIOError, match="not done after"):
        store.result(timeout=_TIMEOUT_S)
    w.shutdown()
    (xfer,) = nixl.posted
    assert len(kept_alive) == 1 and xfer.releases == 0

    nixl.complete()

    _wait_until(lambda: kept_alive == [])
    assert xfer.releases == 1 and nixl.regs == [] and nixl.violations == []


def test_nonpositive_xfer_timeout_raises(nixl, mapper, kv_caches, tmp_path):
    with pytest.raises(ValueError, match="nixl_xfer_timeout_s"):
        _make_worker(mapper, kv_caches, tmp_path, nixl_xfer_timeout_s=0)


class _DispatcherBug(BaseException):
    pass


def test_dispatcher_failure_abandons_stuck_transfers(
    nixl, make_worker, kv_caches, tmp_path
):
    """If the dispatcher dies with a transfer that never finishes, the transfer
    is abandoned after a bound (its job is fatal), and shutdown returns while
    keeping the KV cache registered."""
    w = make_worker(kv_caches, nixl_xfer_timeout_s=0.1)
    nixl.hold = True
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    (stuck,) = _submit(w, [(str(tmp_path / "a.bin"), ops)], True)
    _wait_until(lambda: len(nixl.live) == 1)
    nixl.fail = "dispatcher_bug"

    _submit(w, [(str(tmp_path / "b.bin"), ops)], True)

    with pytest.raises(AbandonedIOError, match="not done after"):
        stuck.result(timeout=_TIMEOUT_S)
    w.shutdown()
    assert not _dispatcher_alive() and nixl.regs[0][0] == "VRAM"


def test_dispatcher_failure_finishes_in_flight_work_and_refuses_new_jobs(
    nixl, make_worker, kv_caches, tmp_path
):
    """If the dispatcher itself dies (not a transfer error), a transfer that is
    still in flight is finished before its future completes and before its
    memory can be deregistered, transfers not posted yet fail with an error
    instead of hanging, and later submissions are refused."""
    w = make_worker(kv_caches)
    nixl.hold = True
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    (in_flight,) = _submit(w, [(str(tmp_path / "a.bin"), ops)], True)
    _wait_until(lambda: len(nixl.live) == 1)
    nixl.fail = "dispatcher_bug"

    (failed,) = _submit(w, [(str(tmp_path / "b.bin"), ops)], True)

    with pytest.raises(RuntimeError, match="dispatcher failed"):
        failed.result(timeout=_TIMEOUT_S)
    with pytest.raises(RuntimeError, match="shut down"):
        _submit(w, [(str(tmp_path / "c.bin"), ops)], True)
    assert not w.submit_load(2, FSLoadStoreSpec(_keys(1)), _ptrs(kv_caches, [1]))
    assert not in_flight.done()
    nixl.complete()
    assert in_flight.result(timeout=_TIMEOUT_S) is None
    assert _files_under(tmp_path) == ["a.bin"]
    assert nixl.regs[1:] == [] and nixl.live == [] and nixl.violations == []


def test_dispatcher_failure_while_polling_keeps_finished_transfers(
    nixl, make_worker, kv_caches, tmp_path
):
    """If the dispatcher dies while polling, transfers it already finished in
    that pass keep their result and are not polled or released again. One it
    can no longer poll is abandoned, which makes its job fatal."""
    w = make_worker(kv_caches)
    nixl.hold = True
    ops = [FileOp(_block_ptr(kv_caches, 1), _PAGE_SIZE, 0)]
    (first,) = _submit(w, [(str(tmp_path / "a.bin"), ops)], True)
    (second,) = _submit(w, [(str(tmp_path / "b.bin"), ops)], True)
    _wait_until(lambda: len(nixl.live) == 2)
    xfer_a, xfer_b = nixl.posted

    def fail_on_second(xfer: FakeXfer) -> None:
        # Only once the first transfer was finished in the same poll pass.
        if xfer is xfer_b and xfer_a.releases:
            raise _DispatcherBug

    nixl.on_check = fail_on_second
    nixl.complete(xfer_a)

    assert first.result(timeout=_TIMEOUT_S) is None
    with pytest.raises(AbandonedIOError, match="dispatcher failed"):
        second.result(timeout=_TIMEOUT_S)
    assert xfer_a.releases == 1 and xfer_b.releases == 0
    assert _files_under(tmp_path) == ["a.bin"]
