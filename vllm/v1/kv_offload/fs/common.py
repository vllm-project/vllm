# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import uuid
from dataclasses import dataclass, field
from typing import BinaryIO

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import LoadStoreSpec, OffloadKey

logger = init_logger(__name__)


class FSLoadStoreSpec(LoadStoreSpec):
    """Spec for loading/storing KV blocks from a filesystem tier.

    Carries content-addressed OffloadKeys that the worker resolves to
    file paths via a FileMapper.
    """

    def __init__(self, keys: list[OffloadKey]):
        self.keys = keys
        # The scheduler makes one spec for all ranks, so the ranks that write a
        # file together get the same ID, and no other store has it.
        self.store_id = uuid.uuid4().hex


def temp_file_name(file_path: str, store_id: str) -> str:
    return f"{file_path}_{store_id}.tmp"


def remove_temp_file(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning("Failed to remove temp file %s: %s", path, e)


@dataclass(frozen=True, slots=True)
class FileLayout:
    """Which part of a file a worker stores, and who stores the rest."""

    # Shorter files are extended to this size. If several ranks write a file, it is
    # the exact size, and their marks follow. It must then be a multiple of the host
    # page size, because direct I/O must not touch the page with the marks.
    min_size: int = 0
    # Where this worker's slot starts. Canonical pages start at 0 on every rank.
    slot_offset: int = 0
    # Ranks that store a file together, and this worker's index among them. With
    # canonical_layout, not every one has bytes to write.
    num_ranks: int = 1
    rank_index: int = 0


@dataclass(slots=True)
class StoreFile:
    """A file that is being stored.

    All ranks write into one temp file. Behind min_size, each rank has a byte in
    which it marks that it is done. The rank that finds all marks cuts them off and
    renames the file. So a reader never sees a file that lacks a rank's bytes, and no
    rank waits for another. If a rank fails, the scheduler removes the temp file. If
    only other ranks have bytes for the file, a rank just calls begin() and finish().

    The temp file can disappear while ranks still write, and a backend may then
    create a new one. So each rank opens its descriptor for the mark before it
    writes, and before the rename the path must still name the file with the marks.
    """

    path: str
    # The same for all ranks of this store, and used by no other store.
    store_id: str
    layout: FileLayout
    _file: BinaryIO = field(init=False, repr=False)

    @property
    def tmp_path(self) -> str:
        return temp_file_name(self.path, self.store_id)

    def begin(self) -> bool:
        """Returns whether this rank must write into the temp file. It must then
        call finish(), or discard() after a failure."""
        # File names are content hashes: an existing file holds this block.
        exists = os.path.exists(self.path)
        if exists and self.layout.num_ranks == 1:
            return False
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fd = os.open(self.tmp_path, os.O_CREAT | os.O_RDWR, 0o644)
        self._file = os.fdopen(fd, "r+b", buffering=0)
        if exists:
            # Another rank may have started to write.
            with self._file:
                self._mark(written=False)
        return not exists

    def finish(self) -> None:
        """Mark this rank as done, and publish the file if it is the last one. All
        bytes of this rank must be in the temp file."""
        with self._file:
            shared = self.layout.num_ranks > 1
            if shared and not self._mark(written=True):
                return
            stat = os.fstat(self._file.fileno())
            if shared or stat.st_size < self.layout.min_size:
                os.ftruncate(self._file.fileno(), self.layout.min_size)
            try:
                if not os.path.samestat(stat, os.stat(self.tmp_path)):
                    raise RuntimeError(f"{self.tmp_path} was removed during the store")
                os.replace(self.tmp_path, self.path)
            except FileExistsError:
                # Some shared filesystems fail the rename with EEXIST instead of
                # replacing; another writer already published this block.
                remove_temp_file(self.tmp_path)
            except FileNotFoundError:
                # Two ranks can find all marks. Then the other one was faster.
                if not os.path.exists(self.path):
                    raise

    def discard(self) -> None:
        """Clean up after a failure."""
        self._file.close()
        # Other ranks may still write into a shared temp file.
        if self.layout.num_ranks == 1:
            remove_temp_file(self.tmp_path)

    def _mark(self, written: bool) -> bool:
        """Mark this rank as done. Returns whether all ranks wrote the file, so that
        this one must publish it. Removes the temp file if all ranks are done and
        one skipped."""
        fd, num_ranks = self._file.fileno(), self.layout.num_ranks
        mark = b"w" if written else b"s"
        os.pwrite(fd, mark, self.layout.min_size + self.layout.rank_index)
        marks = os.pread(fd, num_ranks, self.layout.min_size)
        if len(marks) < num_ranks or 0 in marks:
            return False
        if b"s" in marks:
            remove_temp_file(self.tmp_path)
            return False
        return True
