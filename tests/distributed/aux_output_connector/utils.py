# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import regex as re

from vllm.distributed.aux_output_connector.object_store import (
    AuxObjectWriter,
    MooncakeAuxObjectStore,
)


class FakeMooncake:
    def __init__(self, code=0):
        self.code = code
        self.objects = {}
        self.writes = []
        self.configs = []
        self.closed = False
        self.patterns = []

    def put_batch(self, keys, values, config):
        self.writes.append(list(keys))
        self.configs.append(config)
        if self.code == 0:
            for key, value in zip(keys, values, strict=True):
                self.objects.setdefault(key, value)
        return self.code

    def remove_by_regex(self, pattern, force):
        self.patterns.append(pattern)
        removed = [key for key in self.objects if re.search(pattern, key)]
        for key in removed:
            del self.objects[key]
        return len(removed)

    def remove(self, key, force):
        return 0 if self.objects.pop(key, None) is not None else -704

    def get(self, key):
        return self.objects.get(key, b"")

    def close(self):
        self.closed = True


class DictObjectStore:
    """`AuxObjectStore` on a dict, as a store other than Mooncake."""

    created: list["DictObjectStore"] = []

    def __init__(self, **extra_config):
        self.extra_config = extra_config
        self.objects = {}

    @classmethod
    def create(cls, **extra_config):
        cls.created.append(cls(**extra_config))
        return cls.created[-1]

    def put_batch(self, keys, values):
        for key, value in zip(keys, values, strict=True):
            self.objects.setdefault(key, value)

    def get(self, key):
        return self.objects.get(key)

    def remove_prefix(self, prefix):
        for key in [key for key in self.objects if key.startswith(prefix)]:
            del self.objects[key]

    def remove(self, keys):
        for key in keys:
            self.objects.pop(key, None)

    def close(self):
        pass


class FileObjectStore:
    """Share test objects between engine workers and the client process."""

    def __init__(self, directory: str):
        self.directory = Path(directory)

    @classmethod
    def create(cls, directory: str):
        return cls(directory)

    def _path(self, key: str) -> Path:
        return self.directory / ("object-" + quote(key, safe=""))

    def put_batch(self, keys, values):
        for key, value in zip(keys, values, strict=True):
            with NamedTemporaryFile(dir=self.directory, delete=False) as pending:
                path = Path(pending.name)
                try:
                    pending.write(value)
                    pending.flush()
                    os.link(path, self._path(key))
                except FileExistsError:
                    pass
                finally:
                    path.unlink()

    def get(self, key):
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            return None

    def remove_prefix(self, prefix):
        for path in self.directory.glob(self._path(prefix).name + "*"):
            path.unlink(missing_ok=True)

    def remove(self, keys):
        for key in keys:
            self._path(key).unlink(missing_ok=True)

    def close(self):
        pass


def fake_store(code=0):
    client = FakeMooncake(code)
    return client, MooncakeAuxObjectStore(client, None)


def _writer_busy(writer: AuxObjectWriter) -> bool:
    with writer._cond:
        return bool(writer._pending or writer._active or writer._markers)


def wait_for_writer(writer: AuxObjectWriter, interval_s: float = 0.01) -> None:
    deadline = time.monotonic() + 5
    while _writer_busy(writer) and time.monotonic() < deadline:
        time.sleep(interval_s)
    with writer._cond:
        assert not writer._pending and not writer._active and not writer._markers
