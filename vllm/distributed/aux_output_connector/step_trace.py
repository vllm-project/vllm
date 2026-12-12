# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock
from typing import BinaryIO

import numpy as np

from vllm.logger import init_logger

logger = init_logger(__name__)


class RoutedExpertsStepTrace:
    """Write a JSONL index of batches and their raw expert ID arrays."""

    def __init__(self, directory: str, dp_rank: int, max_bytes: int = 1 << 30):
        self._directory = directory
        self._dp_rank = dp_rank
        self._max_bytes = max_bytes
        self._bytes_written = 0
        self._row_offset = 0
        self._enabled = True
        self._lock = Lock()
        self._files = ExitStack()
        self._data: BinaryIO | None = None
        self._index: BinaryIO | None = None

    def append(
        self,
        rows: np.ndarray,
        request_ids: list[str],
        token_starts: np.ndarray,
        query_start_loc: np.ndarray,
        num_rejected: np.ndarray,
    ) -> None:
        with self._lock:
            if self._enabled:
                self._write(
                    rows, request_ids, token_starts, query_start_loc, num_rejected
                )

    def _write(
        self,
        rows: np.ndarray,
        request_ids: list[str],
        token_starts: np.ndarray,
        query_start_loc: np.ndarray,
        num_rejected: np.ndarray,
    ) -> None:
        record = {
            "row_offset": self._row_offset,
            "shape": rows.shape,
            "dtype": rows.dtype.str,
            "request_ids": request_ids,
            "token_starts": token_starts.tolist(),
            "query_start_loc": query_start_loc.tolist(),
            "num_rejected": num_rejected.tolist(),
        }
        entry = (json.dumps(record, separators=(",", ":")) + "\n").encode()
        step_bytes = rows.nbytes + len(entry)
        if self._bytes_written + step_bytes > self._max_bytes:
            logger.info("Routed expert step trace reached its byte limit.")
            self._close_locked()
            return

        try:
            if self._data is None:
                root = Path(self._directory)
                root.mkdir(parents=True, exist_ok=True)
                path = Path(mkdtemp(prefix=f"dp{self._dp_rank}-", dir=root))
                self._data = self._files.enter_context(
                    (path / "experts.bin").open("xb")
                )
                self._index = self._files.enter_context(
                    (path / "steps.jsonl").open("xb")
                )
            assert self._index is not None
            rows.tofile(self._data)
            self._index.write(entry)
            self._index.flush()
        except OSError:
            logger.warning("Failed to write routed expert step trace.", exc_info=True)
            self._close_locked()
            return
        self._row_offset += len(rows)
        self._bytes_written += step_bytes

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        self._enabled = False
        try:
            self._files.close()
        except OSError:
            logger.warning("Failed to close routed expert step trace.", exc_info=True)
