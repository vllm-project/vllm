# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail-stop deadlines for transfers whose device work cannot be cancelled safely."""

import math
import os
import threading
from types import TracebackType
from typing import Self


def validate_transfer_timeout(timeout_s: float | None) -> None:
    if timeout_s is None:
        return
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("transfer_timeout_s must be finite and greater than zero")


class TransferDeadline:
    """Exit the process if an operation outlives its opt-in deadline.

    A client timeout or a returned exception does not stop outstanding GPU writes.
    Terminating the process keeps a stalled transfer from being retried against
    a model that those writes may still modify.
    """

    def __init__(self, timeout_s: float | None, operation: str) -> None:
        validate_transfer_timeout(timeout_s)
        self._operation = operation
        self._lock = threading.Lock()
        self._finished = False
        self._timer = (
            None if timeout_s is None else threading.Timer(timeout_s, self._expire)
        )
        if self._timer is not None:
            self._timer.daemon = True

    def __enter__(self) -> Self:
        if self._timer is not None:
            self._timer.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._timer is not None:
            with self._lock:
                self._finished = True
                self._timer.cancel()

    def _expire(self) -> None:
        with self._lock:
            if self._finished:
                return
            try:
                os.set_blocking(2, False)
                os.write(
                    2,
                    (
                        f"NCCL weight transfer deadline exceeded: {self._operation}; "
                        "restart_required=true; exiting with code 70\n"
                    ).encode(),
                )
            except OSError:
                pass
            finally:
                os._exit(70)
