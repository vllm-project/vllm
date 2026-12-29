# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class WeightVersionState:
    current: str = "default"
    finished: str | None = None

    def set(self, version: str, *, from_finish: bool = False) -> None:
        self.current = version
        if not from_finish:
            self.finished = None

    def finish(
        self, version: str | None, collective_rpc: Callable[[str], list[Any]]
    ) -> None:
        if (
            version is not None
            and version == self.finished
            and not any(collective_rpc("has_unfinished_weight_update"))
        ):
            return
        self.finished = None
        collective_rpc("finish_weight_update")
        self.finished = version
