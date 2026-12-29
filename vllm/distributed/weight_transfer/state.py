# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any


class WeightUpdateState(enum.StrEnum):
    COMMITTED = "committed"
    INCOMPLETE = "incomplete"
    POISONED = "poisoned"

    @classmethod
    def worst(cls, states: Iterable[str]) -> "WeightUpdateState":
        order = list(cls)
        return max(map(cls, states), key=order.index, default=cls.COMMITTED)

    @classmethod
    def merge_info(
        cls, infos: Sequence[tuple[str, str]]
    ) -> tuple[str, "WeightUpdateState"]:
        version = infos[0][0]
        if any(v != version for v, _ in infos):
            raise RuntimeError(
                f"Engines returned different get_weight_info results: {infos}"
            )
        return version, cls.worst(state for _, state in infos)


@dataclass
class WeightVersionState:
    current: str = "default"
    finished: str | None = None
    pending_commit: bool = False

    def set(self, version: str, *, from_finish: bool = False) -> None:
        self.current = version
        self.pending_commit = False
        if not from_finish:
            self.finished = None

    def finish(
        self, version: str | None, collective_rpc: Callable[[str], list[Any]]
    ) -> None:
        if (
            version is not None
            and version == self.finished
            and not any(collective_rpc("has_incomplete_weight_update"))
        ):
            return
        self.finished = None
        collective_rpc("finish_weight_update")
        self.finished = version
        self.pending_commit = version is not None

    def get_info(self, collective_rpc: Callable[[str], list[Any]]) -> tuple[str, str]:
        states = list(collective_rpc("get_weight_update_state"))
        if self.pending_commit:
            states.append(WeightUpdateState.INCOMPLETE)
        return self.current, WeightUpdateState.worst(states).value
