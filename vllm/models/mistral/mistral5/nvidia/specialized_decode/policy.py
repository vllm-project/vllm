# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which implementation each stage runs, by the rows of the step."""

import importlib
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import regex as re
from torch import nn

from vllm.logger import init_logger

from .stages import STAGES, Stage

if TYPE_CHECKING:
    from . import DecodeConfig

logger = init_logger(__name__)

# Stage name -> implementation name -> "module:class", relative to this package.
# "stock" (`stock.py`) always exists.
IMPLEMENTATIONS: dict[str, dict[str, str]] = {stage.name: {} for stage in STAGES}
IMPLEMENTATIONS["gdp"]["fused"] = "gdp:FusedGdp"
IMPLEMENTATIONS["attention"]["fused"] = "attention:FusedAttention"
IMPLEMENTATIONS["moe"]["overlap"] = "moe:OverlappedMoe"

# Model -> stage name -> "rows:implementation", e.g. "1-4:stock,8-64:fused". Rows
# that an entry leaves out run stock. `additional_config["policy"]` replaces entries.
_MEASURED = {"gdp": "4-64:fused", "attention": "4-64:fused", "moe": "1-64:overlap"}
DEFAULT: dict[str, dict[str, str]] = {"nano": _MEASURED, "flash": _MEASURED}


def rows_table(spec: str) -> dict[int, str]:
    """`"1-4:fused,8:stock"` as rows -> implementation; later items win."""
    table = {}
    for item in filter(None, str(spec).split(",")):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?:(\w+)", item)
        if match is None:
            raise ValueError(f"Policy item {item!r} is not 'rows:implementation'")
        first, last, implementation = match.groups()
        rows = range(int(first), int(last or first) + 1)
        table.update(dict.fromkeys(rows, implementation))
    return table


class Policy:
    """`entries` were asked for. A stage of `defaults` runs stock where it can't run."""

    def __init__(
        self, entries: Mapping[str, str], defaults: Mapping[str, str] | None = None
    ) -> None:
        self.requested = frozenset(entries)
        self.entries = {**(defaults or {}), **entries}
        self.tables = {name: rows_table(spec) for name, spec in self.entries.items()}
        for name, table in self.tables.items():
            if name not in IMPLEMENTATIONS:
                raise ValueError(f"Unknown specialized decode stage {name!r}")
            if unknown := set(table.values()) - {"stock", *IMPLEMENTATIONS[name]}:
                raise ValueError(f"Unknown {name} implementations {sorted(unknown)}")


class Stages:
    """The stages of the target and the draft, one instance per implementation."""

    def __init__(
        self, config: "DecodeConfig", modules: Mapping[str, Sequence[nn.Module]]
    ) -> None:
        from .stock import STOCK

        self._config = config
        self._modules = modules
        self._stock = {name: STOCK[name](modules[name], config) for name in modules}
        self.prepared: dict[tuple[str, int], Stage] = {}

    def prepare(self, rows: Mapping[str, Iterable[int]]) -> None:
        """Build and prepare every stage for the rows (by stage name) that the policy
        gives it."""
        for name, table in self._config.policy.tables.items():
            for choice in sorted(set(table.values()) - {"stock"}):
                cls = _load(name, choice)
                if missing := cls.unsupported(self._modules[name]):
                    reason = f"The {choice} {name} stage needs {missing}."
                    if name in self._config.policy.requested:
                        raise ValueError(reason)
                    logger.info_once("Running the stock %s stage. %s", name, reason)
                    continue
                stage = cls(self._modules[name], self._config)
                selected = [
                    r
                    for r in sorted(rows[name])
                    if table.get(r) == choice and stage.supports(r)
                ]
                if selected:
                    stage.prepare(selected)
                    self.prepared.update({(name, r): stage for r in selected})

    def select(self, name: str, rows: int) -> Any:
        """The stage to run: stock unless another one was prepared for `rows`."""
        return self.prepared.get((name, rows), self._stock[name])


def _load(name: str, choice: str) -> type[Stage]:
    module, _, cls = IMPLEMENTATIONS[name][choice].partition(":")
    return getattr(importlib.import_module(f".{module}", __package__), cls)
