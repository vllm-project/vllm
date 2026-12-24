# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side agreement of the TP ranks."""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any

import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.logger import init_logger

logger = init_logger(__name__)


class Refused(ValueError):
    """Raised on every TP rank for a failure of any."""


def tp_rank_size() -> tuple[int, int]:
    group = get_tp_group()
    return (0, 1) if group.world_size == 1 else (group.rank_in_group, group.world_size)


def tp_cpu_group() -> Any:
    group = get_tp_group()
    return None if group.world_size == 1 else group.cpu_group


def tp_barrier() -> None:
    group = get_tp_group()
    if group.world_size > 1:
        dist.barrier(group=group.cpu_group)


def tp_reports(reasons: Sequence[str]) -> list[str]:
    """Every TP rank's reasons; the same list on every rank."""
    group = get_tp_group()
    if group.world_size == 1:
        return list(reasons)
    gathered: list[Any] = [None] * group.world_size
    dist.all_gather_object(gathered, list(reasons), group=group.cpu_group)
    return [f"rank {r}: {why}" for r, whys in enumerate(gathered) for why in whys]


@contextmanager
def tp_agree(what: str) -> Generator[None, None, None]:
    """Run the block on every TP rank, then raise `Refused` on all of them if it
    raised on any, so that no rank goes on to a collective the others never reach.
    A `Refused` from an inner agreement is already every rank's."""
    reasons = []
    try:
        yield
    except Refused:
        raise
    except Exception as err:  # e.g. OOM on one rank
        logger.exception("GLM-5.4 specialized decode: %s failed", what)
        reasons.append(f"{type(err).__name__}: {err}")
    reports = tp_reports(reasons)
    if reports:
        raise Refused("GLM-5.4 specialized decode unsupported: " + "; ".join(reports))
