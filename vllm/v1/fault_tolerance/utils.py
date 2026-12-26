# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import msgspec

if TYPE_CHECKING:
    from torch.distributed import Store

ENGINE_FT_INSTRUCTIONS = frozenset({"pause", "retry", "scale_down"})
ALLOWED_FT_INSTRUCTIONS = ENGINE_FT_INSTRUCTIONS | {"scale_up"}
_ROUND_CHECKIN_TIMEOUT_SEC = 10


class FaultToleranceResult(msgspec.Struct):
    request_id: str
    success: bool
    reason: str | None = None


class FaultToleranceRequest(msgspec.Struct):
    instruction: str
    params: dict[str, Any]
    request_id: str = ""


def wait_for_recovery_round(
    store: "Store", prefix: str, request_id: str, rank: int, ranks: Sequence[int]
) -> None:
    """Wait for every participant to receive the same command before recovery."""
    member = f"{prefix}_{request_id}"
    store.set(f"{member}_{rank}", b"1")
    try:
        store.wait(
            [f"{member}_{r}" for r in ranks],
            timedelta(seconds=_ROUND_CHECKIN_TIMEOUT_SEC),
        )
        outcome = b"ready"
    except RuntimeError:
        outcome = b"failed"
    # A late arrival must observe a peer's timeout before starting collectives.
    if store.compare_set(f"{member}/outcome", b"", outcome) != b"ready":
        raise RuntimeError(
            f"Not all ranks joined recovery round '{request_id}' within "
            f"{_ROUND_CHECKIN_TIMEOUT_SEC}s. "
            "Send the same request_id and parameters to every participating rank."
        )
