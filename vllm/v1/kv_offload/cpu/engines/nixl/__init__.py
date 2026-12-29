# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL copy mechanism for the CPU offload worker.

See `engine.py` for the request flow; the modules split as: `types` (config
and the agent handle), `planning` (regions and requests), `job` (one
transfer's state), `posting` (the fence-and-post thread), and `engine` (the
`CopyEngine`/`TransferHandle` implementation).
"""

from vllm.v1.kv_offload.cpu.engines.nixl.engine import NixlCopyEngine
from vllm.v1.kv_offload.cpu.engines.nixl.types import (
    ComputeFence,
    NixlAgent,
    NixlEngineConfig,
    NixlRegion,
)

__all__ = [
    "ComputeFence",
    "NixlAgent",
    "NixlCopyEngine",
    "NixlEngineConfig",
    "NixlRegion",
]
