# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Best-effort topology diagnostics for NIXL transfers."""

from __future__ import annotations

from typing import Any, Literal

from vllm.logger import init_logger

logger = init_logger(__name__)

P2POperation = Literal["read", "write"]

# NVML_P2P_CAPS_INDEX_READ is defined as a one-element tuple in the vendored
# pynvml binding, which ctypes rejects when passed as the cap index. Use the
# stable numeric ABI value directly.
_NVML_P2P_CAPS_INDEX_READ = 0
_NVML_P2P_CAPS_INDEX_WRITE = 1


def query_same_host_gpu_p2p(
    local_uuid: str | None,
    remote_uuid: str | None,
    operation: P2POperation,
    nvml: Any | None = None,
) -> bool | None:
    """Return whether two visible NVML GPUs support the requested P2P operation.

    Returns ``None`` when the peer cannot be identified on the local NVML
    instance or the query is unsupported. This commonly happens for remote
    hosts, containers with restricted NVML visibility, or non-NVML devices;
    those cases must not produce a false-positive warning.
    """
    if not local_uuid or not remote_uuid or local_uuid == remote_uuid:
        return None

    if nvml is None:
        try:
            from vllm.third_party import pynvml as nvml
        except Exception:
            logger.debug(
                "NVML is unavailable for NIXL topology detection.",
                exc_info=True,
            )
            return None

    nvml_init = getattr(nvml, "nvmlInit", None)
    nvml_shutdown = getattr(nvml, "nvmlShutdown", None)
    if nvml_init is not None:
        try:
            nvml_init()
        except Exception:
            logger.debug(
                "Failed to initialize NVML for topology detection.",
                exc_info=True,
            )
            return None

    try:
        try:
            local_handle = nvml.nvmlDeviceGetHandleByUUID(local_uuid)
            remote_handle = nvml.nvmlDeviceGetHandleByUUID(remote_uuid)
        except Exception:
            # The remote UUID is expected to be absent on a different host. It
            # can also be hidden by container device cgroups.
            return None

        cap_index = (
            _NVML_P2P_CAPS_INDEX_READ
            if operation == "read"
            else _NVML_P2P_CAPS_INDEX_WRITE
        )

        try:
            status = nvml.nvmlDeviceGetP2PStatus(
                local_handle,
                remote_handle,
                cap_index,
            )
        except Exception:
            logger.debug("NVML P2P status query failed.", exc_info=True)
            return None

        return status == nvml.NVML_P2P_STATUS_OK
    finally:
        if nvml_shutdown is not None:
            try:
                nvml_shutdown()
            except Exception:
                logger.debug(
                    "Failed to shut down NVML after topology query.",
                    exc_info=True,
                )
