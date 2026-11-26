# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Classify a worker exception as a GPU fault.

The classification answers one question for the orchestrator: can this
process keep using its GPU, or does it need a restart? It combines the CUDA
error class with the NVML recovery action for the worker's device, the same
signal the NVIDIA DRA driver uses for device health.
"""

import json
import os
from dataclasses import asdict, dataclass

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# CUDA errors after which "any further CUDA work will return the same error"
# and "the process must be terminated and relaunched" (cudaError_t docs).
STICKY_CUDA_ERRORS = frozenset({700, 702, 710, 714, 715, 716, 717, 718, 719})

# HIP has no codes 714-718. Observed on MI355X (ROCm 7.15): an illegal memory
# access raises 700 and a device-side assert raises 719 (not 710); both persist
# in the faulting process while a fresh process is healthy. 702 and 710 are
# kept by analogy with CUDA.
STICKY_HIP_ERRORS = frozenset({700, 702, 710, 719})

_RECOVERY_ACTIONS = {
    0: "NONE",
    1: "GPU_RESET",
    2: "NODE_REBOOT",
    3: "DRAIN_P2P",
    4: "DRAIN_AND_RESET",
}

TERMINATION_LOG = "/dev/termination-log"


@dataclass(frozen=True)
class GpuFault:
    cuda_error: int
    sticky: bool
    gpu_uuid: str | None = None
    recovery_action: str | None = None

    @property
    def restart_required(self) -> bool:
        return self.sticky or self.recovery_action not in (None, "NONE")

    def to_dict(self) -> dict:
        return asdict(self) | {"restart_required": self.restart_required}

    def __str__(self) -> str:
        return (
            f"GPU fault: cuda_error={self.cuda_error} sticky={self.sticky} "
            f"gpu={self.gpu_uuid} recovery_action={self.recovery_action}"
        )


def _find_accelerator_error(exc: BaseException) -> "torch.AcceleratorError | None":
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        if isinstance(cur, torch.AcceleratorError):
            return cur
        seen.add(id(cur))
        cur = cur.__cause__ or cur.__context__
    return None


class GpuFaultClassifier:
    """Per-accelerator fault classification; the default reports no health.

    Platforms override ``sticky_errors`` and ``query_device_health``.
    ``classify`` is callable without a ``WorkerSentinel``, because the
    termination message is written when fault tolerance is off as well.
    """

    sticky_errors: frozenset[int] = frozenset()

    def prepare(self, device_id: int) -> None:
        """Called once after the worker binds its device."""
        return

    def query_device_health(self, device_id: int) -> tuple[str | None, str | None]:
        """Return (device uuid, recovery action) for a vLLM-local device id."""
        return None, None

    def classify(self, exc: BaseException, device_id: int) -> GpuFault | None:
        """Classify ``exc`` raised on ``device_id``; None if not a GPU fault."""
        err = _find_accelerator_error(exc)
        code = getattr(err, "error_code", None)
        if code is None:
            return None
        try:
            uuid, action = self.query_device_health(device_id)
        except Exception:
            logger.debug("Device health query failed", exc_info=True)
            uuid, action = None, None
        return GpuFault(
            cuda_error=code,
            sticky=code in self.sticky_errors,
            gpu_uuid=uuid,
            recovery_action=action,
        )


class CudaFaultClassifier(GpuFaultClassifier):
    sticky_errors = STICKY_CUDA_ERRORS

    def query_device_health(self, device_id: int) -> tuple[str | None, str | None]:
        from vllm.platforms import current_platform
        from vllm.utils.import_utils import import_pynvml

        pynvml = import_pynvml()
        try:
            pynvml.nvmlInit()
        except Exception:
            return None, None
        try:
            index = current_platform.device_id_to_physical_device_id(device_id)
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            field = pynvml.nvmlDeviceGetFieldValues(
                handle, [pynvml.NVML_FI_DEV_GET_GPU_RECOVERY_ACTION]
            )[0]
            action = None
            if field.nvmlReturn == pynvml.NVML_SUCCESS:
                action = _RECOVERY_ACTIONS.get(
                    field.value.uiVal, str(field.value.uiVal)
                )
            return uuid, action
        finally:
            pynvml.nvmlShutdown()


class RocmFaultClassifier(GpuFaultClassifier):
    """HIP error codes plus an AMD SMI device-health signal.

    AMD SMI has no equivalent of NVML's recovery action. The closest signal is
    the uncorrectable ECC count: a rise since the worker started means the
    device needs a reset (the node layer decides how), reported as
    ``GPU_RESET``. The baseline is taken when the classifier is created, so
    errors from before this process do not mark it.
    """

    sticky_errors = STICKY_HIP_ERRORS

    def __init__(self) -> None:
        self._ue_baseline: dict[int, int] = {}

    def _handle(self, physical_id: int):
        from amdsmi import amdsmi_get_processor_handles

        return amdsmi_get_processor_handles()[physical_id]

    def _uncorrectable(self, handle) -> int:
        from amdsmi import amdsmi_get_gpu_total_ecc_count

        return int(amdsmi_get_gpu_total_ecc_count(handle)["uncorrectable_count"])

    def prepare(self, device_id: int) -> None:
        """Snapshot the ECC counters as this worker's baseline."""
        from amdsmi import amdsmi_init, amdsmi_shut_down

        from vllm.platforms import current_platform

        physical_id = current_platform.device_id_to_physical_device_id(device_id)
        amdsmi_init()
        try:
            self._ue_baseline[physical_id] = self._uncorrectable(
                self._handle(physical_id)
            )
        except Exception:
            logger.debug("AMD SMI ECC baseline failed", exc_info=True)
        finally:
            amdsmi_shut_down()

    def query_device_health(self, device_id: int) -> tuple[str | None, str | None]:
        from amdsmi import amdsmi_get_gpu_device_uuid, amdsmi_init, amdsmi_shut_down

        from vllm.platforms import current_platform

        physical_id = current_platform.device_id_to_physical_device_id(device_id)
        amdsmi_init()
        try:
            handle = self._handle(physical_id)
            uuid = amdsmi_get_gpu_device_uuid(handle)
            action = None
            baseline = self._ue_baseline.get(physical_id)
            if baseline is not None:
                rose = self._uncorrectable(handle) > baseline
                action = "GPU_RESET" if rose else "NONE"
            return uuid, action
        finally:
            amdsmi_shut_down()


_classifier: GpuFaultClassifier | None = None


def get_fault_classifier() -> GpuFaultClassifier:
    """The classifier for the current platform (created once per process)."""
    global _classifier
    if _classifier is None:
        from vllm.platforms import current_platform

        if current_platform.is_rocm():
            _classifier = RocmFaultClassifier()
        elif current_platform.is_cuda():
            _classifier = CudaFaultClassifier()
        else:
            _classifier = GpuFaultClassifier()
    return _classifier


def classify_gpu_fault(exc: BaseException, device_id: int) -> GpuFault | None:
    """Classify ``exc`` raised on ``device_id``; None if it is not a GPU fault."""
    return get_fault_classifier().classify(exc, device_id)


def write_termination_log(faults: list[GpuFault]) -> None:
    """Record the faults in the Kubernetes termination message, if present."""
    if not faults or not os.path.exists(TERMINATION_LOG):
        return
    try:
        with open(TERMINATION_LOG, "w") as f:
            json.dump({"gpu_faults": [fault.to_dict() for fault in faults]}, f)
    except OSError:
        logger.debug("Could not write %s", TERMINATION_LOG, exc_info=True)
