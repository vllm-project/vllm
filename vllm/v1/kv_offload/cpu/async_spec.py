# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from functools import partial

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadingManager, OffloadingParent, StoreTrigger
from vllm.v1.kv_offload.cpu.async_manager import AsyncCPUOffloadingManager
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.manager_process import ManagerProcessClient
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec


class AsyncCPUOffloadingSpec(CPUOffloadingSpec):
    """A CPUOffloadingSpec whose manager runs in a child process.

    The scheduler side starts the child. The workers are the same as in process.
    """

    # The manager cannot answer the other triggers in time.
    STORE_TRIGGERS_ALLOWED = (StoreTrigger.ON_COMPUTE,)

    @override
    def get_manager(
        self, offloading_parent: OffloadingParent | None
    ) -> OffloadingManager:
        if self._manager is None:
            make_manager = partial(
                CPUOffloadingManager, self.num_chunks, **self._cpu_manager_kwargs()
            )
            self._manager = AsyncCPUOffloadingManager(
                ManagerProcessClient(make_manager)
            )
        return self._manager
