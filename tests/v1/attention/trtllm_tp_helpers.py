# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

from vllm.utils import flashinfer
from vllm.v1.worker.gpu_worker import Worker


class ArtifactProbeWorker(Worker):
    """Give each isolated worker a deterministic external probe result."""

    def init_device(self):
        self._probe = patch.object(
            flashinfer, "has_nvidia_artifactory", return_value=self.rank == 0
        )
        self._probe.start()
        super().init_device()

    def trtllm_prefill_available(self) -> bool:
        return flashinfer.supports_trtllm_attention(is_prefill=True)

    def shutdown(self):
        try:
            return super().shutdown()
        finally:
            if hasattr(self, "_probe"):
                self._probe.stop()
