# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_v2 import (
    DeepEPV2PrepareAndFinalize,
)


class _MooncakeBufferAdapter:
    """Adapt Mooncake's compute-stream allocation to the DeepEP V2 API."""

    def __init__(self, buffer):
        self._buffer = buffer

    def __getattr__(self, name):
        return getattr(self._buffer, name)

    def combine(self, *, allocate_on_comm_stream: bool, **kwargs):
        # Mooncake always allocates the output on the compute stream.
        return self._buffer.combine(**kwargs)


class MooncakeEPV2PrepareAndFinalize(DeepEPV2PrepareAndFinalize):
    def __init__(self, buffer, *args, **kwargs):
        super().__init__(_MooncakeBufferAdapter(buffer), *args, **kwargs)
