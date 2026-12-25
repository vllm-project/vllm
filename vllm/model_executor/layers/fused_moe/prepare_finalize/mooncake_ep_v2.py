# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_v2 import (
    DeepEPV2PrepareAndFinalize,
)


class MooncakeEPV2PrepareAndFinalize(DeepEPV2PrepareAndFinalize):
    """Prepare/Finalize using Mooncake EP's ElasticBuffer.

    Mooncake's ElasticBuffer follows the DeepEP v2 API. The only adapter
    difference is that combine() has no allocate_on_comm_stream argument;
    its output is allocated on the compute stream.
    """

    def _combine(  # unref: ignore[unused-method]
        self, x, handle, combine_async
    ):
        return self.buffer.combine(
            x=x,
            handle=handle,
            topk_weights=None,
            async_with_compute_stream=combine_async,
        )
