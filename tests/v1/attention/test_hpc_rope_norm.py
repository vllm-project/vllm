# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.hpc.rope_norm import HpcRopeNorm


def test_scatter_kv_cache_padded_block_stride():
    storage = torch.zeros(3, 5, 2, 3)
    cache = storage[:, :4]
    src = torch.arange(12, dtype=storage.dtype).reshape(2, 2, 3)
    HpcRopeNorm._scatter_kv_cache(cache, src, torch.tensor([7, 8]))
    torch.testing.assert_close(storage[1, 3], src[0])
    torch.testing.assert_close(storage[2, 0], src[1])
    assert not storage[:, 4].count_nonzero()
