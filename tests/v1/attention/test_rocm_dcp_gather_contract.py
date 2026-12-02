# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm gather checks live at pool/batch boundaries, not at each layer."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.dcp_shardq.context import (
    ContextLayout,
    validate_rocm_gather_caches,
    validate_rocm_gather_metadata,
)

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm")


def test_pool_binding_and_rebinding():
    device = torch.device("cuda", torch.accelerator.current_device_index())
    layout = ContextLayout(576, 64, 4, True)
    mla = torch.empty_strided(
        (2, 1280, 576), (19819008, 576, 1), dtype=torch.uint8, device=device
    )
    index = torch.empty((2, 64, 68), dtype=torch.uint8, device=device)
    layer = SimpleNamespace(
        kv_cache=mla, indexer=SimpleNamespace(k_cache=SimpleNamespace(kv_cache=index))
    )
    builder = SimpleNamespace(dcp_shardq=SimpleNamespace(layout=layout))
    group = SimpleNamespace(layer_names=["layer"], get_metadata_builder=lambda: builder)
    validate_rocm_gather_caches([group], {"layer": layer}, device)
    # Rebinding runs validation again; no remembered tensor identity bypasses it.
    layer.kv_cache = mla[:, :, ::2]
    with pytest.raises(ValueError, match="cache layout"):
        validate_rocm_gather_caches([group], {"layer": layer}, device)
    layer.kv_cache = mla
    layer.indexer.k_cache.kv_cache = index.cpu()
    with pytest.raises(ValueError, match="cache layout"):
        validate_rocm_gather_caches([group], {"layer": layer}, device)


@pytest.mark.parametrize("fault", [None, "table_dtype", "width", "lengths", "offsets"])
def test_batch_boundary(fault):
    device = torch.device("cuda", torch.accelerator.current_device_index())
    m = SimpleNamespace(
        num_reqs=2,
        max_seq_len=1024,
        block_table_tensor=torch.zeros((2, 2), dtype=torch.int32, device=device),
        seq_lens=torch.tensor([512, 1024], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 16, 32], dtype=torch.int32, device=device),
    )
    if fault == "table_dtype":
        m.block_table_tensor = m.block_table_tensor.long()
    elif fault == "width":
        m.block_table_tensor = m.block_table_tensor[:, :1]
    elif fault == "lengths":
        m.seq_lens = m.seq_lens.long()
    elif fault == "offsets":
        m.query_start_loc = m.query_start_loc[:2]
    if fault is None:
        validate_rocm_gather_metadata(m, 64, device)
    else:
        with pytest.raises(ValueError):
            validate_rocm_gather_metadata(m, 64, device)
