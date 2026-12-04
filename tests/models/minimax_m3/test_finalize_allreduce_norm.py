# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from transformers import LlamaConfig

from tests.single_rank_group import SingleRankGroup
from vllm.config import DeviceConfig, ModelConfig, ParallelConfig, VllmConfig

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None, reason="The NVIDIA module requires a CUDA build"
)


def test_disabled_custom_all_reduce_skips_fused_finalize(tmp_path, monkeypatch):
    """The fused finalize is an all-reduce over an NVLink multicast mailbox, so
    `disable_custom_all_reduce` turns it off even where multicast is available."""
    from vllm.distributed.device_communicators import custom_all_reduce
    from vllm.models.minimax_m3.nvidia.ops import finalize_allreduce_norm as finalize
    from vllm.platforms.cuda import CudaPlatform

    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(str(tmp_path), dtype="bfloat16"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=4, disable_custom_all_reduce=True
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    platform = CudaPlatform()
    monkeypatch.setattr(platform, "is_device_capability_family", lambda _: True)
    monkeypatch.setattr(finalize, "current_platform", platform)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(finalize, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(finalize, "get_tp_group", SingleRankGroup)
    monkeypatch.setattr(
        custom_all_reduce, "_has_local_multicast_support", lambda _: True
    )
    monkeypatch.setattr(custom_all_reduce, "_all_ranks_true", lambda *_: True)

    assert not finalize.supports_fused_moe_finalize(config)
