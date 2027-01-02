# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression tests for Nemotron Parse tensor-parallel weight loading."""

import os
import tempfile
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn as nn

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state as ps
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models import nemotron_parse as M

pytestmark = [pytest.mark.core_model, pytest.mark.cpu_test]


class _TinyRadio(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, pixel_values, **kwargs):
        batch = pixel_values.shape[0]
        return (
            torch.zeros(batch, 3840, device=pixel_values.device),
            torch.zeros(batch, 16, 1280, device=pixel_values.device),
        )

    def load_weights(self, weights):
        for _name, _weight in weights:
            pass


class _Neck(M.RadioWithNeck):
    def get_vit_model_from_radio_config(self, hf_config, quant_config=None):
        return _TinyRadio()


class _Sink:
    def load_weights(self, weights):
        self.weights = list(weights)


def _worker(rank: int, world: int, tmpdir: str):
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
    )
    import vllm.platforms as platforms
    from vllm.platforms.cpu import CpuPlatform

    platforms._current_platform = CpuPlatform()
    with set_current_vllm_config(VllmConfig()):
        ps.init_distributed_environment(
            world,
            rank,
            f"file://{tmpdir}/store{world}",
            rank,
            "gloo",
        )
        ps.initialize_model_parallel(world, 1)

        config = SimpleNamespace(
            image_size=(64, 64),
            encoder=SimpleNamespace(patch_size=16),
        )
        neck = _Neck(config)
        weights = {
            name: torch.zeros(param.shape)
            for name, param in neck.named_parameters()
            if not name.startswith("model_encoder")
        }
        weights["sum_proj.weight"] = torch.zeros(1024, 3840)
        weights["sum_proj.bias"] = torch.zeros(1024)
        neck.load_weights(weights.items())

        assert neck.sum_proj.weight.shape == (1024 // world, 3840)
        neck.sum_proj.quant_method.process_weights_after_loading(neck.sum_proj)
        output = neck(torch.zeros(2, 3, 64, 64))
        assert output.shape == (2, 5, 1024)

        lm_head = ParallelLMHead(128, 1024)
        host = SimpleNamespace(lm_head=lm_head, encoder=_Sink(), decoder=_Sink())
        M.NemotronParseForConditionalGeneration.load_weights(
            host, [("lm_head.weight", torch.zeros(128, 1024))]
        )
        assert lm_head.weight.shape == (128 // world, 1024)


@pytest.mark.parametrize("world", [1, 2])
def test_nemotron_parse_tp_load_weights_and_neck_forward(world: int):
    with tempfile.TemporaryDirectory() as tmpdir:
        mp.spawn(_worker, args=(world, tmpdir), nprocs=world, join=True)
