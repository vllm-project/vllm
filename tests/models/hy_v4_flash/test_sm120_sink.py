# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash on compute capability 12: sink forwarding and NVFP4 expert names."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config.load import LoadConfig
from vllm.models.hy_v4_flash.common.model import (
    _EXPERT_WEIGHT,
    HYV4FlashForCausalLMMixin,
    HYV4FlashModelMixin,
)
from vllm.models.hy_v4_flash.nvidia.sm120 import (
    FlashSM120Impl,
    FlashSM120SparseBackend,
    FlashSM120SWABackend,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")


def test_sm120_flash_backends_apply_sinks_under_the_shared_name() -> None:
    # The shared name keeps the fp8_ds_mla KV layout selection.
    assert FlashSM120SparseBackend.get_name() == "FLASHINFER_MLA_SPARSE_SM120"
    assert FlashSM120SparseBackend.supports_sink()
    assert FlashSM120SparseBackend.get_impl_cls() is FlashSM120Impl
    assert FlashSM120SWABackend.supports_sink()
    assert FlashSM120SWABackend.supports_sliding_window()


@pytest.mark.parametrize(
    ("name", "expert", "projection", "suffix"),
    [
        ("layers.1.mlp.experts.7.gate_proj.weight", "7", "gate_proj", ".weight"),
        (
            "layers.1.mlp.experts.7.up_proj.weight_scale_2",
            "7",
            "up_proj",
            ".weight_scale_2",
        ),
        (
            "layers.1.mlp.experts.7.down_proj.input_scale",
            "7",
            "down_proj",
            ".input_scale",
        ),
        (
            "layers.1.mlp.experts.gate_up_proj_scale_inv",
            None,
            "gate_up_proj",
            "_scale_inv",
        ),
        (
            "layers.14.mlp.experts.gate_up_proj_packed",
            None,
            "gate_up_proj",
            "_packed",
        ),
        (
            "layers.14.mlp.experts.down_proj_packed",
            None,
            "down_proj",
            "_packed",
        ),
        (
            "layers.14.mlp.experts.gate_up_proj_scale",
            None,
            "gate_up_proj",
            "_scale",
        ),
        (
            "layers.14.mlp.experts.down_proj_scale",
            None,
            "down_proj",
            "_scale",
        ),
    ],
)
def test_expert_weight_names_cover_modelopt_nvfp4(
    name: str, expert: str | None, projection: str, suffix: str
) -> None:
    match = _EXPERT_WEIGHT.fullmatch(name)
    assert match is not None
    assert match.groups()[1:] == (expert, projection, suffix)


def test_weight_loading_session_exempts_unused_w4a8_weight_shape() -> None:
    class _DummyExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w13_weight_packed = nn.Parameter(
                torch.empty(2, 4, 2, dtype=torch.int32), requires_grad=False
            )
            self.w2_weight_packed = nn.Parameter(
                torch.empty(2, 2, 2, dtype=torch.int32), requires_grad=False
            )
            self.w13_weight_shape = nn.Parameter(torch.empty(2, 2), requires_grad=False)
            self.w2_weight_shape = nn.Parameter(torch.empty(2, 2), requires_grad=False)

    class _DummyModel(HYV4FlashForCausalLMMixin):
        def __init__(self) -> None:
            super().__init__()
            self.experts = _DummyExperts()
            self.model = SimpleNamespace(
                loaded_parts={},
                verify_loaded_parts=lambda: None,
            )
            self._weight_loading_depth = 0
            self._seen_weights = set()
            self._loaded_weights = set()
            self._load_config = LoadConfig()

    model = _DummyModel()
    with model.weight_loading_session():
        model._loaded_weights.update(
            {
                "experts.w13_weight_packed",
                "experts.w2_weight_packed",
            }
        )


def _verify_input_scales(experts: list[int], use_global_sf: bool) -> None:
    """Expert parallel with this rank owning experts 0 and 1 of 4."""
    moe = SimpleNamespace(
        expert_map_manager=SimpleNamespace(
            expert_map=torch.tensor([0, 1, -1, -1]), global_num_experts=4
        ),
        quant_method=SimpleNamespace(use_global_sf=use_global_sf),
    )
    model = SimpleNamespace(
        config=SimpleNamespace(engram_layer_ids=None, num_experts=4),
        local_engram_layer_ids=[],
        loaded_parts={
            "layers.1.mlp.experts.w13_input_scale": {
                (i, s) for i in experts for s in ("w1", "w3")
            }
        },
        get_submodule=lambda name: moe,
    )
    HYV4FlashModelMixin.verify_loaded_parts(model)


def test_global_input_scales_need_every_expert() -> None:
    _verify_input_scales([0, 1, 2, 3], use_global_sf=True)
    _verify_input_scales([0, 1], use_global_sf=False)
    with pytest.raises(ValueError, match="Incomplete Flash checkpoint shards"):
        _verify_input_scales([0, 1], use_global_sf=True)
