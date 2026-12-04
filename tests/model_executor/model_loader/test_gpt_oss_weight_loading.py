# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models.gpt_oss import (
    GptOssForCausalLM,
    GptOssModel,
    GptOssRoutedExperts,
)


class _TestExperts(GptOssRoutedExperts):
    def __init__(
        self,
        param_name: str,
        shape: tuple[int, ...],
        *,
        tp_rank: int = 0,
        intermediate_size: int = 4,
        quant_method_name: str = "TestQuantMethod",
        weight_dtype: str = "",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        torch.nn.Module.__init__(self)
        self.moe_config = SimpleNamespace(
            moe_parallel_config=SimpleNamespace(tp_size=2, tp_rank=tp_rank),
            intermediate_size=intermediate_size,
        )
        self.quant_method = type(
            quant_method_name, (), {"weight_dtype": weight_dtype}
        )()

        param = torch.nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
        param.weight_loader = self.weight_loader
        self.register_parameter(param_name, param)

    @staticmethod
    def _map_global_expert_id_to_local_expert_id(expert_id: int) -> int:
        return {3: 0, 7: 1}.get(expert_id, -1)


def _load(
    experts: _TestExperts,
    param_name: str,
    loaded_weight: torch.Tensor,
    shard_id: str,
    expert_id: int = 3,
) -> bool:
    return experts.load_expert(param_name, loaded_weight, shard_id, expert_id)


@pytest.mark.parametrize("base_layer_prefix", ["", "base_layer."])
def test_streamed_expert_resolves_wrapped_parameter(base_layer_prefix: str) -> None:
    experts = _TestExperts("w13_weight", (2, 4, 3))
    checkpoint_name = "model.layers.2.mlp.experts.7.gate_up_proj"
    mapped_name = GptOssForCausalLM.hf_to_vllm_mapper.apply_list([checkpoint_name])[0]
    fused_name = (
        f"model.layers.2.mlp.experts.{base_layer_prefix}routed_experts.w13_weight"
    )
    params_dict = {fused_name: experts.w13_weight}

    assert GptOssModel._get_streamed_expert_info(mapped_name, params_dict) == (
        7,
        fused_name,
        "gpt_oss_w13",
    )


@pytest.mark.parametrize("case", ["online-quantizing", "fused-bf16-nvfp4-online"])
def test_wrapped_loader_gets_out_in_and_only_local_experts(case: str) -> None:
    """Online quantization wraps the loader, so it must see (out, in) weights,
    and never a non-local expert; fused BF16 checkpoints transpose for any method."""
    name = "Nvfp4OnlineMoEMethod" if case.startswith("fused") else "TestQuantMethod"
    experts = _TestExperts("w2_weight", (2, 3, 2), quant_method_name=name)
    experts.quantizes_on_load = case == "online-quantizing"
    seen = []
    loader = experts.w2_weight.weight_loader

    def recording_loader(param, loaded_weight, **kwargs):
        seen.append(loaded_weight)
        return loader(param, loaded_weight, **kwargs)

    experts.w2_weight.weight_loader = recording_loader
    transposed = True if case.startswith("fused") else None
    loaded_weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)  # (in, out)

    assert not experts.load_expert(
        "w2_weight", loaded_weight, "gpt_oss_w2", 6, transposed=transposed
    )
    assert not seen
    assert experts.load_expert(
        "w2_weight", loaded_weight, "gpt_oss_w2", 3, transposed=transposed
    )
    assert len(seen) == 1 and torch.equal(seen[0], loaded_weight.t())


@pytest.mark.parametrize("param_name", ["w13_weight", "w2_weight"])
def test_streamed_unquantized_expert_tp_slice(param_name: str) -> None:
    if param_name == "w13_weight":
        experts = _TestExperts(param_name, (2, 4, 3), tp_rank=1)
        loaded_weight = torch.arange(24, dtype=torch.float32).reshape(3, 8)
        shard_id = "gpt_oss_w13"
        expected = loaded_weight[:, 4:].t()
    else:
        experts = _TestExperts(param_name, (2, 3, 2), tp_rank=1)
        loaded_weight = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        shard_id = "gpt_oss_w2"
        expected = loaded_weight[2:].t()

    assert _load(experts, param_name, loaded_weight, shard_id)
    assert torch.equal(getattr(experts, param_name)[0], expected)


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_streamed_down_bias_owned_by_tp_rank_zero(tp_rank: int) -> None:
    experts = _TestExperts("w2_bias", (2, 3), tp_rank=tp_rank)
    loaded_weight = torch.arange(1, 4, dtype=torch.float32)

    assert _load(experts, "w2_bias", loaded_weight, "gpt_oss_w2")
    expected = loaded_weight if tp_rank == 0 else torch.zeros_like(loaded_weight)
    assert torch.equal(experts.w2_bias[0], expected)


def test_streamed_gate_up_bias_tp_slice() -> None:
    experts = _TestExperts("w13_bias", (2, 4), tp_rank=1)
    loaded_weight = torch.arange(8, dtype=torch.float32)

    assert _load(experts, "w13_bias", loaded_weight, "gpt_oss_w13")
    assert torch.equal(experts.w13_bias[0], loaded_weight[4:])


def test_streamed_nvfp4_expert_layout() -> None:
    experts = _TestExperts(
        "w13_weight",
        (2, 4, 2),
        tp_rank=1,
        quant_method_name="Nvfp4OnlineMoEMethod",
        dtype=torch.uint8,
    )
    loaded_weight = torch.arange(16, dtype=torch.uint8).reshape(8, 2)

    assert _load(experts, "w13_weight", loaded_weight, "gpt_oss_w13")
    assert torch.equal(experts.w13_weight[0], loaded_weight[4:])


@pytest.mark.parametrize("shard", ["w13", "w2"])
def test_streamed_mxfp4_expert_splits_like_the_checkpoint_loader(shard: str) -> None:
    """The per-expert loader splits in whole MXFP4 blocks, as the full-checkpoint
    loader does, not by the padded parameter size, and leaves the padding alone.
    w13: TP rank 0 of 2, 4 blocks, 2 per rank, padded to 3. w2: TP rank 1 of 2,
    3 blocks split 2 + 1, padded to 3."""
    if shard == "w13":
        experts = _TestExperts(
            "w13_weight",
            (2, 192, 4),
            tp_rank=0,
            intermediate_size=128,
            weight_dtype="gpt_oss_mxfp4",
            dtype=torch.uint8,
        )
        # one distinct value per row, so a wrong row offset is caught
        loaded_weight = (torch.arange(1024) // 4).to(torch.uint8).reshape(256, 2, 2)
        expected = loaded_weight.reshape(256, 4)[:128]
        written, padding = experts.w13_weight[0, :128], experts.w13_weight[:, 128:]
    else:
        experts = _TestExperts(
            "w2_weight",
            (2, 4, 48),
            tp_rank=1,
            intermediate_size=96,
            weight_dtype="gpt_oss_mxfp4",
            dtype=torch.uint8,
        )
        loaded_weight = torch.arange(192).to(torch.uint8).reshape(4, 3, 16)
        expected = loaded_weight.reshape(4, 48)[:, 32:]  # block 2
        written, padding = experts.w2_weight[0, :, :16], experts.w2_weight[:, :, 16:]

    assert _load(experts, f"{shard}_weight", loaded_weight, f"gpt_oss_{shard}")
    assert torch.equal(written, expected)
    assert torch.count_nonzero(padding) == 0


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_streamed_channelwise_w2_scale_is_not_split(tp_rank: int) -> None:
    """A per-output-channel w2 scale has no intermediate extent to split: every
    rank loads it whole."""
    experts = _TestExperts(
        "w2_weight_scale",
        (2, 4, 1),
        tp_rank=tp_rank,
        intermediate_size=128,
        quant_method_name="CompressedTensorsWNA16MoEMethod",
    )
    loaded_weight = torch.arange(1.0, 5.0).reshape(4, 1)

    assert _load(experts, "w2_weight_scale", loaded_weight, "gpt_oss_w2")
    assert torch.equal(experts.w2_weight_scale[0], loaded_weight)
