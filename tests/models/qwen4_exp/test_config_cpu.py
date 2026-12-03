# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm.config import ParallelConfig
from vllm.model_executor.models.config import (
    Qwen3_5ForConditionalGenerationConfig,
    Qwen4ExpForConditionalGenerationConfig,
)
from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
from vllm.models.qwen4_exp.cpu import runtime as cpu_runtime
from vllm.models.qwen4_exp.cpu.model import (
    Qwen4ExpSparseMoeBlock,
    _pad_moe_checkpoint_weights,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import CpuArchEnum


def _vllm_config(restriction: str | None = None) -> SimpleNamespace:
    text_config = Qwen4ExpTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        output_gate_type="sigmoid",
        num_experts=4,
        num_experts_per_tok=2,
        eos_token_id=1,
        hc_count=2,
        hc_lowrank=4,
        ple_layer_ids=[1],
        mtp_num_hidden_layers=1,
        mtp={"hybrid": True},
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text_config,
            hf_config=Qwen4ExpConfig(text_config=text_config),
            multimodal_config=SimpleNamespace(
                language_model_only=restriction != "multimodal"
            ),
            enforce_eager=False,
            dtype=torch.float16 if restriction == "dtype" else torch.bfloat16,
            uses_mrope=True,
        ),
        parallel_config=ParallelConfig(
            pipeline_parallel_size=2 if restriction == "pp" else 1,
            tensor_parallel_size=2 if restriction == "sp_moe" else 1,
            data_parallel_size=2 if restriction == "sp_moe" else 1,
            enable_expert_parallel=restriction == "sp_moe",
            all2all_backend="allgather_reducescatter",
            enable_dbo=False,
            ubatch_size=1,
        ),
        cache_config=SimpleNamespace(use_replayssm=restriction == "replayssm"),
        speculative_config=SimpleNamespace(method="mtp")
        if restriction == "speculative"
        else None,
        lora_config=SimpleNamespace() if restriction == "lora" else None,
    )


@contextmanager
def _patch_cpu_runtime(
    *,
    cpu_arch: CpuArchEnum = CpuArchEnum.X86,
    triton_cpu: bool = True,
):
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                Qwen3_5ForConditionalGenerationConfig,
                "verify_and_update_config",
            )
        )
        stack.enter_context(patch.object(current_platform, "is_cpu", return_value=True))
        stack.enter_context(
            patch.object(
                current_platform,
                "get_cpu_architecture",
                return_value=cpu_arch,
            )
        )
        stack.enter_context(
            patch.object(
                cpu_runtime,
                "has_active_triton_cpu_backend",
                return_value=triton_cpu,
            )
        )
        yield


@pytest.mark.parametrize(
    ("restriction", "error", "message"),
    [
        ("architecture", NotImplementedError, "x86-64"),
        ("pp", NotImplementedError, "pipeline_parallel_size=1"),
        ("multimodal", NotImplementedError, "text-only"),
        ("speculative", NotImplementedError, "speculative decoding"),
        ("lora", NotImplementedError, "LoRA"),
        ("dtype", NotImplementedError, "BF16"),
        ("sp_moe", NotImplementedError, "sequence-parallel MoE"),
        ("replayssm", NotImplementedError, "ReplaySSM"),
        ("triton", ValueError, "active CPU backend"),
    ],
)
def test_qwen4_exp_cpu_rejects_unsupported_runtime(
    restriction: str,
    error: type[Exception],
    message: str,
) -> None:
    cpu_arch = CpuArchEnum.ARM if restriction == "architecture" else CpuArchEnum.X86
    with (
        _patch_cpu_runtime(cpu_arch=cpu_arch, triton_cpu=restriction != "triton"),
        pytest.raises(error, match=message),
    ):
        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(
            _vllm_config(restriction)  # type: ignore[arg-type]
        )


def test_qwen4_exp_cpu_preserves_mrope_under_language_model_only() -> None:
    config = _vllm_config()
    with _patch_cpu_runtime():
        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(
            config  # type: ignore[arg-type]
        )
    assert config.model_config.uses_mrope is True
    assert config.model_config.multimodal_config.language_model_only is True


def _moe_vllm_config(
    tp_size: int,
    *,
    dp_size: int = 1,
    enable_ep: bool = False,
    fp8_checkpoint: bool = True,
) -> SimpleNamespace:
    quant_config = (
        SimpleNamespace(
            get_name=lambda: "fp8",
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[128, 128],
        )
        if fp8_checkpoint
        else None
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                moe_intermediate_size=640,
                shared_expert_intermediate_size=0,
            )
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            data_parallel_size=dp_size,
            prefill_context_parallel_size=1,
            enable_expert_parallel=enable_ep,
            use_sequence_parallel_moe=False,
        ),
        quant_config=quant_config,
    )


@pytest.mark.parametrize(
    (
        "tp_size",
        "dp_size",
        "enable_ep",
        "fp8_checkpoint",
        "expected_intermediate_size",
        "expected_per_partition",
    ),
    [
        pytest.param(2, 1, False, False, 640, 320, id="bf16-tp2"),
        pytest.param(2, 1, False, True, 768, 320, id="fp8-tp2"),
        pytest.param(2, 1, True, True, 640, 640, id="fp8-ep2"),
        pytest.param(1, 2, False, True, 768, 320, id="fp8-dp2"),
    ],
)
def test_sparse_moe_constructs_with_expected_intermediate_size(
    tp_size: int,
    dp_size: int,
    enable_ep: bool,
    fp8_checkpoint: bool,
    expected_intermediate_size: int,
    expected_per_partition: int,
) -> None:
    vllm_config = _moe_vllm_config(
        tp_size=tp_size,
        dp_size=dp_size,
        enable_ep=enable_ep,
        fp8_checkpoint=fp8_checkpoint,
    )
    constructed: dict[str, int] = {}
    flagged = {"reload": False}
    effective_moe_tp = 1 if (tp_size * dp_size > 1 and enable_ep) else tp_size * dp_size

    def init_base(
        layer: Qwen3NextSparseMoeBlock,
        vllm_config: SimpleNamespace,
        prefix: str,
    ) -> None:
        del prefix
        nn.Module.__init__(layer)
        constructed["intermediate_size"] = (
            vllm_config.model_config.hf_text_config.moe_intermediate_size
        )
        layer.experts = SimpleNamespace(
            moe_config=SimpleNamespace(tp_size=effective_moe_tp),
            _flag_padding_for_reload=lambda: flagged.__setitem__("reload", True),
        )

    with patch.object(Qwen3NextSparseMoeBlock, "__init__", init_base):
        layer = Qwen4ExpSparseMoeBlock(vllm_config)  # type: ignore[arg-type]

    assert constructed["intermediate_size"] == expected_intermediate_size
    assert vllm_config.model_config.hf_text_config.moe_intermediate_size == 640
    assert layer.original_intermediate_size_per_partition == expected_per_partition
    if expected_intermediate_size != 640:
        assert (
            layer.experts.moe_config.intermediate_size_per_partition_unpadded
            == expected_per_partition
        )
        assert flagged["reload"] is True
    else:
        assert not hasattr(
            layer.experts.moe_config,
            "intermediate_size_per_partition_unpadded",
        )
        assert flagged["reload"] is False


def test_block_fp8_moe_checkpoint_padding_is_aligned_and_idempotent() -> None:
    vllm_config = _moe_vllm_config(tp_size=2)
    weights = [
        ("model.layers.0.mlp.experts.0.gate_proj.weight", torch.ones(640, 2)),
        ("model.layers.0.mlp.experts.0.up_proj.weight_scale_inv", torch.ones(5, 1)),
        ("model.layers.0.mlp.experts.0.down_proj.weight", torch.ones(2, 640)),
        ("model.layers.0.mlp.experts.0.down_proj.weight_scale_inv", torch.ones(1, 5)),
        (
            "model.layers.0.mlp.experts.0.gate_up_proj.weight",
            torch.cat((torch.ones(640, 2), torch.full((640, 2), 2.0))),
        ),
    ]

    padded = dict(_pad_moe_checkpoint_weights(weights, vllm_config))
    gate = padded["model.layers.0.mlp.experts.0.gate_proj.weight"]
    up_scale = padded["model.layers.0.mlp.experts.0.up_proj.weight_scale_inv"]
    down = padded["model.layers.0.mlp.experts.0.down_proj.weight"]
    down_scale = padded["model.layers.0.mlp.experts.0.down_proj.weight_scale_inv"]
    gate_up = padded["model.layers.0.mlp.experts.0.gate_up_proj.weight"]

    assert gate.shape == (768, 2)
    assert up_scale.shape == (6, 1)
    assert down.shape == (2, 768)
    assert down_scale.shape == (1, 6)
    assert gate_up.shape == (1536, 2)
    assert torch.count_nonzero(gate[640:]) == 0
    assert torch.count_nonzero(up_scale[5:]) == 0
    assert torch.count_nonzero(down[:, 640:]) == 0
    assert torch.count_nonzero(down_scale[:, 5:]) == 0
    assert torch.equal(gate_up[:640], torch.ones(640, 2))
    assert torch.count_nonzero(gate_up[640:768]) == 0
    assert torch.equal(gate_up[768:1408], torch.full((640, 2), 2.0))
    assert torch.count_nonzero(gate_up[1408:]) == 0

    padded_twice = dict(_pad_moe_checkpoint_weights(padded.items(), vllm_config))
    for name, tensor in padded.items():
        assert torch.equal(padded_twice[name], tensor)
