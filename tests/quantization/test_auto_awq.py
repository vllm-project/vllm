# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for AutoAWQConfig behavior after unification.

These tests verify the bug fixes for:
1. CPU platform override conflict (auto_awq should not override on CPU)
2. MoE fallback compatibility (full_config["quant_method"] should be "awq")
3. Config attribute consistency
4. End-to-end quantization method loading (auto_awq loads and runs correctly)

Note: Tests that require importing the full auto_awq module (which has GPU-dependent
imports) should use subprocess or be run in a GPU environment.
"""

from __future__ import annotations

import math

import pytest
import torch

from tests.quantization.utils import (
    is_quant_method_supported,
    load_model_without_vllm_runner,
)
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.platforms import current_platform


def _get_auto_awq_config_source() -> str:
    """Read the AutoAWQConfig class source code for isolated testing."""
    import inspect

    import vllm.model_executor.layers.quantization.auto_awq as auto_awq_module

    return inspect.getsource(auto_awq_module.AutoAWQConfig)


class TestAutoAWQConfigFromConfig:
    """Tests for AutoAWQConfig.from_config behavior.

    These tests require GPU environment to import the full module.
    They are skipped on non-GPU platforms.
    """

    def test_full_config_quant_method_is_awq_for_moe_fallback(self):
        """full_config should have quant_method='awq' for MoE fallback compatibility.

        MoeWNA16Config only accepts 'gptq' or 'awq' as linear_quant_method.
        If full_config has 'auto_awq', the MoE fallback will fail.
        """
        from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig

        config = {
            "w_bit": 4,
            "q_group_size": 128,
            "zero_point": True,
            "lm_head": False,
        }
        awq_config = AutoAWQConfig.from_config(config)

        # Verify quant_method is 'awq' for MoE fallback
        assert awq_config.full_config["quant_method"] == "awq", (
            f"Expected quant_method='awq', got {awq_config.full_config['quant_method']}"
        )

    def test_full_config_preserves_other_fields(self):
        """full_config should preserve all original config fields."""
        from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig

        config = {
            "w_bit": 4,
            "q_group_size": 128,
            "zero_point": True,
            "lm_head": False,
            "custom_field": "custom_value",
        }
        awq_config = AutoAWQConfig.from_config(config)

        assert awq_config.full_config["w_bit"] == 4
        assert awq_config.full_config["q_group_size"] == 128
        assert awq_config.full_config["zero_point"] is True
        assert awq_config.full_config["lm_head"] is False
        assert awq_config.full_config["custom_field"] == "custom_value"

    def test_full_config_is_copy_not_original(self):
        """full_config should be a copy, not the original dict."""
        from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig

        config = {
            "w_bit": 4,
            "q_group_size": 128,
            "zero_point": True,
            "lm_head": False,
        }
        original_quant_method = config.get("quant_method")

        AutoAWQConfig.from_config(config)

        # Original config should not be modified
        assert config.get("quant_method") == original_quant_method


class TestAutoAWQConfigAttributes:
    """Tests for AutoAWQConfig attribute consistency.

    These tests require GPU environment to import the full module.
    They are skipped on non-GPU platforms.
    """

    def test_config_attributes_match_input(self):
        """Config attributes should match input values."""
        from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig

        awq_config = AutoAWQConfig(
            weight_bits=4,
            group_size=128,
            zero_point=True,
            lm_head_quantized=False,
            modules_to_not_convert=["lm_head"],
        )

        assert awq_config.weight_bits == 4
        assert awq_config.group_size == 128
        assert awq_config.zero_point is True
        assert awq_config.lm_head_quantized is False
        assert awq_config.modules_to_not_convert == ["lm_head"]

    def test_pack_factor_for_4bit(self):
        """Pack factor should be 8 for 4-bit quantization."""
        from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig

        awq_config = AutoAWQConfig(
            weight_bits=4,
            group_size=128,
            zero_point=True,
            lm_head_quantized=False,
        )

        assert awq_config.pack_factor == 8  # 32 // 4


class TestAutoAWQConfigOverrideLogic:
    """Tests for override logic by parsing source code (no GPU import required)."""

    def _get_auto_awq_source(self) -> str:
        """Read the auto_awq.py source file."""
        import inspect
        import pathlib

        import vllm.model_executor.layers.quantization.auto_awq as auto_awq_module

        source_path = inspect.getfile(auto_awq_module)
        return pathlib.Path(source_path).read_text()

    def test_cpu_check_in_override_method(self):
        """override_quantization_method should check current_platform.is_cpu()."""
        source = self._get_auto_awq_source()

        # Verify the CPU check exists in override method
        assert "current_platform.is_cpu()" in source, (
            "override_quantization_method should check is_cpu()"
        )
        assert "return None" in source, (
            "override_quantization_method should return None on CPU"
        )

    def test_quant_method_normalization_in_from_config(self):
        """from_config should normalize quant_method to 'awq' for MoE fallback."""
        source = self._get_auto_awq_source()

        # Verify the normalization exists
        assert (
            '"quant_method"] = "awq"' in source or "'quant_method'] = 'awq'" in source
        ), "from_config should set quant_method='awq' in full_config"


# =============================================================================
# End-to-end integration tests (require GPU environment)
# =============================================================================

PROMPT = "On the surface of Mars, we found"

# Small AWQ model for testing - using Qwen2 1.5B which has official AWQ checkpoint
AWQ_MODELS = [
    "Qwen/Qwen2-1.5B-Instruct-AWQ",
]


@pytest.mark.skipif(
    not is_quant_method_supported("auto_awq"),
    reason="auto_awq is not supported on this GPU type.",
)
@pytest.mark.parametrize("model_id", AWQ_MODELS)
def test_auto_awq_quantization_method(
    model_id: str, monkeypatch, dist_init, workspace_init
):
    """Test that quantization='auto_awq' loads and runs correctly."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    model, vllm_config = load_model_without_vllm_runner(
        model_id,
        dtype=torch.float16,
        quantization="auto_awq",
        model_config_kwargs={"max_model_len": 2048},
    )
    target_device = torch.device(current_platform.device_type)

    from vllm.model_executor.layers.quantization.auto_awq import (
        AutoAWQLinearMethod,
        AutoAWQMarlinLinearMethod,
    )

    qkv_proj = model.model.layers[0].self_attn.qkv_proj
    assert isinstance(
        qkv_proj.quant_method,
        (AutoAWQLinearMethod, AutoAWQMarlinLinearMethod),
    ), (
        "Expected AutoAWQLinearMethod or AutoAWQMarlinLinearMethod, "
        f"got {type(qkv_proj.quant_method)}"
    )

    monkeypatch.setattr(Attention, "forward", lambda _, q, k, v: q.contiguous())
    input_ids = torch.tensor([1, 2, 3, 4], device=target_device)
    positions = torch.arange(input_ids.numel(), device=target_device)
    with (
        set_current_vllm_config(vllm_config),
        set_forward_context(None, vllm_config, num_tokens=input_ids.numel()),
    ):
        hidden_states = model(input_ids, positions, None)
        logits = model.compute_logits(hidden_states)
    assert torch.isfinite(logits).all()


def test_auto_awq_config_get_name():
    """Test that AutoAWQConfig.get_name() returns 'auto_awq'."""
    from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig

    assert AutoAWQConfig.get_name() == "auto_awq"


def _rocm_linear_quant_method(
    monkeypatch,
    group_size: int,
    zero_point: bool,
    input_size: int = 1024,
    input_size_per_partition: int | None = None,
):
    """Resolve the AWQ linear method ROCm would pick for a given config."""
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
    from vllm.platforms.interface import PlatformEnum

    # Platform predicates all derive from _enum, so this flips is_rocm() on and
    # is_cuda()/is_cpu()/is_xpu() off consistently for every module that holds a
    # reference to the singleton.
    monkeypatch.setattr(current_platform, "_enum", PlatformEnum.ROCM)

    quant_config = AutoAWQConfig(
        weight_bits=4,
        group_size=group_size,
        zero_point=zero_point,
        lm_head_quantized=False,
    )
    # get_quant_method only reads the layer sizes on this path.
    layer = object.__new__(LinearBase)
    layer.input_size = input_size
    layer.input_size_per_partition = input_size_per_partition or input_size
    layer.output_size = layer.output_size_per_partition = 2048
    return quant_config.get_quant_method(layer, prefix="model.layers.0.q_proj")


@pytest.mark.parametrize("group_size", [-1, 32, 64, 128])
def test_rocm_asymmetric_linear_routed_through_mp_linear_kernel(
    group_size: int, monkeypatch
):
    """On ROCm, zero-point AWQ linear layers must reach choose_mp_linear_kernel.

    ROCm has no Marlin kernel, but AutoAWQMarlinLinearMethod is the method that
    dispatches through choose_mp_linear_kernel, which is where the W4A16 kernels
    registered for PlatformEnum.ROCM live. AutoAWQLinearMethod bypasses them.
    """
    from vllm.model_executor.layers.quantization.auto_awq import (
        AutoAWQMarlinLinearMethod,
    )

    quant_method = _rocm_linear_quant_method(monkeypatch, group_size, zero_point=True)

    assert isinstance(quant_method, AutoAWQMarlinLinearMethod), (
        f"Expected AutoAWQMarlinLinearMethod on ROCm for group_size={group_size}, "
        f"got {type(quant_method)}"
    )


@pytest.mark.parametrize("group_size", [-1, 32, 64, 128])
def test_rocm_symmetric_linear_falls_back(group_size: int, monkeypatch):
    """Symmetric AWQ must keep falling back instead of failing to load.

    AutoAWQMarlinLinearMethod asserts verify_marlin_supported(), which rejects
    the AWQ uint4 type when there are no zero points. ROCm must therefore screen
    the same condition the CUDA path screens, or symmetric checkpoints raise
    ValueError at load time instead of using AutoAWQLinearMethod.
    """
    from vllm.model_executor.layers.quantization.auto_awq import AutoAWQLinearMethod

    quant_method = _rocm_linear_quant_method(monkeypatch, group_size, zero_point=False)

    assert isinstance(quant_method, AutoAWQLinearMethod), (
        f"Expected AutoAWQLinearMethod fallback on ROCm for group_size="
        f"{group_size} without zero points, got {type(quant_method)}"
    )


def test_rocm_tp_straddling_group_falls_back(monkeypatch):
    """ROCm takes the CUDA layer check: a group split across TP ranks falls back.

    K=384 is a multiple of group_size=128, but at TP=2 each rank holds K=192.
    """
    from vllm.model_executor.layers.quantization.auto_awq import AutoAWQLinearMethod

    quant_method = _rocm_linear_quant_method(
        monkeypatch, 128, zero_point=True, input_size=384, input_size_per_partition=192
    )

    assert isinstance(quant_method, AutoAWQLinearMethod)


def test_rocm_tp_aligned_partition_keeps_mp_kernel(monkeypatch):
    """K=512 at TP=2 holds whole groups per rank, so it keeps the mp kernel."""
    from vllm.model_executor.layers.quantization.auto_awq import (
        AutoAWQMarlinLinearMethod,
    )

    quant_method = _rocm_linear_quant_method(
        monkeypatch, 128, zero_point=True, input_size=1024, input_size_per_partition=512
    )

    assert isinstance(quant_method, AutoAWQMarlinLinearMethod)


def test_rocm_batch_invariant_linear_falls_back(monkeypatch):
    """Batch invariant mode must keep using AutoAWQLinearMethod on ROCm."""
    from vllm.model_executor.layers.quantization.auto_awq import AutoAWQLinearMethod

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    quant_method = _rocm_linear_quant_method(monkeypatch, 128, zero_point=True)

    assert isinstance(quant_method, AutoAWQLinearMethod)


def test_channelwise_row_parallel_misalignment_raises():
    """group_size=-1 sharded along K must fail loudly, not allocate 0 groups."""
    from vllm.model_executor.layers.quantization.auto_awq import (
        AutoAWQConfig,
        AutoAWQMarlinLinearMethod,
    )

    quant_config = AutoAWQConfig(
        weight_bits=4, group_size=-1, zero_point=True, lm_head_quantized=False
    )
    method = AutoAWQMarlinLinearMethod(quant_config)

    # Row-parallel layer at TP=2: each rank holds half of K.
    with pytest.raises(ValueError, match="not aligned"):
        method.create_weights(
            torch.nn.Module(),
            input_size_per_partition=128,
            output_partition_sizes=[256],
            input_size=256,
            output_size=256,
            params_dtype=torch.float16,
        )


requires_bf16_awq = pytest.mark.skipif(
    not current_platform.is_cuda_alike()
    or (current_platform.is_cuda() and not current_platform.has_device_capability(80)),
    reason="BF16 AWQ requires ROCm or CUDA SM80+",
)


@pytest.fixture
def bf16_awq_layer(dist_init):
    from vllm.model_executor.layers.quantization.auto_awq import (
        AutoAWQConfig,
        AutoAWQLinearMethod,
    )

    def make_layer(group_size):
        method = AutoAWQLinearMethod(AutoAWQConfig(4, group_size, True, False))
        layer = torch.nn.Module()
        with torch.device("cuda"):
            method.create_weights(layer, 96, [64], 96, 64, torch.bfloat16)
        return method, layer

    return make_layer


@requires_bf16_awq
@pytest.mark.parametrize(
    "num_tokens,group_size,batch_invariant",
    [(1, 32, False), (256, 32, False), (1, -1, True)],
)
def test_bf16_awq_fallback(
    bf16_awq_layer, monkeypatch, num_tokens, group_size, batch_invariant
):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", str(int(batch_invariant)))
    method, layer = bf16_awq_layer(group_size)
    layer.qweight.fill_(0x76543210)
    layer.qzeros.fill_(0x11111111)
    layer.scales.fill_(0.5)
    layer.scales[-1].fill_(1)
    x = layer.scales.new_zeros((num_tokens, 96))
    x[:, 0] = x[:, -1] = 1
    bias = x.new_full((64,), 0.25)

    lanes = x.new_tensor([0, 4, 1, 5, 2, 6, 3, 7]).repeat(8)
    expected = (lanes - 1) * (2 if group_size == -1 else 1.5) + bias
    torch.testing.assert_close(
        method.apply(layer, x, bias), expected.expand(num_tokens, -1), rtol=0, atol=0
    )


@requires_bf16_awq
@pytest.mark.parametrize("group_size,rows", [(16, 96), (32, 97)])
def test_bf16_awq_fallback_invalid_groups(bf16_awq_layer, group_size, rows):
    method, layer = bf16_awq_layer(group_size)
    if rows != layer.qweight.shape[0]:
        layer.qweight = torch.nn.Parameter(
            layer.qweight.new_empty((rows, 8)), requires_grad=False
        )
    with pytest.raises(ValueError, match="Unsupported group size"):
        method.apply(layer, layer.scales.new_ones((1, rows)))


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="BF16 CUDA AWQ requires SM80+",
)
def test_batch_invariant_awq_bf16_generation(vllm_runner, monkeypatch, enable_pickle):
    from vllm.model_executor.layers.quantization.auto_awq import (
        AutoAWQLinearMethod,
        AutoAWQMarlinLinearMethod,
    )

    def uses_awq_fallback(model) -> bool:
        qm = model.model.layers[0].self_attn.qkv_proj.quant_method
        if isinstance(qm, AutoAWQMarlinLinearMethod) and qm.kernel is None:
            qm = getattr(qm, "fallback", None)
        return isinstance(qm, AutoAWQLinearMethod)

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    # Humming is batch invariant and would bypass the BF16 fallback under test.
    monkeypatch.setenv("VLLM_DISABLED_KERNELS", "HummingLinearKernel")
    with vllm_runner(
        AWQ_MODELS[0],
        dtype="bfloat16",
        max_model_len=128,
        max_num_seqs=2,
        gpu_memory_utilization=0.5,
        enable_prefix_caching=False,
    ) as runner:
        assert runner.apply_model(uses_awq_fallback) == [True]
        [(ids, text, logprobs)] = runner.generate_greedy_logprobs([PROMPT], 4, 1)
        assert ids and text.strip() and logprobs
        assert all(
            math.isfinite(step[token].logprob)
            for token, step in zip(ids, logprobs, strict=True)
        )
