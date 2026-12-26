# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    WNA16MoEBackend,
    _backend_incompatibility_reason,
    _convert_moe_wna16_humming_tensors,
    convert_to_wna16_moe_kernel_format,
    map_wna16_backend,
)
from vllm.model_executor.layers.quantization import moe_wna16
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig
from vllm.model_executor.layers.quantization.moe_wna16 import (
    MoeWNA16Config,
    MoeWNA16Method,
)
from vllm.platforms import current_platform


def test_map_wna16_backend_supports_triton():
    assert map_wna16_backend("triton") == WNA16MoEBackend.TRITON


@pytest.mark.parametrize(
    "config",
    [
        {"desc_act": True, "group_size": 128},
        {
            "desc_act": False,
            "group_size": 128,
            "dynamic": {r"+:model\.layers\.0\..*": {"desc_act": True}},
        },
    ],
)
def test_moe_wna16_rejects_gptq_group_activation_order(config):
    config.update({"quant_method": "gptq", "bits": 4, "sym": True})
    with pytest.raises(ValueError, match="group activation ordering"):
        MoeWNA16Config.from_config(config)


def test_moe_wna16_accepts_channelwise_gptq_activation_order():
    config = {
        "quant_method": "gptq",
        "bits": 4,
        "group_size": -1,
        "desc_act": True,
        "sym": True,
    }
    assert MoeWNA16Config.is_moe_wna16_compatible(config)
    MoeWNA16Config.from_config(config)


@pytest.mark.parametrize(
    ("backend", "quant_config", "may_have_zp", "may_have_bias", "expected"),
    [
        (
            WNA16MoEBackend.TRITON,
            AutoAWQConfig(4, 128, True, False),
            True,
            False,
            "AutoAWQ weight layout",
        ),
        (
            WNA16MoEBackend.TRITON,
            AutoGPTQConfig(4, 128, False, True, False, {}, {}),
            False,
            True,
            "bias",
        ),
        (
            WNA16MoEBackend.MARLIN,
            MoeWNA16Config(
                linear_quant_method="gptq",
                weight_bits=4,
                group_size=128,
                has_zp=False,
                lm_head_quantized=False,
                modules_to_not_convert=None,
                full_config={},
            ),
            False,
            False,
            "MoeWNA16 checkpoint layout",
        ),
        (
            WNA16MoEBackend.RDNA3,
            AutoGPTQConfig(4, 128, False, True, False, {}, {}),
            False,
            False,
            "compressed-tensors",
        ),
        (
            WNA16MoEBackend.RDNA3,
            QuantizationArgs(
                num_bits=4,
                type=QuantizationType.INT,
                strategy=QuantizationStrategy.GROUP,
                symmetric=False,
                dynamic=False,
                group_size=128,
            ),
            True,
            False,
            "asymmetric",
        ),
        (
            WNA16MoEBackend.RDNA3,
            QuantizationArgs(
                num_bits=4,
                type=QuantizationType.INT,
                strategy=QuantizationStrategy.CHANNEL,
                symmetric=True,
                dynamic=False,
            ),
            False,
            False,
            "group-wise scales",
        ),
        (
            WNA16MoEBackend.RDNA_HYBRID,
            QuantizationArgs(
                num_bits=4,
                type=QuantizationType.INT,
                strategy=QuantizationStrategy.GROUP,
                symmetric=False,
                dynamic=False,
                group_size=128,
            ),
            True,
            False,
            "asymmetric",
        ),
        (
            WNA16MoEBackend.RDNA_HYBRID,
            QuantizationArgs(
                num_bits=4,
                type=QuantizationType.INT,
                strategy=QuantizationStrategy.GROUP,
                symmetric=True,
                dynamic=False,
                group_size=32,
            ),
            False,
            False,
            "group size",
        ),
    ],
)
def test_wna16_oracle_rejects_incompatible_quant_structures(
    backend, quant_config, may_have_zp, may_have_bias, expected
):
    from tests.kernels.moe.utils import make_dummy_moe_config

    moe_config = make_dummy_moe_config()

    reason = _backend_incompatibility_reason(
        backend=backend,
        moe_config=moe_config,
        quant_config=quant_config,
        may_have_zp=may_have_zp,
        may_have_bias=may_have_bias,
        allow_tile_padding=True,
    )

    assert reason is not None
    assert expected in reason


def test_compressed_tensors_nfirst_weights_pass_through_for_triton():
    """CT provides N-first [E, N, K_packed] int32; Triton expects N-first uint8.

    No transpose needed — just a view from int32 to uint8.
    """
    quant_config = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.GROUP,
        symmetric=True,
        dynamic=False,
        group_size=32,
    )
    # N-first layout: [E, N, K_packed]
    w13 = torch.arange(16, dtype=torch.int32).reshape(1, 8, 2)
    w2 = torch.arange(12, dtype=torch.int32).reshape(1, 6, 2)
    w13_scale = torch.arange(32, dtype=torch.float16).reshape(1, 8, 4)
    w2_scale = torch.arange(18, dtype=torch.float16).reshape(1, 6, 3)

    converted = convert_to_wna16_moe_kernel_format(
        backend=WNA16MoEBackend.TRITON,
        layer=torch.nn.Module(),
        quant_config=quant_config,
        w13=w13,
        w2=w2,
        w13_scale=w13_scale,
        w2_scale=w2_scale,
    )

    assert converted is not None
    assert torch.equal(converted[0], w13.contiguous().view(torch.uint8))
    assert torch.equal(converted[1], w2.contiguous().view(torch.uint8))
    assert torch.equal(converted[2], w13_scale)
    assert torch.equal(converted[3], w2_scale)


def test_gptq_nfirst_weights_pass_through_for_triton():
    """GPTQ frontend normalizes to N-first before calling oracle.

    Verifies the oracle handles N-first GPTQ inputs the same way as CT.
    """
    quant_config = AutoGPTQConfig(4, 128, False, True, False, {}, {})
    # N-first layout (after GPTQ frontend transpose): [E, N, K_packed]
    w13 = torch.arange(16, dtype=torch.int32).reshape(1, 8, 2)
    w2 = torch.arange(12, dtype=torch.int32).reshape(1, 6, 2)
    w13_scale = torch.arange(32, dtype=torch.float16).reshape(1, 8, 4)
    w2_scale = torch.arange(18, dtype=torch.float16).reshape(1, 6, 3)

    converted = convert_to_wna16_moe_kernel_format(
        backend=WNA16MoEBackend.TRITON,
        layer=torch.nn.Module(),
        quant_config=quant_config,
        w13=w13,
        w2=w2,
        w13_scale=w13_scale,
        w2_scale=w2_scale,
    )

    assert converted is not None
    assert torch.equal(converted[0], w13.contiguous().view(torch.uint8))
    assert torch.equal(converted[1], w2.contiguous().view(torch.uint8))
    assert torch.equal(converted[2], w13_scale)
    assert torch.equal(converted[3], w2_scale)


def test_moe_wna16_setup_forwards_selected_backend(monkeypatch):
    method = object.__new__(MoeWNA16Method)
    method.experts_cls = object
    method.wna16_backend = WNA16MoEBackend.HUMMING
    method.moe = object()
    quant_config = object()
    monkeypatch.setattr(
        method, "get_fused_moe_quant_config", lambda layer: quant_config
    )
    layer = SimpleNamespace(_expert_routing_tables=lambda: (None, None, None))
    captured = {}
    processed_layers: list[object] = []
    kernel = SimpleNamespace(
        fused_experts=SimpleNamespace(
            process_weights_after_loading=processed_layers.append
        )
    )

    def fake_make_wna16_moe_kernel(**kwargs):
        captured.update(kwargs)
        return kernel

    monkeypatch.setattr(moe_wna16, "make_wna16_moe_kernel", fake_make_wna16_moe_kernel)

    method._setup_kernel(layer)

    assert method.moe_kernel is kernel
    assert captured["backend"] == WNA16MoEBackend.HUMMING
    assert processed_layers == [layer]


@pytest.mark.parametrize("num_groups", [1, 2])
def test_moe_wna16_humming_adapter_repacks_uint8_tensors(num_groups):
    """Four zero-point bytes along the packed-N axis become one little-endian
    int32 word, including for a shard with a single scale group."""
    qweight = torch.arange(32, dtype=torch.uint8).reshape(1, 4, 8)
    scales = torch.arange(16, dtype=torch.float16).reshape(1, 4, 4)
    qzeros = torch.arange(8 * num_groups, dtype=torch.uint8).reshape(1, 8, num_groups)

    converted = _convert_moe_wna16_humming_tensors(
        {"qweight": qweight, "scales": scales, "qzeros": qzeros},
        has_zero_point=True,
    )

    assert torch.equal(converted["weight"], qweight.view(torch.int32))
    assert converted["weight"].shape == (1, 4, 2)
    assert torch.equal(converted["weight_scale"], scales)
    bytes_ = qzeros.to(torch.int64).reshape(1, 2, 4, num_groups)
    expected_qzeros = (
        bytes_[..., 0, :]
        | bytes_[..., 1, :] << 8
        | bytes_[..., 2, :] << 16
        | bytes_[..., 3, :] << 24
    ).to(torch.int32)
    assert torch.equal(converted["zero_point"], expected_qzeros)
    assert converted["zero_point"].shape == (1, 2, num_groups)


def test_moe_wna16_uses_humming_quant_config(monkeypatch):
    from vllm.model_executor.layers.quantization.utils import humming as humming_utils

    method = object.__new__(MoeWNA16Method)
    method.wna16_backend = WNA16MoEBackend.HUMMING
    layer = object()
    quant_config = object()
    monkeypatch.setattr(
        humming_utils,
        "get_humming_moe_quant_config",
        lambda actual_layer, *args, **kwargs: (
            quant_config if actual_layer is layer else None
        ),
    )

    assert method.get_fused_moe_quant_config(layer) is quant_config


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="Compressed-tensors Humming WNA16 MoE requires CUDA",
)
@pytest.mark.parametrize("num_bits", [3, 5, 6, 7])
def test_compressed_tensors_wna16_moe_create_weights_uses_ceil_packed_shapes(
    num_bits,
):
    pytest.importorskip("humming")

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (  # noqa: E501
        CompressedTensorsWNA16MoEMethod,
    )

    quant_args = QuantizationArgs(
        num_bits=num_bits,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.GROUP,
        symmetric=True,
        dynamic=False,
        group_size=128,
    )
    moe_config = make_dummy_moe_config(
        num_experts=2,
        hidden_dim=256,
        intermediate_size=512,
    )
    moe_config.moe_backend = "humming"
    method = CompressedTensorsWNA16MoEMethod(quant_args, None, moe_config)
    layer = torch.nn.Module()

    method.create_weights(
        layer,
        num_experts=2,
        hidden_size=256,
        intermediate_size_per_partition=512,
        params_dtype=torch.float16,
    )

    packed_hidden = (256 * num_bits + 31) // 32
    packed_intermediate = (512 * num_bits + 31) // 32
    assert method.wna16_backend == WNA16MoEBackend.HUMMING
    assert layer.w13_weight_packed.shape == (2, 1024, packed_hidden)
    assert layer.w2_weight_packed.shape == (2, 256, packed_intermediate)
    assert layer.w13_weight_scale.shape == (2, 1024, 2)
    assert layer.w2_weight_scale.shape == (2, 256, 4)
    assert layer.w13_weight_packed.dtype is torch.int32
    assert layer.w2_weight_scale.dtype is torch.float16


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="Compressed-tensors Humming WNA16 MoE requires CUDA",
)
def test_compressed_tensors_wna16_moe_converts_and_sets_up_humming_kernel():
    pytest.importorskip("humming")

    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (  # noqa: E501
        CompressedTensorsWNA16MoEMethod,
    )

    quant_args = QuantizationArgs(
        num_bits=3,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.GROUP,
        symmetric=True,
        dynamic=False,
        group_size=128,
    )
    moe_config = make_dummy_moe_config(
        num_experts=2,
        hidden_dim=256,
        intermediate_size=512,
    )
    moe_config.moe_backend = "humming"
    method = CompressedTensorsWNA16MoEMethod(quant_args, None, moe_config)
    layer = torch.nn.Module()
    layer.moe_config = moe_config
    layer.params_dtype = torch.bfloat16
    layer.layer_name = "test.humming_moe"
    layer._expert_routing_tables = lambda: (None, None, None)

    method.create_weights(
        layer,
        num_experts=2,
        hidden_size=256,
        intermediate_size_per_partition=512,
        params_dtype=torch.bfloat16,
    )
    layer.cuda()
    for parameter in layer.parameters():
        parameter.data.zero_()

    method.process_weights_after_loading(layer)

    assert method.wna16_backend == WNA16MoEBackend.HUMMING
    assert method.moe_kernel is not None
    assert set(layer.weight_schemas) == {"w13", "w2"}
    assert set(layer.humming_configs) == {"w13", "w2"}
    # The converted weights are written to the loaded params (one object each).
    assert layer.w13_weight_packed is layer.w13_weight
    assert layer.w2_weight_packed is layer.w2_weight
    assert layer.w13_weight.dtype is torch.int32
    assert layer.w2_weight.dtype is torch.int32


def test_moe_wna16_forwards_packed_modules_mapping_to_linear_delegate(monkeypatch):
    """The linear delegate must receive packed_modules_mapping.

    It is rebuilt from the raw HF quantization dict, which lists shard names and
    never fused ones, so without the mapping a fused layer resolves to
    `UnquantizedLinearMethod` and the checkpoint's qweight has nowhere to load.
    """
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig

    config = MoeWNA16Config(
        linear_quant_method="gptq",
        weight_bits=4,
        group_size=128,
        has_zp=False,
        lm_head_quantized=False,
        modules_to_not_convert=None,
        full_config={
            "bits": 4,
            "group_size": 128,
            "desc_act": False,
            "sym": True,
            "quant_method": "gptq",
            # As emitted by AutoGPTQ: shard names, never the fused name.
            "modules_in_block_to_quantize": [["mlp.gate_proj", "mlp.up_proj"]],
        },
    )
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}

    seen: dict[str, dict[str, list[str]]] = {}
    monkeypatch.setattr(
        AutoGPTQConfig,
        "get_quant_method",
        lambda self, layer, prefix: seen.setdefault(
            "mapping", self.packed_modules_mapping
        ),
    )
    layer = ColumnParallelLinear.__new__(ColumnParallelLinear)
    config.get_quant_method(layer, "model.layers.0.mlp.gate_up_proj")

    assert seen["mapping"] == {"gate_up_proj": ["gate_proj", "up_proj"]}


def test_xpu_platform_supports_moe_wna16():
    """Regression guard for the XPU quantization allowlist."""
    try:
        from vllm.platforms.xpu import XPUPlatform
    except ImportError:
        pytest.skip("vllm_xpu_kernels not importable outside an XPU stack")

    assert "moe_wna16" in XPUPlatform.supported_quantization


def _channelwise_int4_args() -> QuantizationArgs:
    """A per-channel int4 checkpoint, which leaves `group_size` unset."""
    args = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.CHANNEL,
        symmetric=True,
        dynamic=False,
    )
    assert args.group_size is None, "premise: CHANNEL leaves group_size unset"
    return args


@pytest.mark.skipif(
    current_platform.is_rocm(),
    reason="check_moe_marlin_supports_config rejects every config on ROCm",
)
@pytest.mark.parametrize("backend", [WNA16MoEBackend.MARLIN, WNA16MoEBackend.TRITON])
def test_wna16_oracle_accepts_unset_group_size(backend):
    """Both backends must *accept* a per-channel config, not just survive it.

    -1 is a supported Marlin group size and the shapes below pass the Marlin
    tiling checks, while Triton never reads group_size for QuantizationArgs.
    A reason string from either backend would mean the unset group_size cost
    the layer its preferred kernel instead of raising TypeError.
    """
    from tests.kernels.moe.utils import make_dummy_moe_config

    # hidden_dim % 128 and intermediate % 64 must hold, or the Marlin shape
    # check rejects the config before group_size is ever read.
    reason = _backend_incompatibility_reason(
        backend=backend,
        moe_config=make_dummy_moe_config(
            num_experts=2, hidden_dim=256, intermediate_size=512
        ),
        quant_config=_channelwise_int4_args(),
        may_have_zp=False,
        may_have_bias=False,
        allow_tile_padding=True,
    )

    assert reason is None


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="Marlin is only a candidate WNA16 MoE backend on CUDA; elsewhere "
    "__init__ takes the non-Marlin branch, which rejects channelwise",
)
def test_compressed_tensors_wna16_moe_marlin_prep_with_unset_group_size():
    """Load a per-channel checkpoint through the Marlin path end to end.

    `__init__` and Marlin weight prep read `group_size` independently, so
    both have to normalise the unset value. The post-repack shapes prove prep
    ran with the Marlin K/N rather than merely returning something.
    """
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (  # noqa: E501
        CompressedTensorsWNA16MoEMethod,
    )

    num_experts, hidden_size, intermediate_size = 2, 256, 512
    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
    )
    moe_config.moe_backend = "marlin"

    method = CompressedTensorsWNA16MoEMethod(_channelwise_int4_args(), None, moe_config)
    assert method.wna16_backend == WNA16MoEBackend.MARLIN
    assert method.group_size == -1

    layer = torch.nn.Module()
    layer.intermediate_size_per_partition = intermediate_size
    layer._expert_routing_tables = lambda: (None, None, None)
    method.create_weights(
        layer,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size_per_partition=intermediate_size,
        intermediate_size_full=intermediate_size,
        params_dtype=torch.bfloat16,
    )
    layer.cuda()
    for parameter in layer.parameters():
        parameter.data.zero_()

    method.process_weights_after_loading(layer)

    # gptq_marlin_moe_repack packs to (size_k // 16, size_n * 2) for int4; w13
    # is repacked with size_k=hidden_size, size_n=2*intermediate_size, and w2
    # the other way round. Channelwise keeps one scale group per channel.
    assert layer.w13_weight_packed.shape == (
        num_experts,
        hidden_size // 16,
        4 * intermediate_size,
    )
    assert layer.w2_weight_packed.shape == (
        num_experts,
        intermediate_size // 16,
        2 * hidden_size,
    )
    assert layer.w13_weight_scale.shape == (num_experts, 1, 2 * intermediate_size)
    assert layer.w2_weight_scale.shape == (num_experts, 1, hidden_size)


def test_moe_wna16_w13_qzeros_shard_split_int8_asym_gptq(monkeypatch):
    """8-bit asymmetric GPTQ MoE must split w13 zero-points by pack factor.

    `w13_qzeros` is packed along the intermediate dim by `bit8_pack_factor`,
    so the gate/up (w1/w3) boundary in the weight loader is
    `shard_size // bit8_pack_factor`. Hardcoding `shard_size // 2` only
    holds for 4-bit and raises a shape mismatch when loading an 8-bit
    (unpacked) checkpoint.
    """
    from tests.kernels.moe.utils import make_dummy_moe_config

    monkeypatch.setattr(
        moe_wna16, "get_tp_group", lambda: SimpleNamespace(device="cpu")
    )
    monkeypatch.setattr(moe_wna16, "get_tensor_model_parallel_rank", lambda: 0)

    num_experts, hidden, intermediate, group_size = 2, 256, 512, 128
    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        hidden_dim=hidden,
        intermediate_size=intermediate,
    )
    quant_config = MoeWNA16Config(
        linear_quant_method="gptq",
        weight_bits=8,
        group_size=group_size,
        has_zp=True,
        lm_head_quantized=False,
        modules_to_not_convert=[],
        full_config={},
    )
    method = object.__new__(MoeWNA16Method)
    method.quant_config = quant_config
    method.moe = moe_config

    layer = torch.nn.Module()
    layer.intermediate_size_per_partition = intermediate
    layer.moe_config = moe_config
    method.create_weights(
        layer,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size_per_partition=intermediate,
        params_dtype=torch.float16,
        weight_loader=lambda *a, **k: True,
    )

    # 8-bit is unpacked along the intermediate dim: dim1 == 2 * intermediate.
    assert layer.w13_qzeros.shape == (
        num_experts,
        2 * intermediate,
        hidden // group_size,
    )
    loader = layer.w13_qzeros.weight_loader

    # Raw GPTQ 8-bit qzeros per shard: int32 (num_groups, intermediate // 4);
    # the loader views them as uint8 -> (num_groups, intermediate), then
    # transposes and offsets by 1.
    num_groups = hidden // group_size
    raw_w1 = torch.arange(num_groups * (intermediate // 4), dtype=torch.int32).reshape(
        num_groups, intermediate // 4
    )
    raw_w3 = raw_w1 + 1000

    # Must not raise (old code raised a shape mismatch here for 8-bit).
    loader(layer.w13_qzeros, raw_w1, "w13_qzeros", "w1", 0, False)
    loader(layer.w13_qzeros, raw_w3, "w13_qzeros", "w3", 0, False)

    expected_w1 = raw_w1.view(torch.uint8).T + 1
    expected_w3 = raw_w3.view(torch.uint8).T + 1
    assert torch.equal(layer.w13_qzeros[0, :intermediate].cpu(), expected_w1)
    assert torch.equal(layer.w13_qzeros[0, intermediate:].cpu(), expected_w3)


def _routed_experts_layer() -> RoutedExperts:
    layer = object.__new__(RoutedExperts)
    layer.moe_config = FusedMoEConfig(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=128,
        intermediate_size=128,
        num_local_experts=4,
        num_logical_experts=4,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device="cpu",
        routing_method=RoutingMethodType.Default,
        intermediate_size_per_partition_unpadded=128,
    )
    return layer


_GPTQ_BASE = {
    "quant_method": "gptq",
    "bits": 4,
    "group_size": 128,
    "desc_act": False,
    "sym": True,
}


def _wna16_config(full_config: dict) -> MoeWNA16Config:
    return MoeWNA16Config(
        linear_quant_method=full_config.get("quant_method", "gptq"),
        weight_bits=4,
        group_size=128,
        has_zp=False,
        lm_head_quantized=False,
        modules_to_not_convert=None,
        full_config=full_config,
    )


_MAIN_EXPERTS = "language_model.model.layers.0.mlp.experts"
_MTP_EXPERTS = "mtp.layers.0.mlp.experts"


@pytest.mark.parametrize(
    "extra, prefix, unquantized",
    [
        # The checkpoint keeps its MTP draft head out of quantization.
        ({"dynamic": {r"-:.*mtp.*": {}}}, _MTP_EXPERTS, True),
        # ... and its main-model experts stay quantized.
        ({"dynamic": {r"-:.*mtp.*": {}}}, _MAIN_EXPERTS, False),
        # A checkpoint that says nothing keeps every layer quantized.
        ({}, _MTP_EXPERTS, False),
        # A positive rule listed before the catch-all wins, as in
        # navispace/Qwen3.6-35B-A3B-W8A16-GPTQ (its MTP experts are int8).
        (
            {"dynamic": {r"+:.*layers\.\d+\.mlp\.experts$": {}, "-:.*": {}}},
            _MTP_EXPERTS,
            False,
        ),
        # The quantized-module list names only the main model's experts.
        (
            {"modules_in_block_to_quantize": [f"{_MAIN_EXPERTS}.0.down_proj"]},
            _MTP_EXPERTS,
            True,
        ),
    ],
)
def test_moe_wna16_experts_follow_the_checkpoint_exclusions(
    extra, prefix, unquantized, monkeypatch, default_vllm_config
):
    """Routed experts the checkpoint left unquantized must not get WNA16 kernels.

    `--quantization moe_wna16` only knew `modules_to_not_convert`, so a GPTQ
    checkpoint that declares its exclusions in `dynamic` rules or in
    `modules_in_block_to_quantize` used to allocate `*_qweight` for a layer whose
    weights are plain BF16.
    """
    monkeypatch.setattr(
        moe_wna16, "select_wna16_moe_backend", lambda **kwargs: (None, None)
    )
    config = _wna16_config({**_GPTQ_BASE, **extra})

    method = config.get_quant_method(_routed_experts_layer(), prefix)

    assert isinstance(method, UnquantizedFusedMoEMethod) is unquantized


def _pack_gptq_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack uint4 [E, K, N] along K into GPTQ int32 [E, K // 8, N]."""
    packed = torch.zeros(
        (q.shape[0], q.shape[1] // 8, q.shape[2]), dtype=torch.int32, device=q.device
    )
    for i in range(8):
        packed |= (q[:, i::8, :] & 0xF) << (4 * i)
    return packed


def _pack_awq_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack uint4 [E, K, N] along N using AWQ nibble order [0, 2, 4, 6, 1, 3, 5, 7]."""
    awq_order = [0, 2, 4, 6, 1, 3, 5, 7]
    reordered = q.reshape(*q.shape[:-1], q.shape[-1] // 8, 8)[..., awq_order]
    packed = torch.zeros(reordered.shape[:-1], dtype=torch.int32, device=q.device)
    for i in range(8):
        packed |= (reordered[..., i] & 0xF) << (4 * i)
    return packed


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="Marlin MoE kernels require CUDA",
)
@pytest.mark.parametrize(
    ("quant_method", "hidden_size", "intermediate_size", "group_size"),
    [
        # hidden_size > group_size >= intermediate_size: w13 must permute scales
        # using K=hidden_size (scale_perm), not intermediate_size (scale_perm_single).
        ("gptq", 256, 128, 128),
        # Tile-padded AWQ where intermediate_size <= group_size < padded_N:
        # both w13 and padded w2 cross the group_size threshold.
        ("awq", 256, 32, 32),
        # Tile-padded GPTQ with non-multiple-of-64 intermediate_size.
        ("gptq", 256, 160, 32),
    ],
)
def test_moe_marlin_scale_permutation_matches_reference(
    quant_method,
    hidden_size,
    intermediate_size,
    group_size,
    workspace_init,
    default_vllm_config,
):
    """Marlin MoE scale permutation must use each projection's actual K and padded N."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
    from vllm.model_executor.layers.quantization.auto_awq import AutoAWQMoEMethod
    from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQMoEMethod

    torch.manual_seed(0)
    num_experts, topk, num_tokens = 2, 2, 4
    dtype = torch.float16
    device = torch.device("cuda")

    if quant_method == "gptq":
        quant_config = AutoGPTQConfig(
            weight_bits=4,
            group_size=group_size,
            desc_act=False,
            is_sym=True,
            lm_head_quantized=False,
            dynamic={},
            full_config={
                "quant_method": "gptq",
                "bits": 4,
                "group_size": group_size,
                "desc_act": False,
                "sym": True,
            },
        )
        expected_method_cls = AutoGPTQMoEMethod
    else:
        quant_config = AutoAWQConfig(
            weight_bits=4,
            group_size=group_size,
            zero_point=True,
            lm_head_quantized=False,
        )
        expected_method_cls = AutoAWQMoEMethod

    moe_config = make_dummy_moe_config(
        num_experts=num_experts,
        experts_per_token=topk,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        in_dtype=dtype,
    )
    moe_config.moe_backend = "marlin"
    expert_map_manager = ExpertMapManager(
        max_num_batched_tokens=num_tokens,
        top_k=topk,
        global_num_experts=num_experts,
        num_redundant_experts=0,
        num_expert_group=None,
        moe_parallel_config=moe_config.moe_parallel_config,
        placement_strategy="linear",
        enable_eplb=False,
    )
    layer = RoutedExperts(
        "model.layers.0.mlp.experts",
        dtype,
        moe_config,
        quant_config=quant_config,
        expert_map_manager=expert_map_manager,
    ).to(device)
    assert isinstance(layer.quant_method, expected_method_cls)
    assert layer.quant_method.wna16_moe_backend == WNA16MoEBackend.MARLIN

    q13 = torch.randint(
        0, 16, (num_experts, hidden_size, 2 * intermediate_size), dtype=torch.int32
    )
    s13 = (
        torch.rand(
            num_experts,
            hidden_size // group_size,
            2 * intermediate_size,
            dtype=torch.float32,
        )
        * 0.1
        + 0.02
    ).to(dtype)
    q2 = torch.randint(
        0, 16, (num_experts, intermediate_size, hidden_size), dtype=torch.int32
    )
    s2 = (
        torch.rand(
            num_experts,
            intermediate_size // group_size,
            hidden_size,
            dtype=torch.float32,
        )
        * 0.1
        + 0.02
    ).to(dtype)

    if quant_method == "gptq":
        zp13 = torch.full(
            (num_experts, hidden_size // group_size, 2 * intermediate_size), 8.0
        )
        zp2 = torch.full(
            (num_experts, intermediate_size // group_size, hidden_size), 8.0
        )
        layer.w13_qweight.data.copy_(_pack_gptq_int4(q13).to(device))
        layer.w2_qweight.data.copy_(_pack_gptq_int4(q2).to(device))
    else:
        zp13 = torch.randint(
            4,
            12,
            (num_experts, hidden_size // group_size, 2 * intermediate_size),
            dtype=torch.int32,
        )
        zp2 = torch.randint(
            4,
            12,
            (num_experts, intermediate_size // group_size, hidden_size),
            dtype=torch.int32,
        )
        layer.w13_qweight.data.copy_(_pack_awq_int4(q13).to(device))
        layer.w2_qweight.data.copy_(_pack_awq_int4(q2).to(device))
        layer.w13_qzeros.data.copy_(_pack_awq_int4(zp13).to(device))
        layer.w2_qzeros.data.copy_(_pack_awq_int4(zp2).to(device))

    layer.w13_scales.data.copy_(s13.to(device))
    layer.w2_scales.data.copy_(s2.to(device))
    layer.quant_method.process_weights_after_loading(layer)

    x = (torch.randn(num_tokens, hidden_size, dtype=torch.float32) * 0.25).to(
        dtype=dtype, device=device
    )
    topk_ids = torch.tensor(
        [[0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.int32, device=device
    )
    topk_weights = torch.full(
        (num_tokens, topk), 0.5, dtype=torch.float32, device=device
    )

    out = layer.quant_method.apply(layer, x, topk_weights, topk_ids, None, None)

    w13_ref = (q13.float() - zp13.float().repeat_interleave(group_size, dim=1)) * (
        s13.float().repeat_interleave(group_size, dim=1)
    )
    w2_ref = (q2.float() - zp2.float().repeat_interleave(group_size, dim=1)) * (
        s2.float().repeat_interleave(group_size, dim=1)
    )
    ref = torch.zeros(num_tokens, hidden_size, dtype=torch.float32)
    x_cpu = x.cpu().float()
    ids_cpu = topk_ids.cpu()
    weights_cpu = topk_weights.cpu()
    for t in range(num_tokens):
        for slot in range(topk):
            expert = int(ids_cpu[t, slot])
            gate_up = x_cpu[t] @ w13_ref[expert]
            gate, up = gate_up[:intermediate_size], gate_up[intermediate_size:]
            hidden = torch.nn.functional.silu(gate) * up
            ref[t] += weights_cpu[t, slot] * (hidden @ w2_ref[expert])

    torch.testing.assert_close(out.cpu(), ref.to(dtype), rtol=5e-2, atol=5e-2)
