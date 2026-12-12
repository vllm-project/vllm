# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from inspect import Parameter, signature

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEQuantConfig,
    FusedMoEQuantSchema,
    FusedMoEStaticQuantDesc,
    biased_moe_quant_config,
    fp8_w8a8_moe_quant_config,
    fp8_w8a16_moe_quant_config,
    gptq_marlin_moe_quant_config,
    int4_w4a16_moe_quant_config,
    int4_w4afp8_moe_quant_config,
    int8_w8a8_moe_quant_config,
    int8_w8a16_moe_quant_config,
    mxfp4_moe_quant_config,
    mxfp4_mxfp8_moe_quant_config,
    mxfp4_w4a8_moe_quant_config,
    mxfp4_w4a16_moe_quant_config,
    nvfp4_moe_quant_config,
    nvfp4_w4a16_moe_quant_config,
    ocp_mx_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.int4_emulation_moe import (
    Int4EmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    make_fp8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    make_wna16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    make_mxfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    make_nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.oracle.w4a8 import (
    W4A8MoeBackend,
    make_w4a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
    make_w4a8_int8_moe_quant_config,
)
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import OCP_MX_Scheme
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt4Static32,
    kInt4Static32Asym,
    kInt4StaticAsym,
    kInt4W4A8StaticChannelSym,
    kInt4W4A8StaticGroup128Sym,
    kInt8Static,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv


def _scale() -> torch.Tensor:
    return torch.ones(1)


def _configs() -> list[FusedMoEQuantConfig]:
    fp8_dtype = current_platform.fp8_dtype()
    return [
        FusedMoEQuantConfig.make(),
        biased_moe_quant_config(_scale(), _scale()),
        fp8_w8a8_moe_quant_config(_scale(), _scale()),
        fp8_w8a8_moe_quant_config(
            _scale(), _scale(), a1_scale=_scale(), a2_scale=_scale()
        ),
        fp8_w8a8_moe_quant_config(_scale(), _scale(), per_act_token_quant=True),
        fp8_w8a8_moe_quant_config(_scale(), _scale(), per_out_ch_quant=True),
        fp8_w8a8_moe_quant_config(_scale(), _scale(), block_shape=[128, 128]),
        int8_w8a8_moe_quant_config(_scale(), _scale(), _scale(), _scale()),
        gptq_marlin_moe_quant_config(_scale(), _scale(), weight_bits=4, group_size=128),
        gptq_marlin_moe_quant_config(_scale(), _scale(), weight_bits=8, group_size=-1),
        mxfp4_w4a16_moe_quant_config(_scale(), _scale()),
        mxfp4_mxfp8_moe_quant_config(_scale(), _scale()),
        mxfp4_w4a8_moe_quant_config(
            _scale(), _scale(), a1_scale=_scale(), a2_scale=_scale()
        ),
        ocp_mx_moe_quant_config("mxfp4", _scale(), _scale()),
        nvfp4_moe_quant_config(
            _scale(), _scale(), _scale(), _scale(), _scale(), _scale()
        ),
        mxfp4_moe_quant_config(_scale(), _scale()),
        nvfp4_w4a16_moe_quant_config(_scale(), _scale(), _scale(), _scale()),
        int4_w4a16_moe_quant_config(_scale(), _scale(), block_shape=[1, 128]),
        fp8_w8a16_moe_quant_config(_scale(), _scale()),
        int8_w8a16_moe_quant_config(_scale(), _scale()),
        int4_w4afp8_moe_quant_config(
            _scale(), _scale(), _scale(), _scale(), block_shape=[128, 128]
        ),
        FusedMoEQuantConfig.make(fp8_dtype, weight_dtype="int4", block_shape=[1, 128]),
    ]


def _legacy_metadata():
    fp8 = current_platform.fp8_dtype()
    tensor = GroupShape.PER_TENSOR
    token = GroupShape.PER_TOKEN
    block = GroupShape(128, 128)
    group = GroupShape(1, 128)
    return [
        (None, None, None, None),  # Unquantized
        (None, None, None, None),  # Biased
        (fp8, fp8, tensor, None),  # Dynamic FP8
        (fp8, fp8, tensor, None),  # Static FP8
        (fp8, fp8, token, None),  # Per-token FP8
        (fp8, fp8, tensor, token),  # Per-channel weight scales
        (fp8, fp8, block, block),  # Block FP8
        (torch.int8, torch.int8, tensor, None),
        (None, "int4", group, group),  # GPTQ INT4
        (None, torch.int8, None, None),  # GPTQ INT8
        (None, "mxfp4", None, None),
        ("mxfp8", "mxfp4", None, None),
        ("fp8", "mxfp4", None, None),
        ("mxfp4", "mxfp4", tensor, None),  # OCP MX
        ("nvfp4", "nvfp4", tensor, None),
        ("mxfp4", "mxfp4", tensor, None),
        (None, "nvfp4", None, None),
        (None, "int4", group, group),
        (None, fp8, None, None),
        (None, torch.int8, None, None),
        (torch.float8_e4m3fn, "int4", block, block),
        (fp8, "int4", group, group),
    ]


def _legacy_surface(
    quant_dtype: torch.dtype | str | None,
    weight_quant_dtype: torch.dtype | str | None,
    a_shape: GroupShape | None,
    w_shape: GroupShape | None,
) -> dict[str, object]:
    is_quantized = quant_dtype is not None

    if a_shape is not None and a_shape not in (
        GroupShape.PER_TENSOR,
        GroupShape.PER_TOKEN,
    ):
        block_shape = list(a_shape)
    else:
        block_shape = None

    if is_quantized:
        if block_shape is not None:
            scale_shape = (32, cdiv(4096, block_shape[1]))
        elif a_shape == GroupShape.PER_TOKEN:
            scale_shape = (32, 1)
        else:
            scale_shape = (1, 1)
    else:
        scale_shape = None

    if (quant_dtype is not None and not isinstance(quant_dtype, str)) or (
        weight_quant_dtype is not None and not isinstance(weight_quant_dtype, str)
    ):
        ocp_mx_scheme = None
    else:
        ocp_mx_scheme = OCP_MX_Scheme.from_quant_dtype(quant_dtype, weight_quant_dtype)
        ocp_mx_scheme = ocp_mx_scheme.value if ocp_mx_scheme is not None else None

    use_fp8_w8a8 = quant_dtype == current_platform.fp8_dtype()
    use_int8_w8a8 = quant_dtype == torch.int8
    use_int8_w8a16 = quant_dtype is None and weight_quant_dtype == torch.int8
    use_fp8_w8a16 = (
        quant_dtype is None and weight_quant_dtype == current_platform.fp8_dtype()
    )
    use_int4_w4a16 = quant_dtype is None and weight_quant_dtype == "int4"

    def config_name(dtype: torch.dtype) -> str | None:
        if use_fp8_w8a8:
            return "fp8_w8a8"
        if use_fp8_w8a16:
            return "fp8_w8a16"
        if use_int8_w8a16:
            return "int8_w8a16"
        if use_int4_w4a16:
            return "int4_w4a16"
        if ocp_mx_scheme is not None:
            return None
        if dtype == torch.float32:
            return "float32"
        return None

    return {
        "quant_dtype": quant_dtype,
        "weight_quant_dtype": weight_quant_dtype,
        "is_quantized": is_quantized,
        "is_per_act_token": a_shape == GroupShape.PER_TOKEN,
        "per_act_token_quant": a_shape == GroupShape.PER_TOKEN,
        "per_out_ch_quant": w_shape == GroupShape.PER_TOKEN,
        "is_per_tensor": a_shape == GroupShape.PER_TENSOR,
        "block_shape": block_shape,
        "is_block_quantized": block_shape is not None,
        "use_fp8_w8a8": use_fp8_w8a8,
        "use_int8_w8a8": use_int8_w8a8,
        "use_int8_w8a16": use_int8_w8a16,
        "use_fp8_w8a16": use_fp8_w8a16,
        "use_int4_w4a16": use_int4_w4a16,
        "use_nvfp4_w4a16": quant_dtype is None and weight_quant_dtype == "nvfp4",
        "ocp_mx_scheme": ocp_mx_scheme,
        "use_mxfp4_w4a16": quant_dtype is None and weight_quant_dtype == "mxfp4",
        "use_mxfp4_w4a4": quant_dtype == "mxfp4" and weight_quant_dtype == "mxfp4",
        "use_nvfp4_w4a4": quant_dtype == "nvfp4",
        "use_mxfp4_w4a8": quant_dtype == "fp8" and weight_quant_dtype == "mxfp4",
        "scale_shape": scale_shape,
        "batched_scale_shape": ((8, *scale_shape) if scale_shape is not None else None),
        "config_name_float16": config_name(torch.float16),
        "config_name_float32": config_name(torch.float32),
    }


def _current_surface(config: FusedMoEQuantConfig) -> dict[str, object]:
    return {
        "quant_dtype": config.quant_dtype,
        "weight_quant_dtype": config.weight_quant_dtype,
        "is_quantized": config.is_quantized,
        "is_per_act_token": config.is_per_act_token,
        "per_act_token_quant": config.per_act_token_quant,
        "per_out_ch_quant": config.per_out_ch_quant,
        "is_per_tensor": config.is_per_tensor,
        "block_shape": config.block_shape,
        "is_block_quantized": config.is_block_quantized,
        "use_fp8_w8a8": config.use_fp8_w8a8,
        "use_int8_w8a8": config.use_int8_w8a8,
        "use_int8_w8a16": config.use_int8_w8a16,
        "use_fp8_w8a16": config.use_fp8_w8a16,
        "use_int4_w4a16": config.use_int4_w4a16,
        "use_nvfp4_w4a16": config.use_nvfp4_w4a16,
        "ocp_mx_scheme": config.ocp_mx_scheme,
        "use_mxfp4_w4a16": config.use_mxfp4_w4a16,
        "use_mxfp4_w4a4": config.use_mxfp4_w4a4,
        "use_nvfp4_w4a4": config.use_nvfp4_w4a4,
        "use_mxfp4_w4a8": config.use_mxfp4_w4a8,
        "scale_shape": config.scale_shape(32, 4096),
        "batched_scale_shape": config.batched_scale_shape(8, 32, 4096),
        "config_name_float16": config.config_name(torch.float16),
        "config_name_float32": config.config_name(torch.float32),
    }


@pytest.mark.parametrize(
    ("config", "quant_dtype", "weight_dtype", "a_shape", "w_shape"),
    [
        (config, *metadata)
        for config, metadata in zip(_configs(), _legacy_metadata(), strict=True)
    ],
)
def test_schema_delegates_static_properties(
    config: FusedMoEQuantConfig,
    quant_dtype: torch.dtype | str | None,
    weight_dtype: torch.dtype | str | None,
    a_shape: GroupShape | None,
    w_shape: GroupShape | None,
) -> None:
    schema = config.quant_schema

    assert config.quant_dtype == schema.quant_dtype
    assert config.weight_quant_dtype == schema.weight_quant_dtype
    assert config.is_quantized == schema.is_quantized
    assert config.is_per_act_token == schema.is_per_act_token
    assert config.per_act_token_quant == schema.per_act_token_quant
    assert config.per_out_ch_quant == schema.per_out_ch_quant
    assert config.is_per_tensor == schema.is_per_tensor
    assert config.block_shape == schema.block_shape
    assert config.is_block_quantized == schema.is_block_quantized
    assert config.use_fp8_w8a8 == schema.use_fp8_w8a8
    assert config.use_int8_w8a8 == schema.use_int8_w8a8
    assert config.use_int8_w8a16 == schema.use_int8_w8a16
    assert config.use_fp8_w8a16 == schema.use_fp8_w8a16
    assert config.use_int4_w4a16 == schema.use_int4_w4a16
    assert config.use_nvfp4_w4a16 == schema.use_nvfp4_w4a16
    assert config.ocp_mx_scheme == schema.ocp_mx_scheme
    assert config.use_mxfp4_w4a16 == schema.use_mxfp4_w4a16
    assert config.use_mxfp4_w4a4 == schema.use_mxfp4_w4a4
    assert config.use_nvfp4_w4a4 == schema.use_nvfp4_w4a4
    assert config.use_mxfp4_w4a8 == schema.use_mxfp4_w4a8
    assert config.scale_shape(32, 4096) == schema.scale_shape(32, 4096)
    assert config.batched_scale_shape(8, 32, 4096) == schema.batched_scale_shape(
        8, 32, 4096
    )
    for dtype in (torch.float16, torch.float32):
        assert config.config_name(dtype) == schema.config_name(dtype)

    assert _current_surface(config) == _legacy_surface(
        quant_dtype, weight_dtype, a_shape, w_shape
    )
    assert schema.a1.legacy_group_shape == a_shape
    assert schema.w1.legacy_group_shape == w_shape


def test_schema_preserves_legacy_shape_absence() -> None:
    config = mxfp4_mxfp8_moe_quant_config(_scale(), _scale())

    assert config.quant_dtype == "mxfp8"
    assert config.block_shape is None
    assert config.is_per_tensor is False
    assert config.is_per_act_token is False
    assert config.quant_schema.a1.group_shape == GroupShape(1, 32)
    assert config.quant_schema.a1.legacy_group_shape is None
    assert config.quant_schema.w1.group_shape == GroupShape(1, 32)
    assert config.quant_schema.w1.legacy_group_shape is None


@pytest.mark.parametrize(
    "weight_bits, weight_key", [(4, kInt4Static), (8, kInt8Static)]
)
@pytest.mark.parametrize("group_size", [-1, 128])
def test_gptq_schema_keeps_packed_key_and_alignment(
    weight_bits: int, weight_key: QuantKey, group_size: int
) -> None:
    scale = torch.ones(1, dtype=torch.float16)
    # CPU kernels may also need explicit zero points for symmetric weights.
    zp = torch.zeros(1, dtype=torch.int32)
    config = gptq_marlin_moe_quant_config(
        scale, scale, weight_bits, group_size, w1_zp=zp, w2_zp=zp
    )

    assert config.quant_dtype is None
    assert config.weight_quant_dtype == ("int4" if weight_bits == 4 else torch.int8)
    assert config.block_shape == (None if group_size == -1 else [1, group_size])
    assert config.quant_schema.activation_key is None
    assert config.quant_schema.weight_key == weight_key
    assert config.quant_schema.w1.has_zero_point
    assert config.w1_zp is zp


def test_canonical_quant_keys() -> None:
    fp8_dtype = current_platform.fp8_dtype()

    static_fp8 = FusedMoEQuantConfig.make(
        fp8_dtype, a1_scale=_scale(), a2_scale=_scale()
    )
    assert static_fp8.quant_schema.activation_key == kFp8StaticTensorSym
    assert static_fp8.quant_schema.weight_key == kFp8StaticTensorSym
    assert static_fp8.quant_schema.a1.is_scale_static is True
    assert static_fp8.quant_schema.a1.is_scale_dynamic is False

    dynamic_fp8 = FusedMoEQuantConfig.make(fp8_dtype, per_act_token_quant=True)
    assert dynamic_fp8.quant_schema.activation_key == kFp8DynamicTokenSym
    assert dynamic_fp8.quant_schema.a1.is_scale_static is False
    assert dynamic_fp8.quant_schema.a1.is_scale_dynamic is True

    block_fp8 = fp8_w8a8_moe_quant_config(_scale(), _scale(), block_shape=[128, 128])
    assert block_fp8.quant_schema.activation_key == kFp8Dynamic128Sym
    assert block_fp8.quant_schema.weight_key == kFp8Static128BlockSym
    assert block_fp8.block_shape == [128, 128]

    nvfp4 = nvfp4_moe_quant_config(
        _scale(), _scale(), _scale(), _scale(), _scale(), _scale()
    )
    assert nvfp4.quant_schema.activation_key == kNvfp4Dynamic
    assert nvfp4.quant_schema.weight_key == kNvfp4Static

    mxfp4 = mxfp4_moe_quant_config(_scale(), _scale())
    assert mxfp4.quant_schema.activation_key == kMxfp4Dynamic
    assert mxfp4.quant_schema.weight_key == kMxfp4Static

    mxfp4_w4a16 = mxfp4_w4a16_moe_quant_config(_scale(), _scale())
    assert mxfp4_w4a16.quant_schema.activation_key is None
    assert mxfp4_w4a16.deferred_activation_key is None
    assert mxfp4_w4a16.quant_schema.weight_key == kMxfp4Static

    mxfp4_mxfp8 = mxfp4_mxfp8_moe_quant_config(_scale(), _scale())
    assert mxfp4_mxfp8.quant_schema.activation_key == kMxfp8Dynamic
    assert mxfp4_mxfp8.quant_schema.weight_key == kMxfp4Static


@pytest.mark.parametrize(
    ("per_token_activation", "activation_key"),
    [(False, kNvfp4Dynamic), (True, kNvfp4DynamicToken)],
)
def test_nvfp4_schema_preserves_activation_outer_scale(
    per_token_activation: bool,
    activation_key: QuantKey,
) -> None:
    scale = _scale()
    config = make_nvfp4_moe_quant_config(
        NvFp4MoeBackend.FLASHINFER_TRTLLM,
        scale,
        scale,
        scale,
        scale,
        scale,
        scale,
        per_token_activation=per_token_activation,
    )

    assert config.quant_schema.activation_key == activation_key
    assert config.quant_schema.weight_key == kNvfp4Static
    assert config.is_per_tensor


def test_deepgemm_mxfp4_config_uses_native_fp8_activations() -> None:
    config = make_mxfp4_moe_quant_config(
        Mxfp4MoeBackend.DEEPGEMM_MXFP4, _scale(), _scale()
    )

    assert config is not None
    assert config.quant_dtype == current_platform.fp8_dtype()
    assert config.use_fp8_w8a8
    assert not config.use_mxfp4_w4a8
    assert config.block_shape == [128, 128]
    assert config.quant_schema.w1.legacy_group_shape is None
    assert config.quant_schema.w2.legacy_group_shape is None


@pytest.mark.parametrize(
    "backend",
    [
        Mxfp4MoeBackend.FLASHINFER_MOE_EP_CUTEDSL,
        Mxfp4MoeBackend.FLASHINFER_MOE_EP_DEEP_GEMM,
    ],
)
def test_flashinfer_moe_ep_mxfp4_schema_records_unquantized_inputs(
    backend: Mxfp4MoeBackend,
) -> None:
    config = make_mxfp4_moe_quant_config(backend, _scale(), _scale())

    assert config is not None
    assert config.quant_dtype is None
    assert config.quant_schema.activation_key is None
    assert config.quant_schema.weight_key == kMxfp4Static


@pytest.mark.parametrize(
    "backend", [Fp8MoeBackend.DEEPGEMM, Fp8MoeBackend.BATCHED_DEEPGEMM]
)
def test_deepgemm_fp8_schema_uses_logical_key_for_packed_scales(
    backend: Fp8MoeBackend,
) -> None:
    packed_scale = torch.ones(1, dtype=torch.int32)
    config = make_fp8_moe_quant_config(
        backend, packed_scale, packed_scale, None, None, block_shape=[128, 128]
    )

    assert config.quant_schema.weight_key == kFp8Static128BlockSym
    assert config.quant_schema.activation_key == kFp8Dynamic128Sym
    assert config.w1_scale is config.w2_scale is packed_scale


def test_cpu_w8a8_schema_records_activation_keys_per_gemm() -> None:
    scale = _scale()
    config = make_fp8_moe_quant_config(
        Fp8MoeBackend.CPU_W8A8, scale, scale, None, None, block_shape=[128, 128]
    )

    assert config.quant_schema.a1_key == kFp8DynamicTokenSym
    assert config.quant_schema.a2_key is None
    assert config.quant_schema.weight_key == kFp8Static128BlockSym
    assert config.block_shape == [128, 128]


@pytest.mark.parametrize(
    ("block_shape", "per_out_ch_quant", "expected_key"),
    [
        (None, False, kFp8StaticTensorSym),
        (None, True, kFp8StaticChannelSym),
        ([128, 128], False, kFp8Static128BlockSym),
        ([1, 32], False, kMxfp8Static),
    ],
)
def test_marlin_schema_preserves_logical_fp8_weight_key(
    block_shape: list[int] | None, per_out_ch_quant: bool, expected_key: QuantKey
) -> None:
    scale = torch.ones(1, dtype=torch.bfloat16)
    config = make_fp8_moe_quant_config(
        Fp8MoeBackend.MARLIN,
        scale,
        scale,
        None,
        None,
        block_shape=block_shape,
        per_out_ch_quant=per_out_ch_quant,
    )

    assert config.quant_schema.weight_key == expected_key
    assert config.quant_schema.activation_key is None
    assert config.use_fp8_w8a16
    assert config.w1_scale is scale


@pytest.mark.parametrize(
    ("num_bits", "group_size", "expected_key"),
    [
        (4, 32, kInt4Static32),
        (4, 32, kInt4Static32Asym),
        (4, 128, kInt4Static),
        (4, 128, kInt4StaticAsym),
        (8, 128, kInt8Static),
    ],
)
def test_wna16_weight_keys_match_oracle(
    num_bits: int, group_size: int, expected_key: QuantKey
) -> None:
    scale = torch.ones(1, dtype=torch.float16)
    zp = None if expected_key.symmetric else torch.zeros(1, dtype=torch.int32)
    config = make_wna16_moe_quant_config(
        scale, scale, group_size, num_bits, w1_zp=zp, w2_zp=zp
    )

    assert config.quant_schema.weight_key == expected_key
    assert config.quant_schema.w1.legacy_group_shape == GroupShape(0, group_size)
    assert config.block_shape == [0, group_size]
    assert config.weight_quant_dtype == ("int4" if num_bits == 4 else torch.int8)


def test_int4_emulation_uses_bf16_tuning_config() -> None:
    w1_bias, w2_bias = _scale(), _scale()
    config = int4_w4a16_moe_quant_config(
        _scale(),
        _scale(),
        w1_zp=_scale(),
        w2_zp=_scale(),
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        block_shape=[0, 128],
        gemm1_alpha=1.5,
        gemm1_beta=0.5,
        gemm1_clamp_limit=7.0,
    )
    assert config.config_name(torch.bfloat16) == "int4_w4a16"

    moe = make_dummy_moe_config(hidden_dim=128, intermediate_size=128)
    experts = Int4EmulationTritonExperts(moe, config)

    execution_config = experts.quant_config
    assert execution_config.config_name(torch.bfloat16) is None
    assert execution_config.quant_dtype is None
    assert execution_config.weight_quant_dtype is None
    assert execution_config.block_shape is None
    assert execution_config.w1_scale is None
    assert execution_config.w2_scale is None
    assert execution_config.w1_zp is None
    assert execution_config.w2_zp is None
    assert execution_config.w1_bias is w1_bias
    assert execution_config.w2_bias is w2_bias
    assert experts.activation_config.alpha == 1.5
    assert experts.activation_config.beta == 0.5
    assert experts.activation_config.clamp_limit == 7.0
    assert config.config_name(torch.bfloat16) == "int4_w4a16"


def test_schema_replace_preserves_deferred_activation_and_runtime_data() -> None:
    config = mxfp4_w4a16_moe_quant_config(
        _scale(), _scale(), deferred_activation_key=kMxfp8Dynamic
    )
    updated = config.schema_replace(is_scale_swizzled=False, gemm1_clamp_limit=0.0)

    assert config.is_scale_swizzled is True
    assert config.gemm1_clamp_limit is None
    assert updated.is_scale_swizzled is False
    assert updated.gemm1_clamp_limit == 0.0
    assert updated.quant_schema.activation_key is None
    assert updated.deferred_activation_key == kMxfp8Dynamic
    assert updated.use_mxfp4_w4a16
    assert updated.w1_scale is config.w1_scale


def test_config_reads_static_abi_and_activation_values_from_schema() -> None:
    config = FusedMoEQuantConfig.make(
        current_platform.fp8_dtype(),
        is_scale_swizzled=False,
        is_scale_transposed=True,
        mx_alignment=128,
        gemm1_alpha=1.5,
        gemm1_beta=2.5,
        gemm1_clamp_limit=3.5,
    )
    schema = config.quant_schema
    assert config.is_scale_swizzled is schema.is_scale_swizzled is False
    assert config.is_scale_transposed is schema.is_scale_transposed is True
    assert config.mx_alignment == schema.mx_alignment == 128
    assert config.gemm1_alpha == schema.gemm1_alpha == 1.5
    assert config.gemm1_beta == schema.gemm1_beta == 2.5
    assert config.gemm1_clamp_limit == schema.gemm1_clamp_limit == 3.5


def test_common_role_keys_require_uniform_roles() -> None:
    config = FusedMoEQuantConfig.make(current_platform.fp8_dtype())
    schema = config.quant_schema
    mismatched = replace(
        schema,
        a2=FusedMoEStaticQuantDesc(key=kFp8StaticTensorSym),
    )

    with pytest.raises(ValueError, match="activation roles"):
        _ = mismatched.activation_key


@pytest.mark.parametrize("codec", ["iq2_xs", "iq2_xxs", "q8_0"])
def test_opaque_legacy_weight_dtype_is_not_dropped(codec: str) -> None:
    config = FusedMoEQuantConfig.make(weight_dtype=codec)

    assert config.quant_schema.weight_key is None
    assert config.quant_schema.weight_quant_dtype is None
    assert config.weight_quant_dtype == codec


def test_cutlass_w4a8_fp8_schema_preserves_logical_key_for_packed_scales() -> None:
    packed_scale = torch.empty(1, dtype=torch.float8_e4m3fn)
    channel_scale = _scale()
    config = make_w4a8_moe_quant_config(
        W4A8MoeBackend.CUTLASS, packed_scale, packed_scale, channel_scale, channel_scale
    )

    assert config.quant_schema.weight_key == kInt4Static
    assert config.quant_schema.activation_key == kFp8DynamicTokenSym
    assert config.per_out_ch_quant
    assert config.w1_scale is config.w2_scale is packed_scale
    assert config.g1_alphas is config.g2_alphas is channel_scale


@pytest.mark.parametrize(
    ("group_shape", "weight_key"),
    [
        (None, kInt4W4A8StaticChannelSym),
        (GroupShape.PER_CHANNEL, kInt4W4A8StaticChannelSym),
        (GroupShape(1, 128), kInt4W4A8StaticGroup128Sym),
    ],
)
def test_prepacked_w4a8_derives_weight_key_and_preserves_legacy_layout(
    group_shape: GroupShape | None,
    weight_key: QuantKey,
) -> None:
    config = make_w4a8_int8_moe_quant_config(block_shape=group_shape)

    assert config.quant_schema.a1.key is None
    assert config.quant_schema.weight_key == weight_key
    assert config.quant_schema.a1.group_shape == group_shape
    assert config.quant_schema.w1.legacy_group_shape == group_shape
    assert config.block_shape == (
        list(group_shape) if group_shape is not None else None
    )
    assert config.is_quantized is False
    assert config.weight_quant_dtype is None
    assert config.use_int8_w8a16 is False


def test_alignment_shape_cannot_duplicate_key_shape() -> None:
    with pytest.raises(AssertionError, match="must not duplicate"):
        FusedMoEStaticQuantDesc(
            key=kFp8StaticTensorSym, alignment_shape=GroupShape.PER_TENSOR
        )


def test_schema_is_immutable() -> None:
    schema = FusedMoEQuantSchema(
        a1=FusedMoEStaticQuantDesc(),
        a2=FusedMoEStaticQuantDesc(),
        w1=FusedMoEStaticQuantDesc(),
        w2=FusedMoEStaticQuantDesc(),
    )

    with pytest.raises(AttributeError):
        schema.mx_alignment = 128  # type: ignore[misc]


def test_schema_reference_is_keyword_only() -> None:
    assert signature(FusedMoEQuantConfig).parameters["_schema"].kind == (
        Parameter.KEYWORD_ONLY
    )
