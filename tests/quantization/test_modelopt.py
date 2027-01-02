# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test ModelOpt quantization method setup and weight loading.

Run `pytest tests/quantization/test_modelopt.py`.
"""

import json
import os
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, NoReturn
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from tests.quantization.utils import (
    is_quant_method_supported,
    load_model_without_vllm_runner,
)
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.load import LoadConfig
from vllm.config.model import ModelConfig
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.forward_context import set_forward_context
from vllm.model_executor.kernels.linear import (
    FlashInferCuteDslNvFp4W4A16LinearKernel,
    HummingNvFp4LinearKernel,
    MarlinNvFp4LinearKernel,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.modelopt import (
    LINEAR_ALGOS,
    WEIGHT,
    KNvfp4Static,
    ModelOptFp8Config,
    ModelOptInt8Config,
    ModelOptKVCacheMethod,
    ModelOptLinearMethod,
    ModelOptMixedPrecisionConfig,
    ModelOptMxFp8Config,
    ModelOptNvFp4Config,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    cutlass_fp8_supported,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import get_quant_config
from vllm.platforms import current_platform


@pytest.fixture(scope="function", autouse=True)
def enable_pickle(monkeypatch):
    """`LLM.apply_model` requires pickling a function."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


def _skip(msg: str) -> NoReturn:
    pytest.skip(msg)
    raise RuntimeError(msg)


def _snapshot_download_or_skip(model_id: str) -> str:
    try:
        from vllm.transformers_utils.repo_utils import hf_api
    except Exception as e:  # pragma: no cover
        _skip(f"huggingface_hub is required to download {model_id}: {e}")

    try:
        return hf_api().snapshot_download(
            repo_id=model_id,
            repo_type="model",
            # These checkpoints are already small; download full repo for simplicity.
            allow_patterns=["*"],
        )
    except Exception as e:
        _skip(f"Failed to download {model_id} from the HF Hub: {e}")


def _mock_lm_head() -> Mock:
    lm_head = Mock(spec=ParallelLMHead)
    lm_head.__class__ = ParallelLMHead
    return lm_head


def _mixed_precision_config(quantized_layers: dict) -> ModelOptMixedPrecisionConfig:
    return ModelOptMixedPrecisionConfig(
        kv_cache_quant_method=None,
        exclude_modules=[],
        quantized_layers=quantized_layers,
        fp8_config=ModelOptFp8Config(
            quant_method="FP8",
            is_checkpoint_fp8_serialized=True,
            kv_cache_quant_method=None,
            exclude_modules=[],
        ),
        nvfp4_config=ModelOptNvFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=None,
            exclude_modules=[],
        ),
        w4a16_nvfp4_config=ModelOptNvFp4Config(
            quant_method="W4A16_NVFP4",
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=None,
            exclude_modules=[],
        ),
        mxfp8_config=ModelOptMxFp8Config(
            is_checkpoint_mxfp8_serialized=True,
            kv_cache_quant_algo=None,
            exclude_modules=[],
        ),
    )


@pytest.mark.parametrize("moe_activation", [None, "nvfp4_per_token"])
def test_modelopt_nvfp4_quantizes_parallel_lm_head(moe_activation):
    config = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
        quantization_args=QuantizationConfigArgs(moe={"activation": moe_activation}),
    )

    method = config.get_quant_method(_mock_lm_head(), prefix="lm_head")

    assert isinstance(method, ModelOptLinearMethod)
    assert method.spec.weight is kNvfp4Static
    assert method.spec.activation is kNvfp4Dynamic


@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_modelopt_mxfp8_preserves_per_row_checkpoint_scales(monkeypatch):
    """Standard MXFP8 checkpoints already have one scale row per weight row."""
    from vllm.model_executor.layers.linear import ReplicatedLinear

    kernel = Mock()
    kernel.input_quant_key.return_value = None
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.modelopt.init_mxfp8_linear_kernel",
        lambda **kwargs: kernel,
    )
    config = ModelOptMxFp8Config.from_config({"quant_method": "mxfp8"})
    linear = ReplicatedLinear(64, 64, bias=False, quant_config=config)
    scales = torch.arange(128, dtype=torch.uint8).reshape(64, 2)
    linear.weight_scale.weight_loader(linear.weight_scale, scales)
    assert torch.equal(linear.weight_scale, scales)


_M31_QUANT_CONFIG = {
    "quant_method": "mxfp8",
    "ignored_layers": ["lm_head", "model.layers.3.block_sparse_moe.gate"],
    "group_size": 16,
    "moe_quant_algo": "NVFP4",
    "moe_quant_format": "nvfp4-pack-quantized",
}


def test_modelopt_mxfp8_routes_nvfp4_experts_to_compressed_tensors(monkeypatch):
    """MiniMax-M3.1 keeps MXFP8 linears but ships compressed-tensors NVFP4
    routed experts; loading them with the MXFP8 MoE method drops weights."""
    ct_method = Mock()
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.compressed_tensors."
        "compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4."
        "CompressedTensorsW4A4Nvfp4MoEMethod",
        ct_method,
    )
    config = ModelOptMxFp8Config.from_config(dict(_M31_QUANT_CONFIG))
    layer = Mock(spec=RoutedExperts)
    layer.moe_config = Mock()
    prefix = "model.layers.3.block_sparse_moe.experts"

    # MiniMax-M3.1 declares that it QAT'd the FC1 input per token, leaving a
    # neutral 1.0 input_global_scale. A model that declares nothing keeps the
    # checkpoint's per-tensor scale.
    for declared, expected in (
        (kNvfp4DynamicToken, kNvfp4DynamicToken),
        (None, kNvfp4Dynamic),
    ):
        ct_method.reset_mock()
        layer.moe_config.qat_activation_key = declared
        assert config.get_quant_method(layer, prefix) is ct_method.return_value
        ct_method.assert_called_once_with(
            layer.moe_config, layer_name=prefix, activation_key=expected
        )

    plain = ModelOptMxFp8Config.from_config({"quant_method": "mxfp8"})
    assert plain.moe_quant_algo is None


def test_per_token_nvfp4_moe_backends_match_the_experts_that_implement_it():
    """`make_nvfp4_moe_kernel` dispatches unquantized inputs for a per-token
    scheme and only forwards `per_token_activation` to this set, so it has to
    be exactly the experts that take that argument. `_supports_quant_scheme`
    cannot be used for the check: several NVFP4 backends match on the weight
    key alone and accept any activation key."""
    import inspect

    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
        PER_TOKEN_NVFP4_MOE_BACKENDS,
        NvFp4MoeBackend,
        backend_to_kernel_cls,
    )

    implementing = {
        backend
        for backend in NvFp4MoeBackend
        if backend != NvFp4MoeBackend.NONE  # placeholder, implements no experts
        for cls in backend_to_kernel_cls(backend)
        if "per_token_activation" in inspect.signature(cls.__init__).parameters
    }
    assert implementing == PER_TOKEN_NVFP4_MOE_BACKENDS


@pytest.mark.parametrize(
    "override",
    [{"moe_quant_algo": "MXFP4"}, {"moe_quant_format": "float-quantized"}],
)
def test_modelopt_mxfp8_rejects_unknown_expert_format(override):
    with pytest.raises(ValueError, match="MoE quantization"):
        ModelOptMxFp8Config.from_config({**_M31_QUANT_CONFIG, **override})


def test_modelopt_mxfp8_pre_processed_weights_follow_kernel(monkeypatch):
    """The weight cache daemon can only serve MXFP8 layers whose kernel needs
    no post-load state beyond the parameters it exports."""
    from vllm.config.quantization import QuantSpec
    from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearKernel

    method = ModelOptLinearMethod.__new__(ModelOptLinearMethod)
    method.spec = QuantSpec(weight=kMxfp8Static, activation=kMxfp8Dynamic)
    method.kernel = None
    assert not method.supports_pre_processed_weights

    method.kernel = Mock(spec=Mxfp8LinearKernel)
    method.kernel.supports_pre_processed_weights = False
    assert not method.supports_pre_processed_weights
    method.kernel.supports_pre_processed_weights = True
    assert method.supports_pre_processed_weights

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.modelopt.is_weights_pre_processed",
        lambda: True,
    )
    layer = torch.nn.Module()
    method.process_weights_after_loading(layer)
    method.kernel.process_weights_after_loading.assert_not_called()

    method.kernel.supports_pre_processed_weights = False
    with pytest.raises(RuntimeError, match="pre-processed"):
        method.process_weights_after_loading(layer)


def test_modelopt_fp8_updates_weight_dims_after_transpose():
    """The per-tensor FP8 scheme transposes the weight to [in, out] and records
    that layout in layer.processed_weight_dims, which Humming reads.
    """
    from vllm.config.quantization import QuantSpec
    from vllm.model_executor.layers.quantization.modelopt import (
        SCHEME_FOR,
        CkptCtx,
        FormatScheme,
    )

    layer = torch.nn.Module()
    layer.register_parameter(
        "weight", torch.nn.Parameter(torch.empty(3, 2), requires_grad=False)
    )
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(torch.ones(1), requires_grad=False)
    )
    layer.register_parameter(
        "input_scale", torch.nn.Parameter(torch.ones(1), requires_grad=False)
    )
    layer.logical_widths = [3]

    method = ModelOptLinearMethod.__new__(ModelOptLinearMethod)
    method.spec = QuantSpec(weight=kFp8StaticTensorSym, activation=kFp8StaticTensorSym)
    method.ctx = CkptCtx()
    method.fmt = FormatScheme()
    method.wkey = SCHEME_FOR[kFp8StaticTensorSym]
    method.akey = SCHEME_FOR[kFp8StaticTensorSym]
    method.kernel = Mock()
    method.process_weights_after_loading(layer)

    assert layer.weight.shape == (2, 3)
    assert layer.processed_weight_dims == (0, 1)
    method.kernel.process_weights_after_loading.assert_called_once_with(layer)


def test_modelopt_linear_algos_table_matches_resolve():
    """LINEAR_ALGOS is the single source of truth for supported linear algos.

    Every entry must be dispatchable by resolve(), and every config's
    validation list must be derived from it -- so adding a format is one row
    here plus one row in resolve(), with nothing else to keep in sync.
    """
    from vllm.model_executor.layers.quantization.modelopt import (
        QUANT_ALGOS,
        algos_owned_by,
        resolve,
    )

    class _Cfg:
        group_size = 16

        def layer_group_size(self, prefix):
            return self.group_size

    for algo in LINEAR_ALGOS:
        spec, _, _ = resolve(algo, _Cfg(), "layer")
        assert spec.weight is not None, algo

    assert list(QUANT_ALGOS) == [*LINEAR_ALGOS, "MIXED_PRECISION"]
    assert algos_owned_by("modelopt") == (
        "FP8",
        "FP8_PER_CHANNEL_PER_TOKEN",
        "FP8_PB_WO",
        "W8A16_FP8",
    )
    assert algos_owned_by("modelopt_fp4") == ("NVFP4", "W4A16_NVFP4")
    assert algos_owned_by("modelopt_mxfp8") == ("MXFP8",)
    assert algos_owned_by("modelopt_int8") == ("INT8_PB_WO",)


@pytest.mark.parametrize("algo", list(LINEAR_ALGOS))
def test_modelopt_mixed_precision_dispatches_every_linear_algo(algo):
    """Mixed precision must route every algo in LINEAR_ALGOS through the
    generic method. FP8_PER_CHANNEL_PER_TOKEN and FP8_PB_WO used to fall
    through to UnquantizedLinearMethod, which loses the checkpoint's scales.
    """
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization import modelopt as m

    config = m.ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "exclude_modules": [],
                "group_size": 16,
                "quantized_layers": {
                    "model.layers.0.mlp.down_proj": {"quant_algo": algo}
                    | ({"group_size": 32} if algo == "INT8_PB_WO" else {})
                },
            }
        }
    )
    method = config.get_quant_method(
        MagicMock(spec=LinearBase), "model.layers.0.mlp.down_proj"
    )

    assert isinstance(method, ModelOptLinearMethod), (algo, type(method).__name__)


@pytest.mark.skipif(
    current_platform.is_rocm() or not cutlass_fp8_supported(),
    reason="Requires CUDA with CUTLASS FP8 support",
)
def test_modelopt_fp8_pc_pt_scheme_and_preprocessed_weights(default_vllm_config):
    """FP8_PER_CHANNEL_PER_TOKEN uses kFp8StaticChannelSym end-to-end across
    resolve, SCHEME_FOR, pre-processed CUTLASS support, and weight-dims setup.
    """
    from vllm.config import KernelConfig
    from vllm.config.quantization import QuantSpec
    from vllm.model_executor.kernels.linear.fp8 import (
        CutlassFp8LinearKernel,
    )
    from vllm.model_executor.layers.quantization import modelopt as m
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8StaticTokenSym,
    )
    from vllm.model_executor.utils import weights_already_processed

    cfg = ModelOptFp8Config(
        quant_method="FP8_PER_CHANNEL_PER_TOKEN",
        is_checkpoint_fp8_serialized=True,
        kv_cache_quant_method=None,
        exclude_modules=[],
    )
    spec, ctx, fmt = m.resolve(
        "FP8_PER_CHANNEL_PER_TOKEN", cfg, "model.layers.0.mlp.down_proj"
    )
    assert spec == QuantSpec(
        weight=kFp8StaticChannelSym, activation=kFp8DynamicTokenSym
    )
    assert fmt is None
    assert m.KFp8StaticChannel.key == kFp8StaticChannelSym
    assert isinstance(m.SCHEME_FOR[kFp8StaticChannelSym], m.KFp8StaticChannel)
    assert kFp8StaticTokenSym not in m.SCHEME_FOR

    default_vllm_config.kernel_config = KernelConfig(linear_backend="cutlass")
    method = ModelOptLinearMethod(spec, ctx, fmt)
    layer = torch.nn.Module()
    method.kernel = m.select_linear_kernel(
        spec,
        layer,
        m.RuntimeDtypes(torch.bfloat16, torch.bfloat16),
        weight_shape=(64, 32),
        ctx=ctx,
    )

    assert isinstance(method.kernel, CutlassFp8LinearKernel)
    assert method.supports_pre_processed_weights is True
    with weights_already_processed():
        method.process_weights_after_loading(layer)
    assert layer.processed_weight_dims == (0, 1)


@pytest.mark.parametrize("algo", ["FP8_PB_WO", "FP8_BLOCK_SCALES"])
def test_modelopt_mixed_precision_dispatches_block_fp8_moe(algo):
    config = ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "mtp.layers.48.mlp.experts": {
                        "quant_algo": algo,
                        "group_size": 128,
                    }
                },
            }
        }
    )
    layer = MagicMock(spec=RoutedExperts)
    expected = object()

    with patch(
        "vllm.model_executor.layers.quantization.modelopt.Fp8MoEMethod",
        return_value=expected,
    ) as method_cls:
        method = config.get_quant_method(layer, "mtp.layers.48.mlp.experts")

    assert method is expected
    fp8_config, called_layer = method_cls.call_args.args
    assert called_layer is layer
    assert fp8_config.weight_block_size == [128, 128]
    assert fp8_config.activation_scheme == "dynamic"


@pytest.mark.parametrize(
    "projections",
    [
        {"down_proj": ("NVFP4", 16), "gate_proj": ("INT8_PB_WO", 16)},
        {"gate_proj": ("INT8_PB_WO", 16), "down_proj": ("INT8_PB_WO", 32)},
    ],
    ids=["other_algo", "other_group_size"],
)
def test_modelopt_int8_pb_wo_experts_share_algo_and_group_size(projections):
    """One WNA16 MoE kernel serves every expert and projection of a layer, so
    INT8_PB_WO experts beside another algo or group size must fail rather than
    load with the first entry's format, or report its keys."""
    from vllm.model_executor.layers.quantization.utils.config_utils import (
        get_checkpoint_quant_keys,
    )

    quantized_layers = {
        f"model.layers.0.mlp.experts.{expert}.{proj}": {
            "quant_algo": algo,
            "group_size": group_size,
        }
        for expert in range(2)
        for proj, (algo, group_size) in projections.items()
    }
    config = ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": quantized_layers,
            }
        }
    )
    with pytest.raises(ValueError, match="INT8_PB_WO"):
        config.get_quant_method(
            MagicMock(spec=RoutedExperts), "model.layers.0.mlp.experts"
        )
    with pytest.raises(ValueError, match="INT8_PB_WO"):
        get_checkpoint_quant_keys(config, "model.layers.0.mlp.experts", RoutedExperts)


@pytest.mark.parametrize("mixed", [False, True], ids=["whole_model", "per_layer"])
def test_modelopt_int8_pb_wo_requires_group_size(mixed):
    """An INT8_PB_WO layer without a group_size must fail rather than load
    with scales of a guessed shape."""
    from vllm.model_executor.layers.linear import LinearBase

    prefix = "model.layers.0.mlp.down_proj"
    layer = {"quant_algo": "INT8_PB_WO"}
    with pytest.raises(ValueError):
        if mixed:
            quantization = {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {prefix: layer},
            }
            config = ModelOptMixedPrecisionConfig.from_config(
                {"quantization": quantization}
            )
            config.get_quant_method(MagicMock(spec=LinearBase), prefix)
        else:
            ModelOptInt8Config.from_config({"quantization": layer})


_SKIP_INT8_UNSUPPORTED = pytest.mark.skipif(
    not is_quant_method_supported("modelopt_int8"),
    reason="modelopt_int8 quantization is not supported on this platform",
)


@pytest.mark.parametrize(
    ("config_file", "quant_config", "expected"),
    [
        pytest.param(
            "config.json",
            {"quant_method": "modelopt", "quant_algo": "INT8_PB_WO", "group_size": 32},
            ModelOptInt8Config,
            marks=_SKIP_INT8_UNSUPPORTED,
        ),
        pytest.param(
            "hf_quant_config.json",
            {
                "producer": {"name": "modelopt"},
                "quantization": {"quant_algo": "INT8_PB_WO", "group_size": 32},
            },
            ModelOptInt8Config,
            marks=_SKIP_INT8_UNSUPPORTED,
        ),
        (
            "config.json",
            {"quant_method": "modelopt", "quant_algo": "FP8"},
            ModelOptFp8Config,
        ),
    ],
    ids=["int8_config_json", "int8_hf_quant_config", "fp8_config_json"],
)
def test_modelopt_int8_pb_wo_routes_to_its_config(
    tmp_path, config_file, quant_config, expected
):
    """An INT8_PB_WO checkpoint declares quant_method "modelopt" (or only has a
    legacy hf_quant_config.json) and must land on ModelOptInt8Config, while FP8
    stays on ModelOptFp8Config."""
    from transformers import LlamaConfig

    hf_config = LlamaConfig(num_hidden_layers=1, **_TINY_MODEL_CONFIG)
    if config_file == "config.json":
        hf_config.quantization_config = quant_config
    hf_config.save_pretrained(tmp_path)
    if config_file == "hf_quant_config.json":
        (tmp_path / config_file).write_text(json.dumps(quant_config))

    model_config = ModelConfig(
        str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
    )
    config = get_quant_config(model_config, LoadConfig())
    assert isinstance(config, expected)
    assert model_config.quantization == config.get_name()


def test_modelopt_nvfp4_leaves_excluded_parallel_lm_head_unquantized():
    config = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=["lm_head"],
    )

    method = config.get_quant_method(_mock_lm_head(), prefix="lm_head")

    assert isinstance(method, UnquantizedLinearMethod)


def test_modelopt_nvfp4_reads_exclude_modules_from_config_json():
    config = ModelOptNvFp4Config.from_config(
        {
            "quant_algo": "NVFP4",
            "quant_method": "modelopt",
            "group_size": 16,
            "exclude_modules": ["lm_head"],
        }
    )

    method = config.get_quant_method(_mock_lm_head(), prefix="lm_head")

    assert isinstance(method, UnquantizedLinearMethod)


@pytest.mark.parametrize(
    ("kv_keys", "expected"),
    [
        ({"kv_cache_scheme": "NVFP4"}, "NVFP4"),
        (
            {"kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"}},
            "FP8",
        ),
        ({}, None),
    ],
)
def test_modelopt_mixed_precision_reads_kv_cache_scheme_from_config_json(
    kv_keys, expected
):
    """config.json's quantization_config is flat, without the "quantization"
    wrapper of hf_quant_config.json. A string kv cache algorithm there must
    reach Attention layers, or their k_scale / v_scale are never created and
    the checkpoint's scales are dropped."""
    layers = {"model.layers.0.mlp.down_proj": {"quant_algo": "NVFP4"}}
    flat = {
        "quant_algo": "MIXED_PRECISION",
        "quant_method": "modelopt",
        "group_size": 16,
        "quantized_layers": layers,
        **kv_keys,
    }
    config = ModelOptMixedPrecisionConfig.from_config(flat)
    assert isinstance(config, ModelOptMixedPrecisionConfig)
    assert config.kv_cache_quant_method == expected

    method = config.get_quant_method(
        MagicMock(spec=Attention), "model.layers.0.self_attn.attn"
    )
    assert isinstance(method, ModelOptKVCacheMethod) == (expected is not None)


def test_modelopt_mixed_precision_quantizes_parallel_lm_head():
    config = _mixed_precision_config(
        {"lm_head": {"quant_algo": "NVFP4", "group_size": 16}}
    )

    method = config.get_quant_method(_mock_lm_head(), prefix="lm_head")

    assert isinstance(method, ModelOptLinearMethod)
    assert method.spec.weight is kNvfp4Static
    assert method.spec.activation is kNvfp4Dynamic


def test_modelopt_mixed_precision_resolves_declared_packed_projection():
    config = _mixed_precision_config(
        {
            "model.layers.0.self_attn.q_proj": {"quant_algo": "MXFP8"},
            "model.layers.0.self_attn.k_proj": {"quant_algo": "MXFP8"},
            "model.layers.0.self_attn.v_proj": {"quant_algo": "MXFP8"},
        }
    )
    config.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    assert config._resolve_quant_algo("model.layers.0.self_attn.qkv_proj") == "MXFP8"


def test_modelopt_mixed_precision_does_not_quantize_unlisted_fused_sibling():
    config = _mixed_precision_config(
        {
            "model.layers.0.linear_attn.in_proj_qkv": {"quant_algo": "FP8"},
            "model.layers.0.linear_attn.in_proj_z": {"quant_algo": "FP8"},
            "model.layers.0.linear_attn.out_proj": {"quant_algo": "FP8"},
        }
    )
    config.packed_modules_mapping = {
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }

    assert (
        config._resolve_quant_algo("model.layers.0.linear_attn.in_proj_qkvz") == "FP8"
    )
    assert config._resolve_quant_algo("model.layers.0.linear_attn.in_proj_ba") is None


@pytest.mark.parametrize("text_root", ["model.language_model", "language_model.model"])
def test_modelopt_mixed_precision_resolves_text_draft_layer(text_root):
    """A multimodal checkpoint (nvidia/GLM-5.3-Flash-FP4-Local) lists its MTP
    layer with the language model's layers, as stored or after the target
    model's hf_to_vllm_mapper; the MTP draft builds it as `model.layers.45`."""
    mtp = f"{text_root}.layers.45"
    config = _mixed_precision_config(
        {
            f"{mtp}.mlp.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
            f"{mtp}.mlp.shared_experts.gate_proj": {"quant_algo": "MXFP8"},
            f"{mtp}.mlp.shared_experts.up_proj": {"quant_algo": "MXFP8"},
            f"{mtp}.self_attn.q_b_proj": {"quant_algo": "MXFP8"},
            f"{text_root}.layers.3.mlp.experts": {"quant_algo": "NVFP4"},
        }
    )
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}

    draft = "model.layers.45"
    assert config._resolve_quant_algo(f"{draft}.mlp.experts") == "W4A16_NVFP4"
    assert (
        config._resolve_quant_algo(f"{draft}.mlp.shared_experts.gate_up_proj")
        == "MXFP8"
    )
    assert config._resolve_quant_algo(f"{draft}.self_attn.q_b_proj") == "MXFP8"
    assert config._resolve_quant_algo(f"{draft}.self_attn.kv_b_proj") is None
    assert config._resolve_quant_algo("model.layers.4.mlp.experts") is None


@pytest.mark.parametrize("prefix", ["", "model"])
@pytest.mark.parametrize("start_layer_id", [0, 1])
def test_draft_quant_config_uses_runtime_module_names(prefix, start_layer_id):
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model
    from vllm.model_executor.models.utils import map_draft_quant_config

    config = _mixed_precision_config(
        {
            "encoder.fc": {"quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"},
            "markov_head.markov_w2": {"quant_algo": "FP8"},
            **{
                f"layers.{index}.self_attn.q_proj": {"quant_algo": "FP8"}
                for index in range(3)
            },
            "midlayer.mlp.gate_proj": {"quant_algo": "FP8"},
            "midlayer.mlp.up_proj": {"quant_algo": "FP8"},
        }
    )
    config.exclude_modules = [
        "layers.0.mlp_conv*",
        "*layers.2.self_attn.k_proj",
        "layers.88.already_global",
        "lilicorr.layers.0.mlp.0",
    ]
    native_layers = config.quantized_layers
    native_names = tuple(native_layers)

    map_draft_quant_config(
        config, DFlashQwen3Model.hf_to_vllm_mapper, prefix, start_layer_id, 3
    )

    assert tuple(native_layers) == native_names
    root = f"{prefix}." if prefix else ""
    assert config.quantized_layers == {
        f"{root}fc": {"quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"},
        f"{root}markov_head.markov_w2": {"quant_algo": "FP8"},
        **{
            f"{root}layers.{start_layer_id + index}.self_attn.q_proj": {
                "quant_algo": "FP8"
            }
            for index in range(3)
        },
        f"{root}layers.{start_layer_id}.mlp.gate_proj": {"quant_algo": "FP8"},
        f"{root}layers.{start_layer_id}.mlp.up_proj": {"quant_algo": "FP8"},
    }
    assert config.is_layer_excluded(f"{root}layers.{start_layer_id}.mlp_conv.weight")
    assert config.is_layer_excluded(
        f"{root}layers.{start_layer_id + 2}.self_attn.k_proj"
    )
    assert config.exclude_modules.count(f"{root}layers.88.already_global") == 1
    assert f"{root}lilicorr.layers.0.mlp.0" in config.exclude_modules
    if start_layer_id:
        nested_module = f"{root}lilicorr.layers.{start_layer_id}.mlp.0"
        assert nested_module not in config.exclude_modules


def test_draft_quant_config_preserves_quark_settings():
    from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model
    from vllm.model_executor.models.utils import map_draft_quant_config

    fp8 = {"dtype": "fp8_e4m3", "qscheme": "per_tensor", "is_dynamic": False}
    config = QuarkConfig(
        {
            "global_quant_config": {"weight": fp8, "input_tensors": fp8},
            "layer_type_quant_config": {},
            "exclude": ["layers.0.mlp_conv*"],
        }
    )
    original = deepcopy(config.quant_config)

    map_draft_quant_config(config, DFlashQwen3Model.hf_to_vllm_mapper, "model", 88, 3)

    assert config.quant_config == original


@pytest.mark.parametrize("prefix", ["", "model."])
@pytest.mark.parametrize(
    "source,target",
    [
        ("encoder.fc", "fc"),
        ("encoder.output_norm_enc", "hidden_norm"),
        ("midlayer", "layers.0"),
        ("encoder.fcx", "encoder.fcx"),
        ("encoder.output_norm_enc_extra", "encoder.output_norm_enc_extra"),
        ("midlayer_extra", "midlayer_extra"),
    ],
)
def test_draft_weight_aliases_match_module_boundaries(prefix, source, target):
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model

    mapper = DFlashQwen3Model.hf_to_vllm_mapper
    assert mapper.map_name(f"{prefix}{source}") == f"{prefix}{target}"
    assert mapper.map_name(f"{prefix}{source}.weight") == f"{prefix}{target}.weight"


def test_modelopt_mixed_precision_composes_gemma4_mappers():
    from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM
    from vllm.model_executor.models.gemma4_mm import (
        Gemma4ForConditionalGeneration,
    )

    config = _mixed_precision_config(
        {
            "model.language_model.layers.0.experts": {
                "quant_algo": "NVFP4",
                "group_size": 16,
            },
            "model.language_model.layers.1.experts.gate_up_proj": {
                "quant_algo": "NVFP4",
                "group_size": 16,
            },
        }
    )

    config.apply_vllm_mapper(
        Gemma4ForConditionalGeneration.hf_to_vllm_mapper.get_rename_mapper()
    )
    config.apply_vllm_mapper(Gemma4ForCausalLM.hf_to_vllm_mapper.get_rename_mapper())

    expected_prefix = "language_model.model.layers.0.experts"
    assert set(config.quantized_layers) == {
        expected_prefix,
        "language_model.model.layers.1.experts.gate_up_proj",
    }
    assert config._resolve_quant_algo(expected_prefix) == "NVFP4"


@pytest.mark.parametrize("host_prefix", ["", "language_model"])
def test_modelopt_mixed_precision_resolves_mistral_large_4_modules(host_prefix):
    """A Mistral-format checkpoint lists checkpoint modules; Mistral Large 4
    maps them to its modules, standalone or hosted by Pixtral."""
    from vllm.models.mistral.mistral_large4.nvidia.model import _map_quant_config_layers

    config = _mixed_precision_config(
        {
            "layers.0.feed_forward.w1": {"quant_algo": "FP8_PB_WO"},
            "layers.0.feed_forward.w2": {"quant_algo": "FP8_PB_WO"},
            "layers.0.feed_forward.w3": {"quant_algo": "FP8_PB_WO"},
            "layers.1.attention.wq": {"quant_algo": "FP8_PB_WO"},
            "layers.1.attention.indexer.wq_b": {"quant_algo": "FP8_PB_WO"},
            "layers.1.shared_experts.w1": {"quant_algo": "FP8_PB_WO"},
            "layers.1.shared_experts.w3": {"quant_algo": "FP8_PB_WO"},
            "layers.1.experts": {"quant_algo": "NVFP4", "group_size": 16},
        }
    )

    _map_quant_config_layers(config, host_prefix)

    model = f"{host_prefix}.model" if host_prefix else "model"
    assert {
        module: config._resolve_quant_algo(f"{model}.layers.{module}")
        for module in (
            "0.mlp.gate_up_proj",
            "0.mlp.down_proj",
            "1.self_attn.q_proj",
            "1.self_attn.indexer.wq_b",
            "1.mlp.shared_experts.gate_up_proj",
            "1.mlp.experts",
            "1.self_attn.kv_b_proj",
            "1.self_attn.indexer.wk_weights_proj",
        )
    } == {
        "0.mlp.gate_up_proj": "FP8_PB_WO",
        "0.mlp.down_proj": "FP8_PB_WO",
        "1.self_attn.q_proj": "FP8_PB_WO",
        "1.self_attn.indexer.wq_b": "FP8_PB_WO",
        "1.mlp.shared_experts.gate_up_proj": "FP8_PB_WO",
        "1.mlp.experts": "NVFP4",
        "1.self_attn.kv_b_proj": None,
        "1.self_attn.indexer.wk_weights_proj": None,
    }


def test_modelopt_mixed_precision_infers_fused_gate_up_projection():
    from vllm.model_executor.layers.linear import LinearBase

    config = _mixed_precision_config(
        {
            "model.layers.0.mlp.gate_proj": {"quant_algo": "NVFP4"},
            "model.layers.0.mlp.up_proj": {"quant_algo": "NVFP4"},
        }
    )

    fake_layer = MagicMock(spec=LinearBase)
    method = config.get_quant_method(fake_layer, "model.layers.0.mlp.gate_up_proj")

    assert isinstance(method, ModelOptLinearMethod)
    assert method.spec.weight is kNvfp4Static
    assert method.spec.activation is kNvfp4Dynamic


@pytest.mark.parametrize(
    ("quantized_prefix", "missing_prefix"),
    [
        ("model.layers.0.mlp.gate_proj", "model.layers.0.mlp.down_proj"),
        ("model.layers.0.self_attn.o_proj", "model.layers.0.self_attn.qkv_proj"),
    ],
)
def test_modelopt_mixed_precision_does_not_infer_missing_sibling_linear(
    quantized_prefix, missing_prefix
):
    from vllm.model_executor.layers.linear import LinearBase

    config = _mixed_precision_config(
        {
            quantized_prefix: {"quant_algo": "NVFP4"},
        }
    )

    fake_layer = MagicMock(spec=LinearBase)
    method = config.get_quant_method(fake_layer, missing_prefix)

    assert isinstance(method, UnquantizedLinearMethod)


def test_vocab_parallel_embedding_weight_loader_accepts_scalar_scale():
    holder = Mock()
    scale = torch.nn.Parameter(torch.empty(1))
    loaded_scale = torch.tensor(2.0)

    VocabParallelEmbedding.weight_loader(holder, scale, loaded_scale)

    assert torch.equal(scale, loaded_scale.reshape(1))


@pytest.mark.skipif(
    not is_quant_method_supported("modelopt"),
    reason="ModelOpt FP8 is not supported on this GPU type.",
)
def test_modelopt_fp8_checkpoint_setup(default_vllm_config, vllm_runner):
    """Test ModelOpt FP8 checkpoint loading and structure validation."""
    # TODO: provide a small publicly available test checkpoint
    model_path = (
        "/home/scratch.omniml_data_1/zhiyu/ckpts/test_ckpts/"
        "TinyLlama-1.1B-Chat-v1.0-fp8-0710"
    )

    # Skip test if checkpoint doesn't exist
    if not os.path.exists(model_path):
        pytest.skip(
            f"Test checkpoint not found at {model_path}. "
            "This test requires a local ModelOpt FP8 checkpoint."
        )

    # Set model config as model_config.dtype is required in ModelOptLinearMethod.
    default_vllm_config.model_config = ModelConfig()
    with vllm_runner(model_path, quantization="modelopt", enforce_eager=True) as llm:

        def check_model(model):
            layer = model.model.layers[0]

            qkv_proj = layer.self_attn.qkv_proj
            o_proj = layer.self_attn.o_proj
            gate_up_proj = layer.mlp.gate_up_proj
            down_proj = layer.mlp.down_proj

            # Check that ModelOpt quantization method is properly applied
            assert isinstance(qkv_proj.quant_method, ModelOptLinearMethod)
            assert isinstance(o_proj.quant_method, ModelOptLinearMethod)
            assert isinstance(gate_up_proj.quant_method, ModelOptLinearMethod)
            assert isinstance(down_proj.quant_method, ModelOptLinearMethod)

            # Check weight dtype is FP8
            assert qkv_proj.weight.dtype == torch.float8_e4m3fn
            assert o_proj.weight.dtype == torch.float8_e4m3fn
            assert gate_up_proj.weight.dtype == torch.float8_e4m3fn
            assert down_proj.weight.dtype == torch.float8_e4m3fn

            # Check scales are present and have correct dtype
            assert hasattr(qkv_proj, "weight_scale")
            assert hasattr(qkv_proj, "input_scale")
            assert qkv_proj.weight_scale.dtype == torch.float32
            assert qkv_proj.input_scale.dtype == torch.float32

            assert hasattr(o_proj, "weight_scale")
            assert hasattr(o_proj, "input_scale")
            assert o_proj.weight_scale.dtype == torch.float32
            assert o_proj.input_scale.dtype == torch.float32

            assert hasattr(gate_up_proj, "weight_scale")
            assert hasattr(gate_up_proj, "input_scale")
            assert gate_up_proj.weight_scale.dtype == torch.float32
            assert gate_up_proj.input_scale.dtype == torch.float32

            assert hasattr(down_proj, "weight_scale")
            assert hasattr(down_proj, "input_scale")
            assert down_proj.weight_scale.dtype == torch.float32
            assert down_proj.input_scale.dtype == torch.float32

        llm.apply_model(check_model)

        # Run a simple generation test to ensure the model works
        output = llm.generate_greedy(["Hello my name is"], max_tokens=4)
        assert output
        print(f"ModelOpt FP8 output: {output}")


_TINY_MODEL_CONFIG = dict(
    vocab_size=128,
    hidden_size=128,
    intermediate_size=256,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=64,
    max_position_embeddings=64,
)


def _pack_fp8_weight(weights: dict[str, torch.Tensor], name: str, algorithm: str):
    value = weights[f"{name}.weight"].float()
    per_channel = algorithm == "FP8_PER_CHANNEL_PER_TOKEN"
    amax = value.abs().amax(dim=1) if per_channel else value.abs().max()
    scale = amax / torch.finfo(torch.float8_e4m3fn).max
    divisor = scale[:, None] if per_channel else scale
    weights[f"{name}.weight"] = (value / divisor).to(torch.float8_e4m3fn)
    weights[f"{name}.weight_scale"] = scale
    if not per_channel:
        weights[f"{name}.input_scale"] = torch.tensor(1.0 / 448)


def _pack_int8_pb_wo_weight(
    weights: dict[str, torch.Tensor],
    reference: dict[str, torch.Tensor],
    name: str,
    group_size: int,
    dtype: torch.dtype,
):
    """Store `name` as ModelOpt INT8_PB_WO in `weights` and the `dtype`
    weight the kernels dequantize it to in `reference`."""
    value = weights[f"{name}.weight"].float()
    groups = value.reshape(value.shape[0], -1, group_size)
    scale = groups.abs().amax(dim=-1) / 127
    q = (groups / scale[..., None]).round().clamp(-128, 127).to(torch.int8)
    weights[f"{name}.weight"] = q.reshape(value.shape)
    weights[f"{name}.weight_scale"] = scale
    reference[f"{name}.weight"] = (q.to(dtype) * scale.to(dtype)[..., None]).reshape(
        value.shape
    )


def _tiny_checkpoint(moe: bool) -> tuple[Any, dict[str, torch.Tensor]]:
    """A tiny random Llama, or Qwen3-MoE, config and its checkpoint weights."""
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
    )

    if moe:
        config = Qwen3MoeConfig(
            num_hidden_layers=1,
            moe_intermediate_size=64,
            num_experts=8,
            num_experts_per_tok=2,
            **_TINY_MODEL_CONFIG,
        )
        model = Qwen3MoeForCausalLM(config)
    else:
        config = LlamaConfig(num_hidden_layers=1, **_TINY_MODEL_CONFIG)
        model = LlamaForCausalLM(config)
    config.architectures = [type(model).__name__]
    weights = {}
    for name, value in model.to(torch.bfloat16).state_dict().items():
        # transformers fuses the experts; checkpoints store them per expert.
        experts = name.removesuffix("gate_up_proj").removesuffix("down_proj")
        if not experts.endswith(".experts."):
            weights[name] = value
        elif name.endswith("gate_up_proj"):
            for expert, (gate, up) in enumerate(zip(*value.chunk(2, dim=1))):
                weights[f"{experts}{expert}.gate_proj.weight"] = gate.clone()
                weights[f"{experts}{expert}.up_proj.weight"] = up.clone()
        else:
            for expert, down in enumerate(value):
                weights[f"{experts}{expert}.down_proj.weight"] = down.clone()
    # Uneven magnitudes per 16 input weights, as in trained experts, so a scale
    # applied to the wrong group or expert moves the logprobs.
    for name, value in weights.items():
        if ".experts." in name:
            groups = value.unflatten(-1, (-1, 16))
            spread = torch.empty(*groups.shape[:-1], 1).uniform_(-1.4, 1.4).exp()
            weights[name] = (groups * spread).flatten(-2).to(value.dtype)
    return config, weights


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="WNA16 kernels are CUDA and ROCm"
)
@pytest.mark.parametrize(
    ("quant_algo", "dtype", "moe"),
    [
        ("INT8_PB_WO", "float16", False),
        ("MIXED_PRECISION", "bfloat16", False),
        ("INT8_PB_WO", "bfloat16", True),
        ("MIXED_PRECISION", "bfloat16", True),
    ],
)
def test_modelopt_int8_pb_wo_checkpoint(tmp_path, vllm_runner, quant_algo, dtype, moe):
    """INT8_PB_WO layers (group 16 and 32, fused or not, dense or routed
    experts) next to FP8 and unquantized layers match the checkpoint holding
    their dequantized weights."""
    if moe and not current_platform.is_cuda():
        pytest.skip("INT8_PB_WO MoE experts run on NVIDIA GPUs only")
    from safetensors.torch import save_file

    from vllm import SamplingParams

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        config, weights = _tiny_checkpoint(moe)
        prompt = torch.randint(config.vocab_size, (48,)).tolist()
    attn, mlp = "model.layers.0.self_attn", "model.layers.0.mlp"
    experts = [name.removesuffix(".weight") for name in weights if ".experts." in name]
    if quant_algo == "INT8_PB_WO":
        group_sizes = dict.fromkeys(
            (
                name.removesuffix(".weight")
                for name in weights
                if name.endswith("_proj.weight")
            ),
            32,
        )
        quantization: dict[str, Any] = {"quant_algo": "INT8_PB_WO", "group_size": 32}
        reference_quantization: dict[str, Any] | None = None
    elif moe:
        # Group-16 experts beside group-32 q/k/v; the router stays unquantized.
        group_sizes = dict.fromkeys(experts, 16) | {
            f"{attn}.{proj}": 32 for proj in ("q_proj", "k_proj", "v_proj")
        }
    else:
        # q/k/v and lm_head stay unquantized.
        group_sizes = {
            f"{mlp}.gate_proj": 16,
            f"{mlp}.up_proj": 16,
            f"{mlp}.down_proj": 32,
        }
    if quant_algo == "MIXED_PRECISION":
        fp8_layers = {f"{attn}.o_proj": {"quant_algo": "FP8"}}
        _pack_fp8_weight(weights, f"{attn}.o_proj", "FP8")
        quantization = {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                **fp8_layers,
                **{
                    name: {"quant_algo": "INT8_PB_WO", "group_size": group_size}
                    for name, group_size in group_sizes.items()
                },
            },
        }
        reference_quantization = {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": fp8_layers,
        }
    reference = dict(weights)
    for name, group_size in group_sizes.items():
        _pack_int8_pb_wo_weight(
            weights, reference, name, group_size, getattr(torch, dtype)
        )

    params = SamplingParams(max_tokens=1, prompt_logprobs=0)
    logprobs = []
    for name, state_dict, quant in (
        ("int8", weights, quantization),
        ("reference", reference, reference_quantization),
    ):
        model_path = tmp_path / name
        config.__dict__.pop("quantization_config", None)
        if quant is not None:
            config.quantization_config = {
                "quant_method": "modelopt",
                "kv_cache_quant_algo": None,
                "exclude_modules": ["lm_head", "*.mlp.gate"],
                **quant,
            }
        config.save_pretrained(model_path)
        save_file(state_dict, model_path / "model.safetensors", {"format": "pt"})
        with vllm_runner(
            str(model_path),
            dtype=dtype,
            skip_tokenizer_init=True,
            enforce_eager=True,
            enable_flashinfer_autotune=False,
            max_model_len=64,
            max_num_seqs=1,
            kv_cache_memory_bytes=16 << 20,
        ) as llm:
            output = llm.llm.generate([{"prompt_token_ids": prompt}], params)[0]
        assert output.prompt_logprobs is not None
        logprobs.append(
            torch.tensor(
                [
                    position[token].logprob
                    for position, token in zip(output.prompt_logprobs[1:], prompt[1:])
                ]
            )
        )
    torch.testing.assert_close(logprobs[0], logprobs[1], rtol=0, atol=0.02)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not is_quant_method_supported("modelopt"),
    reason="The W8A16 FP8 kernels (Humming, FP8 Marlin) need an NVIDIA GPU",
)
@pytest.mark.parametrize("backend", [None, "marlin"], ids=["default", "marlin"])
def test_modelopt_w8a16_fp8_checkpoint(tmp_path, vllm_runner, backend):
    """W8A16_FP8 layers, run by the default kernel and by FP8 Marlin, match the
    checkpoint holding their dequantized weights."""
    from safetensors.torch import save_file

    from vllm import SamplingParams
    from vllm.utils.import_utils import has_humming

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        config, weights = _tiny_checkpoint(moe=False)
        prompt = torch.randint(config.vocab_size, (48,)).tolist()
    # Unequal magnitudes inside the fused qkv_proj and gate_up_proj, so a scale
    # applied to the wrong shard moves the logprobs.
    spread = {"k_proj": 4.0, "v_proj": 0.25, "gate_proj": 4.0, "up_proj": 0.25}
    reference = dict(weights)
    for key in [key for key in weights if key.endswith("_proj.weight")]:
        name = key.removesuffix(".weight")
        value = weights[key].float() * spread.get(name.rsplit(".", 1)[-1], 1.0)
        scale = value.abs().max() / torch.finfo(torch.float8_e4m3fn).max
        weights[key] = (value / scale).to(torch.float8_e4m3fn)
        weights[f"{name}.weight_scale"] = scale
        reference[key] = (weights[key].float() * scale).to(torch.bfloat16)

    def kernel_names(model):
        return {
            type(module.quant_method.kernel).__name__
            for module in model.modules()
            if isinstance(getattr(module, "quant_method", None), ModelOptLinearMethod)
        }

    kernel_config: dict[str, Any] = {"enable_jit_warmup": False}
    if backend is not None:
        kernel_config["linear_backend_per_quant"] = {"w8a16_fp8": backend}
    params = SamplingParams(max_tokens=1, prompt_logprobs=0)
    logprobs = []
    for name, state_dict in (("w8a16_fp8", weights), ("reference", reference)):
        model_path = tmp_path / name
        config.__dict__.pop("quantization_config", None)
        if state_dict is weights:
            config.quantization_config = {
                "quant_method": "modelopt",
                "quant_algo": "W8A16_FP8",
                "kv_cache_quant_algo": None,
                "exclude_modules": ["lm_head"],
            }
        config.save_pretrained(model_path)
        save_file(state_dict, model_path / "model.safetensors", {"format": "pt"})
        with vllm_runner(
            str(model_path),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            enforce_eager=True,
            enable_flashinfer_autotune=False,
            max_model_len=64,
            max_num_seqs=1,
            kv_cache_memory_bytes=16 << 20,
            kernel_config=kernel_config,
        ) as llm:
            if state_dict is weights:
                (kernels,) = llm.llm.apply_model(kernel_names)
                humming = backend is None and has_humming()
                expected = "Humming" if humming else "Marlin"
                assert kernels == {f"{expected}Fp8LinearKernel"}
            output = llm.llm.generate([{"prompt_token_ids": prompt}], params)[0]
        assert output.prompt_logprobs is not None
        logprobs.append(
            torch.tensor(
                [
                    position[token].logprob
                    for position, token in zip(output.prompt_logprobs[1:], prompt[1:])
                ]
            )
        )
    torch.testing.assert_close(logprobs[0], logprobs[1], rtol=0, atol=0.02)


def test_modelopt_nested_mixed_checkpoint(tmp_path, monkeypatch, vllm_runner):
    """Native and flattened ModelOpt metadata load the same FP8/BF16 weights."""
    from transformers import LlamaConfig, LlamaForCausalLM

    from vllm import SamplingParams

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    config = LlamaConfig(num_hidden_layers=1, **_TINY_MODEL_CONFIG)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = LlamaForCausalLM(config).to(torch.bfloat16)
    weights = model.state_dict()
    prefix = "model.layers.0.mlp.down_proj"
    _pack_fp8_weight(weights, prefix, "FP8")
    quantization: dict[str, Any] = {
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "quantized_layers": {prefix: {"quant_algo": "FP8"}},
        "exclude_modules": [],
    }
    metadata = {
        "nested": {
            "producer": {"name": "modelopt", "version": "0.49.0"},
            "quantization": quantization,
        },
        "flat": {"quant_method": "modelopt", **quantization},
    }

    def check_model(loaded):
        mlp = loaded.model.layers[0].mlp
        quantized = mlp.down_proj
        assert isinstance(quantized.quant_method, ModelOptLinearMethod)
        assert quantized.weight.dtype == current_platform.fp8_dtype()
        assert torch.isfinite(quantized.weight.float()).all()
        assert torch.isfinite(quantized.weight_scale).all()
        scale = (2 if current_platform.is_fp8_fnuz() else 1) / 448
        torch.testing.assert_close(
            quantized.input_scale,
            torch.full_like(quantized.input_scale, scale),
            rtol=0,
            atol=0,
        )
        assert isinstance(mlp.gate_up_proj.quant_method, UnquantizedLinearMethod)
        assert mlp.gate_up_proj.weight.dtype == torch.bfloat16

    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    outputs = []
    for name, quantization_config in metadata.items():
        model_path = tmp_path / name
        model.config.quantization_config = quantization_config
        model.save_pretrained(model_path, state_dict=dict(weights))
        (model_path / "hf_quant_config.json").write_text(
            json.dumps(quantization_config)
        )
        with vllm_runner(
            str(model_path),
            skip_tokenizer_init=True,
            enforce_eager=True,
            enable_flashinfer_autotune=False,
            max_model_len=32,
            max_num_seqs=1,
            kv_cache_memory_bytes=16 << 20,
        ) as llm:
            llm.apply_model(check_model)
            outputs.append(llm.generate([[1, 2, 3]], params)[0][0][0])
    assert len(outputs[0]) == 7
    assert outputs[1] == outputs[0]


def test_modelopt_mixed_dspark_checkpoint(tmp_path, monkeypatch, vllm_runner):
    """Native draft names select FP8 methods, including offset decoder layers."""
    from safetensors.torch import save_file
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3Model

    from tests.v1.e2e.spec_decode.utils import get_spec_decode_metric_value
    from vllm import SamplingParams

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    target, draft = tmp_path / "target", tmp_path / "draft"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        teacher = LlamaForCausalLM(
            LlamaConfig(num_hidden_layers=4, **_TINY_MODEL_CONFIG)
        )
        teacher.to(torch.bfloat16).save_pretrained(target)
        config = Qwen3Config(num_hidden_layers=1, **_TINY_MODEL_CONFIG)
        weights = dict(Qwen3Model(config).to(torch.bfloat16).state_dict())
        del weights["embed_tokens.weight"]
        for name, shape in (
            ("fc.weight", (128, 384)),
            ("markov_head.markov_w1.weight", (128, 128)),
            ("markov_head.markov_w2.weight", (128, 128)),
        ):
            weights[name] = torch.randn(shape, dtype=torch.bfloat16) * 0.01
        weights["hidden_norm.weight"] = torch.ones(128, dtype=torch.bfloat16)
    algorithms = {
        "fc": "FP8_PER_CHANNEL_PER_TOKEN",
        "markov_head.markov_w2": "FP8",
        "layers.0.mlp.down_proj": "FP8",
    }
    for name, algorithm in algorithms.items():
        _pack_fp8_weight(weights, name, algorithm)
    metadata = {
        "producer": {"name": "modelopt", "version": "0.49.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": {
                name: {"quant_algo": algorithm}
                for name, algorithm in algorithms.items()
            },
            "exclude_modules": [],
        },
    }
    config.update(
        dict(
            architectures=["Qwen3DSparkModel"],
            block_size=16,
            target_layer_ids=[0, 1, 2],
            markov_rank=128,
            sample_from_anchor=True,
            dflash_config={
                "target_layer_ids": [0, 1, 2],
                "mask_token_id": 127,
                "causal": False,
            },
            quantization_config=metadata,
        )
    )
    config.save_pretrained(draft)
    save_file(weights, str(draft / "model.safetensors"))
    (draft / "hf_quant_config.json").write_text(json.dumps(metadata))

    def check_draft(worker):
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8DynamicTokenSym,
            kFp8StaticChannelSym,
        )

        model = worker.get_draft_model().model
        for layer, weight_key, activation_key in (
            (model.fc, kFp8StaticChannelSym, kFp8DynamicTokenSym),
            (model.markov_head.markov_w2, kFp8StaticTensorSym, kFp8StaticTensorSym),
            (model.layers[0].mlp.down_proj, kFp8StaticTensorSym, kFp8StaticTensorSym),
        ):
            assert isinstance(layer.quant_method, ModelOptLinearMethod)
            assert layer.quant_method.spec.weight == weight_key
            assert layer.quant_method.spec.activation == activation_key
            assert layer.weight.dtype == current_platform.fp8_dtype()
            assert torch.isfinite(layer.weight.float()).all()
            assert torch.isfinite(layer.weight_scale).all()
            assert layer.weight_scale.numel() == (128 if layer is model.fc else 1)
            if activation_key == kFp8StaticTensorSym:
                scale = (2 if current_platform.is_fp8_fnuz() else 1) / 448
                torch.testing.assert_close(
                    layer.input_scale,
                    torch.full_like(layer.input_scale, scale),
                    rtol=0,
                    atol=0,
                )
        assert model.markov_head.markov_w1.weight.dtype == torch.bfloat16
        assert isinstance(
            model.layers[0].self_attn.qkv_proj.quant_method, UnquantizedLinearMethod
        )

    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
    outputs = []
    for speculation in (
        None,
        dict(method="dspark", model=str(draft), num_speculative_tokens=2),
    ):
        with vllm_runner(
            str(target),
            speculative_config=speculation,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            enforce_eager=True,
            enable_flashinfer_autotune=False,
            disable_log_stats=False,
            max_model_len=32,
            max_num_seqs=1,
            kv_cache_memory_bytes=16 << 20,
        ) as llm:
            if speculation:
                llm.collective_rpc(check_draft)
            outputs.append(llm.generate([[1, 5, 7, 9]], params)[0][0][0])
            if speculation:
                after = get_spec_decode_metric_value(
                    llm.llm.get_metrics(), "vllm:spec_decode_num_draft_tokens"
                )
                assert after > 0
    assert len(outputs[0]) == 12
    assert outputs[1] == outputs[0]


@pytest.mark.skipif(
    not is_quant_method_supported("modelopt"),
    reason="ModelOpt FP8 is not supported on this GPU type.",
)
def test_modelopt_fp8_pc_pt_checkpoint_setup(monkeypatch, dist_init, workspace_init):
    """Test ModelOpt FP8_PER_CHANNEL_PER_TOKEN checkpoint setup."""
    model_id = "vllm/qwen2.5-0.5b-modelopt-fp8-pc-pt"
    model_path = _snapshot_download_or_skip(model_id)

    model, vllm_config = load_model_without_vllm_runner(
        model_path,
        quantization="modelopt",
    )
    layer = model.model.layers[0]

    qkv_proj = layer.self_attn.qkv_proj
    o_proj = layer.self_attn.o_proj
    gate_up_proj = layer.mlp.gate_up_proj
    down_proj = layer.mlp.down_proj

    assert isinstance(qkv_proj.quant_method, ModelOptLinearMethod)
    assert isinstance(o_proj.quant_method, ModelOptLinearMethod)
    assert isinstance(gate_up_proj.quant_method, ModelOptLinearMethod)
    assert isinstance(down_proj.quant_method, ModelOptLinearMethod)

    fp8_dtype = current_platform.fp8_dtype()
    assert qkv_proj.weight.dtype == fp8_dtype
    assert o_proj.weight.dtype == fp8_dtype
    assert gate_up_proj.weight.dtype == fp8_dtype
    assert down_proj.weight.dtype == fp8_dtype

    # Per-channel scales; activations are dynamically scaled per token.
    for projection in (qkv_proj, o_proj, gate_up_proj, down_proj):
        assert projection.quant_method.spec.weight == kFp8StaticChannelSym
        assert hasattr(projection, "weight_scale")
        assert projection.weight_scale.dtype == torch.float32
        assert projection.weight_scale.numel() == projection.output_size_per_partition
        assert not hasattr(projection, "input_scale")

    monkeypatch.setattr(Attention, "forward", lambda _, q, k, v: q.contiguous())
    input_ids = torch.tensor([1, 2, 3, 4], device=current_platform.device_type)
    positions = torch.arange(input_ids.numel(), device=current_platform.device_type)
    with (
        set_current_vllm_config(vllm_config),
        set_forward_context(None, vllm_config, num_tokens=input_ids.numel()),
    ):
        hidden_states = model(input_ids, positions, None)
        logits = model.compute_logits(hidden_states)
    assert torch.isfinite(logits).all()


@pytest.mark.skipif(
    not is_quant_method_supported("modelopt"),
    reason="ModelOpt FP8 is not supported on this GPU type.",
)
def test_modelopt_fp8_pb_wo_checkpoint_setup(monkeypatch, dist_init, workspace_init):
    """Test ModelOpt FP8_PB_WO checkpoint setup."""
    model_id = "vllm/qwen2.5-0.5b-modelopt-fp8-pb-wo"
    model_path = _snapshot_download_or_skip(model_id)

    model, vllm_config = load_model_without_vllm_runner(
        model_path,
        quantization="modelopt",
    )
    layer = model.model.layers[0]

    qkv_proj = layer.self_attn.qkv_proj
    o_proj = layer.self_attn.o_proj
    gate_up_proj = layer.mlp.gate_up_proj
    down_proj = layer.mlp.down_proj

    assert isinstance(qkv_proj.quant_method, ModelOptLinearMethod)
    assert isinstance(o_proj.quant_method, ModelOptLinearMethod)
    assert isinstance(gate_up_proj.quant_method, ModelOptLinearMethod)
    assert isinstance(down_proj.quant_method, ModelOptLinearMethod)

    fp8_dtype = current_platform.fp8_dtype()
    assert qkv_proj.weight.dtype == fp8_dtype
    assert o_proj.weight.dtype == fp8_dtype
    assert gate_up_proj.weight.dtype == fp8_dtype
    assert down_proj.weight.dtype == fp8_dtype

    # Block scales are materialized as a 2D [out_blk, in_blk] tensor.
    for projection in (qkv_proj, o_proj, gate_up_proj, down_proj):
        assert hasattr(projection, "weight_scale")
        assert projection.weight_scale.dtype == torch.float32
        assert projection.weight_scale.dim() == 2

    monkeypatch.setattr(Attention, "forward", lambda _, q, k, v: q.contiguous())
    input_ids = torch.tensor([1, 2, 3, 4], device=current_platform.device_type)
    positions = torch.arange(input_ids.numel(), device=current_platform.device_type)
    with (
        set_current_vllm_config(vllm_config),
        set_forward_context(None, vllm_config, num_tokens=input_ids.numel()),
    ):
        hidden_states = model(input_ids, positions, None)
        logits = model.compute_logits(hidden_states)
    assert torch.isfinite(logits).all()


def test_modelopt_nvfp4_config_dispatches_w4a4_method():
    """`quant_method="NVFP4"` (W4A4) resolves to a
    `(kNvfp4Static, kNvfp4Dynamic)` QuantSpec under the generic
    `ModelOptLinearMethod`."""
    from vllm.model_executor.layers.linear import LinearBase

    config = ModelOptNvFp4Config(
        quant_method="NVFP4",
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
    )
    assert config.quant_method == "NVFP4"

    method = config.get_quant_method(
        MagicMock(spec=LinearBase), "model.layers.0.fake_proj"
    )
    assert isinstance(method, ModelOptLinearMethod)
    assert method.spec.weight is kNvfp4Static
    assert method.spec.activation is kNvfp4Dynamic


def test_modelopt_nvfp4_config_dispatches_w4a16_method():
    """`quant_method="W4A16_NVFP4"` resolves to a weight-only QuantSpec
    (`activation=None`) — distinct from the W4A4 sibling.

    A regression here would mean a W4A16 NVFP4 checkpoint silently loaded
    with a dynamic fp4 activation key, registering an `input_scale` and
    routing to the cutlass W4A4 NVFP4 GEMM instead of FP4 Marlin.
    """
    from vllm.model_executor.layers.linear import LinearBase

    config = ModelOptNvFp4Config(
        quant_method="W4A16_NVFP4",
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
    )
    assert config.quant_method == "W4A16_NVFP4"

    method = config.get_quant_method(
        MagicMock(spec=LinearBase), "model.layers.0.fake_proj"
    )
    assert isinstance(method, ModelOptLinearMethod)
    assert method.spec.weight is kNvfp4Static
    assert method.spec.activation is None


def test_modelopt_linear_method_builder_registry_override(monkeypatch):
    """The bespoke-method escape hatch: a format registered in
    `LINEAR_METHOD_BUILDERS` routes that algo to its own method instead of the
    generic `ModelOptLinearMethod`. This is how a format that cannot be a
    `(weight, activation)` key pair plugs into dispatch."""
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization import modelopt as m

    sentinel = object()
    monkeypatch.setitem(m.LINEAR_METHOD_BUILDERS, "NVFP4", lambda cfg, prefix: sentinel)

    config = ModelOptNvFp4Config(
        quant_method="NVFP4",
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
    )
    method = config.get_quant_method(
        MagicMock(spec=LinearBase), "model.layers.0.fake_proj"
    )
    assert method is sentinel  # bespoke builder wins over the generic path


@pytest.mark.parametrize(
    ("linear_backend", "kernel_cls"),
    [
        ("auto", None),
        ("marlin", MarlinNvFp4LinearKernel),
        ("humming", HummingNvFp4LinearKernel),
        ("flashinfer_cutedsl", FlashInferCuteDslNvFp4W4A16LinearKernel),
    ],
)
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
def test_modelopt_w4a16_respects_linear_backend(linear_backend, kernel_cls):
    """W4A16 (`activation=None`) kernel selection honors `--linear-backend`:
    `use_a16=True` follows platform priorities, but an explicit backend wins. The
    generic method routes this through `select_linear_kernel`."""
    from vllm.config.quantization import QuantSpec
    from vllm.model_executor.layers.quantization.modelopt import (
        RuntimeDtypes,
        select_linear_kernel,
    )

    if linear_backend == "auto":
        capability = current_platform.get_device_capability()
        assert capability is not None
        cc = capability.to_int()
        if (
            cc in (100, 103)
            and FlashInferCuteDslNvFp4W4A16LinearKernel.is_supported()[0]
        ):
            kernel_cls = FlashInferCuteDslNvFp4W4A16LinearKernel
        elif cc == 90 and HummingNvFp4LinearKernel.is_supported()[0]:
            kernel_cls = HummingNvFp4LinearKernel
        else:
            kernel_cls = MarlinNvFp4LinearKernel
    else:
        is_supported, reason = kernel_cls.is_supported()
        if not is_supported:
            pytest.skip(reason)

    vllm_config = VllmConfig()
    vllm_config.kernel_config.linear_backend = linear_backend
    spec = QuantSpec(weight=kNvfp4Static, activation=None)
    rt = RuntimeDtypes(torch.bfloat16, torch.bfloat16)
    with set_current_vllm_config(vllm_config):
        kernel = select_linear_kernel(spec, MagicMock(), rt)
    assert isinstance(kernel, kernel_cls)


@pytest.mark.parametrize(
    "quant_method, expected_use_a16, act_key_is_none",
    [
        ("NVFP4", False, False),  # W4A4 default
        ("W4A16_NVFP4", True, True),  # native W4A16 ckpt
    ],
)
def test_modelopt_nvfp4_moe_dispatches_to_marlin_when_w4a16(
    quant_method, expected_use_a16, act_key_is_none
):
    """`ModelOptNvFp4FusedMoE`: when the ckpt's `quant_method` is
    `W4A16_NVFP4`, the MoE class must pass `activation_key=None` to
    `select_nvfp4_moe_backend`. That filters out every W4A4 backend
    (their `_supports_quant_scheme` requires
    `(kNvfp4Static, kNvfp4Dynamic)` exactly); Marlin survives because
    it only checks `weight_key`. A regression here would mean a W4A16
    ckpt silently went to the cutlass W4A4 path.
    """
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4Config,
        ModelOptNvFp4FusedMoE,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
        kNvfp4Static,
    )

    config = ModelOptNvFp4Config(
        quant_method=quant_method,
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
        group_size=16,
    )

    mock_select = MagicMock(return_value=(MagicMock(), MagicMock()))
    with (
        patch(
            "vllm.model_executor.layers.quantization.modelopt.select_nvfp4_moe_backend",
            mock_select,
        ),
        patch(
            "vllm.model_executor.layers.quantization.modelopt."
            "is_global_sf_supported_for_nvfp4_backend",
            return_value=False,
        ),
    ):
        moe = ModelOptNvFp4FusedMoE(config, MagicMock())

    assert moe.use_a16 is expected_use_a16
    _, kwargs = mock_select.call_args
    assert kwargs["weight_key"] is kNvfp4Static
    if act_key_is_none:
        assert kwargs["activation_key"] is None
    else:
        assert kwargs["activation_key"] is kNvfp4Dynamic


@pytest.mark.parametrize("quantization", ["modelopt_fp4", "modelopt_mixed"])
@pytest.mark.parametrize("per_token", [False, True])
def test_modelopt_nvfp4_moe_activation_override(quantization, per_token):
    """Runtime overrides reach NVFP4 configs without changing HF metadata."""
    hf_config = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION"
        if quantization == "modelopt_mixed"
        else "NVFP4",
        "quantized_layers": {"experts": {"quant_algo": "NVFP4"}},
    }
    args = (
        QuantizationConfigArgs(moe={"activation": "nvfp4_per_token"})
        if per_token
        else None
    )
    config = get_quant_config(
        Mock(
            quantization=quantization,
            quantization_config=args,
            hf_config=Mock(quantization_config=hf_config),
        ),
        LoadConfig(),
    )
    if isinstance(config, ModelOptMixedPrecisionConfig):
        config = config.nvfp4_config
    assert isinstance(config, ModelOptNvFp4Config)
    assert config.moe_activation_override == (kNvfp4DynamicToken if per_token else None)
    assert "_online_quantization_args" not in hf_config


@pytest.mark.parametrize(
    "quant_method,activation,backend,error",
    [
        ("NVFP4", kNvfp4DynamicToken, "FLASHINFER_TRTLLM", None),
        ("W4A16_NVFP4", kNvfp4DynamicToken, "FLASHINFER_TRTLLM", "W4A4 checkpoint"),
        (
            "NVFP4",
            kMxfp8Dynamic,
            "FLASHINFER_TRTLLM",
            "Unsupported.*activation override",
        ),
        (
            "NVFP4",
            kNvfp4DynamicToken,
            "MARLIN",
            "moe_backend='marlin' does not support per-token NVFP4",
        ),
    ],
)
def test_modelopt_nvfp4_moe_validates_activation_override(
    quant_method, activation, backend, error
):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE

    config = ModelOptNvFp4Config(
        quant_method=quant_method,
        quantization_args=QuantizationConfigArgs(moe={"activation": activation}),
    )
    if backend == "MARLIN":
        assert error is not None
        # The selector, not the ModelOpt constructor, rejects this backend.
        moe = FusedMoEConfig(
            num_experts=4,
            experts_per_token=2,
            hidden_dim=256,
            intermediate_size=256,
            num_local_experts=4,
            num_logical_experts=4,
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            activation=MoEActivation.SILU,
            in_dtype=torch.bfloat16,
            device="cuda",
            routing_method=RoutingMethodType.TopK,
            moe_backend="marlin",
        )
        with (
            set_current_vllm_config(VllmConfig()),
            pytest.raises(ValueError, match=error),
        ):
            ModelOptNvFp4FusedMoE(config, moe)
    elif error is not None:
        # These activation overrides are rejected before backend selection.
        with pytest.raises(ValueError, match=error):
            ModelOptNvFp4FusedMoE(config, Mock())
    else:
        # Verify the activation key is forwarded without requiring TRTLLM support.
        with patch(
            "vllm.model_executor.layers.quantization.modelopt.select_nvfp4_moe_backend",
            return_value=(NvFp4MoeBackend[backend], Mock()),
        ) as select_backend:
            method = ModelOptNvFp4FusedMoE(config, Mock())
            assert method.per_token_activation
            assert select_backend.call_args.kwargs["activation_key"] == activation


@pytest.mark.parametrize(
    "ckpt_key,moe_spec,target_spec,is_requant_source,expected,error",
    [
        # Unset override preserves checkpoint scheme.
        (kNvfp4Dynamic, None, None, False, kNvfp4Dynamic, None),
        (kNvfp4Dynamic, QuantSpec(), None, False, kNvfp4Dynamic, None),
        # Explicit null selects W4A16 on both W4A4 and W4A16 checkpoints.
        (kNvfp4Dynamic, QuantSpec(activation=None), None, False, None, None),
        (None, QuantSpec(activation=None), None, False, None, None),
        # Non-null overrides validate checkpoint scheme and allowed keys.
        (
            kNvfp4Dynamic,
            QuantSpec(activation=kNvfp4DynamicToken),
            None,
            False,
            kNvfp4DynamicToken,
            None,
        ),
        (None, QuantSpec(activation=kNvfp4DynamicToken), None, False, None, "W4A4"),
        (
            kNvfp4Dynamic,
            QuantSpec(activation=kMxfp8Dynamic),
            None,
            False,
            None,
            "Unsupported.*activation override",
        ),
        # Requantization sources and weight-bearing target specs are ignored.
        (
            kNvfp4Dynamic,
            QuantSpec(weight="mxfp4", activation="mxfp8"),
            None,
            False,
            kNvfp4Dynamic,
            None,
        ),
        (
            kNvfp4Dynamic,
            QuantSpec(activation=kMxfp8Dynamic),
            None,
            True,
            kNvfp4Dynamic,
            None,
        ),
        # Per-layer `targets` override takes precedence over global moe_spec.
        (
            kNvfp4Dynamic,
            QuantSpec(activation=kNvfp4DynamicToken),
            QuantSpec(activation=None),
            False,
            None,
            None,
        ),
        (
            kNvfp4Dynamic,
            None,
            QuantSpec(activation=kNvfp4DynamicToken),
            False,
            kNvfp4DynamicToken,
            None,
        ),
        (
            kNvfp4Dynamic,
            None,
            QuantSpec(activation=kMxfp8Dynamic),
            False,
            None,
            "Unsupported.*activation override",
        ),
        (
            kNvfp4Dynamic,
            QuantSpec(activation=None),
            QuantSpec(),
            False,
            kNvfp4Dynamic,
            None,
        ),
    ],
)
def test_resolve_nvfp4_moe_activation_key(
    ckpt_key, moe_spec, target_spec, is_requant_source, expected, error
):
    from contextlib import nullcontext

    from vllm.config.quantization import layer_target_spec_scope
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
        resolve_nvfp4_moe_activation_key,
    )
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    with (
        layer_target_spec_scope(target_spec),
        skip_checkpoint_backend_selection() if is_requant_source else nullcontext(),
    ):
        if error is not None:
            with pytest.raises(ValueError, match=error):
                resolve_nvfp4_moe_activation_key(ckpt_key, moe_spec)
        else:
            assert resolve_nvfp4_moe_activation_key(ckpt_key, moe_spec) == expected


@pytest.mark.parametrize("use_target_scope", [False, True])
def test_modelopt_nvfp4_moe_explicit_null_activation_override(use_target_scope):
    from vllm.config.quantization import layer_target_spec_scope
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE

    null_spec = QuantSpec(activation=None)
    config = ModelOptNvFp4Config(
        quant_method="NVFP4",
        is_checkpoint_nvfp4_serialized=True,
        quantization_args=None
        if use_target_scope
        else QuantizationConfigArgs(moe=null_spec),
    )
    mock_select = MagicMock(return_value=(MagicMock(), MagicMock()))
    with (
        layer_target_spec_scope(null_spec if use_target_scope else None),
        patch(
            "vllm.model_executor.layers.quantization.modelopt.select_nvfp4_moe_backend",
            mock_select,
        ),
        patch(
            "vllm.model_executor.layers.quantization.modelopt."
            "is_global_sf_supported_for_nvfp4_backend",
            return_value=False,
        ),
    ):
        method = ModelOptNvFp4FusedMoE(config, MagicMock())
    assert method.use_a16 is True
    assert mock_select.call_args.kwargs["activation_key"] is None


@pytest.mark.parametrize(
    "online_moe_spec,target_spec,in_requant_scope,expected_a16,expected_key",
    [
        # Explicit null selects W4A16 on a CT NVFP4 W4A4 checkpoint.
        (QuantSpec(activation=None), None, False, True, None),
        # Requantizing CT NVFP4 -> MXFP4/MXFP8 must not reject source NVFP4 method.
        (
            QuantSpec(weight="mxfp4", activation="mxfp8"),
            None,
            True,
            False,
            kNvfp4Dynamic,
        ),
        (
            QuantSpec(weight="mxfp4", activation="mxfp8"),
            None,
            False,
            False,
            kNvfp4Dynamic,
        ),
        # Per-layer targets override global moe spec.
        (
            QuantSpec(activation=kNvfp4DynamicToken),
            QuantSpec(activation=None),
            False,
            True,
            None,
        ),
        (
            None,
            QuantSpec(activation=kNvfp4DynamicToken),
            False,
            False,
            kNvfp4DynamicToken,
        ),
        (None, QuantSpec(), False, False, kNvfp4Dynamic),
    ],
)
def test_ct_nvfp4_moe_activation_override_and_requantization(
    online_moe_spec, target_spec, in_requant_scope, expected_a16, expected_key
):
    from contextlib import nullcontext

    from vllm.config.quantization import layer_target_spec_scope
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe import (  # noqa: E501
        CompressedTensorsMoEMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
        CompressedTensorsW4A4Nvfp4MoEMethod,
    )
    from vllm.model_executor.layers.quantization.online.requantization import (
        skip_checkpoint_backend_selection,
    )

    quant_config = SimpleNamespace(
        _add_fused_moe_to_target_scheme_map=lambda: None,
        get_scheme_dict=lambda _layer, _name: {
            "weights": "nvfp4",
            "input_activations": "nvfp4",
        },
        _is_mxfp4_w4a8_fp8=lambda *_: False,
        _is_mxfp4=lambda *_: False,
        _is_mxfp6=lambda *_: False,
        _is_mxfp8=lambda *_: False,
        _is_wNa16_group_channel=lambda *_: False,
        _is_nvfp4_format=lambda scheme: scheme == "nvfp4",
        online_quantization_config=(
            SimpleNamespace(args=QuantizationConfigArgs(moe=online_moe_spec))
            if online_moe_spec is not None
            else None
        ),
    )
    layer = SimpleNamespace(
        ckpt_gate_proj_name="gate_proj",
        ckpt_up_proj_name="up_proj",
        ckpt_down_proj_name="down_proj",
        moe_config=Mock(),
    )
    mock_select = MagicMock(return_value=(MagicMock(), MagicMock()))
    with (
        layer_target_spec_scope(target_spec),
        skip_checkpoint_backend_selection() if in_requant_scope else nullcontext(),
        patch(
            "vllm.model_executor.layers.quantization.compressed_tensors."
            "compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4."
            "select_nvfp4_moe_backend",
            mock_select,
        ),
        patch(
            "vllm.model_executor.layers.quantization.compressed_tensors."
            "compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4."
            "is_global_sf_supported_for_nvfp4_backend",
            return_value=False,
        ),
    ):
        method = CompressedTensorsMoEMethod.get_moe_method(
            quant_config, layer, "layers.0.mlp.experts"
        )
    assert isinstance(method, CompressedTensorsW4A4Nvfp4MoEMethod)
    assert method.use_a16 is expected_a16
    assert method.activation_key == expected_key
    assert mock_select.call_args.kwargs["activation_key"] == expected_key


@pytest.mark.parametrize(
    "per_layer_algo, expected_weight, expected_activation",
    [
        ("NVFP4", kNvfp4Static, kNvfp4Dynamic),
        ("W4A16_NVFP4", kNvfp4Static, None),
        ("FP8", kFp8StaticTensorSym, kFp8StaticTensorSym),
        ("MXFP8", kMxfp8Static, kMxfp8Dynamic),
    ],
)
def test_modelopt_mixed_precision_dispatches_linear_layer(
    per_layer_algo, expected_weight, expected_activation
):
    """`ModelOptMixedPrecisionConfig.get_quant_method` routes a Linear layer
    to the generic `ModelOptLinearMethod` with the `QuantSpec` resolved
    from its per-layer `quant_algo` entry in `quantized_layers`. A
    regression here would mean a layer got the wrong `(weight, activation)`
    key pair or fell through to `UnquantizedLinearMethod` — e.g. a W4A16
    layer picking up a dynamic fp4 activation key (cutlass W4A4 path) instead
    of the weight-only Marlin path.
    """
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization import modelopt as m

    hf_quant_config: dict[str, Any] = {
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "exclude_modules": [],
            "group_size": 16,
            "quantized_layers": {
                "model.layers.0.fake_proj": {"quant_algo": per_layer_algo},
            },
        }
    }
    config = m.ModelOptMixedPrecisionConfig.from_config(hf_quant_config)

    fake_layer = MagicMock(spec=LinearBase)
    method = config.get_quant_method(fake_layer, "model.layers.0.fake_proj")

    assert isinstance(method, m.ModelOptLinearMethod)
    assert method.spec.weight is expected_weight
    assert method.spec.activation is expected_activation


def test_modelopt_checkpoint_quant_keys():
    """ModelOpt NVFP4 and mixed-precision layers have the keys of their
    quant_algo; excluded and unlisted layers are unquantized."""
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization.utils.config_utils import (
        get_checkpoint_quant_keys,
    )

    experts = [f"model.layers.{i}.mlp.experts" for i in range(6)]
    shared = "model.layers.0.mlp.shared_expert.down_proj"
    nvfp4 = ModelOptNvFp4Config.from_config(
        {"quant_algo": "NVFP4", "ignore": ["model.layers.1.*"]}
    )
    w4a16 = ModelOptNvFp4Config.from_config({"quant_algo": "W4A16_NVFP4"})
    mixed = ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_algo": "MIXED_PRECISION",
            "ignore": ["model.layers.4.*"],
            "quantized_layers": {
                experts[0]: {"quant_algo": "NVFP4"},
                experts[1]: {"quant_algo": "W4A16_NVFP4"},
                experts[2]: {"quant_algo": "MXFP8"},
                "model.layers.4.mlp.gate_proj": {"quant_algo": "NVFP4"},
                "model.layers.4.mlp.up_proj": {"quant_algo": "MXFP8"},
                experts[5]: {"quant_algo": "FP8_PB_WO"},
            },
        }
    )
    for config, prefix, layer_type, keys in [
        (nvfp4, experts[0], RoutedExperts, (kNvfp4Static, kNvfp4Dynamic)),
        (nvfp4, experts[1], RoutedExperts, (None, None)),
        (nvfp4, shared, LinearBase, (kNvfp4Static, kNvfp4Dynamic)),
        (w4a16, experts[0], RoutedExperts, (kNvfp4Static, None)),
        (w4a16, shared, LinearBase, (kNvfp4Static, None)),
        (mixed, experts[0], RoutedExperts, (kNvfp4Static, kNvfp4Dynamic)),
        (mixed, experts[1], RoutedExperts, (kNvfp4Static, None)),
        (mixed, experts[2], RoutedExperts, (kMxfp8Static, None)),
        (mixed, experts[3], RoutedExperts, (None, None)),
        (mixed, shared, LinearBase, (None, None)),
        # Excluded before the formats of its shards are looked up.
        (mixed, "model.layers.4.mlp.gate_up_proj", LinearBase, (None, None)),
    ]:
        assert get_checkpoint_quant_keys(config, prefix, layer_type) == keys
    with pytest.raises(NotImplementedError, match="format of FP8_PB_WO"):
        get_checkpoint_quant_keys(mixed, experts[5], RoutedExperts)


@pytest.mark.parametrize(
    "args, activation",
    [
        (
            QuantizationConfigArgs(moe={"activation": "nvfp4_per_token"}),
            kNvfp4DynamicToken,
        ),
        # Explicit `activation: null` runs W4A16, and matching per-layer targets
        # override the checkpoint default just like `ModelOptNvFp4FusedMoE`.
        (QuantizationConfigArgs(moe={"activation": None}), None),
        (
            QuantizationConfigArgs(
                targets={"*.experts": {"activation": "nvfp4_per_token"}}
            ),
            kNvfp4DynamicToken,
        ),
        (
            QuantizationConfigArgs(targets={"*.experts": {"activation": None}}),
            None,
        ),
    ],
)
def test_modelopt_nvfp4_experts_activation_override_keys(args, activation):
    """NVFP4 W4A4 routed experts kept as stored run with the MoE activation
    override that ModelOptNvFp4FusedMoE applies, also in a mixed-precision
    checkpoint; other layers keep their keys."""
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.utils.config_utils import (
        get_effective_quant_keys,
    )

    def from_config(cls, hf_config):
        # As get_quant_config builds a ModelOpt config with online arguments.
        config = cls.from_config({**hf_config, "_online_quantization_args": args})
        config.online_quantization_config = OnlineQuantizationConfig(args)
        return config

    experts = [f"model.layers.{i}.mlp.experts" for i in range(3)]
    shared = "model.layers.0.mlp.shared_expert.down_proj"
    nvfp4 = from_config(ModelOptNvFp4Config, {"quant_algo": "NVFP4"})
    mixed = from_config(
        ModelOptMixedPrecisionConfig,
        {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                experts[0]: {"quant_algo": "NVFP4"},
                experts[1]: {"quant_algo": "MXFP8"},
                shared: {"quant_algo": "NVFP4"},
            },
        },
    )
    for config, prefix, layer_type, keys in [
        (nvfp4, experts[0], RoutedExperts, (kNvfp4Static, activation)),
        (mixed, experts[0], RoutedExperts, (kNvfp4Static, activation)),
        (nvfp4, shared, LinearBase, (kNvfp4Static, kNvfp4Dynamic)),
        (mixed, shared, LinearBase, (kNvfp4Static, kNvfp4Dynamic)),
        (mixed, experts[1], RoutedExperts, (kMxfp8Static, None)),
        (mixed, experts[2], RoutedExperts, (None, None)),
    ]:
        assert get_effective_quant_keys(config, prefix, layer_type) == keys


@pytest.mark.parametrize(
    "quant_algo, activation, error",
    [
        ("W4A16_NVFP4", kNvfp4DynamicToken, "W4A4 checkpoint"),
        ("NVFP4", kMxfp8Dynamic, "Unsupported.*NVFP4 MoE activation override"),
    ],
)
def test_modelopt_nvfp4_experts_quant_keys_reject_unsupported_override(
    quant_algo, activation, error
):
    """NVFP4 routed experts have no keys to run with where ModelOptNvFp4FusedMoE
    rejects the activation override, but are still stored as NVFP4."""
    from vllm.model_executor.layers.quantization.utils.config_utils import (
        get_checkpoint_quant_keys,
        get_effective_quant_keys,
    )

    args = QuantizationConfigArgs(moe={"activation": activation})
    config = ModelOptNvFp4Config.from_config(
        {"quant_algo": quant_algo, "_online_quantization_args": args}
    )
    prefix = "model.layers.0.mlp.experts"

    with pytest.raises(ValueError, match=error):
        get_effective_quant_keys(config, prefix, RoutedExperts)
    assert get_checkpoint_quant_keys(config, prefix, RoutedExperts)[0] == kNvfp4Static


def test_effective_quant_keys_resolve_targets_of_packed_layer_shards():
    """Online targets on the shards of a packed layer apply to it before any
    layer is built."""
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.utils.config_utils import (
        get_effective_quant_keys,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Static,
    )

    config = ModelOptNvFp4Config.from_config({"quant_algo": "NVFP4"})
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    config.online_quantization_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={"*.gate_proj": "mxfp4", "*.up_proj": "mxfp4"})
    )

    weight_key, _ = get_effective_quant_keys(
        config, "model.layers.0.mlp.gate_up_proj", LinearBase
    )
    assert weight_key == kMxfp4Static


def test_modelopt_mixed_precision_builds_w4a16_sibling_config():
    """Sanity: `ModelOptMixedPrecisionConfig._from_config` builds **two**
    NVFP4 sub-configs — one for W4A4 (default) and one tagged
    `quant_method='W4A16_NVFP4'` — so per-layer dispatch can hand
    Marlin-bound layers the right config without re-instantiating it on
    every call.
    """
    from vllm.model_executor.layers.quantization import modelopt as m

    hf_quant_config: dict[str, Any] = {
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "exclude_modules": [],
            "group_size": 16,
            "quantized_layers": {
                "model.layers.0.a": {"quant_algo": "NVFP4"},
                "model.layers.0.b": {"quant_algo": "W4A16_NVFP4"},
            },
        }
    }
    config = m.ModelOptMixedPrecisionConfig.from_config(hf_quant_config)

    assert isinstance(config, m.ModelOptMixedPrecisionConfig)
    assert config.nvfp4_config.quant_method == "NVFP4"
    assert config.w4a16_nvfp4_config.quant_method == "W4A16_NVFP4"


def test_modelopt_fp8_pb_wo_hides_output_padding(monkeypatch):
    """FP8_PB_WO output width that is not a multiple of 128 (a partial trailing
    block) is padded up to a block boundary before the kernel post-load, the
    GEMM runs on the padded weight, and the output is trimmed back to the
    logical width with bias added after. Faithful port of wei-zhao #53132's
    test_modelopt_fp8_pb_wo_hides_output_padding for the generic method +
    _Fp8PbWoPartialBlock FormatScheme.

    Width is the real motivating case -- GLM's fused qkv_a_proj, q_a 2048 +
    kv_a 576 = 2624 (replicated, so no TP degree makes it a 128-multiple),
    padded to 2688 = 21 * 128.
    """
    from vllm.config.quantization import QuantSpec
    from vllm.model_executor.layers.quantization import modelopt as mo
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Dynamic128Sym,
        kFp8Static128BlockSym,
    )

    kernel = Mock()
    init_fp8_linear_kernel = Mock(return_value=kernel)
    monkeypatch.setattr(mo, "init_fp8_linear_kernel", init_fp8_linear_kernel)
    monkeypatch.setattr(mo, "expose_input_quant_key", lambda layer, k: None)

    method = ModelOptLinearMethod.__new__(ModelOptLinearMethod)
    method.spec = QuantSpec(weight=kFp8Static128BlockSym, activation=kFp8Dynamic128Sym)
    method.ctx = mo.CkptCtx()
    method.fmt = mo._PB_WO_PARTIAL_BLOCK
    method.wkey = mo.SCHEME_FOR[kFp8Static128BlockSym]
    method.akey = mo.SCHEME_FOR[kFp8Dynamic128Sym]
    method.input_dtype = method.out_dtype = torch.bfloat16

    layer = torch.nn.Module()
    with (
        patch(
            "vllm.model_executor.parameter.get_tensor_model_parallel_rank",
            return_value=0,
        ),
        patch(
            "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
            return_value=1,
        ),
    ):
        # output 2624 = 2048 + 576, input 128
        method.create_weights(
            layer, 128, [2048, 576], 128, 2624, torch.bfloat16, weight_loader=Mock()
        )

    # loaded at logical size; scale is cdiv(2624, 128) = 21 block rows
    assert layer.weight.shape == (2624, 128)
    assert layer.weight_scale.shape == (21, 1, 1, 1)
    assert init_fp8_linear_kernel.call_args.kwargs["weight_shape"] == (2688, 128)

    layer.weight.data.fill_(1)
    method.process_weights_after_loading(layer)

    # weight padded to the block boundary; the pad rows are zero
    assert layer.weight.shape == (2688, 128)
    assert torch.count_nonzero(layer.weight[2624:].float()) == 0
    kernel.process_weights_after_loading.assert_called_once_with(layer)

    # apply: GEMM on padded weight (bias=None), output trimmed + bias added
    physical_output = torch.randn(4, 2688, dtype=torch.bfloat16)
    kernel.apply_weights.return_value = physical_output
    bias = torch.randn(2624, dtype=torch.bfloat16)
    output = method.apply(layer, torch.randn(4, 128), bias)

    torch.testing.assert_close(output, physical_output[:, :2624] + bias)
    assert output.shape == (4, 2624)
    assert output.is_contiguous()
    kernel.apply_weights.assert_called_once()
    assert kernel.apply_weights.call_args.kwargs["bias"] is None


def test_modelopt_fp8_pb_wo_rejects_non_128_input():
    """Input width must still be a multiple of 128 (same as #53132, which only
    pads the output). A partial input block is refused loudly rather than
    silently loading wrong scales."""
    from vllm.model_executor.layers.quantization import modelopt as mo
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Static128BlockSym,
    )

    scheme = mo.SCHEME_FOR[kFp8Static128BlockSym]
    shapes = mo.Shapes([128], 100, torch.bfloat16)  # input 100 not divisible by 128
    with pytest.raises(ValueError, match="in divisible by 128"):
        scheme.create_weights(
            torch.nn.Module(), mo.WEIGHT, mo.CkptCtx(), shapes, Mock()
        )


def _iq2_xs_moe_config(tp_size=1, tp_rank=0):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return SimpleNamespace(
        moe_backend="b12x",
        in_dtype=torch.bfloat16,
        activation=MoEActivation.SILU,
        has_bias=False,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        hidden_dim=256,
        intermediate_size_per_partition=512 // tp_size,
        tp_rank=tp_rank,
        moe_parallel_config=SimpleNamespace(
            use_ep=False,
            ep_size=1,
            use_all2all_kernels=False,
            enable_eplb=False,
            tp_size=tp_size,
        ),
    )


@pytest.mark.parametrize(
    "codec,block_size,block_bytes",
    [("iq2_xs", 256, 74), ("iq2_xxs", 256, 66), ("q8_0", 32, 34)],
)
def test_modelopt_mixed_precision_dispatches_iq2_xs_experts(
    monkeypatch, codec, block_size, block_bytes
):
    from vllm.model_executor.layers.fused_moe.b12x import B12xExperts
    from vllm.model_executor.layers.quantization.modelopt_block_quant import (
        ModelOptBlockQuantMoEMethod,
    )

    monkeypatch.setattr(B12xExperts, "_supports_current_device", lambda: True)
    config = _mixed_precision_config(
        {
            "model.language_model.layers.0.mlp.experts": {
                "quant_algo": codec.upper(),
                "group_size": block_size,
                "block_payload_bytes": block_bytes,
                "packing": "ggml",
            },
        }
    )
    layer = MagicMock(spec=RoutedExperts)
    layer.moe_config = _iq2_xs_moe_config()
    method = config.get_quant_method(
        layer,
        "language_model.model.layers.0.mlp.experts",
    )
    assert isinstance(method, ModelOptBlockQuantMoEMethod)
    quant = method.get_fused_moe_quant_config(layer)
    assert quant.weight_quant_dtype == codec
    assert quant.quant_dtype is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("group_size", 0),
        ("block_payload_bytes", 75),
        ("packing", "unknown"),
    ],
)
@pytest.mark.parametrize(
    "codec,block_size,block_bytes",
    [("iq2_xs", 256, 74), ("iq2_xxs", 256, 66), ("q8_0", 32, 34)],
)
def test_modelopt_block_quant_rejects_incompatible_block_metadata(
    field, value, codec, block_size, block_bytes
):
    recipe = {
        "quant_algo": codec.upper(),
        "group_size": block_size,
        "block_payload_bytes": block_bytes,
        "packing": "ggml",
        field: value,
    }
    with pytest.raises(ValueError, match=f"unsupported {codec.upper()} block contract"):
        _mixed_precision_config({"model.layers.0.mlp.experts": recipe})


@pytest.mark.parametrize("parallel", ["row", "column"])
@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize(
    "codec,block_size,block_bytes",
    [("iq2_xs", 256, 74), ("iq2_xxs", 256, 66), ("q8_0", 32, 34)],
)
def test_modelopt_block_quant_dense_loading_preserves_whole_blocks(
    monkeypatch, parallel, tp_rank, codec, block_size, block_bytes
):
    import vllm.model_executor.parameter as parameter_module
    import vllm.utils.b12x as b12x_utils
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization.modelopt_block_quant import (
        ModelOptBlockQuantLinearMethod,
    )

    monkeypatch.setattr(
        b12x_utils,
        "get_b12x_blockscaled",
        lambda: SimpleNamespace(
            BlockQuantLinearWeight=object,
            is_supported=lambda: True,
        ),
    )
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_rank", lambda: tp_rank
    )
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 2
    )
    prefix = "model.layers.1.mixer.shared_experts.up_proj"
    config = _mixed_precision_config(
        {
            prefix: {
                "quant_algo": codec.upper(),
                "group_size": block_size,
                "block_payload_bytes": block_bytes,
                "packing": "ggml",
            }
        }
    )
    method = config.get_quant_method(MagicMock(spec=LinearBase), prefix)
    assert isinstance(method, ModelOptBlockQuantLinearMethod)
    layer = torch.nn.Module()
    n, k = (128, 256) if parallel == "row" else (64, 512)
    method.create_weights(
        layer, k, [n], 512, 128, torch.bfloat16, weight_loader=lambda *args: None
    )
    source = torch.randint(
        0, 256, (128, 512 // block_size, block_bytes), dtype=torch.uint8
    )
    if parallel == "row":
        layer.weight.load_row_parallel_weight(source)
        expected = source[
            :, tp_rank * (256 // block_size) : (tp_rank + 1) * (256 // block_size)
        ]
    else:
        layer.weight.load_column_parallel_weight(source)
        expected = source[tp_rank * n : (tp_rank + 1) * n]
    torch.testing.assert_close(layer.weight, expected, atol=0, rtol=0)


@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize(
    "codec,block_size,block_bytes",
    [("iq2_xs", 256, 74), ("iq2_xxs", 256, 66), ("q8_0", 32, 34)],
)
def test_modelopt_block_quant_loads_expert_blocks_with_aligned_tp_slices(
    monkeypatch,
    tp_size,
    tp_rank,
    gated,
    codec,
    block_size,
    block_bytes,
):
    import vllm.model_executor.parameter as parameter_module
    from vllm.model_executor.layers.fused_moe.b12x import B12xExperts
    from vllm.model_executor.layers.quantization.modelopt_block_quant import (
        ModelOptBlockQuantMoEMethod,
    )

    monkeypatch.setattr(B12xExperts, "_supports_current_device", lambda: True)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_rank", lambda: tp_rank
    )
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    config = _iq2_xs_moe_config(tp_size, tp_rank)
    if not gated:
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        config.activation = MoEActivation.RELU2_NO_MUL
    method = ModelOptBlockQuantMoEMethod(config, codec=codec)
    layer = torch.nn.Module()
    layer.layer_name = "model.layers.0.mlp.experts"
    layer.is_fused_checkpoint_transposed = False
    layer.shared_expert_online_loader = None
    layer._orient_fused_weight = RoutedExperts._orient_fused_weight
    layer.get_expert_mapping = lambda **kwargs: (
        RoutedExperts.build_expert_params_mapping(
            "gate_proj",
            "down_proj",
            "up_proj",
            num_experts=2,
            routed_experts_prefix="",
            **kwargs,
        )
    )
    local_i = 512 // tp_size
    method.create_weights(layer, 2, 256, local_i, torch.bfloat16)
    assert layer.w13_weight.shape[1] == local_i * (2 if gated else 1)
    layer.w13_weight.data.zero_()
    layer.w2_weight.data.zero_()
    for shard, name in (
        ("w1", "w13_weight"),
        ("w3", "w13_weight"),
        ("w2", "w2_weight"),
    ):
        if shard == "w3" and not gated:
            continue
        shape = (
            (256, 512 // block_size, block_bytes)
            if shard == "w2"
            else (512, 256 // block_size, block_bytes)
        )
        source = torch.randint(1, 256, shape, dtype=torch.uint8)
        param = getattr(layer, name)
        projection = {"w1": "gate", "w3": "up", "w2": "down"}[shard]
        loaded = list(
            RoutedExperts.load_weights(
                layer,
                [(f"1.{projection}_proj.weight", source)],
            )
        )
        assert loaded == [name]
        if shard == "w2":
            expected = source[
                :,
                tp_rank * (local_i // block_size) : (tp_rank + 1)
                * (local_i // block_size),
            ]
            actual = param[1]
        else:
            expected = source[tp_rank * local_i : (tp_rank + 1) * local_i]
            offset = 0 if shard == "w1" else local_i
            actual = param[1, offset : offset + local_i]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert param[0].count_nonzero() == 0
    with pytest.raises(ValueError, match="invalid packed tensor"):
        layer.w2_weight.weight_loader(
            layer.w2_weight,
            torch.zeros(256, 512),
            "w2_weight",
            "w2",
            0,
        )


@pytest.mark.parametrize("strict", [False, True])
def test_nvfp4_fused_shards_with_different_global_scales(strict):
    # qkv_proj loads with the max scale; a group that needs one scale rejects them.
    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.self_attn.qkv_proj"
    layer.requires_shared_weight_global_scale = strict
    for name, value in (
        ("weight_scale", torch.ones(4, 1).to(torch.float8_e4m3fn)),
        ("weight_scale_2", torch.tensor([0.5, 1.0, 1.0])),
    ):
        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    if strict:
        with pytest.raises(ValueError, match="qkv_proj"):
            KNvfp4Static().process(layer, WEIGHT)
    else:
        KNvfp4Static().process(layer, WEIGHT)
        assert layer.weight_global_scale.item() == 1.0


QKV = "model.layers.0.self_attn.qkv_proj"


@pytest.mark.parametrize(
    ("exclude_modules", "excluded"),
    [
        (["*.self_attn.[qkv]_proj"], True),
        (["*.q_proj"], False),
        (["model.layers.0.self_attn.q_proj", "*.k_proj", "*.v_proj"], True),
        (["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], True),
        (["model.layers.0.self_attn.q_proj"], ValueError),
    ],
    ids=["wildcard", "some-shards", "exact-and-wildcard", "substrings", "exact"],
)
def test_modelopt_fused_layer_exclusions(exclude_modules, excluded):
    """A fused layer is excluded when every shard is; exact names that cover
    only some shards still raise."""
    config = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True, exclude_modules=exclude_modules
    )
    config.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    if excluded is ValueError:
        with pytest.raises(ValueError, match="some but not all shards"):
            config.is_layer_excluded(QKV)
    else:
        assert config.is_layer_excluded(QKV) is excluded


def test_directly_quantized_qkv_rejects_partial_exclusion():
    config = _mixed_precision_config({QKV: {"quant_algo": "NVFP4"}})
    config.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    config.exclude_modules = ["model.layers.0.self_attn.q_proj"]
    with pytest.raises(ValueError, match="some but not all shards"):
        config.is_layer_excluded(QKV)


def test_modelopt_mixed_precision_group_of_excluded_and_absent_slices():
    # Layer 1 excludes z_proj and leaves x_proj out of quantized_layers, so its
    # z_x_proj (registered by layer 0, which quantizes both) stays unquantized.
    from vllm.model_executor.layers.linear import LinearBase

    nvfp4 = {"quant_algo": "NVFP4"}
    config = _mixed_precision_config(
        {
            "model.layers.0.mixer.z_proj": nvfp4,
            "model.layers.0.mixer.x_proj": nvfp4,
        }
    )
    config.exclude_modules = ["model.layers.1.mixer.z_proj"]
    config.packed_modules_mapping = {"z_x_proj": ["z_proj", "x_proj"]}
    linear = MagicMock(spec=LinearBase)
    method = config.get_quant_method(linear, "model.layers.0.mixer.z_x_proj")
    assert isinstance(method, ModelOptLinearMethod)
    assert method.spec.weight is kNvfp4Static
    method = config.get_quant_method(linear, "model.layers.1.mixer.z_x_proj")
    assert isinstance(method, UnquantizedLinearMethod)


@pytest.mark.parametrize(
    ("config_cls", "quantization"),
    [
        (ModelOptFp8Config, {"quant_algo": "W8A16_FP8"}),
        (
            ModelOptMixedPrecisionConfig,
            {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.0.mlp.experts.0.down_proj": {
                        "quant_algo": "W8A16_FP8"
                    }
                },
            },
        ),
    ],
)
def test_modelopt_w8a16_fp8_rejects_moe(config_cls, quantization):
    """W8A16_FP8 is linear-only: routed experts must fail rather than load as an
    unquantized or W8A8 FP8 MoE."""
    config = config_cls.from_config({"quantization": quantization})
    with pytest.raises(NotImplementedError, match="W8A16_FP8"):
        config.get_quant_method(
            MagicMock(spec=RoutedExperts), "model.layers.0.mlp.experts"
        )


def test_modelopt_w8a16_fp8_checkpoint_config_resolves_to_modelopt():
    """A ModelOpt checkpoint with a top-level W8A16_FP8 quant_algo maps to the
    modelopt FP8 config, not 'Unknown ModelOpt quant algo'."""
    from vllm.transformers_utils.model_arch_config_convertor import (
        ModelArchConfigConvertorBase,
    )

    quant_cfg = {
        "producer": {"name": "modelopt"},
        "quantization": {"quant_algo": "W8A16_FP8"},
    }
    hf_config = SimpleNamespace(quantization_config=quant_cfg)
    resolved = ModelArchConfigConvertorBase(
        hf_config, hf_config
    ).get_quantization_config()
    assert resolved["quant_method"] == "modelopt"
    assert ModelOptFp8Config.from_config(resolved).quant_method == "W8A16_FP8"


def test_modelopt_w8a16_fp8_is_per_tensor_weight_only():
    """W8A16_FP8: per-tensor FP8 weights with unquantized activations (W8A16), so
    it runs on a weight-only kernel also on GPUs with FP8 tensor cores."""
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization import modelopt as m

    spec, _, fmt = m.resolve("W8A16_FP8", None, "model.layers.0.mlp.down_proj")
    assert spec.weight == m.kFp8StaticTensorSym and spec.activation is None
    assert fmt is m._DROP_INPUT_SCALE
    config = m.ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.0.mlp.down_proj": {"quant_algo": "W8A16_FP8"}
                },
            }
        }
    )
    method = config.get_quant_method(
        MagicMock(spec=LinearBase), "model.layers.0.mlp.down_proj"
    )
    assert isinstance(method, ModelOptLinearMethod)
    assert method.spec.activation is None


def test_modelopt_w8a16_fp8_selects_from_the_w8a16_kernels(monkeypatch):
    """W8A16_FP8 takes the W8A16 kernel list (Humming, then FP8 Marlin) without a
    forced kernel. FP8 W8A8 keeps the activation-quantized FP8 kernel path."""
    from vllm.config.quantization import QuantSpec
    from vllm.model_executor.layers.quantization import modelopt as m

    w8a16: list[dict] = []
    w8a8: list[dict] = []
    monkeypatch.setattr(m, "init_wfp8_a16_linear_kernel", lambda **kw: w8a16.append(kw))
    monkeypatch.setattr(m, "init_fp8_linear_kernel", lambda **kw: w8a8.append(kw))
    rt = m.RuntimeDtypes(torch.bfloat16, torch.bfloat16)

    spec, _, _ = m.resolve("W8A16_FP8", None, "model.layers.0.mlp.down_proj")
    m.select_linear_kernel(spec, MagicMock(), rt, weight_shape=(256, 512))
    # The kernel gets the per-channel key: the scales are expanded after loading.
    assert w8a16[0]["weight_quant_key"] == m.kFp8StaticChannelSym
    assert "force_kernel" not in w8a16[0]

    fp8 = QuantSpec(weight=m.kFp8StaticTensorSym, activation=m.kFp8StaticTensorSym)
    m.select_linear_kernel(fp8, MagicMock(), rt, weight_shape=(256, 512))
    assert w8a8[0]["activation_quant_key"] == m.kFp8StaticTensorSym
    assert len(w8a16) == 1


@pytest.mark.parametrize("quant_algo", ["W8A16_FP8", "FP8"])
def test_modelopt_w8a16_fp8_keeps_fused_shard_scales(
    monkeypatch, dist_init, quant_algo
):
    """A weight-only layer keeps its FP8 codes and each fused shard's scale, as
    one scale per channel. A W8A8 FP8 layer is requantized to the largest scale."""
    from vllm.model_executor.layers.quantization import modelopt as m
    from vllm.platforms import current_platform

    if current_platform.is_fp8_fnuz():
        pytest.skip("FNUZ platforms rescale the weights first.")
    monkeypatch.setattr(m, "select_linear_kernel", lambda *args, **kwargs: None)
    monkeypatch.setattr(m, "expose_input_quant_key", lambda layer, kernel: None)
    spec, ctx, fmt = m.resolve(quant_algo, None, "model.layers.0.mlp.gate_up_proj")
    layer = torch.nn.Module()
    ModelOptLinearMethod(spec, ctx, fmt).create_weights(
        layer, 4, [2, 4], 4, 6, torch.bfloat16, weight_loader=lambda *args: None
    )
    requantized = []

    def requantize(weight, weight_scale, logical_widths):
        requantized.append(logical_widths)
        return weight_scale.max(), weight

    # The real requantization needs the compiled FP8 quantization op.
    monkeypatch.setattr(m, "requantize_with_max_scale", requantize)
    weight = torch.randn(6, 4).to(torch.float8_e4m3fn)
    layer.weight.data.copy_(weight)
    layer.weight_scale.data.copy_(torch.tensor([0.5, 2.0]))
    m.KFp8StaticTensor().process(layer, m.WEIGHT)
    assert torch.equal(layer.weight.view(torch.uint8), weight.t().view(torch.uint8))
    if quant_algo == "W8A16_FP8":
        assert requantized == []
        expected = torch.tensor([0.5, 0.5, 2.0, 2.0, 2.0, 2.0])
        assert torch.equal(layer.weight_scale.flatten(), expected)
    else:
        assert requantized == [[2, 4]]
        assert layer.weight_scale.item() == 2.0
