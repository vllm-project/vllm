# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import logging
import os
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from dataclasses import MISSING, Field, asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pydantic
import pytest
import torch
from huggingface_hub import ResolvedRevision, constants
from pydantic import ValidationError
from transformers import DeepseekV3Config, Gemma2Config

import vllm.config.vllm as vllm_config_module
from tests.config_utils import create_test_model_config, create_test_vllm_config
from tests.v1.spec_decode.utils import fake_speculative_config
from vllm import LLM
from vllm.compilation.backends import VllmBackend
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    CompilationConfig,
    DeviceConfig,
    EngramConfig,
    EPLBConfig,
    HiSparseConfig,
    KernelConfig,
    KVTransferConfig,
    LoRAConfig,
    ModelConfig,
    ObservabilityConfig,
    ParallelConfig,
    ParallelGroup,
    PoolerConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
    WatermarkConfig,
    replace,
    update_config,
)
from vllm.config.compilation import CompilationMode, CUDAGraphMode, PassConfig
from vllm.config.kernel import IrOpPriorityConfig
from vllm.config.load import LoadConfig
from vllm.config.mamba import MambaBackendEnum
from vllm.config.parallel import GroupParallelConfig
from vllm.config.profiler import ProfilerConfig
from vllm.config.quantization import QuantizationConfigArgs
from vllm.config.speculative import _validate_qwen3_omni_dspark
from vllm.config.utils import get_field, hash_config, is_runtime_default
from vllm.config.vllm import OPTIMIZATION_LEVEL_TO_CONFIG, OptimizationLevel
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.platforms import CpuArchEnum, current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.sampling_params import BeamSearchParams
from vllm.transformers_utils.config import (
    InvalidSentenceTransformersModulePath,
    _patch_hf_transformers_nested_rope_validation,
    get_pooling_config,
    try_get_dense_modules,
)
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dfly.config import DFlySpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspine.config import DSpineSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.config import (
    Eagle3SpeculatorConfig,
    EagleSpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.gemma4.config import Gemma4MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.lilicorr.config import LiLiCorrSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
    MultiModuleMTPSpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.xpress.config import XPressSpeculatorConfig

DEVICE_TYPE = current_platform.device_type


def validate_mamba_cached_kernel(config: VllmConfig) -> None:
    # mypy sees the @model_validator as a descriptor proxy, not a callable
    VllmConfig.validate_mamba_cached_kernel(config)  # type: ignore[operator]


def test_nested_rope_validation_patch_preserves_flat_rope_parameters(monkeypatch):
    calls = []

    def original_validate_rope(config, *args, **kwargs):
        calls.append(config)

    from transformers import PreTrainedConfig

    monkeypatch.setattr(PreTrainedConfig, "validate_rope", original_validate_rope)
    _patch_hf_transformers_nested_rope_validation()

    nested_rope_parameters = {
        "full_attention": {"rope_type": "default"},
        "original_max_position_embeddings": 32768,
    }
    PreTrainedConfig.validate_rope(
        SimpleNamespace(rope_parameters=nested_rope_parameters)
    )
    assert nested_rope_parameters == {"full_attention": {"rope_type": "default"}}

    flat_rope_parameters = {
        "rope_type": "linear",
        "factor": 8.0,
        "rope_theta": 500000.0,
    }
    PreTrainedConfig.validate_rope(
        SimpleNamespace(rope_parameters=flat_rope_parameters)
    )
    assert flat_rope_parameters == {
        "rope_type": "linear",
        "factor": 8.0,
        "rope_theta": 500000.0,
    }
    assert len(calls) == 2


def test_dspark_adaptive_verification_separates_graph_cache():
    config = object.__new__(SpeculativeConfig)
    config.method = "dspark"
    config.draft_model_config = None
    config.enable_adaptive_verification = False
    fixed_hash = hash_config(config)
    config.enable_adaptive_verification = True
    assert hash_config(config) != fixed_hash


@pytest.mark.parametrize(
    ("architecture", "field", "value"),
    [
        ("MuseSparkDSparkModel", "draft_lm_head_quantization", "nvfp4"),
        ("Qwen3DSparkModel", "draft_lm_head_quantization", "fp8"),
        # Per-tensor FP8 is refused for the Muse Spark draft.
        ("MuseSparkDSparkModel", "quantization", "fp8"),
        ("MuseSparkDSparkModel", "quantization", "fp8_per_tensor"),
        ("DSparkV41DraftModel", "target_lm_head_quantization", "fp8"),
    ],
)
def test_dspark_refuses_unsupported_draft_quantization(architecture, field, value):
    """Draft quantizations no platform supports for the drafter fail at config
    time instead of at load."""
    hf_config = SimpleNamespace(model_type="dspark")
    spec = SimpleNamespace(
        draft_model_config=SimpleNamespace(
            hf_config=hf_config,
            architectures=[architecture],
            dtype=torch.bfloat16,
            head_dtype=torch.bfloat16,
        ),
        target_model_config=SimpleNamespace(hf_config=hf_config, architectures=[]),
        dspark_draft_topk=None,
        use_confidence_head=None,
        quantization=None,
        draft_lm_head_quantization=None,
        num_speculative_tokens=7,
    )
    setattr(spec, field, value)
    with pytest.raises(ValueError, match=field):
        DSparkSpeculatorConfig.apply_options(spec)


@pytest.mark.parametrize(
    ("tp_size", "gfx950", "elastic_ep", "accepted"),
    [
        (2, True, False, True),
        (1, True, False, False),
        (4, True, False, False),
        (2, False, False, False),
        (2, True, True, False),
    ],
)
def test_dspark_target_lm_head_quantization_needs_tp2_on_gfx950(
    monkeypatch, tp_size, gfx950, elastic_ep, accepted
):
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda capability: capability == ((9, 5) if gfx950 else (9, 4)),
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="dspark"),
        architectures=["DSparkV41DraftModel"],
        dtype=torch.bfloat16,
        head_dtype=torch.bfloat16,
    )
    spec = SimpleNamespace(
        draft_model_config=model_config,
        target_model_config=model_config,
        target_parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size, enable_elastic_ep=elastic_ep
        ),
        dspark_draft_topk=None,
        use_confidence_head=None,
        quantization=None,
        draft_lm_head_quantization=QuantizationConfigArgs(
            lm_head="fp8_per_channel"
        ).lm_head,
        target_lm_head_quantization="fp8",
        num_speculative_tokens=7,
    )
    refusal = pytest.raises(ValueError, match="target_lm_head_quantization")
    with nullcontext() if accepted else refusal:
        DSparkSpeculatorConfig.apply_options(spec)


@pytest.mark.parametrize(
    ("enable_prefix_caching", "input_dtype", "use_ubatching", "pp_size", "error"),
    [
        (True, torch.bfloat16, False, 1, None),
        (True, torch.float16, False, 1, "bfloat16 model inputs"),
        (False, torch.float16, False, 1, None),
        (True, torch.bfloat16, True, 1, "ReplaySSM does not support microbatching"),
        (True, torch.bfloat16, False, 2, "pipeline_parallel_size=1"),
    ],
    ids=[
        "prefix-caching-bf16",
        "prefix-caching-fp16-rejected",
        "no-prefix-caching-fp16",
        "microbatch-rejected",
        "pp-rejected",
    ],
)
def test_flashinfer_replayssm_validates_config(
    enable_prefix_caching, input_dtype, use_ubatching, pp_size, error
):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            use_replayssm=True,
            enable_prefix_caching=enable_prefix_caching,
            mamba_ssm_cache_dtype="float16",
            replayssm_buffer_len=16,
        ),
        num_speculative_tokens=3,
        model_config=SimpleNamespace(
            supports_replayssm=True,
            architecture="NemotronHForCausalLM",
            dtype=input_dtype,
        ),
        mamba_config=SimpleNamespace(backend=MambaBackendEnum.FLASHINFER),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size, use_ubatching=use_ubatching
        ),
        kv_transfer_config=None,
    )
    if error:
        with pytest.raises(ValueError, match=error):
            validate_mamba_cached_kernel(config)
    else:
        validate_mamba_cached_kernel(config)


@pytest.mark.parametrize(
    ("buffer_len", "stochastic_rounding", "pp_size", "error"),
    [
        (16, False, 1, None),
        (3, False, 1, "--replayssm-buffer-len >= 1 \\+ num_speculative_tokens"),
        (16, True, 1, "does not support --enable-mamba-cache-stochastic-rounding"),
        (16, False, 2, "pipeline_parallel_size=1"),
    ],
    ids=["accepted", "short-buffer", "stochastic-rounding", "pp"],
)
def test_triton_replayssm_spec_decode_validates_config(
    buffer_len, stochastic_rounding, pp_size, error
):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            use_replayssm=True,
            enable_prefix_caching=True,
            replayssm_buffer_len=buffer_len,
        ),
        num_speculative_tokens=3,
        model_config=SimpleNamespace(
            supports_replayssm=True,
            architecture="NemotronHForCausalLM",
            dtype=torch.float16,
        ),
        mamba_config=SimpleNamespace(
            backend=MambaBackendEnum.TRITON,
            enable_stochastic_rounding=stochastic_rounding,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size, use_ubatching=False
        ),
        kv_transfer_config=None,
    )
    if error:
        with pytest.raises(ValueError, match=error):
            validate_mamba_cached_kernel(config)
    else:
        validate_mamba_cached_kernel(config)


@pytest.mark.parametrize(
    (
        "num_speculative_tokens",
        "backend",
        "stochastic_rounding",
        "buffer_len",
        "beta_scale",
        "error",
    ),
    [
        (0, MambaBackendEnum.TRITON, False, 32, 1.0, None),
        (3, MambaBackendEnum.TRITON, False, 16, 1.0, None),
        (8, MambaBackendEnum.TRITON, False, 16, 1.0, "at most 8 tokens"),
        (0, MambaBackendEnum.FLASHINFER, False, 16, 1.0, "--mamba-backend triton"),
        (0, MambaBackendEnum.TRITON, True, 16, 1.0, "stochastic-rounding"),
        (0, MambaBackendEnum.TRITON, False, 64, 1.0, "--replayssm-buffer-len <= 32"),
        (0, MambaBackendEnum.TRITON, False, 16, 2.0, "scaled beta"),
    ],
    ids=[
        "stp",
        "spec",
        "spec-window",
        "flashinfer",
        "stochastic-rounding",
        "long-buffer",
        "scaled-beta",
    ],
)
def test_gdn_replayssm_validates_config(
    num_speculative_tokens, backend, stochastic_rounding, buffer_len, beta_scale, error
):
    """The Gated DeltaNet layer owns these limits, so every model built on it
    (Qwen3.5, Qwen4Exp, and their subclasses) is checked, whatever its name."""
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        cache_config=SimpleNamespace(replayssm_buffer_len=buffer_len),
        mamba_config=SimpleNamespace(
            backend=backend, enable_stochastic_rounding=stochastic_rounding
        ),
    )
    reason = QwenGatedDeltaNetAttention._replayssm_unsupported_reason(
        config, beta_scale
    )
    if error:
        assert reason is not None and error in reason
    else:
        assert reason is None


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm-specific test")
@pytest.mark.parametrize(
    ("is_mm_prefix_lm", "is_multimodal_model", "expected"),
    [
        pytest.param(True, True, True, id="multimodal-prefix-lm"),
        pytest.param(False, True, False, id="multimodal-causal"),
        pytest.param(True, False, False, id="text-prefix-lm"),
        pytest.param(None, True, False, id="missing-model-config"),
    ],
)
def test_rocm_mm_prefix_lm_disables_chunked_mm_input(
    is_mm_prefix_lm: bool | None,
    is_multimodal_model: bool,
    expected: bool,
) -> None:
    from vllm.platforms.rocm import RocmPlatform

    config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            worker_cls="test-worker",
            all2all_backend="naive",
        ),
        model_config=(
            None
            if is_mm_prefix_lm is None
            else SimpleNamespace(is_mm_prefix_lm=is_mm_prefix_lm)
        ),
        scheduler_config=SimpleNamespace(
            is_multimodal_model=is_multimodal_model,
            disable_chunked_mm_input=False,
        ),
    )

    RocmPlatform.check_and_update_config(config)

    assert config.scheduler_config.disable_chunked_mm_input is expected


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm-specific test")
@pytest.mark.parametrize("backend", ["mori", "naive"])
def test_rocm_resolves_the_mori_all2all_backend(monkeypatch, backend: str) -> None:
    import vllm.config.parallel as parallel
    from vllm.platforms.rocm import RocmPlatform

    calls = []
    monkeypatch.setattr(
        parallel, "resolve_mori_all2all", lambda *args, **kwargs: calls.append(args)
    )
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            worker_cls="test-worker",
            all2all_backend=backend,
        ),
        model_config=None,
        scheduler_config=SimpleNamespace(
            is_multimodal_model=False, disable_chunked_mm_input=False
        ),
        kernel_config=SimpleNamespace(moe_backend="aiter"),
    )

    RocmPlatform.check_and_update_config(config)

    # Only "mori" picks between EPv1 and EPv2, once, at config time.
    expected = [(config.parallel_config, None, "aiter")] if backend == "mori" else []
    assert calls == expected


def _sampling_replay_config(
    *,
    return_sampling_mask: bool = True,
    speculative_method: str | None = None,
    rejection_sample_method: str = "standard",
    adaptive: bool = False,
    is_diffusion: bool = False,
    logits_processors: list[str] | None = None,
    logprobs_mode: str = "processed_logprobs",
):
    speculative_config = None
    if speculative_method is not None:
        speculative_config = SimpleNamespace(
            method=speculative_method,
            enable_adaptive_verification=adaptive,
            rejection_sample_method=rejection_sample_method,
        )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            return_sampling_mask=return_sampling_mask,
            is_diffusion=is_diffusion,
            logits_processors=logits_processors or [],
            logprobs_mode=logprobs_mode,
        ),
        speculative_config=speculative_config,
    )


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (_sampling_replay_config(), None),
        *(
            (_sampling_replay_config(speculative_method=method), None)
            for method in (
                "mtp",
                "eagle",
                "eagle3",
                "dflash",
                "dspark",
                "draft_model",
            )
        ),
        *(
            (
                _sampling_replay_config(
                    speculative_method="mtp",
                    rejection_sample_method=rejection_sample_method,
                ),
                None,
            )
            for rejection_sample_method in ("standard", "block", "synthetic")
        ),
        (
            _sampling_replay_config(
                return_sampling_mask=False, speculative_method="dspark", adaptive=True
            ),
            None,
        ),
        (
            _sampling_replay_config(speculative_method="dspark", adaptive=True),
            "requires fixed verification boundaries",
        ),
        (
            _sampling_replay_config(is_diffusion=True),
            "does not support diffusion models",
        ),
        (
            _sampling_replay_config(logits_processors=["custom"]),
            "does not support custom logits processors",
        ),
        (
            _sampling_replay_config(logprobs_mode="raw_logprobs"),
            "requires logprobs_mode='processed_logprobs'",
        ),
    ],
)
def test_sampling_replay_config(config, message):
    if message is None:
        VllmConfig._verify_sampling_replay_config(config)
    else:
        with pytest.raises(ValueError, match=message):
            VllmConfig._verify_sampling_replay_config(config)


class SimpleCPUOffloadConnector(KVConnectorBase_V1):
    """External connector without ReplaySSM support, named as the built-in one."""


class ExternalReplaySSMConnector(KVConnectorBase_V1):
    @classmethod
    def supports_replayssm(cls, kv_transfer_config: KVTransferConfig) -> bool:
        return True


def _connector(name: str, **kwargs) -> dict[str, Any]:
    return {"kv_connector": name, "kv_role": "kv_both", **kwargs}


def _external(name: str) -> dict[str, Any]:
    return _connector(name, kv_connector_module_path=__name__)


def _multi(*children: dict[str, Any]) -> dict[str, Any]:
    return _connector(
        "MultiConnector", kv_connector_extra_config={"connectors": list(children)}
    )


_MULTI_ERROR = r"not supported by KV connector MultiConnector\.$"


@pytest.mark.parametrize(
    ("connector", "error"),
    [
        pytest.param(
            _connector("SimpleCPUOffloadConnector"), None, id="simple-cpu-offload"
        ),
        pytest.param(
            _connector(
                "SimpleCPUOffloadConnector",
                kv_connector_extra_config={"kv_offload_backend": "disk"},
            ),
            r"not supported by KV connector SimpleCPUOffloadConnector\.$",
            id="simple-cpu-offload-disk-backend",
        ),
        pytest.param(
            _connector("NixlConnector"),
            r"not supported by KV connector NixlConnector\.$",
            id="nixl-pd",
        ),
        pytest.param(
            _connector("OffloadingConnector"),
            r"KV connector OffloadingConnector\. .*VLLM_USE_SIMPLE_KV_OFFLOAD=1\.$",
            id="offloading-connector",
        ),
        pytest.param(
            _multi(_connector("SimpleCPUOffloadConnector")),
            None,
            id="multi-simple-cpu-offload",
        ),
        pytest.param(_multi(), _MULTI_ERROR, id="multi-empty"),
        pytest.param(
            _multi(
                _connector("NixlConnector"), _connector("SimpleCPUOffloadConnector")
            ),
            _MULTI_ERROR,
            id="multi-nixl-and-simple-cpu-offload",
        ),
        pytest.param(
            _multi(_multi(_connector("SimpleCPUOffloadConnector"))),
            None,
            id="nested-multi-simple-cpu-offload",
        ),
        pytest.param(
            _external("SimpleCPUOffloadConnector"),
            r"not supported by KV connector SimpleCPUOffloadConnector\.$",
            id="external-unsupported",
        ),
        pytest.param(
            _external("ExternalReplaySSMConnector"), None, id="external-supported"
        ),
    ],
)
def test_replayssm_validates_kv_connectors(connector, error):
    """ReplaySSM accepts only KV connectors whose class declares
    `supports_replayssm`."""
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            use_replayssm=True,
            enable_prefix_caching=True,
            replayssm_buffer_len=16,
        ),
        num_speculative_tokens=0,
        model_config=SimpleNamespace(
            supports_replayssm=True,
            architecture="NemotronHForCausalLM",
            dtype=torch.bfloat16,
        ),
        mamba_config=SimpleNamespace(
            backend=MambaBackendEnum.TRITON, enable_stochastic_rounding=False
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, use_ubatching=False),
        kv_transfer_config=KVTransferConfig(**connector),
    )
    if error:
        with pytest.raises(ValueError, match=error):
            validate_mamba_cached_kernel(config)
    else:
        validate_mamba_cached_kernel(config)


def test_kda_recoverssm_derivation_is_revalidated():
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            use_replayssm=True,
            use_kda_recoverssm=False,
            enable_prefix_caching=False,
            replayssm_buffer_len=16,
        ),
        num_speculative_tokens=3,
        model_config=SimpleNamespace(
            supports_replayssm=True,
            architecture="KimiLinearForCausalLM",
        ),
        mamba_config=SimpleNamespace(
            backend=MambaBackendEnum.TRITON,
            enable_stochastic_rounding=False,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            use_ubatching=False,
        ),
        kv_transfer_config=None,
    )

    validate_mamba_cached_kernel(config)
    assert config.cache_config.use_replayssm
    assert config.cache_config.use_kda_recoverssm

    config.cache_config.enable_prefix_caching = True
    validate_mamba_cached_kernel(config)
    config.cache_config.enable_prefix_caching = False

    config.model_config.architecture = "NemotronHForCausalLM"
    config.mamba_config.backend = MambaBackendEnum.FLASHINFER
    validate_mamba_cached_kernel(config)
    assert not config.cache_config.use_kda_recoverssm

    config.model_config.architecture = "KimiLinearForCausalLM"
    config.mamba_config.backend = MambaBackendEnum.TRITON
    config.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline_parallel_size=1"):
        validate_mamba_cached_kernel(config)

    # Ordinary Triton ReplaySSM keeps its pre-existing PP support surface.
    config.model_config.architecture = "NemotronHForCausalLM"
    config.num_speculative_tokens = 0
    config.cache_config.use_kda_recoverssm = False
    validate_mamba_cached_kernel(config)


@pytest.mark.parametrize("supported", [True, False])
def test_lora_rejected_at_config_time_for_unsupported_model(supported):
    """Models without SupportsLoRA must fail during config validation with a
    clear message, not with a bare assert inside the model constructor."""
    model_config = SimpleNamespace(
        runner_type="generate",
        is_lora_supported=supported,
        architecture="Zamba2ForCausalLM",
        architectures=["Zamba2ForCausalLM"],
        model="Zyphra/Zamba2-1.2B-instruct",
        dtype=torch.bfloat16,
    )
    lora_config = LoRAConfig()
    if supported:
        lora_config.verify_with_model_config(model_config)
    else:
        with pytest.raises(
            ValueError, match="LoRA is not supported for Zamba2ForCausalLM"
        ):
            lora_config.verify_with_model_config(model_config)


def test_lora_allowed_for_drafter_without_lora_support():
    """Speculative decoding re-validates the config with the draft model's
    config, and drafters don't run LoRA adapters."""
    draft_config = SimpleNamespace(
        runner_type="draft",
        is_lora_supported=False,
        architecture="DeepSeekMTPModel",
        architectures=["DeepSeekMTPModel"],
        model="deepseek-ai/DeepSeek-V3",
        dtype=torch.bfloat16,
    )
    lora_config = LoRAConfig()
    lora_config.verify_with_model_config(draft_config)
    assert lora_config.lora_dtype == torch.bfloat16


@pytest.mark.parametrize("enable_tower_connector_lora", [False, True])
@pytest.mark.parametrize("cudagraph_mm_encoder", [False, True])
def test_lora_tower_connector_incompatible_with_cudagraph_mm_encoder(
    enable_tower_connector_lora: bool,
    cudagraph_mm_encoder: bool,
):
    """Tower/connector LoRA is incompatible with encoder CUDA graphs and must
    be rejected during config validation."""
    lora_config = LoRAConfig(enable_tower_connector_lora=enable_tower_connector_lora)
    compilation_config = CompilationConfig(cudagraph_mm_encoder=cudagraph_mm_encoder)
    if enable_tower_connector_lora and cudagraph_mm_encoder:
        match = (
            "`enable_tower_connector_lora` is incompatible with "
            "`cudagraph_mm_encoder=True`"
        )
        with pytest.raises(ValueError, match=match):
            lora_config.verify_with_compilation_config(compilation_config)
        with pytest.raises(ValueError, match=match):
            VllmConfig(
                lora_config=lora_config,
                compilation_config=compilation_config,
            )
    else:
        lora_config.verify_with_compilation_config(compilation_config)
        vllm_config = VllmConfig(
            lora_config=lora_config,
            compilation_config=compilation_config,
        )
        assert vllm_config.lora_config is not None
        assert (
            vllm_config.lora_config.enable_tower_connector_lora
            is enable_tower_connector_lora
        )
        assert (
            vllm_config.compilation_config.cudagraph_mm_encoder is cudagraph_mm_encoder
        )


@pytest.mark.parametrize(
    ("cache_dtype", "model_dtype", "should_raise"),
    [
        ("float16", torch.bfloat16, True),
        ("bfloat16", torch.float16, True),
        ("float16", torch.float32, True),
        ("float16", torch.float16, False),
        ("auto", torch.bfloat16, False),
        ("fp8", torch.bfloat16, False),
    ],
)
def test_mismatched_float_kv_cache_is_rejected(cache_dtype, model_dtype, should_raise):
    config = VllmConfig(cache_config=CacheConfig(cache_dtype=cache_dtype))
    config.model_config = SimpleNamespace(dtype=model_dtype)

    if should_raise:
        with pytest.raises(ValueError, match="kv_cache_dtype"):
            config._reject_mismatched_float_kv_cache()
    else:
        config._reject_mismatched_float_kv_cache()


@pytest.mark.parametrize("dcp_size", [1, 2])
def test_nvfp4_ds_mla_accepts_decode_context_parallelism(dcp_size):
    # The nvfp4_ds_mla chunked-context gather reads each rank's local context
    # from its chunk start, as fp8_ds_mla does, so DCP is supported.
    VllmConfig(
        cache_config=CacheConfig(cache_dtype="nvfp4_ds_mla"),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            decode_context_parallel_size=dcp_size,
            distributed_executor_backend="mp",
        ),
    )


_TINY_MLA = dict(
    vocab_size=1024,
    hidden_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
)


@pytest.mark.parametrize(
    ("model", "cache_dtype", "skip_layers", "draft_dtype", "fp8_prefill", "error"),
    [
        ("dense", "nvfp4", False, None, True, None),
        ("sparse", "nvfp4", False, None, False, "not supported with this MLA"),
        # A draft with another KV dtype does not exempt the target's own.
        ("sparse", "nvfp4", False, "fp8", False, "not supported with this MLA"),
        ("dense", "nvfp4_4over6", False, None, False, "not supported with this MLA"),
        ("hybrid", "nvfp4", False, None, False, None),
        ("hybrid", "nvfp4", True, None, False, "skip-layers"),
        ("dense", "nvfp4", False, "fp8", True, "FP8 prefill"),
        ("dense", "fp8", False, "nvfp4", True, "FP8 prefill"),
        ("dense", "nvfp4", False, "fp8", False, None),
        ("dense", "nvfp4", False, "auto", True, None),
    ],
)
def test_nvfp4_kv_cache_with_mla_config_checks(
    tmp_path, model, cache_dtype, skip_layers, draft_dtype, fp8_prefill, error
):
    # Plain nvfp4 is the dense-MLA layout. Sparse MLA, skip layers on hybrid
    # MLA, and an MLA draft that mixes nvfp4 and fp8 under FP8 prefill (whose
    # context workspace is typed by the target's KV dtype) fail at startup.
    from transformers import DeepseekV2Config

    from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

    hf_configs = {
        "dense": DeepseekV2Config(architectures=["DeepseekV2ForCausalLM"], **_TINY_MLA),
        "sparse": DeepseekV2Config(
            architectures=["DeepseekV2ForCausalLM"], index_topk=2048, **_TINY_MLA
        ),
        "hybrid": KimiLinearConfig(
            architectures=["KimiLinearForCausalLM"],
            linear_attn_config={"kda_layers": [1], "full_attn_layers": [2]},
            **_TINY_MLA,
        ),
    }
    model_configs = {}
    for name in {model, "dense"}:
        _write_json(tmp_path / name / "config.json", hf_configs[name].to_dict())
        model_configs[name] = ModelConfig(
            model=str(tmp_path / name), tokenizer_mode="skip", max_model_len=2048
        )

    config = VllmConfig(
        cache_config=CacheConfig(
            cache_dtype=cache_dtype,
            kv_cache_dtype_skip_layers=["0"] if skip_layers else [],
        ),
        attention_config=AttentionConfig(use_prefill_query_quantization=fp8_prefill),
        device_config=DeviceConfig(device="cpu"),
    )
    config.model_config = model_configs[model]
    if draft_dtype is not None:
        config.speculative_config = SpeculativeConfig(
            method="draft_model",
            model=str(tmp_path / "dense"),
            num_speculative_tokens=1,
            kv_cache_dtype=draft_dtype,
            target_model_config=config.model_config,
            target_parallel_config=config.parallel_config,
        )

    with pytest.raises(ValueError, match=error) if error else nullcontext():
        config.validate_nvfp4_kv_cache_with_mla()  # ty: ignore[not-callable]


@pytest.mark.parametrize(
    ("target_sparse", "draft_sparse", "error"),
    [
        # Kimi-K3.1's DSpark: a dense MLA draft on a sparse MLA target.
        (True, False, None),
        (False, True, "speculative_config.kv_cache_dtype"),
    ],
)
def test_nvfp4_mla_draft_cache_is_checked_against_the_draft(
    tmp_path, target_sparse, draft_sparse, error
):
    # Draft loaders rebuild the VllmConfig with the draft's KV dtype but keep
    # the target's model config, so an nvfp4 draft cache must be checked
    # against the draft model, not the target.
    from transformers import DeepseekV2Config

    for name, sparse in (("target", target_sparse), ("draft", draft_sparse)):
        hf_config = DeepseekV2Config(
            architectures=["DeepseekV2ForCausalLM"],
            **({"index_topk": 2048} if sparse else {}),
            **_TINY_MLA,
        )
        _write_json(tmp_path / name / "config.json", hf_config.to_dict())
    parallel_config = ParallelConfig()
    model_config = ModelConfig(
        model=str(tmp_path / "target"), tokenizer_mode="skip", max_model_len=2048
    )
    config = VllmConfig(
        model_config=model_config,
        parallel_config=parallel_config,
        cache_config=CacheConfig(cache_dtype="fp8_e4m3"),
        speculative_config=SpeculativeConfig(
            method="draft_model",
            model=str(tmp_path / "draft"),
            num_speculative_tokens=1,
            kv_cache_dtype="nvfp4",
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        ),
        device_config=DeviceConfig(device="cpu"),
    )

    with pytest.raises(ValueError, match=error) if error else nullcontext():
        config.speculative_config.apply_draft_overrides(config)


def test_per_request_spec_decode_metrics_requires_spec_decode():
    # The flag only makes sense with speculative decoding configured; enabling
    # it without --speculative-config should fail fast rather than silently
    # produce no metrics.
    for level in ("summary", "detailed"):
        with pytest.raises(ValueError, match="speculative"):
            VllmConfig(
                observability_config=ObservabilityConfig(
                    per_request_spec_decode_metrics=level
                )
            )


@pytest.fixture(
    params=[
        *(
            KVTransferConfig(kv_connector=connector, kv_role="kv_both")
            for connector in ("NixlConnector", "NixlPullConnector")
        ),
        *(
            KVTransferConfig(
                kv_connector="MultiConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "connectors": [
                        {
                            "kv_connector": connector,
                            "kv_role": "kv_both",
                        },
                        {
                            "kv_connector": "OffloadingConnector",
                            "kv_role": "kv_both",
                        },
                    ]
                },
            )
            for connector in ("NixlConnector", "NixlPullConnector")
        ),
    ],
)
def nixl_kv_transfer_config(request):
    return request.param


@pytest.mark.parametrize(
    "connector_name", ["NixlConnector", "NixlPullConnector", "NixlPushConnector"]
)
def test_nixl_connector_aliases(nixl_kv_transfer_config, connector_name):
    assert nixl_kv_transfer_config.has_connector(connector_name) == (
        connector_name != "NixlPushConnector"
    )


def test_connector_names():
    assert KVTransferConfig().connector_names() == []
    assert KVTransferConfig(
        kv_connector="NixlConnector", kv_role="kv_both"
    ).connector_names() == ["NixlConnector"]
    multi_connector_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
                {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"},
            ]
        },
    )
    assert multi_connector_config.connector_names() == [
        "NixlConnector",
        "OffloadingConnector",
    ]


@pytest.mark.parametrize("explicit_interleave", [None, 1, 8, 3, 32])
def test_pd_dcp_interleave_size_respects_explicit_settings(
    caplog, disable_log_dedup, nixl_kv_transfer_config, explicit_interleave
):
    config = VllmConfig(
        cache_config=CacheConfig(block_size=16),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            cp_kv_cache_interleave_size=(
                explicit_interleave if explicit_interleave is not None else 1
            ),
            _allow_auto_resolve_cp_interleave_size=explicit_interleave is None,
            distributed_executor_backend="mp",
        ),
        kv_transfer_config=nixl_kv_transfer_config,
    )

    kv_cache_groups = [
        KVCacheGroup(
            kv_cache_specs={
                "layer.0": AttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=128,
                    dtype=torch.float16,
                )
            },
            manager_config=FullAttentionManager.config(),
            block_size=16,
        )
    ]
    with caplog.at_level(logging.INFO):
        config.adjust_dcp_kv_cache_interleave_size(kv_cache_groups)

    assert config.parallel_config.cp_kv_cache_interleave_size == (
        16 if explicit_interleave is None else explicit_interleave
    )
    if explicit_interleave is None:
        assert "automatically adjusted from 1 to block_size 16" in caplog.text
    else:
        assert "automatically adjusted" not in caplog.text

    # Same order as the engine core: validate after the interleave is resolved.
    if explicit_interleave in (3, 32):
        with pytest.raises(AssertionError, match="divisible by"):
            config.validate_block_size()
    else:
        config.validate_block_size()


def test_kv_offloading_does_not_adjust_dcp_interleave_size():
    config = VllmConfig(
        cache_config=CacheConfig(block_size=16),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            cp_kv_cache_interleave_size=1,
            distributed_executor_backend="mp",
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
        ),
    )

    kv_cache_groups = [SimpleNamespace(block_size=16)]
    config.adjust_dcp_kv_cache_interleave_size(kv_cache_groups)

    assert config.parallel_config.cp_kv_cache_interleave_size == 1


@pytest.mark.parametrize(
    ("explicit_interleave", "with_mtp", "expected"),
    [
        (None, False, 16),
        (None, True, 1),
        (1, False, 1),
        (8, False, 8),
        ("deprecated-8", False, 8),
    ],
)
def test_moriio_dcp_interleave_size_defaults_to_block_size(
    explicit_interleave, with_mtp, expected
):
    deprecated = explicit_interleave == "deprecated-8"
    if deprecated:
        explicit_interleave = None
    config = SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MoRIIOConnector", kv_role="kv_consumer"
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            cp_kv_cache_interleave_size=explicit_interleave or 1,
            _allow_auto_resolve_cp_interleave_size=explicit_interleave is None,
            dcp_kv_cache_interleave_size=8 if deprecated else 1,
            distributed_executor_backend="mp",
        ),
        speculative_config=fake_speculative_config(method="mtp") if with_mtp else None,
    )

    # A recurrent-state group is not DCP-sharded and does not set the size.
    kv_cache_groups = [
        SimpleNamespace(block_size=16, dcp_sharded=True),
        SimpleNamespace(block_size=7, dcp_sharded=False),
    ]
    VllmConfig.adjust_dcp_kv_cache_interleave_size(config, kv_cache_groups)

    assert config.parallel_config.cp_kv_cache_interleave_size == expected


def test_empty_kv_cache_groups_preserve_dcp_interleave_size():
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            distributed_executor_backend="mp",
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector", kv_role="kv_both"
        ),
    )

    config.adjust_dcp_kv_cache_interleave_size([])

    assert config.parallel_config.cp_kv_cache_interleave_size == 1


def test_kv_offloading_does_not_skip_dcp_interleave_validation():
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=16,
            enable_prefix_caching=False,
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=2,
            max_dcp_size=2,
            cp_kv_cache_interleave_size=3,
        ),
        scheduler_config=SimpleNamespace(disable_chunked_mm_input=False),
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
        ),
    )

    with pytest.raises(AssertionError, match="divisible by"):
        VllmConfig.validate_block_size(config)


def test_nixl_dcp_check_skipped_for_submodel_config():
    # with_hf_config() builds a submodule view of the config (e.g. a
    # multimodal model's text stack) whose architecture list is empty.
    # Re-running VllmConfig validation on it is unsafe: the NIXL DCP check
    # reads use_mla, which resolves the architecture registry.
    model_config = ModelConfig("Qwen/Qwen2-VL-2B-Instruct", max_model_len=2048)
    vllm_config = VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_both",
        ),
    )
    submodel_config = vllm_config.with_hf_config(model_config.hf_text_config)
    assert submodel_config.model_config.is_submodel_config
    assert submodel_config.model_config.architectures == []
    assert submodel_config.model_config.use_mla is False


def test_nixl_accepts_dcp_smaller_than_tp(nixl_kv_transfer_config):
    """A NIXL side may shard KV over DCP groups smaller than its TP size,
    replicating it across the groups."""
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=4,
            decode_context_parallel_size=2,
            distributed_executor_backend="mp",
        ),
        kv_transfer_config=nixl_kv_transfer_config,
    )
    assert config.parallel_config.decode_context_parallel_size == 2


@pytest.mark.parametrize("connector", ["NixlConnector", "NixlPullConnector"])
def test_nixl_dcp_check_rejects_non_mla_model_with_dcp(connector):
    """Reject unsupported NIXL DCP settings before loading model weights."""
    with pytest.raises(ValidationError, match="only supported for MLA models"):
        LLM(
            model="bigcode/tiny_starcoder_py",
            max_model_len=2048,
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            distributed_executor_backend="mp",
            kv_transfer_config=KVTransferConfig(
                kv_connector=connector,
                kv_role="kv_both",
            ),
        )


def test_compile_config_repr_succeeds():
    # setup: VllmBackend mutates the config object
    config = VllmConfig()
    backend = VllmBackend(config)
    backend.configure_post_pass()

    # test that repr(config) succeeds
    val = repr(config)
    assert "VllmConfig" in val
    assert "inductor_passes" in val


@pytest.mark.parametrize(
    "monokernel, extra",
    [
        (True, {}),
        (False, {"decode_backend": "latency_specialized"}),
        (True, {"decode_backend": "latency_specialized"}),
    ],
)
def test_monokernel_and_decode_backend_are_one_switch(monokernel, extra):
    """Models read either switch, so either spelling must turn on both and
    hash the same."""
    config = VllmConfig(
        kernel_config=KernelConfig(monokernel=monokernel),
        additional_config=dict(extra),
    )
    assert config.kernel_config.monokernel
    assert isinstance(config.additional_config, dict)
    assert config.additional_config["decode_backend"] == "latency_specialized"
    assert (
        config.compile_factors()
        == VllmConfig(kernel_config=KernelConfig(monokernel=True)).compile_factors()
    )


def test_default_config_enables_neither_switch():
    config = VllmConfig()
    assert not config.kernel_config.monokernel
    assert isinstance(config.additional_config, dict)
    assert "decode_backend" not in config.additional_config


def test_monokernel_rejects_conflicting_decode_backend():
    with pytest.raises(ValueError, match="conflicts"):
        VllmConfig(
            kernel_config=KernelConfig(monokernel=True),
            additional_config={"decode_backend": "auto"},
        )


def test_v2_frontend_config_can_be_created_without_triton():
    # Start fresh so config imports observe the frontend's Triton availability.
    subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                import vllm.platforms as platforms
                from vllm.platforms.interface import UnspecifiedPlatform

                platforms._current_platform = UnspecifiedPlatform()
                platforms._current_platform.device_type = "cpu"
                import vllm.triton_utils

                vllm.triton_utils.HAS_TRITON = False
                from vllm.config import VllmConfig

                VllmConfig()
            """),
        ],
        check=True,
    )


def test_hisparse_rejects_decode_context_parallelism(monkeypatch):
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    monkeypatch.setattr(current_platform, "device_count", lambda: 2)
    with pytest.raises(ValueError, match="decode context parallelism"):
        VllmConfig(
            attention_config=AttentionConfig(hisparse_config=HiSparseConfig()),
            parallel_config=ParallelConfig(
                tensor_parallel_size=2,
                decode_context_parallel_size=2,
            ),
        )


def test_hisparse_rejects_pipeline_parallelism(monkeypatch):
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    monkeypatch.setattr(current_platform, "device_count", lambda: 2)
    with pytest.raises(ValueError, match="pipeline parallelism"):
        VllmConfig(
            attention_config=AttentionConfig(hisparse_config=HiSparseConfig()),
            parallel_config=ParallelConfig(pipeline_parallel_size=2),
        )


def test_hisparse_microbatches_only_decode_steps(monkeypatch):
    config = _hisparse_vllm_config(
        monkeypatch,
        attention_config=AttentionConfig(
            hisparse_config=HiSparseConfig(auto_total_host_mem_gib=64)
        ),
        parallel_config=ParallelConfig(
            enable_dbo=True,
            all2all_backend="deepep_low_latency",
            dbo_decode_token_threshold=8,
            dbo_prefill_token_threshold=8,
        ),
    )
    assert config.parallel_config.dbo_decode_token_threshold == 8
    assert config.parallel_config.dbo_prefill_token_threshold == sys.maxsize


def test_hisparse_rejects_full_cudagraph_mode(monkeypatch):
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    monkeypatch.setattr(current_platform, "support_static_graph_mode", lambda: True)
    with pytest.raises(ValueError, match="does not support cudagraph_mode=FULL"):
        VllmConfig(
            attention_config=AttentionConfig(hisparse_config=HiSparseConfig()),
            compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL),
        )


def test_hisparse_rejects_disabled_hybrid_kv_cache_manager(monkeypatch):
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    with pytest.raises(ValueError, match="requires the hybrid KV cache manager"):
        VllmConfig(
            kv_transfer_config=KVTransferConfig(
                kv_connector="HiSparseConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"host_pool_gib": 128},
            ),
            scheduler_config=SchedulerConfig(
                max_model_len=2048,
                is_encoder_decoder=False,
                disable_hybrid_kv_cache_manager=True,
            ),
        )


def test_hisparse_rejects_disabled_full_isl_reservation(monkeypatch):
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    with pytest.raises(ValueError, match="requires --scheduler-reserve-full-isl"):
        VllmConfig(
            attention_config=AttentionConfig(hisparse_config=HiSparseConfig()),
            scheduler_config=SchedulerConfig(
                max_model_len=2048,
                is_encoder_decoder=False,
                scheduler_reserve_full_isl=False,
            ),
        )


def test_hisparse_rejects_unsupported_platform(monkeypatch):
    monkeypatch.setattr(current_platform, "get_hisparse_backend_cls", lambda: None)
    with pytest.raises(ValueError, match="platform does not support HiSparse"):
        VllmConfig(attention_config=AttentionConfig(hisparse_config=HiSparseConfig()))


@pytest.mark.parametrize(
    "kv_transfer_config,kv_offloading_size",
    [
        (None, None),
        (
            KVTransferConfig(
                kv_connector="MultiConnector",
                kv_role="kv_consumer",
                kv_connector_extra_config={
                    "connectors": [
                        {"kv_connector": "NixlConnector", "kv_role": "kv_consumer"},
                    ]
                },
            ),
            None,
        ),
        (
            KVTransferConfig(
                kv_connector="HiSparseConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"host_pool_gib": 128},
            ),
            1,
        ),
    ],
    ids=[
        "no-connector",
        "multi-connector-without-hisparse",
        "offloading-size-replaces-hisparse",
    ],
)
def test_hisparse_requires_hisparse_connector(
    monkeypatch, kv_transfer_config, kv_offloading_size
):
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    with pytest.raises(
        ValueError, match="requires hisparse_config.auto_total_host_mem_gib"
    ):
        VllmConfig(
            attention_config=AttentionConfig(hisparse_config=HiSparseConfig()),
            cache_config=CacheConfig(kv_offloading_size=kv_offloading_size),
            kv_transfer_config=kv_transfer_config,
        )


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"host_pool_gib": 128},
        ),
        KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "OffloadingConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"cpu_bytes_to_use": 1 << 30},
                    },
                    {
                        "kv_connector": "HiSparseConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"host_pool_gib": 128},
                    },
                ]
            },
        ),
        KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_consumer"},
                    {
                        "kv_connector": "HiSparseConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"host_pool_gib": 128},
                    },
                ]
            },
        ),
    ],
    ids=["standalone", "multi-connector", "pd-decode"],
)
def test_hisparse_connector_implies_attention_config(monkeypatch, kv_transfer_config):
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    config = VllmConfig(
        kv_transfer_config=kv_transfer_config,
        # Skip the HMA auto-detect block: it imports the connector class,
        # which pulls the platform's compiled attention extensions.
        scheduler_config=SchedulerConfig(
            max_model_len=2048,
            is_encoder_decoder=False,
            disable_hybrid_kv_cache_manager=False,
        ),
    )
    assert isinstance(config.attention_config.hisparse_config, HiSparseConfig)


def _hisparse_vllm_config(monkeypatch, **kwargs) -> VllmConfig:
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    return VllmConfig(
        scheduler_config=SchedulerConfig(
            max_model_len=2048,
            is_encoder_decoder=False,
            disable_hybrid_kv_cache_manager=False,
        ),
        **kwargs,
    )


@pytest.mark.parametrize(
    "enable_prefix_caching,connectors",
    [
        (True, ["HiSparseConnector", "OffloadingConnector"]),
        (False, ["HiSparseConnector"]),
    ],
)
def test_hisparse_auto_total_host_mem_gib_builds_connectors(
    monkeypatch, enable_prefix_caching, connectors
):
    config = _hisparse_vllm_config(
        monkeypatch,
        attention_config=AttentionConfig(
            hisparse_config=HiSparseConfig(auto_total_host_mem_gib=64)
        ),
        cache_config=CacheConfig(enable_prefix_caching=enable_prefix_caching),
    )

    built = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    assert [c["kv_connector"] for c in built] == connectors
    assert built[0]["kv_connector_extra_config"] == {"host_pool_gib": 64}


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"backends": ["UCX"]},
        ),
        KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "NixlConnector",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {"backends": ["UCX"]},
                    }
                ]
            },
        ),
    ],
    ids=["single", "multi-connector"],
)
def test_hisparse_auto_total_host_mem_gib_composes_with_pd_connector(
    monkeypatch, kv_transfer_config
):
    config = _hisparse_vllm_config(
        monkeypatch,
        attention_config=AttentionConfig(
            hisparse_config=HiSparseConfig(auto_total_host_mem_gib=64)
        ),
        kv_transfer_config=kv_transfer_config,
    )

    kv_transfer_config = config.kv_transfer_config
    built = kv_transfer_config.kv_connector_extra_config["connectors"]
    assert kv_transfer_config.kv_connector == "MultiConnector"
    assert kv_transfer_config.kv_connector_module_path is None
    assert kv_transfer_config.kv_role == "kv_consumer"
    assert [c["kv_connector"] for c in built] == [
        "NixlConnector",
        "HiSparseConnector",
        "OffloadingConnector",
    ]
    assert built[0]["kv_role"] == "kv_consumer"
    assert built[0]["kv_connector_extra_config"] == {"backends": ["UCX"]}


@pytest.mark.parametrize(
    "kv_connector,extra_config",
    [
        ("HiSparseConnector", {"host_pool_gib": 128}),
        ("OffloadingConnector", {"cpu_bytes_to_use": 1 << 30}),
    ],
)
def test_hisparse_auto_total_host_mem_gib_rejects_configured_hisparse_or_offload(
    monkeypatch, kv_connector, extra_config
):
    with pytest.raises(ValueError, match="adds HiSparse's connectors itself"):
        _hisparse_vllm_config(
            monkeypatch,
            attention_config=AttentionConfig(
                hisparse_config=HiSparseConfig(auto_total_host_mem_gib=64)
            ),
            kv_transfer_config=KVTransferConfig(
                kv_connector=kv_connector,
                kv_role="kv_both",
                kv_connector_extra_config=extra_config,
            ),
        )


def test_hisparse_explicit_config_without_indexer_offload_warns(
    monkeypatch, caplog_vllm
):
    kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"host_pool_gib": 128},
    )
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        config = _hisparse_vllm_config(
            monkeypatch, kv_transfer_config=kv_transfer_config
        )

    assert config.kv_transfer_config.kv_connector == "HiSparseConnector"
    assert "nothing offloads its indexer cache" in caplog_vllm.text


def test_hisparse_connector_preserves_explicit_attention_config(monkeypatch):
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    config = VllmConfig(
        attention_config=AttentionConfig(
            hisparse_config=HiSparseConfig(device_buffer_size=512)
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"host_pool_gib": 128},
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=2048,
            is_encoder_decoder=False,
            disable_hybrid_kv_cache_manager=False,
        ),
    )
    assert config.attention_config.hisparse_config is not None
    assert config.attention_config.hisparse_config.device_buffer_size == 512


def test_hisparse_connector_with_unsupported_platform_rejected(monkeypatch):
    monkeypatch.setattr(current_platform, "get_hisparse_backend_cls", lambda: None)
    with pytest.raises(ValueError, match="platform does not support HiSparse"):
        VllmConfig(
            kv_transfer_config=KVTransferConfig(
                kv_connector="HiSparseConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"host_pool_gib": 128},
            )
        )


def test_no_hisparse_connector_keeps_attention_config_unset(monkeypatch):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    config = VllmConfig(
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector", kv_role="kv_both"
        )
    )
    assert config.attention_config.hisparse_config is None


def test_rocm_breakable_cudagraph_architecture_defaults(monkeypatch):
    """ROCm enables breakable cudagraphs for supported DSA architectures
    while keeping DeepseekV32ForCausalLM excluded by default."""
    from vllm.config.vllm import default_breakable_cudagraph_architectures
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    # The lookup is lru_cached against a fixed platform.
    default_breakable_cudagraph_architectures.cache_clear()
    try:
        breakable_architectures = default_breakable_cudagraph_architectures()
        assert "DeepseekV32ForCausalLM" not in breakable_architectures
        assert "DeepseekV32MTPModel" in breakable_architectures
        assert "GlmMoeDsaForCausalLM" in breakable_architectures
        # V4.1 cannot torch.compile and the ROCm sparse SWA backend only
        # supports uniform-batch CUDA graphs, so it must opt in or the
        # default FULL_AND_PIECEWISE serve path cannot start.
        assert "DeepseekV41ForCausalLM" in breakable_architectures
    finally:
        default_breakable_cudagraph_architectures.cache_clear()


@pytest.mark.parametrize(
    ("model", "architecture"),
    [
        ("nvidia/GLM-5.2-NVFP4", "GlmMoeDsaForCausalLM"),
        ("zai-org/GLM-5.2-FP8", "GlmMoeDsaForCausalLM"),
        ("nvidia/DeepSeek-V3.2-NVFP4", "DeepseekV32ForCausalLM"),
    ],
)
@pytest.mark.parametrize("with_mtp", [False, True], ids=["no-mtp", "mtp"])
def test_dsa_models_default_to_breakable_cudagraph(
    monkeypatch, model, architecture, with_mtp
):
    from vllm.compilation.breakable_cudagraph import (
        is_breakable_cudagraph_enabled,
    )
    from vllm.config.vllm import default_breakable_cudagraph_architectures
    from vllm.platforms import current_platform

    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    default_breakable_cudagraph_architectures.cache_clear()

    model_config = SimpleNamespace(
        model=model,
        architectures=[architecture],
        runner_type="generate",
        is_moe=True,
        is_hybrid=False,
        is_attention_free=False,
        is_diffusion=False,
    )
    config = SimpleNamespace(
        model_config=model_config,
        attention_config=AttentionConfig(),
        speculative_config=fake_speculative_config(method="mtp") if with_mtp else None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
    )
    config._uses_breakable_cudagraph_by_default = lambda: (
        VllmConfig._uses_breakable_cudagraph_by_default(config)
    )

    try:
        assert VllmConfig._maybe_enable_breakable_cudagraph(config)
        assert is_breakable_cudagraph_enabled(config.compilation_config)
        assert "VLLM_USE_BREAKABLE_CUDAGRAPH" not in os.environ
        assert config.compilation_config.mode == CompilationMode.NONE
        assert config.compilation_config.cudagraph_mode.has_piecewise_cudagraphs()
    finally:
        default_breakable_cudagraph_architectures.cache_clear()


@pytest.mark.parametrize(
    ("architecture", "platform", "expected"),
    [
        ("DeepseekV32ForCausalLM", "cuda", True),
        ("DeepseekV32ForCausalLM", "rocm", False),
        ("DeepseekV32MTPModel", "cuda", True),
        ("DeepseekV32MTPModel", "rocm", True),
        ("GlmMoeDsaForCausalLM", "cuda", True),
        ("GlmMoeDsaForCausalLM", "rocm", True),
        ("BailingMoeV3ForCausalLM", "cuda", True),
        ("BailingMoeV3ForCausalLM", "rocm", True),
        ("BailingMoeV3ForCausalLM", "cpu", False),
        ("BailingMoeV3VLForConditionalGeneration", "cuda", True),
        ("BailingMoeV3VLForConditionalGeneration", "rocm", True),
        ("BailingMoeV3VLForConditionalGeneration", "cpu", False),
        ("BailingMoeV3MTPModel", "cuda", True),
        ("BailingMoeV3MTPModel", "rocm", True),
        ("BailingMoeV3MTPModel", "cpu", False),
        ("Glm5NextForCausalLM", "cuda", True),
        ("Glm5NextForConditionalGeneration", "cuda", True),
        ("Glm5NextMTPModel", "cuda", True),
        ("Qwen4ExpForCausalLM", "cuda", True),
        ("Qwen4ExpForCausalLM", "rocm", True),
        ("Qwen4ExpForConditionalGeneration", "cuda", True),
        ("Qwen4ExpForConditionalGeneration", "rocm", True),
        ("Qwen4MoeForConditionalGeneration", "cuda", True),
        ("Qwen4MoeForConditionalGeneration", "rocm", True),
        ("Qwen4ExpMTP", "cuda", True),
        ("Qwen4ExpMTP", "rocm", True),
        ("Qwen3_5ForConditionalGeneration", "rocm", True),
        # CPU captures no CUDA graphs; BCG only disables torch.compile.
        ("DeepseekV32ForCausalLM", "cpu", False),
        ("Qwen4ExpForCausalLM", "cpu", False),
        ("Qwen4MoeForConditionalGeneration", "cpu", False),
        ("Qwen4ExpMTP", "cpu", False),
        ("Qwen3_5ForConditionalGeneration", "cpu", False),
    ],
)
def test_breakable_cudagraph_platform_default(
    monkeypatch, architecture, platform, expected
):
    from vllm.config.vllm import default_breakable_cudagraph_architectures
    from vllm.platforms import current_platform

    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    for name in ("cuda", "rocm", "xpu", "cpu"):
        monkeypatch.setattr(
            current_platform, f"is_{name}", lambda n=name: n == platform
        )
    default_breakable_cudagraph_architectures.cache_clear()
    config = SimpleNamespace(
        model_config=SimpleNamespace(architectures=[architecture]),
        compilation_config=CompilationConfig(),
    )
    config._uses_breakable_cudagraph_by_default = lambda: (
        VllmConfig._uses_breakable_cudagraph_by_default(config)
    )

    try:
        assert VllmConfig._maybe_enable_breakable_cudagraph(config) is expected
        assert config.compilation_config.use_breakable_cudagraph is expected
        if expected:
            assert config.compilation_config.mode == CompilationMode.NONE
        assert "VLLM_USE_BREAKABLE_CUDAGRAPH" not in os.environ
    finally:
        default_breakable_cudagraph_architectures.cache_clear()


@pytest.mark.parametrize(
    "case,hidden,heads,intermediate,tp,expected",
    [
        ("bf16", 2048, (16, 8), 6144, 1, True),
        ("bi-off", 2048, (16, 8), 6144, 1, False),
        ("opt-out", 2048, (16, 8), 6144, 1, False),
        ("eager", 2048, (16, 8), 6144, 1, False),
        ("fp16", 2048, (16, 8), 6144, 1, False),
        ("quantized", 2048, (16, 8), 6144, 1, False),
        ("mxfp4", 2048, (16, 8), 6144, 1, False),
        ("gpt_oss_mxfp4", 2048, (16, 8), 6144, 1, True),
        ("qcfg-linear", 2048, (16, 8), 6144, 1, False),
        ("qcfg-linear-args", 2048, (16, 8), 6144, 1, False),
        ("qcfg-targets", 2048, (16, 8), 6144, 1, False),
        ("qcfg-moe", 2048, (16, 8), 6144, 1, True),
        ("untuned", 4096, (32, 32), 11008, 1, False),
        ("hopper-untuned", 4096, (32, 32), 11008, 1, True),
        ("tp4-tuned", 4096, (8, 2), 12288, 4, True),
        ("list-intermediate", 2048, (16, 8), [2048, 4096], 1, False),
        ("no-table", 2048, None, 6144, 1, False),
    ],
)
def test_batch_invariant_breakable_cudagraph(
    monkeypatch, case, hidden, heads, intermediate, tp, expected
):
    from vllm.config.vllm import default_breakable_cudagraph_architectures
    from vllm.model_executor.determinism import batch_invariant_configs as bi_configs

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0" if case == "bi-off" else "1")
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    if case == "opt-out":
        monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    table = None if case == "no-table" else {(12288, 2048): None, (6144, 4096): None}
    monkeypatch.setattr(current_platform, "get_device_capability", lambda: None)
    family = "hopper" if case == "hopper-untuned" else "test"
    monkeypatch.setattr(bi_configs, "_get_tuned_matmul_arch_family", lambda cap: family)
    monkeypatch.setattr(
        bi_configs,
        "_BATCH_INVARIANT_MATMUL_TUNED_CONFIGS",
        {family: table} if table else {},
    )
    default_breakable_cudagraph_architectures.cache_clear()
    config = object.__new__(VllmConfig)
    config.model_config = SimpleNamespace(
        architectures=["Qwen3ForCausalLM"],
        enforce_eager=case == "eager",
        dtype=torch.float16 if case == "fp16" else torch.bfloat16,
        quantization={
            "quantized": "fp8",
            "mxfp4": "mxfp4",
            "gpt_oss_mxfp4": "gpt_oss_mxfp4",
        }.get(case),
        quantization_config={
            "qcfg-linear": {"linear": "fp8_per_tensor"},
            "qcfg-linear-args": QuantizationConfigArgs(linear="fp8_per_tensor"),
            "qcfg-targets": {"targets": {"re:.*qkv_proj": "fp8_per_tensor"}},
            "qcfg-moe": {"moe": "fp8_per_tensor"},
        }.get(case),
        hf_text_config=SimpleNamespace(intermediate_size=intermediate),
        get_hidden_size=lambda: hidden,
        get_head_size=lambda: 128,
        get_num_attention_heads=lambda pc: heads[0],
        get_num_kv_heads=lambda pc: heads[1],
    )
    config.parallel_config = SimpleNamespace(tensor_parallel_size=tp)
    config.compilation_config = CompilationConfig()
    try:
        assert config._maybe_enable_breakable_cudagraph() is expected
        assert config.compilation_config.use_breakable_cudagraph is expected
        if expected:
            assert config.compilation_config.mode == CompilationMode.NONE
    finally:
        default_breakable_cudagraph_architectures.cache_clear()


def _breakable_resolution_stub(architecture: str):
    config = SimpleNamespace(
        model_config=SimpleNamespace(architectures=[architecture]),
        compilation_config=CompilationConfig(),
    )
    config._uses_breakable_cudagraph_by_default = lambda: (
        VllmConfig._uses_breakable_cudagraph_by_default(config)
    )
    return config


def test_breakable_cudagraph_resolution_is_per_config(monkeypatch):
    """Resolving breakable CUDA graphs for one model must not set
    VLLM_USE_BREAKABLE_CUDAGRAPH process-wide or affect later configs."""
    from vllm.config.vllm import default_breakable_cudagraph_architectures

    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    default_breakable_cudagraph_architectures.cache_clear()

    try:
        qwen35 = _breakable_resolution_stub("Qwen3_5ForCausalLM")
        assert VllmConfig._maybe_enable_breakable_cudagraph(qwen35) is True
        assert qwen35.compilation_config.use_breakable_cudagraph is True
        assert qwen35.compilation_config.mode == CompilationMode.NONE
        assert "VLLM_USE_BREAKABLE_CUDAGRAPH" not in os.environ

        # A later config for a compiled-by-default model is unaffected.
        qwen25_vl = _breakable_resolution_stub("Qwen2_5_VLForConditionalGeneration")
        assert VllmConfig._maybe_enable_breakable_cudagraph(qwen25_vl) is False
        assert qwen25_vl.compilation_config.use_breakable_cudagraph is False
        assert is_runtime_default(qwen25_vl.compilation_config.mode)
    finally:
        default_breakable_cudagraph_architectures.cache_clear()


@pytest.mark.parametrize(
    ("architecture", "env_value", "expected"),
    [
        # Explicit opt-out wins over the breakable-by-default architecture.
        ("Qwen3_5ForCausalLM", "0", False),
        ("Qwen3_5ForCausalLM", "1", True),
        # Explicit opt-in enables breakable graphs for any architecture.
        ("Qwen2_5_VLForConditionalGeneration", "1", True),
        ("Qwen2_5_VLForConditionalGeneration", "0", False),
    ],
)
def test_breakable_cudagraph_env_override(
    monkeypatch, architecture, env_value, expected
):
    from vllm.config.vllm import default_breakable_cudagraph_architectures

    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", env_value)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    default_breakable_cudagraph_architectures.cache_clear()

    try:
        config = _breakable_resolution_stub(architecture)
        assert VllmConfig._maybe_enable_breakable_cudagraph(config) is expected
        assert config.compilation_config.use_breakable_cudagraph is expected
        if expected:
            assert config.compilation_config.mode == CompilationMode.NONE
    finally:
        default_breakable_cudagraph_architectures.cache_clear()


@pytest.mark.parametrize(
    ("model_type", "expected_architecture"),
    [
        ("deepseek_v32", "DeepseekV32MTPModel"),
        ("glm_moe_dsa", "DeepseekV32MTPModel"),
        ("deepseek_v3", "DeepSeekMTPModel"),
    ],
)
def test_dsa_models_select_matching_mtp(model_type, expected_architecture):
    from transformers import PreTrainedConfig

    hf_config = PreTrainedConfig(
        architectures=["DeepseekV32ForCausalLM"],
        num_nextn_predict_layers=1,
    )
    hf_config.model_type = model_type

    SpeculativeConfig.hf_config_override(hf_config)

    assert hf_config.architectures == [expected_architecture]


@pytest.mark.parametrize(
    "method", ["extract_hidden_states", "ngram", "ngram_gpu", "suffix"]
)
def test_model_runner_supports_speculative_method(method):
    config = VllmConfig()
    config.speculative_config = cast(
        SpeculativeConfig,
        fake_speculative_config(
            method=method,
            enable_adaptive_verification=False,
        ),
    )

    assert config._get_model_runner_unsupported_features() == []


def test_suffix_config_defaults():
    config = SpeculativeConfig(method="suffix")
    assert config.num_speculative_tokens == 8
    shallow = SpeculativeConfig(method="suffix", suffix_decoding_max_tree_depth=4)
    assert shallow.num_speculative_tokens == 4
    with pytest.raises(ValueError, match="suffix_decoding_corpus_tokens"):
        SpeculativeConfig(method="suffix", suffix_decoding_corpus_tokens=-1)


def test_model_runner_supports_custom_logits_processors():
    config = VllmConfig()
    config.model_config = cast(
        ModelConfig, SimpleNamespace(logits_processors=["a.b:C"])
    )

    assert config._get_model_runner_unsupported_features() == []


def test_resolve_cudagraph_mode_keeps_spec_decode_sizes():
    compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        cudagraph_capture_sizes=list(range(1, 17)),
    )
    compilation_config.max_cudagraph_capture_size = 16
    compilation_config.post_init_cudagraph_sizes()

    cudagraph_mode = compilation_config.resolve_cudagraph_mode_and_sizes(
        AttentionCGSupport.ALWAYS,
        "FakeAttentionBackend",
        uniform_decode_query_len=4,
    )

    assert cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE
    assert compilation_config.cudagraph_capture_sizes == list(range(1, 17))


@pytest.mark.parametrize(
    ("mode", "piecewise_capture_available", "attention_support", "expected"),
    [
        ("PIECEWISE", False, "ALWAYS", "NONE"),
        ("FULL_AND_PIECEWISE", False, "ALWAYS", "FULL_DECODE_ONLY"),
        ("FULL_DECODE_ONLY", False, "ALWAYS", "FULL_DECODE_ONLY"),
        ("FULL_DECODE_ONLY", False, "NEVER", "NONE"),
        ("FULL_AND_PIECEWISE", True, "UNIFORM_BATCH", "FULL_AND_PIECEWISE"),
        ("FULL", True, "UNIFORM_BATCH", "FULL_DECODE_ONLY"),
    ],
)
def test_resolve_cudagraph_mode_uses_loaded_piecewise_provider(
    mode, piecewise_capture_available, attention_support, expected
):
    compilation_config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=CUDAGraphMode[mode],
        use_inductor_graph_partition=True,
    )

    resolved = compilation_config.resolve_cudagraph_mode_and_sizes(
        AttentionCGSupport[attention_support],
        "FakeAttentionBackend",
        piecewise_capture_available=piecewise_capture_available,
    )

    assert resolved.name == expected
    assert compilation_config.cudagraph_mode == resolved


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA graph support"
)
@pytest.mark.parametrize(
    "engine_kwargs",
    [
        {"runner": "pooling", "convert": "embed"},
        pytest.param(
            {"prefill_context_parallel_size": 2, "tensor_parallel_size": 2},
            marks=pytest.mark.skipif(
                not current_platform.is_rocm(), reason="ROCm PCP graph restriction"
            ),
        ),
    ],
)
def test_late_piecewise_restrictions_without_compilation(monkeypatch, engine_kwargs):
    """Late compatibility overrides must not restore unavailable piecewise graphs."""
    from vllm.engine.arg_utils import EngineArgs

    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    config = EngineArgs(
        model="facebook/opt-125m",
        compilation_config=CompilationConfig(mode=CompilationMode.NONE),
        **engine_kwargs,
    ).create_engine_config()

    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert config.compilation_config.cudagraph_capture_sizes == []
    assert config.compilation_config.max_cudagraph_capture_size == 0


def test_resolve_cudagraph_mode_skips_mamba_block_check_while_profiling():
    """Cudagraph memory profiling uses a minimal KV cache, so the Mamba
    block-count guard must only fire for the real cache sizing."""
    kv_cache_config = SimpleNamespace(has_mamba_layers=True, num_blocks=4)

    compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
    )
    with pytest.raises(ValueError, match="exceeds available Mamba cache blocks"):
        compilation_config.resolve_cudagraph_mode_and_sizes(
            AttentionCGSupport.ALWAYS,
            "FakeAttentionBackend",
            uniform_decode_query_len=1,
            kv_cache_config=kv_cache_config,
            max_num_reqs=256,
        )

    compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
    )
    cudagraph_mode = compilation_config.resolve_cudagraph_mode_and_sizes(
        AttentionCGSupport.ALWAYS,
        "FakeAttentionBackend",
        uniform_decode_query_len=1,
        kv_cache_config=kv_cache_config,
        max_num_reqs=256,
        is_profiling=True,
    )
    assert cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE


@pytest.mark.parametrize(
    ("graph_mode", "should_raise"),
    [
        (CUDAGraphMode.FULL_DECODE_ONLY, False),
        (CUDAGraphMode.FULL_AND_PIECEWISE, False),
        (CUDAGraphMode.NONE, True),
        (CUDAGraphMode.PIECEWISE, True),
    ],
)
def test_adaptive_verification_requires_full_cudagraphs(graph_mode, should_raise):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(enable_adaptive_verification=True),
        lora_config=None,
        compilation_config=CompilationConfig(cudagraph_mode=graph_mode),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )

    if should_raise:
        with pytest.raises(ValueError, match="requires full CUDA graphs"):
            VllmConfig._validate_adaptive_verification(config)
    else:
        VllmConfig._validate_adaptive_verification(config)


def test_batch_sharded_sampling_rejects_return_sampling_mask():
    """The batch-sharded gather drops sampling masks, so the combination must
    fail loudly instead of returning `sampling_mask=None`."""
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_batch_sharded_sampling=True, tensor_parallel_size=2
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        model_config=SimpleNamespace(max_logprobs=20, return_sampling_mask=True),
        speculative_config=None,
        lora_config=None,
    )

    with pytest.raises(ValueError, match="sampling masks"):
        VllmConfig._validate_batch_sharded_sampling(config)


@pytest.mark.parametrize("target_modules", [None, ["o_proj"]])
def test_batch_sharded_sampling_allows_lora_without_lm_head_target(target_modules):
    lora_config = LoRAConfig(
        target_modules=target_modules,
        enable_embedding_modules=target_modules is not None,
    )
    lora_config.verify_with_parallel_config(
        ParallelConfig(enable_batch_sharded_sampling=True)
    )


@pytest.mark.skip_global_cleanup
def test_with_hf_config_populates_missing_architectures_from_causal_lm_mapping(
    monkeypatch,
):
    monkeypatch.setattr(
        vllm_config_module,
        "replace",
        lambda self, **kwargs: SimpleNamespace(**kwargs),
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            is_multimodal_model=False,
            hf_config=SimpleNamespace(),
            get_model_arch_config=lambda: "arch-config",
        )
    )
    hf_config = SimpleNamespace(model_type="mistral", architectures=None)

    updated = VllmConfig.with_hf_config(cfg, hf_config)

    assert updated.model_config.hf_config.architectures == ["MistralForCausalLM"]
    assert hf_config.architectures is None


@pytest.mark.skip_global_cleanup
def test_with_hf_config_preserves_explicit_architectures_override(monkeypatch):
    monkeypatch.setattr(
        vllm_config_module,
        "replace",
        lambda self, **kwargs: SimpleNamespace(**kwargs),
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            is_multimodal_model=False,
            hf_config=SimpleNamespace(),
            get_model_arch_config=lambda: "arch-config",
        )
    )
    hf_config = SimpleNamespace(model_type="mistral", architectures=None)

    updated = VllmConfig.with_hf_config(
        cfg,
        hf_config,
        architectures=["Ministral3ForCausalLM"],
    )

    assert updated.model_config.hf_config.architectures == ["Ministral3ForCausalLM"]


@pytest.mark.skip_global_cleanup
def test_with_hf_config_leaves_unknown_model_type_without_architectures(
    monkeypatch,
):
    monkeypatch.setattr(
        vllm_config_module,
        "replace",
        lambda self, **kwargs: SimpleNamespace(**kwargs),
    )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            is_multimodal_model=False,
            hf_config=SimpleNamespace(),
            get_model_arch_config=lambda: "arch-config",
        )
    )
    hf_config = SimpleNamespace(
        model_type="not_a_real_model",
        architectures=None,
    )

    updated = VllmConfig.with_hf_config(cfg, hf_config)

    assert updated.model_config.hf_config.architectures is None


@pytest.mark.parametrize(
    "checkpoint_tensors,tied",
    [
        # The checkpoint has an lm_head of its own, so it must win over the config
        (["model.embed_tokens.weight", "lm_head.weight"], False),
        (["model.embed_tokens.weight"], True),
        # Contents unknown (not safetensors), so the config must be left alone
        ([], True),
    ],
)
def test_maybe_untie_word_embeddings(tmp_path, checkpoint_tensors, tied):
    import torch
    from safetensors.torch import save_file

    if checkpoint_tensors:
        save_file(
            {name: torch.zeros(2, 2) for name in checkpoint_tensors},
            tmp_path / "model.safetensors",
        )

    text_config = SimpleNamespace(tie_word_embeddings=True)
    model_config = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        hf_config=SimpleNamespace(
            tie_word_embeddings=True,
            get_text_config=lambda: text_config,
        ),
        word_embeddings_untied_by_checkpoint=False,
    )

    ModelConfig.maybe_untie_word_embeddings(model_config)

    # Both levels must agree, since different callers read different ones
    assert model_config.hf_config.tie_word_embeddings is tied
    assert text_config.tie_word_embeddings is tied
    assert model_config.word_embeddings_untied_by_checkpoint is not tied


def test_async_scheduling_with_pipeline_parallelism_is_allowed():
    cfg = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_model_len=8192,
            is_encoder_decoder=False,
            async_scheduling=True,
        ),
        parallel_config=ParallelConfig(
            pipeline_parallel_size=2,
            distributed_executor_backend="mp",
            nnodes=2,
        ),
    )
    assert cfg.scheduler_config.async_scheduling is True


@pytest.mark.parametrize(
    ("pp", "depth", "expected"), [(1, 2, 2), (1, 6, 6), (2, 2, 3), (2, 4, 5)]
)
def test_async_scheduling_depth_sets_concurrent_batches(pp, depth, expected):
    """Async scheduling keeps `async_scheduling_depth` steps in flight, plus one
    per extra pipeline stage; the default depth 2 keeps the previous count."""
    cfg = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_model_len=8192,
            is_encoder_decoder=False,
            async_scheduling=True,
            async_scheduling_depth=depth,
        ),
        parallel_config=ParallelConfig(
            pipeline_parallel_size=pp,
            distributed_executor_backend="mp",
            nnodes=pp,
        ),
    )
    assert cfg.max_concurrent_batches == expected


def test_async_scheduling_depth_below_two_is_rejected():
    with pytest.raises(ValidationError):
        SchedulerConfig(
            max_model_len=8192, is_encoder_decoder=False, async_scheduling_depth=1
        )


def test_data_parallel_rpc_port_has_fixed_default():
    assert ParallelConfig().data_parallel_rpc_port == 29550


def test_all2all_backend_has_portable_default():
    assert ParallelConfig().all2all_backend == "allgather_reducescatter"


def _pretend_cuda_host(monkeypatch, cpu_arch, capability) -> None:
    # Import modules with import-time platform probes before faking CUDA, so
    # they never query CUDA-only `_C` ops missing from non-CUDA builds.
    import vllm.model_executor.layers.quantization.online.base  # noqa: F401

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(current_platform, "get_cpu_architecture", lambda: cpu_arch)
    # `is_device_capability_family` is a classmethod, so it reads the capability
    # off the class rather than the instance patched above.
    monkeypatch.setattr(
        type(current_platform),
        "get_device_capability",
        staticmethod(
            lambda device_id=0: DeviceCapability(
                major=capability[0], minor=capability[1]
            )
        ),
    )


def _clear_platform_probes() -> None:
    from vllm.config.parallel import _is_gb200_gb300_or_vr200, _is_hgx_b200_or_b300

    _is_gb200_gb300_or_vr200.cache_clear()
    _is_hgx_b200_or_b300.cache_clear()


def _parallel_config(**kwargs) -> ParallelConfig:
    """ParallelConfig with the executor pinned, so that multi-rank configs do
    not reach the platform probe that picks one for us."""
    kwargs.setdefault("distributed_executor_backend", "mp")
    return ParallelConfig(**kwargs)


def _group_config(*, tp=None, pcp=None, dcp=None, model_pcp=1, model_dcp=1):
    return _parallel_config(
        tensor_parallel_size=4,
        prefill_context_parallel_size=model_pcp,
        decode_context_parallel_size=model_dcp,
        tensor_parallel_group_sizes=tp or {},
        prefill_context_parallel_group_sizes=pcp or {},
        decode_context_parallel_group_sizes=dcp or {},
    )


def test_deprecated_dcp_q_replicate(monkeypatch, tmp_path):
    """The environment wins, and models that never replicated queries ignore it."""

    def q_sizes(hf_config, replicate=None):
        path = tmp_path / hf_config.model_type
        hf_config.save_pretrained(path)
        config = VllmConfig(
            model_config=ModelConfig(str(path), skip_tokenizer_init=True),
            parallel_config=_parallel_config(
                tensor_parallel_size=4,
                decode_context_parallel_size=2,
                dcp_q_replicate=replicate,
            ),
        )
        return config.parallel_config.tensor_parallel_group_sizes

    deepseek = DeepseekV3Config(architectures=["DeepseekV3ForCausalLM"])
    monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    assert q_sizes(deepseek, True) == {"q_proj": 2}
    monkeypatch.setenv("VLLM_DCP_Q_REPLICATE", "0")
    assert q_sizes(deepseek, True) == {"q_proj": 4}
    monkeypatch.setenv("VLLM_DCP_Q_REPLICATE", "1")
    gemma = Gemma2Config(architectures=["Gemma2ForCausalLM"], num_key_value_heads=1)
    assert q_sizes(gemma) == {}


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@pytest.mark.parametrize(
    "dcp, groups, shard_q, expected",
    [
        (1, {}, {}, {"attention": 4}),
        (4, {}, {}, {"attention": 4}),
        (2, {}, {}, {}),
        # The deprecated settings only fill in the sizes that are unset.
        (1, {}, {"mode": "fuse_sp"}, {"attention": 4, "q_proj": 4}),
        (1, {"attention": 2}, {"mode": "fuse_sp"}, {"attention": 2}),
        (1, {}, {"mode": "fuse_sp", "enabled": False}, {}),
    ],
)
def test_shardq_group_defaults(dcp, groups, shard_q, expected):
    config = VllmConfig(
        model_config=ModelConfig(
            hf_overrides={
                "architectures": ["DeepseekV32ForCausalLM"],
                "num_key_value_heads": 1,
                "num_experts": 8,
                "index_topk": 2048,
            }
        ),
        parallel_config=_parallel_config(
            tensor_parallel_size=4,
            data_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            decode_context_parallel_size=dcp,
            prefill_context_parallel_group_sizes=groups,
        ),
        attention_config=AttentionConfig(
            sparse_mla_shard_q=shard_q.get("enabled"),
            sparse_mla_shard_q_mode=shard_q.get("mode"),
        ),
    )
    assert config.parallel_config.prefill_context_parallel_group_sizes == expected


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")
@pytest.mark.parametrize(
    "sizes",
    [{"pcp": {"q_proj": 2}}, {"pcp": {"q_proj": 4}, "dcp": {"indexer": 4}}],
    ids=["not equal to tp", "with dcp"],
)
def test_unsupported_q_proj_pcp_fails(sizes):
    with pytest.raises(ValueError, match="-pcp.q_proj requires"):
        create_test_vllm_config(parallel_config=_group_config(**sizes))


@pytest.mark.parametrize(
    "sizes, group, expected",
    [
        ({"model_dcp": 4}, "attention", (1, 1, 4)),
        ({"tp": {"q_proj": 2}, "model_dcp": 2}, "q_proj", (2, 1, 2)),
        ({"tp": {"q_proj": 2}, "model_dcp": 2}, "indexer", (2, 1, 2)),
        ({"dcp": {"indexer": 4}}, "indexer", (4, 1, 4)),
        ({"dcp": {"attention": 4, "attention.indexer": 1}}, "indexer", (1, 1, 1)),
        ({"pcp": {"attention": 4}}, "attention", (1, 4, 1)),
        ({"tp": {"attention": 2}}, "attention", (2, 2, 1)),
        ({"tp": {"attention": 1}, "pcp": {"q_proj": 4}}, "attention", (1, 4, 1)),
        ({"pcp": {"attention": 4}}, "indexer", (1, 1, 1)),
    ],
)
def test_parallel_group_sizes_override_model_wide_sizes(sizes, group, expected):
    config = _group_config(**sizes)
    assert config.for_group(ParallelGroup(group)) == GroupParallelConfig(*expected)
    assert config.world_size == 4


@pytest.mark.parametrize(
    ("sizes", "error"),
    [
        ({"tp": {"q_proj": 3}}, "tp.q_proj=3"),
        ({"tp": {"q_proj": 2}, "model_pcp": 2, "model_dcp": 2}, "tp.q_proj=2"),
        ({"dcp": {"indexer": 4}, "model_dcp": 2}, "same DCP size"),
        ({"dcp": {"indexer": 3}}, "divisible"),
        ({"pcp": {"attention": 3}}, "pcp.attention=3 must divide tp=4"),
        ({"pcp": {"attention": 4}, "model_pcp": 2}, "requires pcp=1"),
        ({"tp": {"attention": 1}, "pcp": {"attention": 2}}, "must equal tp"),
    ],
)
def test_parallel_group_sizes_validation(sizes, error):
    with pytest.raises(ValueError, match=error):
        _group_config(**sizes)


@pytest.fixture
def one_sided_capable_host(monkeypatch):
    """A GB200 host with FlashInfer present, i.e. everything but the EP group."""
    _pretend_cuda_host(monkeypatch, CpuArchEnum.ARM, (10, 0))
    monkeypatch.setattr(
        "vllm.utils.flashinfer.has_flashinfer_nvlink_one_sided", lambda: True
    )
    _clear_platform_probes()
    yield
    _clear_platform_probes()


@pytest.fixture(params=[(10, 0), (10, 3)], ids=["b200", "b300"])
def hgx_host(monkeypatch, request):
    """An x86 HGX B200 or B300 host with FlashInfer present."""
    _pretend_cuda_host(monkeypatch, CpuArchEnum.X86, request.param)
    monkeypatch.setattr(
        "vllm.utils.flashinfer.has_flashinfer_nvlink_one_sided", lambda: True
    )
    _clear_platform_probes()
    yield
    _clear_platform_probes()


@pytest.mark.parametrize(
    ("cpu_arch", "capability", "expected"),
    [
        # GB200 and GB300: datacenter Blackwell on a Grace host.
        (CpuArchEnum.ARM, (10, 0), "flashinfer_nvlink_one_sided"),
        (CpuArchEnum.ARM, (10, 3), "flashinfer_nvlink_one_sided"),
        # VR200: Rubin (10.7) on a Vera host.
        (CpuArchEnum.ARM, (10, 7), "flashinfer_nvlink_one_sided"),
        # HGX B200 and B300: the same GPUs on an x86 host.
        (CpuArchEnum.X86, (10, 0), "flashinfer_nvlink_one_sided"),
        (CpuArchEnum.X86, (10, 3), "flashinfer_nvlink_one_sided"),
        # GB10 is a Grace-Blackwell superchip too, but not a 10.x part.
        (CpuArchEnum.ARM, (12, 1), "allgather_reducescatter"),
        # GH200 is Grace, but Hopper.
        (CpuArchEnum.ARM, (9, 0), "allgather_reducescatter"),
        (CpuArchEnum.X86, (9, 0), "allgather_reducescatter"),
    ],
)
def test_all2all_backend_defaults_to_one_sided_only_on_measured_platforms(
    monkeypatch, cpu_arch, capability, expected
):
    """One-sided becomes the default only on GB200, GB300, VR200, HGX B200 and
    HGX B300. Telling HGX from GB200/GB300/VR200, whose NVLink spans hosts,
    takes the host CPU."""
    _pretend_cuda_host(monkeypatch, cpu_arch, capability)
    monkeypatch.setattr(
        "vllm.utils.flashinfer.has_flashinfer_nvlink_one_sided", lambda: True
    )
    _clear_platform_probes()
    try:
        config = _parallel_config(
            enable_expert_parallel=True,
            data_parallel_size=8,
            data_parallel_size_local=8,
        )
        assert config.all2all_backend == expected
    finally:
        _clear_platform_probes()


@pytest.mark.parametrize(
    ("data_parallel_size", "data_parallel_size_local", "expected"),
    [
        # One full node.
        (8, 8, "flashinfer_nvlink_one_sided"),
        # An API-server-only process must agree with engines on one full node.
        (8, 0, "flashinfer_nvlink_one_sided"),
        # The EP group spans hosts, which HGX does not connect over NVLink.
        (8, 4, "allgather_reducescatter"),
        (8, 1, "allgather_reducescatter"),
        (16, 8, "allgather_reducescatter"),
        # Fewer than 8 ranks, all on one node.
        (4, 4, "flashinfer_nvlink_one_sided"),
        (4, 0, "flashinfer_nvlink_one_sided"),
        (2, 2, "flashinfer_nvlink_one_sided"),
        (1, 1, "flashinfer_nvlink_one_sided"),
        # Part of the ranks on another node.
        (4, 2, "allgather_reducescatter"),
    ],
)
def test_one_sided_all2all_default_on_hgx_needs_one_full_node(
    hgx_host, data_parallel_size, data_parallel_size_local, expected
):
    """One-sided maps peer memory over NVLink, which on HGX ends at the
    node, so the default may only pick it when the whole deployment is on one."""
    config = _parallel_config(
        enable_expert_parallel=True,
        data_parallel_size=data_parallel_size,
        data_parallel_size_local=data_parallel_size_local,
    )
    assert config.all2all_backend == expected


def test_one_sided_all2all_default_on_hgx_needs_one_node_for_any_layout(hgx_host):
    """The only HGX condition is one physical node: TP8 alone qualifies, while
    a layout spanning nodes does not."""
    one_node = _parallel_config(
        enable_expert_parallel=True,
        tensor_parallel_size=8,
        data_parallel_size=1,
        data_parallel_size_local=1,
    )
    assert one_node.all2all_backend == "flashinfer_nvlink_one_sided"
    two_nodes = _parallel_config(
        enable_expert_parallel=True,
        tensor_parallel_size=16,
        nnodes=2,
        distributed_executor_backend="mp",
    )
    assert two_nodes.all2all_backend == "allgather_reducescatter"


def test_one_sided_all2all_default_on_hgx_needs_ranks_placed_by_vllm(
    hgx_host, monkeypatch
):
    """An external launcher such as torchrun places the ranks itself, so
    data_parallel_size_local does not vouch that they share a host."""
    monkeypatch.setenv("RANK", "0")
    # __post_init__ overwrites this for external launchers; restore it after.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    config = _parallel_config(
        enable_expert_parallel=True,
        data_parallel_size=8,
        data_parallel_size_local=8,
        distributed_executor_backend="external_launcher",
    )
    assert config.all2all_backend == "allgather_reducescatter"


def test_one_sided_all2all_default_on_hgx_accepts_ray(hgx_host):
    """Ray may serve a single node too. Its placement is unknown at config time,
    so the one-sided manager checks the node count once the workers start."""
    config = _parallel_config(
        enable_expert_parallel=True,
        data_parallel_size=8,
        data_parallel_size_local=8,
        distributed_executor_backend="ray",
    )
    assert config.all2all_backend == "flashinfer_nvlink_one_sided"


@pytest.mark.parametrize(
    ("gb_host", "node_count", "fails"),
    [
        # HGX has no NVLink between hosts: more than one node must fail.
        (False, 1, False),
        (False, 2, True),
        # GB200/GB300/VR200 span hosts over MNNVL.
        (True, 2, False),
        # Node count not available outside vLLM's distributed environment.
        (False, None, False),
    ],
)
def test_one_sided_manager_needs_one_node_without_mnnvl(
    monkeypatch, gb_host, node_count, fails
):
    """Off MNNVL hardware the one-sided manager refuses a multi-node world and
    tells the user to switch to allgather_reducescatter."""
    from vllm.distributed.device_communicators import all2all

    monkeypatch.setattr(
        "vllm.config.parallel._is_gb200_gb300_or_vr200", lambda: gb_host
    )

    def _node_count() -> int:
        assert node_count is not None, "distributed environment is not initialized"
        return node_count

    monkeypatch.setattr("vllm.distributed.parallel_state.get_node_count", _node_count)
    if fails:
        with pytest.raises(RuntimeError, match="--all2all-backend allgather_reduce"):
            all2all._require_single_node_without_mnnvl()
    else:
        all2all._require_single_node_without_mnnvl()


@pytest.mark.parametrize("cpu_arch", [CpuArchEnum.ARM, CpuArchEnum.X86])
def test_one_sided_all2all_default_skips_elastic_ep(monkeypatch, cpu_arch):
    """The one-sided manager is not wired for elastic EP's stateless groups,
    and on HGX a growing EP group would leave the node."""
    _pretend_cuda_host(monkeypatch, cpu_arch, (10, 0))
    monkeypatch.setattr(
        "vllm.utils.flashinfer.has_flashinfer_nvlink_one_sided", lambda: True
    )
    _clear_platform_probes()
    try:
        config = _parallel_config(
            enable_expert_parallel=True,
            enable_eplb=True,
            eplb_config={"use_async": False},
            enable_elastic_ep=True,
            data_parallel_size=8,
            data_parallel_size_local=8,
        )
        assert config.all2all_backend == "allgather_reducescatter"
    finally:
        _clear_platform_probes()


@pytest.mark.parametrize("data_parallel_size", [1, 2, 4, 8, 16])
def test_one_sided_all2all_default_covers_every_gb_topology(
    one_sided_capable_host, data_parallel_size
):
    """MNNVL carries NVLink between GB200/GB300 hosts, so the EP group may span
    nodes and no data-parallel size has to fall back."""
    config = _parallel_config(
        enable_expert_parallel=True, data_parallel_size=data_parallel_size
    )
    assert config.all2all_backend == "flashinfer_nvlink_one_sided"


def test_explicit_all2all_backend_survives_an_unmeasured_host(monkeypatch):
    """Platform detection picks the default, it does not constrain the choice:
    asking for one-sided explicitly must still get it off GB200/GB300."""
    _pretend_cuda_host(monkeypatch, CpuArchEnum.X86, (9, 0))
    monkeypatch.setattr(
        "vllm.utils.flashinfer.has_flashinfer_nvlink_one_sided", lambda: True
    )
    _clear_platform_probes()
    try:
        config = _parallel_config(
            all2all_backend="flashinfer_nvlink_one_sided",
            enable_expert_parallel=True,
            data_parallel_size=2,
        )
        assert config.all2all_backend == "flashinfer_nvlink_one_sided"
    finally:
        _clear_platform_probes()


def test_one_sided_all2all_default_requires_expert_parallel(one_sided_capable_host):
    """The all2all backend is only used by expert parallelism, so the GB200
    default must not leak into non-EP deployments."""
    assert _parallel_config(data_parallel_size=8).all2all_backend == (
        "allgather_reducescatter"
    )
    assert _parallel_config(
        enable_expert_parallel=True, data_parallel_size=8
    ).all2all_backend == ("flashinfer_nvlink_one_sided")


def test_one_sided_all2all_default_falls_back_without_flashinfer(monkeypatch):
    """FlashInferNVLinkOneSidedManager asserts on the missing module, so an
    image without it must degrade instead of failing startup."""
    _pretend_cuda_host(monkeypatch, CpuArchEnum.ARM, (10, 0))
    monkeypatch.setattr(
        "vllm.utils.flashinfer.has_flashinfer_nvlink_one_sided", lambda: False
    )
    _clear_platform_probes()
    try:
        config = _parallel_config(enable_expert_parallel=True, data_parallel_size=8)
        assert config.all2all_backend == "allgather_reducescatter"
    finally:
        _clear_platform_probes()


_MOE_MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"

# The fixture pretends to be a CUDA host, so FP8 quantization setup calls a CUDA
# op that ROCm builds lack and leaves vllm.models half-imported for later tests.
_SKIP_FP8_ON_ROCM = pytest.mark.skipif(
    current_platform.is_rocm() or current_platform.is_xpu(),
    reason="FP8 setup needs CUDA ops",
)


def _one_full_ep_node_config(**kwargs) -> VllmConfig:
    kwargs.setdefault("model_config", ModelConfig(_MOE_MODEL))
    return VllmConfig(
        parallel_config=_parallel_config(
            enable_expert_parallel=True,
            data_parallel_size=8,
            data_parallel_size_local=8,
        ),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("model", "quantization", "expected"),
    [
        (_MOE_MODEL, None, "flashinfer_nvlink_one_sided"),
        pytest.param(
            f"{_MOE_MODEL}-FP8",
            None,
            "flashinfer_nvlink_one_sided",
            marks=_SKIP_FP8_ON_ROCM,
        ),
        # Online FP8 is per-tensor, which one-sided cannot dispatch.
        pytest.param(
            _MOE_MODEL, "fp8", "allgather_reducescatter", marks=_SKIP_FP8_ON_ROCM
        ),
    ],
)
def test_one_sided_all2all_default_follows_dispatch_format(
    hgx_host, model, quantization, expected
):
    """FlashInfer's one-sided dispatch raises at model load for activation
    formats it cannot carry, so "auto" must not pick it for those models."""
    config = _one_full_ep_node_config(
        model_config=ModelConfig(model, quantization=quantization)
    )
    assert config.parallel_config.all2all_backend == expected


def test_one_sided_all2all_default_skips_heterogeneous_moe_layers(
    hgx_host, monkeypatch
):
    """One shared communication object needs the same num_experts and top_k in
    every MoE layer, so "auto" must keep allgather_reducescatter otherwise."""
    config = _one_full_ep_node_config()
    parallel_config = config.parallel_config
    assert parallel_config.all2all_backend == "flashinfer_nvlink_one_sided"

    def blocks(*shapes):
        return [
            SimpleNamespace(block_type="moe", n_routed_experts=n, num_experts_per_tok=k)
            for n, k in shapes
        ] + [SimpleNamespace(block_type="mamba")]

    hf_text_config = config.model_config.hf_text_config
    monkeypatch.setattr(
        hf_text_config, "block_configs", blocks((128, 6), (64, 6)), raising=False
    )
    config._maybe_fall_back_from_auto_one_sided_all2all()
    assert parallel_config.all2all_backend == "allgather_reducescatter"

    # Identical MoE layers keep the one-sided default.
    parallel_config.all2all_backend = "flashinfer_nvlink_one_sided"
    monkeypatch.setattr(
        hf_text_config, "block_configs", blocks((128, 6), (128, 6)), raising=False
    )
    config._maybe_fall_back_from_auto_one_sided_all2all()
    assert parallel_config.all2all_backend == "flashinfer_nvlink_one_sided"


@pytest.mark.parametrize(
    ("top_k", "expected"),
    [
        (8, "flashinfer_nvlink_one_sided"),
        (5, "allgather_reducescatter"),
    ],
)
def test_one_sided_all2all_default_follows_supported_top_k(hgx_host, top_k, expected):
    """FlashInfer's one-sided kernels only accept some top_k values."""
    config = _one_full_ep_node_config(
        model_config=ModelConfig(
            _MOE_MODEL, hf_overrides={"num_experts_per_tok": top_k}
        )
    )
    assert config.parallel_config.all2all_backend == expected


@pytest.mark.parametrize(
    ("moe_backend", "expected"),
    [
        ("auto", "flashinfer_nvlink_one_sided"),
        ("triton", "allgather_reducescatter"),
        ("deep_gemm", "allgather_reducescatter"),
        ("cutlass", "allgather_reducescatter"),
        ("emulation", "allgather_reducescatter"),
    ],
)
def test_one_sided_all2all_default_follows_explicit_moe_backend(
    hgx_host, moe_backend, expected
):
    """Experts picked with --moe-backend that reject one-sided keep AG/RS."""
    config = _one_full_ep_node_config(
        kernel_config=KernelConfig(moe_backend=moe_backend)
    )
    assert config.parallel_config.all2all_backend == expected


def test_draft_parallel_config_inherits_target_all2all_backend(hgx_host):
    """The draft shares the target's EP communicator, so it must not resolve
    "auto" on its own (here the target spans two nodes and uses AG/RS)."""
    target = _parallel_config(enable_expert_parallel=True, nnodes=2)
    assert target.all2all_backend == "allgather_reducescatter"
    draft = SpeculativeConfig.create_draft_parallel_config(target, 1)
    assert draft.all2all_backend == "allgather_reducescatter"


@pytest.mark.parametrize(
    ("draft_kwargs", "spec_moe_backend", "expected"),
    [
        ({}, None, "flashinfer_nvlink_one_sided"),
        ({"hf_overrides": {"num_experts": 64}}, None, "allgather_reducescatter"),
        ({"hf_overrides": {"num_experts_per_tok": 4}}, None, "allgather_reducescatter"),
        ({"hf_overrides": {"num_experts_per_tok": 5}}, None, "allgather_reducescatter"),
        # Online FP8 is per-tensor, which one-sided cannot dispatch.
        ({"quantization": "fp8"}, None, "allgather_reducescatter"),
        ({}, "triton", "allgather_reducescatter"),
    ],
)
def test_one_sided_all2all_default_follows_draft_model(
    hgx_host, draft_kwargs, spec_moe_backend, expected
):
    """The draft's MoE layers share the target's one-sided manager, so the
    draft has to fit it too: same num_experts and top_k, a dispatchable
    quantization and a MoE backend that takes one-sided."""
    config = _one_full_ep_node_config()
    assert config.parallel_config.all2all_backend == "flashinfer_nvlink_one_sided"
    config.speculative_config = SimpleNamespace(
        draft_model_config=ModelConfig(_MOE_MODEL, **draft_kwargs),
        moe_backend=spec_moe_backend,
    )
    config.parallel_config.all2all_backend = "flashinfer_nvlink_one_sided"
    config._maybe_fall_back_from_auto_one_sided_all2all()
    assert config.parallel_config.all2all_backend == expected


def test_one_sided_all2all_default_skips_batch_invariant(hgx_host, monkeypatch):
    """No MoE kernel is both batch invariant and one-sided compatible."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    config = _one_full_ep_node_config()
    assert config.parallel_config.all2all_backend == "allgather_reducescatter"


def test_draft_all2all_backend_follows_target_after_fallback(hgx_host):
    """The draft copies the target's backend before the target's "auto"
    fallback runs, so it has to be synced afterwards."""
    config = _one_full_ep_node_config()
    draft_parallel = SpeculativeConfig.create_draft_parallel_config(
        config.parallel_config, 1
    )
    assert draft_parallel.all2all_backend == "flashinfer_nvlink_one_sided"
    config.speculative_config = SimpleNamespace(
        draft_model_config=ModelConfig(
            _MOE_MODEL, hf_overrides={"num_experts_per_tok": 4}
        ),
        moe_backend=None,
        draft_parallel_config=draft_parallel,
    )
    config._maybe_fall_back_from_auto_one_sided_all2all()
    config._sync_draft_all2all_backend()
    assert config.parallel_config.all2all_backend == "allgather_reducescatter"
    assert draft_parallel.all2all_backend == "allgather_reducescatter"


def test_one_sided_all2all_default_skips_lora(hgx_host):
    """Fused MoE LoRA with EP only supports allgather_reducescatter."""
    config = _one_full_ep_node_config(lora_config=LoRAConfig())
    assert config.parallel_config.all2all_backend == "allgather_reducescatter"


def test_one_sided_all2all_default_yields_to_moe_ep_backend(hgx_host):
    """A MoE-EP megakernel dispatches itself and rejects any explicit all2all
    backend, so the default must not count as one."""
    config = _one_full_ep_node_config(
        kernel_config=KernelConfig(moe_backend="flashinfer_moe_ep_cutedsl")
    )
    assert config.parallel_config.all2all_backend == "passthrough"


def test_draft_moe_backend_leaving_moe_ep_uses_allgather_reducescatter(hgx_host):
    """A draft on a regular MoE backend cannot use the MoE-EP target's
    `passthrough`, so it gets AG/RS while the target keeps `passthrough`."""
    model_config = ModelConfig(_MOE_MODEL)
    parallel_config = _parallel_config(
        enable_expert_parallel=True, data_parallel_size=8, data_parallel_size_local=8
    )
    speculative_config = SpeculativeConfig(
        method="draft_model",
        model=_MOE_MODEL,
        num_speculative_tokens=1,
        moe_backend="triton",
        target_model_config=model_config,
        target_parallel_config=parallel_config,
    )
    config = VllmConfig(
        model_config=model_config,
        parallel_config=parallel_config,
        kernel_config=KernelConfig(moe_backend="flashinfer_moe_ep_cutedsl"),
        speculative_config=speculative_config,
    )

    draft_config = speculative_config.apply_draft_overrides(config)

    assert draft_config.kernel_config.moe_backend == "triton"
    assert draft_config.parallel_config.all2all_backend == "allgather_reducescatter"
    assert config.parallel_config.all2all_backend == "passthrough"


def test_all2all_timeout_rejected_by_unsupported_backend():
    """A backend without a configurable GPU timeout must reject the flag."""
    with pytest.raises(
        ValueError, match=r"--all2all-timeout-seconds.*'allgather_reducescatter'"
    ):
        VllmConfig(parallel_config=ParallelConfig(all2all_timeout_seconds=5))


def test_dp_group_uses_configured_timeout_without_current_config(monkeypatch):
    monkeypatch.setattr(vllm_config_module, "_current_vllm_config", None)
    config = ParallelConfig(cpu_distributed_timeout_seconds=30)
    with (
        patch(
            "vllm.distributed.utils.rendezvous",
            return_value=iter([(torch.distributed.HashStore(), 0, 1)]),
        ),
        patch("vllm.distributed.utils.init_gloo_process_group") as init_group,
    ):
        config.stateless_init_dp_group()
    assert init_group.call_args.kwargs["timeout"] == timedelta(seconds=30)


@pytest.mark.parametrize(
    "dp_size, across_dp, expected",
    [(1, False, 4), (1, True, 4), (2, False, 4), (2, True, 8)],
)
def test_engram_tensor_parallel_size(dp_size: int, across_dp: bool, expected: int):
    parallel = ParallelConfig(
        tensor_parallel_size=4,
        data_parallel_size=dp_size,
        distributed_executor_backend="mp",
    )
    config = EngramConfig(embedding_across_dp=across_dp)
    assert config.get_parallel_size(parallel) == expected


@pytest.mark.parametrize(
    "option", ["embedding_across_dp", "dp_shared_memory", "disk_offload"]
)
def test_engram_rejects_elastic_cross_dp(option):
    parallel = ParallelConfig(
        tensor_parallel_size=4,
        data_parallel_size=2,
        distributed_executor_backend="mp",
    )
    parallel.enable_elastic_ep = True
    with pytest.raises(ValueError, match=f"{option}.*elastic EP"):
        EngramConfig(**{option: True}).verify_parallel_config(parallel)


def test_engram_dp_shared_memory_requires_cpu_offload():
    with pytest.raises(ValueError, match="requires cpu_offload"):
        EngramConfig(cpu_offload=False, dp_shared_memory=True)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    "cpu_offload,use_thp,dp_shared_memory,dp_size,elastic_ep,expected",
    [
        (True, False, None, 2, False, True),
        (False, False, None, 2, False, False),
        (True, False, None, 1, False, False),
        (True, False, None, 2, True, False),
        # use_thp backs private tables; sharing would silently ignore it.
        (True, True, None, 2, False, False),
        (True, True, False, 2, False, False),
    ],
)
def test_engram_dp_shared_memory_defaults_when_supported(
    cpu_offload, use_thp, dp_shared_memory, dp_size, elastic_ep, expected
):
    """Resolve sharing only where supported, preserving an explicit false."""
    parallel = ParallelConfig(data_parallel_size=dp_size)
    parallel.enable_elastic_ep = elastic_ep
    config = EngramConfig(
        cpu_offload=cpu_offload,
        use_thp=use_thp,
        dp_shared_memory=dp_shared_memory,
    )
    config.resolve_dp_shared_memory(parallel)
    assert config.dp_shared_memory is expected


@pytest.mark.skip_global_cleanup
def test_engram_thp_rejects_explicit_shared_memory():
    with pytest.raises(
        ValueError, match="use_thp requires cpu_offload=True and dp_shared_memory=False"
    ):
        EngramConfig(use_thp=True, dp_shared_memory=True)


_PEER_GROUP = {
    "cpu_offload": False,
    "peer_group_size": 4,
    "peer_group_store": "/shared/peers",
}


@pytest.mark.skip_global_cleanup
@pytest.mark.skipif(current_platform.is_xpu(), reason="CUDA Only Test")
@pytest.mark.parametrize(
    "options,parallel,error",
    [
        ({"cpu_offload": False, "peer_group_size": 4}, {}, "set together"),
        ({"cpu_offload": False, "peer_group_store": "/p"}, {}, "set together"),
        (_PEER_GROUP | {"cpu_offload": True}, {}, None),
        (
            _PEER_GROUP | {"cpu_offload": True, "dp_shared_memory": True},
            {},
            "does not support dp_shared_memory",
        ),
        (_PEER_GROUP | {"cpu_offload": True, "peer_group_transport": "rdma"}, {}, None),
        (_PEER_GROUP, {"tensor_parallel_size": 2}, "TP=1"),
        (_PEER_GROUP, {"pipeline_parallel_size": 2}, "PP=1"),
        (_PEER_GROUP, {"data_parallel_size": 8}, "cannot hold an engine of 8"),
        (_PEER_GROUP, {"data_parallel_size": 4}, None),
    ],
)
def test_engram_peer_group_validation(options, parallel, error, monkeypatch):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        type(current_platform),
        "get_device_capability",
        staticmethod(lambda device_id=0: DeviceCapability(8, 9)),
    )
    config = ParallelConfig(
        **({"data_parallel_size": 2} | parallel), distributed_executor_backend="mp"
    )
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        EngramConfig(**options).verify_parallel_config(config)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    "architecture,layer_field,options,error",
    [
        ("DeepseekV41ForCausalLM", "engram_layer_ids", {}, None),
        ("Qwen4ExpForConditionalGeneration", "ple_layer_ids", {}, None),
        (
            "Qwen4ExpForConditionalGeneration",
            "ple_layer_ids",
            {"peer_group_transport": "rdma"},
            None,
        ),
        (
            "Qwen4ExpForConditionalGeneration",
            "ple_layer_ids",
            {"peer_group_transport": "rdma", "cpu_offload": True},
            None,
        ),
        (
            "Qwen4ExpForCausalLM",
            "ple_layer_ids",
            {"peer_group_fetch": "async"},
            "peer_group_fetch",
        ),
        (
            "Qwen4ExpForCausalLM",
            "ple_layer_ids",
            {"embedding_across_dp": True},
            "embedding_across_dp",
        ),
        (
            "Qwen4ExpForCausalLM",
            "ple_layer_ids",
            {"disk_offload": True},
            "incompatible with disk_offload",
        ),
    ],
)
def test_engram_peer_group_model_options(
    architecture, layer_field, options, error, monkeypatch
):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    model = cast(
        ModelConfig,
        SimpleNamespace(
            architecture=architecture,
            hf_text_config=SimpleNamespace(**{layer_field: [1]}),
        ),
    )
    config = EngramConfig(**(_PEER_GROUP | options))
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        config.verify_model_config(model)


@pytest.mark.parametrize(
    "parallel,load_format,transfer,error",
    [
        ({"enable_dbo": True}, "auto", None, "DBO"),
        ({}, "ipc_cache", None, "ipc_cache"),
        ({}, "sharded_state", None, "sharded_state"),
        ({}, "auto", True, "weight transfer"),
    ],
)
def test_qwen_ple_pool_rejects_unsupported_engine_options(
    monkeypatch, parallel, load_format, transfer, error
):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "has_device_capability", lambda _: True)
    config = cast(
        VllmConfig,
        SimpleNamespace(
            model_config=SimpleNamespace(
                architecture="Qwen4ExpForConditionalGeneration",
                hf_text_config=SimpleNamespace(ple_layer_ids=[1]),
            ),
            speculative_config=None,
            engram_config=EngramConfig(**_PEER_GROUP),
            parallel_config=ParallelConfig(**parallel),
            load_config=SimpleNamespace(load_format=load_format),
            weight_transfer_config=transfer,
        ),
    )
    with pytest.raises(ValueError, match=error):
        VllmConfig._resolve_and_verify_engram_config(config)


@pytest.mark.skip_global_cleanup
def test_engram_peer_group_store_path_does_not_change_compile_hash():
    """Launches pick fresh store paths; their compiled graphs stay reusable."""

    def factors(size, path):
        return EngramConfig(
            cpu_offload=False, peer_group_size=size, peer_group_store=path
        ).compile_factors()

    assert factors(4, "/job1/peers") == factors(4, "/job2/peers")
    assert factors(4, "/job1/peers") != factors(8, "/job1/peers")


@pytest.mark.parametrize(
    "dp_size,load_format,multithread,error",
    [
        (1, "auto", False, "requires data_parallel_size > 1"),
        (2, "auto", False, None),
        (2, "safetensors", True, None),
    ],
)
def test_engram_dp_shared_memory_config_validation(
    monkeypatch, dp_size, load_format, multithread, error
):
    """Reject invalid shared configs before distributed init; allow threaded loads."""
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    config = cast(
        VllmConfig,
        SimpleNamespace(
            model_config=SimpleNamespace(
                architecture="DeepseekV41ForCausalLM",
                hf_text_config=SimpleNamespace(engram_layer_ids=[1]),
            ),
            speculative_config=None,
            engram_config=EngramConfig(cpu_offload=True, dp_shared_memory=True),
            parallel_config=ParallelConfig(data_parallel_size=dp_size),
            load_config=LoadConfig(
                load_format=load_format,
                model_loader_extra_config={"enable_multithread_load": multithread},
            ),
        ),
    )
    if error:
        with pytest.raises(ValueError, match=error):
            VllmConfig._resolve_and_verify_engram_config(config)
    else:
        VllmConfig._resolve_and_verify_engram_config(config)


@pytest.mark.parametrize(
    "architecture, ple_layers, platform, supported",
    [
        ("DeepseekV41ForCausalLM", [1], "cuda", True),
        ("DeepseekV41ForCausalLM", [1], "rocm", True),
        ("DeepseekV41ForCausalLM", [], "cuda", False),
        ("DeepseekV41ForCausalLM", [1], "cpu", True),
        ("Qwen4ExpForCausalLM", [1], "cuda", True),
        ("Qwen4ExpForCausalLM", [1], "rocm", True),
        ("Qwen4ExpForConditionalGeneration", [1], "cuda", True),
        ("Qwen4ExpForConditionalGeneration", [1], "rocm", True),
        ("Qwen4ExpForCausalLM", [], "cuda", False),
        ("Qwen4ExpForCausalLM", None, "cuda", False),
        ("Qwen4ExpForCausalLM", [1], "cpu", True),
        ("LlamaForCausalLM", [1], "cuda", False),
        ("Qwen4ExpMTP", [], "cuda", False),
        (None, None, "cuda", False),
    ],
)
def test_engram_model_support(
    monkeypatch, architecture, ple_layers, platform, supported
):
    """A similarly named HF field must not enable unsupported implementations."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: platform == "cuda")
    monkeypatch.setattr(
        current_platform, "is_cuda_alike", lambda: platform in ("cuda", "rocm")
    )
    model = (
        cast(
            ModelConfig,
            SimpleNamespace(
                architecture=architecture,
                hf_text_config=SimpleNamespace(
                    ple_layer_ids=ple_layers, engram_layer_ids=ple_layers
                ),
            ),
        )
        if architecture is not None
        else None
    )
    config = EngramConfig(cpu_offload=False, embedding_across_dp=False)
    if supported:
        config.verify_model_config(model)
    else:
        with pytest.raises(ValueError, match="requires a model with supported Engram"):
            config.verify_model_config(model)

    resolved = cast(
        VllmConfig,
        SimpleNamespace(
            model_config=model,
            speculative_config=None,
            parallel_config=ParallelConfig(),
            load_config=LoadConfig(load_format="dummy"),
            engram_config=None,
        ),
    )
    VllmConfig._resolve_and_verify_engram_config(resolved)
    assert (resolved.engram_config is not None) == supported
    if supported:
        assert resolved.engram_config is not None
        assert resolved.engram_config.cpu_offload is True


def test_engram_cpu_offload_default():
    assert EngramConfig().cpu_offload is True


def test_engram_config_defaults_to_none():
    config = VllmConfig()
    assert config.engram_config is None
    assert hash_config(config)


@pytest.mark.parametrize(
    "architecture",
    [
        "DeepseekV41ForCausalLM",
        "HYV4FlashForCausalLM",
        "HYV4FlashVLForConditionalGeneration",
    ],
)
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("enable_dbo,ubatch_size", [(True, 0), (False, 2)])
def test_engram_rejects_microbatching(architecture, explicit, enable_dbo, ubatch_size):
    """Reject overlapping Engram staging even without an explicit EngramConfig."""
    config = cast(
        VllmConfig,
        SimpleNamespace(
            model_config=SimpleNamespace(
                architecture=architecture,
                hf_text_config=SimpleNamespace(engram_layer_ids=[1]),
            ),
            speculative_config=None,
            engram_config=EngramConfig(cpu_offload=False) if explicit else None,
            parallel_config=ParallelConfig(
                enable_dbo=enable_dbo, ubatch_size=ubatch_size
            ),
        ),
    )
    with pytest.raises(
        ValueError, match="Engram does not support DBO or microbatching"
    ):
        VllmConfig._resolve_and_verify_engram_config(config)


@pytest.mark.parametrize("threshold,expected", [(7, 8), (8, 8), (16, 16)])
def test_dbo_thresholds_cover_a_request_per_microbatch(threshold, expected):
    # Verifying 3 drafts: 4 tokens per request, so 2 microbatches need 8.
    parallel_config = ParallelConfig(
        enable_dbo=True,
        dbo_decode_token_threshold=threshold,
        dbo_prefill_token_threshold=threshold,
    )
    config = cast(
        VllmConfig,
        SimpleNamespace(uniform_decode_query_len=4, parallel_config=parallel_config),
    )
    VllmConfig._raise_dbo_thresholds_for_spec_decode(config)
    assert parallel_config.dbo_decode_token_threshold == expected
    assert parallel_config.dbo_prefill_token_threshold == expected


def test_engram_explicit_config_requires_supported_model():
    """Explicit all-false settings still opt into model validation."""
    with pytest.raises(ValueError, match="requires a model with supported Engram"):
        VllmConfig(engram_config=EngramConfig(cpu_offload=False))


@pytest.mark.parametrize("target_has_ple", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_engram_draft_config_validates_target(monkeypatch, target_has_ple, explicit):
    """MTP may inherit cross-DP sharding without having its own PLE layers."""
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    target = SimpleNamespace(
        architecture="Qwen4ExpForCausalLM",
        hf_text_config=SimpleNamespace(ple_layer_ids=[1] if target_has_ple else []),
    )
    draft = SimpleNamespace(architecture="Qwen4ExpMTP")
    config = cast(
        VllmConfig,
        SimpleNamespace(
            model_config=draft,
            speculative_config=SimpleNamespace(
                draft_model_config=draft, target_model_config=target
            ),
            engram_config=EngramConfig(embedding_across_dp=True) if explicit else None,
            parallel_config=ParallelConfig(),
            load_config=LoadConfig(load_format="dummy"),
        ),
    )
    if explicit and not target_has_ple:
        with pytest.raises(ValueError, match="requires a model with supported Engram"):
            VllmConfig._resolve_and_verify_engram_config(config)
    else:
        VllmConfig._resolve_and_verify_engram_config(config)
        assert (config.engram_config is not None) == target_has_ple
        if target_has_ple:
            assert config.engram_config is not None
            assert config.engram_config.cpu_offload is True


@pytest.mark.parametrize(
    ("architecture", "layer_field", "rocm", "expect_error"),
    [
        pytest.param(
            "DeepseekV41ForCausalLM", "engram_layer_ids", False, True, id="deepseek"
        ),
        pytest.param(
            "Qwen4ExpForCausalLM", "ple_layer_ids", True, True, id="qwen4exp_rocm"
        ),
        pytest.param(
            "Qwen4ExpForCausalLM", "ple_layer_ids", False, False, id="qwen4exp_cuda"
        ),
    ],
)
def test_engram_disk_offload_requires_cuda_qwen4exp(
    monkeypatch, architecture, layer_field, rocm, expect_error
):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: not rocm)
    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)
    model = cast(
        ModelConfig,
        SimpleNamespace(
            architecture=architecture,
            hf_text_config=SimpleNamespace(**{layer_field: [1]}),
        ),
    )
    config = EngramConfig(disk_offload=True)
    if expect_error:
        with pytest.raises(ValueError, match="disk_offload"):
            config.verify_model_config(model)
    else:
        config.verify_model_config(model)


def test_engram_hash_tracks_execution_options():
    configs = [
        EngramConfig(cpu_offload=True),
        EngramConfig(cpu_offload=False),
        EngramConfig(cpu_offload=True, embedding_across_dp=True),
        EngramConfig(cpu_offload=True, dp_shared_memory=True),
        EngramConfig(disk_offload=True),
    ]
    assert len({hash_config(config) for config in configs}) == len(configs)


@pytest.mark.parametrize("port", [1, 29550, 65535])
def test_data_parallel_rpc_port_accepts_valid_ports(port: int):
    assert ParallelConfig(data_parallel_rpc_port=port).data_parallel_rpc_port == port


@pytest.mark.parametrize("port", [-1, 0, 65536])
def test_data_parallel_rpc_port_rejects_invalid_ports(port: int):
    with pytest.raises(ValidationError):
        ParallelConfig(data_parallel_rpc_port=port)


def test_data_parallel_coordinator_startup_timeout_fits_poll_timeout():
    config = ParallelConfig(data_parallel_coordinator_startup_timeout_seconds=2_147_483)
    assert config.data_parallel_coordinator_startup_timeout_seconds == 2_147_483

    with pytest.raises(
        ValidationError, match="data_parallel_coordinator_startup_timeout_seconds"
    ):
        ParallelConfig(data_parallel_coordinator_startup_timeout_seconds=2_147_484)


def test_reconfigure_for_independent_dp_rank_on_multinode_dense_model():
    parallel_config = ParallelConfig(
        tensor_parallel_size=8,
        data_parallel_size=2,
        data_parallel_size_local=1,
        data_parallel_rank=1,
        distributed_executor_backend="mp",
        nnodes=2,
        node_rank=1,
    )

    assert parallel_config.nnodes_within_dp == 1
    assert parallel_config.node_rank_within_dp == 0

    parallel_config.reconfigure_for_independent_dp_rank()

    assert parallel_config.data_parallel_size == 1
    assert parallel_config.data_parallel_size_local == 1
    assert parallel_config.data_parallel_rank == 0
    assert parallel_config.data_parallel_index == 1
    assert parallel_config.nnodes == 1
    assert parallel_config.node_rank == 0
    assert parallel_config.world_size == 8


@pytest.mark.parametrize("data_parallel_size", [4, 8])
def test_nnodes_within_dp_when_replicas_outnumber_nodes(data_parallel_size):
    """A replica that fits on one node spans one node, never zero.

    External LB pins `data_parallel_size_local` to 1, so the ratio rounds
    down to 0 as soon as there are more DP replicas than nodes. Anything
    dividing by `nnodes_within_dp` then raises ZeroDivisionError.
    """
    parallel_config = ParallelConfig(
        data_parallel_size=data_parallel_size,
        data_parallel_size_local=1,
        data_parallel_external_lb=True,
        distributed_executor_backend="mp",
        nnodes=2,
        node_rank=1,
    )

    assert parallel_config.nnodes_within_dp == 1
    assert parallel_config.node_rank_within_dp == 0
    assert parallel_config.local_world_size == parallel_config.world_size


@pytest.mark.parametrize("nnodes", [4, 9])
def test_nnodes_within_dp_rejects_uneven_internal_lb(nnodes):
    parallel_config = ParallelConfig(
        data_parallel_size=8,
        data_parallel_size_local=1,
        distributed_executor_backend="mp",
        nnodes=nnodes,
    )

    with pytest.raises(ValueError, match="Invalid data parallel configuration"):
        _ = parallel_config.nnodes_within_dp


def test_draft_model_enables_async_scheduling_by_default():
    parallel_config = ParallelConfig(distributed_executor_backend="uni")
    model_config = ModelConfig("Qwen/Qwen3-0.6B", max_model_len=2048)
    speculative_config = SpeculativeConfig(
        method="draft_model",
        model="Qwen/Qwen3-0.6B",
        num_speculative_tokens=3,
        target_model_config=model_config,
        target_parallel_config=parallel_config,
    )
    cfg = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_model_len=2048,
            is_encoder_decoder=False,
        ),
        parallel_config=parallel_config,
        speculative_config=speculative_config,
    )

    assert cfg.scheduler_config.async_scheduling is True


def test_dflash_allows_async_scheduling(tmp_path: Path):
    """DFlash must stay async-schedulable: it was the only parallel-drafting
    method excluded from the allowlist."""
    from transformers import LlamaConfig

    common = dict(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        max_position_embeddings=2048,
    )
    target_path = tmp_path / "target"
    draft_path = tmp_path / "draft"
    _write_json(
        target_path / "config.json",
        LlamaConfig(architectures=["LlamaForCausalLM"], **common).to_dict(),
    )
    _write_json(
        draft_path / "config.json",
        dict(
            common,
            architectures=["DFlash2DraftModel"],
            model_type="qwen3",
            num_hidden_layers=1,
            layer_types=["sliding_attention"],
            sliding_window=128,
            dflash_config=dict(
                block_size=4,
                mask_token_id=255,
                target_layer_ids=[0],
                conv_group_size=2,
                conv_kernel_size=2,
                selector_rank=8,
                selector_top_k=4,
            ),
        ),
    )
    parallel_config = ParallelConfig(distributed_executor_backend="uni")
    model_config = ModelConfig(
        model=str(target_path), tokenizer_mode="skip", max_model_len=2048
    )
    speculative_config = SpeculativeConfig(
        method="dflash",
        model=str(draft_path),
        num_speculative_tokens=3,
        target_model_config=model_config,
        target_parallel_config=parallel_config,
    )
    cfg = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_model_len=2048,
            is_encoder_decoder=False,
        ),
        parallel_config=parallel_config,
        speculative_config=speculative_config,
    )

    assert speculative_config.method == "dflash"
    assert cfg.scheduler_config.async_scheduling is True


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("target_ep", [False, True], ids=["ep-off", "ep-on"])
@pytest.mark.parametrize(
    ("method", "draft_is_moe"),
    [
        pytest.param("draft_model", False, id="dense-draft"),
        pytest.param("eagle", False, id="eagle"),
        pytest.param("eagle3", False, id="eagle3"),
        pytest.param("draft_model", True, id="moe-draft"),
        pytest.param("mtp", True, id="mtp"),
        pytest.param("dspark", True, id="dspark"),
    ],
)
def test_draft_inherits_ep_only_for_moe(
    tmp_path: Path,
    tp_size: int,
    target_ep: bool,
    method: str,
    draft_is_moe: bool,
):
    """Validate final draft configs without loading weights or mocking validation."""
    from transformers import DeepseekV4Config, LlamaConfig, MixtralConfig

    common = dict(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        max_position_embeddings=2048,
    )
    if method in ("mtp", "dspark"):
        target_hf_config = DeepseekV4Config(
            architectures=["DeepseekV4ForCausalLM"],
            n_routed_experts=4,
            num_experts_per_tok=2,
            num_nextn_predict_layers=1,
            layer_types=["sliding_attention"] * 2,
            head_dim=32,
            **common,
        )
    else:
        target_hf_config = MixtralConfig(
            architectures=["MixtralForCausalLM"], num_local_experts=4, **common
        )
    target_path = tmp_path / "target"
    draft_path = tmp_path / "draft"
    _write_json(target_path / "config.json", target_hf_config.to_dict())
    _write_json(
        draft_path / "config.json",
        LlamaConfig(architectures=["LlamaForCausalLM"], **common).to_dict(),
    )
    target_model_config = ModelConfig(
        model=str(target_path), tokenizer_mode="skip", max_model_len=2048
    )
    target_parallel_config = ParallelConfig(
        tensor_parallel_size=tp_size,
        enable_expert_parallel=target_ep,
        distributed_executor_backend="mp",
    )
    target_model_config.verify_with_parallel_config(target_parallel_config)
    speculative_config = SpeculativeConfig(
        method=method,
        model=str(target_path if draft_is_moe else draft_path),
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=target_parallel_config,
    )

    assert speculative_config.method == method
    assert speculative_config.draft_model_config.is_moe is draft_is_moe
    assert speculative_config.draft_parallel_config.enable_expert_parallel is (
        target_ep and draft_is_moe
    )
    assert speculative_config.draft_parallel_config.tensor_parallel_size == tp_size
    assert target_parallel_config.enable_expert_parallel is target_ep
    assert target_parallel_config.tensor_parallel_size == tp_size


def _write_plan(path: Path, num_logical: int, ep_size: int, redundant: int) -> str:
    """An EPLB initial placement plan file: one MoE layer (0) whose extra
    slots hold the first experts again."""
    import numpy as np

    phys2log = np.arange(num_logical + redundant)[None] % num_logical
    np.savez(path, phys2log=phys2log, layer_ids=np.array([0]), world_size=ep_size)
    return str(path)


def _write_deepseek_v2_config(path: Path, num_experts: int) -> ModelConfig:
    from transformers import DeepseekV2Config

    common = dict(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        max_position_embeddings=2048,
    )
    hf_config = DeepseekV2Config(
        architectures=["DeepseekV2ForCausalLM"],
        n_routed_experts=num_experts,
        num_experts_per_tok=2,
        n_shared_experts=1,
        **common,
    )
    _write_json(path / "config.json", hf_config.to_dict())
    return ModelConfig(model=str(path), tokenizer_mode="skip", max_model_len=2048)


def _eplb_parallel_config(
    num_redundant_experts: int,
    draft_num_redundant_experts: int | None = None,
) -> ParallelConfig:
    return ParallelConfig(
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            num_redundant_experts=num_redundant_experts,
            draft_num_redundant_experts=draft_num_redundant_experts,
        ),
        distributed_executor_backend="mp",
    )


@pytest.mark.skip_global_cleanup
def test_ngram_eplb_with_automatic_target_redundant_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Ngram validates EPLB before VllmConfig resolves the target count."""
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    target_model_config = _write_deepseek_v2_config(tmp_path / "target", 6)
    target_parallel_config = ParallelConfig(
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(),
        distributed_executor_backend="mp",
    )

    speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=target_parallel_config,
    )
    assert target_parallel_config.eplb_config.num_redundant_experts is None

    vllm_config = VllmConfig(
        model_config=target_model_config,
        parallel_config=target_parallel_config,
        device_config=DeviceConfig(device="cpu"),
        speculative_config=speculative_config,
    )

    assert vllm_config.parallel_config.eplb_config.num_redundant_experts == 2


@pytest.mark.skip_global_cleanup
def test_draft_without_draft_eplb_count_drops_initial_placement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """With draft EPLB left on but no draft-specific count, the draft config
    is still derived so that it does not load the target's placement plan."""
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    target_model_config = _write_deepseek_v2_config(tmp_path / "target", 6)
    plan = _write_plan(tmp_path / "plan.npz", 6, 4, 2)
    target_parallel_config = ParallelConfig(
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(initial_placement=plan),
        distributed_executor_backend="mp",
    )
    speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=target_parallel_config,
    )
    assert speculative_config.draft_enable_eplb
    assert speculative_config.resolved_draft_num_redundant_experts is None
    vllm_config = VllmConfig(
        model_config=target_model_config,
        parallel_config=target_parallel_config,
        device_config=DeviceConfig(device="cpu"),
        speculative_config=speculative_config,
    )

    draft_vllm_config = speculative_config.apply_draft_eplb_overrides(vllm_config)

    draft_eplb_config = draft_vllm_config.parallel_config.eplb_config
    assert draft_eplb_config.initial_placement is None
    # the target's count came from the plan's slots
    assert draft_eplb_config.num_redundant_experts == 2
    assert target_parallel_config.eplb_config.initial_placement == plan


def test_initial_placement_rejects_other_placement_strategy(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    with pytest.raises(ValueError, match="expert_placement_strategy"):
        ParallelConfig(
            tensor_parallel_size=4,
            enable_expert_parallel=True,
            enable_eplb=True,
            expert_placement_strategy="round_robin",
            eplb_config=EPLBConfig(initial_placement="p.npz"),
            distributed_executor_backend="mp",
        )


@pytest.mark.parametrize(
    ("plan_ep", "num_redundant", "error"),
    [
        (4, None, None),
        (4, 2, None),
        (4, 0, "needs num_redundant_experts=2"),
        (8, None, "made for EP size 8"),
    ],
)
def test_initial_placement_sets_num_redundant_experts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan_ep, num_redundant, error
):
    """The plan is checked before the workers start: its slot count sets
    num_redundant_experts, and an explicit count or an EP size it was not
    made for fails here."""
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    parallel_config = ParallelConfig(
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            initial_placement=_write_plan(tmp_path / "plan.npz", 6, plan_ep, 2),
            **(
                {}
                if num_redundant is None
                else {"num_redundant_experts": num_redundant}
            ),
        ),
        distributed_executor_backend="mp",
    )
    if error is not None:
        with pytest.raises(ValueError, match=error):
            parallel_config.compute_eplb_num_redundant_experts(6)
        return
    parallel_config.compute_eplb_num_redundant_experts(6)
    assert parallel_config.eplb_config.num_redundant_experts == 2


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    (
        "target_experts",
        "draft_experts",
        "target_redundant",
        "draft_redundant",
        "expected_draft_redundant",
    ),
    [
        pytest.param(6, 6, 6, None, 6, id="inherit-target-count-matching-experts"),
        pytest.param(4, 6, 0, None, 2, id="auto-count-differs-from-target"),
        pytest.param(4, 6, 0, 6, 6, id="explicit-draft-count"),
    ],
)
def test_draft_eplb_defaults_from_draft_expert_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_experts: int,
    draft_experts: int,
    target_redundant: int,
    draft_redundant: int | None,
    expected_draft_redundant: int,
):
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    target_model_config = _write_deepseek_v2_config(tmp_path / "target", target_experts)
    draft_model_config = _write_deepseek_v2_config(tmp_path / "draft", draft_experts)
    target_parallel_config = _eplb_parallel_config(target_redundant, draft_redundant)
    target_model_config.verify_with_parallel_config(target_parallel_config)

    speculative_config = SpeculativeConfig(
        method="eagle3",
        model=draft_model_config.model,
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=target_parallel_config,
    )

    base_vllm_config = VllmConfig(
        model_config=target_model_config,
        parallel_config=target_parallel_config,
        device_config=DeviceConfig(device="cpu"),
        speculative_config=speculative_config,
    )
    draft_vllm_config = speculative_config.apply_draft_overrides(base_vllm_config)

    assert isinstance(draft_vllm_config, VllmConfig)
    assert (
        draft_vllm_config.parallel_config.eplb_config.num_redundant_experts
        == expected_draft_redundant
    )
    assert target_parallel_config.eplb_config.num_redundant_experts == target_redundant


@pytest.mark.skip_global_cleanup
def test_draft_eplb_defaults_to_minimum_when_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    target_model_config = _write_deepseek_v2_config(tmp_path / "target", 4)
    draft_model_config = _write_deepseek_v2_config(tmp_path / "draft", 6)
    target_parallel_config = _eplb_parallel_config(0)

    speculative_config = SpeculativeConfig(
        method="eagle3",
        model=draft_model_config.model,
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=target_parallel_config,
    )
    base_vllm_config = VllmConfig(
        model_config=target_model_config,
        parallel_config=target_parallel_config,
        device_config=DeviceConfig(device="cpu"),
        speculative_config=speculative_config,
    )
    draft_vllm_config = speculative_config.apply_draft_eplb_overrides(base_vllm_config)
    assert draft_vllm_config.parallel_config.eplb_config.num_redundant_experts == 2


@pytest.mark.skip_global_cleanup
def test_draft_eplb_rejects_invalid_explicit_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    target_model_config = _write_deepseek_v2_config(tmp_path / "target", 4)
    draft_model_config = _write_deepseek_v2_config(tmp_path / "draft", 6)
    target_parallel_config = _eplb_parallel_config(0, 1)

    with pytest.raises(
        ValueError,
        match=r"Set eplb_config\.draft_num_redundant_experts to 2",
    ):
        SpeculativeConfig(
            method="eagle3",
            model=draft_model_config.model,
            num_speculative_tokens=1,
            target_model_config=target_model_config,
            target_parallel_config=target_parallel_config,
        )


@pytest.mark.skip_global_cleanup
def test_target_eplb_validation_suggests_lowest_valid_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    target_model_config = _write_deepseek_v2_config(tmp_path / "target", 6)
    target_parallel_config = _eplb_parallel_config(num_redundant_experts=0)

    with pytest.raises(
        ValueError, match=r"Set eplb_config\.num_redundant_experts to 2"
    ):
        target_model_config.verify_with_parallel_config(target_parallel_config)


def _write_deepseek_v41_config(path: Path) -> ModelConfig:
    from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

    hf_config = DeepseekV41Config(
        architectures=["DeepseekV4ForCausalLM"],
        text_config={
            "hidden_size": 768,
            "num_hidden_layers": 2,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "dspark_n_routed_experts": 128,
            "dspark_num_experts_per_tok": 3,
            "n_shared_experts": 1,
            "moe_intermediate_size": 128,
            "num_attention_heads": 12,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": 4096,
        },
    )
    hf_config.save_pretrained(path)
    return ModelConfig(model=str(path), tokenizer_mode="skip", max_model_len=2048)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("draft_redundant", "expected_draft_redundant"),
    [(None, 0), (0, 0)],
    ids=["auto-count", "explicit-draft-count"],
)
def test_dspark_draft_eplb_uses_draft_expert_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    draft_redundant: int | None,
    expected_draft_redundant: int,
):
    """Validate V4.1 DSpark EPLB against its own routed expert count."""
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    target_model_config = _write_deepseek_v41_config(tmp_path / "target")
    plan = _write_plan(tmp_path / "plan.npz", 384, 4, 4)
    target_parallel_config = ParallelConfig(
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            num_redundant_experts=4,
            draft_num_redundant_experts=draft_redundant,
            initial_placement=plan,
        ),
        distributed_executor_backend="mp",
    )
    target_model_config.verify_with_parallel_config(target_parallel_config)

    speculative_config = SpeculativeConfig(
        method="dspark",
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=target_parallel_config,
    )
    base_vllm_config = VllmConfig(
        model_config=target_model_config,
        parallel_config=target_parallel_config,
        device_config=DeviceConfig(device="cpu"),
        speculative_config=speculative_config,
    )
    draft_vllm_config = speculative_config.apply_draft_eplb_overrides(base_vllm_config)

    assert isinstance(draft_vllm_config, VllmConfig)
    assert (
        draft_vllm_config.parallel_config.eplb_config.num_redundant_experts
        == expected_draft_redundant
    )
    # the draft takes the target's EPLB settings but not its placement plan
    assert draft_vllm_config.parallel_config.eplb_config.initial_placement is None
    assert target_parallel_config.eplb_config.num_redundant_experts == 4
    assert target_parallel_config.eplb_config.initial_placement == plan


@pytest.mark.skip_global_cleanup
def test_dspark_eplb_requires_draft_parallelism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    target_model_config = _write_deepseek_v41_config(tmp_path / "target")

    with pytest.raises(
        ValueError,
        match=(
            "EPLB for a DSpark draft requires its tensor parallel size, "
            "prefill context parallel size, or data parallel size to be "
            "greater than 1. If you want to disable draft EPLB, remove "
            "eplb_config.draft_num_redundant_experts and set "
            "speculative_config.draft_enable_eplb=false."
        ),
    ):
        SpeculativeConfig(
            method="dspark",
            num_speculative_tokens=1,
            target_model_config=target_model_config,
            draft_tensor_parallel_size=1,
            target_parallel_config=ParallelConfig(
                tensor_parallel_size=4,
                enable_expert_parallel=True,
                enable_eplb=True,
                eplb_config=EPLBConfig(
                    num_redundant_experts=4,
                    draft_num_redundant_experts=0,
                ),
                distributed_executor_backend="mp",
            ),
        )


@pytest.mark.skip_global_cleanup
def test_dspark_draft_eplb_can_be_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    target_model_config = _write_deepseek_v41_config(tmp_path / "target")
    plan = _write_plan(tmp_path / "plan.npz", 384, 4, 4)
    target_parallel_config = ParallelConfig(
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(num_redundant_experts=4, initial_placement=plan),
        distributed_executor_backend="mp",
    )

    with pytest.raises(
        ValueError,
        match=(
            "eplb_config.draft_num_redundant_experts requires "
            "speculative_config.draft_enable_eplb=true"
        ),
    ):
        SpeculativeConfig(
            method="dspark",
            num_speculative_tokens=1,
            target_model_config=target_model_config,
            target_parallel_config=ParallelConfig(
                tensor_parallel_size=4,
                enable_expert_parallel=True,
                enable_eplb=True,
                eplb_config=EPLBConfig(
                    num_redundant_experts=4,
                    draft_num_redundant_experts=0,
                ),
                distributed_executor_backend="mp",
            ),
            draft_enable_eplb=False,
        )

    speculative_config = SpeculativeConfig(
        method="dspark",
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=target_parallel_config,
        draft_tensor_parallel_size=1,
        draft_enable_eplb=False,
    )
    base_vllm_config = VllmConfig(
        model_config=target_model_config,
        parallel_config=target_parallel_config,
        device_config=DeviceConfig(device="cpu"),
        speculative_config=speculative_config,
    )

    draft_vllm_config = speculative_config.apply_draft_eplb_overrides(base_vllm_config)

    assert not draft_vllm_config.parallel_config.enable_eplb
    assert draft_vllm_config.parallel_config.eplb_config.num_redundant_experts == 0
    # the target's placement plan does not apply to a draft without EPLB
    assert draft_vllm_config.parallel_config.eplb_config.initial_placement is None
    assert target_parallel_config.enable_eplb
    assert target_parallel_config.eplb_config.num_redundant_experts == 4
    assert target_parallel_config.eplb_config.initial_placement == plan


@pytest.mark.skip_global_cleanup
def test_eagle_draft_eplb_opt_out_disables_elastic_ep_on_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    target_model_config = _write_deepseek_v2_config(tmp_path / "target", 4)
    draft_model_config = _write_deepseek_v2_config(tmp_path / "draft", 0)
    target_parallel_config = _eplb_parallel_config(0)
    target_parallel_config.enable_elastic_ep = True

    speculative_config = SpeculativeConfig(
        method="eagle3",
        model=draft_model_config.model,
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=target_parallel_config,
        draft_enable_eplb=False,
    )
    target_vllm_config = VllmConfig(
        model_config=target_model_config,
        parallel_config=target_parallel_config,
        device_config=DeviceConfig(device="cpu"),
        speculative_config=speculative_config,
    )

    draft_vllm_config = speculative_config.apply_draft_overrides(target_vllm_config)

    assert not draft_vllm_config.parallel_config.enable_eplb
    assert not draft_vllm_config.parallel_config.enable_elastic_ep
    assert target_parallel_config.enable_eplb
    assert target_parallel_config.enable_elastic_ep


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("draft_enable_eplb", [True, False])
def test_dspark_moe_draft_rejects_elastic_ep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, draft_enable_eplb: bool
):
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    target_model_config = _write_deepseek_v41_config(tmp_path / "target")
    target_parallel_config = _eplb_parallel_config(4)
    target_parallel_config.enable_elastic_ep = True

    with pytest.raises(ValueError, match="Elastic EP does not support MoE draft"):
        SpeculativeConfig(
            method="dspark",
            num_speculative_tokens=1,
            target_model_config=target_model_config,
            target_parallel_config=target_parallel_config,
            draft_enable_eplb=draft_enable_eplb,
        )


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("use_confidence_head", "expected"), [(None, "unset"), (False, False)]
)
def test_use_confidence_head_false_disables_draft_head(
    tmp_path: Path, use_confidence_head: bool | None, expected
):
    speculative_config = SpeculativeConfig(
        method="dspark",
        num_speculative_tokens=1,
        target_model_config=_write_deepseek_v41_config(tmp_path / "target"),
        target_parallel_config=ParallelConfig(),
        use_confidence_head=use_confidence_head,
    )

    hf_config = speculative_config.draft_model_config.hf_config
    assert getattr(hf_config, "enable_confidence_head", "unset") == expected


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("target_ep", [False, True], ids=["ep-off", "ep-on"])
@pytest.mark.parametrize("pass_none", [False, True], ids=["omitted", "explicit-none"])
def test_draft_parallel_config_preserves_ep_without_model(
    target_ep: bool, pass_none: bool
):
    """Legacy callers without draft model information keep EP inheritance."""
    target_parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        enable_expert_parallel=target_ep,
        distributed_executor_backend="mp",
    )
    if pass_none:
        draft_parallel_config = SpeculativeConfig.create_draft_parallel_config(
            target_parallel_config, 2, draft_model_config=None
        )
    else:
        draft_parallel_config = SpeculativeConfig.create_draft_parallel_config(
            target_parallel_config, 2
        )

    assert draft_parallel_config.enable_expert_parallel is target_ep
    assert draft_parallel_config.tensor_parallel_size == 2
    assert target_parallel_config.enable_expert_parallel is target_ep


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("configured", "expected"),
    [(None, 4), (1, 1), (4, 4), (2, ValueError)],
)
def test_draft_decode_context_parallel_size(configured, expected):
    """The draft defaults to the target's DCP; an explicit value must be 1 or
    the target's."""
    target_parallel_config = ParallelConfig(
        tensor_parallel_size=4,
        decode_context_parallel_size=4,
        distributed_executor_backend="mp",
    )
    if expected is ValueError:
        with pytest.raises(ValueError, match="draft_dcp"):
            SpeculativeConfig._verify_and_get_draft_dcp(
                target_parallel_config, configured
            )
        return
    assert (
        SpeculativeConfig._verify_and_get_draft_dcp(target_parallel_config, configured)
        == expected
    )


@pytest.mark.parametrize(
    ("method", "expected_slots"),
    [
        ("eagle3", 0),
        ("dflash", 0),
        ("dspark", 0),
        ("mtp", 0),
        ("ngram", 0),
        ("draft_model", 1),
    ],
)
def test_max_num_new_slots_for_drafting(method, expected_slots):
    speculative_config = SpeculativeConfig(
        model="ngram",
        num_speculative_tokens=8,
    )
    speculative_config.method = method

    assert speculative_config.max_num_new_slots_for_drafting == expected_slots


def test_capture_torch_profiler_is_deprecated(caplog_vllm):
    msg = "capture_torch_profiler is deprecated"
    kwargs = {"profiler": "torch", "torch_profiler_dir": "/tmp/mock"}
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        ProfilerConfig(**kwargs)
        assert msg not in caplog_vllm.text
        ProfilerConfig(**kwargs, capture_torch_profiler=True)
    assert msg in caplog_vllm.text


def test_parallel_drafting_is_deprecated(caplog_vllm):
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        SpeculativeConfig(model="ngram", num_speculative_tokens=2)
        assert "parallel_drafting is deprecated" not in caplog_vllm.text
        SpeculativeConfig(
            model="ngram", num_speculative_tokens=2, parallel_drafting=False
        )
    assert "parallel_drafting is deprecated" in caplog_vllm.text

    with pytest.raises(ValueError, match="not supported by method"):
        SpeculativeConfig(
            model="ngram", num_speculative_tokens=2, parallel_drafting=True
        )


def test_speculative_config_compile_factors():
    """get_compile_factors() rejects ignored_factors entries that aren't fields, so
    a stale entry fails here instead of when compiling a speculative model."""
    config = SpeculativeConfig(model="ngram", num_speculative_tokens=2)
    factors = config.compile_factors()
    assert factors["uses_aux_hidden_states"] is False


def test_dspark_compile_factors_hash_graph_settings_once():
    config = SpeculativeConfig(model="ngram", num_speculative_tokens=2)
    config.method = "dspark"
    config.enable_adaptive_verification = True
    config.draft_tensor_parallel_size = 4

    factors = config.compile_factors()

    assert factors["speculator"] == (True, 4)
    assert "dspark" not in factors


@dataclass(slots=True)
class _TestConfigFields:
    a: int
    b: dict = field(default_factory=dict)
    c: str = "default"


def test_get_field():
    b = get_field(_TestConfigFields, "b")
    assert isinstance(b, Field)
    assert b.default is MISSING
    assert b.default_factory is dict

    c = get_field(_TestConfigFields, "c")
    assert isinstance(c, Field)
    assert c.default == "default"
    assert c.default_factory is MISSING


@dataclass(slots=True)
class _TestNestedConfig:
    a: _TestConfigFields = field(default_factory=lambda: _TestConfigFields(a=0))


@dataclass(slots=True)
class _TestDerivedConfigFields(_TestConfigFields):
    pass


def test_update_config():
    # Simple update
    config1 = _TestConfigFields(a=0)
    new_config1 = update_config(config1, {"a": 42})
    assert new_config1.a == 42
    # Nonexistent field
    with pytest.raises(ValueError, match=r"_TestConfigFields\.nonexistent"):
        new_config1 = update_config(config1, {"nonexistent": 1})
    # Nested update with dataclass
    config2 = _TestNestedConfig()
    new_inner_config = _TestConfigFields(a=1, c="new_value")
    new_config2 = update_config(config2, {"a": new_inner_config})
    assert new_config2.a == new_inner_config
    # Declared field type, not the live value's subtype, defines valid overrides
    config_with_derived = _TestNestedConfig(a=_TestDerivedConfigFields(a=0))
    new_config2 = update_config(config_with_derived, {"a": new_inner_config})
    assert new_config2.a is new_inner_config
    # Nested update with unrelated dataclass
    with pytest.raises(ValueError, match=r"_TestNestedConfig\.a"):
        update_config(config2, {"a": _TestNestedConfig()})
    # Nested update with dict
    config3 = _TestNestedConfig()
    new_config3 = update_config(config3, {"a": {"c": "new_value"}})
    assert new_config3.a.c == "new_value"
    # Nested update with invalid type
    with pytest.raises(ValueError, match=r"_TestNestedConfig\.a"):
        update_config(config3, {"a": "new_value"})
    # Invalid nested field preserves its full path
    with pytest.raises(ValueError, match=r"_TestNestedConfig\.a\.nonexistent"):
        update_config(config3, {"a": {"nonexistent": 1}})


@pytest.mark.parametrize(
    ("model_id", "expected_runner_type", "expected_convert_type"),
    [
        ("distilbert/distilgpt2", "generate", "none"),
        ("vllm/multilingual-e5-small", "pooling", "none"),
        ("vllm/Qwen2.5-1.5B-apeach", "pooling", "classify"),
        ("cross-encoder/ms-marco-MiniLM-L-6-v2", "pooling", "none"),
        ("Qwen/Qwen2.5-Math-RM-72B", "pooling", "none"),
        ("openai/whisper-small", "generate", "none"),
    ],
)
def test_auto_runner(model_id, expected_runner_type, expected_convert_type):
    config = ModelConfig(model_id, runner="auto")

    assert config.runner_type == expected_runner_type
    assert config.convert_type == expected_convert_type


@pytest.mark.parametrize(
    ("model_id", "expected_runner_type", "expected_convert_type"),
    [
        ("distilbert/distilgpt2", "pooling", "embed"),
        ("vllm/multilingual-e5-small", "pooling", "none"),
        ("vllm/Qwen2.5-1.5B-apeach", "pooling", "classify"),
        ("cross-encoder/ms-marco-MiniLM-L-6-v2", "pooling", "none"),
        ("Qwen/Qwen2.5-Math-RM-72B", "pooling", "none"),
        ("openai/whisper-small", "pooling", "embed"),
    ],
)
def test_pooling_runner(model_id, expected_runner_type, expected_convert_type):
    config = ModelConfig(model_id, runner="pooling")

    assert config.runner_type == expected_runner_type
    assert config.convert_type == expected_convert_type


@pytest.mark.parametrize(
    ("model_id", "expected_runner_type", "expected_convert_type"),
    [
        ("Qwen/Qwen2.5-1.5B-Instruct", "draft", "none"),
    ],
)
def test_draft_runner(model_id, expected_runner_type, expected_convert_type):
    config = ModelConfig(model_id, runner="draft")

    assert config.runner_type == expected_runner_type
    assert config.convert_type == expected_convert_type


@pytest.mark.parametrize("runner", ["generate", "draft"])
@pytest.mark.parametrize("convert", ["embed", "classify"])
def test_convert_requires_pooling_runner(runner, convert):
    """A non-`none` --convert must be rejected early when the runner is not
    pooling, so pooler_config cannot be left unresolved until model loading."""
    with pytest.raises(ValueError, match="requires `--runner pooling`"):
        ModelConfig(
            "Qwen/Qwen2.5-0.5B-Instruct",
            runner=runner,
            convert=convert,
            pooler_config=PoolerConfig(),
        )


MODEL_IDS_EXPECTED = [
    ("Qwen/Qwen1.5-7B", 32768),
    ("mistralai/Mistral-7B-v0.1", 4096),
    ("mistralai/Mistral-7B-Instruct-v0.2", 32768),
]


@pytest.mark.parametrize("model_id_expected", MODEL_IDS_EXPECTED)
def test_disable_sliding_window(model_id_expected):
    model_id, expected = model_id_expected
    model_config = ModelConfig(model_id, disable_sliding_window=True)
    assert model_config.max_model_len == expected


def test_get_pooling_config():
    model_id = "sentence-transformers/all-MiniLM-L12-v2"
    model_config = ModelConfig(model_id)

    assert model_config.pooler_config is not None
    assert model_config.pooler_config.use_activation
    assert model_config.pooler_config.seq_pooling_type == "MEAN"
    assert model_config.pooler_config.tok_pooling_type == "ALL"


@pytest.mark.parametrize(
    ("pooling_module_type", "normalize_module_type", "pooling_config", "expected"),
    [
        (
            "sentence_transformers.models.Pooling",
            "sentence_transformers.models.Normalize",
            {"pooling_mode_mean_tokens": True},
            {"use_activation": True, "seq_pooling_type": "MEAN"},
        ),
        (
            "sentence_transformers.sentence_transformer.modules.pooling.Pooling",
            "sentence_transformers.sentence_transformer.modules.normalize.Normalize",
            {"pooling_mode": "lasttoken"},
            {"use_activation": True, "seq_pooling_type": "LAST"},
        ),
        (
            "sentence_transformers.sentence_transformer.modules.pooling.Pooling",
            "sentence_transformers.base.modules.normalize.Normalize",
            {"pooling_mode": "mean"},
            {"use_activation": True, "seq_pooling_type": "MEAN"},
        ),
    ],
)
def test_get_pooling_config_supports_sentence_transformers_schemas(
    tmp_path,
    caplog,
    pooling_module_type,
    normalize_module_type,
    pooling_config,
    expected,
):
    modules = [
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": pooling_module_type},
        {
            "idx": 2,
            "name": "2",
            "path": "2_Normalize",
            "type": normalize_module_type,
        },
    ]
    _write_json(tmp_path / "modules.json", modules)
    _write_json(tmp_path / "1_Pooling" / "config.json", pooling_config)

    with caplog.at_level(logging.WARNING):
        config = get_pooling_config(str(tmp_path))

    assert config == expected
    assert "Unable to determine Sentence Transformers pooling type" not in caplog.text


def test_get_pooling_config_warns_when_pooling_mode_is_unknown(tmp_path, caplog):
    modules = [
        {
            "idx": 1,
            "name": "1",
            "path": "1_Pooling",
            "type": "sentence_transformers.models.Pooling",
        }
    ]
    _write_json(tmp_path / "modules.json", modules)
    _write_json(
        tmp_path / "1_Pooling" / "config.json",
        {"pooling_mode": "unsupported"},
    )

    with caplog.at_level(logging.WARNING):
        config = get_pooling_config(str(tmp_path))

    assert config == {"use_activation": False}
    assert "Unable to determine Sentence Transformers pooling type" in caplog.text


@pytest.mark.parametrize(
    "dense_module_type",
    [
        "sentence_transformers.models.Dense",
        "sentence_transformers.base.modules.dense.Dense",
    ],
)
def test_get_dense_modules_supports_sentence_transformers_schemas(
    tmp_path, dense_module_type
):
    modules = [{"idx": 2, "name": "2", "path": "2_Dense", "type": dense_module_type}]
    dense_config = {
        "in_features": 768,
        "out_features": 3072,
        "bias": False,
        "activation_function": "torch.nn.modules.linear.Identity",
    }
    _write_json(tmp_path / "modules.json", modules)
    _write_json(tmp_path / "2_Dense" / "config.json", dense_config)

    assert try_get_dense_modules(str(tmp_path)) == [
        {**dense_config, "folder": "2_Dense"}
    ]


@pytest.mark.parametrize(
    ("module_type", "reader"),
    [
        ("sentence_transformers.models.Dense", try_get_dense_modules),
        ("sentence_transformers.models.Pooling", get_pooling_config),
    ],
)
@pytest.mark.parametrize(
    "escape",
    ["absolute", "parent", "directory_symlink", "file_symlink", "non_string"],
)
def test_sentence_transformers_config_rejects_outside_model(
    tmp_path, module_type, reader, escape
):
    model = tmp_path / "model"
    model.mkdir()
    victim = tmp_path / "victim"
    _write_json(victim / "config.json", {"out_features": 4})

    if escape == "absolute":
        folder = str(victim)
    elif escape == "parent":
        folder = "../victim"
    elif escape == "directory_symlink":
        (model / "linked").symlink_to(victim, target_is_directory=True)
        folder = "linked"
    elif escape == "file_symlink":
        (model / "module").mkdir()
        (model / "module" / "config.json").symlink_to(victim / "config.json")
        folder = "module"
    else:
        folder = 1

    _write_json(model / "modules.json", [{"type": module_type, "path": folder}])

    with pytest.raises(InvalidSentenceTransformersModulePath):
        reader(str(model))


@pytest.mark.parametrize(
    ("module_type", "reader", "config", "expected"),
    [
        (
            "sentence_transformers.models.Pooling",
            get_pooling_config,
            {"pooling_mode_mean_tokens": True},
            {"seq_pooling_type": "MEAN", "use_activation": False},
        ),
        (
            "sentence_transformers.models.Dense",
            try_get_dense_modules,
            {"out_features": 4},
            [{"out_features": 4, "folder": "module"}],
        ),
    ],
)
@pytest.mark.parametrize("shared_blob", [False, True])
def test_sentence_transformers_config_reads_hub_cache(
    tmp_path, monkeypatch, module_type, reader, config, expected, shared_blob
):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--vllm-project--test-model"
    model = repo / "snapshots" / ("a" * 40)
    _write_json(model / "modules.json", [{"type": module_type, "path": "module"}])

    blob = repo / "blobs" / "config-hash"
    if shared_blob:
        shared = tmp_path / "blobs" / "ab" / "abcdef"
        _write_json(shared, config)
        blob.parent.mkdir()
        blob.symlink_to(os.path.relpath(shared, blob.parent))
    else:
        _write_json(blob, config)
    config_file = model / "module" / "config.json"
    config_file.parent.mkdir()
    config_file.symlink_to(os.path.relpath(blob, config_file.parent))

    assert reader(model) == expected


def test_get_pooling_config_from_args():
    model_id = "sentence-transformers/all-MiniLM-L12-v2"
    pooler_config = PoolerConfig(seq_pooling_type="CLS", use_activation=False)
    model_config = ModelConfig(model_id, pooler_config=pooler_config)

    assert asdict(model_config.pooler_config) == asdict(pooler_config)


@pytest.mark.parametrize(
    ("model_id", "default_pooling_type", "pooling_type"),
    [
        ("vllm/Qwen3-Reranker-0.6B-seq-cls", "LAST", "LAST"),  # LLM
        ("vllm/e5-small", "CLS", "MEAN"),  # BertModel
    ],
)
def test_default_seq_pooling_type(model_id, default_pooling_type, pooling_type):
    model_config = ModelConfig(model_id)
    assert model_config._model_info.default_seq_pooling_type == default_pooling_type
    assert model_config.pooler_config is not None
    assert model_config.pooler_config.seq_pooling_type == pooling_type


@pytest.mark.parametrize(
    ("model_id", "default_pooling_type", "pooling_type"),
    [
        ("Qwen/Qwen2.5-Math-RM-72B", "ALL", "ALL"),  # reward
        ("Qwen/Qwen2.5-Math-PRM-7B", "STEP", "STEP"),  # step reward
    ],
)
def test_default_tok_pooling_type(model_id, default_pooling_type, pooling_type):
    model_config = ModelConfig(model_id)
    assert model_config._model_info.default_tok_pooling_type == default_pooling_type
    assert model_config.pooler_config is not None
    assert model_config.pooler_config.tok_pooling_type == pooling_type


@pytest.mark.parametrize(
    ("model_id", "expected_is_moe_model"),
    [
        ("RedHatAI/Qwen3-8B-speculator.eagle3", False),
        ("RedHatAI/Llama-3.1-8B-Instruct-NVFP4", False),
        ("RedHatAI/Llama-3.2-1B-FP8", False),
        ("RedHatAI/Mistral-Small-24B-Instruct-2501-quantized.w8a8", False),
        ("RedHatAI/gpt-oss-20b", True),
        ("RedHatAI/DeepSeek-V2.5-1210-FP8", True),
        ("RedHatAI/Llama-4-Scout-17B-16E-Instruct", True),
        ("RedHatAI/Mixtral-8x7B-Instruct-v0.1", True),
    ],
)
def test_moe_model_detection(model_id, expected_is_moe_model):
    model_config = ModelConfig(model_id)
    # Just check that is_moe field exists and is a boolean
    assert model_config.is_moe == expected_is_moe_model


@pytest.mark.parametrize(
    ("model_id", "quantized"),
    [
        ("RedHatAI/Qwen3-8B-speculator.eagle3", False),
        ("RedHatAI/Llama-3.1-8B-Instruct-NVFP4", True),
        ("RedHatAI/Llama-3.2-1B-FP8", True),
        ("RedHatAI/Mistral-Small-24B-Instruct-2501-quantized.w8a8", True),
        ("RedHatAI/gpt-oss-20b", True),
        ("RedHatAI/DeepSeek-V2.5-1210-FP8", True),
        ("RedHatAI/Mixtral-8x7B-Instruct-v0.1", False),
    ],
)
def test_is_quantized(model_id, quantized):
    model_config = ModelConfig(model_id)
    # Just check that quantized field exists and is a boolean
    assert model_config.is_quantized == quantized


def test_get_bert_tokenization_sentence_transformer_config():
    model_id = "BAAI/bge-base-en-v1.5"
    bge_model_config = ModelConfig(model_id)

    bert_bge_model_config = bge_model_config._get_encoder_config()

    assert bert_bge_model_config is not None
    assert bert_bge_model_config["max_seq_length"] == 512
    assert bert_bge_model_config["do_lower_case"]


def test_rope_customization():
    TEST_ROPE_PARAMETERS = {
        "rope_theta": 16_000_000.0,
        "rope_type": "dynamic",
        "factor": 2.0,
    }
    LLAMA_ROPE_PARAMETERS = {"rope_theta": 500000.0, "rope_type": "default"}
    LONGCHAT_ROPE_PARAMETERS = {"rope_type": "linear", "factor": 8.0}

    llama_model_config = ModelConfig("meta-llama/Meta-Llama-3-8B-Instruct")
    assert (
        getattr(llama_model_config.hf_config, "rope_parameters", None)
        == LLAMA_ROPE_PARAMETERS
    )
    assert llama_model_config.max_model_len == 8192

    llama_model_config = ModelConfig(
        "meta-llama/Meta-Llama-3-8B-Instruct",
        hf_overrides={"rope_parameters": TEST_ROPE_PARAMETERS},
    )
    assert (
        getattr(llama_model_config.hf_config, "rope_parameters", None)
        == TEST_ROPE_PARAMETERS
    )
    assert llama_model_config.max_model_len == 16384

    longchat_model_config = ModelConfig("lmsys/longchat-13b-16k")
    # Check if LONGCHAT_ROPE_PARAMETERS entries are in longchat_model_config
    assert all(
        longchat_model_config.hf_config.rope_parameters.get(key) == value
        for key, value in LONGCHAT_ROPE_PARAMETERS.items()
    )
    assert longchat_model_config.max_model_len == 16384

    longchat_model_config = ModelConfig(
        "lmsys/longchat-13b-16k",
        hf_overrides={
            "rope_parameters": TEST_ROPE_PARAMETERS,
        },
    )
    assert (
        getattr(longchat_model_config.hf_config, "rope_parameters", None)
        == TEST_ROPE_PARAMETERS
    )
    assert longchat_model_config.max_model_len == 4096


def test_nested_hf_overrides():
    """Test that nested hf_overrides work correctly."""
    # Test with a model that has text_config
    model_config = ModelConfig(
        "Qwen/Qwen2-VL-2B-Instruct",
        hf_overrides={
            "text_config": {
                "hidden_size": 1024,
            },
        },
    )
    assert model_config.hf_config.text_config.hidden_size == 1024

    # Test with deeply nested overrides
    model_config = ModelConfig(
        "Qwen/Qwen2-VL-2B-Instruct",
        hf_overrides={
            "text_config": {
                "hidden_size": 2048,
                "num_attention_heads": 16,
            },
            "vision_config": {
                "hidden_size": 512,
            },
        },
    )
    assert model_config.hf_config.text_config.hidden_size == 2048
    assert model_config.hf_config.text_config.num_attention_heads == 16
    assert model_config.hf_config.vision_config.hidden_size == 512


def test_model_class_overrides_registers_target():
    """`model_class_overrides` redirects an architecture to a custom class."""
    from vllm.model_executor.models import ModelRegistry

    arch = "_TestModelClassOverrideArch"
    target = "vllm.model_executor.models.llama:LlamaForCausalLM"
    assert arch not in ModelRegistry.models

    model_config = ModelConfig(
        "facebook/opt-125m",
        model_class_overrides={arch: target},
    )
    try:
        # Accessing `.registry` is the chokepoint that applies the overrides;
        # it has already run during construction.
        registered = model_config.registry.models[arch]
        assert registered.module_name == "vllm.model_executor.models.llama"
        assert registered.class_name == "LlamaForCausalLM"
        # Idempotent: a second access does not re-register or error out.
        assert model_config.registry.models[arch] is registered
    finally:
        ModelRegistry.models.pop(arch, None)


@pytest.mark.parametrize(
    ("model_id", "is_encoder_decoder"),
    [
        ("facebook/opt-125m", False),
        ("openai/whisper-tiny", True),
        ("meta-llama/Llama-3.2-1B-Instruct", False),
    ],
)
def test_is_encoder_decoder(model_id, is_encoder_decoder):
    config = ModelConfig(model_id)

    assert config.is_encoder_decoder == is_encoder_decoder


@pytest.mark.parametrize(
    ("model_id", "uses_mrope"),
    [
        ("facebook/opt-125m", False),
        ("Qwen/Qwen2-VL-2B-Instruct", True),
    ],
)
def test_uses_mrope(model_id, uses_mrope):
    config = ModelConfig(model_id)

    assert config.uses_mrope == uses_mrope


def test_generation_config_loading():
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"

    # When set generation_config to "vllm", the default generation config
    # will not be loaded.
    model_config = ModelConfig(model_id, generation_config="vllm")
    assert model_config.get_diff_sampling_param() == {}

    # When set generation_config to "auto", the default generation config
    # should be loaded.
    model_config = ModelConfig(model_id, generation_config="auto")

    correct_generation_config = {
        "repetition_penalty": 1.1,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
    }

    assert model_config.get_diff_sampling_param() == correct_generation_config

    # The generation config could be overridden by the user.
    override_generation_config = {"temperature": 0.5, "top_k": 5}

    model_config = ModelConfig(
        model_id,
        generation_config="auto",
        override_generation_config=override_generation_config,
    )

    override_result = correct_generation_config.copy()
    override_result.update(override_generation_config)

    assert model_config.get_diff_sampling_param() == override_result

    # When generation_config is set to "vllm" and override_generation_config
    # is set, the override_generation_config should be used directly.
    model_config = ModelConfig(
        model_id,
        generation_config="vllm",
        override_generation_config=override_generation_config,
    )

    assert model_config.get_diff_sampling_param() == override_generation_config

    # `default_max_new_tokens` is the default, not the `max_new_tokens` cap.
    model_config = ModelConfig(
        model_id,
        generation_config="vllm",
        override_generation_config={
            "default_max_new_tokens": 8,
            "max_new_tokens": 64,
        },
    )
    assert model_config.get_diff_sampling_param() == {"max_tokens": 8}


@pytest.mark.parametrize(
    "generation_config, value", [("vllm", 0), ("vllm", "8"), ("/a/folder", 8)]
)
def test_default_max_new_tokens_rejected(generation_config, value):
    with pytest.raises(ValidationError, match="default_max_new_tokens"):
        ModelConfig(
            "Qwen/Qwen2.5-1.5B-Instruct",
            generation_config=generation_config,
            override_generation_config={"default_max_new_tokens": value},
        )


def test_override_generation_config_warns_on_unsupported_keys():
    with patch("vllm.config.model.logger.warning_once") as warning:
        ModelConfig(
            "Qwen/Qwen2.5-1.5B-Instruct",
            generation_config="vllm",
            override_generation_config={"temperature": 0.5, "default_max_tokens": 8},
        )
    assert "default_max_tokens" in [c.args[1] for c in warning.mock_calls]


@pytest.mark.parametrize(
    "pt_load_map_location",
    [
        DEVICE_TYPE,
        {"": DEVICE_TYPE},
    ],
)
def test_load_config_pt_load_map_location(pt_load_map_location):
    load_config = LoadConfig(pt_load_map_location=pt_load_map_location)
    config = VllmConfig(load_config=load_config)

    assert config.load_config.pt_load_map_location == pt_load_map_location


@pytest.mark.parametrize(
    ("model_id", "max_model_len", "expected_max_len", "should_raise"),
    [
        ("BAAI/bge-reranker-base", None, 512, False),
        ("BAAI/bge-reranker-base", 256, 256, False),
        ("BAAI/bge-reranker-base", 513, 512, True),
        ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", None, 131072, False),
        ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", 131073, 131072, True),
    ],
)
def test_get_and_verify_max_len(
    model_id, max_model_len, expected_max_len, should_raise
):
    """Test get_and_verify_max_len with different configurations."""
    model_config = ModelConfig(model_id)

    if should_raise:
        with pytest.raises(ValueError):
            model_config.get_and_verify_max_len(max_model_len)
    else:
        actual_max_len = model_config.get_and_verify_max_len(max_model_len)
        assert actual_max_len == expected_max_len


@pytest.mark.parametrize("max_model_len", [None, 1024])
@pytest.mark.parametrize(
    ("rope_parameters", "expected_max_len"),
    [
        ({"rope_type": "default"}, 4096),
        ({"rope_type": "linear", "factor": 2.0}, 8192),
        ({"rope_type": "longrope"}, 2048),
    ],
)
def test_get_and_verify_max_len_with_nope_layers(
    max_model_len, rope_parameters, expected_max_len
):
    """NoPE layers do not prevent deriving or scaling the context length."""
    from transformers import PreTrainedConfig

    from vllm.config.model import _get_and_verify_max_len
    from vllm.transformers_utils.model_arch_config_convertor import (
        ModelArchConfigConvertorBase,
    )

    hf_config = PreTrainedConfig(
        max_position_embeddings=4096,
        original_max_position_embeddings=2048,
    )
    hf_config.rope_parameters = {
        "full_attention": None,
        "sliding_attention": rope_parameters,
    }
    model_arch_config = ModelArchConfigConvertorBase(hf_config, hf_config).convert()

    actual_max_len = _get_and_verify_max_len(
        hf_config=hf_config,
        model_arch_config=model_arch_config,
        tokenizer_config=None,
        max_model_len=max_model_len,
        disable_sliding_window=False,
        sliding_window=None,
    )

    assert actual_max_len == (max_model_len or expected_max_len)
    assert hf_config.rope_parameters["full_attention"] is None


@pytest.mark.parametrize(
    ("max_model_len", "expected_max_len"),
    [(None, 2048), (-1, 2048), (4096, 4096)],
)
def test_get_and_verify_max_len_without_length_key(max_model_len, expected_max_len):
    """-1 (auto) resolves like None when the config has no length key."""
    from transformers import PreTrainedConfig

    from vllm.config.model import _get_and_verify_max_len
    from vllm.transformers_utils.model_arch_config_convertor import (
        ModelArchConfigConvertorBase,
    )

    hf_config = PreTrainedConfig()
    model_arch_config = ModelArchConfigConvertorBase(hf_config, hf_config).convert()

    actual_max_len = _get_and_verify_max_len(
        hf_config=hf_config,
        model_arch_config=model_arch_config,
        tokenizer_config=None,
        max_model_len=max_model_len,
        disable_sliding_window=False,
        sliding_window=None,
    )

    assert actual_max_len == expected_max_len


@pytest.mark.parametrize(
    ("rope_type", "factor", "expected_max_len"),
    [
        # 32768 already scaled from 8192 by 4
        ("yarn", 4.0, 32768),
        # sarvam-105b: declares factor 40 but only serves 131072 of it
        ("deepseek_yarn", 40.0, 32768),
        ("deepseek_llama_scaling", 40.0, 32768),
        # Gemma 4 conversions with `factor` declare the extended window
        ("proportional", 8.0, 32768),
        # Other scaling still multiplies
        ("linear", 4.0, 131072),
    ],
)
def test_get_and_verify_max_len_already_scaled(rope_type, factor, expected_max_len):
    """YaRN variants and proportional RoPE must not re-apply `factor` to
    max_position_embeddings.

    Transformers treats max_position_embeddings as the final context length
    for these types, so scaling it again overstates the limit and lets
    requests past the end of the cos/sin cache.
    """
    from transformers import PreTrainedConfig

    from vllm.config.model import _get_and_verify_max_len
    from vllm.transformers_utils.model_arch_config_convertor import (
        ModelArchConfigConvertorBase,
    )

    hf_config = PreTrainedConfig(max_position_embeddings=32768)
    hf_config.rope_parameters = {
        "rope_type": rope_type,
        "factor": factor,
        "original_max_position_embeddings": 8192,
    }
    model_arch_config = ModelArchConfigConvertorBase(hf_config, hf_config).convert()

    actual_max_len = _get_and_verify_max_len(
        hf_config=hf_config,
        model_arch_config=model_arch_config,
        tokenizer_config=None,
        max_model_len=None,
        disable_sliding_window=False,
        sliding_window=None,
    )

    assert actual_max_len == expected_max_len


def test_get_and_verify_max_len_allow_long_max_model_len(
    caplog_vllm, disable_log_dedup
):
    """`_get_and_verify_max_len` rejects lengths past the model limit unless
    `allow_long_max_model_len=True`."""
    from transformers import PreTrainedConfig

    from vllm.config.model import _get_and_verify_max_len
    from vllm.transformers_utils.model_arch_config_convertor import (
        ModelArchConfigConvertorBase,
    )

    hf_config = PreTrainedConfig(max_position_embeddings=2048)
    model_arch_config = ModelArchConfigConvertorBase(hf_config, hf_config).convert()

    with pytest.raises(ValueError, match="--allow-long-max-model-len"):
        _get_and_verify_max_len(
            hf_config=hf_config,
            model_arch_config=model_arch_config,
            tokenizer_config=None,
            max_model_len=4096,
            disable_sliding_window=False,
            sliding_window=None,
        )

    actual_max_len = _get_and_verify_max_len(
        hf_config=hf_config,
        model_arch_config=model_arch_config,
        tokenizer_config=None,
        max_model_len=4096,
        disable_sliding_window=False,
        sliding_window=None,
        allow_long_max_model_len=True,
    )
    assert actual_max_len == 4096
    assert any("--allow-long-max-model-len" in msg for msg in caplog_vllm.messages)


def test_model_config_allow_long_max_model_len(
    monkeypatch: pytest.MonkeyPatch, caplog_vllm, disable_log_dedup
):
    """`ModelConfig.allow_long_max_model_len` overrides derived max_model_len,
    keeps `VLLM_ALLOW_LONG_MAX_MODEL_LEN` as a deprecated fallback, and lets
    the explicit flag win over `VLLM_ALLOW_LONG_MAX_MODEL_LEN=0`."""
    monkeypatch.delenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", raising=False)

    with pytest.raises(ValueError, match="--allow-long-max-model-len"):
        create_test_model_config(max_model_len=4096)

    # Explicit config field succeeds without emitting an env deprecation warning.
    caplog_vllm.clear()
    config = create_test_model_config(max_model_len=4096, allow_long_max_model_len=True)
    assert config.max_model_len == 4096
    assert config.allow_long_max_model_len is True
    assert not any(
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN" in msg for msg in caplog_vllm.messages
    )

    # Deprecated env var fallback still works and emits a deprecation warning.
    caplog_vllm.clear()
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    env_config = create_test_model_config(max_model_len=4096)
    assert env_config.max_model_len == 4096
    assert env_config.allow_long_max_model_len is True
    assert any(
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN" in msg
        and "v0.38.0" in msg
        and "--allow-long-max-model-len" in msg
        for msg in caplog_vllm.messages
    )

    # Explicit flag wins over deprecated env var set to 0.
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "0")
    override_config = create_test_model_config(
        max_model_len=4096, allow_long_max_model_len=True
    )
    assert override_config.max_model_len == 4096
    assert override_config.allow_long_max_model_len is True


def test_engine_args_allow_long_max_model_len_cli(monkeypatch: pytest.MonkeyPatch):
    """`--allow-long-max-model-len` parses via EngineArgs and reaches ModelConfig."""
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    monkeypatch.delenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", raising=False)
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())

    assert parser.parse_args([]).allow_long_max_model_len is False
    assert (
        parser.parse_args(["--allow-long-max-model-len"]).allow_long_max_model_len
        is True
    )
    assert (
        parser.parse_args(["--no-allow-long-max-model-len"]).allow_long_max_model_len
        is False
    )

    base_model = create_test_model_config().model
    args = parser.parse_args(
        [
            "--model",
            base_model,
            "--max-model-len",
            "4096",
            "--allow-long-max-model-len",
            "--skip-tokenizer-init",
        ]
    )
    model_config = EngineArgs.from_cli_args(args).create_model_config()
    assert model_config.allow_long_max_model_len is True
    assert model_config.max_model_len == 4096


def test_speculative_draft_inherits_allow_long_max_model_len(
    monkeypatch: pytest.MonkeyPatch,
):
    """Speculative draft ModelConfig inherits `allow_long_max_model_len` from
    the target ModelConfig so extended draft lengths work without the env var."""
    monkeypatch.delenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", raising=False)

    target_config = create_test_model_config(
        max_model_len=4096, allow_long_max_model_len=True
    )
    spec_config = SpeculativeConfig(
        target_model_config=target_config,
        target_parallel_config=ParallelConfig(),
        model=target_config.model,
        method="draft_model",
        num_speculative_tokens=3,
        max_model_len=4096,
    )
    assert spec_config.draft_model_config.allow_long_max_model_len is True
    assert spec_config.draft_model_config.max_model_len == 4096


class MockConfig:
    """Simple mock object for testing maybe_pull_model_tokenizer_for_runai."""

    def __init__(self, model: str, tokenizer: str):
        self.model = model
        self.tokenizer = tokenizer
        self.model_weights = None


@pytest.mark.parametrize(
    "s3_url",
    [
        "s3://example-bucket-1/model/",
        "s3://example-bucket-2/model/",
    ],
)
@patch("vllm.transformers_utils.runai_utils.ObjectStorageModel.pull_files")
def test_s3_url_model_tokenizer_paths(mock_pull_files, s3_url):
    """Test that S3 URLs create deterministic local directories for model and
    tokenizer."""
    # Mock pull_files to avoid actually downloading files during tests
    mock_pull_files.return_value = None

    # Create first mock and run the method
    config1 = MockConfig(model=s3_url, tokenizer=s3_url)
    ModelConfig.maybe_pull_model_tokenizer_for_runai(config1, s3_url, s3_url)

    # Check that model and tokenizer point to existing directories
    assert os.path.exists(config1.model), (
        f"Model directory does not exist: {config1.model}"
    )
    assert os.path.isdir(config1.model), (
        f"Model path is not a directory: {config1.model}"
    )
    assert os.path.exists(config1.tokenizer), (
        f"Tokenizer directory does not exist: {config1.tokenizer}"
    )
    assert os.path.isdir(config1.tokenizer), (
        f"Tokenizer path is not a directory: {config1.tokenizer}"
    )

    # Verify that the paths are different from the original S3 URL
    assert config1.model != s3_url, "Model path should be converted to local directory"
    assert config1.tokenizer != s3_url, (
        "Tokenizer path should be converted to local directory"
    )

    # Store the original paths
    created_model_dir = config1.model
    create_tokenizer_dir = config1.tokenizer

    # Create a new mock and run the method with the same S3 URL
    config2 = MockConfig(model=s3_url, tokenizer=s3_url)
    ModelConfig.maybe_pull_model_tokenizer_for_runai(config2, s3_url, s3_url)

    # Check that the new directories exist
    assert os.path.exists(config2.model), (
        f"Model directory does not exist: {config2.model}"
    )
    assert os.path.isdir(config2.model), (
        f"Model path is not a directory: {config2.model}"
    )
    assert os.path.exists(config2.tokenizer), (
        f"Tokenizer directory does not exist: {config2.tokenizer}"
    )
    assert os.path.isdir(config2.tokenizer), (
        f"Tokenizer path is not a directory: {config2.tokenizer}"
    )

    # Verify that the paths are deterministic (same as before)
    assert config2.model == created_model_dir, (
        f"Model paths are not deterministic. "
        f"Original: {created_model_dir}, New: {config2.model}"
    )
    assert config2.tokenizer == create_tokenizer_dir, (
        f"Tokenizer paths are not deterministic. "
        f"Original: {create_tokenizer_dir}, New: {config2.tokenizer}"
    )


@patch("vllm.transformers_utils.runai_utils.ObjectStorageModel.pull_files")
def test_s3_url_different_models_create_different_directories(mock_pull_files):
    """Test that different S3 URLs create different local directories."""
    # Mock pull_files to avoid actually downloading files during tests
    mock_pull_files.return_value = None

    s3_url1 = "s3://example-bucket-1/model/"
    s3_url2 = "s3://example-bucket-2/model/"

    # Create mocks with different S3 URLs and run the method
    config1 = MockConfig(model=s3_url1, tokenizer=s3_url1)
    ModelConfig.maybe_pull_model_tokenizer_for_runai(config1, s3_url1, s3_url1)

    config2 = MockConfig(model=s3_url2, tokenizer=s3_url2)
    ModelConfig.maybe_pull_model_tokenizer_for_runai(config2, s3_url2, s3_url2)

    # Verify that different URLs produce different directories
    assert config1.model != config2.model, (
        f"Different S3 URLs should create different model directories. "
        f"URL1 model: {config1.model}, URL2 model: {config2.model}"
    )
    assert config1.tokenizer != config2.tokenizer, (
        f"Different S3 URLs should create different tokenizer directories. "
        f"URL1 tokenizer: {config1.tokenizer}, "
        f"URL2 tokenizer: {config2.tokenizer}"
    )

    # Verify that both sets of directories exist
    assert os.path.exists(config1.model) and os.path.isdir(config1.model)
    assert os.path.exists(config1.tokenizer) and os.path.isdir(config1.tokenizer)
    assert os.path.exists(config2.model) and os.path.isdir(config2.model)
    assert os.path.exists(config2.tokenizer) and os.path.isdir(config2.tokenizer)


@patch("vllm.transformers_utils.runai_utils.ObjectStorageModel.pull_files")
def test_s3_url_different_model_and_tokenizer(mock_pull_files):
    """Test that when model and tokenizer are different cloud URIs,
    pull_files receives the correct URI for each."""
    mock_pull_files.return_value = None

    model_url = "s3://bucket/model/"
    tokenizer_url = "s3://bucket/tokenizer/"

    config = MockConfig(model=model_url, tokenizer=tokenizer_url)
    ModelConfig.maybe_pull_model_tokenizer_for_runai(config, model_url, tokenizer_url)

    # pull_files should be called twice: once for model, once for tokenizer
    assert mock_pull_files.call_count == 2
    # First call: model URI with allow_pattern
    assert mock_pull_files.call_args_list[0][0][0] == model_url
    # Second call: tokenizer URI with ignore_pattern
    assert mock_pull_files.call_args_list[1][0][0] == tokenizer_url


@pytest.mark.parametrize(
    ("model_id", "expected_attn_type", "expected_result", "reason"),
    [
        # pooling models
        (
            "vllm/Qwen2.5-1.5B-apeach",
            "decoder",
            True,
            "Pooling models with causal attn and LAST/ALL pooling support chunked prefill.",  # noqa: E501
        ),
        (
            "Qwen/Qwen3-Embedding-0.6B",
            "decoder",
            True,
            "Pooling models with causal attn and LAST/ALL pooling support chunked prefill.",  # noqa: E501
        ),
        (
            "Qwen/Qwen2.5-Math-PRM-7B",
            "decoder",
            False,
            "Pooling models with causal attn and LAST/STEP pooling do not support chunked prefill.",  # noqa: E501
        ),
        (
            "internlm/internlm2-1_8b-reward",
            "decoder",
            True,
            "Pooling models with causal attn and LAST/ALL pooling support chunked prefill.",  # noqa: E501
        ),
        (
            "BAAI/bge-base-en",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support chunked prefill.",  # noqa: E501
        ),
        (
            "vllm/NeuroBERT-NER",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support chunked prefill.",  # noqa: E501
        ),
        (
            "vllm/xlm-roberta-base-language-detection",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support chunked prefill.",  # noqa: E501
        ),
        (
            "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support chunked prefill.",  # noqa: E501
        ),
        (
            "vllm/e5-small",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support chunked prefill.",  # noqa: E501
        ),
        # multimodal models
        (
            "openai/clip-vit-base-patch32",
            "decoder",
            True,
            "Pooling models with causal attn and LAST/ALL pooling support chunked prefill.",  # noqa: E501
        ),
        (
            "google/siglip-base-patch16-224",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support chunked prefill.",  # noqa: E501
        ),
        # generate models
        (
            "Qwen/Qwen3-0.6B",
            "decoder",
            True,
            "Generative models support chunked prefill.",  # noqa: E501
        ),
        (
            "Qwen/Qwen3-Next-80B-A3B-Instruct",
            "hybrid",
            True,
            "Generative models support chunked prefill.",  # noqa: E501
        ),
        (
            "ibm-granite/granite-4.0-h-small",
            "hybrid",
            True,
            "Generative models support chunked prefill.",  # noqa: E501
        ),
        (
            "vllm/mamba2-130m-hf",
            "attention_free",
            True,
            "Generative models support chunked prefill.",  # noqa: E501
        ),
        # encoder_decoder models
        (
            "openai/whisper-small",
            "encoder_decoder",
            False,
            "Encoder decoder models do not support chunked prefill.",  # noqa: E501
        ),
    ],
)
def test_is_chunked_prefill_supported(
    model_id: str,
    expected_attn_type: str,
    expected_result: bool,
    reason: str,
    caplog_vllm,
):
    trust_remote_code = model_id == "internlm/internlm2-1_8b-reward"
    model_config = ModelConfig(model_id, trust_remote_code=trust_remote_code)
    assert model_config.attn_type == expected_attn_type
    with caplog_vllm.at_level(level=logging.DEBUG, logger="vllm"):
        assert model_config.is_chunked_prefill_supported == expected_result
    assert reason in caplog_vllm.text


@pytest.mark.parametrize(
    ("model_id", "expected_attn_type", "expected_result", "reason"),
    [
        # pooling models
        (
            "vllm/Qwen2.5-1.5B-apeach",
            "decoder",
            True,
            "Pooling models with causal attn and LAST/ALL pooling support prefix caching.",  # noqa: E501
        ),
        (
            "Qwen/Qwen3-Embedding-0.6B",
            "decoder",
            True,
            "Pooling models with causal attn and LAST/ALL pooling support prefix caching.",  # noqa: E501
        ),
        (
            "Qwen/Qwen2.5-Math-PRM-7B",
            "decoder",
            False,
            "Pooling models with causal attn and LAST/STEP pooling do not support prefix caching.",  # noqa: E501
        ),
        (
            "internlm/internlm2-1_8b-reward",
            "decoder",
            True,
            "Pooling models with causal attn and LAST/ALL pooling support prefix caching.",  # noqa: E501
        ),
        (
            "BAAI/bge-base-en",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support prefix caching.",  # noqa: E501
        ),
        (
            "vllm/NeuroBERT-NER",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support prefix caching.",  # noqa: E501
        ),
        (
            "vllm/xlm-roberta-base-language-detection",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support prefix caching.",  # noqa: E501
        ),
        (
            "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support prefix caching.",  # noqa: E501
        ),
        (
            "vllm/e5-small",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support prefix caching.",  # noqa: E501
        ),
        # multimodal models
        (
            "openai/clip-vit-base-patch32",
            "decoder",
            True,
            "Pooling models with causal attn and LAST/ALL pooling support prefix caching.",  # noqa: E501
        ),
        (
            "google/siglip-base-patch16-224",
            "encoder_only",
            False,
            "Pooling models with bidirectional attn do not support prefix caching.",  # noqa: E501
        ),
        # generate models
        (
            "Qwen/Qwen3-0.6B",
            "decoder",
            True,
            "Generative models support prefix caching.",  # noqa: E501
        ),
        (
            "Qwen/Qwen3-Next-80B-A3B-Instruct",
            "hybrid",
            True,
            "Generative hybrid models support prefix caching.",  # noqa: E501
        ),
        (
            "ibm-granite/granite-4.0-h-small",
            "hybrid",
            True,
            "Generative hybrid models support prefix caching.",  # noqa: E501
        ),
        (
            "vllm/mamba2-130m-hf",
            "attention_free",
            False,
            "Attention free models do not support prefix caching since the feature is still experimental.",  # noqa: E501
        ),
        # encoder_decoder models
        (
            "openai/whisper-small",
            "encoder_decoder",
            False,
            "Encoder decoder models do not support prefix caching.",  # noqa: E501
        ),
    ],
)
def test_is_prefix_caching_supported(
    model_id: str,
    expected_attn_type: str,
    expected_result: bool,
    reason: str,
    caplog_vllm,
):
    trust_remote_code = model_id == "internlm/internlm2-1_8b-reward"
    model_config = ModelConfig(model_id, trust_remote_code=trust_remote_code)
    assert model_config.attn_type == expected_attn_type
    with caplog_vllm.at_level(level=logging.DEBUG, logger="vllm"):
        assert model_config.is_prefix_caching_supported == expected_result
    assert reason in caplog_vllm.text


def test_replace_keeps_compile_factors_with_blocked_fp8_weights(tmp_path):
    """Caches keyed by the compile factors (the FlashInfer autotune cache,
    compiled graphs) must resolve to the same entry before and after replace()."""
    from transformers import LlamaConfig

    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(str(tmp_path)),
        quant_config=Fp8Config(weight_block_size=[128, 128]),
    )
    assert config.compilation_config.custom_ops.count("+quant_fp8") == 1
    before = config.compile_factors()

    copied = replace(config, cache_config=replace(config.cache_config))

    assert copied.compilation_config.custom_ops.count("+quant_fp8") == 1
    assert copied.compile_factors() == before
    # replace() shares the compilation config with the original.
    assert config.compile_factors() == before


@pytest.mark.parametrize(
    ("backend", "custom_ops", "expected"),
    [
        ("eager", [], True),
        ("eager", ["+fused_layernorm"], True),
        ("eager", ["all", "-fused_layernorm"], False),
        ("inductor", [], False),
        ("inductor", ["none", "+fused_layernorm"], True),
        ("inductor", ["none", "-fused_layernorm"], False),
    ],
)
def test_is_custom_op_enabled(backend: str, custom_ops: list[str], expected: bool):
    """Test that is_custom_op_enabled works correctly."""
    config = VllmConfig(
        compilation_config=CompilationConfig(backend=backend, custom_ops=custom_ops)
    )
    assert config.compilation_config.is_custom_op_enabled("fused_layernorm") is expected


@pytest.mark.parametrize(
    ("custom_ops", "expected"),
    [
        ([], ["+quant_fp8"]),
        (["+quant_fp8"], ["+quant_fp8"]),
        (["-quant_fp8"], ["-quant_fp8"]),
    ],
)
def test_enable_custom_op_by_default_is_idempotent(
    custom_ops: list[str], expected: list[str]
):
    config = CompilationConfig(custom_ops=custom_ops)
    config.enable_custom_op_by_default("quant_fp8")
    config.enable_custom_op_by_default("quant_fp8")
    assert config.custom_ops == expected


def test_vllm_config_defaults_are_unset():
    """Verify that optimization-level defaults are unset when not set by user."""
    # Test all optimization levels to ensure defaults work correctly
    for opt_level in OptimizationLevel:
        config = object.__new__(VllmConfig)
        config.compilation_config = CompilationConfig()
        config.optimization_level = opt_level
        config.model_config = None

        # Use the global optimization level defaults
        default_config = OPTIMIZATION_LEVEL_TO_CONFIG[opt_level]

        compilation_defaults = default_config["compilation_config"]
        assert isinstance(compilation_defaults, dict)

        # Verify that all pass_config values are unset before defaults are applied
        for pass_k in compilation_defaults["pass_config"]:
            assert is_runtime_default(
                getattr(config.compilation_config.pass_config, pass_k)
            )

        # Verify that other config values are unset before defaults are applied
        for k in compilation_defaults:
            if k != "pass_config":
                assert is_runtime_default(getattr(config.compilation_config, k))


def test_validate_mamba_align_subblock_prefill():
    """Mamba prefix caching permits prefill chunks smaller than a block."""
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=11392,
            enable_prefix_caching=True,
        ),
        model_config=SimpleNamespace(is_hybrid=True),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            max_dcp_size=1,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8192,
            long_prefill_token_threshold=4096,
            disable_chunked_mm_input=False,
        ),
        kv_transfer_config=None,
    )

    VllmConfig.validate_block_size(config)


@pytest.mark.parametrize(
    ("model_id", "compilation_config", "optimization_level"),
    [
        (
            None,
            CompilationConfig(backend="eager", custom_ops=["+quant_fp8"]),
            OptimizationLevel.O0,
        ),
        (None, CompilationConfig(), OptimizationLevel.O0),
        (None, CompilationConfig(), OptimizationLevel.O1),
        (None, CompilationConfig(), OptimizationLevel.O2),
        (None, CompilationConfig(), OptimizationLevel.O3),
        (
            "RedHatAI/Qwen3-8B-speculator.eagle3",
            CompilationConfig(backend="inductor", custom_ops=["+quant_fp8"]),
            OptimizationLevel.O2,
        ),
        (
            "RedHatAI/Qwen3-8B-speculator.eagle3",
            CompilationConfig(),
            OptimizationLevel.O0,
        ),
        (
            "RedHatAI/Qwen3-8B-speculator.eagle3",
            CompilationConfig(),
            OptimizationLevel.O1,
        ),
        (
            "RedHatAI/Qwen3-8B-speculator.eagle3",
            CompilationConfig(),
            OptimizationLevel.O2,
        ),
        (
            "RedHatAI/Qwen3-8B-speculator.eagle3",
            CompilationConfig(),
            OptimizationLevel.O3,
        ),
        ("RedHatAI/DeepSeek-V2.5-1210-FP8", CompilationConfig(), OptimizationLevel.O0),
        ("RedHatAI/DeepSeek-V2.5-1210-FP8", CompilationConfig(), OptimizationLevel.O1),
        ("RedHatAI/DeepSeek-V2.5-1210-FP8", CompilationConfig(), OptimizationLevel.O2),
        ("RedHatAI/DeepSeek-V2.5-1210-FP8", CompilationConfig(), OptimizationLevel.O3),
    ],
)
def test_vllm_config_defaults(model_id, compilation_config, optimization_level):
    """Test that optimization-level defaults are correctly applied."""
    model_config = None
    if model_id is not None:
        model_config = ModelConfig(model_id)
        vllm_config = VllmConfig(
            model_config=model_config,
            compilation_config=compilation_config,
            optimization_level=optimization_level,
        )
    else:
        vllm_config = VllmConfig(
            compilation_config=compilation_config,
            optimization_level=optimization_level,
        )
    # Use the global optimization level defaults
    default_config = OPTIMIZATION_LEVEL_TO_CONFIG[optimization_level]

    # Verify pass_config defaults (nested under compilation_config)
    compilation_config_dict = default_config["compilation_config"]
    assert isinstance(compilation_config_dict, dict)
    pass_config_dict = compilation_config_dict["pass_config"]
    for pass_k, pass_v in pass_config_dict.items():
        actual = getattr(vllm_config.compilation_config.pass_config, pass_k)
        expected = pass_v(vllm_config) if callable(pass_v) else pass_v
        assert actual == expected, (
            f"pass_config.{pass_k}: expected {expected}, got {actual}"
        )

    # Verify other compilation_config defaults
    for k, v in compilation_config_dict.items():
        if k == "pass_config":
            continue
        actual = getattr(vllm_config.compilation_config, k)
        expected = v(vllm_config) if callable(v) else v
        # On platforms without static graph support, __post_init__ forces
        # cudagraph_mode to NONE; expect that instead of the level default.
        if k == "cudagraph_mode" and not current_platform.support_static_graph_mode():
            expected = CUDAGraphMode.NONE
        assert actual == expected, (
            f"compilation_config.{k}: expected {expected}, got {actual}"
        )


def test_vllm_config_callable_defaults():
    """Test that callable defaults work in the config system.

    Verifies that lambdas in default configs can inspect VllmConfig properties
    (e.g., is_quantized, is_model_moe) to conditionally set optimization flags.
    """
    config_no_model = VllmConfig(optimization_level=OptimizationLevel.O2)

    # Callable that checks if model exists
    has_model = lambda cfg: cfg.model_config is not None
    assert has_model(config_no_model) is False

    # Test with quantized model
    quantized_model = ModelConfig("RedHatAI/Llama-3.2-1B-FP8")
    config_quantized = VllmConfig(
        model_config=quantized_model, optimization_level=OptimizationLevel.O2
    )
    enable_if_quantized = lambda cfg: (
        cfg.model_config is not None and cfg.model_config.is_quantized
    )
    assert enable_if_quantized(config_quantized) is True
    assert enable_if_quantized(config_no_model) is False

    # Test with MoE model
    moe_model = ModelConfig("deepseek-ai/DeepSeek-V2-Lite")
    config_moe = VllmConfig(
        model_config=moe_model, optimization_level=OptimizationLevel.O2
    )
    enable_if_sequential = lambda cfg: (
        cfg.model_config is not None and not cfg.model_config.is_moe
    )
    assert enable_if_sequential(config_moe) is False
    assert enable_if_sequential(config_quantized) is True


@pytest.mark.skipif(
    not current_platform.support_static_graph_mode(),
    reason="Explicit overrides may be force-overwritten without static graph support.",
)
def test_vllm_config_explicit_overrides():
    """Test that explicit property overrides work correctly with callable defaults.

    When users explicitly set configuration properties, those values
    take precedence over callable defaults, across different models and
    optimization levels.
    """
    quantized_model = ModelConfig("RedHatAI/Llama-3.2-1B-FP8")
    moe_model = ModelConfig("deepseek-ai/DeepSeek-V2-Lite")
    regular_model = ModelConfig("Qwen/Qwen1.5-7B")

    # Explicit compilation mode override on O0 (where default is NONE)
    compilation_config = CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    config = VllmConfig(
        optimization_level=OptimizationLevel.O0,
        compilation_config=compilation_config,
    )
    assert config.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE

    # Explicit pass config flags to override defaults
    pass_config = PassConfig(eliminate_noops=True, fuse_attn_quant=True)
    compilation_config = CompilationConfig(pass_config=pass_config)
    config = VllmConfig(
        optimization_level=OptimizationLevel.O0,
        compilation_config=compilation_config,
    )
    assert config.compilation_config.pass_config.eliminate_noops is True
    assert config.compilation_config.pass_config.fuse_attn_quant is True

    # Explicit cudagraph mode override on quantized model at O2
    pass_config = PassConfig(enable_qk_norm_rope_fusion=True)
    compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.NONE, pass_config=pass_config
    )
    config = VllmConfig(
        model_config=quantized_model,
        optimization_level=OptimizationLevel.O2,
        compilation_config=compilation_config,
    )
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert config.compilation_config.pass_config.enable_qk_norm_rope_fusion is (
        current_platform.is_cuda_alike() or current_platform.is_xpu()
    )
    # Mode should still use default for O2
    assert config.compilation_config.mode == CompilationMode.VLLM_COMPILE

    # Different optimization levels with same model
    config_o0 = VllmConfig(
        model_config=regular_model, optimization_level=OptimizationLevel.O0
    )
    config_o2 = VllmConfig(
        model_config=regular_model, optimization_level=OptimizationLevel.O2
    )
    assert config_o0.compilation_config.mode == CompilationMode.NONE
    assert config_o2.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert config_o0.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert (
        config_o2.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE
    )

    # Same optimization level across different model types
    config_moe_o2 = VllmConfig(
        model_config=moe_model, optimization_level=OptimizationLevel.O2
    )
    config_regular_o2 = VllmConfig(
        model_config=regular_model, optimization_level=OptimizationLevel.O2
    )
    config_quantized_o2 = VllmConfig(
        model_config=quantized_model, optimization_level=OptimizationLevel.O2
    )
    # All should have same base compilation settings at O2
    assert config_moe_o2.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert config_regular_o2.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert config_quantized_o2.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert (
        config_moe_o2.compilation_config.cudagraph_mode
        == CUDAGraphMode.FULL_AND_PIECEWISE
    )
    assert (
        config_regular_o2.compilation_config.cudagraph_mode
        == CUDAGraphMode.FULL_AND_PIECEWISE
    )

    # Override one field but not others
    pass_config = PassConfig(eliminate_noops=False)
    compilation_config = CompilationConfig(pass_config=pass_config)
    config = VllmConfig(
        model_config=regular_model,
        optimization_level=OptimizationLevel.O2,
        compilation_config=compilation_config,
    )
    # Explicit override should be respected
    assert config.compilation_config.pass_config.eliminate_noops is False
    # Other fields should still use defaults
    assert config.compilation_config.mode == CompilationMode.VLLM_COMPILE
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE


def test_fusion_pass_op_priority():
    """This test checks that custom op enablement & IR op priority
    correctly control default fusions"""
    # Default config, O2, rms_norm+quant fusion disabled
    cfg1 = VllmConfig()
    assert not cfg1.compilation_config.pass_config.fuse_norm_quant

    # rms_norm manually enabled, O1, rms_norm+quant fusion enabled
    cfg2 = VllmConfig(
        optimization_level=OptimizationLevel.O1,
        compilation_config=CompilationConfig(
            custom_ops=["+rms_norm"],
        ),
    )
    assert cfg2.compilation_config.pass_config.fuse_norm_quant

    # using custom kernel for RMSNorm via IR:
    # Note that vLLM IR only supports the non-residual rms_norm for now;
    # soon this will be resolved.
    cfg3 = VllmConfig(
        kernel_config=KernelConfig(
            ir_op_priority=IrOpPriorityConfig(rms_norm=["vllm_c"])
        )
    )
    assert cfg3.compilation_config.pass_config.fuse_norm_quant

    # block-fp8 model should enable quant_fp8 automatically
    cfg4 = VllmConfig(model_config=ModelConfig("Qwen/Qwen3-4B-FP8"))
    assert "+quant_fp8" in cfg4.compilation_config.custom_ops
    assert cfg4.compilation_config.pass_config.fuse_norm_quant


@pytest.mark.parametrize(
    "all2all_backend,enforce_eager,should_raise",
    [
        ("deepep_v2", False, True),
        ("deepep_v2", True, False),
        ("mooncake_ep_v2", False, True),
        ("mooncake_ep_v2", True, False),
        ("deepep_low_latency", False, False),
    ],
)
def test_deepep_v2_cpu_sync_requires_eager(
    monkeypatch, all2all_backend, enforce_eager, should_raise
):
    kernel_config = KernelConfig(deepep_v2_do_cpu_sync=True)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Qwen3ForCausalLM"], enforce_eager=enforce_eager
        ),
        parallel_config=SimpleNamespace(
            all2all_backend=all2all_backend, use_all2all=True
        ),
    )
    monkeypatch.setattr(
        current_platform,
        "get_default_ir_op_priority",
        lambda _: IrOpPriorityConfig(),
    )

    if should_raise:
        with pytest.raises(ValueError, match="Pass --enforce-eager"):
            kernel_config.set_platform_defaults(vllm_config)
    else:
        kernel_config.set_platform_defaults(vllm_config)


def test_scheduler_config_init():
    with pytest.raises(ValidationError):
        # Positional InitVars missing
        # (InitVars cannot have defaults otherwise they will become attributes)
        SchedulerConfig()  # type: ignore[call-arg]

    with pytest.raises(AttributeError):
        # InitVar does not become an attribute
        print(SchedulerConfig.default_factory().max_model_len)


def test_prefill_progress_is_off_by_default():
    assert SchedulerConfig.default_factory().enable_prefill_progress is False


def test_eplb_num_redundant_experts_default():
    """Test that num_redundant_experts defaults to None and can be set."""
    from vllm.config.parallel import EPLBConfig, ParallelConfig

    # Test default is None
    eplb_config = EPLBConfig()
    assert eplb_config.num_redundant_experts is None

    # Test explicit value
    eplb_config_explicit = EPLBConfig(num_redundant_experts=4)
    assert eplb_config_explicit.num_redundant_experts == 4

    # Models read num_redundant_experts without a ModelConfig, so the
    # disabled case must resolve to 0 at ParallelConfig construction.
    parallel_config = ParallelConfig(
        enable_eplb=False,
        enable_expert_parallel=False,
    )
    assert parallel_config.eplb_config.num_redundant_experts == 0

    # Test ParallelConfig validation - EPLB disabled with non-zero value
    with pytest.raises(ValidationError, match="EPLB is not enabled"):
        ParallelConfig(
            enable_eplb=False,
            enable_expert_parallel=False,
            eplb_config=EPLBConfig(num_redundant_experts=4),
        )

    # Test validation for negative value (validated in ParallelConfig)
    with pytest.raises(ValidationError, match="greater than or equal to"):
        ParallelConfig(
            enable_eplb=False,
            enable_expert_parallel=False,
            eplb_config=EPLBConfig(num_redundant_experts=-1),
        )


@pytest.mark.parametrize(
    "num_experts,tp_size,pcp_size,dp_size,expected",
    [
        (8, 8, 1, 1, 0),  # ep_size=8, divisible: 8 % 8 = 0
        (8, 8, 1, 2, 8),  # ep_size=16, ep_size > experts: need 8 redundant
        (8, 2, 1, 3, 4),  # ep_size=6, non-divisible: need 4 redundant
        (16, 4, 1, 2, 0),  # ep_size=8, divisible: 16 % 8 = 0
        (10, 4, 1, 2, 6),  # ep_size=8, non-divisible: need 6 redundant
        (7, 2, 1, 2, 1),  # ep_size=4, non-divisible: need 1 redundant
        (1, 2, 1, 2, 3),  # ep_size=4, single expert: need 3 redundant
        # The EP group spans TP x PCP x DP, so PCP must be accounted for.
        (8, 2, 2, 1, 0),  # ep_size=4, divisible: 8 % 4 = 0
        (10, 2, 2, 1, 2),  # ep_size=4, non-divisible: need 2 redundant
        (8, 2, 3, 1, 4),  # ep_size=6, non-divisible: need 4 redundant
    ],
)
def test_eplb_num_redundant_experts_auto_computation(
    num_experts, tp_size, pcp_size, dp_size, expected
):
    """Test that num_redundant_experts is correctly computed by ParallelConfig.

    The computation ensures (num_logical_experts + num_redundant_experts)
    is divisible by ep_size (= tp_size * pcp_size * dp_size).
    """
    from vllm.config.parallel import ParallelConfig

    with (
        patch(
            "vllm.config.parallel.current_platform.is_cuda_alike",
            return_value=True,
        ),
        patch(
            "vllm.config.parallel.current_platform.device_count",
            return_value=tp_size * pcp_size * dp_size,
        ),
    ):
        parallel_config = ParallelConfig(
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=pcp_size,
            data_parallel_size=dp_size,
            enable_expert_parallel=True,
            enable_eplb=True,
        )
    # num_redundant_experts should be None before computation
    assert parallel_config.eplb_config.num_redundant_experts is None

    # Call the computation method
    parallel_config.compute_eplb_num_redundant_experts(num_experts)

    # Verify the computed value matches expected
    assert parallel_config.eplb_config.num_redundant_experts == expected, (
        f"Expected num_redundant_experts={expected} for "
        f"num_experts={num_experts}, ep_size={tp_size * pcp_size * dp_size}, "
        f"got {parallel_config.eplb_config.num_redundant_experts}"
    )
    # Verify divisibility constraint
    ep_size = tp_size * pcp_size * dp_size
    total = num_experts + parallel_config.eplb_config.num_redundant_experts
    assert total % ep_size == 0, (
        f"Divisibility check failed: ({num_experts} + "
        f"{parallel_config.eplb_config.num_redundant_experts}) % {ep_size} != 0"
    )


def test_eplb_num_redundant_experts_explicit_value_preserved():
    """Test that explicitly set num_redundant_experts is not overwritten."""
    from vllm.config.parallel import EPLBConfig, ParallelConfig

    with (
        patch(
            "vllm.config.parallel.current_platform.is_cuda_alike",
            return_value=True,
        ),
        patch(
            "vllm.config.parallel.current_platform.device_count",
            return_value=8,
        ),
    ):
        parallel_config = ParallelConfig(
            tensor_parallel_size=4,
            data_parallel_size=2,
            enable_expert_parallel=True,
            enable_eplb=True,
            eplb_config=EPLBConfig(num_redundant_experts=10),
        )
    # num_redundant_experts is explicitly set
    assert parallel_config.eplb_config.num_redundant_experts == 10

    # Call the computation method - should not override
    parallel_config.compute_eplb_num_redundant_experts(num_logical_experts=8)

    # Should still be the explicit value
    assert parallel_config.eplb_config.num_redundant_experts == 10


def test_scheduler_config_rejects_zero_max_num_scheduled_tokens():
    """A zero token budget never schedules anything, so generation would hang."""
    with pytest.raises(ValidationError, match="max_num_scheduled_tokens"):
        SchedulerConfig.default_factory(max_num_scheduled_tokens=0)


@pytest.mark.parametrize(
    (
        "model_id",
        "data_parallel_size",
        "external_lb",
        "expected_needs_coordinator",
    ),
    [
        # Non-MoE model with DP=1 should not need coordinator
        ("facebook/opt-125m", 1, False, False),
        # Non-MoE model with DP>1 internal LB should need coordinator
        ("facebook/opt-125m", 2, False, True),
        # MoE model with DP=1 should not need coordinator
        ("mistralai/Mixtral-8x7B-Instruct-v0.1", 1, False, False),
        # MoE model with DP>1 internal LB should need both coordinator
        # and wave coordination
        ("mistralai/Mixtral-8x7B-Instruct-v0.1", 2, False, True),
        # MoE model with DP>1 external LB needs coordinator for wave coordination
        # (wave coordination runs in coordinator process)
        ("mistralai/Mixtral-8x7B-Instruct-v0.1", 2, True, True),
    ],
)
def test_needs_dp_coordination(
    model_id,
    data_parallel_size,
    external_lb,
    expected_needs_coordinator,
):
    """Test that DP coordinator and wave coordination are configured correctly."""
    from vllm.config import ParallelConfig

    model_config = ModelConfig(model_id)
    parallel_config = ParallelConfig(
        data_parallel_size=data_parallel_size,
        data_parallel_external_lb=external_lb,
    )
    vllm_config = VllmConfig(model_config=model_config, parallel_config=parallel_config)

    assert vllm_config.needs_dp_coordinator == expected_needs_coordinator


def test_fault_tolerance_requires_single_api_server():
    """Fault tolerance assumes one AsyncMPClient manages all engines, so it
    is incompatible with API server scale-out (_api_process_count > 1)."""
    with pytest.raises(ValueError, match="single API server"):
        ParallelConfig(enable_fault_tolerance=True, _api_process_count=2)

    # Single API server (the FT-supported topology) is accepted.
    ParallelConfig(enable_fault_tolerance=True, _api_process_count=1)


def test_renderer_num_workers_with_mm_cache():
    """Disallow renderer_num_workers > 1 with the mm processor cache only for
    pooling models, whose preprocessing runs on the renderer workers."""
    mm_model = "Qwen/Qwen2-VL-2B-Instruct"

    # Should raise: pooling + multi-worker + cache enabled (default cache_gb=4)
    with pytest.raises(ValueError, match="renderer-num-workers"):
        ModelConfig(mm_model, runner="pooling", renderer_num_workers=4)

    # Should raise: pooling + multi-worker + explicit cache size
    with pytest.raises(ValueError, match="renderer-num-workers"):
        ModelConfig(
            mm_model,
            runner="pooling",
            renderer_num_workers=2,
            mm_processor_cache_gb=1.0,
        )

    # Should pass: pooling + multi-worker + cache disabled
    config = ModelConfig(
        mm_model, runner="pooling", renderer_num_workers=4, mm_processor_cache_gb=0
    )
    assert config.renderer_num_workers == 4

    # Should pass: generate models preprocess on the dedicated mm executor
    config = ModelConfig(mm_model, renderer_num_workers=4)
    assert config.renderer_num_workers == 4

    # Should pass: single worker + cache enabled (default)
    config = ModelConfig(mm_model, renderer_num_workers=1)
    assert config.renderer_num_workers == 1


def test_renderer_num_workers_default():
    """Unset renderer_num_workers resolves to 4 for generate models (the async
    renderer path) and to 1 for pooling runners, whose multimodal preprocessing
    runs on the renderer workers and is incompatible with the cache when
    multi-threaded."""
    mm_model = "Qwen/Qwen2-VL-2B-Instruct"

    assert ModelConfig(mm_model).renderer_num_workers == 4

    # Pooling + default cache (cache_gb=4) must not trip the multi-worker check.
    assert ModelConfig(mm_model, runner="pooling").renderer_num_workers == 1

    # An explicit value is respected.
    assert ModelConfig(mm_model, renderer_num_workers=8).renderer_num_workers == 8


def test_renderer_num_workers_not_in_compile_factors():
    """The renderer pool size resolves differently for `LLM` (1) and the async
    server (4); it must not split the compile and FlashInfer autotune caches."""
    model = "Qwen/Qwen3-0.6B"
    assert (
        ModelConfig(model, renderer_num_workers=1).compile_factors()
        == ModelConfig(model, renderer_num_workers=4).compile_factors()
    )


def test_eagle_draft_model_config():
    """Test that EagleDraft model config is correctly set."""
    target_model_config = ModelConfig("meta-llama/Meta-Llama-3-8B-Instruct")
    speculative_config = SpeculativeConfig(
        model="vllm/EAGLE-LLaMA3-Instruct-8B",
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=ParallelConfig(),
    )
    draft_model_config = speculative_config.draft_model_config
    assert draft_model_config.hf_config.architectures == ["EagleLlamaForCausalLM"]
    assert draft_model_config.hf_text_config.architectures == ["EagleLlamaForCausalLM"]
    assert draft_model_config.hf_config.model_type == "eagle"
    assert draft_model_config.hf_text_config.model_type == "eagle"
    assert draft_model_config.architectures == ["EagleLlamaForCausalLM"]
    assert draft_model_config.architecture == "EagleLlamaForCausalLM"


def test_draft_sample_method_probabilistic_is_accepted():
    speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=1,
        draft_sample_method="probabilistic",
    )
    assert speculative_config.draft_sample_method == "probabilistic"


@pytest.fixture
def draft_temperature_config(tmp_path):
    from transformers import LlamaConfig

    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    ).save_pretrained(tmp_path)
    target = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=128,
    )

    def make_config(**kwargs):
        return SpeculativeConfig(
            method="draft_model",
            model=str(tmp_path),
            num_speculative_tokens=1,
            target_model_config=target,
            target_parallel_config=ParallelConfig(),
            **kwargs,
        )

    return make_config


@pytest.mark.parametrize("scale", [None, 0.0, 0.5, 1.0, 1.5])
@pytest.mark.skip_global_cleanup
def test_draft_temperature_scale_controls_proposal_sampling(
    scale, draft_temperature_config
):
    config = draft_temperature_config(
        draft_sample_method="probabilistic",
        draft_temperature_scale=scale,
    )
    assert config.draft_temperature_scale == scale
    assert config.draft_sample_method == ("greedy" if scale == 0.0 else "probabilistic")


@pytest.mark.parametrize("scale", [-0.1, float("inf"), float("nan")])
@pytest.mark.skip_global_cleanup
def test_invalid_draft_temperature_scale_is_rejected(scale):
    with pytest.raises(ValidationError, match="draft_temperature_scale"):
        SpeculativeConfig(
            method="draft_model",
            draft_sample_method="probabilistic",
            draft_temperature_scale=scale,
        )


@pytest.mark.parametrize("draft_sample_method", ["greedy", "probabilistic"])
@pytest.mark.skip_global_cleanup
def test_zero_draft_temperature_scale_logs_override(
    draft_sample_method, draft_temperature_config, caplog_vllm
):
    with caplog_vllm.at_level(logging.INFO, logger="vllm"):
        draft_temperature_config(
            draft_sample_method=draft_sample_method, draft_temperature_scale=0.0
        )
    assert (
        "draft_temperature_scale=0 selects greedy drafting" in caplog_vllm.text
    ) == (draft_sample_method == "probabilistic")


@pytest.mark.skip_global_cleanup
def test_positive_draft_temperature_scale_requires_probabilistic_sampling():
    with pytest.raises(ValueError, match="draft_sample_method='probabilistic'"):
        SpeculativeConfig(method="draft_model", draft_temperature_scale=0.5)


@pytest.mark.parametrize("method", ["ngram", "suffix"])
@pytest.mark.skip_global_cleanup
def test_draft_temperature_scale_requires_a_draft_model(method):
    with pytest.raises(ValueError, match="draft_temperature_scale is not supported"):
        SpeculativeConfig(
            method=method,
            num_speculative_tokens=1,
            draft_sample_method="probabilistic",
            draft_temperature_scale=0.5,
        )


@pytest.mark.parametrize(
    ("speculator_config_cls", "num_hash_lookahead_tokens"),
    [
        (EagleSpeculatorConfig, 1),
        (Eagle3SpeculatorConfig, 1),
        (MTPSpeculatorConfig, 1),
        (MultiModuleMTPSpeculatorConfig, 3),
        (Gemma4MTPSpeculatorConfig, 0),
        (DFlashSpeculatorConfig, 0),
        (DSparkSpeculatorConfig, 0),
        (DFlash2SpeculatorConfig, 0),
        (DSpineSpeculatorConfig, 0),
        (XPressSpeculatorConfig, 0),
        (LiLiCorrSpeculatorConfig, 0),
        (DFlySpeculatorConfig, 0),
        (NgramSpeculatorConfig, 0),
    ],
)
def test_draft_kv_lookahead_dependency(
    speculator_config_cls: type, num_hash_lookahead_tokens: int
):
    """Hashes look ahead as far as the drafter's own KV reads."""
    spec = SimpleNamespace(num_speculative_tokens=3)
    assert (
        speculator_config_cls(spec).num_hash_lookahead_tokens
        == num_hash_lookahead_tokens
    )


@pytest.mark.parametrize("model_type", ["gemma4_assistant", "gemma4_unified_assistant"])
def test_gemma4_assistant_needs_no_hash_lookahead(model_type):
    # The Gemma-4 MTP drafter reads the target's KV and writes none of its own.
    from transformers import PreTrainedConfig

    hf_config = PreTrainedConfig(architectures=["Gemma4AssistantForCausalLM"])
    hf_config.model_type = model_type
    hf_config = SpeculativeConfig.hf_config_override(hf_config)
    assert hf_config.architectures == ["Gemma4MTPModel"]
    speculative_config = SpeculativeConfig(method="ngram", num_speculative_tokens=3)
    speculative_config.method = "mtp"
    # Gemma4MTPModel declares Gemma4MTPSpeculatorConfig.
    speculative_config.draft_model_config = SimpleNamespace(
        hf_config=hf_config,
        speculator_config_class=(
            f"{Gemma4MTPSpeculatorConfig.__module__}."
            f"{Gemma4MTPSpeculatorConfig.__qualname__}"
        ),
    )

    assert isinstance(speculative_config.speculator_config, Gemma4MTPSpeculatorConfig)
    assert speculative_config.speculator_config.num_hash_lookahead_tokens == 0


def test_draft_sample_method_gumbel_is_rejected():
    with pytest.raises(ValidationError):
        SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=1,
            draft_sample_method="gumbel",
        )


def _watermarked_vllm_config() -> VllmConfig:
    config = object.__new__(VllmConfig)
    config.watermark_config = WatermarkConfig(key=42)
    config.attention_config = AttentionConfig()
    config.speculative_config = None
    return config


def test_target_only_gumbel_allows_speculative_decoding(caplog_vllm, disable_log_dedup):
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(
        key=42, allow_target_only_watermarking=True
    )
    config.speculative_config = fake_speculative_config(
        method="mtp",
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
    )

    with caplog_vllm.at_level(logging.WARNING):
        config._check_supports_watermarking()

    assert "Target-only watermarking leaves accepted draft tokens" in caplog_vllm.text


def test_speculative_watermarking_without_context_dedup_does_not_warn(
    caplog_vllm, disable_log_dedup
):
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(
        algorithm="dual_key_gumbel", key=42, deduplicate_contexts="none"
    )
    config.speculative_config = fake_speculative_config(
        method="mtp",
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
    )

    caplog_vllm.clear()
    with caplog_vllm.at_level(logging.WARNING):
        config._check_supports_watermarking()

    assert "dedup" not in caplog_vllm.text.lower()


def test_speculative_context_dedup_logs_no_unsupported_warning(
    caplog_vllm, disable_log_dedup
):
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(
        algorithm="dual_key_gumbel", key=42, deduplicate_contexts="single_turn"
    )
    config.speculative_config = fake_speculative_config(
        method="mtp",
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
    )

    caplog_vllm.clear()
    with caplog_vllm.at_level(logging.WARNING):
        config._check_supports_watermarking()

    assert "dedup" not in caplog_vllm.text.lower()


def test_gumbel_rejects_speculative_decoding_without_target_only():
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(
        algorithm="gumbel", key=42, allow_target_only_watermarking=False
    )
    config.speculative_config = fake_speculative_config(
        method="mtp",
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
    )

    with pytest.raises(ValueError, match="'gumbel'.*allow_target_only_watermarking"):
        config._check_supports_watermarking()


def test_dual_key_gumbel_warns_that_configured_alpha_is_unused(
    caplog_vllm, disable_log_dedup
):
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(
        algorithm="dual_key_gumbel", key=42, alpha=0.25
    )
    config.speculative_config = fake_speculative_config(
        method="mtp",
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
    )

    with caplog_vllm.at_level(logging.WARNING):
        config._check_supports_watermarking()

    assert "The configured alpha=0.25 is not used" in caplog_vllm.text


@pytest.mark.parametrize(
    ("alpha", "speculative"),
    [(0.1, True), (0.25, False)],
    ids=["default-alpha", "no-specdec"],
)
def test_dual_key_gumbel_alpha_warning_is_not_emitted(
    caplog_vllm, disable_log_dedup, alpha, speculative
):
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(
        algorithm="dual_key_gumbel", key=42, alpha=alpha
    )
    if speculative:
        config.speculative_config = fake_speculative_config(
            method="mtp",
            draft_sample_method="probabilistic",
            rejection_sample_method="standard",
        )

    with caplog_vllm.at_level(logging.WARNING):
        config._check_supports_watermarking()

    assert "is not used" not in caplog_vllm.text


@pytest.mark.parametrize("algorithm", ["gumbel", "dual_key_gumbel"])
def test_watermarking_allows_greedy_drafting(caplog_vllm, disable_log_dedup, algorithm):
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(algorithm=algorithm, key=42)
    config.speculative_config = fake_speculative_config(
        method="mtp",
        draft_sample_method="greedy",
        rejection_sample_method="standard",
    )

    with caplog_vllm.at_level(logging.WARNING):
        config._check_supports_watermarking()

    assert "Target-only watermarking" not in caplog_vllm.text


def test_dual_key_gumbel_alpha_applies_with_greedy_drafts(
    caplog_vllm, disable_log_dedup
):
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(
        algorithm="dual_key_gumbel", key=42, alpha=0.25
    )
    config.speculative_config = fake_speculative_config(
        method="mtp",
        draft_sample_method="greedy",
        rejection_sample_method="standard",
        parallel_drafting=False,
    )

    with caplog_vllm.at_level(logging.WARNING):
        config._check_supports_watermarking()

    assert "is not used" not in caplog_vllm.text


@pytest.mark.parametrize(
    ("method", "speculator_config_cls"),
    [
        ("eagle", None),
        ("eagle3", None),
        ("mtp", None),
        ("dspark", None),
        ("dflash", None),
        ("dflash", DFlash2SpeculatorConfig),
    ],
)
def test_dual_key_gumbel_supports_probabilistic_speculative_decoding(
    method, speculator_config_cls
):
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(algorithm="dual_key_gumbel", key=42)
    config.speculative_config = fake_speculative_config(
        speculator_config_cls,
        method=method,
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
    )

    config._check_supports_watermarking()


@pytest.mark.parametrize(
    ("speculator_config_cls", "architecture"),
    [(DSpineSpeculatorConfig, "DSpineDraftModel")],
)
def test_dual_key_gumbel_rejects_unvalidated_candidate_drafts(
    speculator_config_cls, architecture
):
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(algorithm="dual_key_gumbel", key=42)
    config.speculative_config = fake_speculative_config(
        speculator_config_cls,
        method="dflash",
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
        draft_model_config=SimpleNamespace(architectures=[architecture]),
    )
    with pytest.raises(ValueError, match="not LiLiCorr or DSpine drafters"):
        config._check_supports_watermarking()


def test_dual_key_gumbel_rejects_unsupported_speculative_method():
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(algorithm="dual_key_gumbel", key=42)
    config.speculative_config = fake_speculative_config(
        method="ngram",
        draft_sample_method="probabilistic",
        rejection_sample_method="standard",
    )

    with pytest.raises(ValueError, match="Watermarking supports only"):
        config._check_supports_watermarking()


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"rejection_sample_method": "synthetic"}, "rejection_sample_method"),
        ({"rejection_sample_method": "block"}, "rejection_sample_method"),
    ],
)
def test_dual_key_gumbel_rejects_incompatible_speculative_modes(overrides, match):
    config = _watermarked_vllm_config()
    config.watermark_config = WatermarkConfig(algorithm="dual_key_gumbel", key=42)
    values = {
        "method": "mtp",
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "standard",
        **overrides,
    }
    config.speculative_config = fake_speculative_config(**values)

    with pytest.raises(ValueError, match=match):
        config._check_supports_watermarking()


def test_gumbel_watermark_disables_beam_search_watermarking(caplog_vllm):
    enabled = _watermarked_vllm_config()._check_supports_watermarking(
        BeamSearchParams(beam_width=2, max_tokens=1)
    )

    assert not enabled
    assert "beam search requests will run without watermarking" in caplog_vllm.text


def test_gumbel_watermark_allows_unwatermarked_beam_search():
    _watermarked_vllm_config()._check_supports_watermarking(
        BeamSearchParams(beam_width=2, max_tokens=1, watermarking=False)
    )


def test_unwatermarked_beam_does_not_bypass_engine_incompatibilities():
    config = _watermarked_vllm_config()
    config.speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=1,
    )

    with pytest.raises(ValueError, match="Watermarking supports only"):
        config._check_supports_watermarking(
            BeamSearchParams(beam_width=2, max_tokens=1, watermarking=False)
        )


def test_gumbel_watermark_rejects_custom_sampler():
    with pytest.raises(ValueError, match="custom samplers are not supported"):
        _watermarked_vllm_config()._check_supports_watermarking(custom_sampler=True)


def test_watermark_key_must_fit_in_64_bits():
    with pytest.raises(ValueError, match="64 bits"):
        WatermarkConfig(key=2**64)


def test_watermark_validation_errors_do_not_quote_the_key(tmp_path):
    """Validation errors end up in logs; the input they would quote holds the key."""
    key_file = tmp_path / "watermark_key"
    key_file.write_text("42")

    for kwargs in ({"key": 2**64}, {"key": 987654321, "key_file": str(key_file)}):
        with pytest.raises(ValidationError) as error:
            WatermarkConfig(**kwargs)
        assert str(kwargs["key"]) not in str(error.value)


@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_watermark_alpha_must_be_a_probability(alpha):
    with pytest.raises(ValidationError):
        WatermarkConfig(key=42, algorithm="dual_key_gumbel", alpha=alpha)


def test_unknown_watermark_prf_is_rejected():
    with pytest.raises(ValidationError):
        pydantic.TypeAdapter(WatermarkConfig).validate_python(
            {"key": 42, "prf": "unsupported"}
        )


def test_watermark_key_is_excluded_from_serialization():
    serialized = pydantic.TypeAdapter(WatermarkConfig).dump_python(
        WatermarkConfig(key=42), mode="json"
    )

    assert "key" not in serialized


def test_watermark_key_and_key_file_are_exclusive(tmp_path):
    key_file = tmp_path / "watermark_key"
    key_file.write_text("42")

    with pytest.raises(ValidationError, match="either key or key_file"):
        WatermarkConfig(key=42, key_file=str(key_file))


@pytest.mark.parametrize("content", ["not-a-key", "-5", "+1000", "1_000", str(2**64)])
def test_invalid_watermark_key_file_is_rejected_without_quoting_it(tmp_path, content):
    key_file = tmp_path / "watermark_key"
    key_file.write_text(content)

    with pytest.raises(ValidationError, match="decimal integer") as error:
        WatermarkConfig(key_file=str(key_file))  # type: ignore[call-arg]

    assert content not in str(error.value).replace(str(key_file), "")


def test_missing_watermark_key_file_is_rejected(tmp_path):
    with pytest.raises(ValidationError, match="Cannot read watermark key file"):
        WatermarkConfig(key_file=str(tmp_path / "missing"))  # type: ignore[call-arg]


@patch("vllm.config.ModelConfig")
def test_mtp_draft_uses_model_weights_not_local_cache(mock_model_config_cls):
    """Regression test: MTP + runai_streamer should use model_weights (original
    S3 URL) for the draft model, not model (local cache dir set by
    pull_runai_model_from_obj_storage)."""
    from unittest.mock import MagicMock

    s3_url = "s3://my-bucket/Qwen3-35B-A3B-FP8"
    local_cache = "/root/.cache/vllm/assets/model_streamer/abcd1234"

    mock_draft = MagicMock()
    mock_draft.model = local_cache
    mock_draft.hf_config.model_type = "deepseek_mtp"
    mock_draft.hf_config.n_predict = None
    mock_draft.hf_config.num_nextn_predict_layers = 1
    mock_draft.hf_config.max_position_embeddings = 4096
    mock_draft.hf_text_config = mock_draft.hf_config
    mock_draft.speculator_config_class = None
    mock_draft.max_model_len = 4096
    mock_model_config_cls.return_value = mock_draft

    target_config = MagicMock()
    target_config.model = local_cache
    target_config.model_weights = s3_url
    target_config.hf_text_config.model_type = "deepseek_v3"
    target_config.quantization = None
    target_config.max_model_len = 4096
    target_config.using_transformers_backend.return_value = False

    SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=1,
        target_model_config=target_config,
        target_parallel_config=ParallelConfig(),
    )

    actual_model = mock_model_config_cls.call_args.kwargs["model"]
    assert actual_model == s3_url


def _make_qwen3_omni_dspark_configs():
    text_config = SimpleNamespace(
        hidden_size=2048,
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=152064,
    )
    target_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="qwen3_omni_moe_thinker",
            architectures=["Qwen3OmniMoeThinkerForConditionalGeneration"],
        ),
        hf_text_config=text_config,
        architectures=["Qwen3OmniMoeThinkerForConditionalGeneration"],
        get_hidden_size=lambda: 2048,
        get_total_num_hidden_layers=lambda: 48,
        get_vocab_size=lambda: 152064,
    )
    draft_hf_config = SimpleNamespace(
        model_type="qwen3",
        architectures=["Qwen3OmniDSparkModel"],
        hidden_size=2048,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        block_size=7,
        target_hidden_size=2048,
        target_layer_ids=[1, 9, 17, 25, 33],
        use_aux_hidden_state=True,
        markov_rank=64,
        markov_head_type="vanilla",
        sample_from_anchor=True,
        dspark_bonus_anchor=False,
        vocab_size=152064,
        draft_vocab_size=32000,
        mask_token_id=151669,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
    )
    draft_model_config = SimpleNamespace(
        hf_config=draft_hf_config,
        architectures=["Qwen3OmniDSparkModel"],
    )
    return target_model_config, draft_model_config


@pytest.mark.skip_global_cleanup
def test_qwen3_omni_dspark_checkpoint_contract_is_accepted():
    target_config, draft_config = _make_qwen3_omni_dspark_configs()
    _validate_qwen3_omni_dspark(target_config, draft_config, 7)


@pytest.mark.skip_global_cleanup
def test_qwen3_omni_dspark_rejects_generic_qwen3_architecture():
    target_config, draft_config = _make_qwen3_omni_dspark_configs()
    draft_config.hf_config.architectures = ["Qwen3DSparkModel"]
    draft_config.architectures = ["Qwen3DSparkModel"]

    with pytest.raises(ValueError, match="must be converted first"):
        _validate_qwen3_omni_dspark(target_config, draft_config, 7)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("block_size", 5, "trained block_size"),
        ("target_hidden_size", 4096, "target_hidden_size"),
        ("hidden_size", 4096, "draft hidden_size"),
        ("num_attention_heads", 16, "num_attention_heads"),
        ("num_key_value_heads", 8, "num_key_value_heads"),
        ("head_dim", 64, "head_dim"),
        ("target_layer_ids", [7, 48], "zero-based text-layer"),
        ("target_layer_ids", [23, 7], "strictly increasing"),
        ("use_aux_hidden_state", False, "use_aux_hidden_state=true"),
        ("markov_rank", 0, "markov_rank"),
        ("markov_head_type", "gated", "markov_head_type='vanilla'"),
        ("sample_from_anchor", False, "sample_from_anchor=true"),
        ("dspark_bonus_anchor", True, "dspark_bonus_anchor=false"),
        ("vocab_size", 0, "input vocab_size must be a positive integer"),
    ],
)
@pytest.mark.skip_global_cleanup
def test_qwen3_omni_dspark_rejects_incompatible_checkpoint_fields(field, value, error):
    target_config, draft_config = _make_qwen3_omni_dspark_configs()
    setattr(draft_config.hf_config, field, value)

    with pytest.raises(ValueError, match=error):
        _validate_qwen3_omni_dspark(target_config, draft_config, 7)


@pytest.mark.skip_global_cleanup
def test_qwen3_omni_dspark_rejects_mrope_draft_positions():
    target_config, draft_config = _make_qwen3_omni_dspark_configs()
    draft_config.hf_config.rope_parameters["mrope_section"] = [24, 20, 20]

    with pytest.raises(ValueError, match="logical 1-D RoPE"):
        _validate_qwen3_omni_dspark(target_config, draft_config, 7)


@pytest.mark.skip_global_cleanup
def test_qwen3_omni_dspark_allows_draft_only_noise_token_row():
    target_config, draft_config = _make_qwen3_omni_dspark_configs()
    draft_config.hf_config.vocab_size = 152065
    draft_config.hf_config.draft_vocab_size = 152064
    draft_config.hf_config.mask_token_id = 152064

    _validate_qwen3_omni_dspark(target_config, draft_config, 7)


@pytest.mark.skip_global_cleanup
def test_qwen3_omni_dspark_allows_smaller_input_vocabulary():
    target_config, draft_config = _make_qwen3_omni_dspark_configs()
    draft_config.hf_config.vocab_size = 151936
    draft_config.hf_config.mask_token_id = 151669

    _validate_qwen3_omni_dspark(target_config, draft_config, 7)


def test_ir_op_priority_default():
    """Test that IR op priority defaults are set correctly."""
    from vllm.config.kernel import IrOpPriorityConfig

    # Assert default is applied to ops
    priority_config = IrOpPriorityConfig.with_default(["vllm_c", "native"])
    assert priority_config.rms_norm == ["vllm_c", "native"]
    assert priority_config.fused_add_rms_norm == ["vllm_c", "native"]

    # Assert single ops override the default
    priority_config = IrOpPriorityConfig.with_default(
        ["native"], rms_norm=["oink", "native"]
    )
    assert priority_config.rms_norm == ["oink", "native"]
    assert priority_config.fused_add_rms_norm == ["native"]


@pytest.mark.parametrize("mode", [CompilationMode.NONE, CompilationMode.VLLM_COMPILE])
@pytest.mark.parametrize("backend", ["inductor", "eager"])
def test_ir_op_platform_defaults_support_sparse_gelu(mode, backend):
    """Worker initialization must not select an unregistered sparse GELU provider."""
    from vllm import ir

    config = SimpleNamespace(
        compilation_config=CompilationConfig(mode=mode, backend=backend)
    )
    priority = current_platform.get_default_ir_op_priority(config)
    expected = ["triton", "native"] if current_platform.is_cuda() else ["native"]

    with priority.set_priority():
        assert ir.ops.gelu_and_mul_sparse.get_priority() == expected


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@pytest.mark.parametrize(
    ("custom_ops", "pass_config", "triton_rope", "expected"),
    [
        # Unfused RoPE stays on Inductor codegen when compiling.
        ([], PassConfig(), True, ["native"]),
        # The custom op or a RoPE fusion keeps unfused RoPE on a kernel.
        (["+rotary_embedding"], PassConfig(), False, ["vllm_c", "native"]),
        (
            [],
            PassConfig(enable_qk_norm_rope_fusion=True),
            False,
            ["vllm_c", "native"],
        ),
        # AITER Triton RoPE comes first only when its env gate is on (ROCm).
        (["+rotary_embedding"], PassConfig(), True, ["aiter", "vllm_c", "native"]),
    ],
)
def test_rotary_embedding_platform_priority(
    custom_ops, pass_config, triton_rope, expected, monkeypatch
):
    from vllm._aiter_ops import rocm_aiter_ops

    config = SimpleNamespace(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            backend="inductor",
            custom_ops=custom_ops,
            pass_config=pass_config,
        )
    )
    try:
        with monkeypatch.context() as m:
            m.setenv("VLLM_ROCM_USE_AITER", "1")
            m.setenv("VLLM_ROCM_USE_AITER_TRITON_ROPE", "1" if triton_rope else "0")
            rocm_aiter_ops.refresh_env_variables()
            if not (current_platform.is_rocm() and rocm_aiter_ops.is_enabled()):
                expected = [p for p in expected if p != "aiter"]
            priority = current_platform.get_default_ir_op_priority(config)
    finally:
        # rocm_aiter_ops caches env values; re-read them once env is restored.
        rocm_aiter_ops.refresh_env_variables()
    assert priority.rotary_embedding == expected
    assert priority.rotary_embedding_query_only == [p for p in expected if p != "aiter"]


def test_ir_op_priority_str():
    """Test that passing a comma-delimited string works."""
    from vllm.config.kernel import IrOpPriorityConfig

    priority_config = IrOpPriorityConfig(rms_norm="vllm_c")
    assert priority_config.rms_norm == ["vllm_c"]

    priority_config = IrOpPriorityConfig(rms_norm="vllm_c,native")
    assert priority_config.rms_norm == ["vllm_c", "native"]

    priority_config = IrOpPriorityConfig(rms_norm=" native, vllm_c ")
    assert priority_config.rms_norm == ["native", "vllm_c"]

    with pytest.raises(pydantic.ValidationError):
        # must be list of only strings
        priority_config = IrOpPriorityConfig(
            rms_norm=["vllm_c", 4, "native"]  # type: ignore[list-item]
        )


def test_ir_op_priority_ctx():
    """Test that the priority-setting context sets priority correctly."""
    from vllm import ir
    from vllm.config.kernel import IrOpPriorityConfig

    priority = IrOpPriorityConfig.with_default(["native"], rms_norm=["vllm_c"])
    priority2 = IrOpPriorityConfig.with_default(
        ["native"], fused_add_rms_norm=["vllm_c"]
    )
    with priority.set_priority():
        assert ir.ops.rms_norm.get_priority() == ["vllm_c", "native"]
        assert ir.ops.fused_add_rms_norm.get_priority() == ["native"]
        with priority2.set_priority():
            assert ir.ops.rms_norm.get_priority() == ["native"]
            assert ir.ops.fused_add_rms_norm.get_priority() == ["vllm_c", "native"]

        # context restored
        assert ir.ops.rms_norm.get_priority() == ["vllm_c", "native"]
        assert ir.ops.fused_add_rms_norm.get_priority() == ["native"]

        with pytest.raises(ValueError), priority2.set_priority():
            assert ir.ops.rms_norm.get_priority() == ["native"]
            assert ir.ops.fused_add_rms_norm.get_priority() == ["vllm_c", "native"]

            raise ValueError

        # context restored even after exception
        assert ir.ops.rms_norm.get_priority() == ["vllm_c", "native"]
        assert ir.ops.fused_add_rms_norm.get_priority() == ["native"]


def test_load_config_rejects_invalid_safetensors_load_strategy():
    with pytest.raises(pydantic.ValidationError):
        LoadConfig(safetensors_load_strategy="not_a_real_strategy")


@pytest.mark.parametrize("bad_load_format", [None, 123])
def test_load_config_rejects_non_string_load_format(bad_load_format):
    with pytest.raises(pydantic.ValidationError):
        LoadConfig(load_format=bad_load_format)


# A real Qwen3-0.6B model revision that is used in the test below.
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


@patch("vllm.config.model.resolve_revision", return_value=ResolvedRevision(REVISION))
def test_revision_resolved_for_model(mock_resolve):
    model = "Qwen/Qwen3-0.6B"
    config = ModelConfig(model)
    assert isinstance(config.revision, ResolvedRevision)
    assert config.revision.resolved == REVISION
    mock_resolve.assert_any_call(model, None, config.hf_token)


@patch("vllm.config.model.resolve_revision", return_value=ResolvedRevision(REVISION))
def test_hf_token_is_excluded_from_serialization(mock_resolve):
    config = ModelConfig("Qwen/Qwen3-0.6B")
    config.hf_token = "hf_secret"

    serialized = pydantic.TypeAdapter(ModelConfig).dump_python(
        config, mode="json", fallback=str
    )

    assert "hf_token" not in serialized
    assert "hf_secret" not in repr(config)


@pytest.mark.parametrize(
    "enabled,supported,cuda_alike,tp_size,pp_size,error",
    [
        (True, True, True, 2, 1, None),
        (True, False, True, 2, 1, "not supported for this model"),
        (True, True, False, 2, 1, "requires CUDA"),
        (True, True, True, 1, 1, None),
        (True, False, False, 1, 2, None),
        (True, True, True, 2, 2, "requires PP=1"),
        (False, False, False, 2, 1, None),
    ],
)
def test_hc_sp_model_support(enabled, supported, cuda_alike, tp_size, pp_size, error):
    """Validate active HC SP configurations and ignore the flag with TP=1."""
    from vllm.model_executor.models.registry import ModelRegistry

    model = SimpleNamespace(
        architectures=["HCModel"],
        registry=ModelRegistry,
        model_arch_config=SimpleNamespace(total_num_attention_heads=8),
        multimodal_config=None,
        verify_eplb_config=lambda parallel_config: None,
    )
    parallel = ParallelConfig(
        enable_hc_sp=enabled,
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=pp_size,
        # Avoid backend auto-detection in this config-only test.
        distributed_executor_backend="mp",
    )
    with (
        patch(
            "vllm.config.model.current_platform.is_cuda_alike",
            return_value=cuda_alike,
        ),
        patch.object(ModelRegistry, "is_hc_sp_supported_model", return_value=supported),
        patch.object(ModelRegistry, "is_pp_supported_model", return_value=True),
    ):
        if error:
            with pytest.raises(ValueError, match=error):
                ModelConfig.verify_with_parallel_config(model, parallel)
        else:
            ModelConfig.verify_with_parallel_config(model, parallel)


def _replica_deployment(**parallel) -> VllmConfig:
    """A real config of an MoE model without replica support."""
    return VllmConfig(
        model_config=ModelConfig("Qwen/Qwen3-30B-A3B"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            # Avoid backend auto-detection in this config-only test.
            distributed_executor_backend="mp",
            **parallel,
        ),
    )


def test_expert_replicas_are_refused_for_models_without_support():
    from vllm.config import ExpertReplicaConfig

    with pytest.raises(ValueError, match="not supported for this model"):
        _replica_deployment(
            expert_replica_config=ExpertReplicaConfig(placement="ring1")
        )


@pytest.mark.parametrize(
    ("sleep_mode", "transfer", "error"),
    [(True, False, "sleep mode"), (False, True, "weight transfer")],
)
def test_expert_replicas_reject_weight_replacement(sleep_mode, transfer, error):
    """Replicas are copied at load: sleep mode and weight transfer are refused."""
    from vllm.config import ExpertReplicaConfig, WeightTransferConfig

    config = _replica_deployment()
    config.model_config.enable_sleep_mode = sleep_mode
    if transfer:
        config.weight_transfer_config = WeightTransferConfig(backend="nccl")
    # Replicas are enabled after construction: the model-support check of
    # construction refuses them for this model.
    config.parallel_config.expert_replica_config = ExpertReplicaConfig(
        placement="ring1"
    )
    with pytest.raises(ValueError, match=error):
        config._verify_expert_replicas()


def _replica_plan_inputs(num_replicas: int, profile: str | None, **overrides):
    """What `ExpertReplicaPlan.from_vllm_config` reads: a real parallel config
    and a text config of 6 layers of 32 experts."""
    from transformers import PreTrainedConfig

    from vllm.config import ExpertReplicaConfig

    placement = overrides.pop("placement", "hot")
    parallel = {
        "tensor_parallel_size": 4,
        "enable_expert_parallel": True,
        # Avoid backend auto-detection in this config-only test.
        "distributed_executor_backend": "mp",
        **overrides,
    }
    return SimpleNamespace(
        parallel_config=ParallelConfig(
            expert_replica_config=ExpertReplicaConfig(
                placement=placement, num_replicas=num_replicas, load_profile=profile
            ),
            **parallel,
        ),
        model_config=SimpleNamespace(
            hf_text_config=PreTrainedConfig(num_hidden_layers=6, num_local_experts=32)
        ),
    )


def _write_routed_experts_responses(path, routed) -> None:
    import io

    import numpy as np
    import pybase64 as base64

    with open(path, "w") as f:
        for ids in routed:
            buf = io.BytesIO()
            np.save(buf, ids)
            encoded = base64.b64encode(buf.getvalue()).decode()
            f.write(json.dumps({"choices": [{"routed_experts": encoded}]}) + "\n")


def test_expert_replicas_from_a_routed_experts_profile(tmp_path):
    """A profile summed from returned routed experts loads through the config
    and plans copies of the hottest experts only, each on a non-owner rank, at
    most `num_replicas` per rank."""
    import numpy as np

    from tools.expert_load_profile import expert_load_profile, routed_experts_of
    from vllm.models.muse_spark.amd import expert_replicas as er

    rng = np.random.default_rng(0)
    hot = rng.pareto(1.0, 32) + 0.01
    routed = [
        np.stack(
            [
                np.stack([rng.choice(32, 4, replace=False, p=hot / hot.sum())])
                for _ in range(6)
            ],
            axis=1,
        ).repeat(n, axis=0)
        for n in (3, 5)
    ]
    responses = tmp_path / "responses.jsonl"
    _write_routed_experts_responses(responses, [r.astype(np.uint8) for r in routed])
    profile = expert_load_profile(routed_experts_of([str(responses)]), 32)
    want = np.zeros((6, 32))
    for ids in routed:
        for layer in range(6):
            np.add.at(want[layer], ids[:, layer].ravel(), 1)
    np.testing.assert_array_equal(profile, want)
    path = tmp_path / "profile.npy"
    np.save(path, profile)

    plan = er.ExpertReplicaPlan.from_vllm_config(_replica_plan_inputs(2, str(path)))
    assert plan is not None and plan.replicas == 2
    assert plan.profile is not None
    np.testing.assert_array_equal(plan.profile, profile)
    for load in plan.profile:
        placed = er.plan_layer(load, 4, 2)
        assert placed
        assert all(load[e] > 0 for e, _, _ in placed)
        assert all(e // 8 != c for e, c, _ in placed)
        assert max(np.bincount([c for _, c, _ in placed])) <= 2
    assert er.ExpertReplicaPlan.from_vllm_config(_replica_plan_inputs(0, None)) is None


@pytest.mark.parametrize(
    "num_replicas,profile,overrides,match",
    [
        (9, (6, 32), {}, "exceeds the 8 experts"),
        (2, (6, 32), {"tensor_parallel_size": 16}, "2 to 8"),
        (2, (6, 32), {"enable_dbo": True}, "micro-batching"),
        (2, (6, 32), {"data_parallel_size": 2}, "data_parallel_size 1"),
        (2, (5, 32), {}, "has shape"),
        (2, -1, {}, "non-negative"),
        (2, 0, {}, "selects no expert"),
        (2, "missing", {}, "cannot read"),
        # 4 experts a rank: fewer than one warp of ring1 candidates.
        (0, None, {"placement": "ring1", "tensor_parallel_size": 8}, "power-of-two"),
    ],
)
def test_expert_replica_plan_rejects(
    tmp_path, num_replicas: int, profile, overrides: dict, match: str
):
    import numpy as np

    from vllm.models.muse_spark.amd import expert_replicas as er

    path = None
    if profile is not None:
        path = tmp_path / "profile.npy"
        if profile != "missing":
            shape = profile if isinstance(profile, tuple) else (6, 32)
            np.save(
                path, np.full(shape, 1.0 if isinstance(profile, tuple) else profile)
            )
    with pytest.raises(ValueError, match=match):
        er.ExpertReplicaPlan.from_vllm_config(
            _replica_plan_inputs(
                num_replicas, None if path is None else str(path), **overrides
            )
        )


@pytest.mark.parametrize(
    "replica_config,parallel,match",
    [
        ({"num_replicas": 2}, {}, "needs a load_profile"),
        ({"load_profile": "p.npy"}, {}, "num_replicas is 0"),
        ({"placement": "ring1", "num_replicas": 2}, {}, "must be unset"),
        ({"placement": "ring1", "load_profile": "p.npy"}, {}, "must be unset"),
        (
            {"placement": "ring1"},
            {"enable_expert_parallel": False},
            "needs enable_expert_parallel",
        ),
        (
            {"num_replicas": 2, "load_profile": "p.npy"},
            {"enable_expert_parallel": False},
            "needs enable_expert_parallel",
        ),
        (
            {"placement": "ring1"},
            {"expert_placement_strategy": "round_robin"},
            "linear expert placement",
        ),
        (
            {"num_replicas": 2, "load_profile": "p.npy"},
            {"enable_eplb": True, "data_parallel_size": 2},
            "cannot be combined with EPLB",
        ),
    ],
)
def test_expert_replica_config_rejects(
    replica_config: dict, parallel: dict, match: str
):
    from vllm.config import ExpertReplicaConfig

    if parallel.get("enable_eplb") and not current_platform.supports_eplb():
        pytest.skip("EPLB is not supported on this platform")
    # Keep the world size small: a larger one would trip the available-GPU
    # check first on small runners.
    parallel = {"enable_expert_parallel": True, **parallel}
    with pytest.raises(ValueError, match=match):
        ParallelConfig(
            expert_replica_config=ExpertReplicaConfig(**replica_config), **parallel
        )


@pytest.mark.parametrize(
    ("layer_types", "expected_attention"),
    [
        # Qwen3-Next / Qwen3.5 spell their attention layers "full_attention".
        (["linear_attention", "full_attention"], 1),
        # GLM-5.3-Flash and Qwen4-Exp use sparse attention, which still caches
        # every token and so must count as attention.
        (["linear_attention", "indexed_attention"], 1),
        (["linear_attention", "linear_attention"], 0),
    ],
)
def test_hybrid_layer_counts_sparse_attention_as_attention(
    layer_types, expected_attention
):
    """Sparse-attention layer types consume a full attention KV cache."""
    model_config = object.__new__(ModelConfig)
    model_config.hf_config = SimpleNamespace()
    model_config.hf_text_config = SimpleNamespace(layer_types=layer_types)
    model_config.model_arch_config = SimpleNamespace(text_model_type="glm5_next")

    parallel_config = SimpleNamespace()
    with (
        patch.object(ModelConfig, "is_hybrid", True),
        patch.object(ModelConfig, "has_noops", False),
        patch.object(ModelConfig, "is_attention_free", False),
        patch.object(
            ModelConfig,
            "get_layers_start_end_indices",
            return_value=(0, len(layer_types)),
        ),
    ):
        assert (
            model_config.get_num_layers_by_block_type(parallel_config, "attention")
            == expected_attention
        )
        assert (
            model_config.get_num_layers_by_block_type(
                parallel_config, "linear_attention"
            )
            == len(layer_types) - expected_attention
        )


@pytest.mark.parametrize("ssm_dtype", ["fp8", "int8"])
def test_mamba_ssm_cache_dtype_rejected_by_flashinfer_prefill(monkeypatch, ssm_dtype):
    """FlashInfer prefill writes the SSM state itself, without the scales, so
    8-bit state fails config validation even with FlashInfer ReplaySSM decode."""
    from vllm.config.mamba import MambaConfig
    from vllm.platforms import current_platform

    # FlashInfer prefill is gated to the SM100 family.
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda family, *args, **kwargs: family == 100,
    )
    with pytest.raises(ValueError, match="flashinfer Mamba prefill backend"):
        VllmConfig(
            cache_config=CacheConfig(
                use_replayssm=True, mamba_ssm_cache_dtype=ssm_dtype
            ),
            mamba_config=MambaConfig(
                backend=MambaBackendEnum.FLASHINFER,
                prefill_backend=MambaBackendEnum.FLASHINFER,
            ),
            device_config=DeviceConfig(device="cpu"),
        )


@pytest.mark.parametrize("ssm_dtype", ["fp8", "int8"])
def test_mamba_ssm_cache_dtype_allows_stochastic_rounding(monkeypatch, ssm_dtype):
    from vllm.config.mamba import MambaConfig
    from vllm.platforms import current_platform

    # The SR platform gate is unrelated; this checks the SSM dtype rule only.
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    config = VllmConfig(
        cache_config=CacheConfig(use_replayssm=True, mamba_ssm_cache_dtype=ssm_dtype),
        mamba_config=MambaConfig(
            backend=MambaBackendEnum.FLASHINFER, enable_stochastic_rounding=True
        ),
        device_config=DeviceConfig(device="cpu"),
    )
    assert config.mamba_config.enable_stochastic_rounding


def test_mamba_ssm_cache_dtype_requires_automatic_ssu_algorithm():
    from vllm.config.mamba import MambaConfig

    with pytest.raises(ValueError, match="requires the automatic SSU algorithm"):
        VllmConfig(
            cache_config=CacheConfig(use_replayssm=True, mamba_ssm_cache_dtype="int8"),
            mamba_config=MambaConfig(
                backend=MambaBackendEnum.FLASHINFER, ssu_algorithm="simple"
            ),
            device_config=DeviceConfig(device="cpu"),
        )


@pytest.mark.parametrize("ssm_dtype", ["fp8", "int8"])
def test_mamba_8bit_ssm_state_rejected_by_non_mamba2_layers(ssm_dtype):
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    with pytest.raises(ValueError, match="only for Mamba2"):
        MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            torch.bfloat16, "auto", ssm_dtype
        )


@pytest.mark.parametrize("ssm_dtype", ["fp8", "int8"])
def test_nemotron_h_preserves_explicit_8bit_ssm_cache_dtype(ssm_dtype):
    from transformers import PreTrainedConfig

    from vllm.model_executor.models.config import NemotronHForCausalLMConfig

    cache = CacheConfig(use_replayssm=True, mamba_ssm_cache_dtype=ssm_dtype)
    NemotronHForCausalLMConfig.update_mamba_ssm_cache_dtype(
        cache_config=cache, hf_config=PreTrainedConfig(mamba_ssm_cache_dtype="float32")
    )
    assert cache.mamba_ssm_cache_dtype == ssm_dtype


def test_layer_range_with_prefill_context_parallel(monkeypatch):
    """Workers are laid out as PP x PCP x TP: every PCP and TP rank of a
    stage gets that stage's layers, so layer counts match under an uneven
    partition."""
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "5,7")
    model_config = ModelConfig("facebook/opt-125m")  # 12 layers
    ranges = [
        model_config.get_layers_start_end_indices(
            ParallelConfig(
                tensor_parallel_size=2,
                prefill_context_parallel_size=2,
                pipeline_parallel_size=2,
                distributed_executor_backend="mp",
                rank=rank,
            )
        )
        for rank in range(8)
    ]
    assert ranges == [(0, 5)] * 4 + [(5, 12)] * 4


@pytest.mark.parametrize(
    ("attention", "num_q", "num_kv", "tp", "pcp", "dcp", "error"),
    [
        # dcp <= pcp: GQA/MQA imposes no restriction on tp_size or head ratio.
        ("gqa", 32, 8, 1, 4, 4, None),
        ("gqa", 32, 8, 4, 2, 2, None),
        ("gqa", 32, 8, 8, 2, 2, None),
        ("gqa", 16, 8, 2, 4, 4, None),
        # dcp > pcp with GQA/MQA: TP-side DCP constraints apply to dcp // pcp.
        ("gqa", 32, 8, 16, 1, 2, None),
        ("gqa", 32, 1, 4, 2, 8, None),
        ("gqa", 32, 8, 8, 1, 2, r"greater than the model's total number of KV heads"),
        ("gqa", 32, 8, 4, 2, 8, r"greater than the model's total number of KV heads"),
        ("gqa", 32, 8, 16, 1, 4, r"exceeds the maximum supported value \(2\)"),
        ("gqa", 32, 2, 8, 2, 16, r"exceeds the maximum supported value \(8\)"),
        ("gqa", 72, 8, 24, 1, 2, r"number of query heads per KV head \(9\)"),
        ("multi_kv", 32, 8, 16, 1, 8, None),
        ("multi_kv", 32, 8, 16, 2, 32, None),
        ("multi_kv", 32, 8, 8, 1, 8, None),
        ("multi_kv", 48, 8, 24, 1, 4, "multiple of"),
        # MLA is exempt from GQA/MQA head checks even when dcp > pcp.
        ("mla", 16, 16, 2, 2, 4, None),
    ],
)
def test_dcp_model_config_gqa_validation(
    tmp_path: Path,
    attention: str,
    monkeypatch,
    num_q: int,
    num_kv: int,
    tp: int,
    pcp: int,
    dcp: int,
    error: str | None,
):
    """GQA/MQA DCP TP/head checks apply only when DCP > PCP."""
    if attention == "multi_kv":
        from vllm.model_executor.models.llama import LlamaForCausalLM
        from vllm.model_executor.models.registry import ModelRegistry

        class MultiKVDCPTestModel(LlamaForCausalLM):
            supports_multi_kv_head_dcp = True

        monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
        ModelRegistry.register_model("MultiKVDCPTestModel", MultiKVDCPTestModel)

    use_mla = attention == "mla"
    if use_mla:
        hf_cfg = {
            "model_type": "deepseek_v2",
            "architectures": ["DeepseekV2ForCausalLM"],
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": num_q,
            "num_key_value_heads": num_kv,
            "kv_lora_rank": 64,
            "q_lora_rank": 64,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 8,
            "v_head_dim": 16,
            "max_position_embeddings": 512,
            "vocab_size": 64,
        }
    else:
        hf_cfg = {
            "model_type": "llama",
            "architectures": [
                "MultiKVDCPTestModel" if attention == "multi_kv" else "LlamaForCausalLM"
            ],
            "hidden_size": num_q * 16,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": num_q,
            "num_key_value_heads": num_kv,
            "max_position_embeddings": 512,
            "vocab_size": 64,
        }
    (tmp_path / "config.json").write_text(json.dumps(hf_cfg))
    model = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=512,
    )
    assert model.use_mla is use_mla
    parallel = ParallelConfig(
        tensor_parallel_size=tp,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=dcp,
        distributed_executor_backend="mp",
    )
    if error is not None:
        with pytest.raises(ValueError, match=error):
            model.verify_with_parallel_config(parallel)
        return
    model.verify_with_parallel_config(parallel)


@pytest.mark.parametrize(
    "hf_cfg",
    [
        pytest.param(
            {
                "model_type": "mamba2",
                "architectures": ["Mamba2ForCausalLM"],
                "hidden_size": 128,
                "num_hidden_layers": 2,
                "num_heads": 8,
                "head_dim": 32,
                "state_size": 16,
                "n_groups": 1,
                "vocab_size": 64,
            },
            id="mamba2",
        ),
        pytest.param(
            {
                "model_type": "nemotron_h",
                "architectures": ["NemotronHForCausalLM"],
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "mamba_num_heads": 4,
                "mamba_head_dim": 32,
                "ssm_state_size": 16,
                "n_groups": 1,
                "conv_kernel": 4,
                "hybrid_override_pattern": "M*",
                "max_position_embeddings": 512,
                "vocab_size": 64,
            },
            id="hybrid-mamba",
        ),
    ],
)
@pytest.mark.parametrize("retention_interval", [None, 0, 16, 64])
def test_mamba_config_restricts_prefix_cache_retention_interval(
    tmp_path, hf_cfg, retention_interval
):
    """Mamba and hybrid Mamba configs reject non-zero retention intervals."""
    (tmp_path / "config.json").write_text(json.dumps(hf_cfg))
    model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=512,
    )
    cache_config = CacheConfig(prefix_cache_retention_interval=retention_interval)
    if retention_interval in (0, None):
        cfg = VllmConfig(model_config=model_config, cache_config=cache_config)
        assert cfg.cache_config.prefix_cache_retention_interval == retention_interval
    else:
        with pytest.raises(ValueError, match="must be 0 or None"):
            VllmConfig(model_config=model_config, cache_config=cache_config)
