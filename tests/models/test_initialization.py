# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
from collections.abc import Generator
from contextlib import nullcontext
from functools import partial
from unittest.mock import patch

import pytest
import torch

from vllm import LLM, ModelRegistry
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.core.kv_cache_planning import (
    get_global_kv_cache_groups,
    plan_kv_cache,
)
from vllm.v1.engine.core import EngineCore as V1EngineCore

from ..utils import (
    create_new_process_for_each_test,
    requires_spawn_multiprocessing,
    wait_for_gpu_memory_to_clear,
    wait_for_memory_to_settle,
)
from .registry import (
    _TRANSFORMERS_BACKEND_MODELS,
    AUTO_EXAMPLE_MODELS,
    HF_EXAMPLE_MODELS,
    HfExampleModels,
)
from .utils import dummy_hf_overrides, skip_unavailable_models

logger = init_logger(__name__)

# This minimal list of model architectures is smaller than the total list of
# supported models. The intention is that in the "typical" regression testing
# scenario, we only test initializing these models. This subset was chosen
# to include representative examples of model varieties/workloads (conditional
# generation, sequence classification, causal LM, ranking, chat, reward model,
# multimodal, geospatial, voice, embedding, MTP)
MINIMAL_MODEL_ARCH_LIST = [
    "LlavaForConditionalGeneration",
    "Llama4ForConditionalGeneration",
    "BertForSequenceClassification",
    "Gemma3nForCausalLM",
    "JinaVLForRanking",
    "InternVLChatModel",
    "InternLM2ForRewardModel",
    "TransformersMultiModalForCausalLM",
    "Terratorch",
    "UltravoxModel",
    "DeepSeekMTPModel",
    "XLMRobertaModel",
]

# This list is the complement of the minimal list above. The intention is that
# this list of models is only tested in a "special case" i.e. most PRs should
# not test these models
OTHER_MODEL_ARCH_LIST = set(HF_EXAMPLE_MODELS.get_supported_archs()) - set(
    MINIMAL_MODEL_ARCH_LIST
)


@pytest.fixture(scope="module", autouse=True)
def fill_model_info_cache() -> None:
    # Every case builds a different model: inspect them all once, not per case.
    ModelRegistry.fill_model_info_cache()


@pytest.fixture(autouse=True)
def cleanup_gpu_memory_between_tests() -> Generator[None, None, None]:
    """Reclaim GPU memory left over by each test's subprocess.

    These tests are known to leave behind GPU memory (see the comment at
    `gpu_memory_utilization=0.80` below). Each parametrized case builds an
    LLM in a subprocess whose VRAM is only reclaimed asynchronously
    when the subprocess exits, so the leftovers can OOM a later test in this
    module (observed with the heavier multimodal archs, e.g.
    InternVLChatModel). Mirrors `clean_gpu_memory_between_tests` in the
    top-level conftest, but unconditionally for this module.
    """
    yield
    gc.collect()
    if not torch.cuda.is_available():
        return
    torch.accelerator.empty_cache()
    if current_platform.is_rocm() or current_platform.is_xpu():
        wait_for_memory_to_settle()
        return
    try:
        wait_for_gpu_memory_to_clear(
            devices=list(range(torch.accelerator.device_count())),
            threshold_ratio=0.1,
        )
    except Exception as e:
        # NVML is not usable on MIG slices (raises NVMLError_NoPermission);
        # cleanup is best-effort, so never fail a test over it.
        logger.info("Failed to clean GPU memory: %s", e)


def can_initialize(
    model_arch: str, monkeypatch: pytest.MonkeyPatch, EXAMPLE_MODELS: HfExampleModels
):
    """Initialize one model in the isolated process provided by the test."""
    model_info = EXAMPLE_MODELS.get_hf_info(model_arch)

    hf_overrides_fn = partial(
        dummy_hf_overrides,
        model_arch=model_arch,
        exist_overrides=model_info.hf_overrides,
        use_original_num_layers=getattr(model_info, "use_original_num_layers", False),
    )

    # Avoid calling model.forward()
    def _initialize_kv_caches_v1(self, vllm_config):
        layer_configs = self.model_executor.get_kv_cache_layer_configs()
        layout = resolve_kv_cache_layout(
            vllm_config,
            self.model_executor.get_supported_kv_cache_layouts(),
            [lc for layers in layer_configs for lc in layers.values()],
        )
        global_kv_cache_groups = get_global_kv_cache_groups(vllm_config, layer_configs)
        vllm_config.adjust_dcp_kv_cache_interleave_size(global_kv_cache_groups)
        self.model_executor.set_kv_cache_layout(
            layout.name, vllm_config.parallel_config.cp_kv_cache_interleave_size
        )
        scheduler_kv_cache_config, _ = plan_kv_cache(
            vllm_config,
            layer_configs,
            [10 * GiB_bytes],
            global_kv_cache_groups,
        )
        vllm_config.cache_config.num_gpu_blocks = scheduler_kv_cache_config.num_blocks
        kv_cache_groups = scheduler_kv_cache_config.kv_cache_groups
        if kv_cache_groups:
            vllm_config.cache_config.block_size = min(
                g.block_size for g in kv_cache_groups
            )

        vllm_config.validate_block_size()
        return scheduler_kv_cache_config

    if model_arch == "MoonshotKimiaForCausalLM":
        pytest.skip(
            "Kimi-Audio requires SpeechToTextConfig "
            "which is not configured in test environment"
        )

    if model_arch == "Terratorch":
        import importlib.util

        if importlib.util.find_spec("terratorch") is None:
            pytest.skip(
                "terratorch is not installed; "
                "temporarily skipped while PyPI has `lightning` quarantined "
                "(see #41376)"
            )

    if model_arch == "NexN3ForCausalLM":
        from vllm.platforms import current_platform

        if not (
            current_platform.is_cuda() and current_platform.has_device_capability(90)
        ):
            pytest.skip("Nex-N3 BF16 requires NVIDIA CUDA SM90+")

    if model_arch in ["DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"]:
        from vllm.platforms import current_platform

        capability = current_platform.get_device_capability()
        if capability and capability.major < 9:
            pytest.skip(
                f"DeepseekV32 requires Hopper (9.0+) or Blackwell (10.0+) "
                f"for FLASHMLA_SPARSE backend. Current device has compute "
                f"capability {capability.major}.{capability.minor}"
            )

    if model_arch == "Step5ForConditionalGeneration":
        from vllm.platforms import current_platform
        from vllm.platforms.interface import DeviceCapability

        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_mi3xx

            if not on_mi3xx():
                pytest.skip("Step5 on ROCm requires MI300 or MI350")
        elif (
            not current_platform.is_cuda()
            or current_platform.get_device_capability()
            not in (
                DeviceCapability(9, 0),
                DeviceCapability(10, 3),
            )
        ):
            pytest.skip("Step5 DSA requires CUDA SM90 or SM103")

    if model_arch in (
        "Inkling2ForConditionalGeneration",
        "Inkling2LoopForConditionalGeneration",
        "Inkling2DSparkModel",
    ):
        from vllm.platforms import current_platform

        if not (
            current_platform.is_cuda()
            and (
                current_platform.is_device_capability_family(100)
                or current_platform.is_device_capability(90)
                or current_platform.is_device_capability_family(120)
            )
        ):
            pytest.skip("Inkling2 requires Hopper or Blackwell")

    if model_arch in ("Mistral5ForConditionalGeneration", "Mistral5MTP"):
        from vllm.platforms import current_platform

        if not (
            current_platform.is_cuda()
            and (
                current_platform.is_device_capability(90)
                or current_platform.is_device_capability_family(100)
            )
        ):
            pytest.skip("Mistral 5 requires Hopper or datacenter Blackwell")

    if model_arch == "DeepseekV4ForConditionalGeneration":
        from vllm.platforms import current_platform

        if not (current_platform.is_cuda() or current_platform.is_rocm()):
            pytest.skip("Deepseek V4 vision is only supported on CUDA and ROCm")

    from vllm.platforms import current_platform

    # Flash runs on CUDA and on ROCm gfx950; other platforms must reject it.
    initialization_result = nullcontext()
    if model_arch in (
        "HYV4FlashForCausalLM",
        "HYV4FlashVLForConditionalGeneration",
        "HYV4DFlyModel",
    ):
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx950

            if not on_gfx950():
                initialization_result = pytest.raises(
                    NotImplementedError, match="gfx950"
                )
        elif not current_platform.is_cuda():
            initialization_result = pytest.raises(
                NotImplementedError, match="HYV4 Flash requires NVIDIA CUDA"
            )
    with (
        patch.object(V1EngineCore, "_initialize_kv_caches", _initialize_kv_caches_v1),
        monkeypatch.context() as m,
        initialization_result,
    ):
        if requires_spawn_multiprocessing() or model_arch == "Glm5NextForCausalLM":
            # The EngineCore subprocess re-imports the class and does not
            # inherit the KV-cache patch above, so it OOMs. Run in-process
            # so the patch applies.
            m.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

        # FIXME: A hack to bypass FA3 assertion because our CI's L4 GPU
        # has cc==8.9 which hasn't supported FA3 yet. Remove this hack when
        # L4 supports FA3.
        # Step1ForCausalLM requires TRITON_ATTN for use_alibi_sqrt support.
        attention_config = (
            {"backend": "TRITON_ATTN"}
            if model_arch in ("GptOssForCausalLM", "Step1ForCausalLM")
            else None
        )
        if model_arch == "WhisperForConditionalGeneration":
            m.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        kwargs = {}
        if not model_info.enable_prefix_caching:
            kwargs["enable_prefix_caching"] = False
        if model_arch in (
            "Glm5NextForCausalLM",
            "Glm5NextForConditionalGeneration",
            "Glm5NextMTPModel",
        ):
            kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

        LLM(
            model_info.default,
            tokenizer=model_info.tokenizer,
            tokenizer_mode=model_info.tokenizer_mode,
            revision=model_info.revision,
            enforce_eager=model_info.enforce_eager,
            skip_tokenizer_init=model_info.require_embed_inputs,
            enable_prompt_embeds=model_info.require_embed_inputs,
            enable_mm_embeds=model_info.require_embed_inputs,
            dtype=model_info.dtype,
            speculative_config={
                "model": model_info.speculative_model,
                "method": model_info.speculative_method,
                "num_speculative_tokens": model_info.num_speculative_tokens,
            }
            if model_info.speculative_model
            else None,
            trust_remote_code=model_info.trust_remote_code,
            max_model_len=model_info.max_model_len,
            max_num_batched_tokens=model_info.max_num_batched_tokens,
            # these tests seem to produce leftover memory
            gpu_memory_utilization=0.80,
            load_format="dummy",
            model_impl="transformers"
            if model_arch in _TRANSFORMERS_BACKEND_MODELS
            else "vllm",
            hf_overrides=hf_overrides_fn,
            max_num_seqs=model_info.max_num_seqs,
            attention_config=attention_config,
            **kwargs,
        )


@pytest.mark.parametrize(
    "model_arch",
    skip_unavailable_models(MINIMAL_MODEL_ARCH_LIST, HF_EXAMPLE_MODELS.get_hf_info),
)
@create_new_process_for_each_test()
def test_can_initialize_small_subset(model_arch: str, monkeypatch: pytest.MonkeyPatch):
    """Test initializing small subset of supported models."""
    can_initialize(model_arch, monkeypatch, HF_EXAMPLE_MODELS)


# This suite runs in its own pytest process. Reuse imports across hundreds of
# CUDA cases while keeping GPU initialization in the child.
@pytest.mark.parametrize(
    "model_arch",
    skip_unavailable_models(OTHER_MODEL_ARCH_LIST, HF_EXAMPLE_MODELS.get_hf_info),
)
@create_new_process_for_each_test("fork" if current_platform.is_cuda() else "spawn")
def test_can_initialize_large_subset(model_arch: str, monkeypatch: pytest.MonkeyPatch):
    """Test initializing large subset of supported models.

    This test covers the complement of the tests covered in the "small subset"
    test.
    """
    can_initialize(model_arch, monkeypatch, HF_EXAMPLE_MODELS)


@pytest.mark.parametrize(
    "model_arch",
    skip_unavailable_models(
        AUTO_EXAMPLE_MODELS.get_supported_archs(), AUTO_EXAMPLE_MODELS.get_hf_info
    ),
)
@create_new_process_for_each_test()
def test_implicit_converted_models(model_arch: str, monkeypatch: pytest.MonkeyPatch):
    can_initialize(model_arch, monkeypatch, AUTO_EXAMPLE_MODELS)
