# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
import subprocess
import sys
import warnings

import pytest
import torch

from vllm.model_executor.models import (
    is_pooling_model,
    is_text_generation_model,
    supports_multimodal,
)
from vllm.model_executor.models.adapters import (
    as_embedding_model,
    as_seq_cls_model,
)
from vllm.model_executor.models.registry import (
    _MULTIMODAL_MODELS,
    _SPECULATIVE_DECODING_MODELS,
    _TEXT_GENERATION_MODELS,
    ModelRegistry,
    _ModelRegistry,
    infer_model_info,
)
from vllm.platforms import current_platform

from ..utils import create_new_process_for_each_test
from .registry import HF_EXAMPLE_MODELS

# Wrappers whose language model is built from the checkpoint config and is MoE
# there (EPLB reaches it through get_language_model()), so the class can't show it.
_EPLB_VIA_LANGUAGE_MODEL = {
    "DeepseekOCRForCausalLM",
    "DeepseekOCR2ForCausalLM",
    "DeepseekV4ForConditionalGeneration",
    "DeepseekV41ForCausalLM",
    "DeepseekVLV2ForCausalLM",
    "Dots3NoteForCausalLM",
    "Gemma4ForConditionalGeneration",
    "Gemma4UnifiedForConditionalGeneration",
    "Glm4vMoeForConditionalGeneration",
    "InternS1ForConditionalGeneration",
    "InternVLChatModel",
    "KimiK25ForConditionalGeneration",
    "KimiK31ForConditionalGeneration",
    "KimiK3ForConditionalGeneration",
    "KimiVLForConditionalGeneration",
    "MiMoV2OmniForCausalLM",
    "NemotronH_Nano_Omni_Reasoning_V3",
    "NemotronH_Omni_Reasoning_V3",
    "NemotronH_Super_Omni_Reasoning_V3",
    "Ovis2_6_MoeForCausalLM",
    "Qwen3OmniMoeThinkerForConditionalGeneration",
    "Step5ForConditionalGeneration",
    "UnlimitedOCRForCausalLM",
}


@pytest.mark.parametrize("model_arch", ModelRegistry.get_supported_archs())
def test_registry_imports(model_arch):
    # Skip if transformers version is incompatible
    model_info = HF_EXAMPLE_MODELS.get_hf_info(model_arch)
    model_info.check_transformers_version(
        on_fail="skip",
        check_max_version=False,
        check_version_reason="vllm",
    )

    if model_arch == "Terratorch":
        import importlib.util

        if importlib.util.find_spec("terratorch") is None:
            pytest.skip(
                "terratorch is not installed; "
                "temporarily skipped while PyPI has `lightning` quarantined "
                "(see #41376)"
            )

    # DSpark draft model is supported on CUDA and ROCm; stubbed to None on XPU.
    if model_arch == "DSparkDraftModel" and not (
        current_platform.is_cuda() or current_platform.is_rocm()
    ):
        pytest.skip("DSparkDraftModel is only supported on CUDA and ROCm")

    if model_arch in ("Dots3NoteForCausalLM", "Dots3NoteMTPModel") and not (
        current_platform.is_cuda()
    ):
        pytest.skip("Dots3 NOTE is only supported on CUDA")

    if model_arch in ("HYV4ForCausalLM", "HYV4MTPModel") and not (
        current_platform.is_cuda() or current_platform.is_rocm()
    ):
        pytest.skip("HY V4 is only supported on CUDA and ROCm")

    if (
        model_arch == "HYV4VLForConditionalGeneration"
        and not current_platform.is_cuda_alike()
    ):
        pytest.skip("HYV4 VL is only supported on CUDA and ROCm")

    if (
        model_arch == "DeepseekV4ForConditionalGeneration"
        and not current_platform.is_cuda_alike()
    ):
        pytest.skip("Deepseek V4 vision is only supported on CUDA and ROCm")

    # Ensure all model classes can be imported successfully
    model_cls = ModelRegistry._try_load_model_cls(model_arch)
    assert model_cls is not None

    # The declaration in the registry table matches the class, both ways (the
    # indexer's "auto" dtype has no class attribute to check against).
    declared = ModelRegistry._try_inspect_model_cls(model_arch)
    inferred = infer_model_info(model_cls)
    if model_arch in _EPLB_VIA_LANGUAGE_MODEL and "multimodal" in inferred.features:
        assert "eplb" not in inferred.features, "infers eplb now; drop it from the set"
        inferred = dataclasses.replace(inferred, features=inferred.features | {"eplb"})
    assert dataclasses.replace(declared, indexer_kv_dtype=None) == inferred

    if model_arch in _SPECULATIVE_DECODING_MODELS:
        return  # Ignore these models which do not have a unified format

    if model_arch in _TEXT_GENERATION_MODELS or model_arch in _MULTIMODAL_MODELS:
        assert is_text_generation_model(model_cls)

    # All vLLM models should be convertible to a pooling model
    assert is_pooling_model(as_seq_cls_model(model_cls))
    assert is_pooling_model(as_embedding_model(model_cls))

    if model_arch in _MULTIMODAL_MODELS:
        assert supports_multimodal(model_cls)


@pytest.mark.parametrize(
    "model_arch,is_mm,score_type",
    [
        ("LlamaForCausalLM", False, "bi-encoder"),
        ("LlavaForConditionalGeneration", True, "bi-encoder"),
        ("Step5ForCausalLM", False, "bi-encoder"),
        ("Step5ForConditionalGeneration", True, "bi-encoder"),
        ("DeepseekV41ForCausalLM", True, "bi-encoder"),
        ("BertForSequenceClassification", False, "cross-encoder"),
        ("RobertaForSequenceClassification", False, "cross-encoder"),
        ("XLMRobertaForSequenceClassification", False, "cross-encoder"),
        ("GteNewModel", False, "bi-encoder"),
        ("GteNewForSequenceClassification", False, "cross-encoder"),
        ("HF_ColBERT", False, "late-interaction"),
    ],
)
def test_registry_model_property(model_arch, is_mm, score_type):
    model_info = ModelRegistry._try_inspect_model_cls(model_arch)
    assert model_info is not None

    assert ("multimodal" in model_info.features) is is_mm
    assert model_info.score_type == score_type


@pytest.mark.parametrize(
    "model_arch,is_pp",
    [
        ("DeepseekV2ForCausalLM", True),
        ("Qwen2VLForConditionalGeneration", True),
    ],
)
def test_registry_is_pp(model_arch, is_pp):
    model_info = ModelRegistry._try_inspect_model_cls(model_arch)
    assert model_info is not None

    assert ("pp" in model_info.features) is is_pp


@pytest.mark.parametrize(
    "model_arch,supported",
    [
        ("Qwen4ExpForCausalLM", True),
        ("Qwen4ExpForConditionalGeneration", True),
        ("Qwen4ExpMTP", True),
        ("LlamaForCausalLM", False),
    ],
)
def test_registry_supports_hc_sp(model_arch, supported):
    """HC SP is opt-in for each model implementation, including MTP."""
    model_info = ModelRegistry._try_inspect_model_cls(model_arch)
    assert model_info is not None
    assert ("hc_sp" in model_info.features) is supported


@create_new_process_for_each_test()
@pytest.mark.parametrize(
    "model_arch",
    ["LlavaForConditionalGeneration", "Qwen2VLForConditionalGeneration"],
)
def test_registry_inspect_does_not_init_cuda(model_arch):
    """Inspecting a model must not import it: these architectures initialize
    CUDA at import time, and inspection reads only the declaration."""
    if not current_platform.is_cuda_alike():
        pytest.skip("Requires a CUDA-like platform")

    assert ModelRegistry._try_inspect_model_cls(model_arch) is not None
    assert not torch.cuda.is_initialized()

    ModelRegistry._try_load_model_cls(model_arch)
    if not torch.cuda.is_initialized():
        warnings.warn(
            "This model no longer initializes CUDA on import. "
            "Please test using a different one.",
            stacklevel=2,
        )


@pytest.mark.parametrize(
    "model_arch,supported",
    [
        # ReplaySSM is opt-in per model.
        ("NemotronHForCausalLM", True),
        ("NemotronH_Nano_VL_V2", True),
        ("NemotronH_Omni_Reasoning_V3", True),
        (
            "KimiLinearForCausalLM",
            not (current_platform.is_rocm() or current_platform.is_xpu()),
        ),
        ("KimiK3ForConditionalGeneration", not current_platform.is_rocm()),
        ("Qwen3_5ForCausalLM", True),
        ("Qwen3_5MoeForCausalLM", True),
        ("Qwen3_5ForConditionalGeneration", True),
        ("Qwen3_5MoeForConditionalGeneration", True),
        *(
            pytest.param(
                arch,
                True,
                marks=pytest.mark.skipif(
                    not current_platform.is_cuda_alike(),
                    reason="Qwen4Exp supports CUDA and ROCm only",
                ),
            )
            for arch in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")
        ),
        ("Mamba2ForCausalLM", False),
        ("Zamba2ForCausalLM", False),
    ],
)
def test_registry_supports_replayssm(model_arch, supported):
    model_info = ModelRegistry._try_inspect_model_cls(model_arch)
    assert model_info is not None
    assert ("replayssm" in model_info.features) is supported


def test_register_model_infers_model_info():
    """Without model_info, a class's facts are inferred from it, also when it
    replaces a declared architecture; a lazy string is inferred on lookup."""
    registry = _ModelRegistry(
        {"OPTForCausalLM": ModelRegistry.models["OPTForCausalLM"]}
    )
    registry.register_model("OPTForCausalLM", torch.nn.Identity)
    assert registry._try_inspect_model_cls("OPTForCausalLM") == infer_model_info(
        torch.nn.Identity
    )
    registry.register_model("MyNewForCausalLM", "torch.nn:Identity")
    assert registry._try_inspect_model_cls("MyNewForCausalLM").tasks == set()


def test_registry_import_stays_light():
    """Importing the registry and reading a declaration must not import the
    model loader or attention layer (that would leak into forked workers);
    checked in a clean interpreter."""
    code = (
        "import sys\n"
        "from vllm.model_executor.models.registry import ModelRegistry\n"
        "assert ModelRegistry._try_inspect_model_cls('LlamaForCausalLM')\n"
        "bad = [m for m in ('vllm.model_executor.model_loader',\n"
        "    'vllm.model_executor.layers.attention.attention') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_weight_utils_atomic_writer_reexport():
    """`weight_utils.atomic_writer` keeps working for existing users. Checked
    in its own process: importing `weight_utils` pulls in the model loader."""
    code = (
        "from vllm.model_executor.model_loader import weight_utils\n"
        "from vllm.utils.file_utils import atomic_writer\n"
        "assert weight_utils.atomic_writer is atomic_writer\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_hf_registry_coverage():
    untested_archs = (
        ModelRegistry.get_supported_archs() - HF_EXAMPLE_MODELS.get_supported_archs()
    )

    assert not untested_archs, (
        "Please add the following architectures to "
        f"`tests/models/registry.py`: {untested_archs}"
    )
