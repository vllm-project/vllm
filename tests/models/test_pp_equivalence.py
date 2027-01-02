# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Each text-generation architecture that declares `SupportsPP` gives the same
prompt logprobs, greedy tokens and their logprobs with pipeline parallelism as
without it.

The registry example of each architecture is cut to a few layers and loaded
with random weights seeded by each parameter's name. Parameter names carry
global layer indices, so every pipeline layout holds the same weights, and no
checkpoint is downloaded.

CI sets `VLLM_TRITON_FORCE_FIRST_CONFIG=1`: Triton autotuning picks configs per
process by timing, so two engines could otherwise run different kernels.
Inductor does the same for the reductions of functions compiled with
`torch.compile` (Cohere's norms), so this module puts Inductor in its
deterministic mode, which picks one config without timing.
"""

import contextlib
import hashlib
import math
import os
import sys
import tempfile
from functools import partial

import numpy as np
import pytest
import torch
import torch._inductor.config as inductor_config

from vllm import ModelRegistry, SamplingParams
from vllm.config.load import LoadConfig
from vllm.inputs import TokensPrompt
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.platforms import current_platform

from ..utils import _SPAWN_CHILD_ENV, multi_gpu_test
from .registry import (
    _TEXT_GENERATION_EXAMPLE_MODELS,
    HF_EXAMPLE_MODELS,
    _HfExamplesInfo,
)
from .utils import dummy_hf_overrides, skip_unavailable_models

# Layers per pipeline size: PP=4 has two middle stages, which receive and send.
NUM_LAYERS = {2: 4, 4: 8}
LOAD_FORMAT = "pp_equivalence_random"
PROMPT_LENS = (8, 40, 100)
MAX_TOKENS = 16
# A failing worker can hang the engine instead of failing it.
CASE_TIMEOUT_S = 900

# Run at PP=2 on every PR, where multi-GPU steps have 2 GPUs. Nightly runs every
# architecture at PP=4, whose stages and cuts cover PP=2's.
MINIMAL_PP_ARCH_LIST = [
    "Qwen3ForCausalLM",  # Dense
    "Glm4MoeForCausalLM",  # Dense-only first stage
    "GptOssForCausalLM",  # MoE, sliding window, attention sinks
    "Gemma4ForCausalLM",  # Per-layer inputs, cross-layer KV sharing
    "Qwen3NextForCausalLM",  # Hybrid with linear attention
]

# Architectures that fail on main. A fix removes its entry; `strict` fails the
# test once the fix lands.
KNOWN_PP_DEFECTS: dict[str, str] = {
    "Glm5NextForCausalLM": "Declares PP without implementing it; fixed by #57121",
    "NemotronLabsDiffusionModel": "Diffusion mode rejects PP; see #52015",
}
# Decoders that modify their input before the layers, run with the Transformers
# modeling backend
TRANSFORMERS_PP_ARCHS = [
    "GPTBigCodeForCausalLM",  # Learned position embeddings
    "GraniteForCausalLM",  # Scales its input embeddings
    "CTRLLMHeadModel",  # Scales its input embeddings in place
]
# Not in the registry, because only the Transformers modeling backend supports it
TRANSFORMERS_ONLY_EXAMPLES = {"CTRLLMHeadModel": _HfExamplesInfo("Salesforce/ctrl")}
# The reduced configs keep each model's leading dense layers, which can fill a
# whole stage; these models expect an MoE layer on every stage, as real configs
# have at practical PP sizes.
MOE_ON_EVERY_STAGE: dict[str, dict[str, object]] = {
    "AfmoeForCausalLM": {"num_dense_layers": 0},
    "Lfm2MoeForCausalLM": {"num_dense_layers": 0},
    "Step3p5ForCausalLM": {"mlp_layer_types": ["sparse"] * max(NUM_LAYERS.values())},
}

# Smaller configs for models whose reduced config still overflows one 24 GB GPU
# in the PP=1 reference run.
SMALL_CONFIGS: dict[str, dict[str, object]] = {
    # The fp32 embedding of the full vocabulary takes 8 GiB, and as much again
    # while it is seeded.
    "ErgoForCausalLM": {"vocab_size": 32768},
}

# Architectures whose layers read the KV cache of an earlier layer, which must be
# on the same stage: the layer count and a `VLLM_PP_LAYER_PARTITION` that puts a
# reader on another stage than its source. Even splits keep them together.
SPLIT_KV_SHARING: dict[str, tuple[int, str]] = {
    # The reduced config shares the last layer's KV cache with the one before.
    "Gemma4ForCausalLM": (4, "3,1"),
}

# Sparse MLA backends need Hopper or newer, as in test_initialization.py, or
# AITER on ROCm.
SPARSE_MLA_ARCHS = (
    "DeepseekV32ForCausalLM",
    "Glm5NextForCausalLM",
    "GlmMoeDsaForCausalLM",
    "HYV4FlashForCausalLM",
    "HYV4ForCausalLM",
)
# Their CUDA attention has no path below Hopper.
CUDA_SM90_ARCHS = {
    "InklingForCausalLM": "Inkling's FA4 attention (SM8x support: #55078)",
}
# Architectures whose model raises on ROCm.
CUDA_ONLY_ARCHS = {"HYV4FlashForCausalLM": "HYV4 Flash requires NVIDIA CUDA"}


def _sparse_mla_supported() -> bool:
    if current_platform.is_rocm():
        from vllm._aiter_ops import rocm_aiter_ops

        # Without AITER the ROCm sparse attention indexer either raises
        # (gfx942) or reads back to the host (gfx950).
        return rocm_aiter_ops.is_enabled()
    return current_platform.has_device_capability(90)


# `TORCHINDUCTOR_DETERMINISTIC=1` alone does not last: Dynamo resets the setting
# after the first compiled frame (pytorch/pytorch#198563). A forced value
# survives. The workers import this module (`LoaderInWorkers`), so it applies
# to every process that runs the model.
inductor_config._config["deterministic"].env_value_force = True

# A spawned test child reads the cache its pytest parent filled.
if os.environ.get(_SPAWN_CHILD_ENV) != "1":
    ModelRegistry.fill_model_info_cache()
# Examples that need remote code are left out until a CI run shows their status.
PP_ARCHS = sorted(
    arch
    for arch, example in _TEXT_GENERATION_EXAMPLE_MODELS.items()
    if not example.trust_remote_code
    and (info := ModelRegistry._try_inspect_model_cls(arch))
    and info.supports_pp
)


@register_model_loader(LOAD_FORMAT)
class NameSeededWeightLoader(DummyModelLoader):
    """Dummy loading, then every floating-point parameter re-seeded from its
    name at a realistic scale, before post-load processing so that derived
    weights follow. `model_loader_extra_config={"perturb_layer": i}` seeds one
    weight of decoder layer `i` differently, for the negative control."""

    def __init__(self, load_config: LoadConfig):
        # DummyModelLoader rejects any extra config; this one reads it.
        BaseModelLoader.__init__(self, load_config)
        extra_config = load_config.model_loader_extra_config or {}
        self.perturb_layer = extra_config.get("perturb_layer")

    @torch.no_grad()
    def load_weights(self, model, model_config) -> None:
        super().load_weights(model, model_config)
        perturbed = False
        # Tied weights appear once, under the same name on every stage.
        for name, param in model.named_parameters():
            if (
                param.device.type == "meta"
                or not torch.is_floating_point(param)
                or param.element_size() < 2
            ):
                continue
            digest = hashlib.sha256(name.encode()).digest()
            seed = int.from_bytes(digest[:8], "little") >> 1
            if (
                not perturbed
                and self.perturb_layer is not None
                and f"layers.{self.perturb_layer}." in name
                and param.dim() == 2
            ):
                seed ^= 0x5BD1E995
                perturbed = True
            generator = torch.Generator(param.device).manual_seed(seed)
            values = torch.randn(param.shape, generator=generator, device=param.device)
            if name.endswith(".A"):
                # Mamba layers hold A = -exp(A_log), which must be negative.
                values = -torch.exp(0.5 * values)
            elif name.endswith("global_scale"):
                # NVFP4 global scales are positive. Marlin, the NVFP4 kernel on
                # GPUs without native FP4, produces NaN with signed draws.
                values = 1.0 + 0.1 * values
            elif param.dim() >= 2:
                values /= math.sqrt(param.shape[-1])
            else:
                values = 1.0 + 0.1 * values if "norm" in name else 0.02 * values
            param.copy_(values)


class LoaderInWorkers:
    """Worker extension (`worker_extension_cls`): it brings this module, and
    so the load format, into the workers."""


def _hf_overrides(hf_config, *, arch: str, info: _HfExamplesInfo, num_layers: int):
    hf_config = dummy_hf_overrides(
        hf_config,
        model_arch=arch,
        exist_overrides={
            **info.hf_overrides,
            **MOE_ON_EVERY_STAGE.get(arch, {}),
            **SMALL_CONFIGS.get(arch, {}),
        },
        num_hidden_layers=num_layers,
    )
    if arch == "Glm4MoeForCausalLM":
        # dummy_hf_overrides removes the dense prefix. Fill the first stage.
        hf_config.first_k_dense_replace = 2
    if arch == "EkaV1ForCausalLM":
        # EKA-1 needs one hybrid_override_pattern slot per layer.
        pattern = hf_config.hybrid_override_pattern
        hf_config.hybrid_override_pattern = (pattern * num_layers)[:num_layers]
    if arch not in hf_config.architectures:
        # The example of some text-only classes is a multimodal checkpoint; build
        # the class under test from its text config.
        text_config = hf_config.get_text_config()
        if quant_config := getattr(hf_config, "quantization_config", None):
            text_config.quantization_config = quant_config
        hf_config = text_config
    hf_config.architectures = [arch]
    return hf_config


def _run(
    vllm_runner,
    arch: str,
    pp_size: int,
    num_layers: int,
    *,
    perturb_layer: int | None = None,
    model_impl: str = "auto",
    enforce_eager: bool = True,
) -> list[dict]:
    info = TRANSFORMERS_ONLY_EXAMPLES.get(arch) or HF_EXAMPLE_MODELS.get_hf_info(arch)
    with vllm_runner(
        info.default,
        revision=info.revision,
        trust_remote_code=info.trust_remote_code,
        dtype=info.dtype,
        load_format=LOAD_FORMAT,
        model_loader_extra_config={"perturb_layer": perturb_layer},
        hf_overrides=partial(
            _hf_overrides, arch=arch, info=info, num_layers=num_layers
        ),
        model_impl=model_impl,
        pipeline_parallel_size=pp_size,
        enforce_eager=enforce_eager,
        # Piecewise graphs replay their inputs at the captured addresses
        compilation_config=None if enforce_eager else {"cudagraph_mode": "PIECEWISE"},
        max_model_len=256,
        max_num_seqs=4,
        # The model's own default, which sparse MLA backends need.
        block_size=None,
        # Autotuned kernel choices can differ between engines; the defaults do not.
        enable_flashinfer_autotune=False,
        enable_prefix_caching=False,
        worker_extension_cls=f"{__name__}.LoaderInWorkers",
    ) as vllm_model:
        llm = vllm_model.llm
        model_config = llm.llm_engine.model_config
        if model_impl == "transformers":
            assert model_config.using_transformers_backend()
        else:
            assert model_config.architecture == arch
        vocab_size = min(model_config.get_vocab_size(), 32000)
        rng = np.random.default_rng(0)
        params = SamplingParams(
            temperature=0.0,
            max_tokens=MAX_TOKENS,
            ignore_eos=True,
            prompt_logprobs=0,
            logprobs=0,
            detokenize=False,
        )
        results = []
        # One request at a time, so that every layout runs the same shapes.
        for prompt_len in PROMPT_LENS:
            token_ids = rng.integers(5, vocab_size - 1, size=prompt_len).tolist()
            (output,) = llm.generate(
                TokensPrompt(prompt_token_ids=token_ids), params, use_tqdm=False
            )
            completion = output.outputs[0]
            results.append(
                {
                    "prompt_logprobs": [
                        lp[tok].logprob
                        for tok, lp in zip(token_ids[1:], output.prompt_logprobs[1:])
                    ],
                    "tokens": list(completion.token_ids),
                    "logprobs": [
                        lp[tok].logprob
                        for tok, lp in zip(completion.token_ids, completion.logprobs)
                    ],
                }
            )
        return results


def _max_logprob_diff(ref: list[dict], test: list[dict]) -> float:
    return max(
        abs(a - b)
        for r, t in zip(ref, test)
        for key in ("prompt_logprobs", "logprobs")
        for a, b in zip(r[key], t[key])
    )


def _check_equivalent(vllm_runner, arch: str, pp_size: int, **kwargs) -> None:
    num_layers = NUM_LAYERS[pp_size]
    ref = _run(vllm_runner, arch, 1, num_layers, **kwargs)
    test = _run(vllm_runner, arch, pp_size, num_layers, **kwargs)
    assert all(math.isfinite(x) for r in ref for x in r["prompt_logprobs"])
    # Same weights and batch shapes: every correct layout is bitwise equal, and
    # a single changed weight can move the logprobs by as little as 0.1.
    assert ref == test, (
        f"PP={pp_size} logprobs differ by up to {_max_logprob_diff(ref, test)}"
    )


def _marks(arch: str) -> list[pytest.MarkDecorator]:
    marks = []
    if arch in KNOWN_PP_DEFECTS:
        marks.append(pytest.mark.xfail(strict=True, reason=KNOWN_PP_DEFECTS[arch]))
    if arch in SPARSE_MLA_ARCHS:
        marks.append(
            pytest.mark.skipif(
                not _sparse_mla_supported(),
                reason="Sparse MLA needs compute capability 9.0 or newer, "
                "or AITER on ROCm",
            )
        )
    if arch in CUDA_SM90_ARCHS:
        marks.append(
            pytest.mark.skipif(
                current_platform.is_cuda()
                and not current_platform.has_device_capability(90),
                reason=f"{CUDA_SM90_ARCHS[arch]} needs compute capability 9.0 or newer",
            )
        )
    if arch in CUDA_ONLY_ARCHS:
        marks.append(
            pytest.mark.skipif(current_platform.is_rocm(), reason=CUDA_ONLY_ARCHS[arch])
        )
    return marks


def _params(archs):
    params = skip_unavailable_models(archs, HF_EXAMPLE_MODELS.get_hf_info)
    return [
        pytest.param(p, marks=_marks(p)) if isinstance(p, str) else p for p in params
    ]


@pytest.mark.timeout(CASE_TIMEOUT_S)
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("arch", _params(MINIMAL_PP_ARCH_LIST))
def test_pp_equivalence_small_subset(vllm_runner, arch: str):
    _check_equivalent(vllm_runner, arch, 2)


@pytest.mark.timeout(CASE_TIMEOUT_S)
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("arch", TRANSFORMERS_PP_ARCHS)
def test_transformers_pp_decoder_preamble(vllm_runner, arch: str):
    """Later stages must not reapply what the decoder does before its layers."""
    _check_equivalent(vllm_runner, arch, 2, model_impl="transformers")


@pytest.mark.timeout(CASE_TIMEOUT_S)
@multi_gpu_test(num_gpus=2)
def test_transformers_pp_piecewise_cudagraphs(vllm_runner):
    """Later stages replay piecewise CUDA graphs with the received hidden states."""
    kwargs = dict(model_impl="transformers", enforce_eager=False)
    ref = _run(vllm_runner, "GraniteForCausalLM", 1, NUM_LAYERS[2], **kwargs)
    test = _run(vllm_runner, "GraniteForCausalLM", 2, NUM_LAYERS[2], **kwargs)
    # Compiled layouts are not bitwise equal, so only greedy tokens are compared
    assert [r["tokens"] for r in ref] == [t["tokens"] for t in test]


@pytest.mark.timeout(CASE_TIMEOUT_S)
@multi_gpu_test(num_gpus=4)
@pytest.mark.parametrize("arch", _params(PP_ARCHS))
def test_pp_equivalence_middle_stages(vllm_runner, arch: str):
    """PP=4: two middle stages, which both receive and send."""
    _check_equivalent(vllm_runner, arch, 4)


@pytest.mark.timeout(CASE_TIMEOUT_S)
@multi_gpu_test(num_gpus=2)
def test_pp_equivalence_detects_a_changed_weight(vllm_runner):
    """Negative control: a weight that differs on the last stage must fail."""
    arch, num_layers = MINIMAL_PP_ARCH_LIST[0], NUM_LAYERS[2]
    ref = _run(vllm_runner, arch, 1, num_layers)
    test = _run(vllm_runner, arch, 2, num_layers, perturb_layer=num_layers - 1)
    assert ref != test


@contextlib.contextmanager
def _capture_stdio():
    """Capture stdout/stderr at the FD level.

    Avoid pytest `capfd`: on ROCm/XPU, `@multi_gpu_test` spawns a child and
    cloudpickles fixtures, and `capfd` is not picklable.
    """
    with tempfile.TemporaryFile() as tmp:
        out_fd, err_fd = sys.stdout.fileno(), sys.stderr.fileno()
        saved_out, saved_err = os.dup(out_fd), os.dup(err_fd)
        try:
            os.dup2(tmp.fileno(), out_fd)
            os.dup2(tmp.fileno(), err_fd)
            yield tmp
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_out, out_fd)
            os.dup2(saved_err, err_fd)
            os.close(saved_out)
            os.close(saved_err)


@pytest.mark.timeout(CASE_TIMEOUT_S)
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("arch", SPLIT_KV_SHARING)
def test_pp_rejects_split_kv_sharing(vllm_runner, monkeypatch, arch: str):
    """A split that separates a layer from the layer whose KV cache it reads must
    fail at startup rather than produce output."""
    num_layers, partition = SPLIT_KV_SHARING[arch]
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
    with _capture_stdio() as captured:
        with pytest.raises(RuntimeError, match="Engine core initialization failed"):
            _run(vllm_runner, arch, 2, num_layers)
        captured.flush()
        captured.seek(0)
        output = captured.read().decode("utf-8", errors="replace")
    # The engine error does not carry the cause; the workers log it.
    assert "Specified KV sharing target layer" in output


def _ernie_vl_pp_overrides(hf_config):
    num_layers = NUM_LAYERS[2]
    hf_config = dummy_hf_overrides(
        hf_config,
        model_arch="Ernie4_5_VLMoeForConditionalGeneration",
        num_hidden_layers=num_layers,
        exist_overrides={
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "moe_num_experts": [4, 4],
            "moe_k": 2,
            "moe_intermediate_size": [256, 256],
            "moe_num_shared_experts": 1,
            "moe_layer_start_index": [1, 1],
            "moe_layer_end_index": [num_layers - 1, num_layers - 1],
            "max_position_embeddings": 4096,
            "tie_word_embeddings": True,
        },
    )
    # ERNIE's vision tower reads depth, not num_hidden_layers.
    if (vision_config := getattr(hf_config, "vision_config", None)) is not None:
        vision_config.depth = 1
    return hf_config


@pytest.mark.timeout(CASE_TIMEOUT_S)
@multi_gpu_test(num_gpus=2)
def test_ernie_vl_pp_preserves_visual_routing(vllm_runner, image_assets):
    """A later stage must keep the visual mask, then clear it for text input."""
    arch = "Ernie4_5_VLMoeForConditionalGeneration"
    info = HF_EXAMPLE_MODELS.get_hf_info(arch)
    prompts = [
        {
            "prompt": (
                "<|begin_of_sentence|>User: Describe the image."
                "Picture 1:<|IMAGE_START|><|image@placeholder|><|IMAGE_END|>\n"
                "Assistant: <think></think>"
            ),
            "multi_modal_data": {"image": image_assets[0].pil_image},
        },
        {
            "prompt": (
                "<|begin_of_sentence|>User: What is two plus three?\n"
                "Assistant: <think></think>"
            ),
        },
    ]
    params = SamplingParams(
        temperature=0,
        max_tokens=4,
        ignore_eos=True,
        prompt_logprobs=0,
        logprobs=0,
        detokenize=False,
    )
    results = {}
    for pp_size in (1, 2):
        with vllm_runner(
            info.default,
            revision=info.revision,
            trust_remote_code=info.trust_remote_code,
            dtype="bfloat16",
            load_format=LOAD_FORMAT,
            hf_overrides=_ernie_vl_pp_overrides,
            worker_extension_cls=f"{__name__}.LoaderInWorkers",
            pipeline_parallel_size=pp_size,
            distributed_executor_backend="mp",
            enforce_eager=True,
            max_model_len=4096,
            max_num_batched_tokens=4096,
            max_num_seqs=1,
            enable_chunked_prefill=False,
            enable_flashinfer_autotune=False,
            enable_prefix_caching=False,
            limit_mm_per_prompt={"image": 1},
        ) as vllm_model:
            llm = vllm_model.llm
            model_config = llm.llm_engine.model_config
            assert model_config.architecture == arch
            patch_id = model_config.hf_config.im_patch_id
            records = []
            for index, prompt in enumerate(prompts):
                (output,) = llm.generate([prompt], params, use_tqdm=False)
                (completion,) = output.outputs
                token_ids = output.prompt_token_ids
                assert len(output.prompt_logprobs) == len(token_ids)
                assert len(completion.logprobs) == len(completion.token_ids) == 4
                if index == 0:
                    assert token_ids.count(patch_id) > 1
                records.append(
                    {
                        "prompt_tokens": token_ids,
                        "prompt_logprobs": [
                            lp[tok].logprob
                            for tok, lp in zip(
                                token_ids[1:], output.prompt_logprobs[1:]
                            )
                        ],
                        "tokens": list(completion.token_ids),
                        "logprobs": [
                            lp[tok].logprob
                            for tok, lp in zip(
                                completion.token_ids, completion.logprobs
                            )
                        ],
                    }
                )
            results[pp_size] = records
    assert all(
        math.isfinite(value)
        for records in results.values()
        for record in records
        for key in ("prompt_logprobs", "logprobs")
        for value in record[key]
    )
    assert results[1] == results[2], (
        "ERNIE-VL PP=2 logprobs differ by up to "
        f"{_max_logprob_diff(results[1], results[2])}"
    )
