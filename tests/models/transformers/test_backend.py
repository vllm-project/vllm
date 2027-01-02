# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test the functionality of the Transformers modeling backend."""

import ast
import contextlib
import json
import os
import tempfile
from collections import Counter
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
import transformers
from packaging.version import Version
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMultimodalLM,
    PreTrainedConfig,
    core_model_loading,
)
from transformers.conversion_mapping import WeightConverter, WeightRenaming
from transformers.utils.generic import is_flash_attention_requested

from vllm import PoolingParams
from vllm.assets.image import ImageAsset
from vllm.config import (
    ModelConfig,
    ParallelConfig,
    PoolerConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.engine.arg_utils import EngineArgs
from vllm.lora.layers import MergedQKVParallelLinearWithLoRA
from vllm.lora.request import LoRARequest
from vllm.model_executor import model_loader
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.model_loader.reload import (
    finish_reload,
    record_metadata_for_reloading,
    start_reload,
)
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.transformers import causal
from vllm.model_executor.models.transformers.base import Base
from vllm.model_executor.models.transformers.causal import (
    _OpaqueBaseModel,
    probe_output_head,
    stub_base_model,
    to_output_head,
)
from vllm.model_executor.models.transformers.fusers import (
    AttentionFuser,
    MMEncoderAttentionFuser,
)
from vllm.model_executor.models.transformers.fusers.attention import (
    VLLM_ATTN_IMPL,
    VLLM_MM_ENCODER_ATTN_IMPL,
)
from vllm.model_executor.models.transformers.multimodal import MultiModalMixin
from vllm.model_executor.models.transformers.utils import infer_dynamic_arg_dims
from vllm.model_executor.models.utils import (
    ShardId,
    StageMissingLayer,
    WeightsMapper,
    _model_to_pp_missing_layer_names,
)
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    PackedvLLMParameter,
    PerTensorScaleParameter,
    RowvLLMParameter,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.utils import group_and_batch_mm_items
from vllm.utils.torch_utils import set_default_torch_dtype

from ...config_utils import create_test_model_config, create_test_vllm_config
from ...conftest import HfRunner, VllmRunner
from ...single_rank_group import SingleRankGroup, override_parallel_groups
from ...utils import create_new_process_for_each_test, multi_gpu_test, prep_prompts
from ..registry import HF_EXAMPLE_MODELS
from ..utils import check_embeddings_close, check_logprobs_close


@pytest.fixture(scope="function", autouse=True)
def enable_pickle(monkeypatch):
    """`LLM.apply_model` requires pickling a function."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")


def get_model(arch: str) -> str:
    model_info = HF_EXAMPLE_MODELS.get_hf_info(arch)
    model_info.check_transformers_version(on_fail="skip")
    return model_info.default


def count_modules(model, cls: type) -> int:
    return sum(isinstance(m, cls) for m in model.modules())


def count_fusers(model) -> dict[str, int]:
    counts = Counter(type(f).__name__ for fs in model.fusers.values() for f in fs)
    return dict(counts)


def check_implementation(
    runner_ref: type[HfRunner | VllmRunner],
    runner_test: type[VllmRunner],
    example_prompts: list[str],
    model: str,
    kwargs_ref: dict[str, Any] | None = None,
    kwargs_test: dict[str, Any] | None = None,
    num_fused: dict[str, int] | None = None,
    **kwargs,
):
    if num_fused is None:
        num_fused = {"GLUFuser": 1, "QKVFuser": 1}
    if kwargs_ref is None:
        kwargs_ref = {}
    if kwargs_test is None:
        kwargs_test = {}

    max_tokens = 32
    num_logprobs = 5

    args = (example_prompts, max_tokens, num_logprobs)

    with runner_test(model, **kwargs_test, **kwargs) as model_test:
        model_config = model_test.llm.llm_engine.model_config
        assert model_config.using_transformers_backend()

        num_layers = model_config.hf_config.get_text_config().num_hidden_layers
        expected = {name: n * num_layers for name, n in num_fused.items()}
        for counts in model_test.apply_model(count_fusers):
            assert {name: counts.get(name, 0) for name in expected} == expected

        tp_size = kwargs_test.get("tensor_parallel_size", 1)
        from vllm.model_executor.layers.attention import Attention

        counts = model_test.apply_model(partial(count_modules, cls=Attention))
        assert counts == [num_layers] * tp_size

        outputs_test = model_test.generate_greedy_logprobs(*args)

    with runner_ref(model, **kwargs_ref) as model_ref:
        if isinstance(model_ref, VllmRunner):
            outputs_ref = model_ref.generate_greedy_logprobs(*args)
        else:
            outputs_ref = model_ref.generate_greedy_logprobs_limit(*args)

    check_logprobs_close(
        outputs_0_lst=outputs_ref,
        outputs_1_lst=outputs_test,
        name_0="ref",
        name_1="test",
    )


@pytest.mark.parametrize(
    "model,model_impl,num_fused,trust_remote_code",
    [
        ("meta-llama/Llama-3.2-1B-Instruct", "transformers", None, False),
        ("vllm/Ilama-3.2-1B", "auto", None, True),
        ("allenai/OLMoE-1B-7B-0924", "transformers", {"QKVFuser": 1}, False),  # MoE
    ],
)
def test_models(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    example_prompts: list[str],
    model: str,
    model_impl: str,
    num_fused: dict[str, int] | None,
    trust_remote_code: bool,
) -> None:
    check_implementation(
        hf_runner,
        vllm_runner,
        example_prompts,
        model,
        kwargs_ref={"trust_remote_code": trust_remote_code},
        num_fused=num_fused,
        model_impl=model_impl,
        trust_remote_code=trust_remote_code,
    )


def test_output_head_transform(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    example_prompts: list[str],
) -> None:
    """ModernBERT decoder transforms the hidden states (dense -> act -> norm) before
    its biased output embeddings, `decoder`. In float32 because this tiny model has
    near-tied logits in bfloat16."""
    check_implementation(
        hf_runner,
        vllm_runner,
        example_prompts,
        "jhu-clsp/ettin-decoder-17m",
        kwargs_ref={"dtype": "float32"},
        kwargs_test={"dtype": "float32"},
        # `Wi` already holds the input and gate projections
        num_fused={"GLUFuser": 0, "QKVFuser": 1},
        model_impl="transformers",
    )


OUTPUT_HEAD_KWARGS = dict(
    model_impl="transformers",
    load_format="dummy",
    hf_overrides={"num_hidden_layers": 1},
    max_model_len=512,
    gpu_memory_utilization=0.5,
)


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("target", ["decoder", "lm_head.dense"])
@create_new_process_for_each_test("spawn")
def test_output_head_lora(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    example_prompts: list[str],
    tmp_path,
    target: str,
) -> None:
    """An adapter on the output embeddings, by their checkpoint name (Ettin's
    `decoder`), applies as in PEFT, also under TP. Layers of the kept head run per
    sampled token rather than per token, so adapters on them are refused."""
    from peft import LoraConfig, PeftModel, get_peft_model

    model = "jhu-clsp/ettin-decoder-17m"
    torch.manual_seed(0)
    # Random rather than zero `lora_B`, so that the adapter changes the logits
    config = LoraConfig(target_modules=[target], init_lora_weights=False)
    base_model = AutoModelForCausalLM.from_pretrained(model)
    get_peft_model(base_model, config).save_pretrained(tmp_path)
    args = (example_prompts, 8, 5)  # prompts, max tokens, logprobs
    # The head's logits, as `HfRunner`'s logprobs skip what it applies before `decoder`
    greedy = dict(do_sample=False, output_logits=True, return_dict_in_generate=True)
    hf_outputs = []
    with hf_runner(model) as hf_model:
        peft_model = PeftModel.from_pretrained(hf_model.model, tmp_path)
        tokenizer = hf_model.tokenizer
        for prompt in example_prompts:
            inputs = hf_model.wrap_device(tokenizer(prompt, return_tensors="pt"))
            output = peft_model.generate(**inputs, **greedy, max_new_tokens=8)
            token_ids = output.sequences[0, inputs["input_ids"].shape[1] :].tolist()
            steps = [x[0].float().log_softmax(-1).topk(5) for x in output.logits]
            top5 = [dict(zip(i.tolist(), v.tolist())) for v, i in steps]
            hf_outputs.append((token_ids, tokenizer.decode(token_ids), top5))
    # LoRA's kernels need half precision
    kwargs = dict(
        model_impl="transformers",
        dtype="bfloat16",
        enable_lora=True,
        enable_lora_embedding_modules=True,
    )
    lora = LoRARequest(target, 1, str(tmp_path))
    with vllm_runner(model, tensor_parallel_size=2, **kwargs) as vllm_model:
        base_outputs = vllm_model.generate_greedy_logprobs(*args)
        vllm_outputs = vllm_model.generate_greedy_logprobs(*args, lora_request=lora)
    assert [o[0] for o in vllm_outputs] != [o[0] for o in base_outputs]
    check_logprobs_close(
        outputs_0_lst=hf_outputs, outputs_1_lst=vllm_outputs, name_0="hf", name_1="vllm"
    )


@create_new_process_for_each_test("spawn")
def test_output_head_fallback(
    vllm_runner: type[VllmRunner], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A head that cannot run without its base model falls back to `lm_head`."""
    # Disable multiprocessing so that the patch applies to the engine
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    def forward(self, *args, **kwargs):
        raise AttributeError("'_OpaqueBaseModel' object has no attribute 'weight'")

    monkeypatch.setattr(causal._OpaqueBaseModel, "forward", forward)
    with vllm_runner("jhu-clsp/ettin-decoder-17m", **OUTPUT_HEAD_KWARGS) as model_test:
        has_head = model_test.apply_model(lambda model: model.opaque_head is not None)
        assert has_head == [False]


def test_eagle3_mm(vllm_runner: type[VllmRunner], tmp_path) -> None:
    """EAGLE-3 runs on a composite VLM whose decoder records the aux hidden states."""
    model = "HuggingFaceTB/SmolVLM-256M-Instruct"
    draft_config = AutoConfig.from_pretrained(model).text_config
    draft_config.architectures = ["LlamaForCausalLMEagle3"]
    draft_config.num_hidden_layers = 1
    draft_config.save_pretrained(tmp_path)

    with vllm_runner(
        model,
        model_impl="transformers",
        load_format="dummy",
        max_model_len=2048,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=0.5,
        speculative_config={
            "method": "eagle3",
            "model": str(tmp_path),
            "num_speculative_tokens": 2,
        },
    ) as llm:
        llm.generate_greedy(["Hello"], max_tokens=8)


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.27.0"),
    reason="Granite Docling's processor takes `fine_route` from Transformers 5.27",
)
def test_processor_kwarg_reaches_the_image_encoder() -> None:
    """Granite Docling's `fine_route` processor kwarg gives each tile four times as
    many image tokens, so Transformers' image encoder has to take it too."""
    model_id = "ibm-granite/granite-docling-v2-500m"
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )
    result = mm_processor(
        prompt="<image>",
        mm_items=mm_processor.info.parse_mm_data(
            {"image": ImageAsset("stop_sign").pil_image}
        ),
        hf_processor_mm_kwargs={"fine_route": True},
    )
    _, kwargs = next(group_and_batch_mm_items(result["mm_kwargs"]["image"]))

    with torch.device("meta"):
        model = AutoModel.from_config(AutoConfig.from_pretrained(model_id))
    encoder = MultiModalMixin._get_modality_embeddings(
        SimpleNamespace(model=model), "image"
    )
    encoder_kwargs: dict[str, Any] = {}
    stub = SimpleNamespace(
        _get_modality_embeddings=lambda modality: encoder,
        _process_vision_input=lambda *args, **kwargs: encoder_kwargs.update(kwargs),
    )
    MultiModalMixin._process_image_input(stub, **kwargs)
    assert encoder_kwargs.get("fine_route") is True


def test_infer_dynamic_arg_dims():
    """Unannotated and tensor arguments are dynamic, unless a non-`None` default
    means they are passed as a plain value (e.g. Gemma 4's `logits_to_keep=0`)."""

    class Encoder(nn.Module):
        def forward(
            self,
            pixel_values,
            position_ids: torch.Tensor,
            mask: torch.BoolTensor | None = None,
            grid: tuple[int, int] = (1, 1),
            tiles: list[torch.Tensor] | None = None,
            use_cache=False,
            logits_to_keep: int | torch.Tensor = 0,
            **kwargs,
        ):
            pass

    dynamic = ("pixel_values", "position_ids", "mask")
    assert infer_dynamic_arg_dims(Encoder) == dict.fromkeys(dynamic, 0)
    assert infer_dynamic_arg_dims(Encoder, dim=1) == dict.fromkeys(dynamic, 1)


def test_mm_encoder_attn_impl_flash():
    """Transformers only takes the `cu_seqlens` branch if it thinks flash is used."""
    assert is_flash_attention_requested(
        requested_attention_implementation=VLLM_MM_ENCODER_ATTN_IMPL
    )


def test_hybrid_attention(vllm_runner: type[VllmRunner]) -> None:
    prompts, _, _ = prep_prompts(4, (800, 801))
    kwargs_ref = {"max_model_len": 8192, "enforce_eager": True}
    kwargs_test = {"model_impl": "transformers", **kwargs_ref}
    check_implementation(
        vllm_runner,
        vllm_runner,
        prompts,
        model="vllm/tiny-random-Gemma2ForCausalLM",
        kwargs_ref=kwargs_ref,
        kwargs_test=kwargs_test,
    )


def test_whole_graph_compile(
    vllm_runner: type[VllmRunner], example_prompts: list[str]
) -> None:
    """Compiling attention and the KV-cache op into one Inductor graph must
    match eager, so vllm:: ops have to receive eager strides."""
    kwargs_ref = {"model_impl": "transformers", "max_model_len": 2048}
    kwargs_test = {
        **kwargs_ref,
        "compilation_config": {"mode": 2, "backend": "inductor"},
    }
    check_implementation(
        vllm_runner,
        vllm_runner,
        example_prompts,
        model="Qwen/Qwen3-0.6B",
        kwargs_ref={**kwargs_ref, "enforce_eager": True},
        kwargs_test=kwargs_test,
    )


def get_sinks(model) -> dict[int, torch.Tensor]:
    """The sink tensor each attention layer was handed, keyed by layer index."""
    sinks = {}
    for i, (prefix, fuser) in model.attention_fusers.items():
        if (sink := fuser.sinks(model.get_submodule(prefix))) is not None:
            sinks[i] = sink.float().cpu()
    return sinks


def test_sinks(hf_runner: type[HfRunner], vllm_runner: type[VllmRunner]) -> None:
    """Learnable attention sinks must reach the attention layers.

    Only the attention impl can apply them, so if they are not passed to
    `Attention` they are dropped and every softmax is subtly wrong.
    """
    from vllm.platforms import current_platform

    if not (current_platform.is_xpu() or current_platform.has_device_capability(90)):
        pytest.skip("Attention sinks need FlashAttention 3, TRTLLM or XPU attention")

    model = "tiny-random/gpt-oss-bf16"
    with vllm_runner(
        model, model_impl="transformers", max_model_len=1024, enforce_eager=True
    ) as model_test:
        assert model_test.llm.llm_engine.model_config.using_transformers_backend()
        sinks = model_test.apply_model(get_sinks)[0]

    with hf_runner(model, dtype="bfloat16") as model_ref:
        layers = model_ref.model.model.get_decoder().layers
        expected = {i: layer.self_attn.sinks.float() for i, layer in enumerate(layers)}

    assert sinks.keys() == expected.keys()
    for i, sink in sinks.items():
        torch.testing.assert_close(sink, expected[i].cpu())


def test_mla(vllm_runner: type[VllmRunner], example_prompts: list[str]) -> None:
    model = "vllm/tiny-random-DeepseekV2ForCausalLM"
    args = (example_prompts, 32, 5)
    kwargs: dict[str, Any] = {"max_model_len": 2048, "enforce_eager": True}

    with vllm_runner(model, model_impl="transformers", **kwargs) as model_test:
        model_config = model_test.llm.llm_engine.model_config
        assert model_config.using_transformers_backend()
        num_layers = model_config.hf_config.get_text_config().num_hidden_layers
        from vllm.model_executor.layers.attention import MLAAttention

        counts = model_test.apply_model(partial(count_modules, cls=MLAAttention))
        assert counts == [num_layers]
        outputs_test = model_test.generate_greedy_logprobs(*args)

    with vllm_runner(model, model_impl="auto") as model_ref:
        outputs_ref = model_ref.generate_greedy_logprobs(*args)

    check_logprobs_close(
        outputs_0_lst=outputs_ref,
        outputs_1_lst=outputs_test,
        name_0="native",
        name_1="transformers",
    )


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize(
    "model, num_fused",
    [
        ("meta-llama/Llama-3.2-1B-Instruct", None),
        # Packed qkv_proj sliced with global offsets in the forward
        ("microsoft/Phi-4-mini-instruct", {"PackedQKVFuser": 1}),
    ],
)
def test_distributed(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    example_prompts,
    model: str,
    num_fused: dict[str, int] | None,
):
    kwargs = {"model_impl": "transformers", "tensor_parallel_size": 2}
    check_implementation(
        hf_runner,
        vllm_runner,
        example_prompts,
        model,
        kwargs_test=kwargs,
        num_fused=num_fused,
    )


@pytest.mark.parametrize(
    "model, quantization_kwargs",
    [
        ("vllm/TinyLlama-1.1B-Chat-v0.3-AWQ", {}),
        ("LnL-AI/TinyLlama-1.1B-Chat-v1.0-GPTQ-4bit", {}),
    ],
)
@pytest.mark.parametrize("max_tokens", [32])
@pytest.mark.parametrize("num_logprobs", [5])
def test_quantization(
    vllm_runner: type[VllmRunner],
    example_prompts: list[str],
    model: str,
    quantization_kwargs: dict[str, str],
    max_tokens: int,
    num_logprobs: int,
) -> None:
    with vllm_runner(
        model,
        model_impl="auto",
        enforce_eager=True,
        **quantization_kwargs,
    ) as vllm_model:
        vllm_outputs = vllm_model.generate_greedy_logprobs(
            example_prompts, max_tokens=max_tokens, num_logprobs=num_logprobs
        )

    with vllm_runner(
        model,
        model_impl="transformers",
        enforce_eager=True,
        **quantization_kwargs,
    ) as vllm_model:
        model_config = vllm_model.llm.llm_engine.model_config
        assert model_config.using_transformers_backend()

        transformers_outputs = vllm_model.generate_greedy_logprobs(
            example_prompts, max_tokens=max_tokens, num_logprobs=num_logprobs
        )

    check_logprobs_close(
        outputs_0_lst=transformers_outputs,
        outputs_1_lst=vllm_outputs,
        name_0="transformers",
        name_1="vllm",
    )


@pytest.mark.parametrize(
    "model",
    [
        # Layers live in `layers`
        "Qwen/Qwen3-Embedding-0.6B",
        # Layers live in `model.layers`
        "meta-llama/Llama-3.2-1B-Instruct",
    ],
)
def test_embed_loading(vllm_runner, model):
    with vllm_runner(
        model,
        max_model_len=1024,
        enforce_eager=True,
        runner="pooling",
        model_impl="transformers",
    ) as model_test:
        model_config = model_test.llm.llm_engine.model_config
        assert model_config.using_transformers_backend()


@pytest.mark.parametrize(
    "arch", ["TransformersEmbeddingModel", "TransformersForSequenceClassification"]
)
def test_pooling(
    hf_runner,
    vllm_runner,
    example_prompts,
    arch,
):
    model = get_model(arch)

    vllm_kwargs = dict(max_model_len=None, model_impl="transformers")

    hf_kwargs = dict()
    if arch == "TransformersEmbeddingModel":
        hf_kwargs["is_sentence_transformer"] = True
    elif arch == "TransformersForSequenceClassification":
        from transformers import AutoModelForSequenceClassification

        hf_kwargs["auto_cls"] = AutoModelForSequenceClassification

    # The example_prompts has ending "\n", for example:
    # "Write a short story about a robot that dreams for the first time.\n"
    # sentence_transformers will strip the input texts, see:
    # https://github.com/UKPLab/sentence-transformers/blob/v3.1.1/sentence_transformers/models/Transformer.py#L159
    # This makes the input_ids different between hf_model and vllm_model.
    # So we need to strip the input texts to avoid test failing.
    example_prompts = [str(s).strip() for s in example_prompts]

    with (
        vllm_runner(model, **vllm_kwargs) as vllm_model,
        hf_runner(model, **hf_kwargs) as hf_model,
    ):
        model_config = vllm_model.llm.llm_engine.model_config
        assert model_config.using_transformers_backend()

        if arch == "TransformersEmbeddingModel":
            vllm_outputs = vllm_model.embed(example_prompts)
            hf_outputs = hf_model.encode(example_prompts)
        elif arch == "TransformersForSequenceClassification":
            vllm_outputs = vllm_model.classify(example_prompts)
            hf_outputs = hf_model.classify(example_prompts)

    check_embeddings_close(
        embeddings_0_lst=hf_outputs,
        embeddings_1_lst=vllm_outputs,
        name_0="hf",
        name_1="vllm",
    )


@pytest.mark.parametrize("model_type,expected", [("bert", "CLS"), ("llama", "LAST")])
def test_transformers_default_pooling(model_type, expected):
    hf = dict(
        model_type=model_type, num_hidden_layers=1, default_tok_pooling_type="STEP"
    )
    model = create_test_model_config(hf, model_impl="transformers", runner="pooling")
    assert not model.enforce_eager
    assert model.pooler_config.seq_pooling_type == expected
    assert model.pooler_config.tok_pooling_type == "ALL"


GLINER2_CONFIG = dict(
    model_type="gliner2",
    architectures=["Gliner2ForSchemaExtraction"],
    architecture="span",
    token_pooling="first",
    attn_implementation="sdpa",
    encoder_config=dict(
        architectures=["DebertaV2ForMaskedLM"], hidden_size=128, num_attention_heads=4
    ),
)


def _packed_engine_config(tmp_path, hf, **kwargs):
    (tmp_path / "config.json").write_text(json.dumps(hf))
    return EngineArgs(
        model=str(tmp_path), skip_tokenizer_init=True, **kwargs
    ).create_engine_config()


@pytest.mark.parametrize("model_impl", ["auto", "transformers"])
@pytest.mark.parametrize(
    "hf,backend",
    [
        # Microsoft checkpoints omit architectures.
        (dict(model_type="deberta"), "TransformersEmbeddingModel"),
        (dict(model_type="deberta-v2"), "TransformersEmbeddingModel"),
        (GLINER2_CONFIG, "TransformersForTokenClassification"),
        (
            dict(
                model_type="deberta-v2",
                architectures=["DebertaV2ForSequenceClassification"],
            ),
            "TransformersForSequenceClassification",
        ),
    ],
)
def test_packed_encoder_backend(tmp_path, hf, backend, model_impl):
    engine = _packed_engine_config(tmp_path, hf, model_impl=model_impl)
    config = engine.model_config
    cls, arch = config.registry.resolve_model_cls(config.architectures, config)
    assert cls.__name__ == backend
    expected = backend if model_impl == "transformers" else config.architectures[0]
    assert arch == config.architecture == expected
    assert config.using_transformers_backend()
    assert config.enforce_eager
    assert engine.compilation_config.mode == CompilationMode.NONE
    assert engine.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert not engine.cache_config.enable_prefix_caching
    assert not engine.scheduler_config.enable_chunked_prefill
    assert config.attn_type == "encoder_only"
    assert config.pooler_config.seq_pooling_type == "CLS"
    if hf["model_type"] == "gliner2":
        assert config.architectures == ["Gliner2ForSchemaExtraction"]
        assert config.hf_text_config.hidden_size == 128
        assert config.hf_text_config.num_attention_heads == 4
        assert config.pooler_config.tok_pooling_type == "STEP"
    elif backend == "TransformersForSequenceClassification":
        assert config.score_type == "cross-encoder"


@pytest.mark.parametrize(
    "options",
    [
        dict(tensor_parallel_size=2),
        dict(pipeline_parallel_size=2),
        dict(enable_chunked_prefill=True),
        dict(enable_prefix_caching=True),
    ],
)
def test_packed_encoder_rejects_unsupported_options(tmp_path, tp_init, options):
    from vllm.model_executor.model_loader.utils import initialize_model

    engine = _packed_engine_config(
        tmp_path, GLINER2_CONFIG, distributed_executor_backend="mp", **options
    )
    with pytest.raises(NotImplementedError, match="Packed encoders require"):
        initialize_model(engine)


@pytest.mark.parametrize("model_impl", ["auto", "transformers"])
@pytest.mark.parametrize(
    "architecture,pooling,error",
    [("boundary", "first", "span checkpoint"), ("span", "learned", "subtoken pooling")],
)
def test_gliner2_rejects_unsupported_layout(architecture, pooling, error, model_impl):
    hf = GLINER2_CONFIG | dict(architecture=architecture, token_pooling=pooling)
    with pytest.raises(ValueError, match=error):
        create_test_model_config(hf, model_impl=model_impl)


def test_gliner2_rejects_unsupported_override():
    config = create_test_model_config(
        GLINER2_CONFIG, hf_overrides={"token_pooling": "learned"}
    )
    with torch.device("meta"), pytest.raises(ValueError, match="subtoken pooling"):
        transformers.AutoModelForTokenClassification.from_config(config.hf_config)


def test_gliner2_explicit_token_pooling():
    config = create_test_model_config(
        GLINER2_CONFIG, pooler_config=PoolerConfig(tok_pooling_type="ALL")
    )
    assert config.pooler_config.tok_pooling_type == "ALL"


DEBERTA_CONFIG = dict(
    vocab_size=64, hidden_size=32, intermediate_size=64, num_attention_heads=4
)
DEBERTA_V1 = dict(talking_head=True, max_relative_positions=8)
DEBERTA_V2_BUCKETED = dict(
    share_att_key=True,
    position_buckets=8,
    conv_kernel_size=3,
    norm_rel_ebd="layer_norm",
)


@pytest.mark.parametrize(
    "model_type,modes,options,lengths,dtype",
    [
        ("deberta", "p2c|c2p", {}, [32, 3, 3, 1], torch.float32),
        ("deberta", "p2c|c2p", DEBERTA_V1, [32, 3, 3, 1], torch.float32),
        ("deberta-v2", None, {}, [3, 3], torch.float32),
        ("deberta-v2", "c2p", {}, [32], torch.float32),
        ("deberta-v2", "p2c", {}, [3, 1], torch.float32),
        ("deberta-v2", "p2c|c2p", {}, [32, 3, 3, 1], torch.float32),
        *(
            ("deberta-v2", "p2c|c2p", DEBERTA_V2_BUCKETED, [32, 3, 3, 1], dtype)
            for dtype in (torch.float32, torch.float16, torch.bfloat16)
        ),
    ],
)
@torch.inference_mode()
def test_deberta_packed_encoder_matches_hf(
    tmp_path, tp_init, mocker, model_type, modes, options, lengths, dtype
):
    """One packed encoder pass must match running each prompt in isolation."""
    from tests.models.test_utils import raise_if_cuda_sync
    from vllm.model_executor.model_loader import utils as loader
    from vllm.platforms import current_platform

    device = current_platform.device_type
    if dtype != torch.float32 and device != "cuda":
        pytest.skip("CUDA precision case")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("bfloat16 is not supported on this GPU")
    torch.manual_seed(42)
    config = AutoConfig.for_model(
        model_type,
        **DEBERTA_CONFIG,
        num_hidden_layers=2,
        max_position_embeddings=32,
        relative_attention=bool(modes),
        pos_att_type=modes,
        position_biased_input=model_type == "deberta",
        **options,
    )
    hf = AutoModel.from_config(config).eval()
    if model_type == "deberta":  # HF initializes both biases to zero.
        for layer in hf.encoder.layer:
            layer.attention.self.q_bias.normal_(std=0.2)
            layer.attention.self.v_bias.normal_(std=0.2)
    hf.to(device=device, dtype=dtype)
    engine = _packed_engine_config(tmp_path, config.to_dict(), dtype=dtype)
    with set_default_torch_dtype(dtype), torch.device(device):
        model = loader.initialize_model(engine).eval()
    model.load_weights(hf.state_dict().items())
    loader.process_weights_after_loading(
        model, engine.model_config, torch.device(device)
    )

    n = sum(lengths)
    positions = torch.cat([torch.arange(k, device=device) for k in [*lengths, 2]])
    ids = torch.randint(1, config.vocab_size, positions.shape, device=device)
    rows = ids[:n].split(lengths)
    expected = torch.cat([hf(x[None]).last_hidden_state[0] for x in rows])
    forward = partial(model, ids, positions)
    if model_type == "deberta-v2":
        forward = partial(
            model, None, positions, inputs_embeds=hf.get_input_embeddings()(ids)
        )
    shapes = []
    model.model.encoder.register_forward_pre_hook(
        lambda _, args: shapes.append(args[0].shape[:2])
    )
    sdpa = mocker.spy(nn.functional, "scaled_dot_product_attention")
    with raise_if_cuda_sync() if device == "cuda" else contextlib.nullcontext():
        actual = forward(sequence_lengths_cpu=torch.tensor(lengths, device="cpu"))
    assert sdpa.called == (modes == "p2c|c2p" and not options.get("talking_head"))
    assert shapes == [(1, n)]
    atol = 1e-5 if device == "cpu" else 3e-2 if dtype == torch.bfloat16 else 3e-3
    torch.testing.assert_close(actual[:n], expected, atol=atol, rtol=atol)
    assert torch.count_nonzero(actual[n:]) == 0
    if device == "cpu":
        torch.testing.assert_close(forward()[:n], expected)

    if device == "cpu" and model_type == "deberta":
        from vllm.forward_context import set_forward_context
        from vllm.v1.worker.cpu.input_batch import InputBatch, InputBuffers

        # Standalone CPU memory profiling zeros even multi-token requests' positions.
        num_reqs = model.vllm_config.scheduler_config.max_num_seqs
        tokens = 2 * num_reqs + 1
        buffers = InputBuffers(num_reqs, tokens, torch.device(device))
        batch = InputBatch.make_dummy(num_reqs, tokens, buffers, is_padding=False)
        ids = torch.randint(config.vocab_size, (tokens,))
        expected = model(ids, batch.positions, sequence_lengths_cpu=batch.seq_lens)
        with set_forward_context(None, model.vllm_config):
            torch.testing.assert_close(model(ids, batch.positions), expected)


@pytest.mark.parametrize("num_labels", [1, 3])
@torch.inference_mode()
def test_deberta_v2_classify_and_score_match_hf(tmp_path, vllm_runner, num_labels):
    """Compare packed requests with the full HF head, including its CLS projection."""
    torch.manual_seed(42)
    config = AutoConfig.for_model(
        "deberta-v2",
        **DEBERTA_CONFIG,
        num_hidden_layers=1,
        num_labels=num_labels,
        initializer_range=0.1,
        relative_attention=True,
        pos_att_type="p2c|c2p",
        pooler_hidden_act="tanh",
        **DEBERTA_V2_BUCKETED,
    )
    hf = transformers.AutoModelForSequenceClassification.from_config(config).eval()
    hf.save_pretrained(tmp_path)
    vocab = {"[PAD]": 0, "red": 1, "blue": 2, "sky": 3}
    tokenizer = transformers.BertTokenizer(vocab=vocab)
    tokenizer.save_pretrained(tmp_path)

    def logits(*texts):
        return hf(**tokenizer(*texts, return_tensors="pt")).logits[0]

    docs = ["red", "blue sky"]
    with vllm_runner(str(tmp_path), dtype="float32", max_model_len=32) as runner:
        if num_labels == 1:
            actual = runner.score("sky", docs)
            expected = torch.cat([logits("sky", doc) for doc in docs]).sigmoid()
        else:
            actual = runner.classify(docs)
            expected = torch.stack([logits(doc) for doc in docs]).softmax(-1)
    torch.testing.assert_close(torch.tensor(actual), expected)


@pytest.mark.parametrize(
    "model_type,task",
    [
        ("bert", "token_classify"),
        ("modernbert", "token_classify"),
        ("llama", "token_classify"),
        ("modernbert", "classify"),
    ],
)
@torch.inference_mode()
def test_classification_head_matches_hf(tmp_path, vllm_runner, model_type, task):
    """Include ModernBERT's prediction transform and Llama's score bias."""
    torch.manual_seed(42)
    config = AutoConfig.for_model(
        model_type,
        vocab_size=VOCAB_SIZE,
        pad_token_id=0,
        hidden_size=128,
        intermediate_size=160,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_labels=3,
    )
    auto_cls = (
        transformers.AutoModelForTokenClassification
        if task == "token_classify"
        else transformers.AutoModelForSequenceClassification
    )
    hf = auto_cls.from_config(config).eval()
    if model_type == "llama":
        hf.score.bias.fill_(0.25)
    hf.save_pretrained(tmp_path)
    transformers.BertTokenizer(vocab={"test": 0}).save_pretrained(tmp_path)
    rows = [[1, 2, 3], [4, 5]]
    pooler_config = None
    if task == "classify":
        # Override the checkpoint's CLS pooling and match HF's mean-pooled logits.
        pooler_config = PoolerConfig(seq_pooling_type="MEAN")
        hf.config.classifier_pooling = "mean"
    with vllm_runner(
        str(tmp_path),
        model_impl="transformers",
        dtype="float32",
        max_model_len=32,
        pooler_config=pooler_config,
    ) as runner:
        outputs = runner.llm.encode(
            [{"prompt_token_ids": ids} for ids in rows],
            pooling_task=task,
            pooling_params=PoolingParams(use_activation=False),
        )
    for ids, output in zip(rows, outputs, strict=True):
        torch.testing.assert_close(
            output.outputs.data.cpu(), hf(torch.tensor([ids])).logits[0]
        )


def test_sequence_head_rejects_incompatible_default_pooling(tp_init):
    from vllm.model_executor.model_loader.utils import initialize_model

    config = create_test_vllm_config(
        dict(
            model_type="modernbert",
            architectures=["ModernBertForSequenceClassification"],
            classifier_pooling="mean",
            num_hidden_layers=1,
            hidden_size=128,
            num_attention_heads=2,
        ),
        model_config_kwargs=dict(model_impl="transformers", dtype="float32"),
    )
    with pytest.raises(ValueError, match="CLS pooling"):
        initialize_model(config)


def test_gliner2_decide_scores_label_markers(vllm_runner) -> None:
    """STEP returns one raw scalar per [L] in prompt order, even in a mixed batch."""
    prompts = [
        "([P] intent ([L] refund [L] cancel)) [SEP_TEXT] cancel.",
        "no labels",
        "([P] intent ([L] refund)) [SEP_TEXT] I want a refund.",
    ]
    with vllm_runner(
        "fastino/GLiNER2.5-Decide",
        revision="9d1bfb848cd16d93ee56ccbc59cd92bf0f284d90",
        dtype="half",
        max_model_len=32,
    ) as runner:
        marker = runner.llm.get_tokenizer().convert_tokens_to_ids("[L]")
        outputs = runner.llm.encode(
            prompts,
            pooling_task="token_classify",
            pooling_params=PoolingParams(step_tag_id=marker, use_activation=False),
        )

    # CPU FP32 reference: score each prompt's [L] tokens with HF DeBERTa and the
    # checkpoint's classifier.
    reference = [[-3.691011, 3.755066], [], [4.195556]]
    for output, logits in zip(outputs, reference, strict=True):
        expected = torch.tensor(logits).reshape(-1, 1)
        torch.testing.assert_close(
            output.outputs.data.float(), expected, atol=0, rtol=1e-2
        )


VOCAB_SIZE = 64
PER_LAYER_VOCAB_SIZE = 32
NUM_POSITIONS = 16
HIDDEN_SIZE = 8
EMBED_SCALE = 3.0


class ScaledWordEmbedding(nn.Embedding):
    """Mirrors Transformers' `*ScaledWordEmbedding` classes."""

    def __init__(
        self, num_embeddings, embedding_dim, padding_idx=None, embed_scale=1.0
    ):
        super().__init__(num_embeddings, embedding_dim, padding_idx)
        self.scalar_embed_scale = embed_scale
        self.register_buffer("embed_scale", torch.tensor(embed_scale), persistent=False)

    def forward(self, input_ids):
        return super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)


class ComposedWordEmbedding(nn.Module):
    """Scales embeddings, but wraps `nn.Embedding` instead of inheriting from it."""

    def __init__(self, num_embeddings, embedding_dim, embed_scale=1.0):
        super().__init__()
        self.embed = nn.Embedding(num_embeddings, embedding_dim)
        self.embed_scale = embed_scale

    def forward(self, input_ids):
        return self.embed(input_ids) * self.embed_scale


@pytest.fixture
def tp_init():
    """Single rank tensor parallel state, so vLLM layers can be constructed."""
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.platforms import current_platform

    from ...utils import ensure_current_vllm_config

    fd, temp_file = tempfile.mkstemp()
    os.close(fd)
    try:
        with ensure_current_vllm_config():
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{temp_file}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            initialize_model_parallel(1, 1)
            yield
        cleanup_dist_env_and_memory()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_file)


@pytest.fixture
def vpe(tp_init):
    """`VocabParallelEmbedding`, imported late so collection does not import vLLM."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    return VocabParallelEmbedding


def replace(embedding):
    """Replace `embedding` and fill the new weights with recognisable values."""
    from vllm.model_executor.models.transformers.utils import replace_embedding_class

    new_embedding = replace_embedding_class(embedding)
    for _, param in new_embedding.named_parameters():
        param.data = torch.arange(param.numel(), dtype=param.dtype).view(param.shape)
    return new_embedding


def assert_scaled(vpe, module):
    """`module`'s output is its own unscaled output times `EMBED_SCALE`."""
    input_ids = torch.arange(VOCAB_SIZE)
    unscaled = vpe.forward(module, input_ids)
    torch.testing.assert_close(module(input_ids), unscaled * EMBED_SCALE)


def test_replace_plain_embedding(vpe):
    """A plain `nn.Embedding` is replaced outright, leaving no subclass behind."""
    assert type(replace(nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE))) is vpe


def test_replace_infers_shape_and_dtype(tp_init):
    """Shape and dtype come from the replaced module, not from the config."""
    embedding = nn.Embedding(VOCAB_SIZE * 2, HIDDEN_SIZE + 1, dtype=torch.float16)
    new_embedding = replace(embedding)

    assert new_embedding.num_embeddings == VOCAB_SIZE * 2
    assert new_embedding.org_vocab_size == VOCAB_SIZE * 2
    assert new_embedding.embedding_dim == HIDDEN_SIZE + 1
    assert new_embedding.weight.dtype == torch.float16


def test_replace_inherited_embedding(vpe):
    """Subclasses keep their extra state and their scaled `forward`."""
    new_embedding = replace(
        ScaledWordEmbedding(
            VOCAB_SIZE, HIDDEN_SIZE, padding_idx=0, embed_scale=EMBED_SCALE
        )
    )

    assert isinstance(new_embedding, vpe)
    assert new_embedding.scalar_embed_scale == EMBED_SCALE
    assert "embed_scale" in new_embedding._non_persistent_buffers_set
    assert_scaled(vpe, new_embedding)


def test_replace_is_idempotent(tp_init):
    """A tied table is reached twice by the recursion, and must not be rebased twice."""
    from vllm.model_executor.models.transformers.utils import replace_embedding_class

    new_embedding = replace(ScaledWordEmbedding(VOCAB_SIZE, HIDDEN_SIZE, embed_scale=2))
    again = replace_embedding_class(new_embedding)

    assert again is new_embedding
    assert type(again) is type(new_embedding)


class FakeVocabModel(nn.Module):
    """The embedding tables a model can hold, only one of which is a vocab table.

    `embed_tokens_per_layer` mirrors Gemma 3n, whose per-layer table is sized by
    `vocab_size_per_layer_input` rather than `vocab_size`.
    """

    def __init__(self, per_layer: bool = False, composed: bool = False):
        super().__init__()
        embed_cls = ComposedWordEmbedding if composed else ScaledWordEmbedding
        self.embed_tokens = embed_cls(VOCAB_SIZE, HIDDEN_SIZE, embed_scale=EMBED_SCALE)
        if per_layer:
            self.embed_tokens_per_layer = ScaledWordEmbedding(
                PER_LAYER_VOCAB_SIZE, HIDDEN_SIZE, embed_scale=EMBED_SCALE
            )
        # Not a vocab table: indexed by position, and read as a whole by models
        # which interpolate it (e.g. `SiglipVisionEmbeddings`)
        self.position_embedding = nn.Embedding(NUM_POSITIONS, HIDDEN_SIZE)

    def get_input_embeddings(self):
        return self.embed_tokens


def replace_vocab_embeddings(model, **config_kwargs):
    """Replace `model`'s vocab tables as `recursive_replace` would, and return them."""
    from vllm.model_executor.models.transformers.utils import attrsetter

    stub = nn.Module()
    stub.model = model
    stub._input_embeddings = set(model.get_input_embeddings().modules())
    stub.config = PreTrainedConfig(
        vocab_size=VOCAB_SIZE, num_positions=NUM_POSITIONS, **config_kwargs
    )
    embeddings = Base._vocab_embeddings(stub)

    replaced = []
    for name, module in list(model.named_modules()):
        if module in embeddings:
            replaced.append(replace(module))
            attrsetter(name)(model, replaced[-1])
    return replaced


def test_only_vocab_tables_are_replaced(vpe):
    """Position embeddings share the `nn.Embedding` type, but not the treatment."""
    model = FakeVocabModel()

    assert replace_vocab_embeddings(model) == [model.embed_tokens]
    assert isinstance(model.embed_tokens, vpe)
    assert type(model.position_embedding) is nn.Embedding


def test_per_layer_vocab_table_is_replaced(vpe):
    """A second vocab table is found by its size, without a bespoke accessor."""
    model = FakeVocabModel(per_layer=True)
    replaced = replace_vocab_embeddings(
        model, vocab_size_per_layer_input=PER_LAYER_VOCAB_SIZE
    )

    assert replaced == [model.embed_tokens, model.embed_tokens_per_layer]
    assert all(isinstance(module, vpe) for module in replaced)


def test_composed_input_embeddings_are_replaced(vpe):
    """A wrapper is left alone; only the `nn.Embedding` it composes is replaced.

    `CausalMixin` ties `lm_head` to whichever `VocabParallelEmbedding` it finds under
    `get_input_embeddings()`, reading a `.weight` the wrapper does not have.
    """
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    model = FakeVocabModel(composed=True)
    wrapper = model.embed_tokens
    replaced = replace_vocab_embeddings(model)

    assert model.embed_tokens is wrapper
    assert replaced == [m for m in wrapper.modules() if isinstance(m, vpe)]

    lm_head = ParallelLMHead(VOCAB_SIZE, HIDDEN_SIZE)
    assert lm_head.tie_weights(replaced[0]).weight is replaced[0].weight


def test_missing_input_embeddings_are_skipped(tp_init):
    """Pipeline ranks without the embeddings have a `PPMissingLayer` in their place."""
    from vllm.model_executor.models.utils import PPMissingLayer

    model = FakeVocabModel()
    model.embed_tokens = PPMissingLayer()

    assert replace_vocab_embeddings(model) == []


MULTIMODAL_MODEL = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"


class MarkingStub(SupportsMultiModal, nn.Module):
    """Just enough of the backend to exercise component marking."""

    _mark_model_components = MultiModalMixin._mark_model_components
    _find_encoder_classes = MultiModalMixin._find_encoder_classes
    _from_config_kwargs = Base._from_config_kwargs
    _pre_trained_model_classes = Base._pre_trained_model_classes


def build_marked_model(
    image_limit: int, video_limit: int = 0, skip_tokenizer_init: bool = False
):
    """Build the HF model inside the marking context and return it."""
    model_config = ModelConfig(
        model=MULTIMODAL_MODEL,
        model_impl="transformers",
        limit_mm_per_prompt={"image": image_limit, "video": video_limit},
    )
    # Set after construction: building the config itself needs the tokenizer
    model_config.skip_tokenizer_init = skip_tokenizer_init
    stub = MarkingStub()
    stub.config = AutoConfig.from_pretrained(MULTIMODAL_MODEL)
    stub.model_config = model_config

    vllm_config = VllmConfig(model_config=model_config)
    with stub._mark_model_components(vllm_config), torch.device("meta"):
        stub.model = AutoModel.from_config(**stub._from_config_kwargs)
    return stub.model


@pytest.mark.parametrize(
    ("image_limit", "video_limit", "skipped"),
    [(0, 0, True), (4, 0, False), (0, 4, False)],
)
def test_tower_weights_skipped_when_modality_disabled(
    image_limit, video_limit, skipped, tp_init
):
    """Only `--limit-mm-per-prompt image=0,video=0` drops the tower they share."""
    vision_tower = build_marked_model(image_limit, video_limit).vision_tower
    assert isinstance(vision_tower, StageMissingLayer) is skipped


def test_marking_skipped_without_tokenizer():
    """Marking needs the HF processor, which needs a tokenizer, so it is skipped.

    The tower is built as normal rather than the model failing to load.
    """
    vision_tower = build_marked_model(0, skip_tokenizer_init=True).vision_tower
    assert not isinstance(vision_tower, StageMissingLayer)


def test_missing_encoders_are_skipped():
    """Gemma 4 31B has no audio tower, so `get_encoder` returns `None` for audio."""

    class Model(nn.Module):
        def get_encoder(self, modality: str) -> nn.Module | None:
            return nn.Identity() if modality == "image" else None

    assert MarkingStub()._find_encoder_classes(Model()) == {"image": nn.Identity}


def test_remote_code_attention_is_left_as_is():
    """Remote code attention which requires `cu_seqlens` may not follow the in-tree
    pattern (e.g. have no `config`), so it keeps its own implementation."""

    class RemoteAttention(nn.Module):
        num_heads, head_dim = 2, 8

        def forward(self, hidden_states, cu_seqlens):
            return hidden_states

    assert MMEncoderAttentionFuser.match(None, RemoteAttention()) is None


NUM_LAYERS = 4


def build_model(model_type: str, **overrides) -> nn.Module:
    """A tiny HF model of `NUM_LAYERS` layers, built on the meta device."""
    try:
        config = AutoConfig.for_model(
            model_type,
            num_hidden_layers=NUM_LAYERS,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=VOCAB_SIZE,
            **overrides,
        )
    except ValueError:
        pytest.skip(f"The installed transformers has no {model_type!r} model")
    with torch.device("meta"):
        return AutoModel.from_config(config)


ATTENTION_MODEL_TYPES = [
    # The default `head_size**-0.5` happens to be right here
    "llama",
    # Scales the query by a learnable per-dim weight, so it declares 1.0
    "gemma4_text",
    # MLA, and declares yarn's `mscale`
    "deepseek_v3",
]


@pytest.mark.parametrize("model_type", ATTENTION_MODEL_TYPES)
def test_attention_dispatch_is_matched(model_type: str):
    """Exactly the decoder layers' attention modules match an `AttentionFuser`.

    That match is what `recursive_replace` records, and so what
    `_create_attention_instances` attaches vLLM's attention layer to.
    """
    model = build_model(model_type)
    matched = {
        name
        for name, module in model.named_modules()
        if AttentionFuser.match(None, module) is not None
    }
    assert matched == {f"layers.{i}.self_attn" for i in range(NUM_LAYERS)}


def test_attention_layer_index_is_the_modules_own():
    """The layer served comes from the module, not from its position in the stack.

    LongCat Flash gives each decoder layer two attention sublayers numbered
    `2i` and `2i + 1`, so `num_hidden_layers` is twice the length of the stack
    and the enclosing layer's position is not the index the KV cache is keyed by.
    A vision tower is excluded separately, by `validate`: only the text config is
    patched to dispatch to vLLM, so a tower's attention is left to Transformers.
    """
    model = build_model("longcat_flash", num_layers=2)
    text_config = model.config.get_text_config()
    assert len(model.layers) * 2 == text_config.num_hidden_layers

    names = [f"layers.{i}.self_attn.{j}" for i in (0, 1) for j in (0, 1)]
    attentions = [model.get_submodule(name) for name in names]
    fusers: list[AttentionFuser] = []
    for attn in attentions:
        fuser = AttentionFuser.match(None, attn)
        assert fuser is not None
        fusers.append(fuser)
    indices = [f.layer_index(a, n) for f, a, n in zip(fusers, attentions, names)]
    assert indices == [0, 1, 2, 3]

    # Not dispatching to vLLM yet, as a vision tower never would be. The vLLM
    # config is not consulted, only the one the module was built with.
    assert not any(f.validate(a, None) for f, a in zip(fusers, attentions))
    text_config._attn_implementation = VLLM_ATTN_IMPL
    assert all(f.validate(a, None) for f, a in zip(fusers, attentions))


def test_attention_layer_index_falls_back_to_position():
    """Encoders like NomicBERT don't declare `layer_idx` on their attention."""
    model = build_model("nomic_bert")
    for i in range(NUM_LAYERS):
        attention = model.get_submodule(f"layers.{i}.self_attn")
        assert not hasattr(attention, "layer_idx")
        fuser = AttentionFuser.match(None, attention)
        assert fuser is not None
        assert fuser.layer_index(attention, f"model.layers.{i}.self_attn") == i


def test_attention_dispatch_is_required():
    """Models selected by the permissive registry fail clearly without dispatch."""
    model = SimpleNamespace(
        text_config=SimpleNamespace(num_hidden_layers=1),
        attention_fusers={},
        _get_attn_cls=lambda: None,
        _pp_indices=lambda: (0, 1),
    )

    with pytest.raises(
        ValueError,
        match="Layer 0 does not dispatch through the Transformers attention interface",
    ):
        Base._create_attention_instances(model)


@pytest.mark.parametrize(
    ("layer_type", "limit"),
    [("indexed_attention", 32), ("chunked_attention", 64), ("hybrid", 0)],
)
def test_unsupported_layer_type_is_rejected(layer_type: str, limit: int, caplog_vllm):
    """Such a layer is only accepted up to the length where it equals full attention."""
    model = MagicMock(attention_fusers={0: ("self_attn", MagicMock())})
    model._pp_indices.return_value = (0, 1)
    model.text_config = SimpleNamespace(
        layer_types=[layer_type], index_topk=32, attention_chunk_size=64
    )
    model.model_config.max_model_len = limit
    Base._create_attention_instances(model)

    model.model_config.max_model_len += 1
    hint = f"--max-model-len {limit}" if limit else "support.$"
    with pytest.raises(ValueError, match=f"Layer 0 uses `{layer_type}`.*{hint}"):
        Base._create_attention_instances(model)
    assert f"`{layer_type}` layers as full attention" in caplog_vllm.text


@pytest.mark.parametrize("model_type", ATTENTION_MODEL_TYPES)
def test_attention_scale_is_the_declared_one(model_type: str):
    """The scale comes off the module, not from the `head_size**-0.5` default.

    Two of the three model types declare something the default would silently
    replace, so they are what makes this more than a tautology.
    """
    attention = build_model(model_type).layers[0].self_attn
    fuser = AttentionFuser.match(None, attention)
    assert fuser is not None
    assert fuser.scale(attention) == attention.scaling


def test_attention_scale_is_the_argument_not_the_attribute():
    """OPT applies the scale to the query itself, then declares a literal 1.0.

    Its `self.scaling` is the `head_size**-0.5` it has already applied, so
    reading the attribute rather than the argument the module hands the
    interface would scale twice.
    """
    model = build_model("opt", ffn_dim=128, word_embed_proj_dim=64)
    attention = model.get_submodule("decoder.layers.0.self_attn")
    fuser = AttentionFuser.match(None, attention)
    assert fuser is not None
    assert fuser.scale(attention) == 1.0 != attention.scaling


def test_attention_scale_rejects_unresolvable_expression():
    """Unresolvable declared scales must not silently use the Llama default."""

    class Attention(nn.Module):
        head_dim = 16

    fuser = AttentionFuser(
        source_cls="Attention",
        scale_expr=ast.parse("self.head_dim**-0.5 * self.factor", mode="eval").body,
    )

    with pytest.raises(ValueError, match="Cannot resolve attention scaling expression"):
        fuser.scale(Attention())


class _ImageOnlyMRoPEModel:
    """`get_rope_index` without `video_grid_thw` or `**kwargs` (e.g. HunYuanVL)."""

    def get_rope_index(self, input_ids, image_grid_thw):
        seq_len = input_ids.shape[-1]
        positions = torch.arange(seq_len).view(1, 1, -1).expand(4, 1, -1)
        return positions, torch.tensor([0])


def test_get_mrope_input_positions_omits_unsupported_grid_kwargs():
    """Optional grids the model can't accept must not be passed when empty."""
    mixin = SimpleNamespace(model=_ImageOnlyMRoPEModel())

    positions, delta = MultiModalMixin.get_mrope_input_positions(mixin, [1, 2, 3], [])

    assert positions.shape == (4, 3)
    assert delta == 0


def build_causal_lm(model_type: str, arch: str, device: str, **overrides):
    """A tiny HF `ForCausalLM` of one layer, in float32."""
    if not hasattr(transformers, arch):
        pytest.skip(f"The installed transformers has no {arch!r}")
    model_cls = getattr(transformers, arch)
    config = AutoConfig.for_model(
        model_type,
        num_hidden_layers=1,
        hidden_size=128,
        intermediate_size=128,
        num_attention_heads=4,
        vocab_size=VOCAB_SIZE,
        pad_token_id=0,
        **overrides,
    )
    with torch.device(device):
        return model_cls._from_config(config, dtype=torch.float32)


def stub(model: nn.Module) -> nn.Module:
    """`model` with its base model stubbed out, as `stub_base_model` builds it."""
    setattr(model, model.base_model_prefix, _OpaqueBaseModel(model.base_model))
    return model


OUTPUT_HEADS = [
    # (model_type, arch, overrides, renames of the head's weights and modules)
    ("llama", "LlamaForCausalLM", {}, {"lm_head.weight": "lm_head.weight"}),
    # Soft caps the logits
    ("gemma2", "Gemma2ForCausalLM", {}, {"lm_head.weight": "lm_head.weight"}),
    # Multiplies the logits by `logit_scale`
    ("cohere", "CohereForCausalLM", {}, {"lm_head.weight": "lm_head.weight"}),
    # Divides the logits by `logits_scaling`
    (
        "granite",
        "GraniteForCausalLM",
        {"logits_scaling": 4.0},
        {"lm_head.weight": "lm_head.weight"},
    ),
    # Multiplies the logits by `logits_scaling`
    (
        "hyperclovax",
        "HyperCLOVAXForCausalLM",
        {"logits_scaling": 0.125},
        {"lm_head.weight": "lm_head.weight"},
    ),
    # dense -> act -> norm in `lm_head`, then the biased output embeddings `decoder`
    (
        "modernbert-decoder",
        "ModernBertDecoderForCausalLM",
        {},
        {
            "decoder.weight": "lm_head.weight",
            "decoder.bias": "lm_head.bias",
            "decoder": "lm_head",
            "lm_head.dense": "opaque_head.lm_head.dense",
        },
    ),
    # The output embeddings are nested inside the module which transforms first,
    # whose `bias` aliases theirs
    (
        "roberta",
        "RobertaForCausalLM",
        # Untied, as when the head is built, so `lm_head.bias` is its own parameter
        {"is_decoder": True, "tie_word_embeddings": False},
        {
            "lm_head.decoder.weight": "lm_head.weight",
            "lm_head.decoder.bias": "lm_head.bias",
            "lm_head.bias": "lm_head.bias",
            "lm_head.decoder": "lm_head",
            "lm_head.dense": "opaque_head.lm_head.dense",
        },
    ),
]


@pytest.mark.parametrize(("model_type", "arch", "overrides", "renames"), OUTPUT_HEADS)
def test_output_head_reproduces_logits(model_type, arch, overrides, renames):
    """Everything after the base model, with the output embeddings swapped for a
    projection, gives the HF logits from the base model's hidden states."""
    torch.manual_seed(0)
    model = build_causal_lm(model_type, arch, "cpu", **overrides).eval()
    hidden_states = torch.randn(1, 3, model.config.hidden_size)

    def replace_hidden_states(module, args, output):
        output.last_hidden_state = hidden_states
        return output

    model.base_model.register_forward_hook(replace_hidden_states)
    with torch.no_grad():
        expected = model(input_ids=torch.zeros(1, 3, dtype=torch.long)).logits

        embeddings = model.get_output_embeddings()
        output_head = to_output_head(stub(model))
        assert output_head is not None
        mapper = output_head.weights_mapper
        assert mapper.apply_list(list(renames)) == list(renames.values())
        assert not any(p is embeddings.weight for p in model.parameters())
        output_head.output_embeddings.project = embeddings
        logits = model(inputs_embeds=hidden_states).logits

    torch.testing.assert_close(logits, expected)


LOGIT_TRANSFORMS = {
    "LlamaForCausalLM": (1.0, None),
    "Gemma2ForCausalLM": (1.0, 30.0),
    "CohereForCausalLM": (0.0625, None),
    "GraniteForCausalLM": (0.25, None),
    "HyperCLOVAXForCausalLM": (0.125, None),
}


@pytest.mark.parametrize(("model_type", "arch", "overrides", "renames"), OUTPUT_HEADS)
def test_logit_transform_is_detected(model_type, arch, overrides, renames):
    """Heads which only scale or soft cap the logits are left to `LogitsProcessor`,
    so they keep its fused path and batch-sharded sampling."""
    model = build_causal_lm(model_type, arch, "meta", **overrides)
    assert (output_head := to_output_head(stub(model)))
    logit_transform = probe_output_head(output_head, model.config.hidden_size)
    assert logit_transform == LOGIT_TRANSFORMS.get(arch)


@pytest.mark.parametrize(
    ("model_type", "arch", "overrides", "logit_transform"),
    [
        # Not a power of two, so bfloat16 rounds the scale differently
        ("granite", "GraniteForCausalLM", {"logits_scaling": 12.0}, (1 / 12, None)),
        # Upcasts its logits to float32
        ("nemotron_h", "NemotronHForCausalLM", {}, (1.0, None)),
    ],
)
def test_logit_transform_is_detected_with_vllm_defaults(
    model_type, arch, overrides, logit_transform
):
    """Models are built with vLLM's dtype and device as the defaults (e.g. bfloat16
    on meta), which must not change what the probe finds."""
    model = build_causal_lm(model_type, arch, "meta", **overrides)
    output_head = to_output_head(stub(model))
    with set_default_torch_dtype(torch.bfloat16), torch.device("meta"):
        result = probe_output_head(output_head, model.config.hidden_size)
    assert result == pytest.approx(logit_transform)


def test_output_head_calling_base_model_submodule():
    """OPT calls its base model's decoder directly, and finds its input embeddings
    there, which the stub also serves without building the base model."""
    overrides = dict(ffn_dim=128, tie_word_embeddings=False)
    model = build_causal_lm("opt", "OPTForCausalLM", "meta", **overrides)
    with torch.device("meta"), stub_base_model(model.base_model):
        model = type(model)._from_config(model.config)
    assert [name for name, _ in model.named_parameters()] == ["lm_head.weight"]
    assert (output_head := to_output_head(model))
    assert probe_output_head(output_head, model.config.hidden_size) == (1.0, None)


@pytest.mark.parametrize(
    ("model_type", "arch", "overrides"),
    [
        # A plain head with a bias registered during checkpoint loading
        ("phi", "PhiForCausalLM", {}),
        # A kept head whose checkpoint names its output embeddings `decoder`
        ("modernbert-decoder", "ModernBertDecoderForCausalLM", {}),
        # The checkpoint only holds `lm_head.bias`, the source of a tie to `decoder`
        ("roberta", "RobertaForCausalLM", {"is_decoder": True}),
    ],
)
def test_output_head_loads_checkpoint(model_type, arch, overrides, tmp_path, tp_init):
    """A model loaded from its checkpoint gives the HF logits from the same hidden
    states, so every weight of its head loaded where the head reads it."""
    torch.manual_seed(0)
    model = build_causal_lm(model_type, arch, "cpu", **overrides).eval()
    with torch.no_grad():
        for param in model.parameters():
            # Not zeros or ones, so that a bias or norm which isn't loaded shows
            if param.ndim == 1:
                param.normal_()
    model.save_pretrained(tmp_path)
    hidden_states = torch.randn(3, model.config.hidden_size)

    def replace_hidden_states(module, args, output):
        output.last_hidden_state = hidden_states[None]
        return output

    model.base_model.register_forward_hook(replace_hidden_states)
    with torch.no_grad():
        expected = model(input_ids=torch.zeros(1, 3, dtype=torch.long)).logits[0]

    checkpoint = str(tmp_path)
    model_config = ModelConfig(checkpoint, model_impl="transformers", dtype="float32")
    vllm_config = VllmConfig(model_config=model_config)
    with set_current_vllm_config(vllm_config):
        vllm_model = model_loader.get_model(vllm_config=vllm_config)
    device = next(vllm_model.parameters()).device
    with torch.no_grad():
        logits = vllm_model.compute_logits(hidden_states.to(device))
    torch.testing.assert_close(logits.cpu(), expected)
    if model_type == "phi":
        top = vllm_model.get_top_tokens(hidden_states.to(device))
        torch.testing.assert_close(top.cpu(), expected.argmax(-1))
    else:
        assert not hasattr(vllm_model, "get_top_tokens")


# The smallest sizes the fused MoE kernels accept
MTP_HIDDEN_SIZE = 128
MTP_MOE_KWARGS = dict(
    vocab_size=128,
    hidden_size=MTP_HIDDEN_SIZE,
    intermediate_size=256,
    moe_intermediate_size=128,
    n_routed_experts=4,
    num_experts_per_tok=2,
)
# Real layer counts, since the MTP weight patterns hard-code them
MTP_MODELS = {
    "glm4_moe": dict(
        num_hidden_layers=46, num_attention_heads=2, num_key_value_heads=1, head_dim=64
    ),
    "deepseek_v3": dict(
        num_hidden_layers=61,
        num_attention_heads=16,
        q_lora_rank=64,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        first_k_dense_replace=1,
        n_group=1,
        topk_group=1,
    ),
}


@pytest.mark.parametrize("model_type", MTP_MODELS)
def test_mtp_draft_loads_mtp_weights(model_type, tmp_path, tp_init, monkeypatch):
    """An MTP draft for a model following the Transformers MTP standard loads each
    MTP layer appended to the target's checkpoint into `MtpModel`'s layout."""
    kwargs = MTP_MODELS[model_type] | MTP_MOE_KWARGS
    num_hidden_layers = kwargs.pop("num_hidden_layers")
    num_mtp_layers = 2
    hidden_size = MTP_HIDDEN_SIZE
    config = AutoConfig.for_model(
        model_type, num_hidden_layers=num_hidden_layers + num_mtp_layers, **kwargs
    )
    model_cls = AutoModelForCausalLM._model_mapping[type(config)]
    config.architectures = [model_cls.__name__]
    # These have one MTP layer, so register the second like Step-3.7 registers its own
    monkeypatch.setattr(
        model_cls,
        "_keys_to_ignore_on_load_unexpected",
        [rf"model\.layers\.{num_hidden_layers + 1}.*"]
        + model_cls._keys_to_ignore_on_load_unexpected,
    )
    # Save the MTP layers as the last decoder layers, then add their MTP modules
    model_cls(config).save_pretrained(tmp_path)
    weights = load_file(tmp_path / "model.safetensors")
    for i in range(num_hidden_layers, num_hidden_layers + num_mtp_layers):
        for name, shape in {
            "enorm.weight": (hidden_size,),
            "hnorm.weight": (hidden_size,),
            "eh_proj.weight": (hidden_size, 2 * hidden_size),
            "shared_head.norm.weight": (hidden_size,),
        }.items():
            weights[f"model.layers.{i}.{name}"] = torch.randn(shape)
    save_file(weights, tmp_path / "model.safetensors", metadata={"format": "pt"})
    config.num_hidden_layers = num_hidden_layers
    config.num_nextn_predict_layers = num_mtp_layers
    config.save_pretrained(tmp_path)

    target = ModelConfig(str(tmp_path), model_impl="transformers", dtype="bfloat16")
    speculative_config = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=num_mtp_layers,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
    )
    draft = speculative_config.draft_model_config
    assert draft.architecture == "TransformersMoEForMTP"
    vllm_config = VllmConfig(model_config=target, speculative_config=speculative_config)
    with set_current_vllm_config(vllm_config):
        model = model_loader.get_model(vllm_config=vllm_config, model_config=draft)

    assert len(model.model.layers) == num_mtp_layers
    for k, layer in enumerate(model.model.layers):
        mtp = f"model.layers.{num_hidden_layers + k}"
        for ckpt_name, param_name in {
            "enorm.weight": "enorm.weight",
            "hnorm.weight": "hnorm.weight",
            "eh_proj.weight": "eh_proj.weight",
            "shared_head.norm.weight": "post_norm.weight",
            "input_layernorm.weight": "mtp_block.input_layernorm.weight",
            "self_attn.o_proj.weight": "mtp_block.self_attn.o_proj.weight",
        }.items():
            torch.testing.assert_close(
                layer.get_parameter(param_name).cpu(),
                weights[f"{mtp}.{ckpt_name}"].to(torch.bfloat16),
            )


def test_mtp_draft_for_multimodal_model(tmp_path, tp_init):
    """A multimodal model, which is not an `AutoModelForCausalLM`, gets an MTP draft
    from the MTP layers in its checkpoint (loading fails if any are missing)."""
    model_info = HF_EXAMPLE_MODELS.get_hf_info("GraniteDoclingForConditionalGeneration")
    model_info.check_transformers_version(on_fail="skip")
    from transformers.modeling_layers import MtpModel

    num_mtp_layers = 2
    # With fewer decoder than MTP layers, `MtpModel` would rename `mtp.layers` too
    sizes = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2)
    heads = dict(num_attention_heads=2, num_key_value_heads=2)
    text_config = dict(vocab_size=128, pad_token_id=0, num_mtp_layers=num_mtp_layers)
    config = AutoConfig.for_model(
        "granite_docling",
        text_config=sizes | heads | text_config,
        vision_config=sizes | heads | dict(out_hidden_size=64),
    )
    main_model = AutoModelForMultimodalLM.from_config(config)
    main_model.save_pretrained(tmp_path)
    # Granite Docling stores MTP layer `k` under `mtp.layers.{k}`
    weights = load_file(tmp_path / "model.safetensors")
    for name, param in MtpModel(main_model, num_mtp_layers).named_parameters():
        if name.startswith("layers."):
            weights[f"mtp.{name.replace('.mtp_block.', '.')}"] = param.detach()
    save_file(weights, tmp_path / "model.safetensors", {"format": "pt"})

    target = ModelConfig(str(tmp_path), model_impl="transformers", dtype="bfloat16")
    speculative_config = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=num_mtp_layers,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
    )
    draft = speculative_config.draft_model_config
    assert draft.architecture == "TransformersForMTP"
    vllm_config = VllmConfig(model_config=target, speculative_config=speculative_config)
    with set_current_vllm_config(vllm_config):
        model = model_loader.get_model(vllm_config=vllm_config, model_config=draft)
    assert len(model.model.layers) == num_mtp_layers
    with torch.no_grad():
        # The proposer normally shares the target's LM head with the draft.
        head = model.lm_head.weight
        head.normal_()
        hidden_states = torch.randn(
            2, head.shape[1], dtype=head.dtype, device=head.device
        )
        logits = model.compute_logits(hidden_states, spec_step_idx=1)
        top = model.get_top_tokens(hidden_states, spec_step_idx=1)
    torch.testing.assert_close(top, logits.argmax(-1))


@pytest.mark.parametrize(
    ("model_type", "tied"),
    [
        # Untied, though the text config defaults to tied (Qwen3-VL-30B-A3B)
        ("qwen3_vl_moe", False),
        # No top-level field, so the text config decides
        ("blip-2", True),
    ],
)
def test_tie_word_embeddings_prefers_top_level_config(model_type, tied):
    """The top-level `tie_word_embeddings` wins if set, else the text config's."""
    config = AutoConfig.for_model(model_type)
    stub = SimpleNamespace(config=config, text_config=config.get_text_config())
    Base._patch_config(stub)

    assert config.tie_word_embeddings is tied
    assert stub.text_config.tie_word_embeddings is tied


def test_init_parameters_keeps_declared_dtype_and_requires_grad():
    """Meta parameters materialize in their own dtype, as with `from_pretrained`,
    and an integer parameter, which cannot require grad, does not fail."""
    with torch.device("meta"):
        module = nn.Module()
        module.fp32 = nn.Parameter(torch.empty(2))
        module.fp8 = nn.Parameter(
            torch.empty(2, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        module.int8 = nn.Parameter(
            torch.empty(2, dtype=torch.int8), requires_grad=False
        )
    stub = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        device_config=SimpleNamespace(device=torch.device("cpu")),
    )
    Base.init_parameters(stub, module)

    assert module.fp32.dtype == torch.float32 and module.fp32.requires_grad
    assert module.fp8.dtype == torch.float8_e4m3fn and not module.fp8.requires_grad
    assert module.int8.dtype == torch.int8 and not module.int8.requires_grad


class _LoadPathStub(nn.Module):
    """A module with the `Base` methods that its weight loading calls."""

    _apply_conversion_mapping = Base._apply_conversion_mapping
    _drop_ignored_unexpected = Base._drop_ignored_unexpected


def _stub_for(model: nn.Module, *conversions) -> _LoadPathStub:
    """A stub whose `self.model` is `model`, loading with `conversions`."""
    stub = _LoadPathStub()
    stub.config = PreTrainedConfig()
    stub.model = model
    model.base_model_prefix = "model"
    if not hasattr(model, "_keys_to_ignore_on_load_unexpected"):
        model._keys_to_ignore_on_load_unexpected = None
    stub._weight_conversions = lambda: list(conversions)
    stub._maybe_apply_model_mapping = lambda: None
    stub.ignore_unexpected_prefixes = stub.ignore_unexpected_suffixes = []
    Base._create_hf_to_vllm_mapper(stub)
    return stub


def test_ignored_unexpected_patterns_match_renamed_keys():
    """Like Transformers, `_keys_to_ignore_on_load_unexpected` matches renamed keys
    and only drops weights nothing loads (A.X-K1's `post_mlp_layernorm` is renamed
    into `mlp` and unused only on its dense layers)."""
    model = nn.Module()
    model._keys_to_ignore_on_load_unexpected = [r"mlp\.post_norm"]
    model.layers = nn.ModuleList([nn.Module(), nn.Module()])
    model.layers[0].mlp = nn.Module()
    model.layers[0].mlp.post_norm = nn.RMSNorm(2)
    stub = _stub_for(model, WeightRenaming("post_norm", "mlp.post_norm"))
    weights = [(f"model.layers.{i}.post_norm.weight", torch.ones(2)) for i in range(2)]

    loaded = Base.load_weights(stub, weights)

    assert loaded == {"model.layers.0.mlp.post_norm.weight"}


requires_split = pytest.mark.skipif(
    not hasattr(core_model_loading, "Split"), reason="`Split` needs Transformers 5.20"
)


@requires_split
def test_convert_weights_splits_fused_gqa_qkv(dist_init, default_vllm_config):
    """A checkpoint that fuses GQA `[q|k|v]` into one tensor (Sarvam-30B) is split
    into each projection's size, after the renamings, also into a quantized module
    unless it's stored unquantized (in another dtype than the module's weight). The
    fused tensor of a skipped module is left for the loader to drop."""
    model = _LoadPathStub()
    model.config = PreTrainedConfig()
    model.self_attn = nn.Module()
    model.self_attn.q_proj = ReplicatedLinear(8, 8, bias=False)
    model.self_attn.k_proj = ReplicatedLinear(8, 2, bias=False)
    model.self_attn.v_proj = ReplicatedLinear(8, 2, bias=False)
    model.vision_tower = StageMissingLayer("vision_tower")
    converter = WeightConverter(
        source_patterns="query_key_value",
        target_patterns=["q_proj", "k_proj", "v_proj"],
        operations=[core_model_loading.Split(dim=0)],
    )
    model.hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_renaming=[
            WeightRenaming(r"^attention\.", "self_attn."),
            WeightRenaming(r"^vision_model\.", "vision_tower."),
        ]
    )
    model.weight_converters = [converter]
    fused = torch.arange(12 * 8, dtype=torch.float32).reshape(12, 8)

    weights = model._apply_conversion_mapping
    # Cached by `id`, which a model freed by an earlier test may have had
    _model_to_pp_missing_layer_names.pop(id(model), None)
    fused_weight = ("attention.query_key_value.weight", fused)
    pieces = dict(weights([fused_weight]))

    assert list(pieces) == [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
    ]
    split = [pieces[f"self_attn.{p}_proj.weight"] for p in "qkv"]
    torch.testing.assert_close(torch.cat(split), fused)
    assert [p.shape[0] for p in split] == [8, 2, 2]

    model.self_attn.q_proj.quant_method = SimpleNamespace(uses_meta_device=False)
    assert len(list(weights([fused_weight]))) == 3
    unquantized = (fused_weight[0], fused.bfloat16())
    with pytest.raises(ValueError, match="split of a tensor stored like its weight"):
        list(weights([unquantized]))
    model.self_attn.q_proj.quant_method.uses_meta_device = True
    assert len(list(weights([unquantized]))) == 3

    skipped = ("vision_model.query_key_value.weight", fused)
    assert list(weights([skipped])) == [("vision_tower.q_proj.weight", fused)]


def test_converters_apply_to_renamed_weights():
    """Like in Transformers, converters see the renamed checkpoint names, so those
    scoped to a sub-model apply too (Molmo2's `ff_proj`), and a `Concatenate` joins
    all of its sources (its `wte` embeddings)."""
    model = nn.Module()
    model.language_model = text = nn.Module()
    text.embed_tokens = nn.Embedding(3, 2)
    text.up_proj = nn.Linear(2, 2, bias=False)
    text.gate_proj = nn.Linear(2, 2, bias=False)
    chunk = WeightConverter(
        source_patterns="ff_proj.weight",
        target_patterns=["up_proj.weight", "gate_proj.weight"],
        operations=[core_model_loading.Chunk(dim=0)],
    )
    concat = WeightConverter(
        source_patterns=["wte.embedding", "wte.new_embedding"],
        target_patterns="embed_tokens.weight",
        operations=[core_model_loading.Concatenate(dim=0)],
    )
    for converter in (chunk, concat):
        converter.scope_prefix, converter.base_model_prefix = "language_model", "model"
    renaming = WeightRenaming(r"transformer\.", "language_model.")
    stub = _stub_for(model, renaming, chunk, concat)
    ff_proj, wte = torch.rand(4, 2), [torch.rand(2, 2), torch.rand(1, 2)]
    checkpoint = {
        "model.transformer.ff_proj.weight": ff_proj,
        "model.transformer.wte.embedding": wte[0],
        "model.transformer.wte.new_embedding": wte[1],
    }

    Base.load_weights(stub, checkpoint.items())

    up_gate = torch.cat([text.up_proj.weight, text.gate_proj.weight])
    torch.testing.assert_close(up_gate, ff_proj)
    torch.testing.assert_close(text.embed_tokens.weight, torch.cat(wte))


@requires_split
@pytest.mark.parametrize("lora", [False, True])
def test_split_into_vllm_fused_qkv(lora, dist_init, default_vllm_config):
    """`Split` sizes targets that vLLM fused into a `QKVParallelLinear` by its full
    head counts (here GQA), and each piece loads into its shard (Molmo2's
    `att_proj`), also once LoRA wraps it (reloading weights in place)."""
    model = nn.Module()
    model.self_attn = nn.Module()
    model.self_attn.qkv_proj = qkv = QKVParallelLinear(
        8, head_size=2, total_num_heads=4, total_num_kv_heads=1, bias=False
    )
    split = WeightConverter(
        source_patterns="query_key_value",
        target_patterns=["q_proj", "k_proj", "v_proj"],
        operations=[core_model_loading.Split(dim=0)],
    )
    stub = _stub_for(model, WeightRenaming(r"attention\.", "self_attn."), split)
    stub.hf_to_vllm_mapper |= WeightsMapper(
        orig_to_new_stacked={
            f"model.self_attn.{p}_proj": ("model.self_attn.qkv_proj", p) for p in "qkv"
        }
    )
    fused = torch.arange(12 * 8, dtype=torch.float32).reshape(12, 8)
    weights = [("model.attention.query_key_value.weight", fused)]

    if lora:
        record_metadata_for_reloading(stub)
        model.self_attn.qkv_proj = wrapper = MergedQKVParallelLinearWithLoRA(qkv)
        start_reload(stub)
    loaded = Base.load_weights(stub, weights)
    if lora:
        finish_reload(stub, default_vllm_config.model_config, fused.device)
        assert model.self_attn.qkv_proj is wrapper

    assert loaded == {"model.self_attn.qkv_proj.weight"}
    assert torch.equal(qkv.weight, fused)


def test_joining_into_a_quantized_module_is_rejected():
    """Converting into a quantized module by joining its sources (Molmo2's `wte`
    embeddings) is rejected, unless it quantizes online after loading."""
    model = nn.Module()
    model.embed_tokens = nn.Embedding(3, 2)
    concat = WeightConverter(
        source_patterns=["wte.embedding", "wte.new_embedding"],
        target_patterns="embed_tokens.weight",
        operations=[core_model_loading.Concatenate(dim=0)],
    )
    convert = _stub_for(model, concat)._apply_conversion_mapping
    wte = [("model.wte.embedding", torch.rand(2, 2))]
    wte += [("model.wte.new_embedding", torch.rand(1, 2))]

    model.embed_tokens.quant_method = SimpleNamespace(uses_meta_device=False)
    with pytest.raises(ValueError, match="quantized tensors is not supported"):
        list(convert(wte))
    model.embed_tokens.quant_method.uses_meta_device = True
    assert [name for name, _ in convert(wte)] == ["model.embed_tokens.weight"]


def test_converted_weight_with_no_module_is_left_to_the_loader():
    """A converted weight that no module on this rank loads (e.g. an MTP layer the
    loader ignores) is passed on unconverted for the loader to drop or report."""
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module()])
    layer = model.layers[0]
    layer.up_proj = nn.Linear(2, 2, bias=False)
    layer.gate_proj = nn.Linear(2, 2, bias=False)
    chunk = WeightConverter(
        source_patterns="ff_proj.weight",
        target_patterns=["up_proj.weight", "gate_proj.weight"],
        operations=[core_model_loading.Chunk(dim=0)],
    )
    stub = _stub_for(model, chunk)
    stub.ignore_unexpected_prefixes = ["model.layers.1."]
    ff_proj = torch.rand(4, 2)
    checkpoint = [(f"model.layers.{i}.ff_proj.weight", ff_proj) for i in range(2)]

    Base.load_weights(stub, checkpoint)

    up_gate = torch.cat([layer.up_proj.weight, layer.gate_proj.weight])
    torch.testing.assert_close(up_gate, ff_proj)


def _quantized_split_stub() -> _LoadPathStub:
    """Molmo2's fused `att_proj` (a module's `Split`) and `ff_proj.weight` (a weight's
    `Chunk`), loaded into vLLM's fused `qkv_proj` and `gate_up_proj`."""
    model = _LoadPathStub()
    model.config = PreTrainedConfig()
    model.self_attn = nn.Module()
    model.self_attn.qkv_proj = QKVParallelLinear(
        6, head_size=2, total_num_heads=4, total_num_kv_heads=1
    )
    model.self_attn.qkv_proj.weight_block_size = [2, 2]
    model.mlp = nn.Module()
    model.mlp.gate_up_proj = MergedColumnParallelLinear(6, [4, 4])
    stacked: dict[str, tuple[str, ShardId]] = {
        f"self_attn.{p}_proj": ("self_attn.qkv_proj", p) for p in "qkv"
    }
    stacked |= {"mlp.gate_proj": ("mlp.gate_up_proj", 0)}
    stacked |= {"mlp.up_proj": ("mlp.gate_up_proj", 1)}
    model.hf_to_vllm_mapper = WeightsMapper(orig_to_new_stacked=stacked)
    model.weight_converters = [
        WeightConverter(
            source_patterns="att_proj",
            target_patterns=["q_proj", "k_proj", "v_proj"],
            operations=[core_model_loading.Split(dim=0)],
        ),
        WeightConverter(
            source_patterns="ff_proj.weight",
            target_patterns=["up_proj.weight", "gate_proj.weight"],
            operations=[core_model_loading.Chunk(dim=0)],
        ),
    ]
    return model


def _param(cls: type[BasevLLMParameter], **kwargs) -> partial[BasevLLMParameter]:
    """A vLLM parameter of `cls`, built in the test, which has the TP group."""
    return partial(cls, data=torch.empty(0), weight_loader=lambda *_: None, **kwargs)


_SPLIT_CASES = {
    # (checkpoint name, vLLM parameter it loads into, shape, pieces or `None` = copy)
    "fp8_per_tensor": (
        "self_attn.att_proj.weight_scale",
        _param(PerTensorScaleParameter),
        (1,),
        None,
    ),
    "modelopt_0_dim": (
        "mlp.ff_proj.input_scale",
        _param(PerTensorScaleParameter),
        (),
        None,
    ),
    "weight_shape": (
        "mlp.ff_proj.weight_shape",
        _param(BasevLLMParameter),
        (2,),
        None,
    ),
    "per_channel": (
        "self_attn.att_proj.weight_scale",
        _param(ChannelQuantScaleParameter, output_dim=0),
        (12, 1),
        [(8, 1), (2, 1), (2, 1)],
    ),
    "per_channel_1d_same_length": (
        "mlp.ff_proj.weight_scale",
        _param(ChannelQuantScaleParameter, output_dim=0),
        (8,),
        [(4,), (4,)],
    ),
    "block": (
        "self_attn.att_proj.weight_scale",
        _param(BlockQuantScaleParameter, output_dim=0, input_dim=1),
        (6, 3),
        [(4, 3), (1, 3), (1, 3)],
    ),
    "packed_along_input": (
        "mlp.ff_proj.weight_packed",
        _param(
            PackedvLLMParameter,
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=8,
        ),
        (8, 3),
        [(4, 3), (4, 3)],
    ),
    "gptq_qweight_transposed": (
        "self_attn.att_proj.qweight",
        _param(
            PackedvLLMParameter,
            input_dim=0,
            output_dim=1,
            packed_dim=0,
            packed_factor=8,
        ),
        (2, 12),
        [(2, 8), (2, 2), (2, 2)],
    ),
    "gptq_qzeros_packed_along_output": (
        "mlp.ff_proj.qzeros",
        _param(
            PackedvLLMParameter,
            input_dim=0,
            output_dim=1,
            packed_dim=1,
            packed_factor=4,
        ),
        (1, 2),
        [(1, 1), (1, 1)],
    ),
    "gptq_g_idx_same_length": (
        "mlp.ff_proj.g_idx",
        _param(RowvLLMParameter, input_dim=0),
        (8,),
        None,
    ),
}


@requires_split
@pytest.mark.parametrize(
    ("name", "param", "shape", "pieces"),
    list(_SPLIT_CASES.values()),
    ids=list(_SPLIT_CASES),
)
def test_convert_weights_splits_quantized_tensors(
    name, param, shape, pieces, dist_init, default_vllm_config
):
    """The other tensors a quantized checkpoint stores with a weight that a converter
    splits (Molmo2's and Sarvam-30B's quantized checkpoints) are split like the weight,
    along the output dim of the vLLM parameter they load into and in its units (rows,
    blocks or packed values), or copied to every piece (`None`) if that parameter has
    none, whatever their shape."""
    model = _quantized_split_stub()
    param = param()
    module, param_name = name.rsplit(".", 1)
    prefix = module.rpartition(".")[0]
    fused = {"self_attn": "qkv_proj", "mlp": "gate_up_proj"}[prefix]
    model.get_submodule(f"{prefix}.{fused}").register_parameter(param_name, param)
    tensor = torch.rand(shape)
    targets = {"self_attn": ["q", "k", "v"], "mlp": ["up", "gate"]}[prefix]

    converted = dict(model._apply_conversion_mapping([(name, tensor)]))

    assert list(converted) == [f"{prefix}.{t}_proj.{param_name}" for t in targets]
    if pieces is None:
        assert all(piece is tensor for piece in converted.values())
    else:
        assert [tuple(piece.shape) for piece in converted.values()] == pieces
        joined = torch.cat(list(converted.values()), dim=param.output_dim)
        torch.testing.assert_close(joined, tensor)


@requires_split
@pytest.mark.parametrize("module", ["self_attn.att_proj", "mlp.ff_proj"])
def test_convert_weights_rejects_quantized_tensors_that_dont_split(
    module, dist_init, default_vllm_config
):
    """A tensor of a split module that doesn't divide like the parameter it loads
    into fails by name, for a module's converter and a weight's."""
    model = _quantized_split_stub()
    for fused in (model.self_attn.qkv_proj, model.mlp.gate_up_proj):
        scale = _param(ChannelQuantScaleParameter, output_dim=0)
        fused.register_parameter("weight_scale", scale())
    convert = model._apply_conversion_mapping

    with pytest.raises(ValueError, match=f"Cannot split '{module}.weight_scale'"):
        list(convert([(f"{module}.weight_scale", torch.rand(5, 1))]))


@create_new_process_for_each_test("spawn")
@override_parallel_groups(SingleRankGroup())
def test_forward_keeps_mrope_channels(tmp_path):
    """Fill the position buffer to catch both undersizing and dropped channels."""
    for model_type, arch, sections in (
        ("qwen2_vl_text", "Qwen2VLTextModel", [16, 24, 24]),
        ("hunyuan_vl_text", "HunYuanVLTextModel", [16, 16, 16, 16]),
    ):
        AutoConfig.for_model(
            model_type,
            architectures=[arch],
            num_hidden_layers=0,
            hidden_size=128,
            num_attention_heads=1,
            num_key_value_heads=1,
            vocab_size=128,
            pad_token_id=0,
            rope_parameters={"rope_type": "default", "mrope_section": sections},
        ).save_pretrained(tmp_path / model_type)
        config = VllmConfig(
            model_config=ModelConfig(
                str(tmp_path / model_type),
                model_impl="transformers",
                dtype="float32",
                enforce_eager=True,
            ),
            scheduler_config=SchedulerConfig.default_factory(
                max_num_batched_tokens=6, max_num_seqs=1
            ),
        )
        with set_current_vllm_config(config), torch.device(config.device_config.device):
            model = Base(vllm_config=config)
            positions = torch.arange(len(sections) * 6).view(len(sections), 6)
            model(None, positions, inputs_embeds=torch.ones(6, 128))
            assert torch.equal(model.mrope_positions, positions.flatten()), model_type
