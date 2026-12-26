# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test the functionality of the Transformers modeling backend."""

import ast
import contextlib
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Container
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import transformers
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
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4GroupedLinear
from transformers.utils.generic import is_flash_attention_requested

from vllm.config import (
    AttentionConfig,
    KernelConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.model_arch import ModelArchitectureConfig
from vllm.lora.layers import MergedQKVParallelLinearWithLoRA
from vllm.lora.request import LoRARequest
from vllm.model_executor import model_loader
from vllm.model_executor.layers import rotary_embedding
from vllm.model_executor.layers.attention import Attention, MLAAttention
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
from vllm.model_executor.models.transformers import (
    base,
    causal,
    vllm_attention_forward,
    vllm_mla_attention_forward,
)
from vllm.model_executor.models.transformers.base import Base
from vllm.model_executor.models.transformers.causal import (
    _OpaqueBaseModel,
    probe_output_head,
    stub_base_model,
    to_output_head,
)
from vllm.model_executor.models.transformers.fuser import get_fuser, get_fusers
from vllm.model_executor.models.transformers.fusers import (
    AttentionFuser,
    MLAFuser,
    MMEncoderAttentionFuser,
)
from vllm.model_executor.models.transformers.fusers.attention import (
    VLLM_ATTN_ATTR,
    VLLM_ATTN_IMPL,
    VLLM_MM_ENCODER_ATTN_IMPL,
)
from vllm.model_executor.models.transformers.fx_utils import trace
from vllm.model_executor.models.transformers.multimodal import MultiModalMixin
from vllm.model_executor.models.transformers.utils import (
    infer_dynamic_arg_dims,
    recursive_replace_linear,
    replace_linear_class,
)
from vllm.model_executor.models.utils import (
    ShardId,
    StageMissingLayer,
    WeightsMapper,
    _model_to_pp_missing_layer_names,
    extract_layer_index,
)
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    PackedvLLMParameter,
    PerTensorScaleParameter,
    RowvLLMParameter,
)
from vllm.models.deepseek_v4.attention import CompressedAttention
from vllm.models.deepseek_v4.nvidia.flashmla import FlashMLACompressedAttention
from vllm.platforms import current_platform
from vllm.transformers_utils.model_arch_config_convertor import (
    ModelArchConfigConvertorBase,
)
from vllm.utils.torch_utils import set_default_torch_dtype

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
        # Merges the heads by the shape of the attention output
        (
            "openai-community/gpt2",
            "transformers",
            {"GLUFuser": 0, "QKVFuser": 0},
            False,
        ),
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


class GroupedProjection(DeepseekV4GroupedLinear):
    def __init__(self, hidden_size: int):
        super().__init__(hidden_size // 2, hidden_size, 2)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        grouped = super().forward(hidden_states.unflatten(-1, (2, -1)))
        return self.out_proj(grouped.flatten(-2))


def test_recursive_replace_keeps_custom_linear_and_replaces_child(tp_init):
    from vllm.model_executor.offloader import NoopOffloader

    model = nn.Module()
    model.proj = projection = GroupedProjection(8)
    backend = SimpleNamespace(
        vllm_config=None,
        quant_config=None,
        tp_group=SimpleNamespace(world_size=1),
        _tp_plan=lambda: {},
        _vocab_embeddings=lambda: [],
        _offloader=NoopOffloader,
        _decoder_layers=None,
        _tower_model_names=(),
        hf_to_vllm_mapper=WeightsMapper(),
    )
    Base.recursive_replace(backend, model, "model")

    assert model.proj is projection
    assert isinstance(projection.out_proj, ReplicatedLinear)


def test_grouped_linear_is_sharded_by_group(tp_init, monkeypatch):
    from vllm.model_executor.offloader import NoopOffloader

    hf = DeepseekV4GroupedLinear(4, 8, 4)
    nn.init.normal_(hf.weight)
    grouped = torch.randn(1, 3, 4, 4)  # [batch, tokens, groups, in_features]
    outputs = []
    linear = "vllm.model_executor.layers.linear.get_tensor_model_parallel_"
    monkeypatch.setattr(f"{linear}world_size", lambda: 2)
    for rank in range(2):
        monkeypatch.setattr(f"{linear}rank", lambda rank=rank: rank)
        model = nn.Module()
        model.proj = hf
        backend = SimpleNamespace(
            model=model,
            vllm_config=None,
            quant_config=None,
            tp_group=SimpleNamespace(world_size=2),
            _tp_plan=lambda: {"proj": "colwise"},
            _vocab_embeddings=lambda: [],
            _offloader=NoopOffloader,
            _decoder_layers=None,
            _tower_model_names=(),
            hf_to_vllm_mapper=WeightsMapper(),
        )
        Base.recursive_replace(backend, model, "model")
        model.proj.weight_loader(model.proj.weight, hf.weight.data)
        model.proj.quant_method.process_weights_after_loading(model.proj)
        # Transformers reshapes the rank's heads by the total number of groups
        heads = grouped.chunk(2, dim=-2)[rank]
        outputs.append(model.proj(heads.reshape(1, 3, 4, -1)))
    torch.testing.assert_close(torch.cat(outputs, dim=-2), hf(grouped))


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


def test_recursive_replace_linear_keeps_parent_and_replaces_child(tp_init):
    projection = GroupedProjection(8)
    model = nn.Sequential(projection)
    recursive_replace_linear(model, quant_config=None)

    assert model[0] is projection
    assert isinstance(projection.out_proj, ReplicatedLinear)


def test_custom_forward_linear_stays_unquantized(caplog_vllm, disable_log_dedup):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    linear = DeepseekV4GroupedLinear(4, 8, 2)
    assert replace_linear_class(linear, quant_config=Fp8Config()) is linear
    assert "DeepseekV4GroupedLinear has a custom forward" in caplog_vllm.text


def test_custom_forward_linear_is_kept(tp_init, monkeypatch):
    linear = DeepseekV4GroupedLinear(4, 8, 2)
    assert replace_linear_class(linear, "colwise") is linear

    monkeypatch.setattr(
        "vllm.model_executor.models.transformers.utils."
        "get_tensor_model_parallel_world_size",
        lambda: 2,
    )
    with pytest.raises(NotImplementedError, match="Cannot apply TP style"):
        replace_linear_class(linear, "colwise")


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
    model = SimpleNamespace(text_config=SimpleNamespace(), attention_fusers={})

    with pytest.raises(
        ValueError,
        match="Layer 0 does not dispatch through the Transformers attention interface",
    ):
        Base._get_attn_cls(model, 0)


class RecordedAttention(Attention):
    """Records what the backend builds it with."""

    def __init__(self, **kwargs):
        nn.Module.__init__(self)
        self.kwargs = kwargs


class RecordedMLAAttention(MLAAttention):
    """Records what the backend calls it with."""

    def __init__(self, **kwargs):
        nn.Module.__init__(self)
        self.v_head_dim = kwargs["v_head_dim"]

    def forward(self, q, kv_c_normed, k_pe, output_shape=None, *args, **kwargs):
        self.latent_shape = kv_c_normed.shape
        return q.new_empty(output_shape)


def build_mla_backend(kv_lora_ranks: list[int], unfused: Container = ()) -> Base:
    """A backend whose layers have these latent sizes, up to building attention."""
    dims = dict(qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)
    models = [build_model("deepseek_v3", kv_lora_rank=r, **dims) for r in kv_lora_ranks]
    model_config = ModelConfig.__new__(ModelConfig)
    model_config.hf_text_config = models[0].config
    model_config.model_arch_config = ModelArchitectureConfig.from_layers(
        [ModelArchConfigConvertorBase(m.config, m.config).convert() for m in models]
    )

    backend = Base.__new__(Base)
    nn.Module.__init__(backend)
    backend.model = nn.ModuleList(models)
    backend.text_config = models[0].config
    backend.model_config = model_config
    backend.parallel_config = ParallelConfig()
    backend.cache_config = backend.quant_config = None
    backend.hf_to_vllm_mapper = WeightsMapper()
    backend.fusers, backend.attention_fusers = {}, {}
    backend._is_bidirectional = False
    backend._pp_indices = lambda: (0, NUM_LAYERS)
    backend.vllm_config = vllm_config = SimpleNamespace(
        model_config=model_config, kv_transfer_config=None
    )
    for i in range(NUM_LAYERS):
        prefix = f"model.{i}.layers.{i}.self_attn"
        attention = backend.get_submodule(prefix)
        backend.attention_fusers[i] = (prefix, get_fuser(attention, AttentionFuser))
        fuser = get_fuser(attention, MLAFuser)
        fused = i not in unfused and fuser.validate(attention, vllm_config)
        backend.fusers[prefix] = [fuser] if fused else []
    return backend


@pytest.mark.parametrize(
    "kv_lora_ranks, unfused, start_layer, use_mla",
    [
        # No shared MLA backend supports a latent of 1024 + 64
        ([512, 1024, 512, 1024], (), 0, True),
        # Another pipeline rank holds the MLA layers
        ([512, 512, 1024, 1024], (), 2, True),
        # The config asks for MLA, but some layers or all of them don't fuse
        ([512] * 4, (1, 3), 0, True),
        ([512] * 4, range(4), 0, False),
    ],
)
def test_attention_class_is_chosen_per_layer(
    kv_lora_ranks, unfused, start_layer, use_mla, monkeypatch
):
    """A layer which can't use MLA gets its latent expanded for full attention."""
    monkeypatch.setattr(base, "Attention", RecordedAttention)
    monkeypatch.setattr(base, "MLAAttention", RecordedMLAAttention)
    backend = build_mla_backend(kv_lora_ranks, unfused)
    backend._pp_indices = lambda: (start_layer, NUM_LAYERS)

    backend._create_attention_instances()

    # A rank without MLA layers must not claim that the whole model has none
    assert backend.model_config.use_mla == use_mla
    assert use_mla or backend.model_config.get_head_size() == 128 + 64
    assert "VLLM_MLA_DISABLE" not in os.environ
    for i in range(start_layer, NUM_LAYERS):
        attention = backend.model[i].layers[i].self_attn
        if kv_lora_ranks[i] == 512 and i not in unfused:
            query, k_pe = torch.empty(1, 4, 3, 192), torch.empty(1, 1, 3, 64)
            interface = ALL_ATTENTION_FUNCTIONS[VLLM_ATTN_IMPL]
            interface(attention, query, torch.empty(1, 3, 512), k_pe, None)
            assert attention.attn.latent_shape == (3, 512)
        else:
            assert type(attention.attn) is RecordedAttention
            assert attention.attn.kwargs["head_size"] == 128 + 64
            assert attention.attn.kwargs["num_kv_heads"] == 4


@pytest.mark.parametrize("feature", ["Decode context parallelism", "KV connectors"])
def test_mla_with_full_attention_layers_is_rejected(feature, monkeypatch):
    """These could be silently wrong for a model with both kinds of layers."""
    monkeypatch.setattr(base, "Attention", RecordedAttention)
    monkeypatch.setattr(base, "MLAAttention", RecordedMLAAttention)
    backend = build_mla_backend([512, 1024, 512, 1024])
    if feature == "KV connectors":
        backend.vllm_config.kv_transfer_config = KVTransferConfig()
    else:
        backend.parallel_config.decode_context_parallel_size = 2

    with pytest.raises(ValueError, match=rf"{feature}.* layers \[1, 3\]"):
        backend._create_attention_instances()


class RecordedCompressor(nn.Module):
    """Stands in for `DeepseekCompressor`."""

    def __init__(self, config, ratio):
        super().__init__()
        self.ape = nn.Parameter(torch.empty(ratio, config.head_dim))
        self.fused_wkv_wgate = nn.Linear(
            config.hidden_size, 2 * config.head_dim, bias=False
        )
        self.norm = nn.RMSNorm(config.head_dim)

    def forward(self, kv_score, positions, rotary_emb):
        self.num_tokens = len(kv_score), len(positions)


class RecordedIndexer(nn.Module):
    """Stands in for `DeepseekV4Indexer`."""

    def __init__(self, config, ratio):
        super().__init__()
        self.compressor = RecordedCompressor(config, ratio)
        self.wq_b = nn.Linear(config.q_lora_rank, 1, bias=False)
        self.weights_proj = nn.Linear(config.hidden_size, 1, bias=False)
        # vLLM's linear layers return their bias as well
        self.weights_proj.register_forward_hook(lambda module, args, out: (out, None))

    def forward(self, hidden_states, qr, kv_score, weights, positions, rotary_emb):
        self.compressor(kv_score, positions, rotary_emb)
        self.wq_b(qr)
        assert len(weights) == len(hidden_states)
        return qr, None, weights


class RecordedCompressedAttention(CompressedAttention):
    """Records what the backend builds and calls it with."""

    get_padded_num_q_heads = forward_mqa = None

    def __init__(self, vllm_config, prefix, scale, topk_indices_buffer):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.scale, self.head_dim = scale, config.head_dim
        self.n_local_heads = config.num_attention_heads
        self.attn_sink = nn.Parameter(torch.empty(self.n_local_heads))
        self.rotary_emb = self.compressor = self.indexer = None
        self._index_inputs = None, None, None
        layer_type = config.layer_types[extract_layer_index(prefix)]
        if ratio := config.compress_rates.get(layer_type):
            self.compressor = RecordedCompressor(config, ratio)
        if layer_type == "compressed_sparse_attention":
            self.indexer = RecordedIndexer(config, ratio)

    def attend(self, q, kv):
        self.num_tokens = len(q), len(kv)
        assert (self._index_inputs[0] is None) == (self.indexer is None)
        return q


@pytest.fixture
def compressed_backend(monkeypatch) -> Base:
    """A backend on DeepSeek-V4 with its attention built."""
    from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config

    layer_types = [
        "sliding_attention",
        "heavily_compressed_attention",
        "compressed_sparse_attention",
        "compressed_sparse_attention",
    ]
    hf_model = build_model("deepseek_v4", layer_types=layer_types)
    config = hf_model.config
    config._attn_implementation = VLLM_ATTN_IMPL
    compressor_cls = type(hf_model.layers[1].self_attn.compressor)
    # Older Transformers versions don't name it
    monkeypatch.setattr(
        compressor_cls, "kernel_layer_name", "KVCompressor", raising=False
    )
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        "vllm.models.deepseek_v4.nvidia.compressed_attention.select_compressed_attn_cls",
        lambda vllm_config: RecordedCompressedAttention,
    )

    backend = Base.__new__(Base)
    nn.Module.__init__(backend)
    backend.model, backend.text_config = hf_model, config
    backend.model_config = SimpleNamespace(
        hf_config=config,
        use_mla=False,
        model_arch_config=[SimpleNamespace(head_size=config.head_dim)] * NUM_LAYERS,
        get_num_attention_heads=lambda parallel_config, arch_config: 4,
    )
    backend.vllm_config = SimpleNamespace(
        model_config=backend.model_config,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )
    backend.parallel_config = backend.cache_config = None
    unquantized = [
        "model.layers.2.self_attn.compressor.indexer.q_b_proj",
        "model.layers.3.self_attn.compressor*",
    ]
    backend.quant_config = ModelOptFp8Config("FP8", True, None, unquantized)
    backend._is_bidirectional = False
    backend._pp_indices = lambda: (0, NUM_LAYERS)
    backend.attention_fusers, stacked = {}, {}
    names = [
        # Older Transformers versions call it `scorer`
        f"model.{name}".replace(".scorer.", ".selector.")
        for name, _ in hf_model.named_parameters()
    ]
    backend.compressor_weights = [name for name in names if ".compressor." in name]
    for i, layer in enumerate(hf_model.layers):
        prefix, attention = f"model.layers.{i}.self_attn", layer.self_attn
        backend.attention_fusers[i] = (prefix, get_fuser(attention, AttentionFuser))
        if attention.compressor is not None:
            # Not from the cache, which would keep the patched class
            fuser = get_fusers.__wrapped__(attention.compressor)[0]
            prefix = f"{prefix}.compressor"
            attention.compressor = fuser.fuse(attention.compressor, prefix, None)
            stacked |= fuser.orig_to_new_stacked(prefix)
    backend.hf_to_vllm_mapper = WeightsMapper(orig_to_new_stacked=stacked)
    with torch.device("meta"):
        backend._create_attention_instances()
    return backend


def test_unsupported_compressed_attention_is_rejected(compressed_backend, monkeypatch):
    """Full attention over a compressed layer's window would be silently wrong."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    with pytest.raises(NotImplementedError, match="only supports on CUDA"):
        compressed_backend._create_attention_instances()


def test_compressed_attention_gets_the_new_tokens_only(compressed_backend):
    """VLLM's compressor fills the cache that its attention reads."""
    num_tokens, config = 3, compressed_backend.text_config
    hidden_states = torch.empty(1, num_tokens, config.hidden_size, device="meta")
    position_ids = torch.empty(1, num_tokens, dtype=torch.long, device="meta")
    rope = (torch.empty(1, num_tokens, 2, device="meta"),) * 2
    mask = torch.empty(1, 1, num_tokens, num_tokens, device="meta")
    inputs = (
        hidden_states,
        {"main": rope, "compress": rope},
        position_ids,
        {"sliding_attention": mask, "compression": None},
    )
    for layer in compressed_backend.model.layers:
        attention = layer.self_attn
        output, _ = attention(*inputs)
        assert output.shape == hidden_states.shape
        assert attention.sinks is attention.attn.attn_sink
        assert attention.attn.scale == attention.scaling
        assert attention.attn.num_tokens == (num_tokens, num_tokens)
        if attention.compressor is not None:
            compressor = attention.attn.compressor
            assert compressor.num_tokens == (num_tokens, num_tokens)
        if (indexer := attention.attn.indexer) is not None:
            assert indexer.compressor.num_tokens == (num_tokens, num_tokens)

    attention.attn.n_local_heads //= 2  # As with 2 tensor parallel ranks
    with pytest.raises(ValueError, match="tensor parallel plan"):
        attention(*inputs)


def test_compressed_attention_loads_the_compressor_weights(compressed_backend):
    """Every checkpoint name reaches the parameter that vLLM's layer applies."""
    weights: dict[str, tuple[str, int | None]] = {
        "position_bias": ("compressor.ape", None),
        "kv_norm.weight": ("compressor.norm.weight", None),
        "kv_proj.weight": ("compressor.fused_wkv_wgate.weight", 0),
        "gate_proj.weight": ("compressor.fused_wkv_wgate.weight", 1),
    }
    weights |= {f"indexer.{k}": (f"indexer.{v}", i) for k, (v, i) in weights.items()}
    weights |= {
        "indexer.q_b_proj.weight": ("indexer.wq_b.weight", None),
        "indexer.selector.weights_proj.weight": ("indexer.weights_proj.weight", None),
    }
    for name in compressed_backend.compressor_weights:
        attention, _, weight = name.partition(".compressor.")
        native, shard_id = weights[weight]
        mapped = compressed_backend.hf_to_vllm_mapper._map_name_with_shard(name)
        assert mapped is not None and mapped[1] == shard_id
        param = compressed_backend.get_parameter(mapped[0])
        assert param is compressed_backend.get_parameter(f"{attention}.attn.{native}")

    for i in (2, 3):
        name = f"model.layers.{i}.self_attn.attn.indexer.wq_b"
        assert compressed_backend.quant_config.is_layer_excluded(name)


@pytest.mark.parametrize(
    "layer_type",
    [
        "sliding_attention",
        "heavily_compressed_attention",
        "compressed_sparse_attention",
    ],
)
def test_compressed_attention_stand_in_has_the_real_weights(
    monkeypatch, tp_init, layer_type
):
    """A weight that `CompressedAttention` gains has to come from the Transformers model
    too. A quantized checkpoint loads without a check for missing weights."""
    config = AutoConfig.for_model(
        "deepseek_v4", num_hidden_layers=1, layer_types=[layer_type]
    )
    vllm_config = VllmConfig(
        attention_config=AttentionConfig(sparse_mla_prefill_workspace_factor=2),
        kernel_config=KernelConfig(enable_jit_warmup=False),
    )
    vllm_config.model_config = SimpleNamespace(hf_config=config, max_model_len=512)
    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    monkeypatch.setattr(torch.cuda, "Event", lambda: None)
    with set_current_vllm_config(vllm_config), torch.device("meta"):
        real = FlashMLACompressedAttention(vllm_config, "layers.0.attn")
        stand_in = RecordedCompressedAttention(vllm_config, "layers.0.attn", 1.0, None)
    names, stand_in_names = (
        {name for name, _ in m.named_parameters()} for m in (real, stand_in)
    )
    assert names == stand_in_names


class EchoCompressedAttention(CompressedAttention):
    """Attention of 2 local heads that returns its queries."""

    def __init__(self, kv_cache_dtype: torch.dtype, padded_heads: int):
        nn.Module.__init__(self)
        self.n_local_heads, self.padded_heads, self.head_dim = 2, padded_heads, 8
        self.kv_cache_torch_dtype = kv_cache_dtype
        self.scored = []
        self.indexer = SimpleNamespace(indexer_op=lambda _, *q: self.scored.append(q))
        self._index_inputs = "index_q", "scale", "weights"
        self.rotary_emb = SimpleNamespace(cos_sin_cache="cos_sin")
        self.swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache="window")

    @classmethod
    def get_padded_num_q_heads(cls, num_heads):
        return num_heads

    def forward_mqa(self, q, kv, positions, output):
        assert q.is_contiguous()
        self.q_dtype = q.dtype
        output.copy_(q)


@pytest.mark.parametrize(
    ("kv_cache_dtype", "padded_heads"), [(torch.uint8, 2), (torch.float8_e4m3fn, 4)]
)
def test_attend_caches_the_kv_and_pads_the_queries(
    monkeypatch, kv_cache_dtype, padded_heads
):
    """The model applied RoPE already, so the insert must not rotate again."""
    inserts = []
    monkeypatch.setattr(
        torch.ops._C,
        "fused_deepseek_v4_kv_rope_insert",
        lambda *args: inserts.append(args),
        raising=False,
    )
    swa_metadata = SimpleNamespace(slot_mapping="slots", block_size=16)
    context = SimpleNamespace(attn_metadata={"swa": swa_metadata})
    monkeypatch.setattr(
        "vllm.models.deepseek_v4.attention.get_forward_context", lambda: context
    )
    attn = EchoCompressedAttention(kv_cache_dtype, padded_heads)
    q = torch.randint(-8, 8, (2, 3, 8)).to(torch.bfloat16).transpose(0, 1)
    kv = torch.ones(3, 8, dtype=torch.bfloat16)

    out = attn.attend(q, kv)

    torch.testing.assert_close(out, q)
    assert attn.scored == [(("index_q", "scale"), None, "weights")]
    is_fp8_row = kv_cache_dtype == torch.float8_e4m3fn
    assert attn.q_dtype == (kv_cache_dtype if is_fp8_row else q.dtype)
    ((insert_kv, cache, slots, positions, cos_sin, block_size, *_),) = inserts
    assert insert_kv is kv
    assert (cache, slots, cos_sin, block_size) == ("window", "slots", "cos_sin", 16)
    assert positions.tolist() == [0, 0, 0]


def test_mla_layers_use_their_own_dims(monkeypatch):
    """The model-wide config only describes a layer if every layer is the same."""
    kv_lora_ranks, windows = (16, 32), [None, 4]
    modules, attention_fusers, fusers = {}, {}, {}
    for i, rank in enumerate(kv_lora_ranks):
        prefix = f"layers.{i}.self_attn"
        model = build_model(
            "deepseek_v3",
            q_lora_rank=None,
            kv_lora_rank=rank,
            qk_nope_head_dim=rank // 2,
            qk_rope_head_dim=8,
            v_head_dim=rank // 2,
        )
        modules[prefix] = attention = model.get_submodule(prefix)
        attention_fusers[i] = (prefix, AttentionFuser.match(None, attention))
        fusers[prefix] = [MLAFuser.match(trace(attention), attention)]
    text_config = model.config
    text_config.layer_types = [
        "sliding_attention" if window else "full_attention" for window in windows
    ]
    text_config.sliding_window = 4
    # Stands in for `MLAAttention`, recording what each layer is built with.
    monkeypatch.setattr(base, "MLAAttention", SimpleNamespace)
    stub = SimpleNamespace(
        text_config=text_config,
        model_config=SimpleNamespace(
            hf_text_config=text_config,
            model_arch_config=[
                SimpleNamespace(head_size=rank) for rank in kv_lora_ranks
            ],
            get_num_attention_heads=lambda parallel_config, arch_config: 4,
        ),
        parallel_config=None,
        cache_config=None,
        quant_config=None,
        attention_fusers=attention_fusers,
        fusers=fusers,
        get_submodule=modules.__getitem__,
        _get_attn_cls=lambda layer_idx: SimpleNamespace,
        _pp_indices=lambda: (0, 2),
    )

    Base._create_attention_instances(stub)

    layers = [module.attn for module in modules.values()]
    assert [
        (layer.kv_lora_rank, layer.qk_nope_head_dim, layer.v_head_dim)
        for layer in layers
    ] == [(rank, rank // 2, rank // 2) for rank in kv_lora_ranks]
    assert [layer.sliding_window for layer in layers] == windows


@pytest.mark.parametrize(
    ("layer_type", "limit"),
    [("indexed_attention", 32), ("chunked_attention", 64), ("hybrid", 0)],
)
def test_unsupported_layer_type_is_rejected(
    layer_type: str, limit: int, monkeypatch, caplog_vllm
):
    """Such a layer is only accepted up to the length where it equals full attention."""
    monkeypatch.setattr(base, "Attention", RecordedAttention)
    monkeypatch.setattr(base, "MLAAttention", RecordedMLAAttention)
    backend = build_mla_backend([512] * NUM_LAYERS, unfused=[1])
    config, model_config = backend.text_config, backend.model_config
    config.index_topk, config.attention_chunk_size = 32, 64
    config.compress_rates = {layer_type: 4}
    hint = f"--max-model-len {limit}" if limit else "support.$"
    # Layer 0 uses MLA, layer 1 full attention
    for i in range(2):
        config.layer_types = ["full_attention"] * NUM_LAYERS
        config.layer_types[i] = layer_type
        model_config.max_model_len = limit
        backend._create_attention_instances()

        model_config.max_model_len += 1
        with pytest.raises(ValueError, match=f"Layer {i} uses `{layer_type}`.*{hint}"):
            backend._create_attention_instances()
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


class EchoQueryAttention(nn.Module):
    """Stand-in for vLLM's attention layer that returns each head's query, in the
    layout the real layer returns. It ignores the other inputs (keys and values, or
    MLA's latent and rope key), so the test passes stand-ins for them."""

    def __init__(self, v_head_dim: int):
        super().__init__()
        self.v_head_dim = v_head_dim

    def forward(self, query, *args, output_shape=None):
        if output_shape is None:  # `Attention`, at the query head size
            return query
        return query[..., : self.v_head_dim].reshape(output_shape)  # `MLAAttention`


@pytest.mark.parametrize(
    "forward,v_head_dim",
    [
        (vllm_attention_forward, 16),
        (vllm_attention_forward, 8),
        (vllm_mla_attention_forward, 8),
    ],
)
def test_attention_output_is_per_head(forward: Callable, v_head_dim: int):
    """Like eager, the interfaces return `[batch, tokens, heads, v_head_dim]`."""
    query = torch.randn(1, 4, 5, 16)  # [batch, heads, tokens, head_dim]
    value = torch.randn(1, 4, 5, v_head_dim)
    module = nn.Module()
    setattr(module, VLLM_ATTN_ATTR, EchoQueryAttention(v_head_dim))
    output, _ = forward(module, query, query, value, None)
    torch.testing.assert_close(output, query.transpose(1, 2)[..., :v_head_dim])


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
@pytest.mark.parametrize("keep_hf_linear", [False, True])
def test_convert_weights_splits_fused_gqa_qkv(
    dist_init, default_vllm_config, keep_hf_linear
):
    """A checkpoint that fuses GQA `[q|k|v]` into one tensor (Sarvam-30B) is split
    into each projection's size, after the renamings, also into a quantized module
    unless it's stored unquantized (in another dtype than the module's weight). The
    fused tensor of a skipped module is left for the loader to drop."""
    model = _LoadPathStub()
    model.config = PreTrainedConfig()
    model.self_attn = nn.Module()
    model.self_attn.q_proj = ReplicatedLinear(8, 8, bias=False)
    model.self_attn.k_proj = (
        DeepseekV4GroupedLinear(8, 2, 2)
        if keep_hf_linear
        else ReplicatedLinear(8, 2, bias=False)
    )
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
