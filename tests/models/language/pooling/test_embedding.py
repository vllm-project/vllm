# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext

import pytest
import torch
from transformers import AutoConfig, AutoModel

from vllm import PoolingParams
from vllm.config import PoolerConfig

from ...utils import check_embeddings_close

BUCKETED = dict(share_att_key=True, position_buckets=8, norm_rel_ebd="layer_norm")


@pytest.mark.core_model
@pytest.mark.parametrize(
    "model_type,modes,overrides,cuda_dtype",
    [
        ("deberta", "p2c|c2p", {}, None),
        ("deberta", "p2c|c2p", dict(talking_head=True, max_relative_positions=8), None),
        ("deberta-v2", None, {}, None),
        ("deberta-v2", [], {}, None),
        ("deberta-v2", "c2p", {}, None),
        ("deberta-v2", "p2c", dict(share_att_key=True), None),
        ("deberta-v2", "c2p|p2c", {}, None),
        ("deberta-v2", "p2c|c2p", dict(BUCKETED, conv_kernel_size=3), None),
        *[
            ("deberta-v2", "p2c|c2p", BUCKETED, dtype)
            for dtype in (None, torch.float32, torch.float16, torch.bfloat16)
        ],
    ],
    ids=str,
)
@torch.inference_mode()
def test_deberta_packed_encoder_matches_hf(
    tmp_path, dist_init, request, model_type, modes, overrides, cuda_dtype
):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from tests.models.test_utils import raise_if_cuda_sync
    from vllm.config import DeviceConfig, ModelConfig, VllmConfig
    from vllm.model_executor.model_loader.utils import (
        initialize_model,
        process_weights_after_loading,
    )
    from vllm.model_executor.models.deberta import VLLM_DEBERTA_ATTN_IMPL

    device, dtype = ("cuda", cuda_dtype) if cuda_dtype else ("cpu", torch.float32)
    if cuda_dtype and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("bfloat16 requires Ampere or newer")
    torch.manual_seed(42)
    config = AutoConfig.for_model(
        model_type,
        vocab_size=64,
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        intermediate_size=64,
        max_position_embeddings=32,
        position_biased_input=model_type == "deberta",
        relative_attention=modes is not None,
        pos_att_type=modes,
        **overrides,
    )
    reference = AutoModel.from_config(config).eval().to(device=device, dtype=dtype)
    if overrides.get("talking_head"):
        # A trained v1 checkpoint need not keep the zero-initialized Q/V biases.
        for layer in reference.encoder.layer:
            layer.attention.self.q_bias.normal_(std=0.2)
            layer.attention.self.v_bias.normal_(std=0.2)
    config.save_pretrained(tmp_path)
    model_config = ModelConfig(str(tmp_path), runner="pooling", dtype=dtype)
    assert model_config.architecture == "TransformersPaddedEmbeddingModel"
    vllm_config = VllmConfig(
        model_config=model_config, device_config=DeviceConfig(device)
    )
    lengths = [32, 3, 3, 1]
    budget = sum(lengths)  # Fits the real tokens, not a padded 4 x 32 batch.
    vllm_config.scheduler_config.max_num_batched_tokens = budget
    model = initialize_model(vllm_config).to(device=device, dtype=dtype).eval()
    model.load_weights(reference.state_dict().items())
    process_weights_after_loading(model, model_config, torch.device(device))

    def check_packed_embeddings(_module, _args, output):
        assert output.shape == (1, budget, config.hidden_size)

    model.model.embeddings.register_forward_hook(check_packed_embeddings)
    backend = ALL_ATTENTION_FUNCTIONS[VLLM_DEBERTA_ATTN_IMPL]
    qkv_shapes = []

    def trace_attention(module, query, key, value, *args, **kwargs):
        qkv_shapes.append((query.shape, key.shape, value.shape))
        return backend(module, query, key, value, *args, **kwargs)

    request.addfinalizer(
        lambda: ALL_ATTENTION_FUNCTIONS.register(VLLM_DEBERTA_ATTN_IMPL, backend)
    )
    ALL_ATTENTION_FUNCTIONS.register(VLLM_DEBERTA_ATTN_IMPL, trace_attention)
    heads = config.num_attention_heads
    packed_shape = (1, heads, budget, config.hidden_size // heads)
    ids = torch.randint(1, config.vocab_size, (budget + 2,), device=device)
    positions = torch.cat([torch.arange(n, device=device) for n in [*lengths, 2]])
    embeds = reference.get_input_embeddings()(ids)
    embeds[0, 0] = -1  # Distinguish supplied embeddings from an ID lookup.
    for name, data in (("input_ids", ids), ("inputs_embeds", embeds)):
        expected = torch.cat(
            [
                reference(**{name: row[None]}).last_hidden_state[0]
                for row in data[:budget].split(lengths)
            ]
        )
        qkv_shapes.clear()
        with raise_if_cuda_sync() if cuda_dtype else nullcontext():
            hidden = model(
                ids if name == "input_ids" else None,
                positions,
                inputs_embeds=embeds if name == "inputs_embeds" else None,
                sequence_lengths_cpu=torch.tensor(lengths),
            )
        assert qkv_shapes == [(packed_shape,) * 3] * config.num_hidden_layers
        atol = 1e-5 if not cuda_dtype else 3e-2 if dtype == torch.bfloat16 else 3e-3
        torch.testing.assert_close(hidden[:budget], expected, atol=atol, rtol=atol)
        assert torch.count_nonzero(hidden[budget:]) == 0
        if device == "cpu" and name == "input_ids":
            # CPU runners can infer boundaries from positions alone.
            torch.testing.assert_close(
                model(ids[:budget], positions[:budget]), expected
            )


@pytest.mark.core_model
@torch.inference_mode()
def test_deberta_embed_defaults_to_normalized_cls(hf_runner, vllm_runner):
    checkpoint = "microsoft/deberta-v3-xsmall"
    prompts = ["Barack Obama was born in Hawaii.", "Hello!"]
    with hf_runner(checkpoint, dtype="float32", auto_cls=AutoModel) as hf:
        inputs = hf.tokenizer(prompts, padding=True, return_tensors="pt")
        cls = hf.model(**hf.wrap_device(inputs)).last_hidden_state[:, 0].cpu()
        expected = torch.nn.functional.normalize(cls)
    with vllm_runner(checkpoint, dtype="float32", max_model_len=32) as runner:
        actual = runner.embed(prompts)
    torch.testing.assert_close(torch.tensor(actual), expected, atol=1e-4, rtol=1e-4)


@pytest.mark.cpu_test
@pytest.mark.core_model
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kernel_size", [3, 4])
@pytest.mark.parametrize("num_padding_tokens", [0, 3])
def test_lfm2_bidirectional_conv_respects_sequence_boundaries(
    dtype, kernel_size, num_padding_tokens
):
    """Packed short sequences must match independent noncausal convolutions."""
    from vllm.model_executor.models.lfm2 import _bidirectional_conv1d

    generator = torch.Generator().manual_seed(0)
    lengths = [1, 1, 7, 2]
    inputs = [torch.randn(n, 8, generator=generator).to(dtype) for n in lengths]
    weight = torch.randn(8, 1, kernel_size, generator=generator).to(dtype)
    bias = torch.randn(8, generator=generator).to(dtype)
    expected = []
    for x in inputs:
        y = torch.nn.functional.conv1d(
            x.T[None].float(),
            weight.float(),
            bias.float(),
            padding=kernel_size // 2,
            groups=8,
        )
        expected.append(y[0, :, : len(x)].T.to(dtype))

    packed = torch.cat(inputs)
    positions = torch.cat([torch.arange(n) for n in lengths])
    is_padding = None
    if num_padding_tokens:
        # Graph padding may retain positions and values from an earlier batch.
        packed = torch.cat([packed, torch.full((num_padding_tokens, 8), float("nan"))])
        positions = torch.cat([positions, torch.arange(2, 2 + num_padding_tokens)])
        is_padding = torch.arange(len(packed)) >= sum(lengths)
    actual = _bidirectional_conv1d(
        packed.to(dtype),
        weight,
        bias,
        positions,
        is_padding,
    )
    torch.testing.assert_close(actual[: sum(lengths)], torch.cat(expected))


@pytest.mark.core_model
@pytest.mark.parametrize("enforce_eager", [True, False])
def test_lfm2_bidirectional_embeddings_are_batch_independent(
    vllm_runner, enforce_eager
):
    """Neighboring requests must not change the embedding through ShortConv."""
    prompts = [
        "query: capital of France?",
        "document: Paris is the capital of France. " * 20,
        "document: Tokyo.",
    ]
    with vllm_runner(
        "LiquidAI/LFM2.5-Embedding-350M",
        runner="pooling",
        max_model_len=512,
        enforce_eager=enforce_eager,
        gpu_memory_utilization=0.4,
        default_torch_num_threads=1,
        compilation_config={"cudagraph_capture_sizes": [32, 256]},
    ) as model:
        config = model.llm.llm_engine.model_config
        assert config.architectures == ["Lfm2BidirectionalModel"]
        assert config.attn_type == "encoder_only"
        single = [model.embed([prompt])[0] for prompt in prompts]
        batched = model.embed(prompts)
        reversed_batch = model.embed(prompts[::-1])[::-1]

    assert torch.tensor(batched).shape == (3, 1024)
    assert torch.isfinite(torch.tensor(batched)).all()
    for outputs in (batched, reversed_batch):
        check_embeddings_close(
            embeddings_0_lst=single,
            embeddings_1_lst=outputs,
            name_0="single",
            name_1="batched",
            tol=1e-3,
        )


@pytest.mark.parametrize(
    "model",
    [
        # Be careful of the order of models, decoder-only models should be
        # placed before encoder-only models, otherwise `Qwen2.5-0.5B-Instruct`
        # case won't pass because gte-Qwen2-1.5B-instruct will cache custom
        # model code with bidirectional attention.
        # [Decoder-only]
        pytest.param(
            "BAAI/bge-multilingual-gemma2",
            marks=[pytest.mark.core_model, pytest.mark.slow_test],
        ),
        pytest.param(
            "vllm/e5-mistral-7b-instruct",
            marks=[pytest.mark.core_model, pytest.mark.cpu_model],
        ),
        pytest.param(
            "vllm/Qwen2-7B-Instruct-embed-base", marks=[pytest.mark.cpu_model]
        ),
        # [Encoder-only]
        pytest.param(
            "BAAI/bge-base-en-v1.5",
            marks=[
                pytest.mark.core_model,
                pytest.mark.cpu_model,
                pytest.mark.slow_test,
            ],
        ),
        pytest.param("sentence-transformers/all-MiniLM-L12-v2"),
        pytest.param("vllm/multilingual-e5-small"),
        # [Cross-Encoder]
        pytest.param(
            "sentence-transformers/stsb-roberta-base-v2",
            marks=[pytest.mark.core_model, pytest.mark.cpu_model],
        ),
    ],
)
def test_models(
    hf_runner,
    vllm_runner,
    example_prompts,
    model,
) -> None:
    vllm_extra_kwargs = {}
    if model == "vllm/Qwen2-7B-Instruct-embed-base":
        vllm_extra_kwargs["pooler_config"] = PoolerConfig(
            seq_pooling_type="MEAN", use_activation=False
        )

    max_model_len: int | None = 512
    if model in [
        "sentence-transformers/all-MiniLM-L12-v2",
        "sentence-transformers/stsb-roberta-base-v2",
    ]:
        max_model_len = None

    # The example_prompts has ending "\n", for example:
    # "Write a short story about a robot that dreams for the first time.\n"
    # sentence_transformers will strip the input texts, see:
    # https://github.com/UKPLab/sentence-transformers/blob/v3.1.1/sentence_transformers/models/Transformer.py#L159
    # This makes the input_ids different between hf_model and vllm_model.
    # So we need to strip the input texts to avoid test failing.
    example_prompts = [str(s).strip() for s in example_prompts]

    with hf_runner(model, is_sentence_transformer=True) as hf_model:
        if model == "vllm/Qwen2-7B-Instruct-embed-base":
            # This checkpoint has no sentence-transformers config. Since
            # sentence-transformers 5.6, a causal LM then gets its chat
            # template applied and last-token pooling. Keep the plain text and
            # the MEAN pooling that vLLM uses above.
            from sentence_transformers.models import Pooling

            st_model = hf_model.model
            getattr(st_model[0], "modality_config", {}).pop("message", None)
            st_model[1] = Pooling(
                st_model.get_sentence_embedding_dimension(), pooling_mode="mean"
            )
            del st_model
        hf_outputs = hf_model.encode(example_prompts)

    with vllm_runner(
        model, runner="pooling", max_model_len=max_model_len, **vllm_extra_kwargs
    ) as vllm_model:
        vllm_outputs = vllm_model.embed(example_prompts)

    check_embeddings_close(
        embeddings_0_lst=hf_outputs,
        embeddings_1_lst=vllm_outputs,
        name_0="hf",
        name_1="vllm",
        tol=1e-2,
    )


@pytest.mark.parametrize(
    "model",
    [
        "BAAI/bge-base-en-v1.5",
        "vllm/multilingual-e5-small",
        pytest.param("microsoft/deberta-v3-xsmall", marks=pytest.mark.core_model),
    ],
)
@torch.inference_mode()
def test_encoder_only_model_runner_v2_attention(
    hf_runner,
    vllm_runner,
    model: str,
) -> None:
    prompts = [
        "short input",
        "a longer input that exercises mixed sequence lengths",
    ]

    with hf_runner(model, dtype="float", auto_cls=AutoModel) as hf_model:
        hf_outputs = []
        for prompt in prompts:
            inputs = hf_model.tokenizer(prompt, return_tensors="pt")
            output = hf_model.model(**hf_model.wrap_device(inputs))
            embedding = torch.nn.functional.normalize(
                output.last_hidden_state[0, -1].float(), dim=0
            )
            hf_outputs.append(embedding.cpu().tolist())

    with vllm_runner(
        model,
        runner="pooling",
        dtype="float",
        max_model_len=64,
        max_num_seqs=2,
        gpu_memory_utilization=0.25,
        pooler_config=PoolerConfig(
            task="embed", seq_pooling_type="LAST", use_activation=True
        ),
    ) as vllm_model:
        vllm_outputs = vllm_model.embed(prompts)

    check_embeddings_close(
        embeddings_0_lst=hf_outputs,
        embeddings_1_lst=vllm_outputs,
        name_0="hf",
        name_1="vllm",
        tol=1e-2,
    )


@pytest.mark.core_model
def test_encoder_model_runner_v2(hf_runner, vllm_runner) -> None:
    model = "sentence-transformers/all-MiniLM-L6-v2"
    prompt_batches = [
        ["short input"],
        [
            "short input",
            "a longer input that exercises mixed sequence lengths",
        ],
    ]

    with hf_runner(model, is_sentence_transformer=True) as hf_model:
        hf_outputs = [hf_model.encode(prompts) for prompts in prompt_batches]

    with vllm_runner(
        model,
        runner="pooling",
        max_model_len=64,
    ) as vllm_model:
        vllm_outputs = [vllm_model.embed(prompts) for prompts in prompt_batches]

    for hf_batch, vllm_batch in zip(hf_outputs, vllm_outputs):
        check_embeddings_close(
            embeddings_0_lst=hf_batch,
            embeddings_1_lst=vllm_batch,
            name_0="hf",
            name_1="vllm",
            tol=1e-2,
        )


@pytest.mark.core_model
def test_matryoshka_dimensions_model_runner_v2(hf_runner, vllm_runner) -> None:
    model = "Snowflake/snowflake-arctic-embed-m-v1.5"
    prompts = ["short input", "a longer input for a different output width"]
    dimensions = [None, 256]

    with hf_runner(model, is_sentence_transformer=True) as hf_model:
        hf_outputs = hf_model.encode(prompts)

    with vllm_runner(
        model,
        runner="pooling",
        max_model_len=64,
        gpu_memory_utilization=0.25,
    ) as vllm_model:
        vllm_outputs = vllm_model.embed(
            prompts,
            pooling_params=[PoolingParams(dimensions=d) for d in dimensions],
        )

    expected_outputs = []
    for output, dimension in zip(hf_outputs, dimensions):
        output = torch.as_tensor(output)
        if dimension is not None:
            output = torch.nn.functional.normalize(output[:dimension], dim=0)
        expected_outputs.append(output.tolist())

    assert [len(output) for output in vllm_outputs] == [768, 256]
    check_embeddings_close(
        embeddings_0_lst=expected_outputs,
        embeddings_1_lst=vllm_outputs,
        name_0="hf",
        name_1="vllm",
        tol=1e-2,
    )
