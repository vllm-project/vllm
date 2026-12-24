# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 checkpoints keep physical weights but execute an expanded schedule."""

import json

import pytest
import torch

from vllm.config import CompilationMode, ModelConfig, ParallelConfig, SpeculativeConfig
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.glm_loop import (
    GlmLoopConfig,
    GlmLoopTextConfig,
    GlmLoopVisionConfig,
)


@pytest.fixture
def loop_config():
    return GlmLoopTextConfig(
        num_hidden_layers=10,
        layer_types=["indexed_attention"] * 10,
        mlp_layer_types=["dense"] * 2 + ["sparse"] * 8,
        indexer_types=["full"] * 3 + ["shared"] * 3 + ["full"] + ["shared"] * 3,
        loop_prelude_layers=2,
        loop_layers=4,
        loop_cycles=2,
        loop_coda_layers=4,
        loop_swa_window=128,
    )


@pytest.mark.parametrize("multimodal", [False, True])
def test_loop_config_loads_without_transformers_patch(
    tmp_path, loop_config, multimodal
):
    """Load GLM-5.4 RoPE and nested vision configs through the normal HF parser."""
    from vllm.transformers_utils.config import HFConfigParser

    if multimodal:
        config = GlmLoopConfig(
            text_config=loop_config,
            vision_config=GlmLoopVisionConfig(swiglu_limit=10.0),
            architectures=["GlmLoopForConditionalGeneration"],
        )
    else:
        config = loop_config
        config.architectures = ["GlmLoopForCausalLM"]
    config.save_pretrained(tmp_path)
    config_path = tmp_path / "config.json"
    checkpoint_config = json.loads(config_path.read_text())
    checkpoint_text = checkpoint_config.get("text_config", checkpoint_config)
    for key in (
        "rope_interleave",
        "indexer_rope_interleave",
        "position_embedding_type",
    ):
        checkpoint_text.pop(key)
    config_path.write_text(json.dumps(checkpoint_config))
    _, loaded = HFConfigParser().parse(tmp_path, trust_remote_code=False)
    text_config = loaded.get_text_config()
    assert isinstance(text_config, GlmLoopTextConfig)
    assert text_config.num_hidden_layers == 10
    assert text_config.qk_rope_head_dim == 64
    assert text_config.rope_parameters["mrope_section"] == [8, 12, 12]
    assert text_config.indexer_types == loop_config.indexer_types
    assert text_config.rope_interleave is True
    assert text_config.indexer_rope_interleave is True
    assert text_config.position_embedding_type == "mrope-interleave"
    if multimodal:
        assert isinstance(loaded.vision_config, GlmLoopVisionConfig)
        assert "swiglu_limit" not in loaded.vision_config.to_dict()


def test_nested_loop_config_expands_before_quantization(tmp_path, loop_config):
    config = GlmLoopConfig(
        text_config=loop_config.to_dict(),
        architectures=["GlmLoopForConditionalGeneration"],
        quantization_config={
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": [
                "model.layers.2.mlp.gate",
                "model.layers.6.mlp.gate",
                "model.visual",
            ],
        },
    )
    config.save_pretrained(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=128,
    )
    assert model_config.architecture == "GlmLoopForConditionalGeneration"
    assert model_config.get_total_num_hidden_layers() == 14
    assert model_config.hf_text_config.index_topk_pattern == "FFFSSSSSSSFSSS"
    assert model_config.hf_text_config.first_k_dense_replace == 2
    assert "swiglu_limit" not in model_config.hf_text_config.to_dict()
    assert "swiglu_limit" not in model_config.hf_config.vision_config.to_dict()
    assert not model_config.is_hybrid
    assert model_config.hf_config.quantization_config["modules_to_not_convert"] == [
        "model.layers.2.mlp.gate",
        "model.layers.6.mlp.gate",
        "model.layers.10.mlp.gate",
        "model.visual",
    ]


def test_loop_window_uses_sequence_offsets_for_mixed_prefill_decode():
    from vllm.models.glm_loop.nvidia.attention import GlmLoopLaterCycleAttention
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadata

    metadata = FlashMLASparseMetadata(
        num_reqs=3,
        max_query_len=3,
        max_seq_len=20,
        num_actual_tokens=6,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=2,
        query_start_loc=torch.tensor([0, 1, 4, 6]),
        slot_mapping=torch.arange(6),
        block_table=torch.zeros((3, 1), dtype=torch.int32),
        req_id_per_token=torch.tensor([0, 1, 1, 1, 2, 2]),
        seq_lens=torch.tensor([20, 7, 2]),
    )
    # Image coordinates may repeat; causality still follows the token sequence.
    positions = GlmLoopLaterCycleAttention._sequence_positions(metadata)
    assert positions.tolist() == [19, 4, 5, 6, 0, 1]


@pytest.mark.parametrize(
    "block_size, loader, scale_suffix, scale_dtype",
    [
        ([1, 32], "fp8", "weight_scale_inv", torch.float8_e8m0fnu),
        (None, "modelopt_mxfp8", "weight_scale", torch.uint8),
        ([128, 128], "fp8", "weight_scale_inv", torch.float32),
        ([64, 64], "fp8", None, None),
    ],
    ids=["deepgemm", "modelopt", "block-fp8", "unsupported-block"],
)
def test_loop_mxfp8_checkpoint_scales(
    loop_config, block_size, loader, scale_suffix, scale_dtype
):
    """Target and drafter must read the same scales in their backend's format:
    UE8M0 bytes for MXFP8, FP32 scales untouched for 128x128 block FP8."""
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.models.glm_loop.common.mxfp8 import remap_mxfp8_scales, use_mxfp8_weights
    from vllm.transformers_utils.model_arch_config_convertor import (
        MODEL_ARCH_CONFIG_CONVERTORS,
    )

    metadata = {"quant_method": "mxfp8"}
    if block_size is not None:
        metadata.update(weight_block_size=block_size, activation_scheme="dynamic")
    target = GlmLoopConfig(
        text_config=loop_config,
        architectures=["GlmLoopForConditionalGeneration"],
        quantization_config=metadata,
    )
    scales = torch.tensor([0, 126, 127, 254], dtype=torch.uint8)
    if scale_dtype == torch.float32:
        scales = scales.float()
    prefix = "self_attn.q_b_proj."
    for hf in (target, SpeculativeConfig.hf_config_override(target)):
        converter = MODEL_ARCH_CONFIG_CONVERTORS[hf.model_type](
            hf, hf.get_text_config()
        )
        cfg = converter.get_quantization_config()
        quant = get_quantization_config(cfg["quant_method"]).from_config(cfg)
        assert quant.get_name() == loader
        if scale_suffix is None:
            with pytest.raises(ValueError, match="1x32"):
                use_mxfp8_weights(quant)
            continue
        use_mxfp8_weights(quant)
        ((name, loaded),) = remap_mxfp8_scales(
            [(prefix + "weight_scale_inv", scales)], quant
        )
        assert name == prefix + scale_suffix
        assert loaded.dtype == scale_dtype
        assert getattr(quant, "is_scale_e8m0", False) == (block_size == [1, 32])
        if scale_dtype != torch.float32:
            loaded = loaded.view(torch.uint8)
        assert torch.equal(loaded, scales)


def test_loop_mtp_uses_physical_layers_without_expanding_draft(tmp_path, loop_config):
    """A nested GLM-5.4 checkpoint must load its MTP after the physical coda."""
    loop_config.num_nextn_predict_layers = 1
    config = GlmLoopConfig(
        text_config=loop_config,
        architectures=["GlmLoopForConditionalGeneration"],
        quantization_config={
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
    )
    config.save_pretrained(tmp_path)
    target = ModelConfig(
        model=str(tmp_path), skip_tokenizer_init=True, max_model_len=128
    )
    speculative = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=2,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
    )
    draft = speculative.draft_model_config
    assert draft.architecture == "GlmLoopMTPModel"
    assert draft.hf_config.num_hidden_layers == 10
    assert draft.get_total_num_hidden_layers() == 1
    assert draft.hf_config.num_nextn_predict_layers == 1
    assert draft.hf_config.qk_rope_head_dim == 64
    assert "swiglu_limit" not in draft.hf_config.to_dict()
    assert draft.quantization == "fp8"
    assert draft.is_deepseek_mla
    assert target.hf_text_config.num_hidden_layers == 14


def _write_loop_mtp_checkpoint(
    directory, *, with_vision=False, layout=(0, 1, 1), indexer_types=None, mxfp8=False
):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import DeepseekV3Model, TokenizersBackend

    vision_tokens = (
        "<|image|>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|video|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
    )
    config = GlmLoopTextConfig(
        architectures=["GlmLoopForCausalLM"],
        hidden_size=128,
        intermediate_size=128,
        moe_intermediate_size=128,
        vocab_size=128,
        num_hidden_layers=sum(layout),
        num_attention_heads=8,
        num_key_value_heads=8,
        q_lora_rank=512 if mxfp8 else 128,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1000000,
            "mrope_section": [8, 12, 12],
        },
        v_head_dim=256,
        n_routed_experts=256,
        n_shared_experts=1,
        num_experts_per_tok=8,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        first_k_dense_replace=0,
        num_nextn_predict_layers=1,
        loop_prelude_layers=layout[0],
        loop_layers=layout[1],
        loop_coda_layers=layout[2],
        indexer_types=indexer_types,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = DeepseekV3Model(config)
        state = model.state_dict()
        for layer in range(config.num_hidden_layers):
            if config.indexer_types[layer] != "full":
                continue
            prefix = f"layers.{layer}.self_attn.indexer."
            for name, shape in (
                (
                    "wq_b.weight",
                    (config.index_n_heads * config.index_head_dim, config.q_lora_rank),
                ),
                ("wk.weight", (config.index_head_dim, config.hidden_size)),
                ("weights_proj.weight", (config.index_n_heads, config.hidden_size)),
            ):
                state[prefix + name] = torch.randn(shape) * config.initializer_range
            state[prefix + "k_norm.weight"] = torch.ones(config.index_head_dim)
            state[prefix + "k_norm.bias"] = torch.zeros(config.index_head_dim)
        weights = {}
        last, mtp = config.num_hidden_layers - 1, config.num_hidden_layers
        for name, tensor in state.items():
            weights[f"model.{name}"] = tensor
            if name.startswith(f"layers.{last}."):
                weights[name.replace(f"layers.{last}.", f"model.layers.{mtp}.", 1)] = (
                    tensor
                )
        weights["lm_head.weight"] = torch.randn(128, 128) * 0.02
        weights[f"model.layers.{mtp}.eh_proj.weight"] = torch.randn(128, 256) * 0.02
        for name in ("enorm", "hnorm", "shared_head.norm"):
            weights[f"model.layers.{mtp}.{name}.weight"] = torch.ones(128)
        for cycle in range(2):
            weights[f"loop_region_gate_1_{cycle}.weight"] = torch.zeros(1, 128)
            weights[f"loop_region_gate_1_{cycle}.bias"] = torch.zeros(1)
        for name in list(weights):
            if name.endswith(".mlp.experts.gate_up_proj"):
                tensor = weights.pop(name)
                prefix = name.removesuffix("gate_up_proj")
                for expert, projections in enumerate(tensor):
                    gate, up = projections.chunk(2, dim=0)
                    weights[f"{prefix}{expert}.gate_proj.weight"] = gate
                    weights[f"{prefix}{expert}.up_proj.weight"] = up
            elif name.endswith(".mlp.experts.down_proj"):
                tensor = weights.pop(name)
                prefix = name.removesuffix("down_proj")
                for expert, projection in enumerate(tensor):
                    weights[f"{prefix}{expert}.down_proj.weight"] = projection
        if with_vision:
            from transformers import Glm5NextVisionConfig, Glm5NextVisionModel

            vision = GlmLoopVisionConfig(
                depth=1,
                hidden_size=128,
                intermediate_size=128,
                projection_intermediate_size=128,
                out_hidden_size=128,
                num_heads=2,
                image_size=28,
            )
            config = GlmLoopConfig(
                text_config=config,
                vision_config=vision,
                architectures=["GlmLoopForConditionalGeneration"],
                image_token_id=120,
                image_start_token_id=121,
                image_end_token_id=122,
                video_token_id=123,
                video_start_token_id=124,
                video_end_token_id=125,
            )
            reference_vision = Glm5NextVisionConfig(**vision.to_dict())
            for name, tensor in (
                Glm5NextVisionModel(reference_vision).state_dict().items()
            ):
                weights[f"model.visual.{name}"] = tensor
        weights = {
            name: tensor.to(torch.bfloat16).clone().contiguous()
            for name, tensor in weights.items()
        }
        if mxfp8:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                _mxfp8_e4m3_quantize_torch,
            )

            # Store both q_c consumers and indexer WK in MXFP8, including MTP.
            config.dtype = torch.bfloat16
            config.quantization_config = {
                "quant_method": "mxfp8",
                "modules_to_not_convert": [
                    ".mlp",
                    ".self_attn.fused_qkv_a_proj",
                    ".self_attn.kv_b_proj",
                    ".self_attn.o_proj",
                    ".indexer.weights_proj",
                ],
            }
            for name, w in list(weights.items()):
                if name.endswith(
                    (".q_b_proj.weight", ".indexer.wq_b.weight", ".indexer.wk.weight")
                ):
                    weights[name], weights[name + "_scale_inv"] = (
                        _mxfp8_e4m3_quantize_torch(w)
                    )
        save_file(weights, directory / "model.safetensors")
    config.save_pretrained(directory)
    tokenizer = Tokenizer(
        WordLevel(
            {
                "<pad>": 0,
                "<bos>": 1,
                "<eos>": 2,
                "<unk>": 3,
                **{f"word{i}": i for i in range(4, 120 if with_vision else 128)},
                **(dict(zip(vision_tokens, range(120, 126))) if with_vision else {}),
            },
            unk_token="<unk>",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    backend = TokenizersBackend(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    backend.save_pretrained(directory)
    if with_vision:
        from transformers import (
            Glm5NextImageProcessor,
            Glm5NextProcessor,
            Glm5NextVideoProcessor,
        )

        backend.add_special_tokens({"additional_special_tokens": list(vision_tokens)})
        Glm5NextProcessor(
            image_processor=Glm5NextImageProcessor(
                min_image_tokens=1, max_image_tokens=1
            ),
            video_processor=Glm5NextVideoProcessor(),
            tokenizer=backend,
        ).save_pretrained(directory)


def _vision_swiglu_errors(model):
    for layer in model.language_model.model.layers:
        attn = layer.self_attn
        assert not attn.rotary_emb.is_neox_style
        assert not attn.indexer_rope_emb.is_neox_style
        assert attn._index_rope_interleave
    errors = []
    for mlp in (model.visual.blocks[0].mlp, model.visual.merger):
        width = mlp.gate_up_proj.output_size // 2
        device = mlp.gate_up_proj.weight.device
        projections = torch.cat(
            (torch.full((2, width), 24.0), torch.full((2, width), -24.0)), dim=-1
        ).to(device)
        gate, up = projections.chunk(2, dim=-1)
        expected = torch.nn.functional.silu(gate) * up
        errors.append((mlp.act_fn(projections) - expected).abs().max().item())
    assert all(
        getattr(module, "swiglu_limit", None) is None for module in model.modules()
    )
    return errors


@pytest.mark.parametrize("enforce_eager", [True, False])
def test_loop_llm_vision_preserves_unclipped_swiglu(
    tmp_path, vllm_runner, enable_pickle, monkeypatch, enforce_eager
):
    """Loading a GLM-5.4 multimodal checkpoint must not enable vision clamping."""
    from vllm import SamplingParams

    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    _write_loop_mtp_checkpoint(tmp_path, with_vision=True)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    for key in (
        "rope_interleave",
        "indexer_rope_interleave",
        "position_embedding_type",
    ):
        config["text_config"].pop(key)
    config_path.write_text(json.dumps(config))
    with vllm_runner(
        str(tmp_path),
        block_size=None,
        max_model_len=256,
        max_num_batched_tokens=256,
        gpu_memory_utilization=0.025,
        enforce_eager=enforce_eager,
        compilation_config={"cudagraph_capture_sizes": [1]},
        moe_backend="triton",
        limit_mm_per_prompt={"image": 1, "video": 0},
    ) as runner:
        assert runner.llm.llm_engine.vllm_config.compilation_config.mode == (
            CompilationMode.NONE
        )
        assert runner.apply_model(_vision_swiglu_errors) == [[0.0, 0.0]]
        output = runner.llm.generate(
            {"prompt_token_ids": [4]},
            SamplingParams(temperature=0, max_tokens=1),
        )
        assert len(output[0].outputs[0].token_ids) == 1


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GLM Loop attention requires CUDA"
)
@pytest.mark.parametrize("mxfp8", [False, True], ids=["bf16", "mxfp8"])
def test_loop_mtp_loads_weights_and_preserves_target_predictions(
    tmp_path, vllm_runner, monkeypatch, mxfp8
):
    """MTP must draft from real weights without changing target predictions."""
    from tests.models.utils import check_logprobs_close
    from tests.v1.e2e.spec_decode.utils import get_spec_decode_metric_value

    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    _write_loop_mtp_checkpoint(tmp_path, mxfp8=mxfp8)
    options = dict(
        block_size=None,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=64,
        gpu_memory_utilization=0.025,
        enforce_eager=False,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 3, 6],
        },
        moe_backend="triton",
        disable_log_stats=False,
    )
    with vllm_runner(str(tmp_path), **options) as runner:
        assert runner.llm.llm_engine.vllm_config.compilation_config.mode == (
            CompilationMode.NONE
        )
        reference = runner.generate_greedy_logprobs(["word4 word5"], 16, 5)
        reference_prefill = runner.generate_greedy_logprobs(
            [" ".join(["word6"] * 129)], 1, 5
        )
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    with vllm_runner(
        str(tmp_path),
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        **options,
    ) as runner:
        assert runner.llm.llm_engine.vllm_config.compilation_config.mode == (
            CompilationMode.NONE
        )
        speculative = runner.generate_greedy_logprobs(["word4 word5"], 16, 5)
        speculative_prefill = runner.generate_greedy_logprobs(
            [" ".join(["word6"] * 129)], 1, 5
        )
        assert (
            get_spec_decode_metric_value(
                runner.llm.get_metrics(), "vllm:spec_decode_num_draft_tokens"
            )
            > 0
        )
    check_logprobs_close(
        outputs_0_lst=reference,
        outputs_1_lst=speculative,
        name_0="Loop",
        name_1="Loop + MTP",
    )
    reference_probs = reference_prefill[0][2][0]
    speculative_probs = speculative_prefill[0][2][0]
    assert reference_probs.keys() == speculative_probs.keys()
    torch.testing.assert_close(
        torch.tensor([reference_probs[token].logprob for token in reference_probs]),
        torch.tensor([speculative_probs[token].logprob for token in reference_probs]),
        rtol=0,
        atol=0,
    )


def test_loop_pipeline_cuts_carry_cycle0_state_across_cycles():
    """Stage cuts sit on region boundaries; only a cut between cycle 0 and
    cycle 1 carries the cycle-0 KV and Top-K the later cycle reads."""
    from types import SimpleNamespace

    from vllm.models.glm_loop.common.layout import resolve_glm_loop_layout
    from vllm.models.glm_loop.nvidia.pipeline import plan_pipeline_cuts

    config = SimpleNamespace(
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        index_topk=2048,
        loop_swa_window=128,
    )
    layout = resolve_glm_loop_layout(config)
    physical = "".join("F" if i < 3 or (i - 2) % 4 == 0 else "S" for i in range(78))
    pattern = physical[:54] + "S" * 28 + physical[54:]

    def plan(*sizes):
        bounds = [sum(sizes[:i]) for i in range(len(sizes) + 1)]
        return plan_pipeline_cuts(layout, pattern, list(zip(bounds, bounds[1:])))

    cycle0 = tuple(range(26, 54))
    anchors = (26, 30, 34, 38, 42, 46, 50)
    (cut,) = plan(54, 52)
    assert (cut.kv_slots, cut.topk_anchors) == (cycle0, anchors)
    prelude, cycles, coda = plan(26, 28, 28, 24)
    assert prelude.kv_slots == coda.kv_slots == ()
    assert (cycles.kv_slots, cycles.topk_anchors) == (cycle0, anchors)
    with pytest.raises(ValueError, match="region boundary"):
        plan(53, 53)
    cycles, coda = plan(54, 28, 24)
    assert (cycles.kv_slots, coda.kv_slots) == (cycle0, ())


def test_loop_moes_before_aux_taps_finalize_their_outputs():
    """A MoE that feeds an aux hidden state tap (not a region boundary) gets no
    next norm, so it does not leave its output open for a fused boundary that
    `_stream` cannot read; the others keep theirs, and clearing the taps
    restores them. The taps are the GLM-5.4 DFlash2 draft's: 82 is the coda's
    region boundary and 106 the final norm's input."""
    from types import SimpleNamespace

    from vllm.models.glm_loop.common.layout import resolve_glm_loop_layout
    from vllm.models.glm_loop.nvidia.model import GlmLoopModel

    layout = resolve_glm_loop_layout(
        SimpleNamespace(
            loop_prelude_layers=26,
            loop_layers=28,
            loop_cycles=2,
            loop_coda_layers=24,
            index_topk=2048,
            loop_swa_window=128,
        )
    )
    slots = layout.effective_layers
    assert layout.region_boundaries == (26, 54, 82) and slots == 106
    layers = [
        SimpleNamespace(input_layernorm=f"norm{i}", mlp_output_reduced=False)
        for i in range(slots)
    ]
    model = SimpleNamespace(
        loop_layout=layout,
        start_layer=0,
        end_layer=slots,
        layers=layers,
        pp_last=True,
        norm="final",
    )

    def bind(aux):
        model.aux_hidden_state_layers = aux
        GlmLoopModel._bind_next_norms(model)
        return {
            slot: getattr(layers[slot], "_glm_loop_next_norm", None)
            or getattr(layers[slot], "_glm_loop_region_norm", None)
            for slot in range(slots)
        }

    stock = bind(())
    assert all(stock[slot] is not None for slot in range(slots))
    assert stock[81] == "norm82" and stock[105] == "final"

    tapped = bind((82, 88, 94, 100, 106))
    assert [slot for slot in range(slots) if tapped[slot] is None] == [87, 93, 99, 105]
    assert tapped[81] == "norm82"
    assert all(tapped[s] == stock[s] for s in range(slots) if tapped[s] is not None)

    assert bind(()) == stock


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4, reason="PP2 and PP4 need 4 GPUs"
)
@pytest.mark.parametrize("breakable", [False, True])
def test_loop_pipeline_parallel_matches_single_stage(
    tmp_path, vllm_runner, monkeypatch, breakable
):
    """PP2, PP4 and PP2 + MTP must predict like one stage, including a
    prefix-cache hit: the later cycle reads cycle-0 KV and Top-K relayed from
    an earlier stage."""
    from tests.models.utils import check_logprobs_close
    from tests.v1.e2e.spec_decode.utils import get_spec_decode_metric_value

    # Breakable graphs also capture prefill (PIECEWISE) on every stage.
    if breakable:
        monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
    else:
        monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    # Prelude 1, loop 2 x (F, S), coda 1: slots 0 | 1-2 | 3-4 | 5.
    _write_loop_mtp_checkpoint(
        tmp_path, layout=(1, 2, 1), indexer_types=["full", "full", "shared", "full"]
    )
    prompts = [" ".join(["word7"] * 70) + " word4 word5", " ".join(["word7"] * 70)]
    options = dict(
        block_size=None,
        max_model_len=256,
        max_num_batched_tokens=256,
        gpu_memory_utilization=0.025,
        enforce_eager=False,
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE" if breakable else "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 64],
        },
        moe_backend="triton",
        enable_prefix_caching=True,
        # The fp8 cache takes the packed bf16 prefill of later-cycle slots.
        kv_cache_dtype="fp8_ds_mla" if breakable else "auto",
    )
    outputs: dict[int | str, list] = {}
    for pp, partition in ((1, None), (2, "3,3"), (4, "1,2,2,1")):
        if partition is not None:
            monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", partition)
        with vllm_runner(str(tmp_path), pipeline_parallel_size=pp, **options) as runner:
            # The second prompt hits the first one's cached prefix blocks.
            outputs[pp] = [
                runner.generate_greedy_logprobs([prompt], 8, 5)[0] for prompt in prompts
            ]
    if not breakable:
        # MTP drafts on the last stage, which holds the cycle-1 replica.
        monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "3,3")
        with vllm_runner(
            str(tmp_path),
            pipeline_parallel_size=2,
            speculative_config={"method": "mtp", "num_speculative_tokens": 2},
            disable_log_stats=False,
            **options,
        ) as runner:
            outputs["2+mtp"] = [
                runner.generate_greedy_logprobs([prompt], 8, 5)[0] for prompt in prompts
            ]
            assert (
                get_spec_decode_metric_value(
                    runner.llm.get_metrics(), "vllm:spec_decode_num_draft_tokens"
                )
                > 0
            )
    for pp in outputs.keys() - {1}:
        check_logprobs_close(
            outputs_0_lst=outputs[1],
            outputs_1_lst=outputs[pp],
            name_0="PP1",
            name_1=f"PP{pp}",
        )


def _fp8_bank_kernel(tokens, rows=8 * 64, heads=64):
    """Random fp8_ds_mla bank caches, an attend(cache, indices, meta) call and
    its query `[1, tokens, heads, 576]`."""
    from vllm import _custom_ops as ops
    from vllm.platforms import current_platform
    from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache

    if not current_platform.is_device_capability_family(100):
        pytest.skip("fp8 sparse bank decode runs on SM100")
    torch.manual_seed(0)

    def cache():
        pages = torch.zeros((rows // 64, 64, 656), device="cuda", dtype=torch.uint8)
        kv = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)
        rope = torch.randn(rows, 64, device="cuda", dtype=torch.bfloat16)
        ops.concat_and_cache_mla(
            kv,
            rope,
            pages,
            torch.arange(rows, device="cuda"),
            "fp8_ds_mla",
            torch.ones(1, device="cuda"),
        )
        return pages

    q = torch.randn(1, tokens, heads, 576, device="cuda", dtype=torch.bfloat16)
    block_table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    cache_lens = torch.full((1,), 4096, device="cuda", dtype=torch.int32)

    def attend(pages, indices, sched_meta):
        return flash_mla_with_kvcache(
            q=q,
            k_cache=pages.unsqueeze(-2),
            block_table=block_table,
            head_dim_v=512,
            cache_seqlens=cache_lens,
            tile_scheduler_metadata=sched_meta,
            is_fp8_kvcache=True,
            indices=indices,
            softmax_scale=576**-0.5,
        )

    return cache, attend, q


def test_loop_banks_share_fp8_scheduler_metadata():
    """One tile schedule per batch serves every bank with the same shape."""
    from vllm.v1.attention.ops.flashmla import get_mla_metadata

    tokens, width, rows = 3, 128, 8 * 64
    cache, attend, _ = _fp8_bank_kernel(tokens, rows)
    shared = get_mla_metadata()[0]
    for _ in range(2):
        pages = cache()
        indices = torch.randint(
            0, rows, (1, tokens, width), device="cuda", dtype=torch.int32
        )
        indices[0, -1, width // 2 :] = -1
        out, lse = attend(pages, indices, shared)
        ref_out, ref_lse = attend(pages, indices, get_mla_metadata()[0])
        assert torch.equal(out, ref_out)
        assert torch.equal(lse, ref_lse)


def test_loop_merge_ignores_empty_fp8_bank_rows():
    """An fp8 bank row with no valid index drops out of the two-bank merge.

    The fp8 kernel returns a zero output with a +inf LSE for such rows, and the
    later-cycle merge takes it unmasked, so the merge must yield the other bank.
    """
    from vllm.models.glm_loop.common.ops.kernels import merge_banks
    from vllm.v1.attention.ops.flashmla import get_mla_metadata

    tokens, width, rows = 4, 128, 8 * 64
    cache, attend, _ = _fp8_bank_kernel(tokens, rows)
    pages = cache()
    full = torch.randint(0, rows, (1, tokens, width), device="cuda", dtype=torch.int32)
    empty = full.clone()
    empty[0, 1:3] = -1
    full_out, full_lse = attend(pages, full, get_mla_metadata()[0])
    empty_out, empty_lse = attend(pages, empty, get_mla_metadata()[0])
    assert torch.equal(empty_out[0, 1:3], torch.zeros_like(empty_out[0, 1:3]))
    merged = merge_banks(empty_out[0], empty_lse[0].t(), full_out[0], full_lse[0].t())
    torch.testing.assert_close(merged[1:3], full_out[0, 1:3], rtol=0, atol=0)


def _dequantize_ds_mla(pages):
    """FP64 `[rows, 576]` keys of an fp8_ds_mla cache."""
    rows = pages.view(-1, 656)
    codes = rows[:, :512].view(torch.float8_e4m3fn).double()
    scales = rows[:, 512:528].view(torch.float32).double()
    rope = rows[:, 528:].view(torch.bfloat16).double()
    return torch.cat(
        [(codes.view(-1, 4, 128) * scales[..., None]).view(-1, 512), rope], 1
    )


@pytest.mark.parametrize(
    ("tokens", "heads", "widths"),
    [(3, 16, (1024,)), (33, 64, (2048, 128))],
    ids=["single-bank", "two-banks-33-tokens"],
)
def test_loop_continuous_fp8_kv_cache(tokens, heads, widths):
    """Decode E4M3 keys with continuous FP32 scales in one or two banks."""
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("GLM Loop continuous FP8 KV uses SM100 sparse decode")

    from vllm.models.glm_loop.common.ops.kernels import norm_rope_quant
    from vllm.models.glm_loop.nvidia.ops.sparse_decode import sparse_decode

    torch.manual_seed(0)
    rows, eps = sum(widths), 1e-6

    def bf16(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    kv, rope = bf16(rows, 512), bf16(rows, 64)
    kv[0].zero_()
    kv[1].zero_()
    kv[1, ::4] = 1
    kv[1, 1::4] = -0.5
    weight = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(rows, device="cuda")
    # Identity RoPE makes it easy to check the cache contains both components.
    cos_sin = torch.zeros((1, 64), device="cuda")
    cos_sin[:, :32] = 1
    pages = torch.zeros((rows // 64, 64, 656), device="cuda", dtype=torch.uint8)
    norm_rope_quant(
        torch.zeros_like(slots),
        kv,
        weight,
        eps,
        kv,
        weight,
        eps,
        rope,
        cos_sin,
        torch.empty((rows, 64), device="cuda", dtype=torch.int32),
        torch.empty_like(kv),
        torch.empty_like(rope),
        pages,
        slots,
        part="kv",
        kv_scale_is_pow2=False,
    )
    cache_rows = pages.view(rows, 656)
    scales = cache_rows[:, 512:528].view(torch.float32)
    latent = kv.float() * (kv.float().square().mean(-1, keepdim=True) + eps).rsqrt()
    ref_scales = latent.view(rows, 4, 128).abs().amax(-1) / 448.0
    torch.testing.assert_close(scales, ref_scales, rtol=2e-6, atol=0)
    codes = cache_rows[:2, :512].view(torch.float8_e4m3fn).float()
    assert torch.count_nonzero(codes[0]) == 0
    assert torch.equal(codes[1], kv[1].float() * 448)
    assert torch.equal(cache_rows[:, 528:].view(torch.bfloat16), rope)

    q = bf16(tokens, heads, 576)
    banks = []
    for bank, width in zip(cache_rows.split(widths), widths):
        indices = torch.arange(width, dtype=torch.int32, device="cuda")
        indices = indices.expand(tokens, width).clone()
        indices[1, ::7] = -1
        indices[-1].fill_(-1)
        banks.append((bank, indices))
    if len(banks) == 2:
        banks[0][1][2].fill_(-1)  # Only the current window contributes.
        banks[1][1][3].fill_(-1)  # Only the prefix contributes.
    out = q.new_empty((tokens, heads, 512))
    lse = torch.empty((tokens, heads), device="cuda")
    scale = 576**-0.5
    sparse_decode(q, banks, scale, out, lse, splits=2, kv_scale_is_pow2=False)

    keys = _dequantize_ds_mla(pages)
    valid = torch.cat([indices >= 0 for _, indices in banks], dim=1)
    scores = (q[:-1].double() @ keys.T) * scale
    scores = scores.masked_fill(~valid[:-1, None, :], -torch.inf)
    expected = scores.softmax(-1) @ keys[:, :512]
    torch.testing.assert_close(
        lse[:-1].double(), scores.logsumexp(-1), atol=1e-4, rtol=0
    )
    torch.testing.assert_close(out[:-1].double(), expected, atol=5e-4, rtol=5e-3)
    assert torch.count_nonzero(out[-1]) == 0
    assert torch.isneginf(lse[-1]).all()
    from vllm.v1.attention.ops.flashmla import flashmla_supports_fp32_kv_scales

    if heads != 64 or not flashmla_supports_fp32_kv_scales:
        return

    # FlashMLA's FP8 decode (64 heads) applies the FP32 scales as stored
    # too, rounding the dequantized keys to BF16.
    from vllm.models.glm_loop.common.ops.kernels import merge_banks
    from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache, get_mla_metadata

    flash = []
    for bank, indices in banks:
        bank_out, bank_lse = flash_mla_with_kvcache(
            q=q[None],
            k_cache=bank.view(-1, 64, 1, 656),
            block_table=torch.zeros((1, 1), device="cuda", dtype=torch.int32),
            head_dim_v=512,
            cache_seqlens=torch.full((1,), 4096, device="cuda", dtype=torch.int32),
            tile_scheduler_metadata=get_mla_metadata()[0],
            is_fp8_kvcache=True,
            indices=indices[None],
            softmax_scale=scale,
            fp32_kv_scales=True,
        )
        flash.append((bank_out[0], bank_lse[0].t()))
    flash_out = merge_banks(*flash[0], *flash[1]) if len(flash) == 2 else flash[0][0]
    ours = (out[:-1].double() - expected).abs()
    theirs = (flash_out[:-1].double() - expected).abs()
    assert theirs.mean() <= 2.5 * ours.mean()
    assert theirs.max() <= 3 * ours.max()


# 16, 8 and 2 CTAs per token: the cluster reduction with and without the
# spare stage, and without the group merge.
@pytest.mark.parametrize("tokens", [1, 5, 8, 16, 17, 18, 32])
@pytest.mark.parametrize("two_banks", [False, True])
# 16 heads per rank (TP4) and all 64 (DP + EP), four 16-head groups.
# 8 heads per rank (TP8) zero-padded to one 16-head tile, as `_sparse_decode` does.
@pytest.mark.parametrize("heads", [8, 16, 64])
def test_loop_sparse_decode_no_less_accurate_than_flashmla(tokens, two_banks, heads):
    """The decode kernel over one bank, or a top-2048 and a 128-window bank as
    one softmax, against FP64: no less accurate than the stock path (FlashMLA
    on 64 heads, LSE-merged across banks), masked keys included."""
    from vllm.models.glm_loop.common.ops.kernels import merge_banks
    from vllm.models.glm_loop.nvidia.ops.sparse_decode import (
        sparse_decode,
    )
    from vllm.v1.attention.ops.flashmla import get_mla_metadata

    rows, scale = 64 * 64, 576**-0.5
    cache, attend, q = _fp8_bank_kernel(tokens, rows)
    pages = [cache(), cache()]
    widths = [2048, 128] if two_banks else [2048]
    indices = []
    for width in widths:
        index = torch.stack(
            [torch.randperm(rows, device="cuda")[:width] for _ in range(tokens)]
        ).int()
        index[torch.rand(tokens, width, device="cuda") < 0.1] = -1
        indices.append(index)

    keys = [
        _dequantize_ds_mla(p)[i.clamp(min=0).long()] for p, i in zip(pages, indices)
    ]
    k = torch.cat(keys, 1)
    valid = torch.cat([i >= 0 for i in indices], 1)
    logits = torch.einsum("thd,twd->thw", q[0, :, :heads].double(), k) * scale
    logits = logits.masked_fill(~valid[:, None], float("-inf"))
    ref_lse = torch.logsumexp(logits, -1)
    ref = torch.einsum(
        "thw,twd->thd", torch.exp(logits - ref_lse[..., None]), k[..., :512]
    )

    tile = max(heads, 16)
    query = torch.zeros(tokens, tile, 576, device="cuda", dtype=torch.bfloat16)
    query[:, :heads] = q[0, :, :heads]
    out = torch.empty(tokens, tile, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(tokens, tile, device="cuda")
    banks = [(p.view(-1, 656), i) for p, i in zip(pages, indices)]
    sparse_decode(
        query, banks, scale, out, lse, live_heads=heads if heads == 8 else None
    )
    if heads == 8:
        # 8 live heads take the keys and the latent dims as the MMAs' M:
        # the same bits as the padded 16 heads as M.
        full, full_lse = torch.empty_like(out), torch.empty_like(lse)
        sparse_decode(query, banks, scale, full, full_lse)
        # Two clusters per token (16-18 tokens) sum in another order.
        one, one_lse = torch.empty_like(out), torch.empty_like(lse)
        sparse_decode(query, banks, scale, one, one_lse, live_heads=8, parts=1)
        assert torch.equal(one[:, :heads], full[:, :heads])
        assert torch.equal(one_lse[:, :heads], full_lse[:, :heads])
    out, lse = out[:, :heads], lse[:, :heads]

    stock = [
        attend(p, i.unsqueeze(0), get_mla_metadata()[0]) for p, i in zip(pages, indices)
    ]
    stock = [(o[0, :, :heads], s[0, :heads].t()) for o, s in stock]
    stock_out = merge_banks(*stock[0], *stock[1]) if two_banks else stock[0][0]

    ours, theirs = (out.double() - ref).abs(), (stock_out.double() - ref).abs()
    assert ours.mean() <= theirs.mean() * 1.05
    assert ours.max() <= theirs.max() * 1.5
    assert (lse.double() - ref_lse).abs().max() < 1e-4


@pytest.mark.parametrize(
    "tokens,nvfp4,plan",
    [
        (16, True, (4, 2)),
        (24, True, (5, 1)),
        # 28 5-CTA clusters fill every slot: 4 CTAs per token.
        (28, True, (4, 1)),
        # Past the 4-CTA clusters that run at once (36), 3 CTAs per token.
        (40, True, (3, 1)),
        (76, True, (2, 1)),
        # Ten DFlash K7 requests: two waves of 3-CTA clusters, not one of 1.
        (80, True, (3, 1)),
        (120, True, (1, 1)),
        # A CTA's shared memory holds 32 BF16-cache blocks only in 2 CTAs.
        (120, False, (2, 1)),
    ],
)
def test_loop_sparse_decode_plan_of_least_time(tokens, nvfp4, plan):
    """With 8 live heads on GB200 the planner weighs every cluster size that
    runs (3, 5, 6, 7 CTAs too): the plan whose waves of clusters take the least
    time, a wave about `CTA_BLOCKS` plus its CTAs' key blocks (and
    `FULL_WAVE_BLOCKS` for odd clusters filling every slot)."""
    from vllm.models.glm_loop.nvidia.ops import sparse_decode as sd

    # `active_clusters()` on GB200 (152 SMs).
    limits = {1: 152, 2: 76, 3: 46, 4: 36, 5: 28, 6: 23, 7: 15, 8: 15, 16: 7}
    row_bytes = sd.NVFP4_ROW_BYTES if nvfp4 else sd.ROW_BYTES
    assert sd.plan_for(tokens, 8, limits, 2048 // sd.BLOCK, row_bytes) == plan


@pytest.mark.parametrize(
    "heads,tokens,rows_mode,flashmla_decode,one_call",
    [
        (64, 32, False, True, True),
        # Four head tiles per token lose to FlashMLA per bank past 32 tokens.
        (64, 33, False, True, False),
        # glm_loop_reference_decode keeps continuous KV scales on sparse_decode.
        (64, 33, False, False, True),
        (8, 256, False, True, True),
        (16, 256, False, True, True),
        # TP-owned KV rows only reach `sparse_decode`.
        (64, 256, True, True, True),
    ],
)
def test_loop_two_bank_decode_kernel_choice(
    heads, tokens, rows_mode, flashmla_decode, one_call
):
    from vllm.models.glm_loop.nvidia.attention import _two_bank_sparse_decode

    use_fused = _two_bank_sparse_decode(
        heads, tokens, rows_mode, flashmla_decode=flashmla_decode
    )
    assert use_fused is one_call


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("rows,length", [(4, 1500), (4, 32768), (32, 8192)])
def test_loop_indexer_topk_is_exact(rows, length, ties):
    """The decode top-k takes each row's 2048 largest logits among its first
    `row_ends` (equal values by lowest position), in ascending position order
    and -1 padded, as the cooperative kernel's set on untied rows."""
    import numpy as np

    from vllm.models.glm_loop.nvidia.ops.indexer_topk import decode_topk
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("cluster launch tuned for SM100")
    torch.manual_seed(0)
    k, width = 2048, 34816
    logits = torch.randn(rows, width, device="cuda")
    if ties:
        logits = logits.bfloat16().float()
    ends = (length - 3 + torch.arange(rows, device="cuda") % 4).int()
    out = torch.full((rows, k + 8), -7, dtype=torch.int32, device="cuda")
    assert decode_topk(logits, ends, out[:, :k], k)
    for r in range(rows):
        end = int(ends[r])
        values = logits[r, :end].double().cpu().numpy()
        want = np.sort(np.lexsort((np.arange(end), -values))[:k])
        got = out[r, :k].cpu().numpy()
        assert (got[: len(want)] == want).all()
        assert (got[len(want) :] == -1).all()
        assert (out[r, k:] == -7).all()


def test_loop_indexer_topk_auto_with_long_padded_logits(workspace_init):
    """Auto falls back to stock cooperative top-k for 1M-wide logits."""
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("GLM Loop registers its cooperative override on SM100")

    from vllm.model_executor.layers import indexer_topk
    from vllm.models.glm_loop.nvidia.ops.indexer_topk import decode_topk

    length, k = 32768, 2048
    logits = torch.full((1, 1 << 20), float("inf"), dtype=torch.float32, device="cuda")
    logits[0, :length] = torch.arange(length, device="cuda", dtype=torch.float32)
    seq_lens = torch.tensor([length], device="cuda", dtype=torch.int32)
    indices = torch.empty((1, k), device="cuda", dtype=torch.int32)
    dispatcher = indexer_topk.SparseIndexerTopk("auto")
    assert dispatcher.resolve_backend(logits, k, 1) == "cooperative"

    previous_override = indexer_topk._cooperative_override
    indexer_topk.set_cooperative_override(decode_topk)
    try:
        dispatcher(logits, seq_lens, 1, indices, k, length)
        expected = torch.arange(length - k, length, device="cuda", dtype=torch.int32)
        torch.testing.assert_close(indices[0].sort().values, expected)
    finally:
        indexer_topk.set_cooperative_override(previous_override)


@pytest.mark.parametrize("tokens", [1, 5])
def test_loop_sparse_decode_maps_logical_indices(tokens):
    """Banks given as logical token positions plus a block table attend the
    same rows, bit for bit, as banks converted to cache rows first
    (`triton_convert_req_index_to_global_index`), including masked positions
    and positions past the request's block table."""
    from vllm.models.glm_loop.nvidia.ops.sparse_decode import sparse_decode
    from vllm.v1.attention.backends.mla.sparse_utils import (
        triton_convert_req_index_to_global_index,
    )

    torch.manual_seed(0)
    blocks, block_size, scale = 64, 64, 576**-0.5
    cache, _, q = _fp8_bank_kernel(tokens, blocks * block_size)
    pages = [cache().view(-1, 656), cache().view(-1, 656)]
    table = torch.stack([torch.randperm(blocks, device="cuda")[:40] for _ in range(3)])
    table = table.int().contiguous()
    req_id = torch.randint(0, 3, (tokens,), device="cuda", dtype=torch.int32)
    logical = []
    for width in (2048, 128):
        index = torch.randint(0, 40 * block_size, (tokens, width), device="cuda")
        index[torch.rand(tokens, width, device="cuda") < 0.1] = -1
        index[:, :3] = 40 * block_size + 5  # past the table: masked
        logical.append(index.int())
    query = torch.zeros(tokens, 16, 576, device="cuda", dtype=torch.bfloat16)
    query[:, :] = q[0, :, :16]

    def run(banks):
        out = torch.empty(tokens, 16, 512, device="cuda", dtype=torch.bfloat16)
        lse = torch.empty(tokens, 16, device="cuda")
        sparse_decode(query, banks, scale, out, lse)
        return out, lse

    mapping = (req_id, table, block_size, block_size)
    mapped = run([(p, i, mapping) for p, i in zip(pages, logical)])
    rows = [
        triton_convert_req_index_to_global_index(
            req_id, table, i, BLOCK_SIZE=block_size, NUM_TOPK_TOKENS=i.shape[1]
        )
        for i in logical
    ]
    converted = run([(p, i) for p, i in zip(pages, rows)])
    assert torch.equal(mapped[0], converted[0])
    assert torch.equal(mapped[1], converted[1])


@pytest.mark.parametrize("tokens", [1, 5])
# 8 heads per rank (TP8) pad to one 16-head tile; 16 (TP4) fill it.
@pytest.mark.parametrize("heads", [8, 16])
def test_loop_kv_rows_match_owner_cache(tokens, heads):
    """A rank that does not own a layer's KV attends the rows the owner
    gathered and sent, as one softmax over a top-2048 and a 128-window bank,
    bit for bit as the owner does over its own paged cache."""
    from types import SimpleNamespace

    from vllm.models.glm_loop.common.kv_sharding import gather_rows, staged_indices
    from vllm.models.glm_loop.nvidia.attention import _sparse_decode
    from vllm.models.glm_loop.nvidia.ops.sparse_decode import (
        sparse_decode,
    )
    from vllm.v1.attention.backends.mla.sparse_utils import (
        triton_convert_req_index_to_global_index,
    )

    rows, scale = 64 * 64, 576**-0.5
    cache, _, q = _fp8_bank_kernel(tokens, rows)
    pages = [cache(), cache()]
    names = ["model.layers.26.self_attn.attn", "model.layers.54.self_attn.attn"]
    logical = []
    for width in (2048, 128):
        index = torch.stack(
            [torch.randperm(rows, device="cuda")[:width] for _ in range(tokens)]
        ).int()
        index[torch.rand(tokens, width, device="cuda") < 0.1] = -1
        logical.append(index)
    md = SimpleNamespace(
        num_decode_tokens=tokens,
        num_actual_tokens=tokens,
        req_id_per_token=torch.arange(tokens, device="cuda", dtype=torch.int32),
        block_table=torch.stack(
            [torch.randperm(64, device="cuda") for _ in range(tokens)]
        ).int(),
        block_size=64,
    )
    impl = SimpleNamespace(
        num_heads=heads,
        kv_cache_dtype="fp8_ds_mla",
        kv_lora_rank=512,
        dcp_world_size=1,
        index_group=object(),
        softmax_scale=scale,
    )

    class NonOwner:
        row_mode = True

        def __init__(self):
            self.staging = torch.empty(
                tokens * 2176, 656, device="cuda", dtype=torch.uint8
            )
            self.start, self.names = 0, []

        def rows(self, name, rows, indices):
            self.names.append(name)
            count = indices.numel()
            gather_rows(rows, indices, self.staging[self.start : self.start + count])
            self.start += count
            return self.staging, staged_indices(indices, self.start - count)

    shards = NonOwner()
    banks = [(p, i, md, False, n) for p, i, n in zip(pages, logical, names)]
    out = _sparse_decode(impl, q[0], md, banks, shards)
    assert shards.names == names

    physical = [
        triton_convert_req_index_to_global_index(
            md.req_id_per_token,
            md.block_table,
            i,
            BLOCK_SIZE=64,
            BLOCK_STRIDE_ROWS=64,
            NUM_TOPK_TOKENS=i.shape[-1],
        )
        for i in logical
    ]
    query = torch.zeros(tokens, 16, 576, device="cuda", dtype=torch.bfloat16)
    query[:, :heads] = q[0, :, :heads]
    ref = torch.empty(tokens, 16, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(tokens, 16, device="cuda")
    sparse_decode(
        query, [(p.view(-1, 656), i) for p, i in zip(pages, physical)], scale, ref, lse
    )
    assert torch.equal(out[:, :heads], ref[:, :heads])


@pytest.mark.parametrize("packed", [False, True])
# 181 prefill rows, the last packed group holding one token; and 3 prefill
# rows, fewer than one group, as MTP's short chunks give.
@pytest.mark.parametrize("query_lens", [[1, 50, 131], [1, 2, 1]])
# 16 heads per rank (TP4), 32 (TP2) that the prefill kernel pads to 64, and
# all 64 (DP + EP), which the kernel takes as is.
@pytest.mark.parametrize("heads", [16, 32, 64])
# A later-cycle window bank gathers only each request's last
# query_len + window - 1 tokens.
@pytest.mark.parametrize("window", [None, 128])
def test_loop_bf16_prefill_matches_fp8_bank(packed, query_lens, heads, window):
    """Prefill rows attended by the BF16 prefill kernel over a dequantized
    workspace, in a batch that mixes a decode with a chunked and a fresh
    prefill, against the FP8 decode kernel over the paged cache.

    Unpacked, the two agree bit for bit. Packed (four 16-head or two 64-head
    tokens per query tile over the union of their top-k), only the summation
    order differs: the error against FP64 is no larger than the FP8 path's."""
    from types import SimpleNamespace

    from vllm import _custom_ops as ops
    from vllm.models.glm_loop.nvidia.attention import _Bf16Prefill
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        init_workspace_manager,
        is_workspace_manager_initialized,
    )

    if not current_platform.is_device_capability_family(100):
        pytest.skip("fp8 sparse bank decode runs on SM100")
    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda"))
    if heads == 32 and packed:
        pytest.skip("32-head tokens have no packed tile")
    g = torch.Generator(device="cuda").manual_seed(0)
    seq_lens = [300, 200, 131]
    width = 256 if window is None else window
    blocks = 16
    pages = torch.zeros((blocks, 64, 656), device="cuda", dtype=torch.uint8)
    rows = blocks * 64
    ops.concat_and_cache_mla(
        torch.randn(rows, 512, generator=g, device="cuda").bfloat16(),
        torch.randn(rows, 64, generator=g, device="cuda").bfloat16(),
        pages,
        torch.arange(rows, device="cuda"),
        "fp8_ds_mla",
        torch.ones(1, device="cuda"),
    )
    block_table = torch.randperm(blocks, generator=g, device="cuda")
    block_table = block_table[:15].view(3, 5).int()
    tokens = sum(query_lens)
    req_id = torch.repeat_interleave(
        torch.arange(3, device="cuda"), torch.tensor(query_lens, device="cuda")
    ).int()
    positions = torch.cat(
        [torch.arange(s - q, s) for s, q in zip(seq_lens, query_lens)]
    ).cuda()
    if window is None:
        # Up to `width` distinct causal positions per token, -1 padded.
        scores = torch.rand(tokens, max(seq_lens), generator=g, device="cuda")
        scores[torch.arange(max(seq_lens), device="cuda") > positions[:, None]] = 2.0
        picked = scores.topk(width, -1, largest=False)
        topk = torch.where(picked.values > 1.5, -1, picked.indices).int()
    else:
        topk = (positions[:, None] - torch.arange(window, device="cuda")).int()
        topk = topk.masked_fill(topk < 0, -1)
    # Scatter the -1 lanes through each row, as the indexer may.
    topk = topk.gather(1, torch.rand(topk.shape, generator=g, device="cuda").argsort(1))

    impl = FlashMLASparseImpl.__new__(FlashMLASparseImpl)
    workspace_rows = 1024
    impl.__dict__.update(
        num_heads=heads,
        kv_cache_dtype="fp8_ds_mla",
        kv_lora_rank=512,
        softmax_scale=576**-0.5,
        prefill_padding=64,
        dcp_world_size=1,
        topk_indices_buffer=topk,
        prefill_workspace_shape=(workspace_rows, 576),
        workspace_specs=[
            ((1, 64, 576), torch.bfloat16),
            ((workspace_rows, 576), torch.bfloat16),
        ],
    )
    md = SimpleNamespace(
        num_decodes=1,
        num_prefills=2,
        num_decode_tokens=1,
        num_actual_tokens=tokens,
        seq_lens=torch.tensor(seq_lens, device="cuda", dtype=torch.int32),
        prefill_max_seq_len=max(seq_lens[1:]),
        prefill_total_seq_len=sum(seq_lens[1:]),
        prefill_seq_lens_cpu=torch.tensor(seq_lens[1:]),
        prefill=SimpleNamespace(query_lens_cpu=torch.tensor(query_lens[1:])),
        query_start_loc=torch.tensor([0, *query_lens], device="cuda").cumsum(0).int(),
        block_table=block_table,
        req_id_per_token=req_id,
        block_size=64,
        bank_scheduler_metadata={},
    )
    bank = SimpleNamespace(
        topk_width=width,
        cache_lens=torch.full((1,), 4096, device="cuda", dtype=torch.int32),
        dummy_block_table=torch.zeros((1, 1), device="cuda", dtype=torch.int32),
    )
    q = torch.zeros(tokens, 64, 576, device="cuda", dtype=torch.bfloat16)
    q[:, :heads] = torch.randn(tokens, heads, 576, generator=g, device="cuda")

    plan = _Bf16Prefill.plan(impl, md, window)
    assert plan is not None and plan.group == {16: 4, 32: 1, 64: 2}[heads]
    gathered = sum(
        s if window is None else min(s, q + window - 1)
        for s, q in zip(seq_lens[1:], query_lens[1:])
    )
    assert plan.rows == gathered
    if not packed:
        plan.group, plan.pack = 1, False
    _, workspace = current_workspace_manager().get_simultaneous(*impl.workspace_specs)
    workspace.fill_(float("nan"))
    # At 32 heads the query arrives unpadded: attend() pads its prefill rows.
    q_in = q[:, :heads].contiguous() if heads == 32 else q
    out, lse = plan.attend(impl, bank, q_in, pages, topk, md, via_index_group=False)
    # Only the prefill requests' own KV is gathered: past the last request's
    # end the block table holds no pages for it.
    assert workspace[gathered:].isnan().all()
    ref_out, ref_lse = impl.forward_sparse_bank(
        bank, q, pages, topk, md, via_index_group=False
    )
    ref_out, ref_lse = ref_out[:, :heads], ref_lse[:, :heads]
    if not packed:
        assert torch.equal(out, ref_out)
        assert torch.equal(lse, ref_lse)
        return
    torch.testing.assert_close(lse, ref_lse, rtol=0, atol=1e-5)
    # The real heads alone (eager prefill) read in place give the same result.
    real_out, real_lse = plan.attend(
        impl, bank, q[:, :heads].contiguous(), pages, topk, md, via_index_group=False
    )
    assert torch.equal(real_out, out)
    assert torch.equal(real_lse, lse)
    # FP64 attention over the same dequantized KV rows.
    kv = torch.empty(rows, 576, device="cuda", dtype=torch.bfloat16)
    ops.cp_gather_and_upconvert_fp8_kv_cache(
        pages,
        kv,
        torch.arange(blocks, device="cuda", dtype=torch.int32)[None],
        torch.zeros(1, device="cuda", dtype=torch.int32),
        1,
    )
    slots = (
        torch.gather(
            block_table[req_id.long()].long(), 1, (topk.clamp(min=0) // 64).long()
        )
        * 64
        + topk.clamp(min=0) % 64
    )
    keys = kv[slots].double()
    logits = torch.einsum("thd,tkd->thk", q[:, :heads].double(), keys) * 576**-0.5
    logits = logits.masked_fill((topk < 0)[:, None], float("-inf"))
    exact = torch.einsum("thk,tkd->thd", logits.softmax(-1), keys[..., :512])
    ours, stock = (out.double() - exact).abs(), (ref_out.double() - exact).abs()
    assert ours.mean() <= stock.mean() * 1.05
    assert ours.max() <= stock.max() * 1.05


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("bitmap", [False, True])
def test_loop_pack_union_matches_reference(bitmap, size):
    """Sorted union of each two or four tokens' top-k with per-token
    membership bits (a quarter of the packed heads each, so a pair's tokens
    own two bits), -1 padded to a 64 multiple; a trailing partial group and
    an empty token included, by sorting and by bitmap compaction."""
    from vllm.models.glm_loop.common.ops.kernels import pack_union

    g = torch.Generator().manual_seed(0)
    tokens, width = 10, 256
    topk = torch.stack(
        [torch.randperm(700, generator=g)[:width] for _ in range(tokens)]
    ).int()
    topk[torch.rand(tokens, width, generator=g) < 0.3] = -1
    topk[5] = -1
    union, mask, length = pack_union(topk.cuda(), size, rows=700 if bitmap else None)
    span = 4 // size
    for group in range(-(-tokens // size)):
        members: dict[int, int] = {}
        for slot in range(size):
            token = group * size + slot
            if token < tokens:
                for index in topk[token].tolist():
                    if index >= 0:
                        bits = ((1 << span) - 1) << (slot * span)
                        members[index] = members.get(index, 0) | bits
        keys = sorted(members)
        padded = -(-len(keys) // 64) * 64
        assert length[group].item() == len(keys)
        assert union[group, : len(keys)].tolist() == keys
        assert mask[group, : len(keys)].tolist() == [members[k] for k in keys]
        assert (union[group, len(keys) : padded] == -1).all()
        assert (mask[group, len(keys) : padded] == 0).all()


@pytest.mark.parametrize("tokens", [1, 300])
def test_loop_merge_banks_matches_stock_on_padded_heads(tokens):
    """The bank merge reads the real heads of head-padded outputs in place and
    equals `merge_attn_states` on packed copies, empty sides included."""
    from vllm.models.glm_loop.common.ops.kernels import merge_banks
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    heads, padded, dim = 16, 64, 512
    g = torch.Generator(device="cuda").manual_seed(tokens)
    outs = [
        torch.randn(tokens, padded, dim, generator=g, device="cuda").bfloat16()
        for _ in range(2)
    ]
    # Kernel LSEs are [heads, tokens]; the banks hand them over transposed.
    lses = [
        (torch.randn(padded, tokens, generator=g, device="cuda") * 3).t()
        for _ in range(2)
    ]
    lses[0][0, :4] = float("inf")
    lses[1][0, 2:6] = float("inf")
    merged = merge_banks(
        outs[0][:, :heads], lses[0][:, :heads], outs[1][:, :heads], lses[1][:, :heads]
    )
    ref = torch.empty(tokens, heads, dim, dtype=torch.bfloat16, device="cuda")
    merge_attn_states(
        ref,
        outs[0][:, :heads].contiguous(),
        lses[0][:, :heads].t(),
        outs[1][:, :heads].contiguous(),
        lses[1][:, :heads].t(),
    )
    torch.testing.assert_close(merged, ref, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [3, 300])
@pytest.mark.parametrize("two_banks", [False, True])
def test_loop_uv_quant_no_less_accurate_than_stock(tokens, two_banks):
    """Prefill W_UV with o_proj's input quant fused: on one bank exactly the
    stock bmm + DeepGEMM quant (codes, scale words and their layout); on two
    banks (LSE merge in the accumulators, empty sides included) no further from
    the FP64 product than merge_banks + bmm + quant."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )
    from vllm.models.glm_loop.common.ops.kernels import merge_banks
    from vllm.models.glm_loop.nvidia.ops import uv_quant
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("CuTe DSL kernels target SM100")
    heads, padded, rank, v = 64, 72, 512, 256
    g = torch.Generator(device="cuda").manual_seed(tokens)
    outs = [
        torch.randn(tokens, padded, rank, generator=g, device="cuda").bfloat16()[
            :, :heads
        ]
        for _ in range(2)
    ]
    # Kernel LSEs are [heads, tokens]; the banks hand them over transposed.
    lses = [
        (torch.randn(padded, tokens, generator=g, device="cuda") * 3).t()[:, :heads]
        for _ in range(2)
    ]
    lses[0][0, :4] = float("inf")
    lses[1][0, 2:6] = float("inf")
    lses[1][-1, :3] = float("-inf")
    w = (torch.randn(heads, rank, v, generator=g, device="cuda") * 0.05).bfloat16()
    assert uv_quant.supported(outs[0], w)

    def unpack(codes, words):
        exps = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], -1)
        scale = torch.exp2(exps.reshape(tokens, -1).double() - 127)
        return (codes.double().view(tokens, -1, 128) * scale[..., None]).flatten(1)

    x = merge_banks(outs[0], lses[0], outs[1], lses[1]) if two_banks else outs[0]
    stock_out = torch.bmm(x.transpose(0, 1), w).transpose(0, 1).reshape(tokens, -1)
    stock = per_token_group_quant_fp8_packed_for_deepgemm(
        stock_out, 128, use_ue8m0=True
    )
    ours = uv_quant.uv_quant(outs[0], w, *((outs[1], *lses) if two_banks else ()))
    assert ours[1].shape == stock[1].shape and ours[1].stride() == stock[1].stride()
    if not two_banks:
        assert torch.equal(ours[0].view(torch.uint8), stock[0].view(torch.uint8))
        assert torch.equal(ours[1], stock[1])
        return

    lse = [s.double().masked_fill(s == float("inf"), float("-inf")) for s in lses]
    top = torch.maximum(*lse).nan_to_num(neginf=0.0)
    wa, wb = ((s - top).exp() for s in lse)
    total = wa + wb
    wa = torch.where(total > 0, wa / total, 1.0)[..., None]
    wb = torch.where(total > 0, wb / total, 0.0)[..., None]
    merged = outs[0].double() * wa + outs[1].double() * wb
    exact = torch.einsum("bhk,hkn->bhn", merged, w.double()).reshape(tokens, -1)
    err, stock_err = ((unpack(*q) - exact).abs() for q in (ours, stock))
    assert err.mean() <= stock_err.mean()
    assert err.max() <= stock_err.max() * 1.05


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("kv_scale_is_pow2", [True, False])
@pytest.mark.parametrize("q_bf16", [False, True], ids=["block-fp8", "mxfp8"])
def test_loop_prologue_emits_q_b_proj_input(shuffled, kv_scale_is_pow2, q_bf16):
    """Emit DeepGEMM's FP8 input or the BF16 rows used for MXFP8 quantization.

    Only the main MLA latent's codes and scales may differ in continuous
    mode. Indexer K pages, RoPE, cleared Top-K rows, and unquantized outputs
    match the stock fused_norm_rope even with shuffled and padded slots.
    """
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )
    from vllm.models.deepseek_v32.common.kernels import fused_norm_rope
    from vllm.models.glm_loop.common.ops.kernels import norm_rope_quant
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("packed UE8M0 DeepGEMM scales are an SM100 layout")
    torch.manual_seed(0)
    tokens, q_dim, kv_dim, rope_dim, index_dim, eps = 4096, 2048, 512, 64, 128, 1e-6
    width = q_dim + kv_dim + rope_dim
    qkv = (
        torch.randn(tokens, width, device="cuda") * torch.rand(width, device="cuda") * 4
    )
    q_c, kv_c, k_pe = qkv.bfloat16().split([q_dim, kv_dim, rope_dim], dim=-1)
    index_k = torch.randn(tokens, index_dim, device="cuda").bfloat16()
    q_w = (torch.rand(q_dim, device="cuda") + 0.5).bfloat16()
    kv_w = (torch.rand(kv_dim, device="cuda") + 0.5).bfloat16()
    index_w = torch.rand(index_dim, device="cuda") + 0.5
    index_b = torch.randn(index_dim, device="cuda") * 0.1
    angles = torch.rand(256, rope_dim // 2, device="cuda") * 6
    rope_cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    positions = torch.randint(0, 256, (tokens,), device="cuda")
    slots = torch.randperm(72 * 64, device="cuda")[:tokens]
    slots[2] = -1

    def buffers():
        return dict(
            mla=torch.zeros((72, 64, 656), device="cuda", dtype=torch.uint8),
            index=torch.zeros((72, 64, 132), device="cuda", dtype=torch.uint8),
            topk=torch.full((tokens, 2048), 7, device="cuda", dtype=torch.int32),
            kv_out=torch.empty_like(kv_c),
            k_pe_out=torch.empty_like(k_pe),
        )

    ref, fused = buffers(), buffers()
    ref_q_c = fused_norm_rope(
        positions,
        q_c,
        q_w,
        eps,
        kv_c,
        kv_w,
        eps,
        k_pe,
        rope_cache,
        index_k,
        index_w,
        index_b,
        eps,
        rope_cache,
        ref["topk"],
        slot_mapping=slots,
        indexer_k_cache=ref["index"],
        indexer_cache_shuffled=shuffled,
        mla_kv_cache=ref["mla"],
        mla_kv_cache_dtype="fp8_ds_mla",
        index_rope_interleave=True,
        kv_c_out=ref["kv_out"],
        k_pe_out=ref["k_pe_out"],
    )
    q_out, q_scale = norm_rope_quant(
        positions,
        q_c,
        q_w,
        eps,
        kv_c,
        kv_w,
        eps,
        k_pe,
        rope_cache,
        fused["topk"],
        fused["kv_out"],
        fused["k_pe_out"],
        fused["mla"],
        slots,
        index_k=index_k,
        index_k_layer_norm_w=index_w,
        index_k_layer_norm_bias=index_b,
        index_k_layer_norm_eps=eps,
        index_k_rope_cos_sin_cache=rope_cache,
        indexer_k_cache=fused["index"],
        indexer_cache_shuffled=shuffled,
        index_rope_interleave=True,
        kv_scale_is_pow2=kv_scale_is_pow2,
        q_bf16=q_bf16,
    )
    if q_bf16:
        torch.testing.assert_close(q_out, ref_q_c, atol=0, rtol=0)
    else:
        ref_fp8, ref_scale = per_token_group_quant_fp8_packed_for_deepgemm(
            ref_q_c, 128, use_ue8m0=True
        )
        assert torch.equal(q_out.view(torch.uint8), ref_fp8.view(torch.uint8))
        assert q_scale.stride() == ref_scale.stride()
        assert torch.equal(q_scale, ref_scale)
    for name in ref:
        if name == "mla" and not kv_scale_is_pow2:
            assert torch.equal(fused[name][..., 528:], ref[name][..., 528:])
        else:
            assert torch.equal(fused[name], ref[name]), name

    # Without caches (the profile run) only the query and K outputs are written.
    bare = buffers()
    bare_q, _ = norm_rope_quant(
        positions,
        q_c,
        q_w,
        eps,
        kv_c,
        kv_w,
        eps,
        k_pe,
        rope_cache,
        bare["topk"],
        bare["kv_out"],
        bare["k_pe_out"],
        None,
        None,
        index_k=index_k,
        index_k_layer_norm_w=index_w,
        index_k_layer_norm_bias=index_b,
        index_k_rope_cos_sin_cache=rope_cache,
        index_rope_interleave=True,
        q_bf16=q_bf16,
    )
    assert torch.equal(bare_q.view(torch.uint8), q_out.view(torch.uint8))
    assert not bare["mla"].any() and not bare["index"].any()
    assert torch.equal(bare["kv_out"], ref["kv_out"])


def test_loop_query_assembles_in_padded_buffer():
    """W_UK q_nope and RoPE'd q_pe land in the head-padded query in place.

    They match the separate bmm and fused_q outputs bit-exactly, the indexer
    outputs are unchanged and the padding heads stay zero.
    """
    from vllm.models.deepseek_v32.common.kernels import fused_q
    from vllm.models.glm_loop.common.ops.kernels import fused_q_into
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("the CuTe fused_q kernel is SM100-only")
    torch.manual_seed(0)
    tokens, heads, padded, nope, rank, rope = 5, 16, 64, 192, 512, 64
    index_heads, index_dim = 32, 128
    q = torch.randn(tokens, heads, nope + rope, device="cuda").bfloat16()
    q_nope, q_pe = q.split([nope, rope], dim=-1)
    w_uk_t = (torch.randn(heads, nope, rank, device="cuda") / 16).bfloat16()
    index_q = torch.randn(tokens, index_heads, index_dim, device="cuda").bfloat16()
    kw = torch.randn(tokens, index_dim + index_heads, device="cuda").bfloat16()
    index_weights = kw[:, index_dim:]
    angles = torch.rand(256, rope // 2, device="cuda") * 6
    rope_cache = torch.cat((angles.cos(), angles.sin()), dim=-1)
    positions = torch.randint(0, 256, (tokens,), device="cuda")
    softmax_scale, head_scale = index_dim**-0.5, index_heads**-0.5

    ql_nope = torch.bmm(q_nope.transpose(0, 1), w_uk_t).transpose(0, 1)
    ref_index_q, ref_weights, ref_q_pe = fused_q(
        positions,
        q_pe,
        rope_cache,
        index_q,
        rope_cache,
        ql_nope,
        torch.ones(1, device="cuda"),
        index_weights,
        softmax_scale,
        head_scale,
        index_rope_interleave=True,
        quantize_mqa=False,
    )

    query = torch.zeros(tokens + 3, padded, rank + rope, device="cuda").bfloat16()
    query = query[:tokens]
    torch.bmm(
        q_nope.transpose(0, 1), w_uk_t, out=query[:, :heads, :rank].transpose(0, 1)
    )
    index_q_fp8, weights = fused_q_into(
        positions,
        q_pe,
        rope_cache,
        query[:, :heads, rank:],
        index_q,
        rope_cache,
        index_weights,
        softmax_scale * head_scale,
        True,
    )
    assert torch.equal(query[:, :heads, :rank], ql_nope)
    assert torch.equal(query[:, :heads, rank:], ref_q_pe)
    assert not query[:, heads:].any()
    assert torch.equal(index_q_fp8.view(torch.uint8), ref_index_q.view(torch.uint8))
    assert torch.equal(weights, ref_weights)


def _deep_gemm_weight(n: int, k: int):
    """A random block-FP8 weight prepared as the DeepGEMM linear prepares it."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_fp8_weight_block,
    )

    w = (torch.randn(n, k, device="cuda") * 0.05).to(torch.float8_e4m3fn)
    ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2 + 1e-3
    return deepgemm_post_process_fp8_weight_block(w, ws, (128, 128), use_e8m0=True)


def _dequant_rows(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """FP64 values of FP8 activations `q` and their packed UE8M0 scales."""
    groups = q.shape[1] // 128
    index = torch.arange(groups, device=q.device)
    exponents = (s[:, index // 4] >> (index % 4 * 8)) & 0xFF
    scales = torch.exp2(exponents.double() - 127).repeat_interleave(128, 1)
    return q.double() * scales


@pytest.mark.parametrize("tokens", [1, 2])
@pytest.mark.parametrize(
    "kind,n,k",
    [
        ("linear", 2624, 6144),
        ("linear", 4096, 2048),
        ("linear", 6144, 4096),
        ("prequant", 4096, 2048),
    ],
)
def test_loop_fp8_gemv_no_less_accurate_than_deep_gemm(kind, n, k, tokens):
    """The decode GEMVs quantize activations exactly as the stock path does (or
    take them prequantized) and, against an FP64 product of those FP8 operands,
    err no more than DeepGEMM."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )
    from vllm.models.glm_loop.nvidia.ops.gemv import (
        Fp8Gemv,
        block_scales,
    )
    from vllm.platforms import current_platform
    from vllm.utils.deep_gemm import fp8_gemm_nt

    if not current_platform.is_device_capability_family(100):
        pytest.skip("packed UE8M0 DeepGEMM scales are an SM100 layout")
    torch.manual_seed(0)
    w, w_scale = _deep_gemm_weight(n, k)
    x = (torch.randn(tokens, k, device="cuda") * 2).bfloat16()
    xq, xs = per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)
    stock = torch.empty(tokens, n, dtype=torch.bfloat16, device="cuda")
    fp8_gemm_nt((xq, xs), (w, w_scale), stock)

    gemv = Fp8Gemv(w, w_scale)
    assert gemv.supports(kind)
    out = gemv(kind, xq, xs) if kind == "prequant" else gemv(kind, x)

    w64 = w.double() * block_scales(w_scale, n, k).double().repeat_interleave(128, 0)[
        :n
    ].repeat_interleave(128, 1)
    ref = _dequant_rows(xq, xs) @ w64.t()
    err = (out.double() - ref).abs()
    stock_err = (stock.double() - ref).abs()
    assert err.mean() <= stock_err.mean() * 1.02
    assert err.max() <= stock_err.max() * 1.5 + 1e-6


@pytest.mark.parametrize("tokens", [1, 4, 7, 16, 32])
# The shared expert's intermediate per rank at TP8 and TP4.
@pytest.mark.parametrize("inter", [256, 512])
def test_loop_silu_quant_matches_stock(tokens, inter):
    """The fused shared-expert SiluAndMul + FP8 quant makes the stock
    `act_and_mul` + packed UE8M0 quant's codes and scale words bit for bit
    (so its error against FP64 is the stock chain's), including a `-0` up."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )
    from vllm.models.glm_loop.nvidia.ops.silu_quant import silu_quant, supported
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("packed UE8M0 DeepGEMM scales are an SM100 layout")
    torch.manual_seed(0)
    gate_up = (torch.randn(tokens, 2 * inter, device="cuda") * 3).bfloat16()
    gate_up[0, inter] = -0.0
    gate_up[-1, :8] = 0.0
    act = torch.empty(tokens, inter, dtype=torch.bfloat16, device="cuda")
    torch.ops._C.silu_and_mul(act, gate_up)
    ref_q, ref_s = per_token_group_quant_fp8_packed_for_deepgemm(
        act, 128, use_ue8m0=True
    )
    assert supported(gate_up)
    q, s = silu_quant(gate_up)
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
    assert s.shape == ref_s.shape and s.stride() == ref_s.stride()
    assert torch.equal(s, ref_s)


# Every token count the gate takes; 2 tokens has its own K stripe width.
@pytest.mark.parametrize("tokens", [1, 2, 3, 4])
def test_loop_router_gate_matches_stock(tokens):
    """The router gate that launches its dependents at entry makes the stock
    `ll_bf16_gemm`'s logits bit for bit, eagerly and replayed from a CUDA
    graph."""
    from types import SimpleNamespace

    from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
    from vllm.models.glm_loop.nvidia.ops import router_gate

    if not ll_bf16.is_available():
        pytest.skip("needs the CuTe DSL")
    torch.manual_seed(tokens)
    weight = (torch.randn(256, 6144, device="cuda") * 0.02).bfloat16()
    gate = SimpleNamespace(
        weight=weight, allow_ll_bf16_gemm=True, LL_BF16_MAX_TOKENS=16
    )
    x = (torch.randn(tokens, 6144, device="cuda") * 3).bfloat16()
    x[0, ::7] = 0.0
    assert router_gate.supported(gate, x)
    want = ll_bf16.ll_bf16_gemm(x, weight)
    assert torch.equal(
        router_gate.logits(gate, x).view(torch.int32), want.view(torch.int32)
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = [router_gate.logits(gate, x) for _ in range(3)]
    for out in replayed:
        out.fill_(float("nan"))
    graph.replay()
    torch.accelerator.synchronize()
    for out in replayed:
        assert torch.equal(out.view(torch.int32), want.view(torch.int32))


_MMA_SHAPES = [(2624, 6144), (4096, 6144), (16384, 2048), (6144, 2048), (4096, 2048)]


# DP + EP (TP1) fused_qkv_a, shared gate_up, q_b, shared down and wq_b at 3 to
# 8 tokens (one MTP verify step per rank); the tiled kernel's shapes at 9 to 32
# (fused_qkv_a, TP8 q_b, TP8 wq_b / TP4 q_b).
@pytest.mark.parametrize(
    "n,k,tokens",
    [(n, k, t) for n, k in _MMA_SHAPES for t in (3, 6, 8)]
    + [(2624, 6144, 9), (2624, 6144, 16), (2048, 2048, 13), (2048, 2048, 32),
       (4096, 2048, 9), (4096, 2048, 16)],
)  # fmt: skip
def test_loop_fp8_mma_gemv_no_less_accurate_than_deep_gemm(n, k, tokens):
    """The tensor-core GEMVs (3 to 8 tokens, and the tiled kernel to 32) on
    DeepGEMM's FP8 operands err against their FP64 product no more than
    DeepGEMM."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )
    from vllm.models.glm_loop.nvidia.ops.gemv import (
        Fp8Gemv,
        block_scales,
        mma_supported,
    )
    from vllm.platforms import current_platform
    from vllm.utils.deep_gemm import fp8_gemm_nt

    if not current_platform.is_device_capability_family(100):
        pytest.skip("packed UE8M0 DeepGEMM scales are an SM100 layout")
    torch.manual_seed(0)
    w, w_scale = _deep_gemm_weight(n, k)
    x = (torch.randn(tokens, k, device="cuda") * 2).bfloat16()
    xq, xs = per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)
    stock = torch.empty(tokens, n, dtype=torch.bfloat16, device="cuda")
    fp8_gemm_nt((xq, xs), (w, w_scale), stock)

    assert mma_supported(n, k)
    gemv = Fp8Gemv(w, w_scale)
    assert gemv.handles(tokens)
    out = gemv.mma(xq, xs)

    scale = block_scales(w_scale, n, k).double().repeat_interleave(128, 0)[:n]
    ref = _dequant_rows(xq, xs) @ (w.double() * scale.repeat_interleave(128, 1)).t()
    err = (out.double() - ref).abs()
    stock_err = (stock.double() - ref).abs()
    assert err.mean() <= stock_err.mean() * 1.02
    assert err.max() <= stock_err.max() * 1.5 + 1e-6


@pytest.mark.parametrize("tokens", [1, 3, 8])
# o_proj and the dense MLP's down projection: tiles shared between CTAs.
@pytest.mark.parametrize("n,k", [(6144, 16384), (6144, 12288)])
def test_loop_skinny_gemm_no_less_accurate_than_deep_gemm(n, k, tokens):
    """The persistent skinny GEMM (tiles split across CTAs summed in an FP32
    workspace) errs against the FP64 product of DeepGEMM's FP8 operands no
    more than DeepGEMM, and leaves its workspace zeroed: a second call on
    other inputs is as accurate."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )
    from vllm.models.glm_loop.nvidia.ops.gemv import block_scales
    from vllm.models.glm_loop.nvidia.ops.skinny import skinny
    from vllm.platforms import current_platform
    from vllm.utils.deep_gemm import fp8_gemm_nt

    if not current_platform.is_device_capability_family(100):
        pytest.skip("packed UE8M0 DeepGEMM scales are an SM100 layout")
    torch.manual_seed(0)
    w, w_scale = _deep_gemm_weight(n, k)
    scale = block_scales(w_scale, n, k)
    w64 = w.double() * scale.double().repeat_interleave(128, 0)[:n].repeat_interleave(
        128, 1
    )
    for _ in range(2):
        x = (torch.randn(tokens, k, device="cuda") * 2).bfloat16()
        xq, xs = per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)
        stock = torch.empty(tokens, n, dtype=torch.bfloat16, device="cuda")
        fp8_gemm_nt((xq, xs), (w, w_scale), stock)
        out = skinny(w, scale, xq, xs)
        ref = _dequant_rows(xq, xs) @ w64.t()
        err, stock_err = (out.double() - ref).abs(), (stock.double() - ref).abs()
        assert err.mean() <= stock_err.mean() * 1.02
        assert err.max() <= stock_err.max() * 1.5 + 1e-6


@pytest.mark.parametrize("tokens", [1, 2])
@pytest.mark.parametrize("k, n", [(192, 512), (512, 256)])
def test_loop_head_matmul_no_less_accurate_than_bmm(tokens, k, n):
    """The per-head GEMV for W_UK (192 -> 512) and W_UV (512 -> 256), reading a
    head-sliced input and writing a head-padded output in place, errs against
    FP64 no more than cuBLAS bmm."""
    from vllm.models.glm_loop.nvidia.ops import gemv
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("CuTe DSL GEMVs target SM100")
    heads = 16
    g = torch.Generator(device="cuda").manual_seed(k + tokens)
    w = (torch.randn(heads, k, n, generator=g, device="cuda") * 0.05).bfloat16()
    src = torch.randn(tokens, 64, 576, generator=g, device="cuda").bfloat16()
    x = src[:, :heads, :k]
    dst = torch.zeros(tokens, 64, 576, device="cuda", dtype=torch.bfloat16)
    out = dst[:, :heads, :n]
    assert gemv.head_matmul_supported(x, w)
    gemv.head_matmul(x, w, out)
    ref = torch.empty(tokens, heads, n, device="cuda", dtype=torch.bfloat16)
    torch.bmm(x.transpose(0, 1), w, out=ref.transpose(0, 1))
    exact = torch.einsum("thk,hkd->thd", x.double(), w.double())
    ours, stock = (out.double() - exact).abs(), (ref.double() - exact).abs()
    assert ours.mean() <= stock.mean() * 1.05
    assert ours.max() <= stock.max() * 1.05
    # Padding heads and columns are untouched.
    assert not dst[:, heads:].any() and not dst[:, :heads, n:].any()


@pytest.mark.parametrize("tokens", [1, 2, 3, 8, 13, 16, 32])
def test_loop_fp8_head_mma_no_less_accurate_than_bmm(tokens):
    """W_UK and W_UV read from the FP8 kv_b_proj (non-power-of-two block
    scales, heads straddling 128-row blocks) err against the FP64 product no
    more than the stock bmm on the dequantized BF16 weights; W_UK writes a
    padded query in place, and W_UV's quantized output is exactly the stock
    DeepGEMM quantization of its BF16 output."""
    from vllm.models.glm_loop.nvidia.ops import head_mma
    from vllm.models.glm_loop.nvidia.ops.gemv import _quant
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("CuTe DSL kernels target SM100")
    heads, nope, v, rank = 64, 192, 256, 512
    g = torch.Generator(device="cuda").manual_seed(tokens)
    w8 = (torch.randn(heads * (nope + v), rank, generator=g, device="cuda") * 32).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand(
        heads * (nope + v) // 128, rank // 128, generator=g, device="cuda"
    )
    scale = scale * 1e-4 + 5e-5
    w64 = w8.double() * scale.double().repeat_interleave(128, 0).repeat_interleave(
        128, 1
    )
    w_bf16 = w64.bfloat16().view(heads, nope + v, rank)
    w64 = w64.view(heads, nope + v, rank)
    weights = head_mma.HeadWeights(w8, scale, heads, nope, v)

    q = torch.randn(tokens, heads, nope + 64, generator=g, device="cuda").bfloat16()
    q_nope = q[..., :nope]
    query = torch.zeros(tokens, heads, rank + 64, device="cuda", dtype=torch.bfloat16)
    head_mma.uk(weights, q_nope, query[..., :rank])
    exact = torch.einsum("thp,hpl->thl", q_nope.double(), w64[:, :nope])
    stock = torch.bmm(q_nope.transpose(0, 1), w_bf16[:, :nope]).transpose(0, 1)
    ours = (query[..., :rank].double() - exact).abs()
    theirs = (stock.double() - exact).abs()
    assert ours.mean() <= theirs.mean() and ours.max() <= theirs.max() * 1.05
    assert not query[..., rank:].any()

    x = torch.randn(tokens, heads + 8, rank, generator=g, device="cuda").bfloat16()
    x = x[:, :heads]
    out = torch.empty(tokens, heads, v, device="cuda", dtype=torch.bfloat16)
    head_mma.uv(weights, x, out)
    exact = torch.einsum("thl,hvl->thv", x.double(), w64[:, nope:])
    stock = torch.einsum("thl,hvl->thv", x, w_bf16[:, nope:])
    ours, theirs = (out.double() - exact).abs(), (stock.double() - exact).abs()
    assert ours.mean() <= theirs.mean() and ours.max() <= theirs.max() * 1.05

    rows = tokens + 2
    codes, scales = head_mma.uv_quant(weights, x, rows)
    ref_codes, ref_scales = _quant(out.view(tokens, heads * v))
    assert torch.equal(codes[:tokens].view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(scales[:tokens], ref_scales)


def test_loop_head_mma_compiles_once_per_column_tile():
    """Token counts sharing an 8-token column tile reuse one kernel, so the
    ragged tails of serving prefills do not compile mid-serving."""
    from vllm.models.glm_loop.nvidia.ops import head_mma
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("CuTe DSL kernels target SM100")
    heads, nope, v, rank = 64, 192, 256, 512
    w8 = torch.ones(heads * (nope + v), rank, device="cuda").to(torch.float8_e4m3fn)
    scale = torch.ones(heads * (nope + v) // 128, rank // 128, device="cuda")
    weights = head_mma.HeadWeights(w8, scale, heads, nope, v)
    query = torch.zeros(16, heads, rank, device="cuda", dtype=torch.bfloat16)
    q = torch.ones(16, heads, nope, device="cuda", dtype=torch.bfloat16)
    before = len(head_mma._compiled)
    for tokens in range(9, 17):
        head_mma.uk(weights, q[:tokens], query[:tokens])
    assert len(head_mma._compiled) - before <= 1


# The TP8 attention projections of `ll_mxfp8.PROJECTION_TACTICS`, (N, K).
_LL_MXFP8_PROJECTIONS = {
    "fused_qkv_a": (2624, 6144),
    "wq_b": (4096, 2048),
    "q_b": (2048, 2048),
    "o_proj": (6144, 2048),
}


@pytest.mark.parametrize(
    "n, k", list(_LL_MXFP8_PROJECTIONS.values()), ids=list(_LL_MXFP8_PROJECTIONS)
)
def test_loop_ll_mxfp8_projections_pad_least_past_64_rows(n, k):
    """Past 64 rows a TP8 projection's rows take the least multiple-of-8
    activation tile that holds them in as many N tiles: the same CTAs, the
    least padding."""
    from vllm.models.glm_loop.nvidia.ops import ll_mxfp8

    table = ll_mxfp8.PROJECTION_TACTICS[(n, k)]
    for rows in range(65, 129):
        # The entry `LowLatencyMxfp8` runs `rows` rows with.
        _, tile, _ = next(entry for entry in table if rows <= entry[0])
        tiles = -(-rows // tile)
        assert tile == -(-rows // (8 * tiles)) * 8, (rows, tile)


@pytest.mark.parametrize(
    "n, k", list(_LL_MXFP8_PROJECTIONS.values()), ids=list(_LL_MXFP8_PROJECTIONS)
)
def test_loop_ll_mxfp8_projections_match_fp64_product(monkeypatch, n, k):
    """On a TP8 projection's tactics, at the row counts either side of its range
    edges past 64 rows, the low-latency MXFP8 GEMM of DeepGEMM-quantized rows
    is the FP64 product of its FP8 operands up to BF16 rounding."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )
    from vllm.models.glm_loop.nvidia.ops import ll_mxfp8

    if not current_platform.is_device_capability_family(100):
        pytest.skip("CuTe DSL kernels target SM100")
    # The projection's tactics, as `ll_mxfp8.enable_projections` installs them.
    monkeypatch.setitem(ll_mxfp8.TACTICS, (n, k), ll_mxfp8.PROJECTION_TACTICS[(n, k)])
    torch.manual_seed(0)
    # E4M3 weights and their UE8M0 scale per 32 values, packed as the DeepGEMM
    # MXFP8 linear keeps them: byte b of int32 word g scales 32-block 4g + b.
    w = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    exponents = torch.randint(117, 122, (n, k // 32), device="cuda")
    shifts = torch.arange(0, 32, 8, device="cuda")
    w_scale = (exponents.view(n, k // 128, 4) << shifts).sum(-1).int()
    scales = torch.exp2(exponents.double() - 127).repeat_interleave(32, 1)
    w64 = w.double() * scales
    plan = ll_mxfp8.LowLatencyMxfp8(w, w_scale)
    for rows in (64, 65, 72, 73, 80, 81, 96, 97, 112, 113, 120, 121, 128):
        x = (torch.randn(rows, k, device="cuda") * 2).bfloat16()
        xq, xs = per_token_group_quant_fp8_packed_for_deepgemm(x, 128, use_ue8m0=True)
        ref = _dequant_rows(xq, xs) @ w64.t()
        out = plan(xq, xs).double()
        # Rounding to BF16 moves each value by at most 2^-8 of it.
        err = (out - ref).norm(dim=1) / ref.norm(dim=1)
        assert err.max() <= 2**-8, (rows, err.max().item())


# stock_forward: the attention runs the stock forward (e.g. on a BF16 cache),
# whose o_proj reads `output` directly.
@pytest.mark.parametrize(
    "piecewise, stock_forward", [(True, False), (False, False), (False, True)]
)
# (tokens, rows): `_fused_values` at 4 and 16 tokens, the head MMA's
# `uv_quant` when the step is padded (4 tokens in an 8-row graph).
@pytest.mark.parametrize("tokens, rows", [(4, 4), (16, 16), (4, 8)])
def test_loop_w_uv_writes_output_inside_piecewise_graphs(
    monkeypatch, piecewise, stock_forward, tokens, rows
):
    """Inside a piecewise graph attention is an eager segment and the captured
    o_proj after it replays reading the buffers it saw at capture, and the
    stock forward's o_proj never takes FP8 codes, so W_UV must write `output`
    there instead of handing o_proj FP8 codes; elsewhere the hand-off stays."""
    from vllm.config import CUDAGraphMode, VllmConfig
    from vllm.forward_context import set_forward_context
    from vllm.models.glm_loop.nvidia import attention
    from vllm.models.glm_loop.nvidia.ops import gemv, head_mma
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("the W_UV kernels target SM100")
    heads, nope, v, rank = 16, 192, 256, 512
    g = torch.Generator(device="cuda").manual_seed(tokens + rows)
    w8 = (torch.randn(heads * (nope + v), rank, generator=g, device="cuda") * 32).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand(
        heads * (nope + v) // 128, rank // 128, generator=g, device="cuda"
    )
    scale = scale * 1e-4 + 5e-5
    w = w8.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    w_uv = w.view(heads, nope + v, rank)[:, nope:].transpose(1, 2)

    class Layer:
        num_local_heads, v_head_dim, o_proj = heads, v, None
        W_UV = w_uv.bfloat16().contiguous()
        fp8 = head_mma.HeadWeights(w8, scale, heads, nope, v)
        _q_c_kernels = None if stock_forward else (object(), object())
        _project_values = attention.GlmLoopAttention._project_values
        _fused_values = attention.GlmLoopAttention._fused_values
        _hands_codes_to_o_proj = attention.GlmLoopAttention._hands_codes_to_o_proj

        def _fp8_heads(self):
            return self.fp8

        def _head_weights(self):
            return True

    # o_proj takes prequantized input (its DeepGEMM kernel and MMA GEMV).
    monkeypatch.setattr(attention, "_prequantized_kernel", lambda layer: object())
    monkeypatch.setattr(gemv, "mma_plan", lambda layer: object())
    latent = torch.randn(tokens, heads, rank, generator=g, device="cuda").bfloat16()
    output = torch.full((rows, heads * v), float("nan"), device="cuda").bfloat16()
    mode = CUDAGraphMode.PIECEWISE if piecewise else CUDAGraphMode.FULL
    gemv._prequantized[0] = None
    with set_forward_context(None, VllmConfig(), cudagraph_runtime_mode=mode):
        Layer()._project_values(latent, output, tokens)
    handed_off, gemv._prequantized[0] = gemv._prequantized[0], None
    if not piecewise and not stock_forward:
        assert handed_off is not None and handed_off[0] is output
        return
    assert handed_off is None
    ref = torch.einsum("thl,hlv->thv", latent.double(), w_uv.double())
    err = (output[:tokens].double().view(tokens, heads, v) - ref).abs()
    assert err.max() <= 2e-2 * ref.abs().max()


def test_loop_head_weights_settle_at_load(monkeypatch):
    """`W_UK_T`/`W_UV` start as views of the dequantized `kv_b_proj`, and
    making them contiguous frees that tensor; a captured graph reading the
    views would then replay on freed memory. They must be settled when the
    weights load, before any capture."""
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.glm_loop.nvidia import attention
    from vllm.models.glm_loop.nvidia.ops import gemv

    monkeypatch.setattr(
        DeepseekV32Attention, "process_weights_after_loading", lambda self: None
    )
    monkeypatch.setattr(gemv, "_deep_gemm_weight", lambda linear: None)
    layer = attention.GlmLoopAttention.__new__(attention.GlmLoopAttention)
    torch.nn.Module.__init__(layer)
    heads, nope, v, rank = 4, 8, 8, 16
    kv_b = torch.randn(rank, heads * (nope + v)).view(rank, heads, nope + v)
    layer.W_UK_T = kv_b[..., :nope].permute(1, 2, 0)
    layer.W_UV = kv_b[..., nope:].transpose(0, 1)
    layer.kv_b_proj = torch.nn.Linear(1, 1)
    layer.num_local_heads, layer.qk_nope_head_dim, layer.v_head_dim = heads, nope, v
    expected = (layer.W_UK_T.clone(), layer.W_UV.clone())
    assert not layer.W_UK_T.is_contiguous()

    layer.process_weights_after_loading()

    assert layer.W_UK_T.is_contiguous() and layer.W_UV.is_contiguous()
    torch.testing.assert_close((layer.W_UK_T, layer.W_UV), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "backend, tp, dp, expect",
    [
        (None, 4, 1, "on"),
        ("auto", 4, 1, "on"),
        ("auto", 1, 1, "off"),
        ("auto", 4, 2, "off"),
        ("stock", 4, 1, "off"),
        ("latency_specialized", 4, 1, "on"),
        ("latency_specialized", 1, 1, "raise"),
        ("fast", 4, 1, "raise"),
    ],
)
def test_loop_decode_backend_selects_specialized_decode(
    monkeypatch, backend, tp, dp, expect
):
    """`decode_backend` turns the specialized decode on where the deployment
    supports it (`auto`, the default), off (`stock`), or on and raising where
    it is unsupported (`latency_specialized`)."""
    from types import SimpleNamespace

    from vllm.models.glm_loop.nvidia.specialized_decode import config

    monkeypatch.setattr(
        config.current_platform, "is_device_capability_family", lambda major: True
    )
    vllm_config = SimpleNamespace(
        additional_config={} if backend is None else {"decode_backend": backend},
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            enable_expert_parallel=False,
        ),
    )
    if expect == "raise":
        with pytest.raises(ValueError):
            config.specialized_decode_config(vllm_config)
        return
    decode = config.specialized_decode_config(vllm_config)
    assert (decode is not None) == (expect == "on")
    if decode is not None:
        assert decode.required == (backend == "latency_specialized")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the separate GLM WK projection requires SM100",
)
@pytest.mark.parametrize(
    "q_lora_rank, expected_k, gate_dtype",
    [(512, 0.5, torch.float32), (128, 0.5, torch.bfloat16)],
    ids=["separate", "fused-fallback"],
)
@torch.inference_mode()
def test_loop_indexer_projection_selection(
    tmp_path, dist_init, workspace_init, q_lora_rank, expected_k, gate_dtype
):
    """With the fused prologue the indexer uses a separate MXFP8 WK and FP32
    gate; without it, the fused BF16 projection. Both apply the checkpoint's
    UE8M0 scale as stored."""
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.glm_loop.common.mxfp8 import use_mxfp8_weights
    from vllm.models.glm_loop.nvidia.attention import GlmLoopAttention
    from vllm.utils.torch_utils import set_default_torch_dtype

    config = GlmLoopTextConfig(
        architectures=["GlmLoopForCausalLM"],
        hidden_size=512,
        q_lora_rank=q_lora_rank,
        num_attention_heads=8,
        num_key_value_heads=8,
        index_n_heads=64,
        max_position_embeddings=256,
    )
    config.save_pretrained(tmp_path)
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
        ),
        quant_config=Fp8Config(weight_block_size=[1, 32]),
        cache_config=CacheConfig(cache_dtype="fp8_ds_mla", block_size=64),
        attention_config=AttentionConfig(
            backend="FLASHMLA_SPARSE", sparse_mla_force_mqa=True
        ),
    )
    use_mxfp8_weights(vllm_config.quant_config)
    device = torch.device("cuda")
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        device,
    ):
        attention = GlmLoopAttention(
            vllm_config=vllm_config,
            config=vllm_config.model_config.hf_text_config,
            prefix="model.layers.0.self_attn",
            topk_indices_buffer=torch.empty(1, config.index_topk, dtype=torch.int32),
        )
        indexer = attention.indexer
        assert indexer is not None
        wk = indexer.wk
        source = torch.zeros_like(wk.weight, dtype=torch.bfloat16)
        source[0, 0], source[0, 1] = 1, 448
        wk.weight.weight_loader(wk.weight, source.to(torch.float8_e4m3fn))
        wk.weight_scale_inv.fill_(0.5)
        indexer.weights_proj.weight.fill_(1)
        process_weights_after_loading(wk, vllm_config.model_config, device)
        indexer.process_weights_after_loading()

        x = torch.zeros(1, config.hidden_size)
        x[0, 0] = 1
        keys, gates = indexer.project_keys_and_gates(x)
        assert keys[0, 0].item() == expected_k
        assert gates.dtype == gate_dtype
        assert torch.equal(gates, torch.ones_like(gates))


@pytest.mark.parametrize("tokens", [1, 4, 32, 64, 65])
def test_loop_indexer_projection_no_less_accurate_than_cublas(tokens):
    """The indexer's [wk; weights_proj] BF16 projection (the low-latency BF16
    GEMM up to 64 tokens, the layer beyond) errs against FP64 no more than
    cuBLAS."""
    from vllm.models.glm_loop.nvidia.attention import _indexer_projection
    from vllm.platforms import current_platform

    if not current_platform.has_device_capability(90):
        pytest.skip("the low-latency BF16 GEMM needs SM90+")
    g = torch.Generator(device="cuda").manual_seed(tokens)
    weight = (torch.randn(160, 6144, generator=g, device="cuda") * 0.02).bfloat16()

    class Linear:
        def __init__(self):
            self.weight = weight

        def __call__(self, x):
            return torch.nn.functional.linear(x, weight), None

    x = torch.randn(tokens, 6144, generator=g, device="cuda").bfloat16()
    ours = _indexer_projection(Linear(), x)
    stock = torch.nn.functional.linear(x, weight)
    exact = x.double() @ weight.double().t()
    assert ours.dtype == torch.bfloat16 and ours.shape == stock.shape
    err, stock_err = (ours.double() - exact).abs(), (stock.double() - exact).abs()
    assert err.mean() <= stock_err.mean() * 1.02 and err.max() <= stock_err.max()


@pytest.fixture(scope="module")
def mx_experts():
    """GLM-5.4 TP8 routed experts (256 x [512, 6144] / [6144, 256]) as
    MXFP8, raw and prepared as serving prepares them."""
    import vllm.model_executor.layers.fused_moe  # noqa: F401  (import cycle)
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        _shuffle_mxfp8_moe_weights,
    )
    from vllm.platforms import current_platform

    if not current_platform.is_device_capability_family(100):
        pytest.skip("block-scaled tcgen05 MMAs run on SM100")
    g = torch.Generator(device="cuda").manual_seed(0)
    experts, hidden, inter = 256, 6144, 256

    def codes(*shape):
        x = torch.randn(*shape, generator=g, device="cuda") * 0.5
        return x.to(torch.float8_e4m3fn)

    def scales(*shape):
        return torch.randint(
            118, 122, shape, generator=g, dtype=torch.uint8, device="cuda"
        )

    raw = (
        codes(experts, 2 * inter, hidden),
        codes(experts, hidden, inter),
        scales(experts, 2 * inter, hidden // 32),
        scales(experts, hidden, inter // 32),
    )
    served = _shuffle_mxfp8_moe_weights(*raw, True)
    bias = torch.randn(experts, generator=g, device="cuda") * 0.1
    return raw, served, bias


def _mx_dequant(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    blocks = codes.double().unflatten(-1, (-1, 32))
    return (blocks * torch.exp2(scales.double() - 127)[..., None]).flatten(-2)


def _mx_round(x: torch.Tensor) -> torch.Tensor:
    """FP64 values through MXFP8 per 32 (`mxfp8_quantize`'s scale rule)."""
    blocks = x.unflatten(-1, (-1, 32))
    bits = blocks.abs().amax(-1).float().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    scale = (exponent - 8 + ((bits & 0x7FFFFF) > 0x600000).int()).clamp(0, 254)
    scale = torch.where(exponent == 0, 0, scale).double()[..., None]
    codes = (blocks * torch.exp2(127 - scale)).float().to(torch.float8_e4m3fn)
    return (codes.double() * torch.exp2(scale - 127)).flatten(-2)


def _assert_matches_stock(ours, stock, ref):
    """Bit-exact rows, except the few (~0.3%) where the GEMM1 K halves summed
    in another FP32 order round a hidden MXFP8 code differently; overall no
    less accurate than stock against FP64."""
    if torch.equal(ours.view(torch.int16), stock.view(torch.int16)):
        return
    rows = ours.view(-1, ours.shape[-1])
    differ = (rows.view(torch.int16) != stock.view_as(rows).view(torch.int16)).any(-1)
    assert differ.float().mean() <= 0.05, differ.float().mean()
    err, stock_err = (ours.double() - ref).abs(), (stock.double() - ref).abs()
    assert err.mean() <= stock_err.mean() * 1.05


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 8, 16, 32])
@pytest.mark.parametrize("routing", ["random", "correlated"])
def test_loop_mega_moe_mx_matches_stock(mx_experts, tokens, routing):
    """The one-kernel MXFP8 MoE of 1-32 decode tokens (both kernels) makes
    TRTLLM-Gen's unfinalized output (routes, weights, rows; the rows exactly
    or within the K-split rounding), and its stock-order finalize plus the
    shared output makes what the stock `do_finalize=True` call plus the
    shared output makes."""
    import flashinfer
    from flashinfer.fused_moe import Fp8QuantizationType, WeightLayout

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        activation_to_flashinfer_int,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.glm_loop.common.ops.kernels import finalize_routes
    from vllm.models.glm_loop.nvidia.ops.mega_moe_mx import MegaMx

    (w13, w2, s13, s2), (W13, W2, S13, S2), bias = mx_experts
    experts, hidden, inter, top_k, scale = 256, 6144, 256, 8, 2.5
    g = torch.Generator(device="cuda").manual_seed(tokens)
    x = torch.randn(tokens, hidden, generator=g, device="cuda").bfloat16()
    logits = torch.randn(tokens, experts, generator=g, device="cuda")
    if routing == "correlated":  # the 4 MTP tokens of one request route alike
        requests = (tokens + 3) // 4
        common = torch.randn(requests, experts, generator=g, device="cuda")
        logits = 0.7 * common.repeat_interleave(4, 0)[:tokens] + 0.3 * logits
    shared = (torch.randn(tokens, hidden, generator=g, device="cuda") * 30).bfloat16()
    a1q, a1q_s = mxfp8_e4m3_quantize(x, False, 0)
    a1q_s = a1q_s.view(torch.uint8).view(tokens, hidden // 32)

    def stock(finalize):
        return flashinfer.fused_moe.trtllm_fp8_block_scale_moe(
            routing_logits=logits, routing_bias=bias, hidden_states=a1q,
            hidden_states_scale=a1q_s, gemm1_weights=W13, gemm1_weights_scale=S13,
            gemm1_alpha=None, gemm1_beta=None, gemm1_clamp_limit=None,
            gemm2_weights=W2, gemm2_weights_scale=S2, num_experts=experts,
            top_k=top_k, n_group=1, topk_group=1, intermediate_size=inter,
            local_expert_offset=0, local_num_experts=experts,
            routed_scaling_factor=scale,
            routing_method_type=RoutingMethodType.DeepSeekV3,
            use_shuffled_weight=True, weight_layout=WeightLayout.MajorK,
            fp8_quantization_type=Fp8QuantizationType.MxFp8,
            tune_max_num_tokens=8192, do_finalize=finalize,
            output=torch.empty_like(x),
            activation_type=activation_to_flashinfer_int(MoEActivation.SILU),
        )  # fmt: skip

    stock_rows, stock_weights, stock_permute = stock(False)[:3]
    stock_out = stock(True)
    stock_out = stock_out[0] if isinstance(stock_out, (list, tuple)) else stock_out
    stock_out = stock_out + shared
    rows, weights, permute, ids = MegaMx(W13, S13, W2, S2, bias, scale=scale)(
        a1q, a1q_s, logits
    )

    # Routing: TRTLLM-Gen's routes in its order, its weights bit for bit.
    sig = torch.sigmoid(logits.double())
    ref_ids = torch.topk(sig + bias.double(), top_k, dim=-1).indices
    assert torch.equal(ids.long(), ref_ids)
    assert torch.equal(weights.view(-1), stock_weights.view(-1))
    assert torch.equal(permute.view(-1), torch.arange(tokens * top_k).cuda().int())
    # FP64 rows of the same MXFP8 operands (W13: linear rows, then gate rows).
    xd = _mx_dequant(a1q, a1q_s)
    ref_rows = torch.empty(tokens, top_k, hidden, dtype=torch.float64, device="cuda")
    for e in ids.unique().tolist():
        t, k = (ids == e).nonzero(as_tuple=True)
        lin, gate = (xd[t] @ _mx_dequant(w13[e], s13[e]).T).split(inter, dim=-1)
        act = _mx_round(gate * torch.sigmoid(gate) * lin)
        ref_rows[t, k] = act @ _mx_dequant(w2[e], s2[e]).T
    stock_rows = stock_rows[stock_permute.view(-1).long()].view_as(ref_rows)
    assert (stock_rows.double() - ref_rows).abs().max() <= 0.02 * ref_rows.abs().max()
    _assert_matches_stock(rows.view_as(ref_rows), stock_rows, ref_rows)

    # Finalize: stock order on stock's rows is stock's finalize bit for bit.
    stock_permute = stock_permute.view(tokens, top_k)
    stock_weights = stock_weights.view(tokens, top_k)
    assert torch.equal(
        finalize_routes(stock_rows.flatten(0, 1), permute, stock_weights, shared,
                        stock_order=True).view(torch.int16),
        stock_out.view(torch.int16),
    )  # fmt: skip
    out = finalize_routes(rows, permute, weights, shared, stock_order=True)
    ref_out = (ref_rows * weights.double()[..., None]).sum(1) + shared.double()
    _assert_matches_stock(out, stock_out, ref_out)


@pytest.mark.parametrize("tokens", [8, 32])
def test_loop_mega_moe_mx_cuda_graph_replay(mx_experts, tokens):
    """A captured 5-32 token launch, whose activations live at a graph-pool
    address, rebuilds its token tensor map at every replay: replays with new
    inputs (after eager calls at other addresses) match eager calls."""
    from vllm.models.glm_loop.nvidia.ops.mega_moe_mx import MegaMx

    _, (W13, W2, S13, S2), bias = mx_experts
    experts, hidden = 256, 6144
    mega = MegaMx(W13, S13, W2, S2, bias, scale=2.5)
    g = torch.Generator(device="cuda").manual_seed(tokens)

    def inputs():
        codes = torch.randn(tokens, hidden, generator=g, device="cuda") * 30
        scales = torch.randint(
            120, 125, (tokens, hidden // 32), generator=g, device="cuda"
        )
        logits = torch.randn(tokens, experts, generator=g, device="cuda")
        return codes.to(torch.float8_e4m3fn), scales.to(torch.uint8), logits

    static = inputs()
    mega(*inputs())  # compile outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = mega(static[0].clone(), *static[1:])
    for _ in range(2):
        new = inputs()
        for buffer, value in zip(static, new):
            buffer.copy_(value)
        expected = [t.clone() for t in mega(*new)]
        new[0].zero_()  # a map left at the eager input would read zeros
        graph.replay()
        for got, want in zip(captured, expected):
            assert torch.equal(got, want)


@pytest.mark.parametrize(
    "boundaries,coda",
    [((), 0), ((2,), 0), ((2,), 1)],
    ids=["plain", "region-boundary", "coda"],
)
def test_loop_next_norm_binding_keeps_parameter_names(boundaries, coda):
    """The next slot's norm bound for the decode MoE must not register as a
    submodule: an alias would hide `layers.<k>.input_layernorm.weight` from the
    loader's params_dict, failing every weight update after a forward."""
    from types import SimpleNamespace

    from torch import nn

    from vllm.models.glm_loop.nvidia.model import GlmLoopModel

    model = GlmLoopModel.__new__(GlmLoopModel)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList(nn.Module() for _ in range(4))
    for layer in model.layers:
        layer.input_layernorm = nn.LayerNorm(4)
    model.norm = nn.LayerNorm(4)
    model.start_layer, model.end_layer, model.pp_last = 0, 4, True
    model.loop_layout = SimpleNamespace(
        region_boundaries=set(boundaries), coda_layers=coda, effective_layers=4
    )
    names = set(dict(model.named_parameters()))
    model._bind_next_norms()
    assert set(dict(model.named_parameters())) == names
    for slot in range(3):
        attr = (
            "_glm_loop_region_norm" if slot + 1 in boundaries else "_glm_loop_next_norm"
        )
        assert (
            getattr(model.layers[slot], attr) is model.layers[slot + 1].input_layernorm
        )
    if coda:
        assert model.layers[3]._glm_loop_region_norm is model.norm


def test_loop_allows_pcp_dcp_config_and_cudagraph(tmp_path, loop_config):
    """GLM Loop accepts PCP and DCP configs and allows PCP CUDA graphs."""
    from vllm.config import CompilationConfig, VllmConfig
    from vllm.model_executor.models.config import GlmLoopForCausalLMConfig
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    loop_config.architectures = ["GlmLoopForCausalLM"]
    loop_config.save_pretrained(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path), skip_tokenizer_init=True, max_model_len=128
    )
    for dcp in (1, 2):
        parallel_config = ParallelConfig(
            prefill_context_parallel_size=2,
            decode_context_parallel_size=dcp,
            dcp_comm_backend="ag_rs",
        )
        vllm_config = VllmConfig(
            model_config=model_config,
            parallel_config=parallel_config,
            compilation_config=CompilationConfig(cudagraph_mode="FULL_DECODE_ONLY"),
        )
        GlmLoopForCausalLMConfig.verify_and_update_config(vllm_config)
        assert vllm_config.parallel_config.prefill_context_parallel_size == 2
        assert vllm_config.parallel_config.decode_context_parallel_size == dcp
        assert vllm_config.parallel_config.dcp_gather is (dcp > 1)
        if dcp > 1:
            assert vllm_config.additional_config["loop_kv_cache_swa"] is False
        PCPManager.validate_config(vllm_config, supports_mm_inputs=False)


def test_loop_reduced_moe_output_skips_duplicate_tp_all_reduce():
    """When a MoE layer already reduces its output (TP > 1 with EP all2all),
    the next layer's norm and region boundary must not all-reduce it again."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from vllm.models.glm_loop.nvidia.model import (
        GlmLoopModel,
        _decoder_forward,
        _GlmLoopState,
    )

    calls = {"layer_input": 0, "tp_ar": 0, "input_norm": 0}

    def fake_layer_input(h, r, norm):
        calls["layer_input"] += 1
        return h + r, h + r

    def fake_tp_ar(x):
        calls["tp_ar"] += 1
        return x * 2

    def fake_norm(h, r=None):
        calls["input_norm"] += 1
        return (h, r) if r is None else (h + r, h + r)

    layer = SimpleNamespace(
        use_sequence_parallel=False,
        _prev_mlp_reduced=True,
        input_layernorm=fake_norm,
        post_attention_layernorm=fake_norm,
        self_attn=lambda positions, hidden_states: hidden_states,
        mlp=lambda hidden_states: hidden_states,
    )
    h = torch.ones(2, 4)
    r = torch.ones(2, 4)
    with (
        patch("vllm.models.glm_loop.nvidia.model.layer_input", fake_layer_input),
        patch("vllm.models.glm_loop.nvidia.model.publish_attention_output"),
        patch(
            "vllm.models.glm_loop.nvidia.model.attention_output",
            lambda _l, hs, res: (hs, res),
        ),
        patch("vllm.models.glm_loop.nvidia.model.run_mlp", lambda _l, hs: hs),
    ):
        _decoder_forward(layer, torch.zeros(2), h, r)
    assert calls["input_norm"] == 1
    assert calls["layer_input"] == 0

    model = GlmLoopModel.__new__(GlmLoopModel)
    model.loop_layout = SimpleNamespace(first_coda_slot=10, cycle_index=lambda _s: 0)
    with patch(
        "vllm.models.glm_loop.nvidia.model.tensor_model_parallel_all_reduce", fake_tp_ar
    ):
        out_reduced = model._leave_region(2, h, r, _GlmLoopState(), mlp_reduced=True)
        out_unreduced = model._leave_region(2, h, r, _GlmLoopState(), mlp_reduced=False)
    assert calls["tp_ar"] == 1
    assert torch.equal(out_reduced, h + r)
    assert torch.equal(out_unreduced, 2 * h + r)


def test_flashmla_sparse_fp8_separate_handles_empty_pcp_cudagraph_padding():
    """On a PCP rank with 0 real local tokens padded to a FULL CUDA graph row,
    _build_fp8_separate_prefill_decode must return empty metadata instead of
    asserting on the zero-length padded query."""
    from types import SimpleNamespace

    from vllm.v1.attention.backends.mla.flashmla_sparse import (
        FlashMLASparseMetadata,
        FlashMLASparseMetadataBuilder,
    )

    builder = FlashMLASparseMetadataBuilder.__new__(FlashMLASparseMetadataBuilder)
    common_md = SimpleNamespace(
        num_actual_tokens=1,
        query_start_loc_cpu=torch.tensor([0, 0], dtype=torch.int32),
    )
    md = SimpleNamespace(num_decodes=1, num_prefills=0, num_decode_tokens=1)
    fp8_meta = builder._build_fp8_separate_prefill_decode(common_md, md)
    assert fp8_meta == FlashMLASparseMetadata.FP8SeparatePrefillDecode()


@pytest.mark.parametrize(
    ("pcp", "dcp", "sliding_window", "expected_dcp_sharded"),
    [
        (1, 1, 128, True),
        (2, 1, 128, False),
        (1, 4, 128, False),
        (2, 2, 128, False),
        (2, 2, None, True),
    ],
)
def test_loop_later_cycle_window_replicated_under_cp(
    pcp, dcp, sliding_window, expected_dcp_sharded
):
    """Later-cycle SWA KV stays replicated under PCP or DCP; full-attention
    later-cycle KV (dcp_gather with loop_kv_cache_swa=False) stays sharded."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from vllm.models.glm_loop.nvidia.attention import GlmLoopLaterCycleAttention
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig, MLAAttentionSpec

    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
        dcp_sharded=True,
    )
    cfg = KVCacheLayerConfig(manager_config=object(), spec=spec)
    attn = GlmLoopLaterCycleAttention.__new__(GlmLoopLaterCycleAttention)
    attn.sliding_window = sliding_window
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
        )
    )
    with patch(
        "vllm.models.glm_loop.nvidia.attention.GlmLoopAttention.get_kv_cache_config",
        return_value=cfg,
    ):
        result = attn.get_kv_cache_config(vllm_config)
    assert result.spec.dcp_sharded is expected_dcp_sharded


@pytest.mark.parametrize("empty_rank", [None, 0, 2, "all_prefix", "window"])
def test_loop_dcp_rank0_window_merge_matches_single_rank_softmax(empty_rank):
    """Merging the replicated window on DCP rank 0 before cross-rank LSE
    combine matches exact softmax over the union of prefix shards and window."""
    if not torch.cuda.is_available():
        pytest.skip("merge_attn_states requires CUDA")

    from vllm.models.glm_loop.nvidia.attention import GlmLoopLaterCycleAttention

    g = torch.Generator(device="cuda").manual_seed(0)
    tokens, heads, dim = 4, 8, 64
    dcp_size = 4
    scale = dim**-0.5
    q = torch.randn(tokens, heads, dim, generator=g, device="cuda") * 0.5

    shard_lens = [5, 4, 6, 3]
    if empty_rank == "all_prefix":
        shard_lens = [0] * dcp_size
    elif isinstance(empty_rank, int):
        shard_lens[empty_rank] = 0
    win_len = 0 if empty_rank == "window" else 7

    def attend(k, v):
        if k.shape[0] == 0:
            out = torch.zeros(tokens, heads, dim, dtype=torch.bfloat16, device="cuda")
            lse = torch.full(
                (tokens, heads), float("-inf"), dtype=torch.float32, device="cuda"
            )
            return out, lse
        scores = torch.einsum("thd,kd->thk", q, k) * scale
        lse = torch.logsumexp(scores, dim=-1).float()
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("thk,kd->thd", probs, v).bfloat16()
        return out, lse

    ks = [torch.randn(n, dim, generator=g, device="cuda") * 0.5 for n in shard_lens]
    vs = [torch.randn(n, dim, generator=g, device="cuda") * 0.5 for n in shard_lens]
    kw = torch.randn(win_len, dim, generator=g, device="cuda") * 0.5
    vw = torch.randn(win_len, dim, generator=g, device="cuda") * 0.5

    ref_out, _ = attend(torch.cat([*ks, kw], dim=0), torch.cat([*vs, vw], dim=0))
    win_out, win_lse = attend(kw, vw)

    rank_outs, rank_lses = [], []
    for r in range(dcp_size):
        p_out, p_lse = attend(ks[r], vs[r])
        m_out, m_lse = GlmLoopLaterCycleAttention._merge_rank0_window(
            r, p_out, p_lse, win_out, win_lse
        )
        rank_outs.append(m_out.float())
        rank_lses.append(m_lse)

    # Exact cross-rank LSE combine (dcp_manager.combine with seq_lens=None).
    lses = torch.stack(rank_lses, dim=0)  # [dcp, tokens, heads]
    outs = torch.stack(rank_outs, dim=0)  # [dcp, tokens, heads, dim]
    max_lse = lses.max(dim=0, keepdim=True).values
    weights = torch.exp(lses - max_lse)
    combined = (weights.unsqueeze(-1) * outs).sum(dim=0) / weights.sum(dim=0).unsqueeze(
        -1
    )
    torch.testing.assert_close(combined.bfloat16(), ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="nvfp4_ds_mla requires SM100 (Blackwell)",
)
def test_loop_norm_rope_quant_nvfp4_matches_concat_and_cache():
    """norm_rope_quant with nvfp4_ds_mla matches concat_and_cache_mla."""
    from vllm import _custom_ops as ops
    from vllm.models.glm_loop.common.ops.kernels import norm_rope_quant

    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(0)
    tokens, q_dim, kv_dim, rope_dim = 16, 2048, 512, 64
    block_size, num_blocks = 64, 2
    positions = torch.arange(tokens, dtype=torch.int64, device=device)
    q_c = torch.randn((tokens, q_dim), dtype=torch.bfloat16, device=device, generator=g)
    q_w = torch.ones((q_dim,), dtype=torch.bfloat16, device=device)
    kv_c = torch.randn(
        (tokens, kv_dim), dtype=torch.bfloat16, device=device, generator=g
    )
    kv_w = torch.ones((kv_dim,), dtype=torch.bfloat16, device=device)
    k_pe = torch.randn(
        (tokens, rope_dim), dtype=torch.bfloat16, device=device, generator=g
    )
    cos_sin = torch.randn(
        (64, rope_dim), dtype=torch.bfloat16, device=device, generator=g
    )
    topk_buf = torch.empty((tokens, 128), dtype=torch.int32, device=device)
    kv_out = torch.empty_like(kv_c)
    kpe_out = torch.empty_like(k_pe)
    slot_mapping = torch.arange(tokens, dtype=torch.int64, device=device)

    cache_fused = torch.zeros(
        (num_blocks, block_size, 352), dtype=torch.uint8, device=device
    )
    cache_ref = torch.zeros_like(cache_fused)

    norm_rope_quant(
        positions,
        q_c,
        q_w,
        1e-6,
        kv_c,
        kv_w,
        1e-6,
        k_pe,
        cos_sin,
        topk_buf,
        kv_out,
        kpe_out,
        cache_fused,
        slot_mapping,
        mla_kv_cache_dtype="nvfp4_ds_mla",
    )
    scale = torch.ones((1,), dtype=torch.float32, device=device)
    ops.concat_and_cache_mla(
        kv_out, kpe_out, cache_ref, slot_mapping, "nvfp4_ds_mla", scale
    )
    ws = torch.empty((tokens, kv_dim + rope_dim), dtype=torch.bfloat16, device=device)
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    starts = torch.tensor([0], dtype=torch.int32, device=device)
    ops.cp_gather_and_upconvert_nvfp4_kv_cache(cache_fused, ws, block_table, starts, 1)
    ref_bf16 = torch.cat([kv_out, kpe_out], dim=-1).float()
    cos_sim = torch.nn.functional.cosine_similarity(
        ws.float().flatten(), ref_bf16.flatten(), dim=0
    )
    assert cos_sim > 0.99, f"nvfp4 upconvert cosine similarity too low: {cos_sim}"


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="nvfp4_ds_mla prims_ts requires SM100 (Blackwell)",
)
def test_loop_flashinfer_prims_ts_nvfp4_two_bank() -> None:
    """Two-bank FlashInfer prims_ts (NVFP4 KV) + merge_banks matches FP32 ref."""
    from types import SimpleNamespace

    from vllm import _custom_ops as ops
    from vllm.models.glm_loop.common.ops.kernels import merge_banks
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseImpl,
    )

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(42)
    T, H, d_nope, d_pe, bs, nblk = 4, 64, 512, 64, 64, 8
    D, total_kv, w_pre, w_win = d_nope + d_pe, nblk * bs, 256, 128
    scale = D**-0.5

    def make_bank() -> tuple[torch.Tensor, torch.Tensor]:
        cache = torch.zeros((nblk, bs, 352), dtype=torch.uint8, device=dev)
        kv_c = (
            torch.randn(
                (total_kv, d_nope), dtype=torch.bfloat16, device=dev, generator=g
            )
            * 0.5
        )
        k_pe = (
            torch.randn((total_kv, d_pe), dtype=torch.bfloat16, device=dev, generator=g)
            * 0.5
        )
        ops.concat_and_cache_mla(
            kv_c,
            k_pe,
            cache,
            torch.arange(total_kv, device=dev),
            "nvfp4_ds_mla",
            torch.ones(1, device=dev),
        )
        ref = torch.empty((total_kv, D), dtype=torch.bfloat16, device=dev)
        bt = torch.arange(nblk, dtype=torch.int32, device=dev).unsqueeze(0)
        ops.cp_gather_and_upconvert_nvfp4_kv_cache(
            cache,
            ref,
            bt,
            torch.tensor([0, total_kv], dtype=torch.int32, device=dev),
            1,
        )
        return cache, ref

    p_cache, p_ref = make_bank()
    w_cache, w_ref = make_bank()
    q_fp8 = (
        torch.randn((T, H, D), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
    ).to(torch.float8_e4m3fn)

    p_idx = torch.full((T, w_pre), -1, dtype=torch.int32, device=dev)
    p_idx[:, :192] = torch.arange(192, dtype=torch.int32, device=dev)
    offsets = torch.arange(0, -w_win, -1, dtype=torch.int32, device=dev)
    w_idx = (
        torch.tensor([15, -1, 160, 200], dtype=torch.int32, device=dev)[:, None]
        + offsets
    )
    w_idx = torch.where(w_idx >= 0, w_idx, -1)

    meta = SimpleNamespace(
        num_actual_tokens=T,
        num_decode_tokens=0,
        block_size=bs,
        req_id_per_token=torch.zeros(T, dtype=torch.int32, device=dev),
        block_table=torch.arange(nblk, dtype=torch.int32, device=dev)[None, :],
        nvfp4_prefill_chunks=None,
    )
    impl = object.__new__(FlashInferMLASparseImpl)
    impl.__dict__.update(
        use_prims_ts=True,
        prims_ts_format="nvfp4.fp8rope",
        prims_ts_buckets=(T,),
        scale=scale,
        kv_lora_rank=d_nope,
        qk_rope_head_dim=d_pe,
        num_heads=H,
        dcp_world_size=1,
        need_to_return_lse_for_decode=False,
        _sparse_bank_widths=[],
        _supports_nvfp4_fa4_prefill=False,
    )
    layer = SimpleNamespace(_q_scale_float=1.0, _k_scale_float=1.0)
    p_out, p_lse = impl.forward_sparse_bank(
        impl.prepare_sparse_bank(w_pre),
        q_fp8,
        p_cache,
        p_idx,
        meta,
        via_index_group=False,
        layer=layer,
    )
    w_out, w_lse = impl.forward_sparse_bank(
        impl.prepare_sparse_bank(w_win),
        q_fp8,
        w_cache,
        w_idx,
        meta,
        via_index_group=False,
        layer=layer,
    )
    assert torch.isneginf(w_lse[1]).all() and (w_out[1] == 0).all()

    merged = merge_banks(p_out, p_lse, w_out, w_lse)
    for t in range(T):
        k = torch.cat(
            [
                p_ref[p_idx[t][p_idx[t] >= 0].long()],
                w_ref[w_idx[t][w_idx[t] >= 0].long()],
            ]
        ).float()
        ref = torch.softmax((q_fp8[t].float() @ k.T) * scale, dim=-1) @ k[:, :d_nope]
        assert (
            torch.nn.functional.cosine_similarity(
                merged[t].float().flatten(), ref.flatten(), dim=0
            ).item()
            > 0.999
        )
        assert (merged[t].float() - ref).abs().max().item() < 0.05


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="FA4 1CTA FP8 sparse prefill requires SM100 (Blackwell)",
)
def test_loop_norm_rope_quant_fp8_e4m3_and_fa4_prefill():
    from vllm._custom_ops import concat_and_cache_mla
    from vllm.models.glm_loop.common.ops.kernels import merge_banks, norm_rope_quant
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        _fa4_fp8_sparse_prefill,
    )

    device = "cuda"
    g = torch.Generator(device=device).manual_seed(0)
    tokens, block_size, num_blocks = 256, 64, 8
    kv_dim, rope_dim, q_dim = 512, 64, 2048
    q_c = torch.randn(tokens, q_dim, device=device, dtype=torch.bfloat16, generator=g)
    kv_c = torch.randn(tokens, kv_dim, device=device, dtype=torch.bfloat16, generator=g)
    k_pe = torch.randn(
        tokens, rope_dim, device=device, dtype=torch.bfloat16, generator=g
    )
    q_w = torch.ones(q_dim, device=device, dtype=torch.bfloat16)
    kv_w = torch.ones(kv_dim, device=device, dtype=torch.bfloat16)
    positions = torch.arange(tokens, device=device, dtype=torch.int64)
    cos_sin = torch.randn(
        tokens, rope_dim, device=device, dtype=torch.float32, generator=g
    )
    topk = torch.full((tokens, 16), -1, device=device, dtype=torch.int32)
    slot_mapping = torch.arange(tokens, device=device, dtype=torch.int64)
    k_scale = torch.tensor([0.73], device=device, dtype=torch.float32)

    kv_out = torch.empty_like(kv_c)
    kpe_out = torch.empty_like(k_pe)
    cache_fused = torch.zeros(
        num_blocks, block_size, kv_dim + rope_dim, device=device, dtype=torch.uint8
    )
    norm_rope_quant(
        positions,
        q_c,
        q_w,
        1e-6,
        kv_c,
        kv_w,
        1e-6,
        k_pe,
        cos_sin,
        topk,
        kv_out,
        kpe_out,
        cache_fused,
        slot_mapping,
        mla_kv_cache_dtype="fp8_e4m3",
        mla_k_scale=k_scale,
    )

    cache_ref = torch.zeros_like(cache_fused)
    concat_and_cache_mla(
        kv_out,
        kpe_out,
        cache_ref.view(torch.float8_e4m3fn),
        slot_mapping,
        "fp8_e4m3",
        k_scale,
    )
    fused_f32 = cache_fused.view(torch.float8_e4m3fn).float()
    ref_f32 = cache_ref.view(torch.float8_e4m3fn).float()
    assert torch.allclose(fused_f32, ref_f32, atol=1e-2, rtol=0.15)

    q_len, heads, topk_w = 16, 64, 128
    scale = (kv_dim + rope_dim) ** -0.5
    q_scale = torch.tensor([0.5], device=device, dtype=torch.float32)
    ql_nope = (
        torch.randn(
            q_len, heads, kv_dim, device=device, dtype=torch.bfloat16, generator=g
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    q_pe = (
        torch.randn(
            q_len, heads, rope_dim, device=device, dtype=torch.bfloat16, generator=g
        )
        * 0.25
    ).to(torch.float8_e4m3fn)
    kv_rows = cache_fused.view(torch.float8_e4m3fn).view(-1, kv_dim + rope_dim)
    idx0 = (
        torch.arange(topk_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(q_len, -1)
        .clone()
    )
    idx1 = (
        (torch.arange(topk_w, device=device, dtype=torch.int32) + 128)
        .unsqueeze(0)
        .expand(q_len, -1)
        .clone()
    )
    idx0[: q_len // 2, 32:] = -1
    idx1[: q_len // 2, 16:] = -1

    o0, l0 = _fa4_fp8_sparse_prefill(
        ql_nope,
        q_pe,
        cache_fused,
        idx0,
        block_size,
        scale,
        q_scale=q_scale,
        k_scale=k_scale,
    )
    o1, l1 = _fa4_fp8_sparse_prefill(
        ql_nope,
        q_pe,
        cache_fused,
        idx1,
        block_size,
        scale,
        q_scale=q_scale,
        k_scale=k_scale,
    )
    merged = merge_banks(o0, l0, o1, l1)

    q_full = torch.cat([ql_nope.float(), q_pe.float()], dim=-1) * q_scale.item()
    kv_f32 = kv_rows.float() * k_scale.item()

    def _ref_bank(idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid = idx >= 0
        safe_idx = idx.clamp_min(0).long()
        k_sel = kv_f32[safe_idx]
        v_sel = k_sel[..., :kv_dim]
        scores = torch.einsum("qhd,qkd->qhk", q_full, k_sel) * scale
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("qhk,qkd->qhd", probs, v_sel)
        return out, lse

    ref_o0, ref_l0 = _ref_bank(idx0)
    ref_o1, ref_l1 = _ref_bank(idx1)
    ref_merged, _ = _ref_bank(torch.cat([idx0, idx1], dim=-1))

    assert torch.allclose(l0, ref_l0, atol=0.15, rtol=0.05), (
        f"l0 max diff {(l0 - ref_l0).abs().max()}"
    )
    assert torch.allclose(l1, ref_l1, atol=0.15, rtol=0.05), (
        f"l1 max diff {(l1 - ref_l1).abs().max()}"
    )
    rel_err = (merged.float() - ref_merged).norm() / ref_merged.norm()
    assert rel_err < 0.08, f"FP8 FA4 dual-bank relative L2 error too high: {rel_err}"


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="FlashInfer fp8_e4m3 sparse MLA requires SM100 (Blackwell)",
)
def test_loop_flashinfer_fp8_e4m3_mqa_and_two_bank() -> None:
    """FlashInfer fp8_e4m3 forward_mqa and dual-bank forward_sparse_bank
    (prefill FA4, decode TRTLLM-Gen, mixed) with empty rows and distinct
    kv_layer scale."""
    from types import SimpleNamespace

    from vllm import _custom_ops as ops
    from vllm.models.glm_loop.common.ops.kernels import merge_banks
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseImpl,
    )

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(17)
    T, H, d_nope, d_pe, bs, nblk = 4, 64, 512, 64, 64, 8
    D, total_kv, w_pre, w_win = d_nope + d_pe, nblk * bs, 256, 128
    scale = D**-0.5

    q_scale_val, p_scale_val, w_scale_val = 0.5, 0.73, 0.41
    q_scale = torch.tensor([q_scale_val], dtype=torch.float32, device=dev)
    p_scale = torch.tensor([p_scale_val], dtype=torch.float32, device=dev)
    w_scale = torch.tensor([w_scale_val], dtype=torch.float32, device=dev)

    def make_bank(k_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cache = torch.zeros((nblk, bs, D), dtype=torch.float8_e4m3fn, device=dev)
        kv_c = (
            torch.randn(
                (total_kv, d_nope), dtype=torch.bfloat16, device=dev, generator=g
            )
            * 0.5
        )
        k_pe = (
            torch.randn((total_kv, d_pe), dtype=torch.bfloat16, device=dev, generator=g)
            * 0.5
        )
        ops.concat_and_cache_mla(
            kv_c,
            k_pe,
            cache,
            torch.arange(total_kv, device=dev),
            "fp8_e4m3",
            k_scale,
        )
        ref = cache.view(total_kv, D).float() * k_scale.item()
        return cache, ref

    p_cache, p_ref = make_bank(p_scale)
    w_cache, w_ref = make_bank(w_scale)
    q_fp8 = (
        torch.randn((T, H, D), dtype=torch.bfloat16, device=dev, generator=g) * 0.5
    ).to(torch.float8_e4m3fn)
    q_f32 = q_fp8.float() * q_scale_val

    p_idx = torch.full((T, w_pre), -1, dtype=torch.int32, device=dev)
    p_idx[:, :192] = torch.arange(192, dtype=torch.int32, device=dev)
    offsets = torch.arange(0, -w_win, -1, dtype=torch.int32, device=dev)
    w_idx = (
        torch.tensor([15, -1, 160, -1], dtype=torch.int32, device=dev)[:, None]
        + offsets
    )
    w_idx = torch.where(w_idx >= 0, w_idx, -1)

    impl = object.__new__(FlashInferMLASparseImpl)
    impl.__dict__.update(
        use_prims_ts=False,
        kv_cache_dtype="fp8_e4m3",
        is_nope_mla=False,
        lse_base_on_e=False,
        scale=scale,
        kv_lora_rank=d_nope,
        qk_nope_head_dim=128,
        qk_rope_head_dim=d_pe,
        num_heads=H,
        dcp_world_size=1,
        need_to_return_lse_for_decode=False,
        index_group=None,
        group_conversion_decode_only=False,
        _workspace_buffer=None,
        bmm1_scale=None,
        bmm2_scale=None,
        _sparse_bank_widths=[],
        _supports_nvfp4_fa4_prefill=False,
    )
    impl.topk_indices_buffer = p_idx
    layer = SimpleNamespace(
        _q_scale=q_scale,
        _q_scale_float=q_scale_val,
        _k_scale=w_scale,
        _k_scale_float=w_scale_val,
    )
    source_layer = SimpleNamespace(
        _q_scale=q_scale,
        _q_scale_float=q_scale_val,
        _k_scale=p_scale,
        _k_scale_float=p_scale_val,
    )
    p_bank = impl.prepare_sparse_bank(w_pre)
    w_bank = impl.prepare_sparse_bank(w_win)
    block_table = torch.arange(nblk, dtype=torch.int32, device=dev)[None, :]
    req_ids = torch.zeros(T, dtype=torch.int32, device=dev)

    for num_decode in (0, T, 2):
        meta = SimpleNamespace(
            num_actual_tokens=T,
            num_decode_tokens=num_decode,
            block_size=bs,
            topk_start=0,
            req_id_per_token=req_ids,
            block_table=block_table,
            nvfp4_prefill_chunks=None,
        )
        p_out, p_lse = impl.forward_sparse_bank(
            p_bank,
            q_fp8,
            p_cache,
            p_idx,
            meta,
            via_index_group=False,
            layer=layer,
            kv_layer=source_layer,
        )
        w_out, w_lse = impl.forward_sparse_bank(
            w_bank,
            q_fp8,
            w_cache,
            w_idx,
            meta,
            via_index_group=False,
            layer=layer,
        )
        for empty_row in (1, 3):
            assert torch.isneginf(w_lse[empty_row]).all()
            assert (w_out[empty_row] == 0).all()
        assert not impl.need_to_return_lse_for_decode
        if impl.bmm2_scale is not None:
            assert impl.bmm2_scale == pytest.approx(w_scale_val)

        merged = merge_banks(p_out, p_lse, w_out, w_lse)
        for t in range(T):
            k = torch.cat(
                [
                    p_ref[p_idx[t][p_idx[t] >= 0].long()],
                    w_ref[w_idx[t][w_idx[t] >= 0].long()],
                ]
            )
            ref = torch.softmax((q_f32[t] @ k.T) * scale, dim=-1) @ k[:, :d_nope]
            cos = torch.nn.functional.cosine_similarity(
                merged[t].float().flatten(), ref.flatten(), dim=0
            ).item()
            assert cos > 0.998, f"num_decode={num_decode} t={t} cos={cos}"
            assert (merged[t].float() - ref).abs().max().item() < 0.05

    impl.bmm1_scale = impl.bmm2_scale = None
    for num_decode in (0, 2):
        meta = SimpleNamespace(
            num_actual_tokens=T,
            num_decode_tokens=num_decode,
            block_size=bs,
            topk_start=0,
            req_id_per_token=req_ids,
            block_table=block_table,
            nvfp4_prefill_chunks=None,
        )
        mqa_out, mqa_lse = impl.forward_mqa(q_fp8, p_cache, meta, source_layer)
        assert mqa_lse is None
        for t in range(T):
            k = p_ref[p_idx[t][p_idx[t] >= 0].long()]
            ref = torch.softmax((q_f32[t] @ k.T) * scale, dim=-1) @ k[:, :d_nope]
            cos = torch.nn.functional.cosine_similarity(
                mqa_out[t].float().flatten(), ref.flatten(), dim=0
            ).item()
            assert cos > 0.998, f"forward_mqa num_decode={num_decode} t={t} cos={cos}"
            assert (mqa_out[t].float() - ref).abs().max().item() < 0.05


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="FA4 FP8 NVFP4 sparse MLA prefill requires SM100",
)
@pytest.mark.parametrize("num_decodes", [0, 1])
def test_loop_flashinfer_nvfp4_fa4_fp8_prefill_two_bank(num_decodes):
    from types import SimpleNamespace
    from unittest.mock import patch

    import vllm.v1.attention.backends.mla.flashinfer_mla_sparse as fi_mod
    from vllm import _custom_ops as ops
    from vllm.models.glm_loop.common.ops.kernels import merge_banks
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseImpl,
        FlashInferMLASparseMetadata,
        _build_nvfp4_prefill_chunks,
    )
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        init_workspace_manager,
        is_workspace_manager_initialized,
    )

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(11 + num_decodes)
    H, d_nope, d_rope, bs, w = 64, 512, 64, 64, 128
    scale = (d_nope + d_rope) ** -0.5

    seq_lens = ([140] if num_decodes else []) + [192, 160]
    q_per_req = ([1] if num_decodes else []) + [4, 3]
    T, num_reqs = sum(q_per_req), len(seq_lens)
    req_ids_list = [r for r, nq in enumerate(q_per_req) for _ in range(nq)]

    blocks = [(sl + bs - 1) // bs for sl in seq_lens]
    block_table = torch.zeros((num_reqs, max(blocks)), dtype=torch.int32, device=dev)
    all_slots, starts, b0 = [], [], 0
    for r, (sl, nb) in enumerate(zip(seq_lens, blocks)):
        block_table[r, :nb] = torch.arange(b0, b0 + nb, dtype=torch.int32, device=dev)
        all_slots.append(torch.arange(sl, dtype=torch.int64, device=dev) + b0 * bs)
        starts.append(sum(seq_lens[:r]))
        b0 += nb
    slots_cat = torch.cat(all_slots)
    ws_all = torch.tensor(starts, dtype=torch.int32, device=dev)

    def make_cache():
        cache = torch.zeros((sum(blocks), bs, 352), dtype=torch.uint8, device=dev)
        kv_c = (
            torch.randn(
                (sum(seq_lens), d_nope), dtype=torch.bfloat16, device=dev, generator=g
            )
            * 0.5
        )
        k_pe = (
            torch.randn(
                (sum(seq_lens), d_rope), dtype=torch.bfloat16, device=dev, generator=g
            )
            * 0.5
        )
        ops.concat_and_cache_mla(
            kv_c, k_pe, cache, slots_cat, "nvfp4_ds_mla", torch.ones(1, device=dev)
        )
        bf16 = torch.empty(
            (sum(seq_lens), d_nope + d_rope), dtype=torch.bfloat16, device=dev
        )
        ops.cp_gather_and_upconvert_nvfp4_kv_cache(
            cache, bf16, block_table, ws_all, num_reqs
        )
        e4m3 = bf16.to(torch.float8_e4m3fn).float()
        return cache, [e4m3[s : s + sl] for s, sl in zip(starts, seq_lens)]

    p_cache, p_refs = make_cache()
    w_cache, w_refs = make_cache()

    q_scale = torch.tensor([0.5], dtype=torch.float32, device=dev)
    q_fp8 = (
        torch.randn(
            (T, H, d_nope + d_rope), dtype=torch.bfloat16, device=dev, generator=g
        )
        * 0.5
        / q_scale
    ).to(torch.float8_e4m3fn)
    q_deq = q_fp8.float() * float(q_scale.item())

    p_idx = torch.full((T, w), -1, dtype=torch.int32, device=dev)
    w_idx = torch.full((T, w), -1, dtype=torch.int32, device=dev)
    for t, r in enumerate(req_ids_list):
        sl = seq_lens[r]
        p_idx[t, :40] = torch.randperm(sl, dtype=torch.int32, device=dev, generator=g)[
            :40
        ]
        if t == num_decodes:
            p_idx[t, 40] = sl + 5
        if t != T - 1:
            w_idx[t, :24] = torch.randperm(
                sl, dtype=torch.int32, device=dev, generator=g
            )[:24]

    seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int32)
    q_loc_cpu = torch.tensor(
        [0] + [sum(q_per_req[: i + 1]) for i in range(num_reqs)], dtype=torch.int32
    )
    prefill_lens = seq_lens[num_decodes:]
    chunks = _build_nvfp4_prefill_chunks(
        seq_lens_cpu, q_loc_cpu, num_decodes, sum(prefill_lens), dev
    )
    meta = FlashInferMLASparseMetadata(
        num_reqs=num_reqs,
        num_actual_tokens=T,
        max_query_len=max(q_per_req),
        query_start_loc=q_loc_cpu.to(dev),
        max_seq_len=max(seq_lens),
        slot_mapping=torch.zeros(T, dtype=torch.int64, device=dev),
        block_table=block_table,
        req_id_per_token=torch.tensor(req_ids_list, dtype=torch.int32, device=dev),
        block_size=bs,
        num_decodes=num_decodes,
        num_prefills=len(prefill_lens),
        num_decode_tokens=num_decodes,
        nvfp4_prefill_chunks=chunks,
    )

    impl = object.__new__(FlashInferMLASparseImpl)
    impl.__dict__.update(
        num_heads=H,
        kv_lora_rank=d_nope,
        qk_rope_head_dim=d_rope,
        scale=scale,
        kv_cache_dtype="nvfp4_ds_mla",
        use_prims_ts=True,
        is_nope_mla=False,
        dcp_world_size=1,
        pcp_world_size=1,
        prims_ts_format="nvfp4.fp8rope",
        prims_ts_buckets=(16,),
        need_to_return_lse_for_decode=False,
        _sparse_bank_widths=[],
        _supports_nvfp4_fa4_prefill=True,
        _block_size=bs,
        _nvfp4_one_scale=torch.ones((1,), dtype=torch.float32, device=dev),
        use_shardq=False,
        index_group=None,
    )
    impl.topk_indices_buffer = p_idx
    layer = SimpleNamespace(_q_scale=q_scale, _q_scale_float=float(q_scale.item()))

    def check_ref(out, banks, max_err=None):
        for t, r in enumerate(req_ids_list):
            k = torch.cat(
                [
                    refs[r][idx[t][(idx[t] >= 0) & (idx[t] < seq_lens[r])].long()]
                    for refs, idx in banks
                ]
            )
            ref = torch.softmax((q_deq[t] @ k.T) * scale, dim=-1) @ k[:, :d_nope]
            cos = torch.nn.functional.cosine_similarity(
                out[t].float().flatten(), ref.flatten(), dim=0
            ).item()
            assert cos > 0.999
            if max_err is not None:
                assert (out[t].float() - ref).abs().max().item() < max_err

    if not is_workspace_manager_initialized():
        init_workspace_manager(dev)
    ws = current_workspace_manager()
    was_locked = ws.is_locked()
    if was_locked:
        ws.unlock()
    ws.get_simultaneous(((sum(prefill_lens), d_nope + d_rope), torch.float8_e4m3fn))
    ws.lock()
    try:
        with patch.object(
            fi_mod, "_fa4_fp8_sparse_prefill", wraps=fi_mod._fa4_fp8_sparse_prefill
        ) as spy:
            mqa_out, mqa_lse = impl.forward_mqa(q_fp8, p_cache, meta, layer)
            assert spy.call_count == 1
        assert mqa_lse is None
        check_ref(mqa_out, [(p_refs, p_idx)])

        bank = impl.prepare_sparse_bank(w)
        p_out, p_lse = impl.forward_sparse_bank(
            bank, q_fp8, p_cache, p_idx, meta, via_index_group=False, layer=layer
        )
        w_out, w_lse = impl.forward_sparse_bank(
            bank, q_fp8, w_cache, w_idx, meta, via_index_group=False, layer=layer
        )
        assert torch.isneginf(w_lse[T - 1]).all() and (w_out[T - 1] == 0).all()
        check_ref(
            merge_banks(p_out, p_lse, w_out, w_lse),
            [(p_refs, p_idx), (w_refs, w_idx)],
            max_err=0.05,
        )

        meta.nvfp4_prefill_chunks = _build_nvfp4_prefill_chunks(
            seq_lens_cpu, q_loc_cpu, num_decodes, max(prefill_lens), dev
        )
        assert meta.nvfp4_prefill_chunks is not None
        assert len(meta.nvfp4_prefill_chunks) == len(prefill_lens)
        check_ref(impl.forward_mqa(q_fp8, p_cache, meta, layer)[0], [(p_refs, p_idx)])

        units = impl.get_cutedsl_warmup_compile_units()
        assert {u.name for u in units} == {
            "triton_gather_nvfp4_to_e4m3",
            "fa4_fp8_sparse_prefill",
        }
        if num_decodes == 0:
            for u in units:
                u.compile()

        impl.num_heads = 32
        assert impl.forward_mqa(q_fp8, p_cache, meta, layer)[0].shape == (T, H, d_nope)
    finally:
        if not was_locked:
            ws.unlock()


def test_nvfp4_prefill_chunk_builder_and_shardq():
    import numpy as np

    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        _build_nvfp4_prefill_chunks,
    )

    dev = torch.device("cpu")
    seq_lens = torch.tensor([100, 300, 400, 350], dtype=torch.int32)
    q_loc = torch.tensor([0, 1, 65, 265, 465], dtype=torch.int32)

    chunks = _build_nvfp4_prefill_chunks(seq_lens, q_loc, 2, 500, dev)
    assert chunks is not None and len(chunks) == 2
    assert chunks[0].req_offset == 2 and chunks[0].tokens_slice == slice(0, 200)
    assert chunks[1].req_offset == 3 and chunks[1].tokens_slice == slice(200, 400)

    assert _build_nvfp4_prefill_chunks(seq_lens, q_loc, 2, 399, dev) is None

    local_ids = np.concatenate(
        [np.arange(0, 32), np.arange(64, 164), np.arange(264, 364)]
    )
    sq_req_off = int(np.searchsorted(q_loc.numpy(), 1, side="left"))
    assert sq_req_off == 1
    sq_chunks = _build_nvfp4_prefill_chunks(
        seq_lens,
        q_loc,
        sq_req_off,
        700,
        dev,
        local_token_ids=local_ids,
        shardq_decode_tokens=1,
    )
    assert sq_chunks is not None and len(sq_chunks) == 2
    assert sq_chunks[0].req_offset == 1 and sq_chunks[0].total_kv == 700
    assert sq_chunks[0].tokens_slice == slice(0, 132)
    assert sq_chunks[0].ws_starts.tolist() == [0, 300]
    assert sq_chunks[1].req_offset == 3 and sq_chunks[1].total_kv == 350
    assert sq_chunks[1].tokens_slice == slice(132, 232)

    # PCP zig-zag deduplication: two virtual rows per physical request share
    # one gathered KV slice (req_idx=[0, 0, 1, 1]) instead of gathering twice.
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        _build_nvfp4_window_chunks,
    )

    pcp_seq = torch.tensor([100, 140, 90, 130], dtype=torch.int32)
    pcp_qloc = torch.tensor([0, 20, 40, 60, 80], dtype=torch.int32)
    pcp_ridx = np.array([0, 0, 1, 1], dtype=np.int32)
    pcp_chunks = _build_nvfp4_prefill_chunks(
        pcp_seq, pcp_qloc, 0, 300, dev, req_idx=pcp_ridx
    )
    assert pcp_chunks is not None and len(pcp_chunks) == 1
    c = pcp_chunks[0]
    assert c.total_kv == 270
    assert c.ws_starts.tolist() == [0, 0, 140, 140]
    assert c.seq_lens.tolist() == [100, 140, 90, 130]
    assert c.gather_ws_starts is not None and c.gather_ws_starts.tolist() == [0, 140]
    assert c.gather_req_ids is not None and c.gather_req_ids.tolist() == [1, 3]

    # Window chunks gather only [seq_end - q_len - (win - 1), seq_end) per row.
    win_chunks = _build_nvfp4_window_chunks(pcp_seq, pcp_qloc, 0, 32, 300, dev)
    assert win_chunks is not None and len(win_chunks) == 1
    wc = win_chunks[0]
    # Each row has q_len=20, win=32 -> span=51 tokens (tok_starts = seq - 51).
    assert wc.total_kv == 4 * 51
    assert wc.tok_starts is not None and wc.tok_starts.tolist() == [49, 89, 39, 79]
    assert wc.ws_starts.tolist() == [0, 51, 102, 153]


def _nvfp4_rows(rows, g):
    """`nvfp4_ds_mla` rows and their FP64 keys `[rows, 576]`."""
    e2m1 = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.float64,
        device="cuda",
    )
    cache = torch.zeros(rows, 352, dtype=torch.uint8, device="cuda")
    cache[:, :256] = torch.randint(0, 256, (rows, 256), generator=g, device="cuda").to(
        torch.uint8
    )
    rope = (torch.randn(rows, 64, generator=g, device="cuda") * 2).to(
        torch.float8_e4m3fn
    )
    cache[:, 256:320] = rope.view(torch.uint8)
    scales = (torch.rand(rows, 32, generator=g, device="cuda") * 0.4 + 0.05).to(
        torch.float8_e4m3fn
    )
    block = torch.arange(32, device="cuda")
    cache[:, 320 + 8 * (block % 4) + block // 4] = scales.view(torch.uint8)
    codes = cache[:, :256].long()
    latent = torch.stack([e2m1[codes & 0xF], e2m1[codes >> 4]], -1).flatten(1)
    latent = latent * scales.double().repeat_interleave(16, 1)
    return cache, torch.cat([latent, rope.double()], 1)


# 80 tokens: one CTA per token (past the 2-CTA clusters that run at once).
@pytest.mark.parametrize("tokens", [1, 4, 8, 80])
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("fp8_query", [False, True])
@pytest.mark.parametrize("num_banks", [1, 2])
def test_loop_sparse_decode_reads_nvfp4_rows(tokens, heads, fp8_query, num_banks):
    """The decode kernel on `nvfp4_ds_mla` rows (E2M1 latent with E4M3 scales
    per 16 dims, E4M3 RoPE), with a BF16 or per-tensor FP8 query, against FP64
    attention over the dequantized cache, masked keys included; two banks (a
    later-cycle layer's prefix and window) are one softmax over both."""
    from vllm.models.glm_loop.nvidia.ops.sparse_decode import sparse_decode

    if not current_platform.is_device_capability_family(100):
        pytest.skip("CuTe DSL kernels target SM100")
    g = torch.Generator(device="cuda").manual_seed(tokens * heads)
    banks, keys, ids = [], [], []
    for bank in range(num_banks):
        cache, bank_keys = _nvfp4_rows(4096, g)
        index = torch.randint(
            0, 4096, (tokens, 2048 // (bank + 1)), generator=g, device="cuda"
        )
        index = index.int()
        index[:, -7:] = -1
        banks.append((cache, index))
        keys.append(bank_keys[index.clamp(min=0).long()])
        ids.append(index)
    k, index = torch.cat(keys, 1), torch.cat(ids, 1)
    query = (torch.randn(tokens, 16, 576, generator=g, device="cuda") * 0.3).bfloat16()
    scale, q_scale = 576**-0.5, 0.05
    if fp8_query:
        q = (query.float() / q_scale).to(torch.float8_e4m3fn)
        exact = q.double() * q_scale
        softmax_scale = scale * q_scale
    else:
        q, exact, softmax_scale = query, query.double(), scale
    out = torch.empty(tokens, 16, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(tokens, 16, device="cuda")
    sparse_decode(
        # 8 heads (TP8) come unpadded.
        q[:, :heads].contiguous(), banks, softmax_scale, out, lse,
        live_heads=heads if heads == 8 else None,
    )  # fmt: skip

    logits = torch.einsum("thd,twd->thw", exact[:, :heads], k) * scale
    logits = logits.masked_fill((index < 0)[:, None], float("-inf"))
    ref_lse = torch.logsumexp(logits, -1)
    ref = torch.einsum(
        "thw,twd->thd", torch.exp(logits - ref_lse[..., None]), k[..., :512]
    )
    error = (out[:, :heads].double() - ref).norm() / ref.norm()
    assert error < 3e-3  # BF16 output rounding
    assert (lse[:, :heads].double() - ref_lse).abs().max() < 1e-4


@pytest.mark.parametrize("splits", [3, 5, 6, 7])
@pytest.mark.parametrize("num_banks", [1, 2])
def test_loop_sparse_decode_uneven_cluster_splits(splits, num_banks):
    """With 8 live heads a token's cluster may have 3, 5, 6 or 7 CTAs, which
    reduce uneven runs of the latent dims: against FP64 attention, every dim
    of every head written."""
    from vllm.models.glm_loop.nvidia.ops.sparse_decode import sparse_decode

    if not current_platform.is_device_capability_family(100):
        pytest.skip("CuTe DSL kernels target SM100")
    g = torch.Generator(device="cuda").manual_seed(splits)
    tokens, banks, keys = 8, [], []
    for bank in range(num_banks):
        cache, bank_keys = _nvfp4_rows(4096, g)
        shape = (tokens, 2048 // (bank + 1))
        index = torch.randint(0, 4096, shape, generator=g, device="cuda").int()
        banks.append((cache, index))
        keys.append(bank_keys[index.long()])
    k = torch.cat(keys, 1)
    q = (torch.randn(tokens, 8, 576, generator=g, device="cuda") * 0.3).bfloat16()
    out = torch.full((tokens, 16, 512), float("nan"), device="cuda").bfloat16()
    lse = torch.empty(tokens, 16, device="cuda")
    scale = 576**-0.5
    sparse_decode(q, banks, scale, out, lse, splits, live_heads=8, parts=1)

    logits = torch.einsum("thd,twd->thw", q.double(), k) * scale
    ref_lse = torch.logsumexp(logits, -1)
    p = torch.exp(logits - ref_lse[..., None])
    ref = torch.einsum("thw,twd->thd", p, k[..., :512])
    error = (out[:, :8].double() - ref).norm() / ref.norm()
    assert error < 3e-3  # BF16 output rounding
    assert (lse[:, :8].double() - ref_lse).abs().max() < 1e-4
