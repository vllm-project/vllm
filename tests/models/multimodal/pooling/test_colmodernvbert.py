# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ColModernVBERT multimodal late-interaction model.

ColModernVBERT combines SigLIP vision encoder + ModernBERT text encoder
with a pixel shuffle connector and ColBERT-style 128-dim per-token
embeddings for visual document retrieval.
"""

import json

import pytest
import torch
from PIL import Image

from vllm.entrypoints.pooling.scoring.utils import compute_maxsim_score
from vllm.platforms import current_platform

from ...utils import check_embeddings_close

MODEL_NAME = "ModernVBERT/colmodernvbert-merged"
COLBERT_DIM = 128
DTYPE = "half"


@pytest.fixture(scope="module")
def colmodernvbert_model(vllm_runner):
    with vllm_runner(
        MODEL_NAME,
        runner="pooling",
        dtype=DTYPE,
        enforce_eager=True,
    ) as vllm_model:
        yield vllm_model


# -----------------------------------------------------------------------
# Text-only tests
# -----------------------------------------------------------------------


def test_colmodernvbert_text_token_embed(colmodernvbert_model):
    """Text query produces per-token embeddings with shape (seq_len, 128)."""
    outputs = colmodernvbert_model.token_embed(["What is machine learning?"])

    assert len(outputs) == 1
    emb = torch.tensor(outputs[0])
    assert emb.dim() == 2
    assert emb.shape[1] == COLBERT_DIM
    assert emb.shape[0] > 1


def test_colmodernvbert_text_relevance_ordering(colmodernvbert_model):
    """Relevant documents score higher than irrelevant ones."""
    query = "What is machine learning?"
    documents = [
        "Machine learning is a subset of artificial intelligence.",
        "The weather in Paris is mild in spring.",
    ]

    scores = colmodernvbert_model.score(query, documents)

    assert len(scores) == 2
    assert scores[0] > scores[1], "ML doc should score higher than weather doc"


def test_colmodernvbert_text_late_interaction(colmodernvbert_model):
    """MaxSim scoring via vLLM matches manual computation."""
    query = "What is the capital of France?"
    doc = "The capital of France is Paris."

    q_out = colmodernvbert_model.token_embed([query])
    d_out = colmodernvbert_model.token_embed([doc])

    q_emb = torch.tensor(q_out[0])
    d_emb = torch.tensor(d_out[0])
    manual_score = compute_maxsim_score(q_emb, d_emb).item()

    vllm_scores = colmodernvbert_model.score(query, doc)

    assert len(vllm_scores) == 1
    assert vllm_scores[0] == pytest.approx(manual_score, rel=0.01)


# -----------------------------------------------------------------------
# Image tests
# -----------------------------------------------------------------------


def test_colmodernvbert_image_token_embed(colmodernvbert_model, image_assets):
    """Image input produces per-token embeddings including vision tokens."""
    image = image_assets[0].pil_image
    inputs = colmodernvbert_model.get_inputs(
        [""],
        images=[image],
    )
    req_outputs = colmodernvbert_model.llm.encode(
        inputs,
        pooling_task="token_embed",
    )
    outputs = [req_output.outputs.data for req_output in req_outputs]

    assert len(outputs) == 1
    emb = torch.tensor(outputs[0])
    assert emb.dim() == 2
    assert emb.shape[1] == COLBERT_DIM
    # Should have at least the image tokens (64 after pixel shuffle)
    assert emb.shape[0] >= 64


def test_colmodernvbert_device_normalize(
    colmodernvbert_model, vllm_runner, image_assets
):
    """Device-side normalization, on by default, matches the HF processor's."""
    inputs = colmodernvbert_model.get_inputs(
        [""],
        images=[image_assets[0].pil_image],
    )

    def token_embed(vllm_model, mm_device_do_normalize):
        mm_config = vllm_model.llm.llm_engine.model_config.multimodal_config
        assert mm_config.mm_device_do_normalize == mm_device_do_normalize
        return vllm_model.token_embed(inputs)[0].tolist()

    device_outputs = token_embed(colmodernvbert_model, True)
    with vllm_runner(
        MODEL_NAME,
        runner="pooling",
        dtype=DTYPE,
        enforce_eager=True,
        gpu_memory_utilization=0.5,
        mm_device_do_normalize=False,
    ) as cpu_normalize_model:
        cpu_outputs = token_embed(cpu_normalize_model, False)

    check_embeddings_close(
        embeddings_0_lst=cpu_outputs,
        embeddings_1_lst=device_outputs,
        name_0="cpu_normalize",
        name_1="device_normalize",
    )


@pytest.mark.parametrize("flag", [False, True])
def test_colmodernvbert_scoped_normalize_kwargs(
    colmodernvbert_model, image_assets, flag
):
    """Normalization flags in `images_kwargs` must not make the HF processor
    normalize pixels that the vision tower normalizes again."""
    inputs = colmodernvbert_model.get_inputs(
        [""],
        images=[image_assets[0].pil_image],
    )
    images_kwargs = {"do_rescale": flag, "do_normalize": flag}
    scoped_inputs = [
        {**prompt, "mm_processor_kwargs": {"images_kwargs": images_kwargs}}
        for prompt in inputs
    ]

    check_embeddings_close(
        embeddings_0_lst=colmodernvbert_model.token_embed(inputs)[0].tolist(),
        embeddings_1_lst=colmodernvbert_model.token_embed(scoped_inputs)[0].tolist(),
        name_0="default",
        name_1="scoped_kwargs",
    )


# -----------------------------------------------------------------------
# Encoder CUDA graph tests
# -----------------------------------------------------------------------


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
@pytest.mark.parametrize("mm_device_do_normalize", [False, True])
def test_colmodernvbert_encoder_cudagraph_manager(
    dist_init, tmp_path, mm_device_do_normalize
):
    """Verify ColModernVBertForRetrieval encoder graph capture, 4D/5D replay,
    buffer isolation, eager fallback, and safety guards."""
    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        VllmConfig,
    )
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.model_executor.models.colmodernvbert import (
        ColModernVBertForRetrieval,
    )
    from vllm.model_executor.models.interfaces import supports_encoder_cudagraph
    from vllm.model_executor.models.utils import StageMissingLayer
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / f"colmodernvbert_tiny_{int(mm_device_do_normalize)}"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "modernvbert",
                "architectures": ["ColModernVBertForRetrieval"],
                "image_token_id": 50280,
                "pixel_shuffle_factor": 2,
                "embedding_dim": 32,
                "text_config": {
                    "model_type": "modernbert",
                    "vocab_size": 50368,
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "max_position_embeddings": 512,
                    "pad_token_id": 0,
                },
                "vision_config": {
                    "model_type": "siglip_vision_model",
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_attention_heads": 4,
                    "num_hidden_layers": 2,
                    "image_size": 64,
                    "patch_size": 16,
                    "num_channels": 3,
                },
            }
        )
    )
    (cfg_dir / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "do_normalize": True,
                "do_rescale": True,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "rescale_factor": 1.0 / 255.0,
            }
        )
    )

    device = torch.device(current_platform.device_type, 0)
    dtype = torch.bfloat16

    # tokens_per_image = (64 // 16) ** 2 // (2 ** 2) = 4; budget=16 -> 4 tiles.
    model_cfg = ModelConfig(
        str(cfg_dir),
        runner="pooling",
        dtype="bfloat16",
        max_model_len=512,
        skip_tokenizer_init=True,
    )
    assert model_cfg.multimodal_config is not None
    model_cfg.multimodal_config.mm_device_do_normalize = mm_device_do_normalize
    vllm_cfg = VllmConfig(
        model_config=model_cfg,
        compilation_config=CompilationConfig(
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=[16],
            encoder_cudagraph_max_vision_items_per_batch=4,
        ),
    )
    with set_default_torch_dtype(dtype):
        model = initialize_model(vllm_cfg)
        assert isinstance(model, ColModernVBertForRetrieval)
        assert supports_encoder_cudagraph(model)
        model = model.to(device).eval()

    torch.manual_seed(0)
    for name, param in model.named_parameters():
        if "norm" in name and param.ndim == 1:
            param.data.zero_() if "bias" in name else param.data.fill_(1.0)
        else:
            param.data.normal_(std=0.05)

    cg_cfg = model.get_encoder_cudagraph_config()
    assert cg_cfg.modalities == ["image"]
    assert cg_cfg.buffer_keys == ["pixel_values"]
    assert cg_cfg.paths["default"].min_token_budget == 4
    assert cg_cfg.eager_fallback_fast_path is True
    assert model.get_max_frames_per_video() == 0
    min_b, max_b = model.get_encoder_cudagraph_budget_range(vllm_cfg)
    assert min_b == 4
    assert max_b >= min_b

    mgr = EncoderCudaGraphManager(
        vllm_config=vllm_cfg, device=device, dtype=dtype, model=model
    )
    assert mgr.path_token_budgets["default"] == [4, 8, 12, 16]

    with graph_capture(device=device):
        mgr.capture(graph_pool=current_platform.graph_pool_handle())
        torch.accelerator.synchronize()

    expected_in_dtype = torch.uint8 if mm_device_do_normalize else dtype
    assert (
        mgr.budget_graphs["default"][16].input_buffers["pixel_values"].dtype
        == expected_in_dtype
    )

    def make_images(batch_size: int, seed: int, as_5d: bool) -> torch.Tensor:
        gen = torch.Generator(device=device).manual_seed(seed)
        shape = (batch_size, 1, 3, 64, 64) if as_5d else (batch_size, 3, 64, 64)
        if mm_device_do_normalize:
            return torch.randint(
                0, 256, shape, generator=gen, device=device, dtype=torch.uint8
            )
        return torch.randn(shape, generator=gen, device=device, dtype=dtype)

    with torch.inference_mode():
        # 4D batch (2 images -> 8 tokens -> hits budget 8).
        batch_4d = {"pixel_values": make_images(2, seed=11, as_5d=False)}
        specs_4d = model.get_encoder_cudagraph_item_specs(batch_4d)
        assert [(s.input_size, s.output_tokens) for s in specs_4d] == [(1, 4), (1, 4)]

        eager_4d = model.embed_multimodal(**batch_4d)
        before = mgr.get_cumulative_stats()
        cg_4d = mgr.execute(batch_4d)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 2
        assert after["graph_misses"] - before["graph_misses"] == 0
        for actual, ref in zip(cg_4d, eager_4d):
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)
        saved_4d = [t.clone() for t in cg_4d]

        # 5D batch matching Idefics3ImageProcessor (3 images x 1 tile -> budget 12).
        batch_5d = {"pixel_values": make_images(3, seed=23, as_5d=True)}
        specs_5d = model.get_encoder_cudagraph_item_specs(batch_5d)
        assert [(s.input_size, s.output_tokens) for s in specs_5d] == [
            (1, 4),
            (1, 4),
            (1, 4),
        ]

        # Exercise select_encoder_cudagraph_items: empty, identity, and subset.
        assert (
            model.select_encoder_cudagraph_items(batch_5d, [])["pixel_values"].shape[0]
            == 0
        )
        assert (
            model.select_encoder_cudagraph_items(batch_5d, [0, 1, 2])["pixel_values"]
            is batch_5d["pixel_values"]
        )
        subset = model.select_encoder_cudagraph_items(batch_5d, [2, 0])["pixel_values"]
        torch.testing.assert_close(subset[0], batch_5d["pixel_values"][2])
        torch.testing.assert_close(subset[1], batch_5d["pixel_values"][0])

        eager_5d = model.embed_multimodal(**batch_5d)
        before = mgr.get_cumulative_stats()
        cg_5d = mgr.execute(batch_5d)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 3
        assert after["graph_misses"] - before["graph_misses"] == 0
        for actual, ref in zip(cg_5d, eager_5d):
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)

        # Replay of batch_5d must not mutate previously returned batch_4d outputs.
        for prev, snap in zip(cg_4d, saved_4d):
            torch.testing.assert_close(prev, snap, rtol=0.0, atol=0.0)

        # Budget-overflow eager fallback (5 images = 20 tokens > max budget 16).
        overflow_batch = {"pixel_values": make_images(5, seed=37, as_5d=True)}
        eager_overflow = model.embed_multimodal(**overflow_batch)
        before = mgr.get_cumulative_stats()
        fallback_out = mgr.execute(overflow_batch)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 0
        assert after["graph_misses"] - before["graph_misses"] == 5
        for actual, ref in zip(fallback_out, eager_overflow):
            torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.016)

    # Dynamic FP8 encoder attention must disable CUDA graph capture.
    attn_layer = model.vision_model.vision_model.encoder.layers[0].self_attn.attn
    attn_layer._fp8_dynamic_scale = True
    try:
        assert model.get_encoder_cudagraph_config().modalities == []
    finally:
        attn_layer._fp8_dynamic_scale = False
    assert model.get_encoder_cudagraph_config().modalities == ["image"]

    # Missing vision/connector stage must disable CUDA graph capture.
    orig_connector = model.connector
    model.connector = StageMissingLayer("vision")  # type: ignore[assignment]
    try:
        assert model.get_encoder_cudagraph_config().modalities == []
    finally:
        model.connector = orig_connector

    # CPU-offloaded encoder/connector weights must disable CUDA graph capture.
    with gpu_sync_allowed():
        model.connector.proj.to("cpu")
    assert model.get_encoder_cudagraph_config().modalities == []


def _read_encoder_cg_stats(worker):
    manager = worker.model_runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    return manager.get_cumulative_stats()


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_colmodernvbert_encoder_cudagraph_e2e(
    colmodernvbert_model, vllm_runner, image_assets, monkeypatch
):
    """End-to-end token embeddings with encoder CUDA graphs match eager."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    img0 = image_assets[0].pil_image
    img1 = image_assets[1].pil_image
    # Use a distinct third image so single-image and 2-image batches both
    # execute the encoder (avoiding mm-cache reuse of img0 in the batch call).
    img2 = img0.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    single_inputs = colmodernvbert_model.get_inputs([""], images=[img0])
    batch_inputs = colmodernvbert_model.get_inputs(["", ""], images=[img1, img2])

    eager_single = colmodernvbert_model.token_embed(single_inputs)
    eager_batch = colmodernvbert_model.token_embed(batch_inputs)

    with vllm_runner(
        MODEL_NAME,
        runner="pooling",
        dtype=DTYPE,
        enforce_eager=False,
        gpu_memory_utilization=0.5,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": 0,
            "cudagraph_mm_encoder": True,
            "encoder_cudagraph_token_budgets": [256],
            "encoder_cudagraph_max_vision_items_per_batch": 4,
        },
    ) as cg_model:
        stats_before = cg_model.llm.collective_rpc(_read_encoder_cg_stats)[0]
        cg_single = cg_model.token_embed(single_inputs)
        cg_batch = cg_model.token_embed(batch_inputs)
        stats_after = cg_model.llm.collective_rpc(_read_encoder_cg_stats)[0]

    assert stats_after["graph_hits"] - stats_before["graph_hits"] == 3
    assert stats_after["graph_misses"] - stats_before["graph_misses"] == 0

    check_embeddings_close(
        embeddings_0_lst=eager_single[0].tolist(),
        embeddings_1_lst=cg_single[0].tolist(),
        name_0="eager_single",
        name_1="cudagraph_single",
    )
    for i in range(2):
        check_embeddings_close(
            embeddings_0_lst=eager_batch[i].tolist(),
            embeddings_1_lst=cg_batch[i].tolist(),
            name_0=f"eager_batch_{i}",
            name_1=f"cudagraph_batch_{i}",
        )
