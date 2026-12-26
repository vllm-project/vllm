# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SiglipEmbeddingModel ViT encoder CUDA graph capture and replay."""

import json

import pytest
import torch
from PIL import Image

from vllm.platforms import current_platform

from ...utils import check_embeddings_close

MODEL_NAME = "google/siglip-base-patch16-224"


def _read_encoder_cg_stats(worker):
    manager = worker.model_runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    return {
        "stats": manager.get_cumulative_stats(),
        "path_token_budgets": dict(manager.path_token_budgets),
        "max_batch_size": manager.max_batch_size,
        "out_hidden_size": manager.config.out_hidden_size,
    }


def _write_tiny_siglip_config(
    cfg_dir,
    *,
    vision_use_head: bool = True,
) -> None:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "siglip",
                "architectures": ["SiglipModel"],
                "text_config": {
                    "model_type": "siglip_text_model",
                    "vocab_size": 32000,
                    "hidden_size": 128,
                    "projection_size": 128,
                    "intermediate_size": 256,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "max_position_embeddings": 64,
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
                    "vision_use_head": vision_use_head,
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


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
@pytest.mark.parametrize("mm_device_do_normalize", [False, True])
@pytest.mark.parametrize(
    ("dtype_str", "dtype"),
    [
        pytest.param("bfloat16", torch.bfloat16, id="bf16"),
        pytest.param("float", torch.float32, id="fp32"),
    ],
)
def test_siglip_encoder_cudagraph_manager(
    dist_init, tmp_path, mm_device_do_normalize, dtype_str, dtype
):
    """Verify SiglipEmbeddingModel encoder graph capture, exact-multiple
    replay, buffer isolation, eager fallback, and safety guards."""
    from vllm.config import CompilationConfig, ModelConfig, VllmConfig
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.model_executor.models.interfaces import supports_encoder_cudagraph
    from vllm.model_executor.models.siglip import SiglipEmbeddingModel
    from vllm.model_executor.models.utils import StageMissingLayer
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / f"siglip_tiny_{dtype_str}_{int(mm_device_do_normalize)}"
    _write_tiny_siglip_config(cfg_dir, vision_use_head=True)

    device = torch.device(current_platform.device_type, 0)
    model_cfg = ModelConfig(
        str(cfg_dir),
        runner="pooling",
        dtype=dtype_str,
        max_model_len=64,
        skip_tokenizer_init=True,
    )
    assert model_cfg.multimodal_config is not None
    model_cfg.multimodal_config.mm_device_do_normalize = mm_device_do_normalize
    vllm_cfg = VllmConfig(
        model_config=model_cfg,
        compilation_config=CompilationConfig(
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=[4],
            encoder_cudagraph_max_vision_items_per_batch=4,
        ),
    )

    with set_default_torch_dtype(dtype):
        model = initialize_model(vllm_cfg)
        assert isinstance(model, SiglipEmbeddingModel)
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
    assert cg_cfg.out_hidden_size == 128
    assert cg_cfg.paths["default"].min_token_budget == 1
    assert cg_cfg.eager_fallback_fast_path is True
    assert model.get_max_frames_per_video() == 0
    min_b, max_b = model.get_encoder_cudagraph_budget_range(vllm_cfg)
    assert min_b == 1
    assert max_b >= min_b

    mgr = EncoderCudaGraphManager(
        vllm_config=vllm_cfg, device=device, dtype=dtype, model=model
    )
    assert mgr.path_token_budgets["default"] == [1, 2, 3, 4]

    with graph_capture(device=device):
        mgr.capture(graph_pool=current_platform.graph_pool_handle())
        torch.accelerator.synchronize()

    expected_in_dtype = torch.uint8 if mm_device_do_normalize else dtype
    assert (
        mgr.budget_graphs["default"][4].input_buffers["pixel_values"].dtype
        == expected_in_dtype
    )

    def make_images(batch_size: int, seed: int) -> torch.Tensor:
        gen = torch.Generator(device=device).manual_seed(seed)
        shape = (batch_size, 3, 64, 64)
        if mm_device_do_normalize:
            return torch.randint(
                0, 256, shape, generator=gen, device=device, dtype=torch.uint8
            )
        return torch.randn(shape, generator=gen, device=device, dtype=dtype)

    tol = 1e-3 if dtype == torch.float32 else 0.016

    with torch.inference_mode():
        # bs=1 -> hits budget 1.
        batch_1 = {"pixel_values": make_images(1, seed=11)}
        specs_1 = model.get_encoder_cudagraph_item_specs(batch_1)
        assert [(s.input_size, s.output_tokens) for s in specs_1] == [(16, 1)]
        eager_1 = model.embed_multimodal(**batch_1)
        before = mgr.get_cumulative_stats()
        cg_1 = mgr.execute(batch_1)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 1
        assert after["graph_misses"] - before["graph_misses"] == 0
        for actual, ref in zip(cg_1, eager_1):
            torch.testing.assert_close(actual, ref, rtol=tol, atol=tol)
        saved_1 = [t.clone() for t in cg_1]

        # bs=3 -> hits budget 3; also exercise select_encoder_cudagraph_items.
        batch_3 = {"pixel_values": make_images(3, seed=23)}
        assert (
            model.select_encoder_cudagraph_items(batch_3, [])["pixel_values"].shape[0]
            == 0
        )
        assert (
            model.select_encoder_cudagraph_items(batch_3, [0, 1, 2])["pixel_values"]
            is batch_3["pixel_values"]
        )
        subset = model.select_encoder_cudagraph_items(batch_3, [2, 0])["pixel_values"]
        torch.testing.assert_close(subset[0], batch_3["pixel_values"][2])
        torch.testing.assert_close(subset[1], batch_3["pixel_values"][0])

        eager_3 = model.embed_multimodal(**batch_3)
        before = mgr.get_cumulative_stats()
        cg_3 = mgr.execute(batch_3)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 3
        assert after["graph_misses"] - before["graph_misses"] == 0
        for actual, ref in zip(cg_3, eager_3):
            torch.testing.assert_close(actual, ref, rtol=tol, atol=tol)

        # Replay of batch_3 must not mutate previously returned batch_1 outputs.
        for prev, snap in zip(cg_1, saved_1):
            torch.testing.assert_close(prev, snap, rtol=0.0, atol=0.0)

        # Oversized batch (bs=5 > max_batch_size=4) falls back eagerly.
        overflow = {"pixel_values": make_images(5, seed=37)}
        eager_overflow = model.embed_multimodal(**overflow)
        before = mgr.get_cumulative_stats()
        cg_overflow = mgr.execute(overflow)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 0
        assert after["graph_misses"] - before["graph_misses"] == 5
        for actual, ref in zip(cg_overflow, eager_overflow):
            torch.testing.assert_close(actual, ref, rtol=tol, atol=tol)

        # Recovery after eager fallback hits graph cleanly with fresh inputs.
        batch_2 = {"pixel_values": make_images(2, seed=41)}
        eager_2 = model.embed_multimodal(**batch_2)
        before = mgr.get_cumulative_stats()
        cg_2 = mgr.execute(batch_2)
        after = mgr.get_cumulative_stats()
        assert after["graph_hits"] - before["graph_hits"] == 2
        assert after["graph_misses"] - before["graph_misses"] == 0
        for actual, ref in zip(cg_2, eager_2):
            torch.testing.assert_close(actual, ref, rtol=tol, atol=tol)

    # Dynamic FP8 encoder attention must disable CUDA graph capture.
    attn_layer = model.vision_model.encoder.layers[0].self_attn.attn
    attn_layer._fp8_dynamic_scale = True
    try:
        assert model.get_encoder_cudagraph_config().modalities == []
    finally:
        attn_layer._fp8_dynamic_scale = False
    assert model.get_encoder_cudagraph_config().modalities == ["image"]

    # Non-SiglipVisionTransformer (e.g. NaFlex subclass or StageMissingLayer)
    # must disable CUDA graph capture cleanly even through manager init.
    orig_vision = model.vision_model
    model.vision_model = StageMissingLayer("vision")
    try:
        assert model.get_encoder_cudagraph_config().modalities == []
    finally:
        model.vision_model = orig_vision

    # CPU-offloaded encoder weights must disable CUDA graph capture.
    with gpu_sync_allowed():
        model.vision_model.post_layernorm.to("cpu")  # type: ignore[union-attr]
    assert model.get_encoder_cudagraph_config().modalities == []


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_siglip2_naflex_disables_encoder_cudagraph(dist_init, tmp_path):
    """Verify Siglip2EmbeddingModel (NaFlex subclass without fixed image_size)
    cleanly disables encoder CUDA graphs through EncoderCudaGraphManager."""
    from vllm.config import CompilationConfig, ModelConfig, VllmConfig
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.model_executor.models.siglip2 import Siglip2EmbeddingModel
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / "siglip2_naflex_tiny"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "siglip2",
                "architectures": ["Siglip2Model"],
                "text_config": {
                    "model_type": "siglip2_text_model",
                    "vocab_size": 32000,
                    "hidden_size": 128,
                    "projection_size": 128,
                    "intermediate_size": 256,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "max_position_embeddings": 64,
                },
                "vision_config": {
                    "model_type": "siglip2_vision_model",
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_attention_heads": 4,
                    "num_hidden_layers": 1,
                    "patch_size": 16,
                    "num_channels": 3,
                    "num_patches": 64,
                },
            }
        )
    )
    device = torch.device(current_platform.device_type, 0)
    dtype = torch.bfloat16
    model_cfg = ModelConfig(
        str(cfg_dir),
        runner="pooling",
        dtype="bfloat16",
        max_model_len=64,
        skip_tokenizer_init=True,
    )
    assert model_cfg.multimodal_config is not None
    model_cfg.multimodal_config.mm_device_do_normalize = False
    vllm_cfg = VllmConfig(
        model_config=model_cfg,
        compilation_config=CompilationConfig(cudagraph_mm_encoder=True),
    )
    with set_default_torch_dtype(dtype):
        model = initialize_model(vllm_cfg)
        assert isinstance(model, Siglip2EmbeddingModel)
        model = model.to(device).eval()

    mgr = EncoderCudaGraphManager(
        vllm_config=vllm_cfg, device=device, dtype=dtype, model=model
    )
    assert mgr.config.modalities == []
    with graph_capture(device=device):
        mgr.capture(graph_pool=current_platform.graph_pool_handle())
    assert not mgr.is_captured()


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
def test_siglip_encoder_cudagraph_no_head_mean_pooling(dist_init, tmp_path):
    """Verify SiglipEmbeddingModel with vision_use_head=False and MEAN pooling
    captures full patch-token budgets and matches eager outputs."""
    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        PoolerConfig,
        VllmConfig,
    )
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.model_executor.models.siglip import SiglipEmbeddingModel
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    cfg_dir = tmp_path / "siglip_tiny_no_head"
    _write_tiny_siglip_config(cfg_dir, vision_use_head=False)

    device = torch.device(current_platform.device_type, 0)
    dtype = torch.bfloat16
    model_cfg = ModelConfig(
        str(cfg_dir),
        runner="pooling",
        dtype="bfloat16",
        max_model_len=64,
        skip_tokenizer_init=True,
        pooler_config=PoolerConfig(seq_pooling_type="MEAN"),
    )
    assert model_cfg.multimodal_config is not None
    model_cfg.multimodal_config.mm_device_do_normalize = False
    # 64/16 = 4 -> 16 patch tokens per image; budget=32 covers 1 and 2 images.
    vllm_cfg = VllmConfig(
        model_config=model_cfg,
        compilation_config=CompilationConfig(
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=[32],
            encoder_cudagraph_max_vision_items_per_batch=2,
        ),
    )

    with set_default_torch_dtype(dtype):
        model = initialize_model(vllm_cfg)
        assert isinstance(model, SiglipEmbeddingModel)
        model = model.to(device).eval()

    torch.manual_seed(0)
    for name, param in model.named_parameters():
        if "norm" in name and param.ndim == 1:
            param.data.zero_() if "bias" in name else param.data.fill_(1.0)
        else:
            param.data.normal_(std=0.05)

    cg_cfg = model.get_encoder_cudagraph_config()
    assert cg_cfg.modalities == ["image"]
    assert cg_cfg.paths["default"].min_token_budget == 16

    mgr = EncoderCudaGraphManager(
        vllm_config=vllm_cfg, device=device, dtype=dtype, model=model
    )
    assert mgr.path_token_budgets["default"] == [16, 32]

    with graph_capture(device=device):
        mgr.capture(graph_pool=current_platform.graph_pool_handle())
        torch.accelerator.synchronize()

    gen = torch.Generator(device=device).manual_seed(7)
    pv = torch.randn((2, 3, 64, 64), generator=gen, device=device, dtype=dtype)
    with torch.inference_mode():
        ref = model.embed_multimodal(pixel_values=pv)
        out = mgr.execute({"pixel_values": pv})
        assert len(out) == 2
        for actual, expected in zip(out, ref):
            assert actual.shape == (16, 128)
            torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.016)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Skip if not cuda or rocm"
)
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_siglip_encoder_cudagraph_e2e(
    vllm_runner, image_assets, monkeypatch, mm_device_do_normalize
):
    """End-to-end SigLIP image, batch, text, and mixed embeddings with
    encoder CUDA graphs match eager execution."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    img0 = image_assets[0].pil_image
    img1 = image_assets[1].pil_image
    # Distinct third image avoids mm-cache reuse between single and batch calls.
    img2 = img0.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    text_prompt = "a photo of a stop sign"

    with vllm_runner(
        MODEL_NAME,
        runner="pooling",
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=64,
        gpu_memory_utilization=0.4,
        mm_device_do_normalize=mm_device_do_normalize,
    ) as eager_model:
        eager_single = eager_model.embed([""], images=[img0])
        eager_batch = eager_model.embed(["", ""], images=[img1, img2])
        eager_mixed = eager_model.embed(
            [text_prompt, ""],
            images=[None, img0],
            tokenization_kwargs={"padding": "max_length", "max_length": 64},
        )

    with vllm_runner(
        MODEL_NAME,
        runner="pooling",
        dtype="bfloat16",
        enforce_eager=False,
        max_model_len=64,
        gpu_memory_utilization=0.4,
        mm_device_do_normalize=mm_device_do_normalize,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": 0,
            "cudagraph_mm_encoder": True,
            "encoder_cudagraph_token_budgets": [4],
            "encoder_cudagraph_max_vision_items_per_batch": 4,
        },
    ) as cg_model:
        before = cg_model.llm.collective_rpc(_read_encoder_cg_stats)[0]
        assert before["path_token_budgets"]["default"] == [1, 2, 3, 4]
        cg_single = cg_model.embed([""], images=[img0])
        cg_batch = cg_model.embed(["", ""], images=[img1, img2])
        cg_mixed = cg_model.embed(
            [text_prompt, ""],
            images=[None, img0],
            tokenization_kwargs={"padding": "max_length", "max_length": 64},
        )
        after = cg_model.llm.collective_rpc(_read_encoder_cg_stats)[0]

    assert after["stats"]["graph_hits"] - before["stats"]["graph_hits"] >= 3
    assert after["stats"]["graph_misses"] - before["stats"]["graph_misses"] == 0

    check_embeddings_close(
        embeddings_0_lst=eager_single,
        embeddings_1_lst=cg_single,
        name_0="eager_single",
        name_1="cudagraph_single",
    )
    check_embeddings_close(
        embeddings_0_lst=eager_batch,
        embeddings_1_lst=cg_batch,
        name_0="eager_batch",
        name_1="cudagraph_batch",
    )
    check_embeddings_close(
        embeddings_0_lst=eager_mixed,
        embeddings_1_lst=cg_mixed,
        name_0="eager_mixed",
        name_1="cudagraph_mixed",
    )
