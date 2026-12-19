# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Encoder CUDA graph parity and backend-guard tests for PaddleOCR-VL."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.paddleocr_vl.configuration_paddleocr_vl import (
    PaddleOCRVLConfig,
)

from vllm.config import MultiModalConfig, get_current_vllm_config
from vllm.model_executor.models.paddleocr_vl import (
    PaddleOCRVLForConditionalGeneration,
    Projector,
    SiglipVisionModel,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Vision rotary embeddings and CUDA graphs require CUDA or ROCm.",
)

DEVICE = torch.device("cuda")
DTYPE = torch.float32
PATCH_SIZE = 14
MAX_BATCH_SIZE = 4

BATCH_SMALL = [(1, 2, 2), (1, 4, 2)]
BATCH_MIXED = [(1, 4, 6), (1, 8, 4), (1, 2, 2)]
BATCH_FULL = [(1, 10, 8), (1, 4, 4), (1, 2, 6), (1, 2, 2)]


@pytest.fixture
def make_model(dist_init):
    """Build a tiny random PaddleOCR-VL vision tower and projector."""

    def _make(
        attn_backend: AttentionBackendEnum | None = None,
    ) -> PaddleOCRVLForConditionalGeneration:
        config = PaddleOCRVLConfig(
            vision_config=dict(
                hidden_size=64,
                intermediate_size=128,
                num_attention_heads=4,
                num_hidden_layers=2,
                image_size=56,
                patch_size=PATCH_SIZE,
            ),
            text_config=dict(hidden_size=32),
        )
        vllm_config = get_current_vllm_config()
        old_model_config = vllm_config.model_config
        if attn_backend is not None:
            vllm_config.model_config = SimpleNamespace(
                multimodal_config=MultiModalConfig(mm_encoder_attn_backend=attn_backend)
            )
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(DTYPE)
        try:
            with torch.device(DEVICE):
                model = object.__new__(PaddleOCRVLForConditionalGeneration)
                torch.nn.Module.__init__(model)
                model.config = config
                model.visual = SiglipVisionModel(config.vision_config)
                model.mlp_AR = Projector(config.text_config, config.vision_config)
        finally:
            torch.set_default_dtype(old_dtype)
            vllm_config.model_config = old_model_config

        if attn_backend is not None:
            assert model.visual.vision_model.encoder.attn_backend == attn_backend

        torch.manual_seed(0)
        for param in model.parameters():
            torch.nn.init.normal_(param, std=0.05)
        return model.eval()

    return _make


def _make_mm_kwargs(grids: list[tuple[int, int, int]]) -> dict[str, torch.Tensor]:
    num_patches = sum(t * h * w for t, h, w in grids)
    return {
        "pixel_values": torch.randn(
            num_patches, 3, PATCH_SIZE, PATCH_SIZE, device=DEVICE, dtype=DTYPE
        ),
        "image_grid_thw": torch.tensor(grids, dtype=torch.long),
    }


def _copy_replay_into_capture_buffers(
    buffers: dict[str, torch.Tensor], replay: dict[str, torch.Tensor | None]
) -> None:
    for key, buf in buffers.items():
        src = replay.get(key)
        if src is None:
            continue
        if src.ndim == 0:
            buf.copy_(src)
        else:
            EncoderCudaGraphManager._copy_padded_buffer(buf, src)


@pytest.mark.parametrize("grids", [BATCH_SMALL, BATCH_MIXED, BATCH_FULL])
@torch.inference_mode()
def test_cudagraph_forward_matches_eager(make_model, grids):
    """Graph forward on precomputed buffers matches eager ViT + Projector."""
    model = make_model()
    torch.manual_seed(1)
    mm_kwargs = _make_mm_kwargs(grids)

    eager = model.encoder_eager_forward(mm_kwargs)
    replay = model.prepare_encoder_cudagraph_replay_buffers(
        mm_kwargs, MAX_BATCH_SIZE, MAX_BATCH_SIZE
    ).values
    graph = model.encoder_cudagraph_forward(dict(replay))

    num_tokens = sum(t * (h // 2) * (w // 2) for t, h, w in grids)
    assert eager.shape == (num_tokens, model.config.get_text_config().hidden_size)
    torch.testing.assert_close(graph, eager, atol=1e-4, rtol=1e-4)


@torch.inference_mode()
def test_padded_capture_replay_matches_eager(make_model):
    """Captured graph padded to a larger budget replays smaller batches cleanly."""
    model = make_model(AttentionBackendEnum.TRITON_ATTN)
    token_budget = 64
    capture = model.prepare_encoder_cudagraph_capture_inputs(
        token_budget, MAX_BATCH_SIZE, MAX_BATCH_SIZE, DEVICE, DTYPE
    ).values
    buffers = dict(capture)

    model.encoder_cudagraph_forward(dict(buffers))
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = model.encoder_cudagraph_forward(dict(buffers))
    assert output.shape[0] == token_budget

    torch.manual_seed(1)
    for grids in (BATCH_MIXED, BATCH_FULL):
        mm_kwargs = _make_mm_kwargs(grids)
        eager = model.encoder_eager_forward(mm_kwargs)
        replay = model.prepare_encoder_cudagraph_replay_buffers(
            mm_kwargs, MAX_BATCH_SIZE, MAX_BATCH_SIZE
        ).values
        _copy_replay_into_capture_buffers(buffers, replay)
        graph.replay()
        torch.testing.assert_close(
            output[: eager.shape[0]], eager, atol=1e-4, rtol=1e-4
        )


def test_unsupported_attn_backend_raises(make_model):
    """Non-capturable ViT attention backends raise a clear ValueError."""
    model = make_model(AttentionBackendEnum.TORCH_SDPA)
    with pytest.raises(ValueError, match="cudagraph_mm_encoder is not supported"):
        model.get_encoder_cudagraph_config()


@torch.inference_mode()
def test_budget_overflow_fallback_and_continuous_replay(make_model):
    """Manager hits graph on continuous small replays and falls back on overflow."""
    model = make_model(AttentionBackendEnum.TRITON_ATTN)
    mock_cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(
            encoder_cudagraph_token_budgets=[16],
            encoder_cudagraph_max_vision_items_per_batch=MAX_BATCH_SIZE,
            encoder_cudagraph_max_frames_per_batch=None,
            encoder_cudagraph_max_token_budget=16,
        ),
        model_config=SimpleNamespace(
            multimodal_config=SimpleNamespace(
                mm_encoder_tp_mode="replicate",
                get_limit_per_prompt=lambda _mod: 0,
            )
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    mgr = EncoderCudaGraphManager(mock_cfg, DEVICE, DTYPE, model)
    capture_stream = torch.cuda.Stream()
    with torch.cuda.stream(capture_stream):
        mgr.capture(torch.cuda.graphs.graph_pool_handle())
    capture_stream.synchronize()
    assert mgr.is_captured()

    # Continuous replays within budget [16] must hit the captured graph.
    for seed in (10, 11):
        torch.manual_seed(seed)
        mm_small = _make_mm_kwargs(BATCH_SMALL)
        eager = model.encoder_eager_forward(mm_small)
        out = torch.cat(mgr.execute(mm_small), dim=0)
        torch.testing.assert_close(out, eager, atol=1e-4, rtol=1e-4)
    assert mgr.graph_hits == 2 * len(BATCH_SMALL)
    assert mgr.graph_misses == 0

    # Batch exceeding max budget [16] (30 tokens) must fall back cleanly to eager.
    torch.manual_seed(12)
    mm_big = _make_mm_kwargs(BATCH_FULL)
    eager_big = model.encoder_eager_forward(mm_big)
    out_big = torch.cat(mgr.execute(mm_big), dim=0)
    torch.testing.assert_close(out_big, eager_big, atol=1e-4, rtol=1e-4)
    assert mgr.graph_misses == len(BATCH_FULL)

