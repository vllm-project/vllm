# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for M-RoPE position precision during multimodal pruning."""

from dataclasses import dataclass, field

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.models.cohere_compass import (
    CohereCompassForConditionalGeneration,
)
from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
)
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.multimodal.video_prune.evs import (
    compute_mrope_for_media,
    pack_mrope_positions,
    unpack_mrope_positions,
)
from vllm.multimodal.video_prune.evs import (
    compute_retention_mask as evs_compute_retention_mask,
)
from vllm.multimodal.video_prune.vidcom2 import (
    compute_retention_mask as vidcom2_compute_retention_mask,
)

IMAGE_TOKEN_ID = 999
VIDEO_TOKEN_ID = 888
VISION_START_TOKEN_ID = 777
VISION_END_TOKEN_ID = 778


@pytest.fixture(autouse=True, scope="module")
def _force_cpu_default_device():
    with torch.device("cpu"):
        yield


@dataclass(slots=True)
class _DummyVisionConfig:
    spatial_merge_size: int = 2
    tokens_per_second: float = 25.0


@dataclass(slots=True)
class _DummyConfig:
    image_token_id: int = IMAGE_TOKEN_ID
    video_token_id: int = VIDEO_TOKEN_ID
    vision_start_token_id: int = VISION_START_TOKEN_ID
    vision_end_token_id: int = VISION_END_TOKEN_ID
    vision_config: _DummyVisionConfig = field(default_factory=_DummyVisionConfig)


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + (ord(ch) % 50) for ch in text[:6]]


class _DummyVisual(nn.Module):
    def __init__(self, spatial_merge_size: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.spatial_merge_size = spatial_merge_size
        self.dtype = dtype


class _DummyLanguageModel(nn.Module):
    def __init__(self, hidden_size: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.dtype = dtype

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        vals = (input_ids.to(torch.float32).unsqueeze(-1) * 0.01).expand(
            -1, self.hidden_size
        )
        return vals.to(dtype=self.dtype).clone()


def _init_positions(prompt_len: int, prefix_len: int) -> torch.Tensor:
    positions = torch.zeros((3, prompt_len), dtype=torch.long)
    positions[:, :prefix_len] = (
        torch.arange(prefix_len, dtype=torch.long).unsqueeze(0).expand(3, -1)
    )
    return positions


def _make_model_stub(
    model_name: str,
    *,
    dtype: torch.dtype,
    pruning_method: str = "evs",
    pruning_rate: float = 0.5,
    spatial_merge_size: int = 2,
    tokens_per_second: float = 25.0,
    hidden_size: int = 8,
):
    cls_map = {
        "qwen3_vl": Qwen3VLForConditionalGeneration,
        "qwen2_5_vl": Qwen2_5_VLForConditionalGeneration,
        "cohere_compass": CohereCompassForConditionalGeneration,
    }
    cls = cls_map[model_name]
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.config = _DummyConfig(
        vision_config=_DummyVisionConfig(
            spatial_merge_size=spatial_merge_size,
            tokens_per_second=tokens_per_second,
        )
    )
    model.visual = _DummyVisual(spatial_merge_size=spatial_merge_size, dtype=dtype)
    model.is_multimodal_pruning_enabled = True
    if model_name in ("qwen3_vl", "qwen2_5_vl"):
        model.video_pruning_rate = pruning_rate
    if model_name == "qwen3_vl":
        model.language_model = _DummyLanguageModel(hidden_size=hidden_size, dtype=dtype)
        model._tokenizer = _DummyTokenizer()
        model.video_pruning_method = pruning_method
        model.use_deepstack = False
        model.deepstack_num_level = 0
        model.visual_dim = hidden_size
        model.multiscale_dim = 0
    return model


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64], ids=str
)
@pytest.mark.parametrize("num_channels", [4, 5])
def test_pack_unpack_mrope_positions(dtype: torch.dtype, num_channels: int) -> None:
    # Covers bf16 (256) / fp16 (2048) rounding thresholds, 0x7F81 (bf16 sNaN
    # bit-pattern if raw bitcasts were used), fp16 max (65504), and 2^32 - 1.
    values = [
        0,
        1,
        255,
        256,
        257,
        511,
        512,
        513,
        2047,
        2048,
        2049,
        32641,
        65504,
        65535,
        65536,
        1_000_000,
        16_777_215,
    ]
    if torch.finfo(dtype).bits < 32:
        values.append((1 << 32) - 1)

    base = torch.tensor(values, dtype=torch.long)
    positions = torch.stack(
        [torch.roll(base, shifts=c) for c in range(num_channels)], dim=1
    )
    hidden = torch.randn((len(values), 12), dtype=dtype)

    packed = pack_mrope_positions(positions, dtype)
    assert packed.dtype == dtype
    assert torch.isfinite(packed).all()

    cleaned, unpacked = unpack_mrope_positions(
        torch.cat([hidden, packed], dim=1), num_channels=num_channels
    )
    assert cleaned.dtype == dtype
    assert torch.equal(cleaned, hidden)
    assert unpacked.dtype == torch.long
    assert torch.equal(unpacked, positions.permute(1, 0))


def test_pack_unpack_edge_cases() -> None:
    empty_hidden = torch.empty((0, 8), dtype=torch.bfloat16)
    empty_pos = torch.empty((0, 5), dtype=torch.long)
    cleaned, unpacked = unpack_mrope_positions(
        torch.cat([empty_hidden, pack_mrope_positions(empty_pos, torch.bfloat16)], 1),
        num_channels=5,
    )
    assert cleaned.shape == (0, 8)
    assert unpacked.shape == (5, 0)
    assert unpacked.dtype == torch.long

    with pytest.raises(ValueError, match="Unsupported embedding dtype"):
        pack_mrope_positions(torch.zeros((2, 4), dtype=torch.long), torch.float8_e4m3fn)


@pytest.mark.parametrize("pruning_method", ["evs", "vidcom2"])
def test_qwen3_vl_video_pruning_mrope_precision(pruning_method: str) -> None:
    dtype = torch.bfloat16
    merge_size, num_frames, h, w, hidden_size = 2, 64, 8, 8, 8
    pruning_rate = 0.5
    model = _make_model_stub(
        "qwen3_vl",
        dtype=dtype,
        pruning_method=pruning_method,
        pruning_rate=pruning_rate,
        spatial_merge_size=merge_size,
        hidden_size=hidden_size,
    )

    tokens_per_frame = (h // merge_size) * (w // merge_size)
    timestamps = [0.5 * i for i in range(num_frames)]
    raw_video = torch.randn(
        (num_frames * tokens_per_frame, hidden_size),
        dtype=dtype,
        generator=torch.Generator().manual_seed(1234),
    )
    mm_out = model.embed_multimodal(
        video_embeds=raw_video,
        video_grid_thw=torch.tensor([[num_frames, h, w]]),
        timestamps=[timestamps],
    )
    assert mm_out is not None and len(mm_out) == 1 and mm_out[0].dtype == dtype

    mask_fn = (
        vidcom2_compute_retention_mask
        if pruning_method == "vidcom2"
        else evs_compute_retention_mask
    )
    retention_mask = mask_fn(
        raw_video, (num_frames, h, w), spatial_merge_size=merge_size, q=pruning_rate
    )
    num_retained = int(retention_mask.sum().item())

    def _video_repl(tpf_per_frame: list[int]) -> list[int]:
        return Qwen3VLMultiModalProcessor.get_video_repl(
            tokens_per_frame=tpf_per_frame,
            timestamps=timestamps,
            tokenizer=model._tokenizer,
            vision_start_token_id=VISION_START_TOKEN_ID,
            vision_end_token_id=VISION_END_TOKEN_ID,
            video_token_id=VIDEO_TOKEN_ID,
        ).full

    repl_pruned = _video_repl([num_retained] + [0] * (num_frames - 1))
    prefix, suffix = [1, 2, 3, 4, 5], [6, 7, 8, 9]
    prompt_ids = prefix + repl_pruned + suffix

    cleaned_mm, actual_pos, actual_delta = model.recompute_mrope_positions(
        input_ids=prompt_ids,
        multimodal_embeddings=mm_out,
        mrope_positions=_init_positions(len(prompt_ids), len(prefix)),
        num_computed_tokens=0,
    )
    assert cleaned_mm[0].shape == (len(repl_pruned), hidden_size)
    assert cleaned_mm[0].dtype == dtype

    repl_unpruned = _video_repl([tokens_per_frame] * num_frames)
    unpruned_prompt = prefix + repl_unpruned + suffix
    mm_feature = MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {
                "video_grid_thw": MultiModalFieldElem(
                    data=torch.tensor([num_frames, h, w]), field=None
                )
            }
        ),
        modality="video",
        identifier="DUMMY",
        mm_position=PlaceholderRange(offset=len(prefix), length=len(repl_unpruned)),
    )
    gt_unpruned, _ = model.get_mrope_input_positions(unpruned_prompt, [mm_feature])

    unpruned_tensor = torch.tensor(unpruned_prompt, dtype=torch.long)
    keep = torch.ones_like(unpruned_tensor, dtype=torch.bool)
    keep[unpruned_tensor == VIDEO_TOKEN_ID] = retention_mask

    expected_pos = gt_unpruned[:, keep]
    assert expected_pos.max().item() > 512
    assert torch.equal(actual_pos, expected_pos)
    assert actual_delta == int(expected_pos.max().item() + 1 - len(prompt_ids))


@pytest.mark.parametrize("model_name", ["qwen3_vl", "qwen2_5_vl", "cohere_compass"])
def test_high_res_image_mrope_precision(model_name: str) -> None:
    # After 2x2 merge, grid is 1 x 259: w_index includes 257 (odd > 256) and
    # llm_grid_w = 259 (odd > 256), both of which round in raw bfloat16.
    dtype = torch.bfloat16
    merge_size, grid_t, grid_h, grid_w = 2, 1, 2, 518
    llm_w = grid_w // merge_size
    num_tokens = (grid_h // merge_size) * llm_w
    raw_image = torch.randn((num_tokens, 8), dtype=dtype)

    prefix, suffix = [1, 2, 3], [4, 5, 6]
    prompt_ids = (
        prefix
        + [VISION_START_TOKEN_ID]
        + [IMAGE_TOKEN_ID] * num_tokens
        + [VISION_END_TOKEN_ID]
        + suffix
    )
    base = len(prefix) + 1

    model = _make_model_stub(model_name, dtype=dtype, spatial_merge_size=merge_size)
    mm_out = model.embed_multimodal(
        image_embeds=raw_image,
        image_grid_thw=torch.tensor([[grid_t, grid_h, grid_w]]),
    )
    cleaned, actual_pos, _ = model.recompute_mrope_positions(
        input_ids=prompt_ids,
        multimodal_embeddings=mm_out,
        mrope_positions=_init_positions(len(prompt_ids), base),
        num_computed_tokens=0,
    )
    assert torch.equal(cleaned[0], raw_image)

    gt_media = compute_mrope_for_media(
        torch.tensor([grid_t, grid_h, grid_w]), merge_size
    )
    assert torch.equal(
        actual_pos[:, base : base + num_tokens], gt_media[:, :3].permute(1, 0) + base
    )
    expected_tail = torch.arange(
        llm_w + base, llm_w + base + 1 + len(suffix), dtype=torch.long
    ).expand(3, -1)
    assert torch.equal(actual_pos[:, base + num_tokens :], expected_tail)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=str)
def test_qwen2_5_vl_video_evs_mrope_precision(dtype: torch.dtype) -> None:
    # tokens_per_second=35 with second_per_grid_ts=1 produces odd t_index
    # values up to 63 * 35 = 2205 (> 2048), exercising rounding in both bf16
    # and fp16.
    merge_size, tokens_per_second = 2, 35.0
    num_frames, h, w = 64, 4, 8
    pruning_rate = 0.25
    model = _make_model_stub(
        "qwen2_5_vl",
        dtype=dtype,
        pruning_rate=pruning_rate,
        spatial_merge_size=merge_size,
        tokens_per_second=tokens_per_second,
    )

    tpf = (h // merge_size) * (w // merge_size)
    raw_video = torch.randn(
        (num_frames * tpf, 8),
        dtype=dtype,
        generator=torch.Generator().manual_seed(99),
    )
    mm_video = model.embed_multimodal(
        video_embeds=raw_video,
        video_grid_thw=torch.tensor([[num_frames, h, w]]),
        second_per_grid_ts=torch.tensor([1.0]),
    )
    retention_mask = evs_compute_retention_mask(
        raw_video, (num_frames, h, w), spatial_merge_size=merge_size, q=pruning_rate
    )
    num_retained = int(retention_mask.sum().item())

    prefix, suffix = [1, 2, 3], [4, 5, 6]
    prompt_ids = (
        prefix
        + [VISION_START_TOKEN_ID]
        + [VIDEO_TOKEN_ID] * num_retained
        + [VISION_END_TOKEN_ID]
        + suffix
    )
    base = len(prefix) + 1
    cleaned, actual_pos, actual_delta = model.recompute_mrope_positions(
        input_ids=prompt_ids,
        multimodal_embeddings=mm_video,
        mrope_positions=_init_positions(len(prompt_ids), base),
        num_computed_tokens=0,
    )
    assert torch.equal(cleaned[0], raw_video[retention_mask])

    gt_media = compute_mrope_for_media(
        torch.tensor([num_frames, h, w]),
        merge_size,
        tokens_per_second=tokens_per_second,
        video_second_per_grid=1,
    )[retention_mask]
    # Ensure odd t_index values > 2048 are actually exercised.
    assert ((gt_media[:, 0] > 2048) & (gt_media[:, 0] % 2 == 1)).any()
    assert torch.equal(
        actual_pos[:, base : base + num_retained],
        gt_media[:, :3].permute(1, 0) + base,
    )
    offset = int(gt_media[0, 3].item() + base)
    expected_tail = torch.arange(
        offset, offset + 1 + len(suffix), dtype=torch.long
    ).expand(3, -1)
    assert torch.equal(actual_pos[:, base + num_retained :], expected_tail)
    assert actual_delta == int(actual_pos.max().item() + 1 - len(prompt_ids))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=str)
def test_cuda_pack_unpack_no_host_sync(dtype: torch.dtype) -> None:
    device = torch.device("cuda")
    t_col = torch.arange(4096, device=device, dtype=torch.long) * 10
    positions = torch.stack(
        [t_col, t_col % 513, t_col % 777, t_col & 1, (t_col >> 1) & 1], dim=1
    )
    hidden = torch.randn((4096, 16), device=device, dtype=dtype)

    torch.cuda.synchronize()
    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        combined = torch.cat([hidden, pack_mrope_positions(positions, dtype)], dim=1)
        cleaned, unpacked = unpack_mrope_positions(combined, num_channels=5)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    assert torch.equal(cleaned, hidden)
    assert torch.equal(unpacked, positions.permute(1, 0))
