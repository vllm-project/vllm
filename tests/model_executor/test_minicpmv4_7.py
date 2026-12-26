# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.models.minicpmv4_6 import _stack_vit_merger_qkv
from vllm.model_executor.models.minicpmv4_7 import (
    MiniCPMV4_7MultiModalProcessor,
    _compute_canvas_single,
    build_image_bounds,
    canvas_rope_delta,
)

pytestmark = pytest.mark.skip_global_cleanup


def test_canvas_mrope_sizes_survive_prefix_cache_stripping():
    """A cached image must keep `tgt_sizes`, or canvas M-RoPE falls back.

    `strip_covered_mm_data` drops the payload of a prefix-cache-covered item and
    keeps only CPU-side metadata. Canvas M-RoPE places slices from `tgt_sizes`,
    so 4.7 marks it `keep_on_cpu`; the shared 4.6 config does too, so that the
    vision tower reads it without a device sync.
    """
    from vllm.model_executor.models.minicpmv4_6 import _minicpmv4_6_field_config

    shared = _minicpmv4_6_field_config({})
    assert shared["tgt_sizes"].field.keep_on_cpu is True
    assert shared["video_tgt_sizes"].field.keep_on_cpu is True

    processor = MiniCPMV4_7MultiModalProcessor.__new__(MiniCPMV4_7MultiModalProcessor)
    fields = processor._get_mm_fields_config({}, {})

    assert fields["tgt_sizes"].field.keep_on_cpu is True
    assert fields["video_tgt_sizes"].field.keep_on_cpu is True
    # Other fields keep their previous setting.
    assert fields["pixel_values"].field.keep_on_cpu is False
    assert fields["video_image_sizes"].field.keep_on_cpu is True


def test_modality_mm_kwargs_resolution():
    """Flat keys reach both modalities; scopes stay scoped, and win on conflict.

    `_merge_and_resolve_mm_processor_kwargs` routes a flat key into every scope
    whose HF processor declares it, so reading is a plain scope lookup. The
    routing itself is upstream's, tested here against the MiniCPM-V schema to
    pin the precedence rule (`scoped > flat`).
    """
    from vllm.model_executor.models.minicpmv4_6 import (
        _flat_processor_kwargs,
        _scoped_mm_kwarg,
    )
    from vllm.multimodal.processing.context import _resolve_mm_processor_kwargs

    # What MiniCPMV4_6{Image,Video}ProcessorKwargs declare.
    processor_keys = {"downsample_mode", "max_slice_nums"}
    schema = {
        "text_kwargs": set(),
        "images_kwargs": set(processor_keys),
        "videos_kwargs": set(processor_keys),
        "audio_kwargs": set(),
    }

    def read(mm_kwargs, modality, key):
        merged = _resolve_mm_processor_kwargs(dict(mm_kwargs), schema)
        return _scoped_mm_kwarg(merged, modality, key)

    assert read({}, "image", "downsample_mode") is None
    # A flat key is routed into both scopes.
    assert read({"downsample_mode": "4x"}, "image", "downsample_mode") == "4x"
    assert read({"downsample_mode": "4x"}, "video", "downsample_mode") == "4x"
    # A scoped key stays in its scope.
    assert (
        read({"images_kwargs": {"downsample_mode": "16x"}}, "image", "downsample_mode")
        == "16x"
    )
    assert (
        read({"images_kwargs": {"downsample_mode": "16x"}}, "video", "downsample_mode")
        is None
    )
    videos_only = {"videos_kwargs": {"max_slice_nums": 1}}
    assert read(videos_only, "video", "max_slice_nums") == 1
    # Scoped to videos, so image must not see it.
    assert read(videos_only, "image", "max_slice_nums") is None
    # An explicit scope wins over the flat key it is merged with.
    assert (
        read(
            {"downsample_mode": "16x", "images_kwargs": {"downsample_mode": "4x"}},
            "image",
            "downsample_mode",
        )
        == "4x"
    )
    # A non-mapping scope is ignored rather than raising.
    assert read({"images_kwargs": None}, "image", "downsample_mode") is None

    # `_flat_processor_kwargs` drops the scoped keys and pins the mode.
    flat = _flat_processor_kwargs(
        {
            "downsample_mode": "4x",
            "images_kwargs": {"a": 1},
            "videos_kwargs": {"b": 2},
            "audio_kwargs": {"c": 3},
        },
        "16x",
    )
    assert flat == {"downsample_mode": "16x"}


def test_vit_merger_qkv_is_stacked_before_load():
    mapped = list(
        _stack_vit_merger_qkv(
            [
                (
                    "model.vision_tower.vit_merger.self_attn.q_proj.weight",
                    torch.zeros(1),
                ),
                (
                    "model.vision_tower.vit_merger.self_attn.k_proj.weight",
                    torch.zeros(1),
                ),
                (
                    "model.vision_tower.vit_merger.self_attn.v_proj.weight",
                    torch.zeros(1),
                ),
                ("vit_merger.self_attn.qkv_proj.weight", torch.zeros(1)),
            ]
        )
    )
    names = [name for name, _ in mapped]
    shards = [getattr(tensor, "shard_id", None) for _, tensor in mapped]
    assert names == [
        "model.vision_tower.vit_merger.self_attn.qkv_proj.weight",
        "model.vision_tower.vit_merger.self_attn.qkv_proj.weight",
        "model.vision_tower.vit_merger.self_attn.qkv_proj.weight",
        "vit_merger.self_attn.qkv_proj.weight",
    ]
    assert shards == ["q", "k", "v", None]


# Canvas M-RoPE goldens, cross-checked against the reference implementation in
# transformers PR 48979 (`modular_minicpmv4_7.py`). Synthetic ids keep the token
# sequences readable: the canvas math only compares ids for equality.
_IM_START = 10
_IM_END = 11
_SLICE_START = 12
_SLICE_END = 13
_NEWLINE = 14
_IMAGE_PAD = 20
_VIDEO_PAD = 21
_TEXT = 100

_CANVAS_IDS = {
    "im_start_id": _IM_START,
    "im_end_id": _IM_END,
    "slice_start_id": _SLICE_START,
    "slice_end_id": _SLICE_END,
    "newline_id": _NEWLINE,
}


def _canvas_positions(tokens, target_sizes):
    input_ids = torch.tensor([tokens], dtype=torch.long)
    targets = torch.tensor(target_sizes, dtype=torch.long)
    bounds = build_image_bounds(input_ids[0], _CANVAS_IDS)
    positions = _compute_canvas_single(
        input_ids[0],
        torch.arange(len(tokens), dtype=torch.long),
        bounds,
        targets,
        _CANVAS_IDS,
    )
    return positions.tolist(), canvas_rope_delta(positions, len(tokens))


def test_canvas_mrope_trailing_newline_stays_inside_the_canvas():
    """A newline right after `</image>` belongs to the canvas, not to the text.

    The chat template joins content parts with `\\n`, so an image followed by
    text always leaves one there. The transformers reference closes a frame over
    every marker including newlines; leaving it out pushes every later position
    one step forward and makes `rope_delta` differ by one.
    """
    tokens = [_TEXT, _IM_START, _IMAGE_PAD, _IM_END, _NEWLINE, _TEXT, _TEXT]
    positions, delta = _canvas_positions(tokens, [[4, 4]])

    assert positions == [
        [0, 1, 1, 1, 1, 3, 4],
        [0, 0, 1, 2, 1, 3, 4],
        [0, 0, 1, 2, 1, 3, 4],
    ]
    assert delta == -2


def test_canvas_mrope_thumbnail_matches_reference():
    # <text> <image> PAD </image> <text>; 16x turns a 4x4 patch grid into 1 token.
    tokens = [_TEXT, _IM_START, _IMAGE_PAD, _IM_END, _TEXT]
    positions, delta = _canvas_positions(tokens, [[4, 4]])

    assert positions == [
        [0, 1, 1, 1, 3],
        [0, 0, 1, 2, 3],
        [0, 0, 1, 2, 3],
    ]
    assert delta == -1


def test_canvas_mrope_slice_row_matches_reference():
    # Thumbnail then a 1x2 slice row; the slices tile the thumbnail's canvas.
    tokens = [
        _TEXT,
        _IM_START,
        _IMAGE_PAD,
        _IM_END,
        _SLICE_START,
        _IMAGE_PAD,
        _SLICE_END,
        _SLICE_START,
        _IMAGE_PAD,
        _SLICE_END,
        _TEXT,
    ]
    positions, delta = _canvas_positions(tokens, [[4, 4], [4, 4], [4, 4]])

    assert positions == [
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4],
        [0, 0, 1, 2, 1, 1, 1, 1, 1, 1, 4],
        [0, 0, 1, 3, 1, 1, 1, 2, 2, 2, 4],
    ]
    assert delta == -6


def test_canvas_mrope_resamples_thumbnail_over_canvas():
    # A 8x8 patch grid is 2x2 LLM tokens, so the canvas is resampled (not arange).
    tokens = [_TEXT, _IM_START] + [_IMAGE_PAD] * 4 + [_IM_END, _TEXT]
    positions, delta = _canvas_positions(tokens, [[8, 8]])

    assert positions == [
        [0, 1, 1, 1, 1, 1, 1, 4],
        [0, 0, 1, 1, 2, 2, 3, 4],
        [0, 0, 1, 2, 1, 2, 3, 4],
    ]
    assert delta == -3


def test_canvas_mrope_video_frames_share_one_canvas():
    tokens = [
        _TEXT,
        _IM_START,
        _VIDEO_PAD,
        _IM_END,
        _IM_START,
        _VIDEO_PAD,
        _IM_END,
        _TEXT,
    ]
    positions, delta = _canvas_positions(tokens, [[4, 4], [4, 4]])

    assert positions == [
        [0, 1, 1, 1, 3, 3, 3, 5],
        [0, 0, 1, 2, 2, 3, 4, 5],
        [0, 0, 1, 2, 2, 3, 4, 5],
    ]
    assert delta == -2


def test_canvas_mrope_interleaved_image_and_video():
    tokens = (
        [_TEXT, _IM_START]
        + [_IMAGE_PAD] * 4
        + [_IM_END, _IM_START]
        + [_VIDEO_PAD] * 4
        + [_IM_END, _TEXT]
    )
    positions, delta = _canvas_positions(tokens, [[8, 8], [8, 8]])

    assert positions == [
        [0, 1, 1, 1, 1, 1, 1, 4, 4, 4, 4, 4, 4, 7],
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7],
        [0, 0, 1, 2, 1, 2, 3, 3, 4, 5, 4, 5, 6, 7],
    ]
    assert delta == -6


def test_canvas_span_is_shared_by_image_and_video():
    """A video frame and a same-geometry image must place identical offsets.

    Both paths go through `_assign_canvas_span`; this pins that they cannot
    drift apart now that the duplicated geometry is gone.
    """
    thumb = [_IM_START] + [_IMAGE_PAD] * 4 + [_IM_END]

    img_pos, _ = _canvas_positions([_TEXT, *thumb, _TEXT], [[8, 8]])
    vid_pos, _ = _canvas_positions([_TEXT, *thumb, *thumb, _TEXT], [[8, 8], [8, 8]])

    def offsets(pos, start):
        # The <im_start> halo is one below the canvas base.
        base = pos[1][start] + 1
        return [[c[start + k] - base for k in range(3)] for c in pos]

    assert offsets(img_pos, 0) == offsets(vid_pos, 0)


def test_canvas_mrope_delta_leaves_room_for_the_first_decoded_token():
    # First decoded token must land on max_prefill_position + 1, matching
    # transformers and the other native M-RoPE models.
    tokens = [_TEXT, _IM_START, _IMAGE_PAD, _IM_END, _TEXT]
    positions, delta = _canvas_positions(tokens, [[4, 4]])

    max_position = max(max(channel) for channel in positions)
    assert delta == max_position + 1 - len(tokens)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_minicpmv4_7_startup_and_multislice_image_varlen(vllm_runner):
    """MiniCPM-V 4.7 keeps `tgt_sizes` on CPU for canvas M-RoPE; encoder
    profiling at startup and multi-slice generation must work under varlen."""
    from PIL import Image

    from vllm.sampling_params import SamplingParams

    with vllm_runner(
        "openbmb/MiniCPM-V-4.7-1B",
        load_format="dummy",
        enforce_eager=True,
        enable_chunked_prefill=True,
        max_model_len=4096,
        max_num_seqs=2,
        gpu_memory_utilization=0.3,
        limit_mm_per_prompt={"image": 1, "video": 0, "audio": 0},
    ) as runner:
        outputs = runner.llm.chat(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_pil",
                            "image_pil": Image.new(
                                "RGB", (1200, 600), color=(200, 220, 255)
                            ),
                        },
                        {"type": "text", "text": "Describe."},
                    ],
                }
            ],
            sampling_params=SamplingParams(temperature=0.0, max_tokens=4),
        )

    assert len(outputs) == 1
    assert len(outputs[0].outputs[0].token_ids) > 0


def _build_tiny_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    special = {
        "unk_token": "<unk>",
        "image_token": "<|image_pad|>",
        "video_token": "<|video_pad|>",
        "image_start_token": "<image>",
        "image_end_token": "</image>",
        "slice_start_token": "<slice>",
        "slice_end_token": "</slice>",
        "image_id_start_token": "<image_id>",
        "image_id_end_token": "</image_id>",
    }
    vocab = {tok: i for i, tok in enumerate(special.values())}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        extra_special_tokens={k: v for k, v in special.items() if k != "unk_token"},
    )


def _build_real_minicpmv4_6_processor(tmp_path):
    from transformers import (
        MiniCPMV4_6Config,
        MiniCPMV4_6ImageProcessor,
        MiniCPMV4_6Processor,
        MiniCPMV4_6VideoProcessor,
    )

    from vllm.config import ModelConfig
    from vllm.model_executor.models.minicpmv import MiniCPMVDummyInputsBuilder
    from vllm.model_executor.models.minicpmv4_6 import (
        MiniCPMV4_6MultiModalProcessor,
        MiniCPMV4_6ProcessingInfo,
    )
    from vllm.multimodal.processing import InputProcessingContext

    MiniCPMV4_6Config(
        architectures=["MiniCPMV4_6ForConditionalGeneration"],
        insert_layer_id=6,
        drop_vision_last_layer=True,
        downsample_mode="16x",
    ).save_pretrained(str(tmp_path))
    tokenizer = _build_tiny_tokenizer()
    MiniCPMV4_6Processor(
        image_processor=MiniCPMV4_6ImageProcessor(),
        video_processor=MiniCPMV4_6VideoProcessor(),
        tokenizer=tokenizer,
    ).save_pretrained(str(tmp_path))

    model_config = ModelConfig(
        model=str(tmp_path), skip_tokenizer_init=True, max_model_len=256
    )
    ctx = InputProcessingContext(model_config, tokenizer=tokenizer)
    info = MiniCPMV4_6ProcessingInfo(ctx)
    return MiniCPMV4_6MultiModalProcessor(info, MiniCPMVDummyInputsBuilder(info))


def _reference_pack_slices(ip, items, proc_kwargs):
    all_slices = []
    ts_list = []
    for item in items:
        ip_out = ip([item], **proc_kwargs)
        pv = ip_out["pixel_values"].squeeze(0)
        ts = ip_out["target_sizes"].to(torch.long)
        widths = (ts[:, 0] * ts[:, 1] * ip.patch_size).tolist()
        all_slices.extend(torch.split(pv, widths, dim=-1))
        ts_list.append(ts)
    l_max = max(s.shape[-1] for s in all_slices)
    ref_pv = torch.zeros(
        len(all_slices),
        all_slices[0].shape[0],
        all_slices[0].shape[1],
        l_max,
        dtype=all_slices[0].dtype,
    )
    for i, s in enumerate(all_slices):
        ref_pv[i, :, :, : s.shape[-1]] = s
    return ref_pv, torch.cat(ts_list, dim=0)


@pytest.mark.parametrize("max_slice_nums", [1, 9])
@pytest.mark.parametrize("downsample_mode", ["16x", "4x"])
def test_process_videos_fast_path_bit_exact(
    tmp_path, max_slice_nums: int, downsample_mode: str
):
    import numpy as np
    from transformers import MiniCPMV4_6ImageProcessor

    processor = _build_real_minicpmv4_6_processor(tmp_path)
    ip = MiniCPMV4_6ImageProcessor()
    rng = np.random.default_rng(123)
    video = rng.integers(0, 256, size=(4, 480, 640, 3), dtype=np.uint8)
    mm_kwargs = {
        "max_slice_nums": max_slice_nums,
        "downsample_mode": downsample_mode,
    }

    got = processor.process_videos({"videos": [video]}, mm_kwargs)
    ref_pv, ref_ts = _reference_pack_slices(ip, video, mm_kwargs)

    assert len(got["video_pixel_values"]) == 1
    assert torch.equal(got["video_tgt_sizes"][0], ref_ts)
    assert torch.equal(got["video_pixel_values"][0], ref_pv)
    assert got["video_image_sizes"][0].tolist() == [[640, 480]] * 4


@pytest.mark.parametrize(
    "size,mode",
    [((224, 224), "RGB"), ((1200, 600), "RGB"), ((640, 480), "RGBA")],
)
def test_process_images_fast_path_and_rgba_fallback_bit_exact(
    tmp_path, size: tuple[int, int], mode: str
):
    import numpy as np
    from PIL import Image
    from transformers import MiniCPMV4_6ImageProcessor

    processor = _build_real_minicpmv4_6_processor(tmp_path)
    ip = MiniCPMV4_6ImageProcessor()
    rng = np.random.default_rng(7)
    channels = 4 if mode == "RGBA" else 3
    arr = rng.integers(0, 256, size=(size[1], size[0], channels), dtype=np.uint8)
    pil_img = Image.fromarray(arr, mode=mode)
    mm_kwargs = {"downsample_mode": "16x", "max_slice_nums": 9}

    got = processor.process_images({"images": [pil_img]}, mm_kwargs)
    ref_pv, ref_ts = _reference_pack_slices(ip, [pil_img], mm_kwargs)

    assert torch.equal(got["tgt_sizes"][0], ref_ts)
    assert torch.equal(got["pixel_values"][0], ref_pv)


def test_process_images_and_videos_ambiguous_channel_layout_fallback(tmp_path):
    """Ambiguous uint8 shapes like (3, 100, 3) and (T, 3, 100, 3) must fall back
    and match HF's channel-layout inference bit-for-bit."""
    import numpy as np
    from transformers import MiniCPMV4_6ImageProcessor

    processor = _build_real_minicpmv4_6_processor(tmp_path)
    ip = MiniCPMV4_6ImageProcessor()
    rng = np.random.default_rng(19)
    mm_kwargs = {"downsample_mode": "16x", "max_slice_nums": 1}

    # Ambiguous CHW image shaped (3, 100, 3) (within aspect-ratio limit).
    img = rng.integers(0, 256, size=(3, 100, 3), dtype=np.uint8)
    got_img = processor.process_images({"images": [img]}, mm_kwargs)
    ref_img_pv, ref_img_ts = _reference_pack_slices(ip, [img], mm_kwargs)
    assert torch.equal(got_img["tgt_sizes"][0], ref_img_ts)
    assert torch.equal(got_img["pixel_values"][0], ref_img_pv)

    # Ambiguous CHW video shaped (2, 3, 100, 3).
    vid = rng.integers(0, 256, size=(2, 3, 100, 3), dtype=np.uint8)
    got_vid = processor.process_videos({"videos": [vid]}, mm_kwargs)
    ref_vid_pv, ref_vid_ts = _reference_pack_slices(ip, vid, mm_kwargs)
    assert torch.equal(got_vid["video_tgt_sizes"][0], ref_vid_ts)
    assert torch.equal(got_vid["video_pixel_values"][0], ref_vid_pv)


def test_process_images_pre_5_21_compat_and_ocr_subclass_fallback(
    tmp_path, monkeypatch
):
    """Pre-5.21 transformers and OCR subclasses bypass the generic fast path."""
    import numpy as np
    from PIL import Image
    from transformers import MiniCPMV4_6ImageProcessor

    from vllm.model_executor.models import minicpmv4_6 as mod

    processor = _build_real_minicpmv4_6_processor(tmp_path)
    ip = MiniCPMV4_6ImageProcessor()
    rng = np.random.default_rng(29)
    pil_img = Image.fromarray(
        rng.integers(0, 256, size=(120, 200, 3), dtype=np.uint8), mode="RGB"
    )
    mm_kwargs = {"downsample_mode": "16x", "max_slice_nums": 9}

    # 1. Pre-5.21 transformers compatibility: falls back cleanly without failing.
    monkeypatch.setattr(mod, "RESIZE_TAKES_DOWNSAMPLE_MODE", False)
    got = processor.process_images({"images": [pil_img]}, mm_kwargs)
    ref_pv, ref_ts = _reference_pack_slices(ip, [pil_img], mm_kwargs)
    assert torch.equal(got["tgt_sizes"][0], ref_ts)
    assert torch.equal(got["pixel_values"][0], ref_pv)
    monkeypatch.undo()

    # 2. MiniCPM-OCR processor preserves its native small_image_upsize="never"
    # policy instead of entering the 4.6 fast path.
    try:
        from transformers import (
            MiniCPMOcrConfig,
            MiniCPMOcrImageProcessor,
            MiniCPMOcrProcessor,
            MiniCPMOcrVideoProcessor,
        )
    except ImportError:
        return

    from vllm.config import ModelConfig
    from vllm.model_executor.models.minicpm_ocr import (
        MiniCPMOcrMultiModalProcessor,
        MiniCPMOcrProcessingInfo,
    )
    from vllm.model_executor.models.minicpmv import MiniCPMVDummyInputsBuilder
    from vllm.multimodal.processing import InputProcessingContext

    ocr_dir = tmp_path / "ocr"
    ocr_dir.mkdir()
    MiniCPMOcrConfig(
        architectures=["MiniCPMOcrForConditionalGeneration"],
        insert_layer_id=6,
        downsample_mode="16x",
    ).save_pretrained(str(ocr_dir))
    ocr_ip = MiniCPMOcrImageProcessor(small_image_upsize="never")
    ocr_tokenizer = _build_tiny_tokenizer()
    MiniCPMOcrProcessor(
        image_processor=ocr_ip,
        video_processor=MiniCPMOcrVideoProcessor(),
        tokenizer=ocr_tokenizer,
    ).save_pretrained(str(ocr_dir))

    ocr_mc = ModelConfig(
        model=str(ocr_dir), skip_tokenizer_init=True, max_model_len=256
    )
    ocr_ctx = InputProcessingContext(ocr_mc, tokenizer=ocr_tokenizer)
    ocr_info = MiniCPMOcrProcessingInfo(ocr_ctx)
    ocr_proc = MiniCPMOcrMultiModalProcessor(
        ocr_info, MiniCPMVDummyInputsBuilder(ocr_info)
    )

    got_ocr = ocr_proc.process_images({"images": [pil_img]}, mm_kwargs)
    ref_ocr_pv, ref_ocr_ts = _reference_pack_slices(ocr_ip, [pil_img], mm_kwargs)
    assert torch.equal(got_ocr["tgt_sizes"][0], ref_ocr_ts)
    assert torch.equal(got_ocr["pixel_values"][0], ref_ocr_pv)
