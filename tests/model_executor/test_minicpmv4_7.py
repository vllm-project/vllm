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
    so 4.7 marks it `keep_on_cpu` while the shared 4.6 config stays as it was.
    """
    from vllm.model_executor.models.minicpmv4_6 import _minicpmv4_6_field_config

    shared = _minicpmv4_6_field_config({})
    assert shared["tgt_sizes"].field.keep_on_cpu is False
    assert shared["video_tgt_sizes"].field.keep_on_cpu is False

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


@pytest.mark.parametrize("shape", [(1, 3, 28, 42), (4, 3, 448, 448), (2, 3, 224, 336)])
@pytest.mark.parametrize("patch_size", [14, 7])
def test_fast_patchify_4d_matches_reshape_by_patch(
    shape: tuple[int, int, int, int], patch_size: int
):
    from transformers import MiniCPMV4_6ImageProcessor

    from vllm.model_executor.models.minicpmv4_6 import _fast_patchify_4d

    torch.manual_seed(0)
    x = torch.randn(*shape)
    ip = MiniCPMV4_6ImageProcessor()
    got = _fast_patchify_4d(x, patch_size)
    ref = torch.stack([ip.reshape_by_patch(img, patch_size) for img in x], dim=0)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("max_slice_nums", [1, 9])
@pytest.mark.parametrize("downsample_mode", ["16x", "4x"])
def test_fast_preprocess_video_bit_exact_with_image_processor(
    max_slice_nums: int, downsample_mode: str
):
    import numpy as np
    from transformers import MiniCPMV4_6ImageProcessor

    from vllm.model_executor.models.minicpmv4_6 import (
        _can_use_fast_preprocess,
        _fast_preprocess_uniform_frames,
        _try_video_to_rgb_nchw_uint8,
    )

    ip = MiniCPMV4_6ImageProcessor()
    rng = np.random.default_rng(123)
    video = rng.integers(0, 256, size=(4, 480, 640, 3), dtype=np.uint8)
    proc_kwargs = {
        "max_slice_nums": max_slice_nums,
        "downsample_mode": downsample_mode,
    }
    assert _can_use_fast_preprocess(ip, proc_kwargs)

    frames_nchw = _try_video_to_rgb_nchw_uint8(video)
    assert frames_nchw is not None
    got_pv, got_ts = _fast_preprocess_uniform_frames(frames_nchw, ip, proc_kwargs)

    # Stock per-frame reference
    all_slices = []
    ts_list = []
    for frame in video:
        ip_out = ip([frame], **proc_kwargs)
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
    ref_ts = torch.cat(ts_list, dim=0)

    assert torch.equal(got_ts, ref_ts)
    assert torch.equal(got_pv, ref_pv)


@pytest.mark.parametrize("size", [(224, 224), (1200, 600), (640, 480)])
def test_fast_preprocess_pil_image_bit_exact_with_image_processor(
    size: tuple[int, int],
):
    import numpy as np
    from PIL import Image
    from transformers import MiniCPMV4_6ImageProcessor

    from vllm.model_executor.models.minicpmv4_6 import (
        _fast_preprocess_uniform_frames,
        _try_image_to_rgb_1chw_uint8,
    )

    ip = MiniCPMV4_6ImageProcessor()
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    pil_img = Image.fromarray(arr, mode="RGB")
    proc_kwargs = {"downsample_mode": "16x", "max_slice_nums": 9}

    img_1chw = _try_image_to_rgb_1chw_uint8(pil_img)
    assert img_1chw is not None
    got_pv, got_ts = _fast_preprocess_uniform_frames(img_1chw, ip, proc_kwargs)

    ip_out = ip([pil_img], **proc_kwargs)
    pv = ip_out["pixel_values"].squeeze(0)
    ref_ts = ip_out["target_sizes"].to(torch.long)
    widths = (ref_ts[:, 0] * ref_ts[:, 1] * ip.patch_size).tolist()
    slices = torch.split(pv, widths, dim=-1)
    l_max = max(s.shape[-1] for s in slices)
    ref_pv = torch.zeros(len(slices), pv.shape[0], pv.shape[1], l_max, dtype=pv.dtype)
    for i, s in enumerate(slices):
        ref_pv[i, :, :, : s.shape[-1]] = s

    assert torch.equal(got_ts, ref_ts)
    assert torch.equal(got_pv, ref_pv)


def test_fast_preprocess_guards_fallback_safely():
    import numpy as np
    from PIL import Image
    from transformers import MiniCPMV4_6ImageProcessor

    from vllm.model_executor.models.minicpmv4_6 import (
        _can_use_fast_preprocess,
        _try_image_to_rgb_1chw_uint8,
        _try_video_to_rgb_nchw_uint8,
    )

    ip = MiniCPMV4_6ImageProcessor()
    assert not _can_use_fast_preprocess(ip, {"do_resize": False})
    assert not _can_use_fast_preprocess(ip, {"return_tensors": "np"})
    assert not _can_use_fast_preprocess(ip, {"unknown_kwarg": 1})

    # Subclasses (e.g. MiniCPMOcrImageProcessor with small_image_upsize) must
    # bypass the generic fast path so their custom resize semantics are kept.
    class _OcrLikeImageProcessor(MiniCPMV4_6ImageProcessor):
        small_image_upsize = "never"

    assert not _can_use_fast_preprocess(_OcrLikeImageProcessor(), {})

    # Ambiguous channel layouts (e.g. (3, 100, 3), (1, 100, 3), (T, 3, 100, 3))
    # must fall back to HF's channel-layout inference.
    for shape in ((3, 100, 3), (1, 100, 3), (4, 100, 3), (3, 100, 1)):
        arr = np.zeros(shape, dtype=np.uint8)
        assert _try_image_to_rgb_1chw_uint8(arr) is None
        assert _try_image_to_rgb_1chw_uint8(torch.from_numpy(arr)) is None
        vid = np.zeros((2, *shape), dtype=np.uint8)
        assert _try_video_to_rgb_nchw_uint8(vid) is None
        assert _try_video_to_rgb_nchw_uint8(torch.from_numpy(vid)) is None
        assert _try_video_to_rgb_nchw_uint8([arr, arr]) is None

    # Mixed frame sizes must fall back to the per-frame path.
    mixed = [Image.new("RGB", (320, 240)), Image.new("RGB", (640, 480))]
    assert _try_video_to_rgb_nchw_uint8(mixed) is None
    # Non-RGB PIL inputs fall back so HF's exact convert_to_rgb handles alpha.
    rgba_img = Image.new("RGBA", (320, 240))
    assert _try_image_to_rgb_1chw_uint8(rgba_img) is None
    assert _try_video_to_rgb_nchw_uint8([rgba_img]) is None
