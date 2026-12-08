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
    keeps only CPU-side metadata. Both the shared 4.6 field config (to avoid
    device-to-host syncs in the vision encoder) and 4.7 keep `tgt_sizes` and
    `video_tgt_sizes` on CPU.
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


def _save_tiny_minicpmv4_6_config(cfg_dir) -> None:
    from transformers import MiniCPMV4_6Config

    MiniCPMV4_6Config(
        architectures=["MiniCPMV4_6ForConditionalGeneration"],
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "image_size": 28,
            "patch_size": 14,
            "num_channels": 3,
        },
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 0,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "layer_types": [],
        },
        insert_layer_id=0,
        drop_vision_last_layer=True,
        downsample_mode="16x",
    ).save_pretrained(str(cfg_dir))


def _slice_dp_worker(
    rank: int,
    world_size: int,
    port: int,
    cfg_dir: str,
    out_path: str,
) -> None:
    from vllm.config import (
        CacheConfig,
        DeviceConfig,
        ModelConfig,
        MultiModalConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed.parallel_state import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.models.minicpmv4_6 import (
        MiniCPMV4_6ForConditionalGeneration,
    )

    torch.accelerator.set_device_index(rank)
    device = torch.device(f"cuda:{rank}")
    mc = ModelConfig(
        model=cfg_dir,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=256,
    )
    mc.multimodal_config = MultiModalConfig(mm_encoder_tp_mode="data")
    vc = VllmConfig(
        model_config=mc,
        cache_config=CacheConfig(),
        parallel_config=ParallelConfig(tensor_parallel_size=world_size),
        device_config=DeviceConfig(device="cuda"),
    )
    try:
        with set_current_vllm_config(vc):
            init_distributed_environment(
                world_size=world_size,
                rank=rank,
                distributed_init_method=f"tcp://127.0.0.1:{port}",
                local_rank=rank,
                backend="nccl",
            )
            initialize_model_parallel(world_size, 1)
            model = (
                MiniCPMV4_6ForConditionalGeneration(vllm_config=vc)
                .to(device=device, dtype=torch.bfloat16)
                .eval()
            )
            # vLLM parallel linear layers use torch.empty(); initialize
            # deterministically so TP=1 and all TP=2 ranks share identical weights.
            gen = torch.Generator().manual_seed(42)
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if param.ndim >= 2:
                        val = (
                            torch.randn(param.shape, generator=gen, dtype=torch.float32)
                            * 0.02
                        )
                        param.copy_(val.to(device=device, dtype=param.dtype))
                    elif "weight" in name:
                        param.fill_(1.0)
                    else:
                        param.zero_()
            # Unequal slices all padded to the item's max slice width (12*12*14)
            # as produced by process_images/process_videos. On TP=2, rank 0 gets
            # slices 0..2 ([8,8]x3 -> local max 64 < inherited 144, 12 tokens)
            # and rank 1 gets slices 3..4 ([12,8], [12,12] -> 15 tokens),
            # exercising padding trim, uneven shards, and gather-buffer padding.
            tgt_sizes = torch.tensor(
                [[8, 8], [8, 8], [8, 8], [12, 8], [12, 12]], dtype=torch.long
            )
            max_w = 12 * 12 * 14
            torch.manual_seed(7)
            pvs = []
            for h, w in tgt_sizes.tolist():
                pv = torch.full((3, 14, max_w), 1e3, dtype=torch.bfloat16)
                pv[..., : h * w * 14] = torch.randn(
                    3, 14, h * w * 14, dtype=torch.bfloat16
                )
                pvs.append(pv.to(device))
            multi_data = {
                "type": "pixel_values",
                "pixel_values": pvs,
                "tgt_sizes": tgt_sizes,
                "num_slices": torch.tensor([len(pvs)]),
            }
            single_data = {
                "type": "pixel_values",
                "pixel_values": [pvs[0]],
                "tgt_sizes": tgt_sizes[:1],
                "num_slices": torch.tensor([1]),
            }
            with torch.no_grad():
                out_16x = [
                    t.cpu()
                    for t in model.get_vision_hidden_states(
                        multi_data, downsample_mode="16x"
                    )
                ]
                out_4x = [
                    t.cpu()
                    for t in model.get_vision_hidden_states(
                        multi_data, downsample_mode="4x"
                    )
                ]
                out_single = [
                    t.cpu()
                    for t in model.get_vision_hidden_states(
                        single_data, downsample_mode="16x"
                    )
                ]
            torch.save(
                {"err": None, "payload": (out_16x, out_4x, out_single)}, out_path
            )
    except Exception as exc:
        torch.save({"err": f"{type(exc).__name__}: {exc}", "payload": None}, out_path)
    finally:
        cleanup_dist_env_and_memory()


def _run_and_join_workers(procs: list, timeout: float = 60.0) -> None:
    """Start workers, wait up to `timeout` seconds, and clean up any stragglers."""
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=timeout)
        timed_out = [p for p in procs if p.is_alive()]
        assert not timed_out, f"Worker(s) timed out after {timeout}s"
        for p in procs:
            assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            if p.is_alive():
                p.join(timeout=5.0)
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join(timeout=5.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_vision_encode_trims_inherited_padding(tmp_path):
    """Slices carrying trailing padding wider than their own `tgt_sizes` must
    be trimmed before `Idefics2VisionEmbeddings` so sharded encoding succeeds."""
    import torch.multiprocessing as mp

    from vllm.utils.network_utils import get_open_port

    _save_tiny_minicpmv4_6_config(tmp_path)
    out_path = str(tmp_path / "out_tp1.pt")
    ctx = mp.get_context("spawn")
    p = ctx.Process(
        target=_slice_dp_worker,
        args=(0, 1, get_open_port(), str(tmp_path), out_path),
    )
    _run_and_join_workers([p])
    res = torch.load(out_path, weights_only=True)
    assert res["err"] is None, res["err"]
    out_16x, out_4x, out_single = res["payload"]
    assert [tuple(t.shape) for t in out_16x] == [
        (4, 32),
        (4, 32),
        (4, 32),
        (6, 32),
        (9, 32),
    ]
    assert [tuple(t.shape) for t in out_4x] == [
        (16, 32),
        (16, 32),
        (16, 32),
        (24, 32),
        (36, 32),
    ]
    assert [tuple(t.shape) for t in out_single] == [(4, 32)]
    torch.testing.assert_close(out_single[0], out_16x[0], atol=1e-2, rtol=1e-2)


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.accelerator.device_count() < 2,
    reason="requires at least 2 GPUs",
)
def test_vision_slice_dp_tp2_matches_unsharded(tmp_path):
    """TP=2 with `mm_encoder_tp_mode='data'` shards slices across real NCCL
    ranks and matches unsharded TP=1 outputs for both 16x/4x and B < tp_size."""
    import torch.multiprocessing as mp

    from vllm.utils.network_utils import get_open_port

    _save_tiny_minicpmv4_6_config(tmp_path)
    ctx = mp.get_context("spawn")

    # 1. Real unsharded TP=1 reference
    ref_path = str(tmp_path / "ref_tp1.pt")
    p_ref = ctx.Process(
        target=_slice_dp_worker,
        args=(0, 1, get_open_port(), str(tmp_path), ref_path),
    )
    _run_and_join_workers([p_ref])
    ref_res = torch.load(ref_path, weights_only=True)
    assert ref_res["err"] is None, ref_res["err"]
    ref_payload = ref_res["payload"]

    # 2. Real TP=2 data-parallel run across 2 GPUs
    port = get_open_port()
    dp_paths = [str(tmp_path / f"dp_rank{r}.pt") for r in range(2)]
    procs = [
        ctx.Process(
            target=_slice_dp_worker,
            args=(r, 2, port, str(tmp_path), dp_paths[r]),
        )
        for r in range(2)
    ]
    _run_and_join_workers(procs)

    for r in range(2):
        res = torch.load(dp_paths[r], weights_only=True)
        assert res["err"] is None, f"rank {r}: {res['err']}"
        for dp_group, ref_group in zip(res["payload"], ref_payload):
            assert len(dp_group) == len(ref_group)
            for dp_t, ref_t in zip(dp_group, ref_group):
                assert dp_t.shape == ref_t.shape
                torch.testing.assert_close(dp_t, ref_t, atol=1e-2, rtol=1e-2)
