# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Rust frontend must give the engine the same multimodal inputs as the
Python frontend.

Both render servers get the same requests. Token IDs, placeholder ranges, field
layouts, dtypes, shapes and integer values must match exactly. Float tensors may
differ by `MAX_MEAN_DIFF` on average and by `MAX_DIFF` in one element, since the
frontends decode and resize with different libraries.
"""

import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field

import httpx
import numpy as np
import pybase64
import pytest
import torch
from PIL import Image
from transformers import AutoTokenizer

from tests.multimodal.utils import create_long_gop_video
from tests.utils import RemoteLaunchRenderServer
from vllm import envs
from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import (
    decode_mm_kwargs_item,
)
from vllm.multimodal.inputs import MultiModalFieldElem, MultiModalKwargsItem
from vllm.multimodal.utils import encode_audio_url, encode_image_url
from vllm.transformers_utils.repo_utils import hf_api

# Pixels are normalized: one step of an 8-bit channel is about 0.015.
MAX_MEAN_DIFF = 0.01
MAX_DIFF = 0.15

RUST_SIZES = "item sizes of the Rust processor, which the model does not read"
KEEP_ON_CPU = "missing in the crate's spec, added in smg-project/smg#14188"
PADDED_AUDIO = "Rust pads the clips of a request, the model removes the padding"
PROMPT_ONLY = "Python only needs it to expand the prompt"
M3_RESIZE = "Rust resizes by the M3 rule, Python by the M3.1 rule"


@dataclass(frozen=True)
class Checkpoint:
    model: str
    media: tuple[str, ...]
    args: tuple[str, ...] = ()
    has_fast_tokenizer: bool = True
    known: dict[str, str] = field(default_factory=dict)
    """The differences on main and their causes. The test also fails when one is
    gone, so a fix has to remove its entry."""


CHECKPOINTS = [
    Checkpoint(
        "Qwen/Qwen3-ASR-1.7B",
        ("audio",),
        has_fast_tokenizer=False,
        known={
            "audio audio_feature_lengths: keep_on_cpu": KEEP_ON_CPU,
            "audio feature_attention_mask: keep_on_cpu": KEEP_ON_CPU,
            "audio feature_attention_mask: dtype": "int64 in Rust, the model casts it",
            "audio feature_attention_mask: shape": PADDED_AUDIO,
            "audio input_audio_features: layout": PADDED_AUDIO,
            "audio input_audio_features: shape": PADDED_AUDIO,
            "audio input_audio_features: dtype": "float32 in Rust, the model casts it",
        },
    ),
    Checkpoint(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        ("image", "video"),
        known={
            "image patches_per_image: only in Rust": RUST_SIZES,
            "video patches_per_video: only in Rust": RUST_SIZES,
            "video second_per_grid_ts: only in Python": (
                "Rust sends it as video_second_per_grid, which the model does not read"
            ),
            "video video_second_per_grid: only in Rust": "see second_per_grid_ts",
        },
    ),
    Checkpoint(
        "Qwen/Qwen3-VL-2B-Instruct",
        ("image", "video"),
        known={
            "image patches_per_image: only in Rust": RUST_SIZES,
            "video patches_per_video: only in Rust": RUST_SIZES,
            "video video_second_per_grid: only in Rust": RUST_SIZES,
            "video timestamps: only in Python": PROMPT_ONLY,
            "video token IDs": (
                "Transformers 5.25 drops the vision markers around the whole video"
            ),
            "video placeholders": "see token IDs",
        },
    ),
    Checkpoint(
        "unsloth/Llama-4-Scout-17B-16E-Instruct",
        ("image",),
        known={
            "image aspect_ratios: keep_on_cpu": KEEP_ON_CPU,
            "image patches_per_image: keep_on_cpu": KEEP_ON_CPU,
        },
    ),
    Checkpoint("llava-hf/llava-1.5-7b-hf", ("image",)),
    Checkpoint(
        "llava-hf/llava-v1.6-mistral-7b-hf",
        ("image",),
        known={"image image_sizes: keep_on_cpu": KEEP_ON_CPU},
    ),
    Checkpoint(
        "microsoft/Phi-3.5-vision-instruct",
        ("image",),
        ("--trust-remote-code",),
        known={
            "image image_sizes: keep_on_cpu": KEEP_ON_CPU,
            "image num_img_tokens: only in Rust": RUST_SIZES,
            "image token IDs": (
                "HF tokenizes the text around each image separately, each with a BOS"
            ),
            "image placeholders": "see token IDs",
        },
    ),
    Checkpoint(
        "google/gemma-4-E2B-it",
        ("image", "video"),
        known={
            "video video_num_soft_tokens: only in Python": PROMPT_ONLY,
            "video video_timestamps: only in Python": PROMPT_ONLY,
        },
    ),
    Checkpoint(
        "moonshotai/Kimi-K2.5",
        ("image",),
        ("--trust-remote-code",),
        known={
            "image modality": "vision_chunk in Python",
            "image patches_per_image: only in Rust": RUST_SIZES,
        },
    ),
    Checkpoint(
        "MiniMaxAI/MiniMax-M3",
        ("image", "video"),
        ("--trust-remote-code",),
        known={
            "image patches_per_image: only in Rust": RUST_SIZES,
            "video patches_per_video: only in Rust": RUST_SIZES,
            "video video_second_per_grid: only in Rust": RUST_SIZES,
            "image token IDs": M3_RESIZE,
            "image placeholders": M3_RESIZE,
            "image image_grid_thw: values": M3_RESIZE,
            "image pixel_values: shape": M3_RESIZE,
        },
    ),
    Checkpoint(
        "deepseek-ai/DeepSeek-V4.1-Flash",
        ("image",),
        known={
            "image patches_per_image: only in Rust": RUST_SIZES,
            "image types_per_image: only in Rust": RUST_SIZES,
        },
    ),
    Checkpoint(
        "stepfun-ai/Step-5-Preview",
        ("image",),
        ("--trust-remote-code",),
        known={
            "image num_patches: keep_on_cpu": "added in vllm-project/vllm#76767",
            "image patch_newline_mask: keep_on_cpu": "added in vllm-project/vllm#76767",
            "image patch_newline_mask: dtype": PROMPT_ONLY,
            "image patch_pixel_values: values": (
                "Rust stretches a patch wider than the image, Python pads it"
            ),
        },
    ),
]


class RustRenderServer(RemoteLaunchRenderServer):
    """Launches `vllm-rs render`."""

    def _start_server(self, model, vllm_serve_args, env_dict):
        binary = envs.VLLM_RUST_FRONTEND_PATH
        assert binary is not None, "the vllm-rs binary was not found"
        self.proc = subprocess.Popen(
            [binary, "render", model, *vllm_serve_args],
            stdout=sys.stdout,
            stderr=sys.stderr,
            start_new_session=True,
        )

    def _pre_download_model(self, model, args):
        pass


def _image(width: int, height: int, mode: str = "RGB") -> Image.Image:
    """Smooth random colors, which JPEG and resizing keep close to the source."""
    noise = np.random.default_rng(0).integers(0, 256, (8, 8, len(mode)), np.uint8)
    return Image.fromarray(noise, mode).resize(
        (width, height), Image.Resampling.BICUBIC
    )


def _requests(modality: str) -> dict[str, list[str]]:
    """The media URLs of each request."""
    if modality == "image":
        png = encode_image_url(_image(640, 480))
        return {
            "png": [png],
            "jpeg": [encode_image_url(_image(640, 480), format="JPEG")],
            "transparent": [
                encode_image_url(_image(512, 384, "RGBA"), image_mode=None)
            ],
            "two sizes": [png, encode_image_url(_image(333, 1000))],
        }
    if modality == "video":
        clip = create_long_gop_video(num_frames=60, fps=24, width=320, height=240)
        return {"mp4": [f"data:video/mp4;base64,{pybase64.b64encode(clip).decode()}"]}
    rng = np.random.default_rng(0)
    short, long = (rng.uniform(-0.5, 0.5, n) for n in (52_920, 48_000))
    return {
        "wav": [encode_audio_url(long, 16_000)],
        "two lengths": [
            encode_audio_url(long, 16_000),
            encode_audio_url(short, 44_100),
        ],
    }


def _render(server: RemoteLaunchRenderServer, model: str, modality: str, urls) -> dict:
    kind = f"{modality}_url"
    content = [{"type": kind, kind: {"url": url}} for url in urls]
    content.append({"type": "text", "text": "Describe it."})
    response = httpx.post(
        server.url_for("v1/chat/completions/render"),
        json={"model": model, "messages": [{"role": "user", "content": content}]},
        timeout=120,
    )
    assert response.status_code == 200, response.text[:1000]
    return response.json()


def _leaves(data) -> list[torch.Tensor]:
    if isinstance(data, (list, tuple)):
        return [leaf for item in data for leaf in _leaves(item)]
    return [torch.as_tensor(data)]


ASPECTS = {
    "layout": lambda elem: (
        type(elem.field).__name__,
        getattr(elem.field, "dim", None),
    ),
    "keep_on_cpu": lambda elem: elem.field.keep_on_cpu,
    "dtype": lambda elem: sorted({str(leaf.dtype) for leaf in _leaves(elem.data)}),
    "shape": lambda elem: [tuple(leaf.shape) for leaf in _leaves(elem.data)],
}


def _compare_values(python: MultiModalFieldElem, rust: MultiModalFieldElem) -> str:
    for p, r in zip(_leaves(python.data), _leaves(rust.data)):
        if p.is_floating_point() or r.is_floating_point():
            diff = (p.float() - r.float()).abs()
            if diff.numel() and (diff.mean() > MAX_MEAN_DIFF or diff.max() > MAX_DIFF):
                return f"mean diff {diff.mean():.4f}, max {diff.max():.4f}"
        elif not torch.equal(p.long(), r.long()):
            return f"{p.flatten()[:8].tolist()} != {r.flatten()[:8].tolist()}"
    return ""


def _compare_items(
    python: MultiModalKwargsItem, rust: MultiModalKwargsItem
) -> Iterator[tuple[str, str]]:
    for key in python.keys() ^ rust.keys():
        yield f"{key}: only in {'Python' if key in python else 'Rust'}", ""
    for key in python.keys() & rust.keys():
        aspects = {
            name: (get(python[key]), get(rust[key])) for name, get in ASPECTS.items()
        }
        for name, (p, r) in aspects.items():
            if p != r:
                yield f"{key}: {name}", f"{p} != {r}"
        p, r = aspects["shape"]
        if p == r and (detail := _compare_values(python[key], rust[key])):
            yield f"{key}: values", detail


def _placeholders(features: dict) -> list:
    return [
        (item["offset"], item["length"], item["is_embed"] or [True] * item["length"])
        for items in features["mm_placeholders"].values()
        for item in items
    ]


def _compare(python: dict, rust: dict) -> Iterator[tuple[str, str]]:
    p, r = python["token_ids"], rust["token_ids"]
    if p != r:
        yield "token IDs", f"{len(p)} != {len(r)} tokens"
    python, rust = python["features"], rust["features"]
    p, r = _placeholders(python), _placeholders(rust)
    if p != r:
        yield "placeholders", f"{[x[:2] for x in p]} != {[x[:2] for x in r]}"
    p, r = python["kwargs_data"], rust["kwargs_data"]
    if p.keys() != r.keys():
        yield "modality", f"{list(p)} != {list(r)}"
    for p_items, r_items in zip(p.values(), r.values(), strict=True):
        for p_item, r_item in zip(p_items, r_items, strict=True):
            yield from _compare_items(
                decode_mm_kwargs_item(p_item), decode_mm_kwargs_item(r_item)
            )


@pytest.mark.parametrize(
    "checkpoint", CHECKPOINTS, ids=lambda checkpoint: checkpoint.model.split("/")[1]
)
def test_render_matches_python(checkpoint: Checkpoint, tmp_path):
    model = checkpoint.model
    if not checkpoint.has_fast_tokenizer:
        # vllm-rs only loads fast tokenizers.
        model = hf_api().snapshot_download(
            model, local_dir=tmp_path, allow_patterns=["*.json", "*.txt", "*.jinja"]
        )
        AutoTokenizer.from_pretrained(model).save_pretrained(model)
    args = ["--limit-mm-per-prompt", '{"image": 2, "video": 1, "audio": 2}']
    python_args = [
        *args,
        # Rust always normalizes in the frontend.
        "--no-mm-device-do-normalize",
        # Items that miss the cache are processed apart from those that hit it,
        # which changes their padding.
        "--mm-processor-cache-gb",
        "0",
        *checkpoint.args,
    ]
    found = {}
    with (
        RemoteLaunchRenderServer(model, python_args) as python_server,
        RustRenderServer(model, args, seed=None) as rust_server,
    ):
        for modality in checkpoint.media:
            for request, urls in _requests(modality).items():
                python = _render(python_server, model, modality, urls)
                rust = _render(rust_server, model, modality, urls)
                for difference, detail in _compare(python, rust):
                    found.setdefault(f"{modality} {difference}", f"{request}: {detail}")

    unexpected = {name: found[name] for name in found.keys() - checkpoint.known.keys()}
    assert not unexpected
    fixed = checkpoint.known.keys() - found.keys()
    assert not fixed, "remove these from `known`"
