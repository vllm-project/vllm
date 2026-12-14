# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Clipstral against the checkpoint's own modeling code (`trust_remote_code`)."""

import pytest
import torch
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from vllm.assets.image import ImageAsset
from vllm.assets.video import VideoAsset

from ...utils import check_embeddings_close

MODEL = "mistralai/Mistral-Multimodal-Embed-1B"
TEXTS = ["a photo of a stop sign", "a photo of a cherry blossom"]


@torch.inference_mode()
def _hf_embeddings(images, video) -> list[list[float]]:
    kwargs = dict(trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16, **kwargs)
    model = model.eval().cuda()
    tok = AutoTokenizer.from_pretrained(MODEL, **kwargs)(
        TEXTS, padding=True, return_tensors="pt"
    ).to("cuda")
    pixels = AutoImageProcessor.from_pretrained(MODEL, **kwargs)(images)
    frames = AutoImageProcessor.from_pretrained(MODEL, size=224, **kwargs)(video)

    def to_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.to("cuda", torch.bfloat16)

    out = torch.cat(
        [
            model.get_text_features(tok.input_ids, tok.attention_mask),
            model.get_image_features([to_cuda(p) for p in pixels["pixel_values"]]),
            model.get_video_features([to_cuda(torch.stack(frames["pixel_values"]))]),
        ]
    )
    return out.float().tolist()


@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_clipstral_matches_hf(vllm_runner, mm_device_do_normalize: bool) -> None:
    images = [ImageAsset(name).pil_image for name in ("stop_sign", "cherry_blossom")]
    video = VideoAsset(name="baby_reading", num_frames=16)
    # Run vLLM first: it needs a fresh process without CUDA initialized.
    with vllm_runner(
        MODEL,
        runner="pooling",
        dtype="bfloat16",
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_device_do_normalize=mm_device_do_normalize,
    ) as vllm_model:
        outputs = (
            vllm_model.embed(TEXTS)
            + vllm_model.embed(["", ""], images=images)
            + vllm_model.embed([""], videos=[video.np_ndarrays])
        )
        mixed = vllm_model.embed(
            [TEXTS[0], "", ""],
            images=[None, images[0], None],
            videos=[None, None, video.np_ndarrays],
        )
    hf_outputs = _hf_embeddings(images, video.pil_images)

    check_embeddings_close(
        embeddings_0_lst=hf_outputs[:4],
        embeddings_1_lst=outputs[:4],
        name_0="hf",
        name_1="vllm",
    )
    check_embeddings_close(
        embeddings_0_lst=hf_outputs[4:],
        embeddings_1_lst=outputs[4:],
        name_0="hf",
        name_1="vllm",
        tol=5e-3,
    )
    check_embeddings_close(
        embeddings_0_lst=[outputs[0], outputs[2], outputs[4]],
        embeddings_1_lst=mixed,
        name_0="single",
        name_1="mixed",
    )
