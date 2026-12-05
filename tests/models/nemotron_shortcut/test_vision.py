# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The vision tower: its eager vLLM kernels, and its video tubelets
(`video_patch_conv` embeds a tubelet of T frames, and the rest of the encoder
runs as for one frame of the same size)."""

import pytest
import torch
from transformers.models.pixtral import PixtralVisionConfig

from vllm import ir
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.models.nemotron_shortcut.nvidia.vision import NemotronShortcutVisionModel
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

from .utils import build

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def _inference(dist_init):
    with torch.inference_mode():
        yield


CONFIG = PixtralVisionConfig(
    hidden_act="silu",
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=2,
    image_size=256,
    patch_size=16,
)


def test_eager_kernels_match_native_ops() -> None:
    """The eager encoder's vLLM kernels (RMSNorm, RoPE, SiLU-and-mul) give the
    features of the native ops that `compile_mm_encoder` uses."""
    native_config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE, compile_mm_encoder=True, custom_ops=["none"]
        )
    )
    with set_default_torch_dtype(torch.bfloat16):
        tower = build(lambda: NemotronShortcutVisionModel(CONFIG, 1))
        with set_current_vllm_config(native_config):
            native = build(lambda: NemotronShortcutVisionModel(CONFIG, 1))
            for layer in native.transformer.layers:
                # `get_act_and_mul_fn` returns a cached instance: use a native one.
                layer.feed_forward.act_and_mul = SiluAndMul(compile_native=False)
    for model in (tower, native):
        # Unit norms, so the attention and MLP outputs are not lost in the residual.
        for name, param in model.named_parameters():
            if "norm" in name:
                param.data.fill_(1.0)
    assert tower.transformer.use_vit_kernels
    assert not native.transformer.use_vit_kernels

    frames = list(torch.randn(2, 3, 64, 96, device="cuda", dtype=torch.bfloat16))
    # Layers 0 and 1 check that the in-place fused norm keeps saved states.
    for select_layers in (None, [0, 1, -1]):
        with (
            set_current_vllm_config(native_config),
            ir.ops.rms_norm.set_priority(["native"]),
        ):
            refs = native(frames, select_layers=select_layers)
        for out, ref in zip(tower(frames, select_layers=select_layers), refs):
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def test_tubelet_of_a_repeated_frame_encodes_as_the_frame() -> None:
    """With `video_patch_conv` set to half the image patch conv for each of
    T = 2 frames, a tubelet of one frame twice embeds as that frame does, so
    the encoder gives the frame's features, at the frame's RoPE positions."""
    with set_default_torch_dtype(torch.bfloat16):
        tower = build(lambda: NemotronShortcutVisionModel(CONFIG, 2))
    assert tower.video_patch_conv is not None
    half = tower.patch_conv.weight / 2
    tower.video_patch_conv.weight.copy_(torch.cat([half, half], dim=1))

    frames = torch.randn(2, 3, 64, 96, device="cuda", dtype=torch.bfloat16)
    images = tower(list(frames))
    tubelets = tower.encode_tubelets([torch.cat([frame, frame]) for frame in frames])
    assert [t.shape for t in tubelets] == [i.shape for i in images] == [(24, 64)] * 2
    for tubelet, image in zip(tubelets, images):
        torch.testing.assert_close(tubelet, image, atol=2e-2, rtol=2e-2)
