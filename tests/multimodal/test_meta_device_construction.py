# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model components must construct under `no_init_weights`' meta device.

`no_init_weights` builds modules inside `torch.device("meta")` whenever the
component is skipped: pipeline stages after the first, tower models hidden by
`--limit-mm-per-prompt`, and `--mm-encoder-only`. Reading a tensor back to the
host (`.item()`, or a boolean-mask index, which calls `torch.nonzero()`) raises
there, so these constructors must stay on Python scalars.
"""

import math

import pytest
import torch
from transformers import Qwen3OmniMoeAudioEncoderConfig

from vllm.model_executor.layers.rotary_embedding.fope import FourierRotaryEmbedding
from vllm.model_executor.models.conformer_encoder import RelPositionalEncoding
from vllm.model_executor.models.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeAudioEncoder,
)

pytestmark = pytest.mark.cpu_test


def _uninitialized_fope(
    rotary_dim: int, num_inv_freq: int | None, max_position_embeddings: int
) -> FourierRotaryEmbedding:
    """Build a `FourierRotaryEmbedding` without its heavy constructor."""
    module = FourierRotaryEmbedding.__new__(FourierRotaryEmbedding)
    module.rotary_dim = rotary_dim
    module.num_inv_freq = num_inv_freq
    module.max_position_embeddings = max_position_embeddings
    return module


@pytest.mark.parametrize("num_inv_freq", [None, 2], ids=["threshold", "explicit"])
def test_fope_inv_freq_survives_meta_device(num_inv_freq: int | None) -> None:
    with torch.device("meta"):
        inv_freq = _uninitialized_fope(8, num_inv_freq, 32)._compute_inv_freq(10000.0)

    assert inv_freq.device.type == "meta"
    assert inv_freq.numel() == (2 if num_inv_freq else 1)


def test_fope_inv_freq_matches_boolean_mask() -> None:
    """The slice must select the same entries as the boolean-mask form."""
    for rotary_dim, num_inv_freq, max_position_embeddings in [
        (8, None, 32),
        (128, None, 4096),
        (128, 64, 4096),
        (16, None, 1000000),
    ]:
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim)
        )
        mask = torch.ones_like(inv_freq, dtype=torch.bool)
        if num_inv_freq is not None:
            mask[num_inv_freq:] = False
        else:
            mask = inv_freq > (2.0 * math.pi / max_position_embeddings)

        actual = _uninitialized_fope(
            rotary_dim, num_inv_freq, max_position_embeddings
        )._compute_inv_freq(10000.0)
        torch.testing.assert_close(actual, inv_freq[mask])


def test_conformer_positional_encoding_survives_meta_device() -> None:
    with torch.device("meta"):
        encoding = RelPositionalEncoding(d_model=8, max_len=4)

    assert encoding.pe.device.type == "meta"


@pytest.mark.usefixtures("dist_init")
def test_qwen3_omni_audio_encoder_survives_meta_device() -> None:
    """`window_aftercnn` must be derived without reading a tensor back."""
    config = Qwen3OmniMoeAudioEncoderConfig(
        d_model=8,
        num_mel_bins=4,
        n_window=4,
        n_window_infer=32,
        conv_chunksize=4,
        encoder_attention_heads=1,
        downsample_hidden_size=8,
        output_dim=8,
    )

    with torch.device("meta"):
        encoder = Qwen3OmniMoeAudioEncoder(config)

    chunk_size = config.n_window * 2
    assert encoder.window_aftercnn == ((chunk_size + 7) // 8) * (
        config.n_window_infer // chunk_size
    )
    assert isinstance(encoder.window_aftercnn, int)
