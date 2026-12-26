# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer GQA builder: decode/prefill split with `trtllm_varlen_decode`."""

import pytest

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("FlashInfer backend requires a CUDA platform.", allow_module_level=True)

import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig, set_current_vllm_config
from vllm.v1.attention.backends import flashinfer as flashinfer_backend
from vllm.v1.attention.backends.flashinfer import (
    FlashInferDecodeKernel,
    FlashInferMetadata,
    FlashInferMetadataBuilder,
    FlashInferTrtllmAPIDecode,
)
from vllm.v1.attention.backends.utils import PerLayerParameters
from vllm.v1.kv_cache_interface import AttentionSpec

BLOCK_SIZE = 16


@pytest.fixture
def build(monkeypatch):
    """Build metadata for a batch as on SM100, with 3 draft tokens."""
    for name in ("can_use_trtllm_attention", "use_trtllm_attention"):
        monkeypatch.setattr(flashinfer_backend, name, lambda *args, **kwargs: True)
    monkeypatch.setattr(
        FlashInferMetadataBuilder,
        "_get_flashinfer_trtllm_api_decode_kernel",
        staticmethod(lambda: FlashInferDecodeKernel.TRTLLM_GEN),
    )
    monkeypatch.setattr(
        flashinfer_backend,
        "get_per_layer_parameters",
        lambda *args, **kwargs: {
            "layer.0": PerLayerParameters(
                window_left=-1, logits_soft_cap=None, sm_scale=0.1, has_sinks=False
            )
        },
    )

    def _build(query_lens: list[int], varlen_decode: bool) -> FlashInferMetadata:
        vllm_config = create_vllm_config(max_num_seqs=8)
        vllm_config.attention_config.trtllm_varlen_decode = varlen_decode
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=3
        )
        model_config = vllm_config.model_config
        spec = AttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=model_config.get_num_kv_heads(vllm_config.parallel_config),
            head_size=model_config.get_head_size(),
            dtype=model_config.dtype,
        )
        device = torch.device("cuda")
        with set_current_vllm_config(vllm_config):
            builder = FlashInferMetadataBuilder(spec, ["layer.0"], vllm_config, device)
        batch = BatchSpec(seq_lens=[64] * len(query_lens), query_lens=query_lens)
        return builder.build(0, create_common_attn_metadata(batch, BLOCK_SIZE, device))

    return _build


@pytest.mark.parametrize("varlen_decode,num_decodes", [(False, 1), (True, 3)])
def test_mixed_length_decodes(build, varlen_decode, num_decodes):
    """The flag keeps every request within the decode threshold on the decode
    kernel; longer requests stay prefills."""
    metadata = build([4, 2, 1, 16], varlen_decode)

    assert metadata.num_decodes == num_decodes
    assert metadata.num_prefills == 4 - num_decodes
    decode = metadata.decode
    assert isinstance(decode, FlashInferTrtllmAPIDecode)
    assert decode.q_len_per_req == 4
    if varlen_decode:
        assert decode.q_cu_seq_lens.tolist() == [0, 4, 6, 7]
    else:
        assert decode.q_cu_seq_lens is None


def test_uniform_decodes_keep_the_fixed_length_path(build):
    """FULL CUDA graphs capture uniform batches without query offsets."""
    metadata = build([4, 4, 4], varlen_decode=True)

    assert metadata.num_decodes == 3
    assert metadata.decode.q_len_per_req == 4
    assert metadata.decode.q_cu_seq_lens is None
