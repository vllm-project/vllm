# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Cohere embed protocol: build_typed_embeddings and its
underlying packing helpers, plus Cohere-specific serving helpers."""

import struct
from unittest.mock import Mock

import pybase64 as base64
import pytest
import torch

from vllm.config import ModelConfig, PoolerConfig
from vllm.entrypoints.pooling.embed.protocol import (
    CohereEmbedByTypeEmbeddings,
    EmbeddingCompletionRequest,
    build_typed_embeddings,
)
from vllm.entrypoints.serve.utils.api_utils import create_json_response
from vllm.outputs import PoolingOutput, PoolingRequestOutput
from vllm.renderers import TokenizeParams


def _build_from_rows(rows, embedding_types):
    outputs = [
        PoolingRequestOutput(
            request_id=str(i),
            outputs=PoolingOutput(torch.tensor(row, dtype=torch.float64)),
            prompt_token_ids=[],
            num_cached_tokens=0,
            finished=True,
        )
        for i, row in enumerate(rows)
    ]
    response = create_json_response(build_typed_embeddings(outputs, embedding_types))
    return CohereEmbedByTypeEmbeddings.model_validate_json(response.body)


@pytest.fixture
def sample_embeddings() -> list[list[float]]:
    return [
        [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8],
        [-0.05, 0.15, -0.25, 0.35, -0.45, 0.55, -0.65, 0.75],
    ]


class TestBuildTypedEmbeddingsFloat:
    def test_float_passthrough(self, sample_embeddings: list[list[float]]):
        result = _build_from_rows(sample_embeddings, ["float"])
        assert result.float == sample_embeddings
        assert result.binary is None

    def test_empty_input(self):
        result = _build_from_rows([], ["float"])
        assert result.float == []


class TestBuildTypedEmbeddingsBinary:
    def test_binary_packing(self):
        # 8 values: positive->1, negative->0 => bits: 10101010 = 0xAA = 170
        # signed: 170 - 128 = 42
        embs = [[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]]
        result = _build_from_rows(embs, ["binary"])
        assert result.binary is not None
        assert result.binary[0] == [42]

    def test_ubinary_packing(self):
        embs = [[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]]
        result = _build_from_rows(embs, ["ubinary"])
        assert result.ubinary is not None
        assert result.ubinary[0] == [170]  # 0b10101010

    def test_binary_all_positive(self):
        embs = [[0.1] * 8]
        result = _build_from_rows(embs, ["binary"])
        assert result.binary is not None
        # all bits = 1 => 0xFF = 255, signed: 255 - 128 = 127
        assert result.binary[0] == [127]

    def test_binary_all_negative(self):
        embs = [[-0.1] * 8]
        result = _build_from_rows(embs, ["binary"])
        assert result.binary is not None
        # all bits = 0, signed: 0 - 128 = -128
        assert result.binary[0] == [-128]

    def test_binary_dimension_is_eighth(self, sample_embeddings: list[list[float]]):
        result = _build_from_rows(sample_embeddings, ["binary"])
        assert result.binary is not None
        for orig, packed in zip(sample_embeddings, result.binary):
            assert len(packed) == len(orig) // 8

    def test_zero_treated_as_positive(self):
        embs = [[0.0] * 8]
        result = _build_from_rows(embs, ["binary"])
        assert result.binary is not None
        # 0.0 >= 0 is True, so bit=1 for all => 127 (signed)
        assert result.binary[0] == [127]

    def test_negative_zero_treated_as_positive(self):
        """Packing follows `value >= 0`, not the IEEE-754 sign bit.

        `-0.0 >= 0` is True, so these bits must be set. An implementation
        reading the sign bit instead would pack -128 here.
        """
        result = _build_from_rows([[-0.0] * 8], ["binary"])
        assert result.binary is not None
        assert result.binary[0] == [127]

    def test_negative_denormal_treated_as_negative(self):
        """Sign is decided at float64 precision.

        The smallest float64 denormal underflows to -0.0 in float32, where
        `>= 0` is True; narrowing the comparison would wrongly pack 127.
        """
        result = _build_from_rows([[-5e-324] * 8], ["binary"])
        assert result.binary is not None
        assert result.binary[0] == [-128]

    def test_empty_input(self):
        result = _build_from_rows([], ["binary", "ubinary"])
        assert result.binary == []
        assert result.ubinary == []

    @pytest.mark.parametrize("embs", [[0.1] * 8, [[[0.1] * 8] * 2]], ids=["1d", "3d"])
    def test_non_2d_input_raises(self, embs):
        """A malformed batch must raise rather than pack along the last axis.

        Packing a 1D or 3D input would silently emit wrongly shaped
        `binary`/`ubinary` values instead of reporting an error.
        """
        with pytest.raises(ValueError, match="2D batch"):
            _build_from_rows(embs, ["binary"])

    def test_non_multiple_of_8_raises(self):
        embs = [[0.1] * 7]
        with pytest.raises(ValueError, match="multiple of 8"):
            _build_from_rows(embs, ["binary"])

    def test_ubinary_non_multiple_of_8_raises(self):
        embs = [[0.1] * 10]
        with pytest.raises(ValueError, match="multiple of 8"):
            _build_from_rows(embs, ["ubinary"])


class TestBuildTypedEmbeddingsBase64:
    @pytest.mark.parametrize(
        "types",
        [["base64"], ["base64", "base64"], ["base64", "float", "base64"]],
    )
    def test_base64_roundtrip(self, sample_embeddings: list[list[float]], types):
        result = _build_from_rows(sample_embeddings, types)
        assert result.model_dump(exclude_none=True).keys() == set(types)
        assert result.base64 is not None
        for row, encoded in zip(sample_embeddings, result.base64, strict=True):
            assert base64.b64decode(encoded) == struct.pack(f"<{len(row)}f", *row)

    def test_base64_byte_length(self):
        embs = [[0.1, 0.2, 0.3]]
        result = _build_from_rows(embs, ["base64"])
        assert result.base64 is not None
        raw = base64.b64decode(result.base64[0])
        assert len(raw) == 3 * 4  # 3 floats * 4 bytes each


class TestBuildTypedEmbeddingsMultiple:
    def test_all_types_at_once(self, sample_embeddings: list[list[float]]):
        result = _build_from_rows(
            sample_embeddings,
            ["float", "binary", "ubinary", "base64"],
        )
        assert result.float is not None
        assert result.binary is not None
        assert result.ubinary is not None
        assert result.base64 is not None

    def test_subset_types(self, sample_embeddings: list[list[float]]):
        result = _build_from_rows(sample_embeddings, ["float", "binary"])
        assert result.float is not None
        assert result.binary is not None
        assert result.ubinary is None
        assert result.base64 is None

    def test_unknown_type_ignored(self, sample_embeddings: list[list[float]]):
        result = _build_from_rows(sample_embeddings, ["float", "unknown_type"])
        assert result.float is not None


def _embedding_model_config(
    *,
    max_model_len: int = 128,
    max_embed_len: int | None = None,
    enable_chunked_processing: bool = False,
) -> Mock:
    model_config = Mock(spec=ModelConfig)
    model_config.max_model_len = max_model_len
    model_config.encoder_config = None
    model_config.pooler_config = PoolerConfig(
        seq_pooling_type="CLS",
        max_embed_len=max_embed_len,
        enable_chunked_processing=enable_chunked_processing,
    )
    return model_config


class TestMaxEmbedLenCapsInput:
    """`build_tok_params` used to enforce `max_embed_len` indirectly, by
    setting `max_output_tokens = max_model_len - max_embed_len` and relying on
    `max_input_tokens == max_total_tokens - max_output_tokens`. The cap is now
    expressed directly as `max_total_tokens`."""

    def test_non_chunked_max_embed_len_caps_input(self):
        cfg = _embedding_model_config(max_model_len=128, max_embed_len=64)
        default_tok_params = TokenizeParams(max_total_tokens=cfg.max_model_len)

        tok_params = EmbeddingCompletionRequest(model="m", input="hi").build_tok_params(
            cfg, default_tok_params
        )

        assert tok_params.max_input_tokens == 64
        assert tok_params.max_output_tokens == 0

    def test_chunked_max_embed_len_caps_input(self):
        cfg = _embedding_model_config(
            max_model_len=128, max_embed_len=64, enable_chunked_processing=True
        )
        default_tok_params = TokenizeParams(max_total_tokens=cfg.max_model_len)

        tok_params = EmbeddingCompletionRequest(model="m", input="hi").build_tok_params(
            cfg, default_tok_params
        )

        assert tok_params.max_input_tokens == 64
        assert tok_params.max_output_tokens == 0

    def test_no_max_embed_len_falls_back_to_model_len(self):
        cfg = _embedding_model_config(max_model_len=128)
        default_tok_params = TokenizeParams(max_total_tokens=cfg.max_model_len)

        tok_params = EmbeddingCompletionRequest(model="m", input="hi").build_tok_params(
            cfg, default_tok_params
        )

        assert tok_params.max_input_tokens == 128
        assert tok_params.max_output_tokens == 0
