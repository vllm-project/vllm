# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sizing and metadata tests for the MSA indexer's unified score buffer."""

import sys
from types import ModuleType

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import MLAAttentionSpec

if not current_platform.is_cuda():
    pytest.skip("The MSA indexer is CUDA-only.", allow_module_level=True)

from vllm.models.minimax_m3.nvidia.indexer_msa import (  # noqa: E402
    FMHA_MAX_K_TILES_ALIGN,
    MAX_SUPPORTED_K_TILES,
    MiniMaxM3IndexerMSAMetadataBuilder,
    _max_k_tiles_for_model_len,
)

PAGE_SIZE = 128
NUM_INDEX_HEADS = 4
MAX_NUM_BATCHED_TOKENS = 8192
QWEN3_DERIVED_MAX_MODEL_LEN = 40960


@pytest.mark.parametrize(
    ("max_model_len", "expected"),
    [
        (1, 128),
        (32768, 256),
        (40960, 384),
        (131072, 1024),
        (1048576, 8192),
        (1556480, 12160),
    ],
)
def test_max_k_tiles_for_model_len(max_model_len: int, expected: int) -> None:
    assert _max_k_tiles_for_model_len(max_model_len) == expected


@pytest.mark.parametrize("max_model_len", [0, -1])
def test_max_k_tiles_rejects_nonpositive_model_len(max_model_len: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        _max_k_tiles_for_model_len(max_model_len)


@pytest.mark.parametrize("max_model_len", [1556481, 2097152])
def test_max_k_tiles_rejects_context_over_limit(max_model_len: int) -> None:
    with pytest.raises(ValueError, match=str(MAX_SUPPORTED_K_TILES)):
        _max_k_tiles_for_model_len(max_model_len)


def _make_msa_builder(
    max_model_len: int,
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> MiniMaxM3IndexerMSAMetadataBuilder:
    if max_model_len > QWEN3_DERIVED_MAX_MODEL_LEN:
        monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    import vllm.models.minimax_m3.common.indexer as indexer

    monkeypatch.setattr(indexer, "get_tensor_model_parallel_world_size", lambda: 1)
    vllm_config = create_vllm_config(
        max_model_len=max_model_len,
        block_size=PAGE_SIZE,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
    )
    vllm_config.model_config.hf_config.index_n_heads = NUM_INDEX_HEADS
    spec = MLAAttentionSpec(
        block_size=PAGE_SIZE, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    return MiniMaxM3IndexerMSAMetadataBuilder(
        spec, ["test.indexer"], vllm_config, device
    )


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("max_model_len", "expected_k_tiles"),
    [(8192, 128), (32768, 256), (131072, 1024)],
)
def test_score_buffer_sizing(
    device_name: str,
    max_model_len: int,
    expected_k_tiles: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    builder = _make_msa_builder(max_model_len, torch.device(device_name), monkeypatch)
    assert builder.max_k_tiles == expected_k_tiles
    assert builder.unified_scores_buffer.shape == (
        MAX_NUM_BATCHED_TOKENS,
        NUM_INDEX_HEADS,
        expected_k_tiles,
    )


def _make_common_attn_metadata(
    batch: BatchSpec, device: torch.device
) -> CommonAttentionMetadata:
    common = create_common_attn_metadata(
        batch, PAGE_SIZE, device, arange_block_indices=True
    )
    common.positions = torch.cat(
        [
            torch.arange(seq_len - query_len, seq_len, device=device)
            for seq_len, query_len in zip(batch.seq_lens, batch.query_lens)
        ]
    )
    return common


def _install_fmha_plan_stub(
    monkeypatch: pytest.MonkeyPatch, natural_k_tiles: int | None = None
) -> None:
    def _fmha_sm100_plan(qo_lens, kv_lens, num_heads, **kwargs):
        tiles = (
            natural_k_tiles
            if natural_k_tiles is not None
            else _max_k_tiles_for_model_len(int(kv_lens.max()))
        )
        assert tiles % FMHA_MAX_K_TILES_ALIGN == 0
        return {"max_k_tiles": tiles}

    fmha_sm100 = ModuleType("vllm.third_party.fmha_sm100")
    fmha_sm100.__path__ = []
    api = ModuleType("vllm.third_party.fmha_sm100.api")
    monkeypatch.setattr(api, "_fmha_sm100_plan", _fmha_sm100_plan, raising=False)
    monkeypatch.setattr(fmha_sm100, "api", api, raising=False)

    import vllm.third_party as third_party

    monkeypatch.setattr(third_party, "fmha_sm100", fmha_sm100, raising=False)
    monkeypatch.setitem(sys.modules, "vllm.third_party", third_party)
    monkeypatch.setitem(sys.modules, "vllm.third_party.fmha_sm100", fmha_sm100)
    monkeypatch.setitem(sys.modules, "vllm.third_party.fmha_sm100.api", api)


@pytest.mark.parametrize(
    ("batch", "expected_decodes", "expected_prefills"),
    [
        pytest.param(
            BatchSpec(seq_lens=[512, 1024, 2048], query_lens=[1, 1, 1]),
            3,
            0,
            id="decode",
        ),
        pytest.param(
            BatchSpec(seq_lens=[2560, 3072], query_lens=[64, 96]), 0, 2, id="prefill"
        ),
        pytest.param(
            BatchSpec(seq_lens=[2305, 2561, 2624, 2720], query_lens=[1, 1, 64, 96]),
            2,
            2,
            id="mixed",
        ),
    ],
)
def test_build_binds_score_buffer(
    batch: BatchSpec,
    expected_decodes: int,
    expected_prefills: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cpu")
    builder = _make_msa_builder(32768, device, monkeypatch)
    _install_fmha_plan_stub(monkeypatch)
    common = _make_common_attn_metadata(batch, device)

    for md in (builder.build(0, common), builder.build(0, common)):
        assert md.unified_scores is not None
        assert md.unified_scores.shape == (
            common.num_actual_tokens,
            NUM_INDEX_HEADS,
            builder.max_k_tiles,
        )
        assert torch.all(torch.isneginf(md.unified_scores))
        assert md.unified_scores.data_ptr() == builder.unified_scores_buffer.data_ptr()
        assert md.max_k_tiles == builder.max_k_tiles
        assert (md.num_decodes, md.num_prefills) == (
            expected_decodes,
            expected_prefills,
        )
        if expected_prefills > 0:
            assert md.prefill_msa is not None
            assert md.prefill_msa.plan["max_k_tiles"] == builder.max_k_tiles
        else:
            assert md.prefill_msa is None


def test_build_rejects_plan_wider_than_score_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cpu")
    builder = _make_msa_builder(32768, device, monkeypatch)
    _install_fmha_plan_stub(
        monkeypatch, natural_k_tiles=builder.max_k_tiles + FMHA_MAX_K_TILES_ALIGN
    )
    common = _make_common_attn_metadata(
        BatchSpec(seq_lens=[4096], query_lens=[64]), device
    )
    with pytest.raises(AssertionError):
        builder.build(0, common)
