# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.v1.attention.backends.mla.indexer import KpoolTailMetadataBuilder
from vllm.v1.attention.backends.utils import (
    CommonAttentionMetadata,
    split_decodes_and_prefills,
)
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash import cudagraph as dflash_cudagraph
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import (
    _prepare_dflash_inputs_to_capture,
)


def _make_dummy_block_tables(
    num_reqs: int, num_tokens: int, num_blocks: int = 4
) -> SimpleNamespace:
    block_table = torch.ones((num_reqs, num_blocks), dtype=torch.int32)
    slot_mappings = torch.zeros((1, num_tokens), dtype=torch.int64)
    return SimpleNamespace(
        cp_size=1,
        get_dummy_block_tables=lambda n: [block_table[:n]],
        get_dummy_slot_mappings=lambda t: slot_mappings[:, :t],
    )


def _make_dummy_kv_cache_config(layer_name: str = "draft.layers.0") -> SimpleNamespace:
    return SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[layer_name])])


def test_prepare_dflash_inputs_forwards_positions_and_is_prefilling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_reqs = 3
    num_tokens = 12
    input_buffers = InputBuffers(
        max_num_reqs=4, max_num_tokens=16, device=torch.device("cpu")
    )
    block_tables = _make_dummy_block_tables(num_reqs, num_tokens)
    kv_cache_config = _make_dummy_kv_cache_config()

    captured_kwargs: dict[str, object] = {}

    def fake_build_attn_metadata(**kwargs: object) -> dict[str, object]:
        captured_kwargs.update(kwargs)
        return {"draft.layers.0": "sentinel_metadata"}

    monkeypatch.setattr(
        dflash_cudagraph, "build_attn_metadata", fake_build_attn_metadata
    )

    attn_state = _prepare_dflash_inputs_to_capture(
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        input_buffers=input_buffers,
        block_tables=block_tables,  # type: ignore[arg-type]
        attn_groups=[[]],
        kv_cache_config=kv_cache_config,  # type: ignore[arg-type]
        max_model_len=128,
        skip_attn=False,
        causal=True,
    )

    assert attn_state.attn_metadata == {"draft.layers.0": "sentinel_metadata"}
    assert "positions" in captured_kwargs
    assert "is_prefilling" in captured_kwargs

    positions = captured_kwargs["positions"]
    assert isinstance(positions, torch.Tensor)
    assert positions.shape == (num_tokens,)
    assert torch.equal(positions, torch.zeros(num_tokens, dtype=torch.int64))

    # Mutating the persistent InputBuffers.positions buffer in place must be
    # immediately visible through the forwarded positions view.
    updated = torch.arange(100, 100 + num_tokens, dtype=torch.int64)
    input_buffers.positions[:num_tokens].copy_(updated)
    assert torch.equal(positions, updated)

    is_prefilling = captured_kwargs["is_prefilling"]
    assert isinstance(is_prefilling, torch.Tensor)
    assert is_prefilling.device.type == "cpu"
    assert is_prefilling.dtype == torch.bool
    assert is_prefilling.shape == (num_reqs,)
    assert not bool(is_prefilling.any())


def test_prepare_dflash_inputs_skip_attn_piecewise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_reqs = 2
    num_tokens = 8
    input_buffers = InputBuffers(
        max_num_reqs=4, max_num_tokens=16, device=torch.device("cpu")
    )
    block_tables = _make_dummy_block_tables(num_reqs, num_tokens)
    kv_cache_config = _make_dummy_kv_cache_config()

    mock_build = MagicMock()
    monkeypatch.setattr(dflash_cudagraph, "build_attn_metadata", mock_build)

    attn_state = _prepare_dflash_inputs_to_capture(
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        input_buffers=input_buffers,
        block_tables=block_tables,  # type: ignore[arg-type]
        attn_groups=[[]],
        kv_cache_config=kv_cache_config,  # type: ignore[arg-type]
        max_model_len=128,
        skip_attn=True,
        causal=True,
    )

    mock_build.assert_not_called()
    assert attn_state.attn_metadata is None
    assert "draft.layers.0" in attn_state.slot_mappings


def test_prepare_dflash_inputs_consumers_kpool_and_split_decodes() -> None:
    num_reqs = 4
    num_tokens = 4
    block_size = 16
    layer_name = "draft.layers.0"
    input_buffers = InputBuffers(
        max_num_reqs=4, max_num_tokens=16, device=torch.device("cpu")
    )
    block_tables = _make_dummy_block_tables(num_reqs, num_tokens)
    kv_cache_config = _make_dummy_kv_cache_config(layer_name)

    kv_cache_spec = SimpleNamespace(block_size=block_size)
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16)
    )
    builder = KpoolTailMetadataBuilder(
        kv_cache_spec=kv_cache_spec,  # type: ignore[arg-type]
        layer_names=[layer_name],
        vllm_config=vllm_config,  # type: ignore[arg-type]
        device=torch.device("cpu"),
    )

    captured_common: list[CommonAttentionMetadata] = []

    class _FakeAttnGroup:
        def __init__(self) -> None:
            self.layer_names = [layer_name]
            self.kv_cache_spec = kv_cache_spec
            self.metadata_builders = [builder]

        def get_metadata_builder(self, ubatch_idx: int = 0) -> KpoolTailMetadataBuilder:
            return builder

        def build_metadata_for_cudagraph_capture(
            self,
            common_attn_metadata: CommonAttentionMetadata,
            ubatch_idx: int = 0,
        ):
            captured_common.append(common_attn_metadata)
            return builder.build_for_cudagraph_capture(common_attn_metadata)

    attn_state = _prepare_dflash_inputs_to_capture(
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        input_buffers=input_buffers,
        block_tables=block_tables,  # type: ignore[arg-type]
        attn_groups=[[_FakeAttnGroup()]],  # type: ignore[list-item]
        kv_cache_config=kv_cache_config,  # type: ignore[arg-type]
        max_model_len=128,
        skip_attn=False,
        causal=True,
    )

    assert attn_state.attn_metadata is not None
    metadata = attn_state.attn_metadata[layer_name]
    assert len(captured_common) == 1
    common = captured_common[0]

    # Forwarded positions allow KpoolTailMetadataBuilder.update_draft_decode_metadata()
    # to succeed and observe in-place updates written to input_buffers.positions.
    input_buffers.positions[:num_tokens].copy_(
        torch.arange(3, 3 + num_tokens, dtype=torch.int64)
    )
    builder.update_draft_decode_metadata(metadata)
    expected_slots = block_size + torch.remainder(
        input_buffers.positions[:num_tokens], block_size
    )
    assert torch.equal(metadata.slot_mapping[:num_tokens], expected_slots)

    # Forwarded is_prefilling allows split_decodes_and_prefills(...,
    # treat_short_extends_as_decodes=False) to succeed and classify all
    # dummy requests as decodes.
    num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
        split_decodes_and_prefills(
            common,
            decode_threshold=common.max_query_len,
            treat_short_extends_as_decodes=False,
        )
    )
    assert (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens) == (
        num_reqs,
        0,
        num_tokens,
        0,
    )

    # Regression controls: omitting either field raises AssertionError.
    common_without_fields = CommonAttentionMetadata(
        query_start_loc=common.query_start_loc,
        query_start_loc_cpu=common.query_start_loc_cpu,
        seq_lens=common.seq_lens,
        num_reqs=common.num_reqs,
        num_actual_tokens=common.num_actual_tokens,
        max_query_len=common.max_query_len,
        max_seq_len=common.max_seq_len,
        block_table_tensor=common.block_table_tensor,
        slot_mapping=common.slot_mapping,
        causal=common.causal,
        positions=None,
        is_prefilling=None,
    )
    metadata_without_positions = builder.build_for_cudagraph_capture(
        common_without_fields
    )
    with pytest.raises(AssertionError):
        builder.update_draft_decode_metadata(metadata_without_positions)

    with pytest.raises(AssertionError):
        split_decodes_and_prefills(
            common_without_fields,
            decode_threshold=common_without_fields.max_query_len,
            treat_short_extends_as_decodes=False,
        )
