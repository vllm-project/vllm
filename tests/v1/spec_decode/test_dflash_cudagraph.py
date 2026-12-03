# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backends.mla.indexer import KpoolTailMetadataBuilder
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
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

    positions = captured_kwargs["positions"]
    assert isinstance(positions, torch.Tensor)
    assert positions.shape == (num_tokens,)
    assert torch.equal(positions, torch.zeros(num_tokens, dtype=torch.int64))

    # Mutating InputBuffers.positions in place must be visible through the
    # forwarded view so FULL graph replays observe updated positions.
    updated = torch.arange(100, 100 + num_tokens, dtype=torch.int64)
    input_buffers.positions[:num_tokens].copy_(updated)
    assert torch.equal(positions, updated)

    is_prefilling = captured_kwargs["is_prefilling"]
    assert isinstance(is_prefilling, torch.Tensor)
    assert is_prefilling.device.type == "cpu"
    assert is_prefilling.dtype == torch.bool
    assert is_prefilling.shape == (num_reqs,)
    assert not bool(is_prefilling.any())


def test_prepare_dflash_inputs_kpool_update() -> None:
    num_reqs = 4
    num_tokens = 4
    block_size = 16
    layer_name = "draft.layers.0"
    input_buffers = InputBuffers(
        max_num_reqs=4, max_num_tokens=16, device=torch.device("cpu")
    )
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
            return builder.build_for_cudagraph_capture(common_attn_metadata)

    attn_state = _prepare_dflash_inputs_to_capture(
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        input_buffers=input_buffers,
        block_tables=_make_dummy_block_tables(num_reqs, num_tokens),  # type: ignore[arg-type]
        attn_groups=[[_FakeAttnGroup()]],  # type: ignore[list-item]
        kv_cache_config=_make_dummy_kv_cache_config(layer_name),  # type: ignore[arg-type]
        max_model_len=128,
        skip_attn=False,
        causal=True,
    )

    assert attn_state.attn_metadata is not None
    metadata = attn_state.attn_metadata[layer_name]
    input_buffers.positions[:num_tokens].copy_(
        torch.arange(3, 3 + num_tokens, dtype=torch.int64)
    )
    builder.update_draft_decode_metadata(metadata)
    expected_slots = block_size + torch.remainder(
        input_buffers.positions[:num_tokens], block_size
    )
    assert torch.equal(metadata.slot_mapping[:num_tokens], expected_slots)
