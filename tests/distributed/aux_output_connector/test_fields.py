# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `FIELD_BINDERS` registry and `hidden_states` object delivery."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.distributed.aux_output_connector.utils import (
    DictObjectStore,
    wait_for_writer,
)
from vllm.config.aux_output import AuxOutputConfig
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
)
from vllm.distributed.aux_output_connector.fields import (
    FIELD_BINDERS,
    HIDDEN_STATES,
    AuxFieldCapturer,
    FieldCaptureContext,
)
from vllm.distributed.aux_output_connector.object_store import (
    AuxObjectWriter,
    AuxRowsMisaligned,
    cp_token_ranges,
    read_aux_tensors,
    read_aux_tensors_batch,
    verify_aux_rows,
)
from vllm.distributed.aux_output_connector.worker import (
    ObjectAuxOutputWorkerConnector,
)

pytestmark = pytest.mark.cpu_test


def _make_vllm_config(aux_cfg: AuxOutputConfig) -> SimpleNamespace:
    return SimpleNamespace(
        aux_output_config=aux_cfg,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
        max_concurrent_batches=2,
    )


def test_field_binders_snapshot_bfloat16_and_extensibility(monkeypatch):
    aux_cfg = AuxOutputConfig(
        enable_return_hidden_states=True, object_key_prefix="run-1"
    )
    vllm_cfg = _make_vllm_config(aux_cfg)
    capturer = AuxFieldCapturer(torch.nn.Linear(8, 8), vllm_cfg)

    hs = torch.randn((10, 8), dtype=torch.bfloat16)
    tensors, meta = capturer.snapshot(6, FieldCaptureContext(hidden_states=hs))
    assert meta == {"hidden_states_dtype": "bfloat16"}
    assert tensors[HIDDEN_STATES].dtype == torch.int16
    assert tensors[HIDDEN_STATES].shape == (6, 8)
    assert torch.equal(tensors[HIDDEN_STATES].view(torch.bfloat16), hs[:6])

    # Snapshot must be decoupled from subsequent in-place overwrites of hs.
    expected = hs[:6].clone()
    hs.zero_()
    assert torch.equal(tensors[HIDDEN_STATES].view(torch.bfloat16), expected)

    with pytest.raises(ValueError, match="requires LM-head hidden_states"):
        capturer.snapshot(6, FieldCaptureContext(hidden_states=None))

    # Registering a new custom field requires zero changes to AuxFieldCapturer.
    custom_data = torch.arange(24, dtype=torch.int32).reshape(6, 4)
    monkeypatch.setitem(
        FIELD_BINDERS,
        "custom_probe",
        lambda _model, _cfg: (
            lambda num_rows, _ctx: (
                custom_data[:num_rows].clone(),
                {"tag": "v1"},
            )
        ),
    )
    custom_cfg = SimpleNamespace(
        aux_output_config=SimpleNamespace(
            aux_fields=frozenset({HIDDEN_STATES, "custom_probe"})
        )
    )
    cap2 = AuxFieldCapturer(torch.nn.Linear(4, 4), custom_cfg)  # type: ignore[arg-type]
    t2, m2 = cap2.snapshot(4, FieldCaptureContext(hidden_states=expected))
    assert set(t2) == {HIDDEN_STATES, "custom_probe"}
    assert m2 == {"hidden_states_dtype": "bfloat16", "tag": "v1"}
    assert torch.equal(t2["custom_probe"], custom_data[:4])


def test_worker_standalone_hidden_states_end_to_end_and_cp_read(monkeypatch):
    """Dense-model teacher (`enable_return_routed_experts=False`,
    `enable_return_hidden_states=True`) writes BF16 hidden_states + token_ids
    via `ObjectAuxOutputWorkerConnector` and reads back bit-exact full & CP slices."""
    store = DictObjectStore()
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.create_aux_object_store",
        lambda _name, _extra: store,
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_tp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pcp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=True),
    )

    aux_cfg = AuxOutputConfig(
        enable_return_routed_experts=False,
        enable_return_hidden_states=True,
        object_key_prefix="teacher-run",
    )
    worker = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(aux_cfg),  # type: ignore[arg-type]
        model=torch.nn.Linear(16, 16),
    )
    assert worker._capturer is None
    assert worker._field_capturer is None
    worker.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]
    assert worker._field_capturer is not None

    # Step 1: 16 tokens split across 4 blocks of 4 tokens
    block_size = 4
    n_tok = 16
    token_ids = torch.arange(100, 100 + n_tok, dtype=torch.int32)
    hidden = torch.randn((n_tok, 16), dtype=torch.bfloat16)
    spans = [
        (f"teacher-run/g0/b{i}", i * block_size, (i + 1) * block_size) for i in range(4)
    ]

    worker.begin_step(
        AuxOutputConnectorMetadata(
            generation=0,
            requests={"req-1": 0},
            block_hashes={},
            finished_requests=(),
            object_runs=["req-1"],
            object_block_size=block_size,
        )
    )
    input_batch = SimpleNamespace(
        req_ids=["req-1"],
        query_start_loc_np=np.array([0, n_tok], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        input_ids=token_ids,
    )
    pending = worker.prepare_output(
        input_batch, FieldCaptureContext(hidden_states=hidden)
    )  # type: ignore[arg-type]
    assert pending is not None
    pending.enqueue_cpu_copy(
        num_sampled=np.array([1], dtype=np.int32),
        num_rejected=np.array([0], dtype=np.int32),
    )
    assert worker.process_output(pending) == {}
    worker.begin_step(
        AuxOutputConnectorMetadata(
            generation=0,
            requests={},
            block_hashes={},
            finished_requests={"req-1"},
            object_writes={"req-1": spans},
        )
    )
    assert worker._writer is not None
    wait_for_writer(worker._writer)

    # Full read back: BF16 bit-exact + verify_aux_rows pass
    got_hs, got_tids, got_pos = read_aux_tensors(store, spans, HIDDEN_STATES)
    assert got_hs.dtype == torch.bfloat16
    assert torch.equal(got_hs, hidden)
    verify_aux_rows(token_ids.numpy(), np.arange(n_tok), got_tids, got_pos)

    # Pre-allocated torch.bfloat16 CPU tensor receives scatter directly (zero copy).
    out_bf16 = torch.empty((n_tok + 4, 16), dtype=torch.bfloat16)
    got_out, _, _ = read_aux_tensors(store, spans, HIDDEN_STATES, out=out_bf16)
    assert got_out.dtype == torch.bfloat16
    assert got_out.shape == (n_tok, 16)
    assert got_out.data_ptr() == out_bf16.data_ptr()
    assert torch.equal(got_out, hidden)

    # Wrong token_ids must raise AuxRowsMisaligned
    bad_tids = token_ids.numpy().copy()
    bad_tids[5] += 999
    with pytest.raises(AuxRowsMisaligned):
        verify_aux_rows(bad_tids, np.arange(n_tok), got_tids, got_pos)

    # Selective CP=4 Zigzag read (rank 0 -> [0, 2) and [14, 16))
    ranges = cp_token_ranges(n_tok, 0, 4, zigzag=True)
    batch_out_buf = torch.empty((1, 4, 16), dtype=torch.bfloat16)
    batch_out = read_aux_tensors_batch(
        store, [spans], HIDDEN_STATES, out=batch_out_buf, token_ranges_list=[ranges]
    )
    cp_hs, cp_tids, cp_pos = batch_out[0]
    expected_cp = torch.cat([hidden[0:2], hidden[14:16]], dim=0)
    assert cp_hs.data_ptr() == batch_out_buf.data_ptr()
    assert torch.equal(cp_hs, expected_cp)
    verify_aux_rows(
        np.concatenate([token_ids.numpy()[0:2], token_ids.numpy()[14:16]]),
        np.array([0, 1, 14, 15], dtype=np.int64),
        cp_tids,
        cp_pos,
    )

    worker.close()


def test_non_owning_pp_rank_skips_field_binding_and_writer(monkeypatch):
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_tp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pcp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=False),
    )
    aux_cfg = AuxOutputConfig(
        enable_return_routed_experts=False,
        enable_return_hidden_states=True,
        object_key_prefix="teacher-run",
    )
    worker = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(aux_cfg),  # type: ignore[arg-type]
        model=torch.nn.Linear(16, 16),
    )
    worker.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]
    assert worker._writer is None
    assert worker._field_capturer is None
    assert not worker._owns_output()
    worker.close()


def test_read_aux_tensors_generic_field_preallocated_out_and_fp16():
    store = DictObjectStore()
    writer = AuxObjectWriter(store, timeout_s=5.0)
    fp16 = torch.randn((8, 12), dtype=torch.float16)
    tids = np.arange(8, dtype=np.int32)
    writer.put(
        [
            (
                "run/g/b0",
                {"custom_embeds": fp16[:4].numpy(), "token_ids": tids[:4]},
                {"start": "0", "custom_embeds_dtype": "float16"},
            ),
            (
                "run/g/b1",
                {"custom_embeds": fp16[4:].numpy(), "token_ids": tids[4:]},
                {"start": "4", "custom_embeds_dtype": "float16"},
            ),
        ]
    )
    wait_for_writer(writer)
    out = np.empty((8, 12), dtype=np.float16)
    got, got_tids, got_pos = read_aux_tensors(
        store, [("run/g/b0", 0, 4), ("run/g/b1", 4, 8)], "custom_embeds", out=out
    )
    assert got.dtype == torch.float16
    assert torch.equal(got, fp16)
    verify_aux_rows(tids, np.arange(8), got_tids, got_pos)
    writer.close()
