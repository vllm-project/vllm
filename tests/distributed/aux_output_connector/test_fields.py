# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for `FIELD_BINDERS` registry, `hidden_states`, and `topk_logprobs`."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tests.config_utils import create_test_vllm_config
from tests.distributed.aux_output_connector.utils import (
    DictObjectStore,
    wait_for_writer,
)
from vllm.config.aux_output import AuxOutputConfig
from vllm.config.cache import CacheConfig
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
)
from vllm.distributed.aux_output_connector.fields import (
    FIELD_BINDERS,
    HIDDEN_STATES,
    TOPK_LOGPROBS,
    TOPK_TOKEN_IDS,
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
    configure_hidden_state_layers,
)
from vllm.model_executor.models.interfaces import SupportsEagle3
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

pytestmark = pytest.mark.cpu_test


def _make_vllm_config(aux_cfg: AuxOutputConfig) -> SimpleNamespace:
    return SimpleNamespace(
        aux_output_config=aux_cfg,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128),
        max_concurrent_batches=2,
    )


class _FakeLogitsProcessor:
    def __init__(
        self,
        org_vocab_size: int,
        *,
        logits_as_input: bool = False,
    ) -> None:
        self.org_vocab_size = org_vocab_size
        self.logits_as_input = logits_as_input
        self.call_row_counts: list[int] = []

    def get_top_k_tokens(
        self,
        lm_head,
        hidden_states: torch.Tensor,
        k: int,
        embedding_bias: torch.Tensor | None = None,
        *,
        return_log_probs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert return_log_probs is True
        self.call_row_counts.append(len(hidden_states))
        logits = hidden_states.float() @ lm_head.weight.float().T
        if embedding_bias is not None:
            logits = logits + embedding_bias.float()
        values, ids = torch.log_softmax(logits, dim=-1).topk(k, dim=-1)
        return ids, values


def _make_lm_model(
    hidden_dim: int,
    vocab_size: int,
    *,
    tp_size: int = 1,
    with_bias: bool = False,
    vlm_wrapper: bool = False,
    logits_as_input: bool = False,
) -> tuple[torch.nn.Module, _FakeLogitsProcessor, SimpleNamespace]:
    weight = torch.randn((vocab_size, hidden_dim), dtype=torch.float32)
    bias = torch.randn(vocab_size, dtype=torch.float32) if with_bias else None
    lm_head = SimpleNamespace(
        weight=weight,
        bias=bias,
        tp_size=tp_size,
        num_embeddings_per_partition=vocab_size // tp_size,
    )
    lp = _FakeLogitsProcessor(vocab_size, logits_as_input=logits_as_input)
    inner = torch.nn.Module()
    inner.lm_head = lm_head  # type: ignore[assignment]
    inner.logits_processor = lp  # type: ignore[assignment]
    if not vlm_wrapper:
        return inner, lp, lm_head

    outer = torch.nn.Module()
    outer.language_model = inner
    outer.get_language_model = lambda: inner  # type: ignore[method-assign]
    return outer, lp, lm_head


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

    # Registering a plain callable binder requires zero changes to AuxFieldCapturer.
    custom_data = torch.arange(24, dtype=torch.int32).reshape(6, 4)
    monkeypatch.setitem(
        FIELD_BINDERS,
        "custom_probe",
        lambda _model, _cfg: (
            lambda num_rows, _ctx: (
                {"custom_probe": custom_data[:num_rows].clone()},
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


@pytest.mark.parametrize("vlm_wrapper", [False, True], ids=["llm", "vlm"])
def test_topk_logprobs_binder_chunking_tp_scaling_and_validation(
    monkeypatch, vlm_wrapper
):
    import vllm.distributed.aux_output_connector.fields as aux_fields
    import vllm.v1.worker.gpu.sample.prompt_logprob as plp

    monkeypatch.setattr(
        aux_fields,
        "_TOPK_LOGITS_BUDGET_BYTES",
        2 * 32 * aux_fields._TOPK_LOGITS_BYTES_PER_ELEM,
    )
    monkeypatch.setattr(plp, "TOPK_MAX_ELEMENTS", 1024)

    # vocab_per_rank=16 (tp_size=2) doubles rows from 2 -> 4, so 9 rows run [4, 4, 1].
    model, lp, lm_head = _make_lm_model(
        hidden_dim=8, vocab_size=32, tp_size=2, with_bias=True, vlm_wrapper=vlm_wrapper
    )
    aux_cfg = AuxOutputConfig(return_topk_logprobs=5, object_key_prefix="topk-1")
    capturer = AuxFieldCapturer(model, _make_vllm_config(aux_cfg))  # type: ignore[arg-type]

    # Zero rows must not invoke get_top_k_tokens.
    hs = torch.randn((11, 8), dtype=torch.bfloat16)
    empty_t, empty_m = capturer.snapshot(0, FieldCaptureContext(hidden_states=hs))
    assert lp.call_row_counts == []
    assert empty_m == {}
    assert empty_t[TOPK_TOKEN_IDS].shape == (0, 5)
    assert empty_t[TOPK_TOKEN_IDS].dtype == torch.int32
    assert empty_t[TOPK_LOGPROBS].shape == (0, 5)
    assert empty_t[TOPK_LOGPROBS].dtype == torch.float32

    tensors, meta = capturer.snapshot(9, FieldCaptureContext(hidden_states=hs))
    assert lp.call_row_counts == [4, 4, 1]
    assert meta == {}
    assert tensors[TOPK_TOKEN_IDS].dtype == torch.int32
    assert tensors[TOPK_LOGPROBS].dtype == torch.float32
    expected_logits = hs[:9].float() @ lm_head.weight.T + lm_head.bias
    exp_vals, exp_ids = torch.log_softmax(expected_logits, dim=-1).topk(5, dim=-1)
    assert torch.equal(tensors[TOPK_TOKEN_IDS], exp_ids.to(torch.int32))
    torch.testing.assert_close(tensors[TOPK_LOGPROBS], exp_vals)

    with pytest.raises(ValueError, match="requires LM-head hidden_states"):
        capturer.snapshot(4, FieldCaptureContext(hidden_states=None))

    # Validation guards: k > org_vocab_size, k > shard size, logits_as_input,
    # and models without logits_processor / lm_head.
    bad_vocab_cfg = _make_vllm_config(
        AuxOutputConfig(return_topk_logprobs=64, object_key_prefix="topk-1")
    )
    with pytest.raises(ValueError, match="exceeds vocab_size"):
        AuxFieldCapturer(model, bad_vocab_cfg)  # type: ignore[arg-type]

    bad_shard_cfg = _make_vllm_config(
        AuxOutputConfig(return_topk_logprobs=20, object_key_prefix="topk-1")
    )
    with pytest.raises(ValueError, match="per-TP-rank vocab shard size"):
        AuxFieldCapturer(model, bad_shard_cfg)  # type: ignore[arg-type]

    lai_model, _, _ = _make_lm_model(8, 32, logits_as_input=True)
    with pytest.raises(ValueError, match="logits_as_input"):
        AuxFieldCapturer(lai_model, _make_vllm_config(aux_cfg))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="logits_processor.get_top_k_tokens"):
        AuxFieldCapturer(torch.nn.Linear(8, 8), _make_vllm_config(aux_cfg))  # type: ignore[arg-type]


def test_worker_tp_collective_and_non_owning_rank_isolation(monkeypatch):
    """Non-zero TP ranks on the last PP stage must execute collective binders
    (like `topk_logprobs`) in lockstep with TP0 while skipping non-collective
    binders (like `hidden_states`) and returning `None` (no D2H / no writes)."""
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_tp_group",
        lambda: SimpleNamespace(is_first_rank=False),
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pcp_group",
        lambda: SimpleNamespace(is_first_rank=True),
    )
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=True),
    )

    # 1) hidden_states only -> non-zero TP rank skips binding & prepare_output.
    hs_only_cfg = AuxOutputConfig(
        enable_return_hidden_states=True, object_key_prefix="tp-test"
    )
    w_hs = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(hs_only_cfg),  # type: ignore[arg-type]
        model=torch.nn.Linear(8, 8),
    )
    w_hs.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]
    assert w_hs._writer is None
    assert w_hs._field_capturer is None
    assert not w_hs._owns_output()
    w_hs.close()

    # 2) topk_logprobs + hidden_states -> non-zero TP rank binds ONLY topk_logprobs
    # and runs its collective in prepare_output without creating PendingAuxOutput.
    model, lp, _ = _make_lm_model(hidden_dim=8, vocab_size=32, tp_size=2)
    both_cfg = AuxOutputConfig(
        enable_return_hidden_states=True,
        return_topk_logprobs=4,
        object_key_prefix="tp-test",
    )
    w_tp1 = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(both_cfg),  # type: ignore[arg-type]
        model=model,
    )
    w_tp1.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]
    assert w_tp1._writer is None
    assert not w_tp1._owns_output()
    assert w_tp1._field_capturer is not None
    assert set(w_tp1._field_capturer._snapshots) == {TOPK_LOGPROBS}

    w_tp1.begin_step(
        AuxOutputConnectorMetadata(
            generation=0,
            requests={"req-1": 0},
            block_hashes={},
            finished_requests=(),
            object_runs=["req-1"],
            object_block_size=4,
        )
    )
    input_batch = SimpleNamespace(
        req_ids=["req-1"],
        query_start_loc_np=np.array([0, 6], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        input_ids=torch.arange(6, dtype=torch.int32),
    )
    pending = w_tp1.prepare_output(
        input_batch,  # type: ignore[arg-type]
        FieldCaptureContext(hidden_states=torch.randn((6, 8), dtype=torch.bfloat16)),
    )
    assert pending is None
    assert lp.call_row_counts == [6]
    assert w_tp1._pending_outputs == []
    w_tp1.close()

    # 3) Non-last PP rank skips even collective binders.
    monkeypatch.setattr(
        "vllm.distributed.aux_output_connector.worker.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=False),
    )
    w_pp0 = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(both_cfg),  # type: ignore[arg-type]
        model=model,
    )
    w_pp0.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]
    assert w_pp0._writer is None
    assert w_pp0._field_capturer is None
    w_pp0.close()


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


def test_worker_topk_logprobs_end_to_end(monkeypatch):
    """End-to-end `return_topk_logprobs` + `enable_return_hidden_states`
    delivery and CP selective read via `read_aux_tensors(_batch)`."""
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

    hidden_dim, vocab_size, k = 16, 64, 8
    model, _, lm_head = _make_lm_model(hidden_dim, vocab_size, with_bias=True)
    aux_cfg = AuxOutputConfig(
        enable_return_hidden_states=True,
        return_topk_logprobs=k,
        object_key_prefix="sc-run",
    )
    worker = ObjectAuxOutputWorkerConnector(
        vllm_config=_make_vllm_config(aux_cfg),  # type: ignore[arg-type]
        model=model,
    )
    worker.initialize_output_storage(kv_cache_config=SimpleNamespace())  # type: ignore[arg-type]

    block_size = 4
    n_tok = 16
    token_ids = torch.arange(200, 200 + n_tok, dtype=torch.int32)
    hidden = torch.randn((n_tok, hidden_dim), dtype=torch.bfloat16)
    spans = [
        (f"sc-run/g0/b{i}", i * block_size, (i + 1) * block_size) for i in range(4)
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
        input_batch,  # type: ignore[arg-type]
        FieldCaptureContext(hidden_states=hidden),
    )
    assert pending is not None
    pending.enqueue_cpu_copy(
        num_sampled=np.array([1], dtype=np.int32),
        num_rejected=np.array([0], dtype=np.int32),
    )
    worker.process_output(pending)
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

    expected_logits = hidden.float() @ lm_head.weight.T + lm_head.bias
    exp_vals, exp_ids = torch.log_softmax(expected_logits, dim=-1).topk(k, dim=-1)

    got_ids, got_tids, got_pos = read_aux_tensors(store, spans, TOPK_TOKEN_IDS)
    got_lps, _, _ = read_aux_tensors(store, spans, TOPK_LOGPROBS)
    got_hs, _, _ = read_aux_tensors(store, spans, HIDDEN_STATES)
    assert torch.equal(got_ids, exp_ids.to(torch.int32))
    torch.testing.assert_close(got_lps, exp_vals)
    assert torch.equal(got_hs, hidden)
    verify_aux_rows(token_ids.numpy(), np.arange(n_tok), got_tids, got_pos)

    # Selective CP=4 zigzag read returns exact slices.
    ranges = cp_token_ranges(n_tok, 0, 4, zigzag=True)
    cp_ids, cp_tids, cp_pos = read_aux_tensors_batch(
        store, [spans], TOPK_TOKEN_IDS, token_ranges_list=[ranges]
    )[0]
    cp_lps, _, _ = read_aux_tensors_batch(
        store, [spans], TOPK_LOGPROBS, token_ranges_list=[ranges]
    )[0]
    assert torch.equal(
        cp_ids, torch.cat([exp_ids[0:2], exp_ids[14:16]], dim=0).to(torch.int32)
    )
    torch.testing.assert_close(cp_lps, torch.cat([exp_vals[0:2], exp_vals[14:16]]))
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


def test_worker_window_copies_selected_rows_in_a_mixed_batch(dist_init):
    """A window and an opt-out request never exchange or export extra rows."""
    config = create_test_vllm_config(
        cache_config=CacheConfig(enable_prefix_caching=True),
        aux_output_config=AuxOutputConfig(
            enable_return_hidden_states=True,
            object_key_prefix="window",
            object_store="tests.distributed.aux_output_connector.utils.DictObjectStore",
        ),
    )
    worker = ObjectAuxOutputWorkerConnector(
        vllm_config=config,
        model=torch.nn.Linear(4, 4),
    )
    worker.initialize_output_storage(
        KVCacheConfig(
            num_blocks=0,
            kv_cache_tensors=[],
            kv_cache_groups=[],
        )
    )
    batch = InputBatch.make_dummy(3, 24, InputBuffers(3, 24, torch.device("cpu")))
    first, second, off = batch.req_ids
    hidden = torch.arange(96).reshape(24, 4).to(torch.bfloat16)
    span = ("window/@none/tail-test", 3, 6)
    other = ("window/@none/tail-other", 2, 4)
    worker.begin_step(
        AuxOutputConnectorMetadata(
            0,
            {},
            {},
            (),
            object_runs=batch.req_ids,
            object_block_size=4,
            object_windows={first: (3, 6), second: (2, 4), off: (0, 0)},
        )
    )
    try:
        pending = worker.prepare_output(
            batch, FieldCaptureContext(hidden_states=hidden)
        )
        assert pending is not None
        assert pending.copy_slices == [slice(3, 6), slice(10, 12)]
        assert pending.field_tensors_gpu[HIDDEN_STATES].shape == (5, 4)
        pending.enqueue_cpu_copy(
            np.ones(3, dtype=np.int32), np.zeros(3, dtype=np.int32)
        )
        assert pending.field_arrays[HIDDEN_STATES].shape == (5, 4)
        pending.process_output()
        worker.begin_step(
            AuxOutputConnectorMetadata(
                0,
                {},
                {},
                tuple(batch.req_ids),
                object_writes={first: [span], second: [other]},
            )
        )
        store = DictObjectStore.created[-1]
        got, _, positions = read_aux_tensors(store, [span], HIDDEN_STATES, timeout_s=5)
        assert torch.equal(got, hidden[3:6])
        assert positions.tolist() == [3, 4, 5]
        got, _, positions = read_aux_tensors(store, [other], HIDDEN_STATES, timeout_s=5)
        assert torch.equal(got, hidden[10:12])
        assert positions.tolist() == [2, 3]
        assert set(store.objects) == {span[0], other[0]}
    finally:
        worker.close()


class _FakeEagle3Model(torch.nn.Module, SupportsEagle3):
    """Minimal SupportsEagle3 model without EagleModelMixin (e.g. DeepSeek-V3)."""

    def __init__(self, default_layers: tuple[int, ...] = (1, 2)) -> None:
        super().__init__()
        self.configured_layers: tuple[int, ...] = ()
        self._default_layers = default_layers

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.configured_layers = layers

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return self._default_layers


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layer_ids", [[0, 2], [0, 2, -1]])
@pytest.mark.parametrize("window", [(0, 8), (2, 5)])
def test_hidden_state_layers_preserve_order_and_snapshot_storage(
    dist_init, dtype, layer_ids, window
):
    """Layer-scoped hidden_states survives source reuse and preserves layer order."""
    config = create_test_vllm_config(
        aux_output_config=AuxOutputConfig(
            hidden_state_layer_ids=layer_ids,
            object_key_prefix="aux",
            object_store="tests.distributed.aux_output_connector.utils.DictObjectStore",
        ),
    )
    model = _FakeEagle3Model()
    worker = ObjectAuxOutputWorkerConnector(vllm_config=config, model=model)
    assert worker.uses_aux_hidden_states
    assert model.configured_layers == (0, 2)
    worker.initialize_output_storage(
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[])
    )
    batch = InputBatch.make_dummy(1, 8, InputBuffers(1, 8, torch.device("cpu")))
    states = [torch.arange(32).reshape(8, 4).to(dtype) + i for i in (1, 2)]
    final_hidden = torch.arange(32).reshape(8, 4).to(dtype) + 9
    expected_list = states + ([final_hidden] if layer_ids[-1] == -1 else [])
    start, end = window
    expected = torch.stack(expected_list, dim=1)[start:end]
    span = ("aux/@none/tail-test", start, end)
    worker.begin_step(
        AuxOutputConnectorMetadata(
            0,
            {},
            {},
            (),
            object_runs=batch.req_ids,
            object_block_size=8,
            object_windows={batch.req_ids[0]: window},
        )
    )
    try:
        pending = worker.prepare_output(
            batch, FieldCaptureContext(hidden_states=(final_hidden, states))
        )
        assert pending is not None
        assert pending.field_tensors_gpu[HIDDEN_STATES].shape == expected.shape
        assert json.loads(pending.extra_metadata["hidden_state_layer_ids"]) == layer_ids
        for state in states:
            state.zero_()
        final_hidden.zero_()
        pending.enqueue_cpu_copy(
            np.ones(1, dtype=np.int32), np.zeros(1, dtype=np.int32)
        )
        pending.process_output()
        worker.begin_step(
            AuxOutputConnectorMetadata(
                0,
                {},
                {},
                tuple(batch.req_ids),
                object_writes={batch.req_ids[0]: [span]},
            )
        )
        store = DictObjectStore.created[-1]
        got, token_ids, positions = read_aux_tensors(
            store, [span], HIDDEN_STATES, timeout_s=5
        )
        assert got.dtype == dtype
        assert torch.equal(got, expected)
        np.testing.assert_array_equal(token_ids, batch.input_ids.numpy()[start:end])
        np.testing.assert_array_equal(positions, np.arange(start, end))
    finally:
        worker.close()


def test_hidden_state_layers_snapshot_rejects_missing_layers_and_short_rows():
    config = create_test_vllm_config(
        aux_output_config=AuxOutputConfig(
            hidden_state_layer_ids=[0, 2], object_key_prefix="aux"
        )
    )
    capturer = AuxFieldCapturer(_FakeEagle3Model(), config)
    states = [torch.zeros(3, 4), torch.zeros(3, 4)]
    with pytest.raises(ValueError, match="configured layer IDs"):
        capturer.snapshot(3, FieldCaptureContext(hidden_states=(None, states[:1])))
    with pytest.raises(ValueError, match="scheduled rows"):
        capturer.snapshot(4, FieldCaptureContext(hidden_states=(None, states)))


def test_hidden_state_layers_slices_before_stack(monkeypatch):
    """Window row_slices must slice each layer before stacking."""
    config = create_test_vllm_config(
        aux_output_config=AuxOutputConfig(
            hidden_state_layer_ids=[0, 2, -1], object_key_prefix="aux"
        )
    )
    capturer = AuxFieldCapturer(_FakeEagle3Model(), config)
    states = [torch.arange(128).reshape(32, 4).float() + i for i in (1, 2)]
    final_hidden = torch.arange(128).reshape(32, 4).float() + 9
    stack_shapes: list[list[tuple[int, ...]]] = []
    orig_stack = torch.stack

    def recording_stack(tensors, *args, **kwargs):
        stack_shapes.append([tuple(t.shape) for t in tensors])
        return orig_stack(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "stack", recording_stack)
    tensors, meta = capturer.snapshot(
        32,
        FieldCaptureContext(
            hidden_states=(final_hidden, states),
            row_slices=[slice(5, 8)],
        ),
    )
    assert stack_shapes == [[(3, 4), (3, 4), (3, 4)]]
    expected = torch.stack([*states, final_hidden], dim=1)[5:8]
    assert torch.equal(tensors[HIDDEN_STATES], expected)
    assert json.loads(meta["hidden_state_layer_ids"]) == [0, 2, -1]


def test_hidden_state_layer_export_validation_and_eagle3_compat():
    # Final-only [-1] does not require SupportsEagle3 or model taps.
    final_cfg = create_test_vllm_config(
        aux_output_config=AuxOutputConfig(
            hidden_state_layer_ids=[-1], object_key_prefix="aux"
        )
    )
    worker = ObjectAuxOutputWorkerConnector(
        vllm_config=final_cfg, model=torch.nn.Linear(4, 4)
    )
    assert worker.uses_aux_hidden_states is False

    with pytest.raises(ValueError, match="SupportsEagle3"):
        configure_hidden_state_layers(torch.nn.Linear(4, 4), (1,))

    # SupportsEagle3 without EagleModelMixin works and honors num_hidden_layers.
    model = _FakeEagle3Model(default_layers=(1, 2))
    configure_hidden_state_layers(model, (1, 2), num_hidden_layers=4)
    assert model.configured_layers == (1, 2)

    with pytest.raises(ValueError, match="exceed the model's layer count"):
        configure_hidden_state_layers(model, (5,), num_hidden_layers=4)

    # Matching EAGLE3 drafter layers are accepted without mutating taps; mismatch fails.
    model.configured_layers = ()
    spec = SimpleNamespace(uses_aux_hidden_states=True, draft_model_config=None)
    configure_hidden_state_layers(model, (1, 2), num_hidden_layers=4, spec_config=spec)
    assert model.configured_layers == ()

    with pytest.raises(ValueError, match="must match the drafter's auxiliary layers"):
        configure_hidden_state_layers(
            model, (1, 3), num_hidden_layers=4, spec_config=spec
        )


def test_deepseek_v4_forward_collects_layer_zero_aux_hidden_state(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.models.deepseek_v4.nvidia import model as nv_model

    class _AddOneLayer:
        def __call__(
            self, hidden_states, positions, input_ids, post_mix, res_mix, residual, **kw
        ):
            return hidden_states + 1.0, None, None, None

    decoder = nv_model.DeepseekV4Model.__new__(nv_model.DeepseekV4Model)
    torch.nn.Module.__init__(decoder)
    decoder.start_layer = 0
    decoder.end_layer = 1
    decoder.layers = [_AddOneLayer()]
    decoder.use_native_mega_moe = False
    decoder.use_sequence_parallel = False
    decoder.use_mega_gate = False
    decoder._mtp_hidden_buffer = None
    decoder.hc_head_fn = None
    decoder.hc_head_scale = None
    decoder.hc_head_base = None
    decoder.rms_norm_eps = 1e-6
    decoder.hc_eps = 1e-6
    decoder.norm = lambda x: x

    wrapper = nv_model.DeepseekV4ForCausalLM.__new__(nv_model.DeepseekV4ForCausalLM)
    torch.nn.Module.__init__(wrapper)
    wrapper.model = decoder

    monkeypatch.setattr(
        nv_model,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        nv_model,
        "mhc_post_tilelang",
        lambda h, r, pm, rm: h.unsqueeze(1),
    )
    monkeypatch.setattr(
        nv_model,
        "hc_head_fused_kernel_tilelang",
        lambda h, *args: h.squeeze(1),
    )

    inputs_embeds = torch.tensor([[1.0, 2.0], [10.0, 20.0]])
    input_ids = torch.tensor([1, 2])
    positions = torch.tensor([0, 1])

    configure_hidden_state_layers(wrapper, (0,), num_hidden_layers=1)
    final_hidden, aux_states = decoder.forward(
        input_ids, positions, None, inputs_embeds=inputs_embeds
    )
    assert len(aux_states) == 1
    assert torch.equal(aux_states[0], inputs_embeds)
    assert torch.equal(final_hidden, inputs_embeds + 1.0)

    configure_hidden_state_layers(wrapper, (0, 1), num_hidden_layers=1)
    final_hidden, aux_states = decoder.forward(
        input_ids, positions, None, inputs_embeds=inputs_embeds
    )
    assert len(aux_states) == 2
    assert torch.equal(aux_states[0], inputs_embeds)
    assert torch.equal(aux_states[1], inputs_embeds + 1.0)
    assert torch.equal(final_hidden, inputs_embeds + 1.0)

    wrapper.set_aux_hidden_state_layers(())
    out = decoder.forward(input_ids, positions, None, inputs_embeds=inputs_embeds)
    assert isinstance(out, torch.Tensor)
    assert torch.equal(out, inputs_embeds + 1.0)


def test_topk_logprobs_caps_chunk_size_for_large_vocab_per_rank():
    """Large per-rank vocabularies (e.g. 248k vocab) must cap top-k chunk size
    so per-rank logits + fp32 workspace stays <= 512 MiB."""
    call_row_counts: list[int] = []

    class _RecordingLP:
        org_vocab_size = 248_320
        logits_as_input = False

        def get_top_k_tokens(
            self,
            lm_head,
            hidden_states: torch.Tensor,
            k: int,
            embedding_bias=None,
            *,
            return_log_probs: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            call_row_counts.append(len(hidden_states))
            return (
                torch.zeros((len(hidden_states), k), dtype=torch.int64),
                torch.zeros((len(hidden_states), k), dtype=torch.float32),
            )

    model = SimpleNamespace(
        logits_processor=_RecordingLP(),
        lm_head=SimpleNamespace(
            bias=None,
            tp_size=8,
            num_embeddings_per_partition=248_320,
        ),
    )
    cfg = _make_vllm_config(
        AuxOutputConfig(
            return_topk_logprobs=32,
            object_key_prefix="large-vocab",
        )
    )
    capturer = AuxFieldCapturer(model, cfg)  # type: ignore[arg-type]
    hs = torch.zeros((1000, 8), dtype=torch.bfloat16)
    tensors, _ = capturer.snapshot(1000, FieldCaptureContext(hidden_states=hs))
    expected_cap = (512 * 1024 * 1024) // (248_320 * 6)
    assert expected_cap == 360
    assert call_row_counts == [360, 360, 280]
    assert tensors[TOPK_TOKEN_IDS].shape == (1000, 32)
    assert tensors[TOPK_LOGPROBS].shape == (1000, 32)


@pytest.mark.parametrize("window", [(3, 6), (0, 0), (24, 30)])
def test_window_skips_head_rows_before_topk(dist_init, window):
    """Window filtering saves real LM-head rows and preserves stored top-k data."""
    from torch.utils._python_dispatch import TorchDispatchMode

    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    config = create_test_vllm_config(
        model_config_kwargs={"dtype": "float32"},
        aux_output_config=AuxOutputConfig(
            enable_return_hidden_states=True,
            return_topk_logprobs=4,
            object_key_prefix="pre-topk",
            object_store="tests.distributed.aux_output_connector.utils.DictObjectStore",
        ),
    )
    model = torch.nn.Module()
    with set_current_vllm_config(config):
        model.lm_head = ParallelLMHead(32, 4, params_dtype=torch.float32)
        model.logits_processor = LogitsProcessor(32)
    with torch.no_grad():
        model.lm_head.weight.copy_(
            torch.arange(model.lm_head.weight.numel())
            .reshape_as(model.lm_head.weight)
            .float()
            .sin()
        )

    class HeadRows(TorchDispatchMode):
        def __init__(self):
            self.rows = []

        def __torch_dispatch__(
            self, func, types, args: tuple[Any, ...] = (), kwargs=None
        ):
            if func is torch.ops.aten.mm.default:
                self.rows.append(args[0].shape[0])
            return func(*args, **(kwargs or {}))

    worker = ObjectAuxOutputWorkerConnector(vllm_config=config, model=model)
    worker.initialize_output_storage(KVCacheConfig(0, [], []))
    batch = InputBatch.make_dummy(2, 16, InputBuffers(2, 16, torch.device("cpu")))
    first, off = batch.req_ids
    hidden = torch.arange(64).reshape(16, 4).float().cos()
    span = ("pre-topk/@none/tail-window", 3, 6)
    worker.begin_step(
        AuxOutputConnectorMetadata(
            0,
            {},
            {},
            (),
            object_runs=batch.req_ids,
            object_block_size=4,
            object_windows={first: window, off: (0, 0)},
        )
    )
    try:
        with torch.no_grad(), HeadRows() as head:
            pending = worker.prepare_output(batch, FieldCaptureContext(hidden))
        assert pending is not None
        assert head.rows == ([3] if window == (3, 6) else [])
        if window == (3, 6):
            assert {t.shape[0] for t in pending.field_tensors_gpu.values()} == {3}
            assert pending.input_ids_gpu.shape == (3,)
        else:
            assert pending.field_tensors_gpu == {}
            assert pending.extra_metadata == {}
        pending.enqueue_cpu_copy(
            np.ones(2, dtype=np.int32), np.zeros(2, dtype=np.int32)
        )
        pending.process_output()
        writes = {first: [span]} if window == (3, 6) else {}
        worker.begin_step(
            AuxOutputConnectorMetadata(
                0,
                {},
                {},
                tuple(batch.req_ids),
                object_writes=writes,
            )
        )
        worker.flush(timeout_s=5)
        store = DictObjectStore.created[-1]
        if window != (3, 6):
            assert store.objects == {}
            return
        logits = hidden[3:6] @ model.lm_head.weight[:32].T
        values, ids = logits.log_softmax(-1).topk(4, dim=-1)
        got_ids, _, pos = read_aux_tensors(store, [span], TOPK_TOKEN_IDS)
        got_lps, _, _ = read_aux_tensors(store, [span], TOPK_LOGPROBS)
        got_hidden, _, _ = read_aux_tensors(store, [span], HIDDEN_STATES)
        assert pos.tolist() == [3, 4, 5]
        assert torch.equal(got_ids, ids.to(torch.int32))
        torch.testing.assert_close(got_lps, values)
        assert torch.equal(got_hidden, hidden[3:6])
    finally:
        worker.close()
