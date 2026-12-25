# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verification draft metadata must keep its query upper bound."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode import speculator as base_speculator
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp import speculator as mtp_module
from vllm.v1.worker.gpu.spec_decode.standalone_ar import speculator as ar_module


def _input_batch(query_start_loc):
    return SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int64),
        # Upper bound before adaptive verification splits the draft budget.
        num_scheduled_tokens=np.array([4, 4], dtype=np.int32),
        # CPU placeholder layout, compacted evenly.
        query_start_loc_np=np.array([0, 3, 5], dtype=np.int32),
        # GPU layout after reallocating all three drafts to the first request.
        query_start_loc=torch.tensor(query_start_loc, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([10, 20], dtype=torch.int32),
        decode_graph_eligible=False,
        num_tokens=5,
        num_tokens_after_padding=5,
    )


def _input_buffers():
    return SimpleNamespace(
        query_start_loc=torch.zeros(3, dtype=torch.int32),
        seq_lens=torch.tensor([10, 20], dtype=torch.int32),
        positions=torch.arange(8, dtype=torch.int64),
        dcp_local_seq_lens=torch.zeros(2, dtype=torch.int32),
    )


def _capture_attn_metadata(captured):
    def fake_build_attn_metadata(**kwargs):
        captured.update(kwargs)
        return {}

    return patch.object(
        base_speculator, "build_attn_metadata", fake_build_attn_metadata
    )


def test_standalone_ar_draft_metadata_uses_adaptive_query_upper_bound():
    input_batch = _input_batch([0, 4, 5])
    input_buffers = _input_buffers()

    def fake_prepare_prefill_inputs(input_buffers, **_kwargs):
        # Expanded GPU layout: request 0 has [0, 5), request 1 has [5, 7).
        input_buffers.query_start_loc[:3] = torch.tensor([0, 5, 7], dtype=torch.int32)
        return 7

    speculator = object.__new__(ar_module.StandaloneARSpeculator)
    speculator.model = object()
    speculator.num_speculative_steps = 2
    speculator.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1024),
        parallel_config=SimpleNamespace(),
    )
    speculator.draft_max_seq_len = 1024
    speculator.max_num_reqs = 2
    speculator.dp_size = 1
    speculator.dp_rank = 0
    speculator.dcp_size = 1
    speculator.arange_np = np.arange(3, dtype=np.int32)
    speculator.idx_mapping = input_batch.idx_mapping
    speculator.current_draft_step = torch.zeros((), dtype=torch.int64)
    speculator.last_token_indices = torch.zeros(2, dtype=torch.int64)
    speculator.draft_tokens = torch.zeros(2, 1, dtype=torch.int64)
    speculator.draft_is_prefilling = torch.zeros(2, dtype=torch.bool)
    speculator.expanded_input_ids = torch.zeros(10, dtype=torch.int32)
    speculator.expanded_positions = torch.arange(8, dtype=torch.int64)
    speculator.expanded_slot_mappings = torch.zeros(1, 8, dtype=torch.int64)
    speculator.input_buffers = input_buffers
    speculator.block_tables = SimpleNamespace(
        input_block_tables=[torch.zeros(2, 1, dtype=torch.int32)],
        compute_slot_mappings=lambda *args, **kwargs: torch.zeros(
            1, 7, dtype=torch.int64
        ),
    )
    speculator.kv_cache_config = object()
    speculator.attn_groups = []
    speculator._copy_request_inputs = lambda *args, **kwargs: None
    speculator._prefill = lambda *args, **kwargs: None
    speculator.prefill_cudagraph_manager = SimpleNamespace(
        run_fullgraph=lambda *args: None
    )

    captured = {}
    batch_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=7, num_reqs=2
    )
    with (
        _capture_attn_metadata(captured),
        patch.object(ar_module, "prepare_prefill_inputs", fake_prepare_prefill_inputs),
        patch.object(
            ar_module,
            "dispatch_cg_and_sync_dp",
            lambda *args, **kwargs: (batch_desc, None),
        ),
        patch.object(
            ar_module, "build_slot_mappings_by_layer", lambda *args, **kwargs: {}
        ),
    ):
        ar_module.StandaloneARSpeculator.propose(
            speculator,
            input_batch,
            {},
            {},
            None,
            None,
            num_sampled=torch.zeros(2, dtype=torch.int32),
            num_rejected=torch.zeros(2, dtype=torch.int32),
            last_sampled=torch.zeros(2, dtype=torch.int64),
            next_prefill_tokens=torch.zeros(2, dtype=torch.int64),
            temperature=torch.zeros(2),
            seeds=torch.zeros(2, dtype=torch.int64),
            num_speculative_tokens=1,
        )

    assert captured["max_query_len"] == 5


def test_multi_module_mtp_draft_metadata_uses_adaptive_query_upper_bound():
    input_batch = _input_batch([0, 4, 5])
    input_buffers = _input_buffers()

    speculator = object.__new__(mtp_module.MultiModuleMTPSpeculator)
    speculator.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1024),
        parallel_config=object(),
    )
    speculator.dp_size = 1
    speculator.dp_rank = 0
    speculator.dcp_size = 1
    speculator.idx_mapping = input_batch.idx_mapping
    speculator.last_token_indices = torch.zeros(2, dtype=torch.int64)
    speculator.draft_tokens = torch.zeros(2, 1, dtype=torch.int64)
    speculator.draft_is_prefilling = torch.zeros(2, dtype=torch.bool)
    speculator.input_buffers = input_buffers
    speculator.block_tables = SimpleNamespace(
        input_block_tables=[torch.zeros(2, 1, dtype=torch.int32)],
        slot_mappings=torch.zeros(1, 8, dtype=torch.int64),
        compute_slot_mappings=lambda *args, **kwargs: torch.zeros(
            1, 5, dtype=torch.int64
        ),
    )
    speculator.kv_cache_config = object()
    speculator.attn_groups = []
    speculator.cudagraph_manager = SimpleNamespace(run_fullgraph=lambda *args: None)
    speculator._copy_request_inputs = lambda *args, **kwargs: None
    speculator._prepare_inputs = lambda *args, **kwargs: None
    speculator._prepare_eplb_forward = lambda *args, **kwargs: None
    speculator._generate_drafts = lambda *args, **kwargs: None

    captured = {}
    batch_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=5, num_reqs=2
    )
    with (
        _capture_attn_metadata(captured),
        patch.object(
            mtp_module,
            "dispatch_cg_and_sync_dp",
            lambda *args, **kwargs: (batch_desc, None),
        ),
        patch.object(
            mtp_module, "pad_trailing_draft_slots", lambda *args, **kwargs: None
        ),
        patch.object(
            mtp_module, "build_slot_mappings_by_layer", lambda *args, **kwargs: {}
        ),
    ):
        mtp_module.MultiModuleMTPSpeculator.propose(
            speculator,
            input_batch,
            {},
            {},
            None,
            None,
            num_sampled=torch.zeros(2, dtype=torch.int32),
            num_rejected=torch.zeros(2, dtype=torch.int32),
            last_sampled=torch.zeros(2, dtype=torch.int64),
            next_prefill_tokens=torch.zeros(2, dtype=torch.int64),
            temperature=torch.zeros(2),
            seeds=torch.zeros(2, dtype=torch.int64),
        )

    assert captured["max_query_len"] == 4
