# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`ModelState.fast_step_prep`: the runner's faster step-prep launches keep every
value of the stock launches (PDL, vectorized post-update, slot-mapping padding
programs, draft scatter, device-resident request and sampling parameters)."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker import mamba_utils
from vllm.v1.worker.gpu.model_states.interface import ModelState

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="requires CUDA"
)


def _pdl() -> bool:
    return current_platform.is_cuda() and current_platform.is_arch_support_pdl()


# ---------------------------------------------------------------------------
# CPU-only checks
# ---------------------------------------------------------------------------


def test_model_state_fast_step_prep_defaults_off():
    assert ModelState.fast_step_prep is False
    state = SimpleNamespace(fast_step_prep=False)
    assert ModelState.step_prep_pdl.fget(state) is False


@pytest.mark.parametrize(
    ("num_reqs", "num_states", "expected"),
    [
        (1, 32, 16),  # 512 CTAs
        (2, 32, 16),  # 1024 CTAs
        (3, 32, 8),
        (8, 32, 4),
        (64, 32, 1),
        (1024, 64, 1),
    ],
)
def test_align_temporal_tiles_cap(num_reqs, num_states, expected):
    tiles = mamba_utils._align_temporal_tiles(num_reqs, num_states)
    assert tiles == expected
    assert tiles == 1 or num_reqs * num_states * tiles <= mamba_utils._MAX_ALIGN_CTAS


def test_launch_align_kernel_compiles_every_tile_variant_once(monkeypatch):
    monkeypatch.setattr(mamba_utils, "_ALIGN_TILE_VARIANTS", set())
    launches = []

    class FakeKernel:
        def __init__(self):
            self.warmed = []

        def warmup(self, *args, grid, TEMPORAL_TILES, **kwargs):
            self.warmed.append((grid, TEMPORAL_TILES))

        def __getitem__(self, grid):
            def launch(*args, TEMPORAL_TILES, **kwargs):
                launches.append((grid, TEMPORAL_TILES))

            return launch

    kernel = FakeKernel()
    mamba_utils._launch_align_kernel(kernel, 40, 32, (1, 2), dict(FLAG=True))
    # Every tile count a batch of 1..N requests can pick: 16, 8, 4, 2, 1.
    assert [t for _, t in kernel.warmed] == [16, 8, 4, 2, 1]
    assert launches == [((40, 32, 1), 1)]
    mamba_utils._launch_align_kernel(kernel, 2, 32, (1, 2), dict(FLAG=True))
    assert len(kernel.warmed) == 5  # compiled once per specialization
    assert launches[-1] == ((2, 32, 16), 16)
    mamba_utils._launch_align_kernel(kernel, 2, 32, (1, 2), dict(FLAG=False))
    assert len(kernel.warmed) == 10  # a new specialization


def test_draft_tokens_handler_records_width_without_tokens():
    from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

    handler = DraftTokensHandler.__new__(DraftTokensHandler)
    handler._draft_tokens_by_req = {}
    handler._spec_decode_req_ids = None
    batch = SimpleNamespace(req_ids=["a", "b"], has_structured_output_reqs=False)
    handler.set_draft_tokens(batch, None, 3)
    drafts = handler.get_draft_tokens()
    assert drafts.req_ids == ["a", "b"]
    assert drafts.draft_token_ids == [[-1] * 3, [-1] * 3]


def test_dflash_does_not_read_target_draft_metadata():
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    assert DraftModelSpeculator.reads_target_draft_attn_metadata is True
    assert DFlashSpeculator.reads_target_draft_attn_metadata is False


# ---------------------------------------------------------------------------
# GPU checks: fast launch == stock launch
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("with_bin_counts", [False, True])
def test_post_update_vectorized_matches_loop(with_bin_counts):
    from vllm.v1.worker.gpu.input_batch import post_update

    device = torch.device("cuda")
    torch.manual_seed(0)
    max_num_reqs, vocab, max_len, width = 16, 64, 128, 4

    def run(vectorized: bool):
        g = torch.Generator(device="cpu").manual_seed(1)
        num_computed = torch.randint(0, 50, (max_num_reqs,), generator=g).to(
            device, torch.int32
        )
        last_sampled = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
        total_len = torch.randint(0, 60, (max_num_reqs,), generator=g).to(
            device, torch.int32
        )
        all_token_ids = torch.zeros(
            max_num_reqs, max_len, dtype=torch.int32, device=device
        )
        bins = (
            torch.zeros(max_num_reqs, vocab, dtype=torch.int32, device=device)
            if with_bin_counts
            else None
        )
        idx_mapping = torch.tensor(
            [3, -1, 0, 7, 12, 5], dtype=torch.int32, device=device
        )
        num_reqs = idx_mapping.shape[0]
        # Repeated tokens within a row exercise the atomic bin counts.
        sampled = torch.randint(0, 4, (num_reqs, width), generator=g).to(
            device, torch.int64
        )
        num_sampled = torch.tensor([4, 2, 0, 1, 3, 4], dtype=torch.int32).to(device)
        num_rejected = torch.tensor([0, 2, 0, 3, 1, 0], dtype=torch.int32).to(device)
        query_start_loc = torch.tensor(
            [0, 4, 8, 12, 16, 20, 24], dtype=torch.int32, device=device
        )
        post_update(
            idx_mapping,
            num_computed,
            last_sampled,
            bins,
            sampled,
            num_sampled,
            num_rejected,
            query_start_loc,
            all_token_ids,
            total_len,
            vectorized=vectorized,
            launch_pdl=vectorized and _pdl(),
        )
        torch.accelerator.synchronize()
        return num_computed, last_sampled, total_len, all_token_ids, bins

    for stock, fast in zip(run(False), run(True)):
        if stock is None:
            assert fast is None
        else:
            assert torch.equal(stock, fast)


@requires_cuda
@pytest.mark.parametrize("cp_size", [1, 4])
@pytest.mark.parametrize("num_reqs", [1, 5, 33])
def test_slot_mappings_padding_programs_match_stock(cp_size, num_reqs):
    from vllm.v1.worker.gpu.block_table import BlockTables

    device = torch.device("cuda")
    max_num_tokens = 2304  # not a multiple of the 1024-slot padding programs

    def run(fast: bool) -> torch.Tensor:
        tables = BlockTables(
            block_sizes=[16, 64],
            max_num_reqs=64,
            max_num_batched_tokens=max_num_tokens,
            max_num_blocks_per_group=[64, 16],
            device=device,
            cp_size=cp_size,
            cp_rank=1 if cp_size > 1 else 0,
            cp_interleave=1,
            fast_step_prep=fast,
            launch_pdl=fast and _pdl(),
        )
        rng = np.random.default_rng(3)
        for req in range(num_reqs):
            tables.append_block_ids(
                req_index=req,
                new_block_ids=(
                    rng.integers(1, 500, 64).tolist(),
                    rng.integers(1, 500, 16).tolist(),
                ),
                overwrite=True,
            )
        tables.apply_staged_writes()
        # Stale slot ids from an earlier, longer step must be padded away.
        tables.slot_mappings.fill_(12345)
        query_lens = rng.integers(1, 40, num_reqs)
        query_start_loc = torch.tensor(
            np.concatenate([[0], np.cumsum(query_lens)]), dtype=torch.int32
        ).to(device)
        positions = torch.tensor(
            np.concatenate([rng.integers(0, 900) + np.arange(n) for n in query_lens]),
            dtype=torch.int64,
        ).to(device)
        idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=device)
        out = tables.compute_slot_mappings(
            idx_mapping, query_start_loc, positions, int(query_lens.sum()) + 8
        )
        torch.accelerator.synchronize()
        # The whole buffer, padding included.
        return tables.slot_mappings.clone(), out.shape

    (stock, stock_shape), (fast, fast_shape) = run(False), run(True)
    assert stock_shape == fast_shape
    assert torch.equal(stock, fast)
    assert (stock[:, -1] == PAD_SLOT_ID).all()


@requires_cuda
def test_scatter_draft_tokens_matches_index_put_and_skips_sentinels():
    from vllm.v1.worker.gpu.spec_decode.utils import scatter_draft_tokens

    device = torch.device("cuda")
    dst = torch.full((16, 3), 7, dtype=torch.int64, device=device)
    expected = dst.clone()
    idx_mapping = torch.tensor([4, -1, 0, 9], dtype=torch.int32, device=device)
    drafts = torch.arange(12, dtype=torch.int64, device=device).view(4, 3)
    keep = idx_mapping >= 0
    expected[idx_mapping[keep].long()] = drafts[keep]
    scatter_draft_tokens(dst, idx_mapping, drafts, launch_pdl=_pdl())
    torch.accelerator.synchronize()
    assert torch.equal(dst, expected)


@requires_cuda
def test_uva_backed_tensor_device_resident_rotates_and_matches():
    from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

    device = torch.device("cuda")
    stock = UvaBackedTensor(8, dtype=torch.int32, max_concurrency=2)
    fast = UvaBackedTensor(8, dtype=torch.int32, max_concurrency=2, device=device)
    late = UvaBackedTensor(8, dtype=torch.int32, max_concurrency=2)
    late.make_device_resident(device)
    assert fast.device_resident and late.device_resident
    assert not stock.device_resident
    seen = set()
    for step in range(3):
        for t in (stock, fast, late):
            t.np[:] = np.arange(8) * (step + 1)
            t.copy_to_uva()
        torch.accelerator.synchronize()
        assert fast.gpu.device.type == "cuda"
        assert torch.equal(stock.gpu.cpu(), fast.gpu.cpu())
        assert torch.equal(stock.gpu.cpu(), late.gpu.cpu())
        seen.add(fast.gpu.data_ptr())
    assert len(seen) == 2  # round robin over max_concurrency copies


@requires_cuda
def test_sampling_states_device_resident_copies_only_after_a_change():
    from vllm.v1.worker.gpu.sample.states import SamplingStates

    device = torch.device("cuda")
    states = SamplingStates(4, 100)
    states.make_device_resident(device)
    states.add_request(1, SamplingParams(temperature=0.5, top_k=5, seed=3))
    states.apply_staged_writes()
    torch.accelerator.synchronize()
    ptr = states.temperature.gpu.data_ptr()
    assert states.temperature.gpu.device.type == "cuda"
    assert float(states.temperature.gpu[1]) == 0.5
    assert int(states.top_k.gpu[1]) == 5
    assert int(states.top_k.gpu[0]) == 100
    assert int(states.seeds.gpu[1]) == 3
    states.apply_staged_writes()  # nothing changed: no copy
    assert states.temperature.gpu.data_ptr() == ptr
    states.add_request(2, SamplingParams(temperature=0.25))
    states.apply_staged_writes()
    torch.accelerator.synchronize()
    assert float(states.temperature.gpu[2]) == 0.25
    assert float(states.temperature.gpu[1]) == 0.5


@requires_cuda
def test_sampling_states_stock_copies_every_step():
    from vllm.v1.worker.gpu.sample.states import SamplingStates

    states = SamplingStates(4, 100)
    states.temperature.copy_to_uva = Mock(wraps=states.temperature.copy_to_uva)
    states.apply_staged_writes()
    states.apply_staged_writes()
    assert states.temperature.copy_to_uva.call_count == 2


@requires_cuda
def test_input_kernels_with_pdl_match_stock():
    if not _pdl():
        pytest.skip("requires programmatic dependent launch")
    from vllm.v1.worker.gpu.input_batch import (
        combine_sampled_and_draft_tokens,
        expand_idx_mapping,
        prepare_pos_seq_lens,
    )

    device = torch.device("cuda")

    def run(pdl: bool):
        idx_mapping = torch.tensor([2, 0, 5], dtype=torch.int32, device=device)
        query_start_loc = torch.tensor([0, 3, 6, 9], dtype=torch.int32, device=device)
        num_computed = torch.tensor(
            [10, 0, 20, 0, 0, 30, 0, 0], dtype=torch.int32, device=device
        )
        pos = torch.full((16,), -1, dtype=torch.int64, device=device)
        seq_lens = torch.full((8,), -1, dtype=torch.int32, device=device)
        prepare_pos_seq_lens(
            idx_mapping, query_start_loc, num_computed, pos, seq_lens, launch_pdl=pdl
        )
        cu_num_logits = torch.tensor([0, 3, 6, 9], dtype=torch.int32, device=device)
        expanded = expand_idx_mapping(idx_mapping, 9, cu_num_logits, 3, launch_pdl=pdl)
        input_ids = torch.zeros(16, dtype=torch.int32, device=device)
        last_sampled = torch.arange(8, dtype=torch.int64, device=device) + 100
        prefill_len = torch.ones(8, dtype=torch.int32, device=device)
        draft_tokens = torch.arange(16, dtype=torch.int64, device=device).view(8, 2)
        logits_indices = combine_sampled_and_draft_tokens(
            input_ids,
            idx_mapping,
            last_sampled,
            query_start_loc,
            seq_lens,
            prefill_len,
            draft_tokens,
            cu_num_logits,
            9,
            launch_pdl=pdl,
        )
        torch.accelerator.synchronize()
        return pos, seq_lens, *expanded, input_ids, logits_indices

    for stock, fast in zip(run(False), run(True)):
        assert torch.equal(stock, fast)
