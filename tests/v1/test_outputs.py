# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest import TestCase

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    ECConnectorOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
    SamplingMaskLists,
)
from vllm.v1.worker.gpu.sample.output import SamplingMaskTensors
from vllm.v1.worker.gpu.sample.topk_topp_sampler import apply_top_k_top_p

DEVICE_TYPE = current_platform.device_type


def test_logprobs_tensors_cat():
    first = LogprobsTensors(
        torch.tensor([[1, 2]]),
        torch.tensor([[0.1, 0.2]]),
        torch.tensor([1]),
    )
    second = LogprobsTensors(
        torch.tensor([[3, 4]]),
        torch.tensor([[0.3, 0.4]]),
        torch.tensor([2]),
    )

    result = LogprobsTensors.cat([first, second], [0, 1, 2])

    assert result.logprob_token_ids.tolist() == [[1, 2], [3, 4]]
    assert result.logprobs.tolist() == (
        first.logprobs.tolist() + second.logprobs.tolist()
    )
    assert result.selected_token_ranks.tolist() == [1, 2]
    assert result.cu_num_generated_tokens == [0, 1, 2]
    assert LogprobsTensors.cat([first]) is first


def test_logprobs_tensors_tolists_with_tensor_boundaries():
    """Adaptive verification hands over the request boundaries as a tensor
    (they only exist on device); tolists() must materialize it as a plain
    list so slice_request splits requests correctly."""
    tensors = LogprobsTensors(
        torch.tensor([[1, 2], [3, 4], [5, 6]]),
        torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
        torch.tensor([1, 2, 3]),
        cu_num_generated_tokens_tensor=torch.tensor([0, 2, 3], dtype=torch.int32),
    )

    lists = tensors.to_cpu_nonblocking().tolists()

    assert lists.cu_num_generated_tokens == [0, 2, 3]
    sliced = lists.slice_request(1, 1)
    assert sliced.logprob_token_ids.tolist() == [[5, 6]]
    assert sliced.sampled_token_ranks.tolist() == [3]


def test_sampling_mask_lists_to_nested_list():
    mask = SamplingMaskLists(
        token_ids=np.array([10, 11, 12, 20, 21]),
        offsets=np.array([0, 3, 5]),
    )

    nested = mask.to_nested_list()

    assert nested == [[10, 11, 12], [20, 21]]
    assert SamplingMaskLists(np.array([7, 9])).to_nested_list() == [[7, 9]]


def test_sampling_mask_lists_slices_multiple_positions_by_request():
    masks = SamplingMaskLists(
        token_ids=np.array([10, 11, 20, 30, 31, 32, 40]),
        offsets=np.array([0, 2, 3, 6, 7]),
        cu_num_generated_tokens=[0, 1, 3, 4],
    )

    single = masks.slice_request(0, 1)
    multi = masks.slice_request(1, 2)

    assert single.to_nested_list() == [[10, 11]]
    assert single.offsets is None
    assert multi.to_nested_list() == [[20], [30, 31, 32]]
    assert multi.cu_num_generated_tokens is None


@pytest.mark.parametrize("max_num_kept", [512, 20_001])
def test_sampling_mask_tensors_match_finite_support(max_num_kept):
    """Whatever its size (empty, one, around the compact width, beyond the
    cap, the whole vocab), a sampled row's mask is exactly the ascending set
    of its finite logits; rows that sampled nothing are empty."""
    from vllm.v1.worker.gpu.sample.output import MAX_COMPACT_SUPPORT

    vocab_size = 20_001
    sizes = [0, 1, 7, 511, 512, 513, MAX_COMPACT_SUPPORT + 5, vocab_size, 40, 3]
    gen = torch.Generator().manual_seed(0)
    logits = torch.full((len(sizes), vocab_size), float("-inf"))
    expected = []
    for row, size in enumerate(sizes):
        kept = torch.randperm(vocab_size, generator=gen)[:size].sort().values
        logits[row, kept] = torch.randn(size, generator=gen)
        expected.append(kept.tolist())
    num_sampled_tokens = torch.ones(len(sizes), dtype=torch.int32)
    num_sampled_tokens[[1, 7]] = 0
    expected[1] = expected[7] = []

    tensors = SamplingMaskTensors.from_logits(
        logits.to(DEVICE_TYPE),
        torch.arange(len(sizes) + 1, device=DEVICE_TYPE, dtype=torch.int32),
        num_sampled_tokens.to(DEVICE_TYPE),
        max_num_kept,
    )

    assert tensors.token_ids.shape[1] == min(max_num_kept, MAX_COMPACT_SUPPORT)
    cpu_tensors = tensors.to_cpu_nonblocking()
    torch.accelerator.synchronize()
    assert cpu_tensors.tolists().to_nested_list() == expected


def test_sampling_mask_matches_processed_top_k_top_p_support():
    """The mask must exactly mirror whatever support `apply_top_k_top_p`
    (the real logits-processing function used by the sampler) actually
    produces, whatever backend implements it."""
    processed_logits = apply_top_k_top_p(
        logits=torch.tensor(
            [[6.0, 5.0, 4.0, 4.0, 4.0, 2.0, 1.0, 0.0]], device=DEVICE_TYPE
        ),
        k=torch.tensor([3], device=DEVICE_TYPE),
        p=None,
    )
    expected_token_ids = (
        torch.isfinite(processed_logits[0]).nonzero().flatten().tolist()
    )
    assert 0 < len(expected_token_ids) <= processed_logits.shape[1]

    tensors = SamplingMaskTensors.from_logits(
        processed_logits,
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32, device=DEVICE_TYPE),
        num_sampled_tokens=torch.tensor([1], device=DEVICE_TYPE),
        max_num_kept=3,
    )
    result = tensors.tolists()

    assert result.to_nested_list() == [expected_token_ids]


def test_sampling_mask_tensors_uses_request_boundaries():
    logits = torch.full((6, 8), -float("inf"), device=DEVICE_TYPE)
    logits[0, [1, 3]] = 0
    logits[2, [2, 4, 6]] = 0
    logits[5, [0, 7]] = 0
    counts = torch.tensor([1, 0, 1], device=DEVICE_TYPE, dtype=torch.int32)

    tensors = SamplingMaskTensors.from_logits(
        logits,
        torch.tensor([0, 2, 5, 6], device=DEVICE_TYPE, dtype=torch.int32),
        counts,
        max_num_kept=3,
    )

    assert tensors.tolists().to_nested_list() == [[1, 3], [], [0, 7]]


def test_sampling_mask_tensors_multirow_request_layout():
    rows_per_request = 4
    counts = np.array([1, 2, 4, 0], dtype=np.int32)
    logits = torch.full((16, 16), -float("inf"), device=DEVICE_TYPE)
    expected = []
    for row in [0, 4, 5, 8, 9, 10, 11]:
        kept = torch.tensor(
            [row % 16, (row + 3) % 16, (row + 7) % 16], device=DEVICE_TYPE
        ).unique(sorted=True)
        logits[row, kept] = 0
        expected.append(kept.tolist())

    tensors = SamplingMaskTensors.from_logits(
        logits,
        torch.arange(0, 17, 4, device=DEVICE_TYPE, dtype=torch.int32),
        torch.from_numpy(counts).to(DEVICE_TYPE),
        max_num_kept=2,
        rows_per_request=rows_per_request,
    )
    cpu_tensors = tensors.to_cpu_nonblocking()
    torch.accelerator.synchronize()
    result = cpu_tensors.tolists(counts)

    assert tensors.token_ids.shape == (16, 2)
    assert tensors.rows_per_request == rows_per_request
    assert result.to_nested_list() == expected
    assert result.cu_num_generated_tokens == [0, 1, 3, 7, 7]


def test_sampling_mask_preserves_top_k_boundary_ties():
    """When the kept support is wider than `max_num_kept` (e.g. a top-k
    boundary tie keeps more than k logits), the mask must fall back to the
    exact bitmask instead of silently truncating to `max_num_kept` ids."""
    processed_logits = torch.tensor(
        [[6.0, 5.0, 4.0, 4.0, 4.0, float("-inf"), float("-inf"), float("-inf")]],
        device=DEVICE_TYPE,
    )
    expected_token_ids = [0, 1, 2, 3, 4]

    tensors = SamplingMaskTensors.from_logits(
        processed_logits,
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32, device=DEVICE_TYPE),
        num_sampled_tokens=torch.tensor([1], device=DEVICE_TYPE),
        max_num_kept=3,
    )
    result = tensors.tolists()

    assert result.to_nested_list() == [expected_token_ids]


@pytest.mark.parametrize(
    ("num_reqs", "vocab_size", "max_num_kept", "rows_per_request"),
    [
        # Exercises split-vocab 2D path including _MAX_SPLITS=32 uneven split.
        (1, 65_537, 64, 1),
        (1, 131_073, 64, 1),
        (8, 20_003, 512, 1),
        (4, 32_771, 16, 4),
        # Exercises max_num_kept == 0 (bitmask fallback for all non-empty rows).
        (4, 16_387, 0, 1),
        # Exercises split/1D threshold boundaries (63, 64, 65, 127, 128, 129).
        (63, 12_289, 32, 1),
        (64, 12_289, 32, 1),
        (65, 12_289, 32, 1),
        (127, 8_195, 32, 1),
        (128, 8_195, 32, 1),
        (129, 8_195, 32, 1),
        # Exercises 1D fallback path (num_output_rows >= 128) with max_num_kept=0.
        (130, 8_195, 0, 1),
        (130, 8_195, 32, 1),
        # Exercises tiny and zero vocabs around byte and block boundaries.
        (2, 0, 16, 1),
        (2, 1, 16, 1),
        (2, 7, 16, 1),
        (2, 9, 16, 1),
        (2, 4_095, 16, 1),
        (2, 4_096, 16, 1),
        (2, 4_097, 16, 1),
        (2, 8_191, 16, 1),
        (2, 8_193, 16, 1),
        # Exercises empty batch.
        (0, 16_384, 32, 1),
    ],
)
def test_sampling_mask_split_and_single_paths_match_reference(
    num_reqs, vocab_size, max_num_kept, rows_per_request
):
    """Both split-vocab and single-block paths must produce identical counts,
    byte-exact bitmasks, and compact token_ids across edge shapes."""
    gen = torch.Generator().manual_seed(num_reqs * 31 + vocab_size)
    num_output_rows = num_reqs * rows_per_request
    logits = torch.full((num_output_rows, vocab_size), float("-inf"))
    counts_np = np.zeros(num_reqs, dtype=np.int32)
    expected_nested = []
    expected_counts = np.zeros(num_output_rows, dtype=np.int32)
    expected_prefix = []
    active_rows: list[int] = []

    for req in range(num_reqs):
        if rows_per_request > 1:
            ns = req % (rows_per_request + 1)
        elif num_reqs == 1:
            # Always keep single-request tests active so packing/gather run.
            ns = 1
        else:
            ns = int(req % 5 != 0)
        counts_np[req] = int(ns)
        for slot in range(int(ns)):
            row = req * rows_per_request + slot
            active_rows.append(row)
            # Mix empty, sparse, dense, NaN, and +inf entries across splits.
            k = [17, 0, 1, 128, max_num_kept + 7][row % 5]
            k = min(k, vocab_size)
            kept = torch.randperm(vocab_size, generator=gen)[:k].sort().values
            logits[row, kept] = torch.randn(k, generator=gen)
            if vocab_size >= 4:
                # Place NaN and +inf at indices not in `kept` to ensure exclusion.
                non_kept = torch.ones(vocab_size, dtype=torch.bool)
                non_kept[kept] = False
                extra = non_kept.nonzero(as_tuple=False).flatten()
                if len(extra) >= 2:
                    logits[row, extra[0]] = float("nan")
                    logits[row, extra[-1]] = float("inf")
            expected_nested.append(kept.tolist())
            expected_counts[row] = k
            expected_prefix.append((row, kept[:max_num_kept].tolist()))

    # For rows_per_request == 1, tolists() emits an entry per output row.
    if rows_per_request == 1:
        expected_nested = []
        for req in range(num_reqs):
            if counts_np[req] == 0:
                expected_nested.append([])
            else:
                kept = torch.isfinite(logits[req]).nonzero(as_tuple=False).flatten()
                expected_nested.append(kept.tolist())

    cu_num_logits = torch.arange(
        0, num_output_rows + 1, rows_per_request, dtype=torch.int32, device=DEVICE_TYPE
    )
    tensors = SamplingMaskTensors.from_logits(
        logits.to(DEVICE_TYPE),
        cu_num_logits,
        torch.from_numpy(counts_np).to(DEVICE_TYPE),
        max_num_kept=max_num_kept,
        rows_per_request=rows_per_request,
    )
    cpu_tensors = tensors.to_cpu_nonblocking()
    torch.accelerator.synchronize()

    assert cpu_tensors.counts.numpy().tolist() == expected_counts.tolist()
    for row, prefix in expected_prefix:
        assert cpu_tensors.token_ids[row, : len(prefix)].tolist() == prefix
    # Verify exact packed_mask bytes (including zeroed trailing padding bits)
    # for every active row on both split-vocab and 1D paths.
    if vocab_size > 0:
        packed_np = cpu_tensors.packed_mask.numpy()
        for row in active_rows:
            ref_bits = torch.isfinite(logits[row]).numpy().astype(np.uint8)
            ref_packed = np.packbits(ref_bits, bitorder="little")
            assert np.array_equal(packed_np[row], ref_packed)

    result = (
        cpu_tensors.tolists()
        if rows_per_request == 1
        else cpu_tensors.tolists(counts_np)
    )
    assert result.to_nested_list() == expected_nested


@pytest.mark.parametrize("num_reqs", [2, 130])
def test_sampling_mask_noncontiguous_strided_logits(num_reqs):
    """Verify both split-vocab and 1D paths honor non-unit column stride and bf16."""
    vocab_size = 16_389
    base = torch.full(
        (num_reqs, vocab_size * 2),
        float("-inf"),
        dtype=torch.bfloat16,
        device=DEVICE_TYPE,
    )
    strided = base[:, ::2]
    assert strided.stride(1) == 2
    expected = []
    for row in range(num_reqs):
        ids = [0, 4095, 4096, 8192, vocab_size - 1] if row % 2 == 0 else [7, 12_345]
        strided[row, ids] = 1.5
        expected.append(ids)

    tensors = SamplingMaskTensors.from_logits(
        strided,
        torch.arange(num_reqs + 1, dtype=torch.int32, device=DEVICE_TYPE),
        torch.ones(num_reqs, dtype=torch.int32, device=DEVICE_TYPE),
        max_num_kept=16,
    )
    assert tensors.tolists().to_nested_list() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("num_reqs", "vocab_size"),
    [
        (4, 32_768),  # split-vocab 2D path (num_splits > 1)
        (130, 8_195),  # single-block 1D path (num_splits == 1)
    ],
)
def test_sampling_mask_zero_cuda_syncs_and_cudagraph(num_reqs, vocab_size):
    """Both split-vocab and 1D paths must be sync-free and CUDA-graph safe."""
    logits = torch.full((num_reqs, vocab_size), float("-inf"), device="cuda")
    expected_ids = [1, 4095, 4096, vocab_size - 1]
    logits[:, expected_ids] = 2.0
    cu = torch.arange(num_reqs + 1, dtype=torch.int32, device="cuda")
    ns = torch.ones(num_reqs, dtype=torch.int32, device="cuda")

    # Warm up Triton compilation before enabling sync error mode.
    _ = SamplingMaskTensors.from_logits(logits, cu, ns, max_num_kept=64)
    torch.accelerator.synchronize()

    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = SamplingMaskTensors.from_logits(logits, cu, ns, max_num_kept=64)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    assert out.counts.cpu().tolist() == [len(expected_ids)] * num_reqs
    assert out.tolists().to_nested_list() == [expected_ids] * num_reqs

    # Capture and replay under CUDA Graphs.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cg_out = SamplingMaskTensors.from_logits(logits, cu, ns, max_num_kept=64)
    logits.fill_(float("-inf"))
    new_ids = [0, 7, 4097]
    logits[:, new_ids] = 3.0
    graph.replay()
    torch.accelerator.synchronize()
    assert cg_out.tolists().to_nested_list() == [new_ids] * num_reqs


def test_sampling_mask_active_all_nonfinite_zeroes_packed_mask():
    """Active rows with only -inf/+inf/NaN must produce count=0 and zero bitmask."""
    vocab_size = 16_389
    logits = torch.full((2, vocab_size), float("-inf"), device=DEVICE_TYPE)
    logits[0, 3] = float("nan")
    logits[0, vocab_size - 1] = float("inf")
    logits[1, 4096] = float("nan")
    tensors = SamplingMaskTensors.from_logits(
        logits,
        torch.tensor([0, 1, 2], dtype=torch.int32, device=DEVICE_TYPE),
        torch.tensor([1, 1], dtype=torch.int32, device=DEVICE_TYPE),
        max_num_kept=16,
    )
    cpu = tensors.to_cpu_nonblocking()
    torch.accelerator.synchronize()
    assert cpu.counts.tolist() == [0, 0]
    assert np.all(cpu.packed_mask.numpy() == 0)
    assert cpu.tolists().to_nested_list() == [[], []]


def test_sampling_mask_rejects_noncontiguous_metadata():
    """Non-contiguous cu_num_logits / num_sampled_tokens must fail fast."""
    logits = torch.zeros((2, 16), device=DEVICE_TYPE)
    cu = torch.tensor([0, 99, 1, 99, 2, 99], dtype=torch.int32, device=DEVICE_TYPE)
    ns = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device=DEVICE_TYPE)
    with pytest.raises(AssertionError, match="cu_num_logits"):
        SamplingMaskTensors.from_logits(logits, cu[::2], ns[:2], max_num_kept=4)
    with pytest.raises(AssertionError, match="num_sampled_tokens"):
        SamplingMaskTensors.from_logits(logits, cu[:3], ns[::2], max_num_kept=4)


class TestLogprobsLists(TestCase):
    def setUp(self):
        self.logprobsLists = LogprobsLists(
            logprob_token_ids=[
                [1, 2],  # Request 0 token 0
                [3, 4],  # Request 0 token 1
                [5, 6],  # Request 1 token 0
                [7, 8],  # Request 1 token 1
                [9, 10],  # Request 1 token 2
                [11, 12],  # Request 2 token 0
                [13, 14],  # Request 2 token 1
                [15, 16],  # Request 2 token 2
                [17, 18],  # Request 2 token 3
            ],
            logprobs=[
                [0.1, 0.2],
                [0.3, 0.4],
                [0.5, 0.6],
                [0.7, 0.8],
                [0.9, 1.0],
                [1.1, 1.2],
                [1.3, 1.4],
                [1.5, 1.6],
                [1.7, 1.8],
            ],
            sampled_token_ranks=[1, 3, 5, 7, 9, 11, 13, 15, 17],
            cu_num_generated_tokens=[0, 2, 5, 9],
        )

    def test_slice_without_cu_num_generated_tokens(self):
        """Test slicing without cu_num_generated_tokens."""
        logprobsLists = LogprobsLists(
            logprob_token_ids=[[1], [2], [3]],
            logprobs=[[0.1], [0.2], [0.3]],
            sampled_token_ranks=[1, 2, 3],
            cu_num_generated_tokens=None,
        )

        sliced = logprobsLists.slice_request(1, num_positions=2)
        assert sliced.logprob_token_ids == [[2], [3]]
        assert sliced.logprobs == [[0.2], [0.3]]
        assert sliced.sampled_token_ranks == [2, 3]
        assert sliced.cu_num_generated_tokens is None

    def test_slice_from_start(self):
        """Test slicing from the start position."""
        sliced = self.logprobsLists.slice_request(0, num_positions=5)
        assert len(sliced.logprob_token_ids) == 5
        assert sliced.logprob_token_ids == [
            [1, 2],
            [3, 4],
            [5, 6],
            [7, 8],
            [9, 10],
        ]
        assert sliced.cu_num_generated_tokens is None

    def test_slice_from_middle(self):
        """Test slicing from the middle position."""
        sliced = self.logprobsLists.slice_request(1, num_positions=7)
        assert len(sliced.logprob_token_ids) == 7
        assert sliced.logprob_token_ids == [
            [5, 6],
            [7, 8],
            [9, 10],
            [11, 12],
            [13, 14],
            [15, 16],
            [17, 18],
        ]
        assert sliced.cu_num_generated_tokens is None

    def test_slice_single_request(self):
        """Test slicing a single request."""
        sliced = self.logprobsLists.slice_request(1, num_positions=3)
        assert len(sliced.logprob_token_ids) == 3
        assert sliced.logprob_token_ids == [[5, 6], [7, 8], [9, 10]]
        assert sliced.cu_num_generated_tokens is None

    def test_slice_last_request(self):
        """Test slicing the last request."""
        sliced = self.logprobsLists.slice_request(2, num_positions=4)
        assert len(sliced.logprob_token_ids) == 4
        assert sliced.logprob_token_ids == [[11, 12], [13, 14], [15, 16], [17, 18]]
        assert sliced.cu_num_generated_tokens is None

    def test_slice_all_requests(self):
        """Test slicing all requests (full slice)."""
        sliced = self.logprobsLists.slice_request(0, num_positions=9)
        assert len(sliced.logprob_token_ids) == 9  # All tokens
        assert sliced.logprob_token_ids == self.logprobsLists.logprob_token_ids
        assert sliced.cu_num_generated_tokens is None


def test_with_ec_conn_output_copies_shared_empty_output():
    """The shared empty output is copied, never written to."""
    ec_output = ECConnectorOutput(finished_sending={"mm_hash"})

    result = ModelRunnerOutput.with_ec_conn_output(EMPTY_MODEL_RUNNER_OUTPUT, ec_output)

    assert result is not EMPTY_MODEL_RUNNER_OUTPUT
    assert result.ec_connector_output is ec_output
    assert EMPTY_MODEL_RUNNER_OUTPUT.ec_connector_output is None
