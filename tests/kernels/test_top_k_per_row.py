# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import numpy as np
import pytest
import torch

from tests.utils import create_new_process_for_each_test
from vllm._aiter_ops import (
    _GFX942_DSA_FLYDSL_MAX_DECODE_ROWS,
    _GFX942_DSA_FLYDSL_MIN_DECODE_SEQ_LEN,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

# Test parameters
NUM_ROWS = [1, 32, 2050]
TOP_K_VALUES = [2048, 3000]
BATCH_SIZE = [1, 2, 2048]
NEXT_N = [1, 8]
DATA_GENERATION = ["random", "10LSBits"]
RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024


def _has_device_capability(major: int) -> bool:
    return current_platform.is_cuda() and current_platform.has_device_capability(major)


def _can_launch_cooperative_topk() -> bool:
    return _has_device_capability(
        90
    ) and not current_platform.is_device_capability_family(110)


def _has_cooperative_topk() -> bool:
    return (
        _can_launch_cooperative_topk()
        and not current_platform.is_device_capability_family(120)
    )


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


# DeepSelect is compiled for sm_100a/sm_103a only.
requires_sm100 = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="DeepSelect requires SM100a/SM103a",
)
requires_gfx950 = pytest.mark.skipif(
    not _on_gfx950(), reason="This test exercises the gfx950 launch configuration"
)


def _max_smem_per_block() -> int:
    props = torch.cuda.get_device_properties(0)
    # ROCm reports no opt-in limit; the default per-block limit is the maximum.
    return getattr(
        props, "shared_memory_per_block_optin", props.shared_memory_per_block
    )


# BF16 persistent_topk refuses devices below 128 KiB per block (gfx942: 64 KiB).
requires_bf16_topk_smem = pytest.mark.skipif(
    current_platform.is_cuda_alike() and _max_smem_per_block() < 128 * 1024,
    reason="bfloat16 persistent_topk requires 128 KiB shared memory",
)


COOPERATIVE_TOPK_BACKEND = pytest.param(
    "cooperative_topk",
    marks=pytest.mark.skipif(
        not _can_launch_cooperative_topk(),
        reason="cooperative_topk requires SM90+, not SM110",
    ),
)
PERSISTENT_TOPK_BACKEND = pytest.param(
    "persistent_topk",
    marks=pytest.mark.skipif(
        not current_platform.is_cuda_alike(),
        reason="persistent_topk requires CUDA or ROCm",
    ),
)
WORKSPACE_TOPK_BACKENDS = [PERSISTENT_TOPK_BACKEND, COOPERATIVE_TOPK_BACKEND]
TOPK_BACKENDS = ["top_k_per_row_decode", *WORKSPACE_TOPK_BACKENDS]


def _run_topk_backend(
    backend: str,
    logits: torch.Tensor,
    lengths: torch.Tensor,
    indices: torch.Tensor,
    top_k: int,
    max_seq_len: int,
    next_n: int = 1,
) -> None:
    if backend == "top_k_per_row_decode":
        torch.ops._C.top_k_per_row_decode(
            logits,
            next_n,
            lengths,
            indices,
            indices.shape[0],
            logits.stride(0),
            logits.stride(1),
            top_k,
        )
    elif backend == "persistent_topk":
        workspace = torch.empty(
            RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device="cuda"
        )
        torch.ops._C.persistent_topk(
            logits, lengths, indices, workspace, top_k, max_seq_len
        )
    elif backend == "cooperative_topk":
        if indices.shape[0] > 64:
            pytest.skip(
                "cooperative_topk supports <=64 rows; "
                "persistent_topk covers larger batches"
            )
        if logits.stride(0) % 4 != 0:
            pytest.skip(
                "cooperative_topk requires row stride divisible by 4; "
                "persistent_topk covers unaligned strides"
            )
        workspace = torch.empty(
            RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device="cuda"
        )
        torch.ops._C.cooperative_topk(
            logits, lengths, indices, workspace, top_k, max_seq_len
        )
    else:
        raise ValueError(f"Unknown top-k backend: {backend}")


def create_random_logits(
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    dtype: torch.dtype,
    seed: int,
    clean_logits: bool,
    data_generation: str,
) -> torch.Tensor:
    """Create random logits tensor for testing."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Generate logits with some structure to make testing more meaningful
    if data_generation == "random":
        logits = torch.randn(
            row_starts.shape[0], max(row_ends), dtype=dtype, device="cuda"
        )
    elif data_generation == "10LSBits":
        top_22_bits_mask = 0xFFFFFC00
        last_10_bits_mask = 0x000003FF
        fixed_top_22_bits = 0x3F900000
        # Generate random bits for the last 10 bits
        random_bottom_bits = torch.randint(
            0,
            2**10,
            (row_starts.shape[0], max(row_ends)),
            dtype=torch.int32,
            device="cuda",
        )
        # Combine: fixed top 22 bits with random last 10 bits
        logits_bits = (fixed_top_22_bits & top_22_bits_mask) | (
            random_bottom_bits & last_10_bits_mask
        )
        logits = logits_bits.view(dtype)

    if clean_logits:
        for i, end in enumerate(row_ends):
            logits[i, end:] = float("-inf")
    return logits


def create_row_boundaries(
    seq_len: int, vocab_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create row start and end indices for testing."""
    row_starts = torch.zeros(seq_len, dtype=torch.int32, device="cuda")
    row_ends = torch.arange(1, seq_len + 1, device="cuda", dtype=torch.int32)
    return row_starts, row_ends


def compare_top_k_results(
    logits: torch.Tensor,
    cuda_indices: torch.Tensor,
    torch_indices: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    top_k: int,
    tolerance: float = 1e-5,
) -> bool:
    """Compare results from CUDA top_k_per_row with torch.topk.
    Both results should be sorted and contain the same top-k elements.
    """
    num_rows = cuda_indices.shape[0]

    for row_idx in range(num_rows):
        # Get valid elements using row boundaries
        row_start = row_starts[row_idx].item()
        row_end = row_ends[row_idx].item()
        row_length = row_end - row_start
        num_valid = min(top_k, row_length)
        cuda_row_indices = cuda_indices[row_idx][:num_valid].cpu()
        torch_row_indices = torch_indices[row_idx][:num_valid].cpu()

        # Compare the sets of indices first
        cuda_set = set(cuda_row_indices.tolist())
        torch_set = set(torch_row_indices.tolist())
        if cuda_set == torch_set:
            continue

        # Any difference in elements, compare the values
        logits_row = logits[row_idx]
        cuda_row_values = [logits_row[i] for i in cuda_row_indices]
        torch_row_values = [logits_row[i] for i in torch_row_indices]

        cuda_only_values, torch_only_values = [], []
        for idx in cuda_set - torch_set:
            cuda_pos = (cuda_row_indices == idx).nonzero(as_tuple=True)[0]
            cuda_only_values.append(cuda_row_values[cuda_pos[0]])

        for idx in torch_set - cuda_set:
            torch_pos = (torch_row_indices == idx).nonzero(as_tuple=True)[0]
            torch_only_values.append(torch_row_values[torch_pos[0]])

        if len(cuda_only_values) != len(torch_only_values):
            return False
        if not torch.allclose(
            torch.tensor(cuda_only_values),
            torch.tensor(torch_only_values),
            rtol=tolerance,
            atol=tolerance,
        ):
            return False

    return True


def validate_topk_against_reference(
    logits: torch.Tensor,
    cuda_indices: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    top_k: int,
    kernel_name: str,
) -> None:
    """Validate CUDA top-k results against PyTorch reference implementation.

    Args:
        logits: Input logits tensor
        cuda_indices: CUDA kernel output indices
        row_starts: Row start positions
        row_ends: Row end positions
        top_k: Number of top elements to select
        kernel_name: Name of the kernel being tested (for error messages)

    """
    num_rows = cuda_indices.shape[0]
    torch_indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    for i in range(num_rows):
        row_end = int(row_ends[i])
        k_i = min(top_k, row_end)
        idx = logits[i, :row_end].topk(k_i, dim=-1)[1]
        torch_indices[i, :k_i] = idx

    assert compare_top_k_results(
        logits, cuda_indices, torch_indices, row_starts, row_ends, top_k
    ), f"{kernel_name} results don't match torch.topk"


@pytest.mark.parametrize("num_rows", NUM_ROWS)
@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("clean_logits", [True, False])
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@torch.inference_mode()
def test_top_k_per_row(
    num_rows: int,
    top_k: int,
    clean_logits: bool,
) -> None:
    """Test top_k_per_row."""
    set_random_seed(0)
    torch.set_default_device("cuda:0")

    # Create test data
    vocab_size = 20000
    row_starts, row_ends = create_row_boundaries(num_rows, vocab_size)
    logits = create_random_logits(
        row_starts, row_ends, torch.float32, 42, clean_logits, "random"
    )

    # Create output tensors
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    # Run CUDA implementation
    torch.ops._C.top_k_per_row_prefill(
        logits,
        row_starts,
        row_ends,
        indices,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        top_k,
    )

    # Run reference implementation
    torch_indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")
    for i in range(num_rows):
        row_end = int(row_ends[i])
        k_i = min(top_k, row_end)
        idx = logits[i, :row_end].topk(k_i, dim=-1)[1]
        torch_indices[i, :k_i] = idx

    # Compare results
    assert compare_top_k_results(
        logits, indices, torch_indices, row_starts, row_ends, top_k
    ), "CUDA top_k_per_row_prefill results don't match torch.topk"


def _run_top_k_per_row_decode_test(
    top_k: int,
    batch_size: int,
    next_n: int,
    vocab_size: int,
    clean_logits: bool,
    data_generation: str,
) -> None:
    """Helper function to run top_k_per_row_decode test with given parameters."""
    torch.set_default_device("cuda:0")

    # Create test data
    num_rows = batch_size * next_n
    seq_lens = torch.randint(
        low=next_n,
        high=vocab_size,
        size=(batch_size,),
        dtype=torch.int32,
        device="cuda",
    )
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")
    row_indices = torch.arange(num_rows, device="cuda") // next_n
    next_n_offset = torch.arange(num_rows, device="cuda") % next_n
    row_ends = seq_lens[row_indices] - next_n + next_n_offset + 1
    logits = create_random_logits(
        row_starts, row_ends, torch.float32, 42, clean_logits, data_generation
    )

    # Create output tensors
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    # Run CUDA implementation
    torch.ops._C.top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        indices,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        top_k,
    )

    torch.accelerator.synchronize()

    # Run reference implementation
    torch_indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")
    for i in range(num_rows):
        row_end = int(row_ends[i])
        k_i = min(top_k, row_end)
        idx = logits[i, :row_end].topk(k_i, dim=-1)[1]
        torch_indices[i, :k_i] = idx

    # Compare results
    assert compare_top_k_results(
        logits, indices, torch_indices, row_starts, row_ends, top_k
    ), "CUDA top_k_per_row_decode results don't match torch.topk"


@pytest.mark.parametrize("top_k", TOP_K_VALUES)
@pytest.mark.parametrize("batch_size", BATCH_SIZE)
@pytest.mark.parametrize("next_n", NEXT_N)
@pytest.mark.parametrize("clean_logits", [True, False])
@pytest.mark.parametrize("data_generation", DATA_GENERATION)
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@torch.inference_mode()
def test_top_k_per_row_decode(
    top_k: int,
    batch_size: int,
    next_n: int,
    clean_logits: bool,
    data_generation: str,
) -> None:
    """Test top_k_per_row with seq_lens tensor."""
    set_random_seed(0)
    vocab_size = 20000
    _run_top_k_per_row_decode_test(
        top_k, batch_size, next_n, vocab_size, clean_logits, data_generation
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("clean_logits", [True, False])
@torch.inference_mode()
def test_top_k_per_row_decode_large_vocab_size(clean_logits: bool) -> None:
    """Test top_k_per_row_decode with large vocabulary size."""
    set_random_seed(0)
    top_k = 2048
    batch_size = 2
    next_n = 2
    vocab_size = 300000
    data_generation = "random"
    _run_top_k_per_row_decode_test(
        top_k, batch_size, next_n, vocab_size, clean_logits, data_generation
    )


@pytest.mark.parametrize(
    "batch_size,num_speculative_tokens,min_seq_len,max_seq_len",
    [
        pytest.param(1, 2, 125_000, 250_000, id="eight-splits"),
        pytest.param(7, 4, 125_000, 250_000, id="four-splits"),
        pytest.param(16, 4, 2_500, 2_501, id="dynamic-short-rows"),
        pytest.param(13, 4, 25_000, 25_001, id="dynamic-three-splits"),
        pytest.param(16, 4, 65_535, 65_536, id="dynamic-boundary-mixed"),
        pytest.param(16, 4, 125_000, 125_001, id="dynamic-two-splits"),
        pytest.param(64, 3, 125_000, 125_001, id="dynamic-two-splits-max-rows"),
        pytest.param(64, 4, 125_000, 125_001, id="baseline-fallback"),
    ],
)
@pytest.mark.skipif(not current_platform.is_rocm(), reason="This test requires ROCm")
@torch.inference_mode()
def test_top_k_per_row_decode_gfx950_long_c4a(
    batch_size: int,
    num_speculative_tokens: int,
    min_seq_len: int,
    max_seq_len: int,
) -> None:
    properties = torch.cuda.get_device_properties(0)
    if not properties.gcnArchName.startswith("gfx950"):
        pytest.skip("This test exercises the gfx950 launch configuration")

    query_tokens = num_speculative_tokens + 1
    num_rows = batch_size * query_tokens
    stride = 262_144
    top_k = 1024
    offsets = torch.arange(num_rows, dtype=torch.int32, device="cuda")
    seq_lens = min_seq_len + offsets * (max_seq_len - min_seq_len) // max(
        num_rows - 1, 1
    )
    seq_lens = seq_lens.reshape(batch_size, query_tokens)
    logits = torch.randn(num_rows, stride, dtype=torch.float32, device="cuda")
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    torch.ops._C.top_k_per_row_decode(
        logits,
        query_tokens,
        seq_lens,
        indices,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        top_k,
    )

    row_starts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")
    validate_topk_against_reference(
        logits,
        indices,
        row_starts,
        seq_lens.reshape(-1),
        top_k,
        "gfx950 long C4A top-k",
    )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="This test requires ROCm")
@torch.inference_mode()
def test_top_k_per_row_decode_gfx950_long_c4a_1d_seq_lens() -> None:
    properties = torch.cuda.get_device_properties(0)
    if not properties.gcnArchName.startswith("gfx950"):
        pytest.skip("This test exercises the gfx950 launch configuration")

    batch_size = 20
    query_tokens = 4
    num_rows = batch_size * query_tokens
    stride = 262_144
    top_k = 1024
    seq_lens = torch.linspace(
        125_003,
        250_000,
        batch_size,
        dtype=torch.int32,
        device="cuda",
    )
    row_offsets = torch.arange(query_tokens, dtype=torch.int32, device="cuda")
    row_ends = (seq_lens[:, None] - query_tokens + row_offsets + 1).reshape(-1)
    logits = torch.randn(num_rows, stride, dtype=torch.float32, device="cuda")
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    torch.ops._C.top_k_per_row_decode(
        logits,
        query_tokens,
        seq_lens,
        indices,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        top_k,
    )

    row_starts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")
    validate_topk_against_reference(
        logits,
        indices,
        row_starts,
        row_ends,
        top_k,
        "gfx950 long C4A top-k with 1-D sequence lengths",
    )


def _assert_exact_topk(
    logits: torch.Tensor, indices: torch.Tensor, row_ends: torch.Tensor
) -> None:
    ends = row_ends.reshape(-1, 1).clamp_min(0)
    valid = (indices >= 0) & (indices < ends)
    assert torch.equal(valid.sum(1), ends.clamp_max(indices.shape[1]).flatten())
    assert torch.all(valid | (indices == -1))
    ordered = indices.sort(1).values
    assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()

    width = int(ends.max())
    visible = logits[:, :width].clone()
    columns = torch.arange(width, device=logits.device)
    visible.masked_fill_(columns[None, :] >= ends, float("-inf"))
    expected = visible.topk(min(indices.shape[1], width), dim=1).values
    selected = logits.gather(1, indices.clamp_min(0).long())
    selected.masked_fill_(~valid, float("-inf"))
    selected = selected.sort(1, descending=True).values
    assert torch.equal(selected[:, : expected.shape[1]], expected)


@requires_gfx950
@torch.inference_mode()
def test_top_k_per_row_decode_gfx950_k512_1d_seq_lens() -> None:
    """Honor causal offsets and exact compressed lengths, including short rows."""
    next_n, width, top_k = 6, 16_384, 512
    lengths = torch.tensor(
        [0, 1, 511, 512, 513, 1023, 1024, 16_000],
        dtype=torch.int32,
        device="cuda",
    )
    offsets = torch.arange(next_n, dtype=torch.int32, device="cuda")
    row_ends = (lengths[:, None] - next_n + offsets + 1).clamp_min(0).flatten()
    rows = row_ends.numel()
    storage = torch.full((rows, width + 8), 1e20, dtype=torch.float32, device="cuda")
    logits = storage[:, 1 : width + 1]
    logits[:, :16_000] = torch.arange(16_000, dtype=torch.float32, device="cuda")
    indices = torch.full((rows, top_k), -777, dtype=torch.int32, device="cuda")
    _run_topk_backend(
        "top_k_per_row_decode", logits, lengths, indices, top_k, width, next_n
    )
    _assert_exact_topk(logits, indices, row_ends)


@pytest.mark.parametrize(
    ("rows", "row_length"),
    [
        pytest.param(128, 65_536, id="single-before-64k"),
        pytest.param(128, 65_537, id="four-splits-after-64k"),
        pytest.param(129, 262_144, id="single-before-three-split-length"),
        pytest.param(129, 262_145, id="three-splits-after-256k"),
        pytest.param(160, 262_145, id="three-splits-upper-row-bound"),
        pytest.param(161, 262_144, id="single-before-two-split-length"),
        pytest.param(161, 262_145, id="two-splits-after-256k"),
        pytest.param(256, 262_145, id="two-splits-upper-row-bound"),
        pytest.param(257, 262_145, id="large-row-single-block"),
        pytest.param(384, 262_145, id="optimized-row-limit"),
        pytest.param(385, 262_145, id="native-fallback"),
    ],
)
@requires_gfx950
@torch.inference_mode()
def test_top_k_per_row_decode_gfx950_k512_split_policy_boundaries(
    rows: int, row_length: int
) -> None:
    width, top_k = 262_145, 512
    row = torch.arange(width, dtype=torch.float32, device="cuda")
    logits = row.expand(rows, -1)
    lengths = torch.full((rows,), row_length, dtype=torch.int32, device="cuda")
    indices = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")

    _run_topk_backend("top_k_per_row_decode", logits, lengths, indices, top_k, width)

    expected = torch.arange(
        row_length - top_k, row_length, dtype=torch.int32, device="cuda"
    ).expand_as(indices)
    assert torch.equal(indices.sort(1).values, expected)


@requires_gfx950
@torch.inference_mode()
def test_top_k_per_row_decode_gfx950_k512_masked_graph_replay() -> None:
    """Preserve visible top-k scores when masks and lengths change on replay."""
    rows, next_n, width, top_k = 24, 6, 262_145, 512
    logits = torch.full((rows, width), 1e20, dtype=torch.float32, device="cuda")
    lengths = torch.full(
        (rows // next_n, next_n), 70_000, dtype=torch.int32, device="cuda"
    )
    indices = torch.full((rows, top_k), -777, dtype=torch.int32, device="cuda")
    logits[:, :70_000] = float("-inf")
    bin_sizes = [128, 129, 1024, 1025]
    for row in range(rows):
        pattern = row % 9
        if pattern < 4:
            count = [0, 1, 511, 513][pattern]
            logits[row, :count] = torch.arange(
                count, dtype=torch.float32, device="cuda"
            )
        elif pattern == 4:
            logits[row, :511] = 0
            logits[row, 511] = torch.finfo(torch.float32).min
        else:
            count = bin_sizes[pattern - 5]
            higher = max(0, top_k - count // 2)
            logits[row, :higher] = 2
            logits[row, higher : higher + count] = 1
            logits[row, higher] = 1 + 2**-23

    def run() -> None:
        _run_topk_backend(
            "top_k_per_row_decode", logits, lengths, indices, top_k, width, next_n
        )

    run()
    _assert_exact_topk(logits, indices, lengths)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    indices.fill_(-777)
    graph.replay()
    _assert_exact_topk(logits, indices, lengths)

    bounds = [
        0,
        511,
        512,
        513,
        16_384,
        16_385,
        131_072,
        131_073,
        262_144,
        262_145,
    ]
    row_bounds = torch.tensor(bounds, dtype=torch.int32, device="cuda")
    repeats = (rows + len(bounds) - 1) // len(bounds)
    lengths.flatten().copy_(row_bounds.repeat(repeats)[:rows])
    logits[:] = torch.arange(width, dtype=torch.float32, device="cuda")
    indices.fill_(-777)
    graph.replay()
    _assert_exact_topk(logits, indices, lengths)


@pytest.mark.parametrize("top_k", [512, 1024, 2048, 4096])
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@torch.inference_mode()
def test_top_k_per_row_decode_split_work_short_rows(top_k: int) -> None:
    """In a graph, rows no longer than k skip the split as lengths change."""
    set_random_seed(0)
    # Wider than kSplitWorkThreshold. With 8 rows, gfx950 sends k = 1024 to its
    # own split launch, which takes at most 64 rows.
    next_n, width = 2, 262_144
    steps = [[0, top_k, 3 * top_k, width], [top_k + 1, 1, width - 1, top_k - 1]]
    lengths = torch.tensor(steps[0], dtype=torch.int32, device="cuda")
    rows = lengths.numel() * next_n
    logits = torch.randn(rows, width, device="cuda").bfloat16().float()
    indices = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
    offsets = torch.arange(next_n, dtype=torch.int32, device="cuda")

    def run() -> None:
        _run_topk_backend(
            "top_k_per_row_decode", logits, lengths, indices, top_k, width, next_n
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for step in steps:
        lengths.copy_(torch.tensor(step, dtype=torch.int32))
        indices.fill_(-777)
        graph.replay()
        row_ends = (lengths[:, None] - next_n + offsets + 1).clamp_min(0)
        _assert_exact_topk(logits, indices, row_ends)
        _assert_leading_topk(indices, row_ends)


@requires_gfx950
@torch.inference_mode()
def test_top_k_per_row_decode_gfx950_k512_few_rows_one_block() -> None:
    next_n, width, narrow_width, top_k = 7, 524_288, 36_864, 512
    gen = torch.Generator(device="cuda").manual_seed(0)
    lengths = torch.tensor([20_000, 36_864], dtype=torch.int32, device="cuda")
    offsets = torch.arange(next_n, dtype=torch.int32, device="cuda")
    rows = lengths.numel() * next_n
    logits = torch.randn(rows, width, generator=gen, dtype=torch.float32, device="cuda")
    indices = torch.full((rows, top_k), -777, dtype=torch.int32, device="cuda")

    narrow = logits[:, :narrow_width]
    torch.accelerator.reset_peak_memory_stats()
    allocated = torch.accelerator.memory_allocated()
    _run_topk_backend(
        "top_k_per_row_decode", narrow, lengths, indices, top_k, narrow_width, next_n
    )
    assert torch.accelerator.max_memory_allocated() == allocated
    row_ends = (lengths[:, None] - next_n + offsets + 1).flatten()
    _assert_exact_topk(narrow, indices, row_ends)

    def run() -> None:
        _run_topk_backend(
            "top_k_per_row_decode", logits, lengths, indices, top_k, width, next_n
        )

    run()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    for step_lengths in ([20_000, 36_865], [16_391, 70_000], [20_000, 36_864]):
        lengths.copy_(torch.tensor(step_lengths, dtype=torch.int32))
        indices.fill_(-777)
        graph.replay()
        row_ends = (lengths[:, None] - next_n + offsets + 1).flatten()
        _assert_exact_topk(logits, indices, row_ends)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="This test requires ROCm")
@torch.inference_mode()
def test_aiter_c4a_prefill_topk_returns_sequence_local_indices() -> None:
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        _launch_aiter_top_k_per_row_prefill,
    )

    row_starts = torch.tensor([1, 6, 20], dtype=torch.int32, device="cuda")
    row_ends = torch.tensor([3, 18, 23], dtype=torch.int32, device="cuda")
    logits = torch.arange(96, dtype=torch.float32, device="cuda").reshape(3, 32)
    top_k = 4
    indices = torch.empty((3, top_k), dtype=torch.int32, device="cuda")

    if not rocm_aiter_ops.is_indexer_top_k_supported(
        is_prefill=True,
        compress_ratio=4,
        num_rows=logits.shape[0],
    ):
        pytest.skip("AITER top-k is unavailable")
    # The launcher fills `indices` in place; the test pins that it returns nothing.
    assert (
        _launch_aiter_top_k_per_row_prefill(  # type: ignore[func-returns-value]
            logits,
            row_starts,
            row_ends,
            indices,
            top_k,
        )
        is None
    )

    for row_idx, (row_start, row_end) in enumerate(
        zip(row_starts.tolist(), row_ends.tolist())
    ):
        num_valid = min(top_k, row_end - row_start)
        expected = logits[row_idx, row_start:row_end].topk(num_valid).indices
        actual = indices[row_idx, :num_valid]
        assert set(actual.tolist()) == set(expected.tolist())
        assert torch.all(indices[row_idx, num_valid:] == -1)


@pytest.mark.parametrize("num_speculative_tokens", [2, 3, 4])
@pytest.mark.skipif(not current_platform.is_rocm(), reason="This test requires ROCm")
@torch.inference_mode()
def test_aiter_c4a_decode_topk_uses_exact_mtp_lengths(
    num_speculative_tokens: int,
) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    query_tokens = num_speculative_tokens + 1
    offsets = torch.arange(query_tokens, dtype=torch.int32, device="cuda")
    final_uncompressed_lens = torch.tensor([43, 59], dtype=torch.int32, device="cuda")
    seq_lens = (final_uncompressed_lens[:, None] - query_tokens + offsets + 1) // 4
    seq_lens[0, 0] = 0

    num_rows = seq_lens.numel()
    logits = torch.arange(num_rows * 16, dtype=torch.float32, device="cuda").reshape(
        num_rows, 16
    )
    top_k = 4
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    if not rocm_aiter_ops.is_indexer_top_k_supported(
        is_prefill=False,
        compress_ratio=4,
        num_rows=num_rows,
        max_valid_seq_len=seq_lens.max().item(),
    ):
        pytest.skip("AITER top-k is unavailable")
    assert (
        rocm_aiter_ops.indexer_top_k_decode(
            logits,
            1,
            seq_lens.reshape(-1),
            indices,
            top_k,
        )
        is None
    )

    for row_idx, row_end in enumerate(seq_lens.reshape(-1).tolist()):
        num_valid = min(top_k, row_end)
        expected = logits[row_idx, :row_end].topk(num_valid).indices
        actual = indices[row_idx, :num_valid]
        assert set(actual.tolist()) == set(expected.tolist())
        assert torch.all(indices[row_idx, num_valid:] == -1)


@requires_gfx950
@torch.inference_mode()
def test_aiter_decode_topk_matches_per_row_under_mtp() -> None:
    """The aiter backend expands (B, 1) seq_lens into per-row ends before
    launching, so next_n > 1 must agree with the in-tree kernel, including
    the rows that clamp to a zero-length prefix.
    """
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk

    next_n = 4
    top_k = 512
    num_columns = 1024
    seq_lens = torch.tensor([[2], [513], [700]], dtype=torch.int32, device="cuda")
    num_rows = seq_lens.shape[0] * next_n

    # An explicit backend request raises instead of falling back, so the guard
    # has to be resolve_backend's, not the is_indexer_top_k_supported heuristic.
    if not (rocm_aiter_ops.is_enabled() and rocm_aiter_ops.is_indexer_top_k_enabled()):
        pytest.skip("AITER top-k is unavailable")

    torch.manual_seed(0)
    logits = torch.randn(num_rows, num_columns, dtype=torch.float32, device="cuda")

    outputs = {}
    for backend in ("aiter", "per_row"):
        indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")
        get_indexer_topk(backend)(logits, seq_lens, next_n, indices, top_k, num_columns)
        outputs[backend] = indices

    row_ends = (
        (seq_lens - next_n + 1 + torch.arange(next_n, device="cuda"))
        .clamp_(min=0)
        .reshape(-1)
        .tolist()
    )
    assert row_ends[:next_n] == [0, 0, 1, 2]

    for row_idx, row_end in enumerate(row_ends):
        num_valid = min(top_k, row_end)
        aiter_row = outputs["aiter"][row_idx]
        assert set(aiter_row[:num_valid].tolist()) == set(
            outputs["per_row"][row_idx][:num_valid].tolist()
        )
        assert torch.all(aiter_row[num_valid:] == -1)


def _assert_leading_topk(indices: torch.Tensor, row_ends: torch.Tensor) -> None:
    """The sparse-MLA index remap reads only the first min(len, k) slots of a
    row, so those must hold distinct in-range indices and the rest must be -1."""
    ends = row_ends.reshape(-1, 1)
    slots = torch.arange(indices.shape[1], device=indices.device)[None, :]
    leading = slots < ends.clamp(0, indices.shape[1])
    assert torch.all(torch.where(leading, (indices >= 0) & (indices < ends), True))
    assert torch.all(indices[~leading] == -1)
    ordered = indices.sort(1).values
    assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()


def _distinct_logits(rows: int, num_columns: int) -> torch.Tensor:
    # Distinct values per row: the selected set is unique, so it must match.
    return torch.rand(rows, num_columns, device="cuda").argsort(dim=1).float()


def _force_aiter_dsa_decode_topk(monkeypatch) -> bool:
    """Turn AITER on, which CI leaves off, and report whether this device runs
    AITER's DSA decode top-k. On MI300X/MI325X, a call that reaches AITER's own
    routing rather than FlyDSL fails."""
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    if not rocm_aiter_ops.is_gfx942_dsa_decode_top_k_enabled():
        return bool(rocm_aiter_ops.is_indexer_top_k_enabled())
    import aiter.ops.topk

    def dispatcher(*args, **kwargs):
        raise AssertionError("the call went through AITER's own routing")

    monkeypatch.setattr(aiter.ops.topk, "top_k_per_row_decode", dispatcher)
    return True


def _assert_matches_in_tree(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    native = torch.full_like(indices, -777)
    torch.ops._C.top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        native,
        logits.shape[0],
        logits.stride(0),
        logits.stride(1),
        indices.shape[1],
    )
    for out in (native, indices):
        _assert_leading_topk(out, row_ends)
    assert torch.equal(native.sort(1).values, indices.sort(1).values)


@pytest.mark.parametrize("num_columns", [16_384, 40_960, 133_120, 1_048_576])
@pytest.mark.parametrize("next_n", [1, 2])
@pytest.mark.skipif(not current_platform.is_rocm(), reason="This test requires ROCm")
@torch.inference_mode()
def test_aiter_dsa_decode_topk_matches_per_row(
    monkeypatch, num_columns: int, next_n: int
) -> None:
    """DeepSeek-V3.2 / GLM-5 decode (uncompressed, k=2048): AITER must select
    the in-tree kernel's indices, in the leading slots of each row. MI300X and
    MI325X run FlyDSL: its one-workgroup kernel at 16,384 columns, one
    workgroup per row at 40,960, and its split kernel on the wider ones."""
    from vllm._aiter_ops import rocm_aiter_ops

    top_k = 2048
    if not _force_aiter_dsa_decode_topk(monkeypatch):
        pytest.skip("AITER top-k is unavailable")

    lengths = torch.tensor(
        [0, 1, 2047, 2048, 2049, 5000, num_columns - 3, num_columns],
        dtype=torch.int32,
        device="cuda",
    )
    offsets = torch.arange(next_n, dtype=torch.int32, device="cuda")
    row_ends = (lengths[:, None] - next_n + 1 + offsets).clamp_min(0)
    seq_lens = row_ends if next_n > 1 else row_ends.flatten()
    rows = row_ends.numel()

    set_random_seed(0)
    logits = _distinct_logits(rows, num_columns)
    columns = torch.arange(num_columns, device="cuda")
    logits.masked_fill_(columns[None, :] >= row_ends.reshape(-1, 1), 1e20)

    aiter = torch.full((rows, top_k), -777, dtype=torch.int32, device="cuda")
    rocm_aiter_ops.indexer_top_k_decode(logits, 1, seq_lens.reshape(-1), aiter, top_k)
    _assert_matches_in_tree(logits, next_n, seq_lens, row_ends, aiter)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="This test requires ROCm")
@torch.inference_mode()
def test_aiter_dsa_prefill_topk_matches_per_row() -> None:
    """DeepSeek-V3.2 / GLM-5 prefill (k=2048): two sequences packed in one
    chunk; AITER's localized indices must match the in-tree kernel's."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        _launch_aiter_top_k_per_row_prefill,
    )

    top_k = 2048
    if not rocm_aiter_ops.is_indexer_top_k_enabled():
        pytest.skip("AITER top-k is unavailable")

    positions = [(0, p) for p in (0, 1, 2046, 2047, 2048, 4999)]
    positions += [(5000, p) for p in (0, 2500, 2999)]
    row_starts = torch.tensor(
        [s for s, _ in positions], dtype=torch.int32, device="cuda"
    )
    row_ends = torch.tensor(
        [s + p + 1 for s, p in positions], dtype=torch.int32, device="cuda"
    )
    rows, num_columns = len(positions), 8000

    set_random_seed(0)
    logits = _distinct_logits(rows, num_columns)
    native = torch.full((rows, top_k), -777, dtype=torch.int32, device="cuda")
    torch.ops._C.top_k_per_row_prefill(
        logits,
        row_starts,
        row_ends,
        native,
        rows,
        logits.stride(0),
        logits.stride(1),
        top_k,
    )
    aiter = torch.full_like(native, -777)
    _launch_aiter_top_k_per_row_prefill(logits, row_starts, row_ends, aiter, top_k)

    for indices in (native, aiter):
        _assert_leading_topk(indices, row_ends - row_starts)
    assert torch.equal(native.sort(1).values, aiter.sort(1).values)


def _enable_aiter_topk(monkeypatch, enabled: bool = True) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setattr(
        rocm_aiter_ops, "is_indexer_top_k_enabled", lambda: enabled, raising=True
    )
    monkeypatch.setattr(
        rocm_aiter_ops,
        "is_gfx942_dsa_decode_top_k_enabled",
        lambda: False,
        raising=True,
    )


def _enable_gfx942_dsa_topk(monkeypatch, enabled: bool = True) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setattr(
        rocm_aiter_ops, "is_indexer_top_k_enabled", lambda: False, raising=True
    )
    monkeypatch.setattr(
        rocm_aiter_ops,
        "is_gfx942_dsa_decode_top_k_enabled",
        lambda: enabled,
        raising=True,
    )


@pytest.mark.parametrize(
    "gfx942_enabled, overrides, expected",
    [
        pytest.param(
            True,
            {"max_valid_seq_len": _GFX942_DSA_FLYDSL_MIN_DECODE_SEQ_LEN},
            True,
            id="min-length",
        ),
        pytest.param(
            True, {"num_rows": _GFX942_DSA_FLYDSL_MAX_DECODE_ROWS}, True, id="max-rows"
        ),
        pytest.param(
            True, {"num_rows": 8, "max_valid_seq_len": 1 << 20}, True, id="1m-columns"
        ),
        pytest.param(
            True,
            {"max_valid_seq_len": _GFX942_DSA_FLYDSL_MIN_DECODE_SEQ_LEN - 1},
            False,
            id="below-min-length",
        ),
        pytest.param(True, {"max_valid_seq_len": None}, False, id="no-length-bound"),
        pytest.param(
            True,
            {"num_rows": _GFX942_DSA_FLYDSL_MAX_DECODE_ROWS + 1},
            False,
            id="too-many-rows",
        ),
        pytest.param(True, {"topk_tokens": 1024}, False, id="k1024"),
        pytest.param(True, {"topk_tokens": None}, False, id="no-k"),
        pytest.param(True, {"is_prefill": True}, False, id="prefill"),
        pytest.param(True, {"compress_ratio": 4}, False, id="compressed"),
        pytest.param(False, {}, False, id="gfx942-off"),
    ],
)
def test_gfx942_dsa_topk_kernel_selection(
    monkeypatch, gfx942_enabled: bool, overrides: dict, expected: bool
) -> None:
    """MI300X/MI325X take AITER only for DSA decode at k=2048, within the
    measured length bound and row count; everything else stays in-tree."""
    from vllm._aiter_ops import rocm_aiter_ops

    _enable_gfx942_dsa_topk(monkeypatch, enabled=gfx942_enabled)
    long_decode_row = dict(
        is_prefill=False,
        compress_ratio=1,
        num_rows=1,
        max_valid_seq_len=262_144,
        topk_tokens=2048,
    )
    kwargs = long_decode_row | overrides
    assert rocm_aiter_ops.is_indexer_top_k_supported(**kwargs) is expected


@pytest.mark.skipif(not current_platform.is_rocm(), reason="This test requires ROCm")
@pytest.mark.parametrize(
    "gate, overrides, expected_rows",
    [
        pytest.param("gfx942", {}, [1, 256], id="decode"),
        pytest.param("gfx942", {"max_rows": 1}, [1], id="one-row"),
        pytest.param(
            "gfx942",
            {"max_rows": 4 * _GFX942_DSA_FLYDSL_MAX_DECODE_ROWS},
            [1, _GFX942_DSA_FLYDSL_MAX_DECODE_ROWS],
            id="rows-clamped",
        ),
        pytest.param(
            "gfx942",
            {"width": _GFX942_DSA_FLYDSL_MIN_DECODE_SEQ_LEN - 1},
            [],
            id="below-min-length",
        ),
        pytest.param("gfx942", {"compress_ratio": 4}, [], id="compressed"),
        pytest.param("gfx942", {"topk_tokens": 512}, [], id="k512"),
        pytest.param("off", {}, [], id="gfx942-off"),
        pytest.param("aiter-topk", {}, [], id="aiter-topk"),
    ],
)
def test_gfx942_flydsl_decode_topk_warmup_keys(
    monkeypatch, gate: str, overrides: dict, expected_rows: list[int]
) -> None:
    """The FlyDSL decode top-k warmup takes one row and the most decode rows
    the gate admits, only where the gate can pick FlyDSL."""
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        _GFX942_FLYDSL_DECODE_TOP_K_KERNEL as kernel,
    )

    if gate == "aiter-topk":
        _enable_aiter_topk(monkeypatch)
    else:
        _enable_gfx942_dsa_topk(monkeypatch, enabled=gate == "gfx942")
    decode = dict(topk_tokens=2048, compress_ratio=1, width=262_144, max_rows=256)
    keys = kernel.get_warmup_keys(**(decode | overrides))
    assert [key.num_rows for key in keys] == expected_rows


@create_new_process_for_each_test("spawn")
def _run_gfx942_flydsl_decode_topk_warmup() -> None:
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.utils import jit_monitor
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        _GFX942_FLYDSL_DECODE_TOP_K_KERNEL,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    flydsl_builds: list[str] = []

    def record(*, backend: str, fn_name: str, **_) -> None:
        if backend == "FlyDSL":
            flydsl_builds.append(fn_name)

    jit_monitor._handle_jit_event = record
    jit_monitor.activate()
    init_workspace_manager(torch.device("cuda"))

    top_k, width, max_rows = 2048, 262_144, 256
    _GFX942_FLYDSL_DECODE_TOP_K_KERNEL.warmup(
        topk_tokens=top_k, compress_ratio=1, width=width, max_rows=max_rows
    )
    assert flydsl_builds, "the JIT monitor saw no FlyDSL build during warmup"
    flydsl_builds.clear()

    with torch.inference_mode():
        for rows in (1, 2, 152, 153, max_rows):
            logits = torch.randn(rows, width, device="cuda")
            seq_lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
            indices = torch.empty(rows, top_k, dtype=torch.int32, device="cuda")
            rocm_aiter_ops.indexer_top_k_decode(logits, 1, seq_lens, indices, top_k)
        torch.accelerator.synchronize()
    assert not flydsl_builds, flydsl_builds


@pytest.mark.skipif(not current_platform.is_rocm(), reason="This test requires ROCm")
def test_gfx942_flydsl_decode_topk_warmup_covers_decode(monkeypatch, tmp_path) -> None:
    """After warmup, no decode batch builds a FlyDSL module, from an empty
    FlyDSL cache. On 304 CUs AITER moves from its split kernel to its one-block
    body above 152 rows."""
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    if not rocm_aiter_ops.is_gfx942_dsa_decode_top_k_enabled():
        pytest.skip("Requires gfx942 at 304 CUs and AITER's FlyDSL top-k")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "flydsl"))
    _run_gfx942_flydsl_decode_topk_warmup()


def test_aiter_c4a_topk_kernel_selection(monkeypatch) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    _enable_aiter_topk(monkeypatch)
    is_supported = rocm_aiter_ops.is_indexer_top_k_supported

    eligible_cases = [
        dict(is_prefill=True, compress_ratio=4, num_rows=1),
        dict(is_prefill=False, compress_ratio=4, num_rows=1, max_valid_seq_len=65_536),
        dict(
            is_prefill=False,
            compress_ratio=4,
            num_rows=257,
            max_valid_seq_len=250_000,
        ),
        dict(
            is_prefill=False,
            compress_ratio=2,
            num_rows=384,
            max_valid_seq_len=1_048_576,
        ),
    ]
    for kwargs in eligible_cases:
        assert is_supported(**kwargs) is True

    ineligible_cases = [
        dict(is_prefill=True, compress_ratio=1, num_rows=1),
        dict(is_prefill=False, compress_ratio=4, num_rows=1, max_valid_seq_len=65_537),
        dict(
            is_prefill=False,
            compress_ratio=4,
            num_rows=256,
            max_valid_seq_len=125_000,
        ),
    ]
    for kwargs in ineligible_cases:
        assert is_supported(**kwargs) is False

    _enable_aiter_topk(monkeypatch, enabled=False)
    assert is_supported(is_prefill=True, compress_ratio=4, num_rows=1) is False


def test_aiter_dsa_topk_kernel_selection(monkeypatch) -> None:
    """The uncompressed DSA indexer takes AITER for k=2048 on every decode
    shape, including FULL-graph decode bounded only by max_model_len, and on
    prefill chunks whose rows reach 32K tokens."""
    from vllm._aiter_ops import rocm_aiter_ops

    _enable_aiter_topk(monkeypatch)
    is_supported = rocm_aiter_ops.is_indexer_top_k_supported

    for kwargs in (
        dict(is_prefill=True, num_rows=16_384, max_valid_seq_len=32_768),
        dict(is_prefill=False, num_rows=1, max_valid_seq_len=1_048_576),
        dict(is_prefill=False, num_rows=256, max_valid_seq_len=4096),
    ):
        assert is_supported(compress_ratio=1, topk_tokens=2048, **kwargs) is True
        assert is_supported(compress_ratio=1, topk_tokens=1024, **kwargs) is False
        assert is_supported(compress_ratio=1, **kwargs) is False

    # Short prefill chunks stay on the in-tree kernel.
    for max_valid_seq_len in (None, 32_767):
        assert (
            is_supported(
                is_prefill=True,
                compress_ratio=1,
                num_rows=1,
                max_valid_seq_len=max_valid_seq_len,
                topk_tokens=2048,
            )
            is False
        )

    _enable_aiter_topk(monkeypatch, enabled=False)
    assert (
        is_supported(
            is_prefill=False,
            compress_ratio=1,
            num_rows=1,
            max_valid_seq_len=1_048_576,
            topk_tokens=2048,
        )
        is False
    )


def test_dsv4_native_top_k_window() -> None:
    """The in-tree decode kernel's measured advantage band over AITER, which
    applies to the DSV4 indexer only."""
    from vllm._aiter_ops import rocm_aiter_ops

    prefers_native = rocm_aiter_ops.dsv4_indexer_prefers_native_top_k
    assert prefers_native(num_rows=128, num_columns=524_288, topk_tokens=512) is True
    assert prefers_native(num_rows=385, num_columns=524_288, topk_tokens=512) is False
    assert prefers_native(num_rows=128, num_columns=1_048_577, topk_tokens=512) is False
    assert prefers_native(num_rows=128, num_columns=524_288, topk_tokens=1024) is False


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "seq_len_range,test_id",
    [
        pytest.param((4000, 8000), "short_sequences", id="short"),
        pytest.param((8000, 32000), "medium_sequences", id="medium"),
        pytest.param((32000, 163840), "long_sequences", id="long"),
    ],
)
@pytest.mark.parametrize("clean_logits", [True, False])
@pytest.mark.parametrize("top_k", [2048])
@pytest.mark.parametrize("next_n", [1, 4])
@pytest.mark.parametrize("backend", WORKSPACE_TOPK_BACKENDS)
@torch.inference_mode()
def test_deepseek_workspace_topk(
    seq_len_range: tuple[int, int],
    test_id: str,
    clean_logits: bool,
    top_k: int,
    next_n: int,
    backend: str,
) -> None:
    """Test workspace top-k backends with varying sequence lengths and speculative
    decoding.
    Supports speculative decoding with next_n > 1.
    """
    set_random_seed(42 if test_id == "short_sequences" else 43)
    torch.set_default_device("cuda:0")

    batch_size = 4
    num_rows = batch_size * next_n

    seq_lens = torch.randint(
        seq_len_range[0],
        seq_len_range[1],
        (batch_size,),
        dtype=torch.int32,
        device="cuda",
    )
    seq_lens = (seq_lens + 3) & ~3  # align to 4 for TMA

    # Compute row boundaries for speculative decoding
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")
    row_indices = torch.arange(num_rows, device="cuda") // next_n
    next_n_offset = torch.arange(num_rows, device="cuda") % next_n
    row_ends = seq_lens[row_indices] - next_n + next_n_offset + 1

    logits = create_random_logits(
        row_starts, row_ends, torch.float32, 42, clean_logits, "random"
    )

    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    if next_n == 1:
        lengths = seq_lens
    else:
        offsets = torch.arange(next_n, device=logits.device, dtype=torch.int32)
        lengths = (seq_lens.unsqueeze(1) - next_n + 1 + offsets).flatten()

    max_seq_len = int(seq_lens.max().item())
    _run_topk_backend(backend, logits, lengths, indices, top_k, max_seq_len, next_n)

    validate_topk_against_reference(
        logits, indices, row_starts, row_ends, top_k, f"{backend} ({test_id})"
    )


@pytest.mark.skipif(
    not (current_platform.is_rocm() or _has_device_capability(80)),
    reason="Requires SM80+ or ROCm",
)
@pytest.mark.parametrize("rows", [65, 128])
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
@pytest.mark.parametrize(
    "distribution", ["random", "10LSBits", "ascending", "constant", "sampled_peaks"]
)
@torch.inference_mode()
def test_persistent_topk_sampled_graph(
    rows: int, top_k: int, distribution: str
) -> None:
    """Sampling and both fallbacks preserve exact values across graph replays."""
    if _max_smem_per_block() < 144 * 1024:
        pytest.skip("Sampled top-k requires at least 144 KiB of shared memory")
    set_random_seed(42)
    min_sampled_length = 98304 if top_k == 512 else 65536
    width = min_sampled_length + 3
    lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    logits = create_random_logits(
        torch.zeros_like(lengths),
        lengths,
        torch.float32,
        42,
        False,
        "10LSBits" if distribution == "10LSBits" else "random",
    )
    if distribution == "ascending":
        logits.copy_(torch.arange(width, device="cuda", dtype=torch.float32))
    elif distribution == "constant":
        logits.fill_(1.0)
    elif distribution == "sampled_peaks":
        # A biased sample leaves fewer than k survivors and must fall back.
        logits.zero_()
        sample = torch.arange(4096, device="cuda")
        positions = (sample // 32) * (width // 128) + sample % 32
        logits[:, positions] = 1 + sample.float() / 4096
    original = logits.clone()
    indices = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
    workspace = torch.empty(RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device="cuda")

    def run() -> None:
        torch.ops._C.persistent_topk(
            logits,
            lengths.view(-1, 4 if rows == 128 else 1),
            indices,
            workspace,
            top_k,
            width,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    positions = torch.arange(width, device="cuda")
    slots = torch.arange(top_k, device="cuda")
    for step in range(3):
        bounds = torch.tensor(
            [
                -1,
                0,
                1,
                top_k - 1,
                top_k,
                32768,
                32769,
                min_sampled_length - 1,
                min_sampled_length,
                width,
                width + 17,
            ],
            dtype=torch.int32,
            device="cuda",
        )
        lengths.copy_(
            bounds[(torch.arange(rows, device="cuda") + step) % bounds.numel()]
        )
        logits.copy_(original if step != 1 else original.flip(1))
        logits.masked_fill_(positions[None] >= lengths[:, None], float("nan"))
        indices.fill_(-2)
        graph.replay()
        valid = slots[None] < lengths.clamp(max=top_k)[:, None]
        assert torch.all(indices[~valid] == -1)
        assert torch.all(((indices >= 0) & (indices < lengths[:, None])) == valid)
        ordered_indices = indices.sort(dim=1).values
        assert torch.all(
            (ordered_indices[:, 1:] != ordered_indices[:, :-1])
            | (ordered_indices[:, 1:] == -1)
        )
        selected = logits.gather(1, indices.clamp_min(0).long())
        selected.masked_fill_(~valid, -float("inf"))
        expected = logits.masked_fill(
            positions[None] >= lengths[:, None], -float("inf")
        )
        torch.testing.assert_close(
            selected.sort(dim=1, descending=True).values,
            expected.topk(top_k, dim=1).values,
            atol=0,
            rtol=0,
        )


def run_large_context_topk_test(
    batch_size: int,
    seq_lens: list[int],
    top_k: int,
    data_type: str = "random",
    seed: int = 42,
    backend: str = "cooperative_topk",
) -> None:
    """Helper to run a top-k backend test with given parameters.

    Args:
        batch_size: Number of rows/sequences
        seq_lens: List of sequence lengths (one per row)
        top_k: Number of top elements to select
        data_type: Type of test data to generate
        seed: Random seed for reproducibility
        backend: Top-k backend to test

    """
    torch.set_default_device("cuda:0")
    set_random_seed(seed)

    # Create test data
    num_rows = batch_size
    max_len = max(seq_lens)
    lengths = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")

    if data_type == "random":
        logits = torch.randn(num_rows, max_len, dtype=torch.float32, device="cuda")
    elif data_type == "sorted_asc":
        # Each row gets its own ascending sequence based on its length
        logits = torch.empty(num_rows, max_len, dtype=torch.float32, device="cuda")
        for i, length in enumerate(seq_lens):
            logits[i, :length] = torch.arange(
                length, dtype=torch.float32, device="cuda"
            )
            if length < max_len:
                logits[i, length:] = float("-inf")
    elif data_type == "sorted_desc":
        # Each row gets its own descending sequence based on its length
        logits = torch.empty(num_rows, max_len, dtype=torch.float32, device="cuda")
        for i, length in enumerate(seq_lens):
            logits[i, :length] = torch.arange(
                length, 0, -1, dtype=torch.float32, device="cuda"
            )
            if length < max_len:
                logits[i, length:] = float("-inf")
    elif data_type == "all_same":
        logits = torch.ones(num_rows, max_len, dtype=torch.float32, device="cuda")
        for i, length in enumerate(seq_lens):
            if length < max_len:
                logits[i, length:] = float("-inf")
    elif data_type == "many_ties":
        # Only 10 unique values, many duplicates
        logits = torch.randint(0, 10, (num_rows, max_len), device="cuda").float() / 10.0
        for i, length in enumerate(seq_lens):
            if length < max_len:
                logits[i, length:] = float("-inf")
    elif data_type == "small_differences":
        # Very small differences to test float precision
        base = torch.randn(num_rows, max_len, dtype=torch.float32, device="cuda")
        noise = (
            torch.randn(num_rows, max_len, dtype=torch.float32, device="cuda") * 1e-6
        )
        logits = base + noise
        for i, length in enumerate(seq_lens):
            if length < max_len:
                logits[i, length:] = float("-inf")
    else:
        raise ValueError(f"Unknown data_type: {data_type}")

    # Create output tensor
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    max_seq_len = max(seq_lens)
    _run_topk_backend(backend, logits, lengths, indices, top_k, max_seq_len)

    torch.accelerator.synchronize()

    torch_indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")
    for i in range(num_rows):
        length = seq_lens[i]
        k_i = min(top_k, length)
        if k_i > 0:
            idx = logits[i, :length].topk(k_i, dim=-1)[1]
            torch_indices[i, :k_i] = idx
            if k_i < top_k:
                torch_indices[i, k_i:] = -1
        else:
            torch_indices[i, :] = -1

    # Compare results
    for i in range(num_rows):
        length = seq_lens[i]
        k_i = min(top_k, length)

        if k_i == 0:
            continue

        cuda_row = indices[i, :k_i].cpu()
        torch_row = torch_indices[i, :k_i].cpu()

        # Filter out -1 padding values from cuda_row
        valid_mask = cuda_row >= 0
        cuda_row = cuda_row[valid_mask]

        # Compare sets (order may differ for ties)
        cuda_set = set(cuda_row.tolist())
        torch_set = set(torch_row.tolist())

        if cuda_set == torch_set:
            continue

        # If sets differ, check if it's due to equal values (ties)
        cuda_vals = logits[i, cuda_row].cpu()
        torch_vals = logits[i, torch_row].cpu()

        # Check that min CUDA value >= max of values NOT in top-k
        if k_i < length:
            non_topk_indices = torch.tensor(
                list(set(range(length)) - cuda_set), dtype=torch.int32
            )
            if len(non_topk_indices) > 0:
                non_topk_vals = logits[i, non_topk_indices].cpu()
                min_cuda_val = cuda_vals.min()
                max_non_topk = non_topk_vals.max()

                # Allow small tolerance for floating point errors
                assert min_cuda_val >= max_non_topk - 1e-4, (
                    f"Row {i}: CUDA top-k contains values smaller than non-top-k. "
                    f"Min CUDA: {min_cuda_val}, Max non-top-k: {max_non_topk}, "
                    f"Length: {length}, k: {k_i}, CUDA indices: {sorted(cuda_set)[:10]}..., "  # noqa: E501
                    f"Expected indices: {sorted(torch_set)[:10]}..."
                )

        # For ties, verify the values are close
        assert torch.allclose(
            cuda_vals.sort(descending=True)[0],
            torch_vals.sort(descending=True)[0],
            rtol=1e-4,
            atol=1e-4,
        ), f"""Row {i}: Top-k values don't match.
            CUDA: {cuda_vals.sort(descending=True)[0][:10]},
            Torch: {torch_vals.sort(descending=True)[0][:10]}"""


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
def test_cooperative_topk_cs2(top_k: int) -> None:
    """The 64-row dispatch uses the two-CTA cooperative kernel."""
    run_large_context_topk_test(
        batch_size=64,
        seq_lens=[65536] * 64,
        top_k=top_k,
        backend="cooperative_topk",
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "test_config",
    [
        # ==================== CATEGORY: Sequence Length Edge Cases ====================
        pytest.param(
            {"seq_lens": [1, 10, 100, 2048], "top_k": 2048, "data_type": "random"},
            id="seq_len_edge_very_small_to_medium",
        ),
        pytest.param(
            {
                "seq_lens": [2049, 2100, 2500, 3000],
                "top_k": 2048,
                "data_type": "random",
            },
            id="seq_len_edge_above_k",
        ),
        pytest.param(
            {"seq_lens": [8000, 16384, 20000], "top_k": 2048, "data_type": "random"},
            id="algo_transition_filtered_radix",
        ),
        # ==================== CATEGORY: Data Distributions ====================
        pytest.param(
            {"seq_lens": [5000, 10000], "top_k": 2048, "data_type": "sorted_asc"},
            id="data_sorted_ascending",
        ),
        pytest.param(
            {"seq_lens": [5000, 10000], "top_k": 2048, "data_type": "sorted_desc"},
            id="data_sorted_descending",
        ),
        pytest.param(
            {"seq_lens": [5000, 10000], "top_k": 2048, "data_type": "all_same"},
            id="data_all_same",
        ),
        pytest.param(
            {"seq_lens": [5000, 10000], "top_k": 2048, "data_type": "many_ties"},
            id="data_many_ties",
        ),
        pytest.param(
            {
                "seq_lens": [5000, 10000],
                "top_k": 2048,
                "data_type": "small_differences",
            },
            id="data_float_precision",
        ),
        # ==================== CATEGORY: Alignment / Vectorization ====================
        pytest.param(
            {
                "seq_lens": [2055, 2056, 2057, 2063],
                "top_k": 2048,
                "data_type": "random",
            },
            id="align_vec_boundaries_low",
        ),
        pytest.param(
            {
                "seq_lens": [4095, 4096, 4097, 4102],
                "top_k": 2048,
                "data_type": "random",
            },
            id="align_4k_boundary",
        ),
        pytest.param(
            {
                "seq_lens": [8191, 8192, 8193, 8198],
                "top_k": 2048,
                "data_type": "random",
            },
            id="align_8k_boundary",
        ),
        pytest.param(
            {
                "seq_lens": [16383, 16384, 16385, 16390],
                "top_k": 2048,
                "data_type": "random",
            },
            id="align_16k_boundary",
        ),
    ],
)
@pytest.mark.parametrize("backend", WORKSPACE_TOPK_BACKENDS)
@torch.inference_mode()
def test_workspace_topk_correctness(test_config: dict, backend: str) -> None:
    """Comprehensive correctness tests covering:
    - Sequence length edge cases (trivial, boundary, varied)
    - Very small sequences (< 100 elements)
    - Mixed sequence lengths in same batch
    - Data distributions (sorted, ties, precision)
    - Memory alignment / vectorization boundaries
    """
    run_large_context_topk_test(
        batch_size=len(test_config["seq_lens"]),
        seq_lens=test_config["seq_lens"],
        top_k=test_config["top_k"],
        data_type=test_config.get("data_type", "random"),
        backend=backend,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "test_config",
    [
        # ==================== CATEGORY: Batch Size Scalability ====================
        pytest.param(
            {"batch_size": 1, "seq_len": 5000, "top_k": 2048},
            id="batch_1",
        ),
        pytest.param(
            {"batch_size": 4, "seq_len": 5000, "top_k": 2048},
            id="batch_4",
        ),
        pytest.param(
            {"batch_size": 32, "seq_len": 5000, "top_k": 2048},
            id="batch_32",
        ),
        pytest.param(
            {"batch_size": 256, "seq_len": 5000, "top_k": 2048},
            id="batch_256",
        ),
        # ==================== CATEGORY: Single-CTA vs Multi-CTA ====================
        pytest.param(
            {"batch_size": 2, "seq_len": 4096, "top_k": 2048},
            id="single_cta_4k",
        ),
        pytest.param(
            {"batch_size": 2, "seq_len": 8192, "top_k": 2048},
            id="single_cta_8k",
        ),
        pytest.param(
            {"batch_size": 2, "seq_len": 163840, "top_k": 2048},
            id="multi_cta_163840_dsv3_max",
        ),
        # ==================== CATEGORY: Extreme Cases ====================
        pytest.param(
            {"batch_size": 512, "seq_len": 5000, "top_k": 2048},
            id="extreme_large_batch",
        ),
        pytest.param(
            {"batch_size": 2, "seq_len": 163840, "top_k": 2048},
            id="extreme_dsv3_max_context",
        ),
    ],
)
@pytest.mark.parametrize("backend", WORKSPACE_TOPK_BACKENDS)
@torch.inference_mode()
def test_workspace_topk_algorithm_paths(test_config: dict, backend: str) -> None:
    """Test different algorithm execution paths (capped at 163840 for DeepSeek V3.2):
    - Batch size scalability (1, 4, 32, 256)
    - Single-CTA vs Multi-CTA execution
    - Extreme configurations (large batch, max context length)
    """
    run_large_context_topk_test(
        batch_size=test_config["batch_size"],
        seq_lens=[test_config["seq_len"]] * test_config["batch_size"],
        top_k=test_config["top_k"],
        backend=backend,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("backend", WORKSPACE_TOPK_BACKENDS)
@torch.inference_mode()
def test_workspace_topk_stress(backend: str) -> None:
    """Stress test with random configurations to catch edge cases.
    Capped at 163840 (DeepSeek V3.2 max context) for realistic testing.
    """
    torch.set_default_device("cuda:0")
    top_k = 2048

    for seed in range(3):
        set_random_seed(seed)

        # Random batch size (limited for speed)
        batch_size = torch.randint(1, 32, (1,)).item()

        # Random sequence lengths capped at DeepSeek V3.2 max context
        seq_lens_tensor = torch.randint(100, 163840, (batch_size,))
        if backend == "cooperative_topk":
            seq_lens = ((seq_lens_tensor + 3) & ~3).tolist()
        else:
            seq_lens = seq_lens_tensor.tolist()

        run_large_context_topk_test(
            batch_size=batch_size,
            seq_lens=seq_lens,
            top_k=top_k,
            seed=seed,
            backend=backend,
        )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("backend", TOPK_BACKENDS)
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
@torch.inference_mode()
def test_deepseek_topk_backends_no_error_and_reference(
    backend: str,
    top_k: int,
) -> None:
    """Exercise every production top-k backend on the same inputs."""
    run_large_context_topk_test(
        batch_size=4,
        seq_lens=[2049, 4097, 8191, 12000],
        top_k=top_k,
        data_type="random",
        seed=123,
        backend=backend,
    )


@pytest.mark.skipif(
    not _has_cooperative_topk(),
    reason="cooperative_topk requires SM90+, not SM110 or SM12x",
)
@pytest.mark.parametrize("top_k", [512, 2048])
# 1-4 rows take the 16-CTA cluster on SM100 (8-CTA below), then 8, 4 and 2.
@pytest.mark.parametrize("num_rows", [1, 4, 8, 33, 64])
@pytest.mark.parametrize("stride", [65536, 1048576])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_cooperative_topk_rows_shorter_than_stride(
    top_k: int, num_rows: int, stride: int, dtype: torch.dtype
) -> None:
    """Each row picks its single-pass or streaming path from its own length,
    so one launch over a wide logits buffer mixes both. BF16 logits are read
    as-is."""
    torch.set_default_device("cuda:0")
    set_random_seed(0)
    # Trivial (<= top_k), register (<= 16384) and cluster paths, the longest
    # rows streaming through two passes on small clusters.
    row_lengths = [min(stride, 300000), 40000, 16384, 5000, 300]
    lengths = [row_lengths[i % len(row_lengths)] for i in range(num_rows)]
    logits = torch.randn(num_rows, stride).to(dtype)
    workspace = torch.empty(RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8)
    out = torch.empty(num_rows, top_k, dtype=torch.int32)
    torch.ops._C.cooperative_topk(
        logits, torch.tensor(lengths, dtype=torch.int32), out, workspace, top_k, stride
    )
    for row, length in enumerate(lengths):
        k = min(top_k, length)
        idx = out[row]
        assert torch.all(idx[k:] == -1)
        # BF16 logits carry exact ties, among which any index may win, so
        # compare the selected values.
        assert idx[:k].unique().numel() == k
        torch.testing.assert_close(
            logits[row, idx[:k].long()].sort().values,
            logits[row, :length].topk(k).values.sort().values,
            atol=0,
            rtol=0,
        )


@pytest.mark.skipif(
    not _can_launch_cooperative_topk(),
    reason="cooperative_topk requires SM90+, not SM110",
)
@torch.inference_mode()
def test_cooperative_topk_512_tie_workspace_is_per_row() -> None:
    """Regression test for TopK=512 tie workspace row overlap."""
    torch.set_default_device("cuda:0")

    top_k = 512
    num_rows = 2
    stride = 65536
    lengths = torch.tensor([40960, 65536], dtype=torch.int32, device="cuda")
    logits = torch.full(
        (num_rows, stride), float("-inf"), dtype=torch.float32, device="cuda"
    )

    # Row 0 must never select these low indices: many better row-0 ties exist.
    logits[0, :2048] = -10.0
    logits[0, 2048 : lengths[0]] = 1.0
    # Row 1 has higher exact tie scores. With the old row * TopK tie_ws stride,
    # these row-1 ties could overwrite row 0's TopK=512 refinement workspace.
    logits[1, : lengths[1]] = 2.0

    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")
    workspace = torch.empty(RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device="cuda")
    torch.ops._C.cooperative_topk(logits, lengths, indices, workspace, top_k, stride)
    torch.accelerator.synchronize()

    row0 = indices[0].cpu()
    assert torch.all(row0 >= 2048), (
        "cooperative_topk TopK=512 selected row-0 low-score indices, likely "
        "from overlapping tie_ws rows"
    )


def _assert_cooperative_topk_exact(
    logits: torch.Tensor, indices: torch.Tensor, seq_len: int, top_k: int
) -> None:
    assert torch.all((indices >= 0) & (indices < seq_len))
    sorted_indices = indices.sort(dim=1).values
    assert torch.all(sorted_indices[:, 1:] != sorted_indices[:, :-1])
    actual = logits.gather(1, indices.long()).sort(dim=1).values
    expected = logits[:, :seq_len].topk(top_k, dim=1).values.sort(dim=1).values
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not _can_launch_cooperative_topk(),
    reason="cooperative_topk requires SM90+, not SM110",
)
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
@pytest.mark.parametrize("seq_len", [8192, 32768, 131072, 262144, 524288])
@torch.inference_mode()
def test_cooperative_topk_candidate_overflow(seq_len: int, top_k: int) -> None:
    row = 1.0 + torch.arange(seq_len, dtype=torch.float32) * (0.01 / seq_len)
    logits = row.unsqueeze(0).cuda()
    lengths = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
    indices = torch.empty((1, top_k), dtype=torch.int32, device="cuda")

    _run_topk_backend("cooperative_topk", logits, lengths, indices, top_k, seq_len)
    torch.accelerator.synchronize()
    _assert_cooperative_topk_exact(logits, indices, seq_len, top_k)


@pytest.mark.skipif(
    not _can_launch_cooperative_topk(),
    reason="cooperative_topk requires SM90+, not SM110",
)
@pytest.mark.parametrize("num_rows", [33, 34, 64])
@pytest.mark.parametrize("seq_len", [65535, 65536, 65537])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_cooperative_topk_overflow_cluster_boundary(
    num_rows: int, seq_len: int, dtype: torch.dtype
) -> None:
    top_k = 2048
    # Rows are 16-byte aligned: 4 FP32 or 8 BF16 scores.
    stride = (seq_len + 7) & ~7 if dtype == torch.bfloat16 else (seq_len + 3) & ~3
    row = 1.0 + torch.arange(seq_len, dtype=torch.float32) * (0.01 / seq_len)
    logits = torch.full((num_rows, stride), float("inf"), device="cuda", dtype=dtype)
    logits[:, :seq_len] = row.cuda()
    lengths = torch.full((num_rows,), seq_len, dtype=torch.int32, device="cuda")
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    _run_topk_backend("cooperative_topk", logits, lengths, indices, top_k, seq_len)
    torch.accelerator.synchronize()
    _assert_cooperative_topk_exact(logits, indices, seq_len, top_k)


@pytest.mark.skipif(
    not _can_launch_cooperative_topk(),
    reason="cooperative_topk requires SM90+, not SM110",
)
@pytest.mark.parametrize("num_rows", [1, 64])
@pytest.mark.parametrize("top_k", [512, 2048])
# 8192 takes the register path, 32768 the cluster path.
@pytest.mark.parametrize("seq_len", [8192, 32768])
# The same BF16-grid values, widened to FP32 or read as BF16.
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_cooperative_topk_16bit_grid_overflow(
    num_rows: int, top_k: int, seq_len: int, dtype: torch.dtype
) -> None:
    row = 1.0 + torch.arange(seq_len, dtype=torch.float32) * (0.01 / seq_len)
    logits = row.to(torch.bfloat16).to(dtype).cuda().repeat(num_rows, 1)
    lengths = torch.full((num_rows,), seq_len, dtype=torch.int32, device="cuda")
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    _run_topk_backend("cooperative_topk", logits, lengths, indices, top_k, seq_len)
    torch.accelerator.synchronize()
    _assert_cooperative_topk_exact(logits, indices, seq_len, top_k)


def _negative_halfway_threshold() -> tuple[float, torch.Tensor]:
    # Top FP32 key of the coarse bin holding -1.0: an FP16 halfway point that
    # rounds into the bin while the next keys round into the bin above.
    def coarse_bin(x: torch.Tensor) -> torch.Tensor:
        bits = x.half().view(torch.int16).to(torch.int32) & 0xFFFF
        key = torch.where(bits >= 0x8000, ~bits & 0xFFFF, bits | 0x8000)
        return key >> 6

    one = torch.tensor([-1.0])
    base = int(one.view(torch.int32))
    bits = base - torch.arange(0, 1 << 14, dtype=torch.int32)
    values = bits.view(torch.float32)
    in_bin = coarse_bin(values) == coarse_bin(one)
    top = int(in_bin.nonzero().max())
    near = values[top + 1 : top + 2048]
    assert bool((coarse_bin(near) == coarse_bin(one) + 1).all())
    return float(values[top]), near


@pytest.mark.skipif(
    not _can_launch_cooperative_topk(),
    reason="cooperative_topk requires SM90+, not SM110",
)
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
@pytest.mark.parametrize(
    "num_rows,seq_len",
    [(1, 262144), (6, 131072), (33, 65536), (34, 131072), (64, 65536)],
)
@torch.inference_mode()
def test_cooperative_topk_overflow_negative_halfway(
    num_rows: int, seq_len: int, top_k: int
) -> None:
    halfway, near = _negative_halfway_threshold()
    generator = torch.Generator().manual_seed(seq_len + top_k)
    num_near, num_needed, num_halfway = 50, 10, 3000
    num_top = top_k - num_needed - num_near
    rows = []
    for _ in range(num_rows):
        row = torch.full((seq_len,), -100.0)
        row[:num_top] = 5.0 + torch.rand(num_top, generator=generator)
        pick = torch.randperm(near.numel(), generator=generator)[:num_near]
        row[num_top : num_top + num_near] = near[pick]
        row[num_top + num_near : num_top + num_near + num_halfway] = halfway
        rows.append(row[torch.randperm(seq_len, generator=generator)])
    logits = torch.stack(rows).cuda()
    lengths = torch.full((num_rows,), seq_len, dtype=torch.int32, device="cuda")
    indices = torch.full((num_rows, top_k), -1, dtype=torch.int32, device="cuda")

    _run_topk_backend("cooperative_topk", logits, lengths, indices, top_k, seq_len)
    torch.accelerator.synchronize()
    _assert_cooperative_topk_exact(logits, indices, seq_len, top_k)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("backend", WORKSPACE_TOPK_BACKENDS)
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
@pytest.mark.parametrize("num_ties,num_needed", [(20, 12), (40, 20), (100, 52)])
@torch.inference_mode()
def test_cooperative_topk_negative_inf_ties(
    num_ties: int, num_needed: int, top_k: int, backend: str
) -> None:
    num_rows = 4
    seq_len = top_k + num_ties - num_needed
    generator = torch.Generator().manual_seed(num_ties + top_k)
    logits = torch.full((num_rows, seq_len), float("-inf"))
    for row in range(num_rows):
        finite = torch.randperm(seq_len, generator=generator)[: top_k - num_needed]
        logits[row, finite] = torch.randn(top_k - num_needed, generator=generator)
    logits = logits.cuda()
    lengths = torch.full((num_rows,), seq_len, dtype=torch.int32, device="cuda")
    indices = torch.full((num_rows, top_k), -1, dtype=torch.int32, device="cuda")

    _run_topk_backend(backend, logits, lengths, indices, top_k, seq_len)
    torch.accelerator.synchronize()
    _assert_cooperative_topk_exact(logits, indices, seq_len, top_k)


@pytest.mark.skipif(
    not _can_launch_cooperative_topk(),
    reason="cooperative_topk requires SM90+, not SM110",
)
@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize("num_rows,seq_len", [(33, 262144), (34, 131072), (64, 262144)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_cooperative_topk_streaming_overflow(
    num_rows: int, seq_len: int, top_k: int, dtype: torch.dtype
) -> None:
    # Per-CTA partitions exceed the resident stages, so recovery rescans
    # global memory (kFused=false).
    generator = torch.Generator().manual_seed(seq_len + top_k)
    scores = 1.0 + torch.rand((num_rows, seq_len), generator=generator) * 0.01
    logits = scores.to(dtype).cuda()
    lengths = torch.full((num_rows,), seq_len, dtype=torch.int32, device="cuda")
    indices = torch.full((num_rows, top_k), -1, dtype=torch.int32, device="cuda")

    _run_topk_backend("cooperative_topk", logits, lengths, indices, top_k, seq_len)
    torch.accelerator.synchronize()
    _assert_cooperative_topk_exact(logits, indices, seq_len, top_k)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
@pytest.mark.parametrize("backend", WORKSPACE_TOPK_BACKENDS)
@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize("num_rows", [1, 16, 64])
@torch.inference_mode()
def test_cooperative_topk_overflow_staging_fallback(
    num_rows: int, top_k: int, backend: str
) -> None:
    # The final radix window holds more candidates per CTA than the staging
    # buffer, so recovery falls back to a full candidate rescan.
    seq_len = 262144
    num_needed, num_window = 10, 100000
    generator = torch.Generator().manual_seed(num_rows + top_k)
    window = 1.0 + torch.randint(0, 8, (num_window,), generator=generator) * 2.0**-23
    rows = []
    for _ in range(num_rows):
        row = torch.full((seq_len,), -100.0)
        row[: top_k - num_needed] = 5.0 + torch.rand(
            top_k - num_needed, generator=generator
        )
        row[top_k - num_needed : top_k - num_needed + num_window] = window
        rows.append(row[torch.randperm(seq_len, generator=generator)])
    logits = torch.stack(rows).cuda()
    lengths = torch.full((num_rows,), seq_len, dtype=torch.int32, device="cuda")
    indices = torch.full((num_rows, top_k), -1, dtype=torch.int32, device="cuda")

    _run_topk_backend(backend, logits, lengths, indices, top_k, seq_len)
    torch.accelerator.synchronize()
    _assert_cooperative_topk_exact(logits, indices, seq_len, top_k)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
@pytest.mark.parametrize("backend", WORKSPACE_TOPK_BACKENDS)
@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize("num_rows", [1, 64])
@pytest.mark.parametrize(
    "kind", ["zero_subnormal", "zero", "neg_zero", "neg_inf", "pos_inf"]
)
@torch.inference_mode()
def test_cooperative_topk_overflow_special_bins(
    kind: str, num_rows: int, top_k: int, backend: str
) -> None:
    # Zero/subnormal and infinite coarse bins take the full FP32 radix rescan;
    # single-key bins (all 0.0, -0.0 or +-inf) skip its refinement rounds.
    seq_len = 131072
    num_needed = 10
    generator = torch.Generator().manual_seed(num_rows + top_k)
    rows = []
    for _ in range(num_rows):
        if kind == "zero_subnormal":
            row = torch.full((seq_len,), -100.0)
            row[: top_k - num_needed] = 5.0 + torch.rand(
                top_k - num_needed, generator=generator
            )
            tiny = torch.arange(1, 1501, dtype=torch.float32) * 1e-42
            special = torch.cat(
                [torch.zeros(1500), torch.full((1000,), -0.0), tiny, -tiny]
            )
            row[top_k - num_needed : top_k - num_needed + special.numel()] = special
        elif kind in ("zero", "neg_zero"):
            row = torch.full((seq_len,), 0.0 if kind == "zero" else -0.0)
            row[: top_k - num_needed] = 5.0 + torch.rand(
                top_k - num_needed, generator=generator
            )
        elif kind == "neg_inf":
            row = torch.full((seq_len,), float("-inf"))
            row[: top_k - num_needed] = torch.randn(
                top_k - num_needed, generator=generator
            )
        else:
            row = torch.randn(seq_len, generator=generator)
            row[:3000] = float("inf")
        rows.append(row[torch.randperm(seq_len, generator=generator)])
    logits = torch.stack(rows).cuda()
    lengths = torch.full((num_rows,), seq_len, dtype=torch.int32, device="cuda")
    indices = torch.full((num_rows, top_k), -1, dtype=torch.int32, device="cuda")

    _run_topk_backend(backend, logits, lengths, indices, top_k, seq_len)
    torch.accelerator.synchronize()
    _assert_cooperative_topk_exact(logits, indices, seq_len, top_k)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
@pytest.mark.parametrize("backend", WORKSPACE_TOPK_BACKENDS)
@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize("num_rows", [33, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_cooperative_topk_overflow_mixed_lengths(
    num_rows: int, top_k: int, backend: str, dtype: torch.dtype
) -> None:
    # One launch mixes short, cluster, overflowing and non-overflowing rows;
    # scores past each row's length must never be selected.
    width = 262144
    choices = [top_k + 100, 16384, 16385, 65536, 200000, width]
    generator = torch.Generator().manual_seed(num_rows + top_k)
    row_lengths = [choices[i % len(choices)] for i in range(num_rows)]
    logits = torch.full((num_rows, width), float("inf"))
    for row, length in enumerate(row_lengths):
        if row % 2:
            logits[row, :length] = 1.0 + torch.rand(length, generator=generator) * 0.01
        else:
            logits[row, :length] = torch.randn(length, generator=generator)
    logits = logits.to(dtype).cuda()
    lengths = torch.tensor(row_lengths, dtype=torch.int32, device="cuda")
    indices = torch.full((num_rows, top_k), -1, dtype=torch.int32, device="cuda")

    _run_topk_backend(backend, logits, lengths, indices, top_k, width)
    torch.accelerator.synchronize()
    for row, length in enumerate(row_lengths):
        _assert_cooperative_topk_exact(
            logits[row : row + 1], indices[row : row + 1], length, top_k
        )


@pytest.mark.skipif(
    not _has_cooperative_topk(), reason="This test requires cooperative_topk"
)
@pytest.mark.parametrize("num_rows", [1, 33, 64])
@pytest.mark.parametrize("seq_len", [65536, 262144, 1048576])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_cooperative_topk_overflow_nan(
    num_rows: int, seq_len: int, dtype: torch.dtype
) -> None:
    # More NaNs than top_k overflow the top coarse bin. The exact keys must
    # order NaN above +inf as the coarse bins do (and as torch.topk does).
    top_k = 512
    gen = torch.Generator(device="cuda").manual_seed(0)
    logits = torch.randn((num_rows, seq_len), generator=gen, device="cuda").to(dtype)
    nan_pos = torch.rand((num_rows, seq_len), generator=gen, device="cuda")
    logits.scatter_(1, nan_pos.topk(4 * top_k, dim=1).indices, float("nan"))
    lengths = torch.full((num_rows,), seq_len, dtype=torch.int32, device="cuda")
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    _run_topk_backend("cooperative_topk", logits, lengths, indices, top_k, seq_len)
    torch.accelerator.synchronize()
    assert torch.all((indices >= 0) & (indices < seq_len))
    sorted_indices = indices.sort(dim=1).values
    assert torch.all(sorted_indices[:, 1:] != sorted_indices[:, :-1])
    assert torch.isnan(logits.gather(1, indices.long())).all()


NAN_ORDERING_CASES = [
    # (backend, num_rows, dtype): persistent_topk runs its radix kernel at <= 32 rows,
    # FilteredTopK at 33-64 rows, and sampled_topk above 64 rows once
    # max_seq_len reaches its length gate (FilteredTopK fallback below it).
    pytest.param(
        "cooperative_topk",
        1,
        torch.float32,
        marks=pytest.mark.skipif(not _has_cooperative_topk(), reason="needs SM90+"),
    ),
    pytest.param(
        "cooperative_topk",
        33,
        torch.float32,
        marks=pytest.mark.skipif(not _has_cooperative_topk(), reason="needs SM90+"),
    ),
    pytest.param(
        "cooperative_topk",
        64,
        torch.float32,
        marks=pytest.mark.skipif(not _has_cooperative_topk(), reason="needs SM90+"),
    ),
    ("persistent_topk", 16, torch.float32),
    ("persistent_topk", 48, torch.float32),
    ("persistent_topk", 128, torch.float32),
    pytest.param("persistent_topk", 16, torch.bfloat16, marks=requires_bf16_topk_smem),
    pytest.param("persistent_topk", 48, torch.bfloat16, marks=requires_bf16_topk_smem),
    pytest.param("persistent_topk", 128, torch.bfloat16, marks=requires_bf16_topk_smem),
]


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("backend,num_rows,dtype", NAN_ORDERING_CASES)
@pytest.mark.parametrize("seq_len", [65536, 262144])
@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize(
    "nan_sign",
    [
        1,
        pytest.param(
            -1,
            marks=pytest.mark.skipif(
                current_platform.is_rocm(), reason="ROCm keys a sign-set NaN below -inf"
            ),
        ),
    ],
)
@torch.inference_mode()
def test_topk_nan_ordering_matches_torch(
    backend: str,
    num_rows: int,
    seq_len: int,
    top_k: int,
    dtype: torch.dtype,
    nan_sign: int,
) -> None:
    # Fewer NaNs than top_k, mixed with +inf and the largest finite values:
    # every kernel's ordered key must rank NaN above +inf, as torch.topk does.
    gen = torch.Generator(device="cuda").manual_seed(0)
    logits = torch.randn((num_rows, seq_len), generator=gen, device="cuda")
    pos = torch.rand((num_rows, seq_len), generator=gen, device="cuda")
    pos = pos.topk(top_k // 4 + 3 * (top_k // 8), dim=1).indices
    n_nan, n_big = top_k // 4, top_k // 8
    fmax = torch.finfo(dtype).max
    logits.scatter_(1, pos[:, :n_nan], float("nan"))
    logits.scatter_(1, pos[:, n_nan : n_nan + n_big], float("inf"))
    logits.scatter_(1, pos[:, n_nan + n_big : n_nan + 2 * n_big], fmax)
    logits.scatter_(1, pos[:, n_nan + 2 * n_big :], 1e30)
    logits = logits.to(dtype)
    if nan_sign < 0:
        # The bf16 cast drops a NaN's sign: set the bits after it.
        bits = logits.view(torch.int16 if dtype == torch.bfloat16 else torch.int32)
        bits.scatter_(1, pos[:, :n_nan], -1)
    lengths = torch.full((num_rows,), seq_len, dtype=torch.int32, device="cuda")
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")

    _run_topk_backend(backend, logits, lengths, indices, top_k, seq_len)
    torch.accelerator.synchronize()
    assert torch.all((indices >= 0) & (indices < seq_len))
    sorted_indices = indices.sort(dim=1).values
    assert torch.all(sorted_indices[:, 1:] != sorted_indices[:, :-1])
    actual = logits.gather(1, indices.long()).sort(dim=1).values
    expected = logits.topk(top_k, dim=1).values.sort(dim=1).values
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
@pytest.mark.parametrize(
    "rows,width,host_bound",
    [
        (1, 8192, 8192),
        (8, 32768, 32768),
        (8, 65536, 65536),
        (32, 131072, 131072),
        (33, 1025, 1025),
        (33, 65536, 65536),
        (128, 8192, 1048576),
        (128, 262144, 1048576),
    ],
)
@torch.inference_mode()
def test_persistent_topk_bf16_immediate_cast(
    rows: int, width: int, host_bound: int, top_k: int
) -> None:
    """Read BF16 exactly, including short tails and updated graph inputs."""
    stride = (width + 3) // 4 * 4
    logits = torch.empty_strided(
        (rows, width), (stride, 1), dtype=torch.bfloat16, device="cuda"
    )
    gen = torch.Generator(device="cuda").manual_seed(0)
    logits.copy_(torch.randn(rows, width, generator=gen, device="cuda"))
    lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    indices = torch.full((rows, top_k), -2, dtype=torch.int32, device="cuda")
    reference = torch.empty_like(indices)
    workspace = torch.empty(RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device="cuda")

    def run() -> None:
        torch.ops._C.persistent_topk(
            logits, lengths, indices, workspace, top_k, host_bound
        )

    run()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for changed in (False, True):
        if changed:
            logits.fill_(1)
            bounds = [width, min(top_k + 1, width), top_k - 1, 0, width - 1]
            lengths.copy_(
                torch.tensor(
                    [min(bounds[i % len(bounds)], width) for i in range(rows)],
                    dtype=torch.int32,
                    device="cuda",
                )
            )
        indices.fill_(-2)
        graph.replay()
        fp32 = logits.float()
        assert torch.equal(fp32.view(torch.int32), logits.view(torch.int16).int() << 16)
        _run_topk_backend(
            "persistent_topk", fp32, lengths, reference, top_k, host_bound
        )
        _assert_exact_topk(fp32, indices, lengths)
        _assert_exact_topk(fp32, reference, lengths)
        score_bags = []
        for selected in (indices, reference):
            values = fp32.gather(1, selected.clamp_min(0).long())
            values.masked_fill_(selected < 0, float("-inf"))
            score_bags.append(values.sort(1).values.view(torch.int32))
        assert torch.equal(*score_bags)


def _make_candidate_overflow_row(
    seq_len: int,
    top_k: int,
    score_kind: str,
    candidate_count: int | None,
) -> torch.Tensor:
    if score_kind == "fp32_narrow":
        return 1.0 + torch.arange(seq_len, dtype=torch.float32) * (0.01 / seq_len)
    if score_kind == "negative_fp32_narrow":
        return -1.01 + torch.arange(seq_len, dtype=torch.float32) * (0.01 / seq_len)
    if score_kind == "16bit_grid":
        return (
            (1.0 + torch.arange(seq_len, dtype=torch.float32) * (0.01 / seq_len))
            .to(torch.bfloat16)
            .float()
        )
    if score_kind == "all_equal":
        return torch.ones(seq_len, dtype=torch.float32)
    if score_kind == "positive_inf":
        return torch.full((seq_len,), float("inf"), dtype=torch.float32)

    row = torch.full((seq_len,), -2.0, dtype=torch.float32)
    if score_kind == "mixed_threshold":
        num_above = top_k // 4
        row[:num_above] = 2.0 + torch.arange(num_above, dtype=torch.float32) * (
            0.01 / num_above
        )
        start = num_above
    elif score_kind == "capacity_boundary":
        start = 0
    else:
        raise ValueError(f"Unknown overflow score kind: {score_kind}")

    assert candidate_count is not None
    values = 1.0 + torch.arange(candidate_count, dtype=torch.float32) * (
        0.01 / candidate_count
    )
    row[start : start + candidate_count] = values
    return row


def _assert_topk_values_match_reference(
    logits: torch.Tensor, indices: torch.Tensor, seq_len: int, top_k: int
) -> None:
    assert torch.all((indices >= 0) & (indices < seq_len))
    sorted_indices = indices.sort(dim=1).values
    assert torch.all(sorted_indices[:, 1:] != sorted_indices[:, :-1])
    actual = logits.gather(1, indices.to(torch.int64)).sort(dim=1).values
    expected = logits[:, :seq_len].topk(top_k, dim=1).values.sort(dim=1).values
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
@pytest.mark.parametrize(
    ("seq_len", "stride", "score_kind", "candidate_count"),
    [
        pytest.param(8 * 1024, None, "fp32_narrow", None, id="fp32-8k"),
        pytest.param(32 * 1024, None, "fp32_narrow", None, id="fp32-32k"),
        pytest.param(128 * 1024, None, "fp32_narrow", None, id="fp32-128k"),
        pytest.param(256 * 1024, None, "fp32_narrow", None, id="fp32-256k"),
        pytest.param(512 * 1024, None, "fp32_narrow", None, id="fp32-512k"),
        pytest.param(
            32769,
            64 * 1024,
            "fp32_narrow",
            None,
            id="padded-invalid-tail",
        ),
        pytest.param(32 * 1024, None, "16bit_grid", None, id="16bit-grid"),
        pytest.param(128 * 1024, None, "16bit_grid", None, id="16bit-grid-128k"),
        pytest.param(
            32 * 1024,
            128 * 1024,
            "fp32_narrow",
            None,
            id="short-row-long-batch",
        ),
        pytest.param(
            32 * 1024,
            None,
            "negative_fp32_narrow",
            None,
            id="negative-fp32",
        ),
        pytest.param(
            32 * 1024,
            None,
            "mixed_threshold",
            4096,
            id="candidates-above-threshold",
        ),
        pytest.param(8 * 1024, None, "all_equal", None, id="all-equal"),
        pytest.param(128 * 1024, None, "all_equal", None, id="all-equal-128k"),
        pytest.param(8 * 1024, None, "positive_inf", None, id="positive-inf"),
        pytest.param(
            8 * 1024,
            None,
            "capacity_boundary",
            0,
            id="candidate-capacity",
        ),
        pytest.param(
            8 * 1024,
            None,
            "capacity_boundary",
            1,
            id="candidate-capacity-plus-one",
        ),
    ],
)
@pytest.mark.parametrize(
    ("backend", "num_rows"),
    [
        pytest.param("persistent_topk", 1, id="persistent"),
        pytest.param("persistent_topk", 64, id="filtered"),
        # More than 64 rows with max_seq_len >= 64K dispatch to sampled_topk.
        pytest.param("persistent_topk", 128, id="sampled"),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, pytest.param(torch.bfloat16, marks=requires_bf16_topk_smem)],
)
@torch.inference_mode()
def test_workspace_topk_candidate_overflow(
    backend: str,
    num_rows: int,
    seq_len: int,
    stride: int | None,
    score_kind: str,
    candidate_count: int | None,
    top_k: int,
    dtype: torch.dtype,
) -> None:
    """TopK remains exact when one coarse bin exceeds candidate capacity."""
    torch.set_default_device("cuda:0")

    if score_kind == "capacity_boundary":
        assert candidate_count in (0, 1)
        capacity = max(top_k, 1024)
        candidate_count = capacity + candidate_count

    row = _make_candidate_overflow_row(seq_len, top_k, score_kind, candidate_count)
    if stride is not None:
        padded = torch.full((stride,), float("inf"), dtype=torch.float32)
        padded[:seq_len] = row
        row = padded
    logits = row.to(dtype).expand(num_rows, -1).contiguous()
    lengths = torch.full((num_rows,), seq_len, dtype=torch.int32)
    indices = torch.empty((num_rows, top_k), dtype=torch.int32)

    _run_topk_backend(
        backend,
        logits,
        lengths,
        indices,
        top_k,
        stride or seq_len,
    )
    torch.accelerator.synchronize()

    _assert_topk_values_match_reference(logits, indices, seq_len, top_k)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "test_config",
    [
        # Mixed batch: rows spanning all four paths (trivial, decode, medium, large)
        pytest.param(
            {
                "seq_lens": [2000, 6000, 30000, 80000],
                "data_type": "random",
            },
            id="mixed_all_paths",
        ),
        # All decode/medium rows (typical decode scenario)
        pytest.param(
            {
                "seq_lens": [2048, 4096, 8192, 16000],
                "data_type": "random",
            },
            id="all_decode_medium",
        ),
        # All large rows
        pytest.param(
            {
                "seq_lens": [70000, 100000, 163840],
                "data_type": "random",
            },
            id="all_large",
        ),
        # Boundary around LARGE_THRESHOLD (32K)
        pytest.param(
            {
                "seq_lens": [32767, 32768, 32769, 32772],
                "data_type": "random",
            },
            id="large_threshold_boundary",
        ),
        # Single row medium
        pytest.param(
            {
                "seq_lens": [5000],
                "data_type": "random",
            },
            id="single_row_medium",
        ),
        # Single row large
        pytest.param(
            {
                "seq_lens": [100000],
                "top_k": 2048,
                "data_type": "random",
            },
            id="single_row_large",
        ),
        # Trivial rows mixed with medium and large
        pytest.param(
            {
                "seq_lens": [100, 2048, 10000, 80000],
                "data_type": "random",
            },
            id="trivial_medium_large_mix",
        ),
    ],
)
@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize("backend", WORKSPACE_TOPK_BACKENDS)
@torch.inference_mode()
def test_workspace_topk(test_config: dict, top_k: int, backend: str) -> None:
    """Tests specific to workspace top-k backends:
    - Mixed medium/large rows in the same batch (dynamic per-row dispatch)
    - Boundary around LARGE_THRESHOLD (32K)
    - Trivial + medium + large rows in a single batch
    """
    run_large_context_topk_test(
        batch_size=len(test_config["seq_lens"]),
        seq_lens=test_config["seq_lens"],
        top_k=top_k,
        data_type=test_config.get("data_type", "random"),
        backend=backend,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@torch.inference_mode()
def test_persistent_topk_reused_group_after_short_row() -> None:
    """A short row must not advance a group's radix histogram ring."""
    torch.set_default_device("cuda:0")
    set_random_seed(0)

    top_k = 2048
    long_seq_len = 32769
    radix = 256
    fixed_smem = ((radix + radix + 5) * 4 + 15) & ~15
    props = torch.cuda.get_device_properties(0)
    max_smem = _max_smem_per_block()
    if max_smem <= props.shared_memory_per_multiprocessor // 2:
        pytest.skip("Cannot force one persistent_topk CTA per SM")

    max_chunk = ((max_smem - fixed_smem) // 4 // 4) * 4
    ctas_per_group = max(
        (props.multi_processor_count - 1 + 9) // 10,
        (long_seq_len + max_chunk - 1) // max_chunk,
    )
    if ctas_per_group >= props.multi_processor_count:
        pytest.skip("Not enough SMs to construct a reused CTA group")

    stride = ctas_per_group * max_chunk
    num_groups = max(1, (props.multi_processor_count - 1) // ctas_per_group)
    num_rows = 3 * num_groups
    lengths = torch.full((num_rows,), top_k, dtype=torch.int32, device="cuda")
    target_row = 2 * num_groups
    lengths[0] = long_seq_len
    lengths[num_groups] = long_seq_len - 1
    lengths[target_row] = long_seq_len

    logits = torch.randn(num_rows, stride, dtype=torch.float32, device="cuda")
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")
    _run_topk_backend("persistent_topk", logits, lengths, indices, top_k, stride)
    torch.accelerator.synchronize()

    expected = logits[target_row, :long_seq_len].topk(top_k).indices
    assert set(indices[target_row].cpu().tolist()) == set(expected.cpu().tolist())


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
@pytest.mark.parametrize("extra", [1, 2, 3, 4])
@pytest.mark.parametrize("num_finite", [0, 100])
@pytest.mark.parametrize("fill", [float("-inf"), -1e30])
@torch.inference_mode()
def test_persistent_topk_masked_row_tail(
    top_k: int, extra: int, num_finite: int, fill: float
) -> None:
    """Rows with fewer than k scores above the -inf bin put the 2048-bin
    threshold in the -inf bin. The float4 tail lanes past a row whose length
    is not a multiple of 4 must not be selected."""
    set_random_seed(0)
    num_rows = 4
    seq_len = top_k + extra
    stride = seq_len + 8
    # Finite padding past each row; it must never be read or selected.
    logits = torch.zeros(num_rows, stride, dtype=torch.float32, device="cuda")
    logits[:, :seq_len] = fill
    finite_cols = torch.stack(
        [torch.randperm(seq_len, device="cuda")[:num_finite] for _ in range(num_rows)]
    )
    if num_finite:
        logits.scatter_(
            1, finite_cols, torch.randn(num_rows, num_finite, device="cuda")
        )
    lengths = torch.full((num_rows,), seq_len, dtype=torch.int32, device="cuda")
    indices = torch.full((num_rows, top_k), -2, dtype=torch.int32, device="cuda")
    _run_topk_backend("persistent_topk", logits, lengths, indices, top_k, stride)
    torch.accelerator.synchronize()

    for row in range(num_rows):
        selected = indices[row].cpu().tolist()
        assert all(0 <= i < seq_len for i in selected), (
            f"row {row}: indices outside [0, {seq_len}): "
            f"{sorted(i for i in selected if not 0 <= i < seq_len)}"
        )
        assert len(set(selected)) == top_k
        assert set(finite_cols[row].cpu().tolist()) <= set(selected)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize("backend", WORKSPACE_TOPK_BACKENDS)
@torch.inference_mode()
def test_workspace_topk_padded_stride(top_k: int, backend: str) -> None:
    """Test workspace top-k backends with padded logits (large stride, small seq_len)
    to simulate the e2e CUDAGraph scenario where fp8_paged_mqa_logits
    returns [B, max_model_len] with max_model_len=163840.
    """
    set_random_seed(42)
    torch.set_default_device("cuda:0")

    batch_size = 4
    padded_stride = 163840  # DeepSeek-V3.2 max_model_len
    actual_seq_lens = [3000, 5000, 8000, 12000]

    # Create padded logits tensor (like fp8_paged_mqa_logits output)
    logits = torch.full(
        (batch_size, padded_stride),
        float("-inf"),
        dtype=torch.float32,
        device="cuda",
    )
    for i, sl in enumerate(actual_seq_lens):
        logits[i, :sl] = torch.randn(sl, dtype=torch.float32, device="cuda")

    lengths = torch.tensor(actual_seq_lens, dtype=torch.int32, device="cuda")
    indices = torch.empty((batch_size, top_k), dtype=torch.int32, device="cuda")
    _run_topk_backend(backend, logits, lengths, indices, top_k, max(actual_seq_lens))
    torch.accelerator.synchronize()

    # Validate against torch.topk
    for i in range(batch_size):
        sl = actual_seq_lens[i]
        k_i = min(top_k, sl)
        expected = logits[i, :sl].topk(k_i, dim=-1)[1].cpu()
        actual = indices[i, :k_i].cpu()

        expected_set = set(expected.tolist())
        actual_set = set(actual.tolist())

        if expected_set != actual_set:
            # Allow ties
            expected_vals = logits[i, expected].cpu().sort(descending=True)[0]
            actual_vals = logits[i, actual].cpu().sort(descending=True)[0]
            assert torch.allclose(expected_vals, actual_vals, rtol=1e-4, atol=1e-4), (
                f"Row {i}: {backend} with padded stride doesn't match. "
                f"seq_len={sl}, stride={padded_stride}"
            )


@requires_sm100
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1, 8, 64])
@pytest.mark.parametrize("vocab_size", [4096, 131072])
@pytest.mark.parametrize("top_k", [512, 2048])
@torch.inference_mode()
def test_deep_select_topk(
    dtype: torch.dtype,
    batch_size: int,
    vocab_size: int,
    top_k: int,
) -> None:
    """DeepSelect wrapper vs torch.topk with variable per-row ends."""
    from vllm.model_executor.layers import indexer_topk

    set_random_seed(0)
    torch.set_default_device("cuda:0")

    row_ends = torch.randint(
        1, vocab_size + 1, (batch_size,), dtype=torch.int32, device="cuda"
    )
    # Force one short row to exercise the -1 out-of-bounds fill.
    row_ends[0] = min(top_k - 1, vocab_size)
    logits = torch.randn(batch_size, vocab_size, dtype=dtype, device="cuda")
    # Values beyond each row's end must never be read by the kernel: fill
    # them with NaN (production tails are uninitialized; DeepSelect traps on
    # NaN with abort_when_nan_found=True, so a wrong read fails loudly).
    col_idx = torch.arange(vocab_size, device="cuda")
    logits[col_idx[None, :] >= row_ends[:, None]] = float("nan")

    indices = indexer_topk.deep_select_topk(logits, top_k, end=row_ends)
    torch.accelerator.synchronize()

    assert indices.shape == (batch_size, top_k)
    row_starts = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
    torch_indices = torch.empty((batch_size, top_k), dtype=torch.int32, device="cuda")
    for i in range(batch_size):
        row_end = int(row_ends[i])
        k_i = min(top_k, row_end)
        idx = logits[i, :row_end].topk(k_i, dim=-1)[1]
        torch_indices[i, :k_i] = idx
        assert torch.all(indices[i, k_i:] == -1), (
            f"Row {i}: expected -1 fill after {k_i} valid indices"
        )
        # All selected indices must lie inside [0, row_end).
        assert torch.all(indices[i, :k_i] < row_end)

    assert compare_top_k_results(
        logits, indices, torch_indices, row_starts, row_ends, top_k
    ), "DeepSelect topk results don't match torch.topk"


@requires_sm100
@torch.inference_mode()
def test_deep_select_topk_preallocated_output() -> None:
    """DeepSelect writes into a preallocated aligned buffer (no `end`)."""
    from vllm.model_executor.layers import indexer_topk

    set_random_seed(0)
    torch.set_default_device("cuda:0")

    batch_size = 8
    vocab_size = 131072
    top_k = 2048
    logits = torch.randn(batch_size, vocab_size, dtype=torch.float32, device="cuda")

    # Mimic vLLM's topk_indices_buffer: slice of a wider contiguous buffer,
    # whose stride(0) is 32B-aligned.
    buffer = torch.full((batch_size, 4096), -2, dtype=torch.int32, device="cuda")
    output_idx = buffer[:, :top_k]
    result = indexer_topk.deep_select_topk(logits, top_k, output_idx=output_idx)
    torch.accelerator.synchronize()

    assert result.data_ptr() == output_idx.data_ptr()
    assert torch.all(buffer[:, top_k:] == -2), "kernel wrote out of bounds"

    row_ends = torch.full((batch_size,), vocab_size, dtype=torch.int32, device="cuda")
    row_starts = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
    torch_indices = torch.empty((batch_size, top_k), dtype=torch.int32, device="cuda")
    for i in range(batch_size):
        torch_indices[i] = logits[i].topk(top_k, dim=-1)[1]

    assert compare_top_k_results(
        logits, output_idx, torch_indices, row_starts, row_ends, top_k
    ), "DeepSelect topk (preallocated output) results don't match torch.topk"


def _has_flashinfer_topk() -> bool:
    if not current_platform.is_cuda():
        return False
    # find_spec only: importing flashinfer initializes CUDA at import time.
    import importlib.util

    return importlib.util.find_spec("flashinfer") is not None


def _has_flashinfer_gvr2() -> bool:
    """FlashInfer with the gvr_2 top_k_varlen backend (SM100 family only).
    Probes the package tree so collection does not import flashinfer."""
    if not _has_flashinfer_topk() or not current_platform.is_device_capability_family(
        100
    ):
        return False
    import importlib.util
    import os

    spec = importlib.util.find_spec("flashinfer")
    assert spec is not None and spec.submodule_search_locations
    return any(
        os.path.exists(os.path.join(p, "topk_varlen", "kernels", "gvr2_topk_host.py"))
        for p in spec.submodule_search_locations
    )


requires_flashinfer_gvr2 = pytest.mark.skipif(
    not _has_flashinfer_gvr2(), reason="requires flashinfer gvr_2 top-k on SM100"
)


SPARSE_INDEXER_EXPLICIT_BACKENDS = [
    pytest.param(
        "per_row",
        marks=pytest.mark.skipif(
            not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
        ),
    ),
    "torch",
    pytest.param(
        "persistent",
        marks=pytest.mark.skipif(
            not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
        ),
    ),
    pytest.param(
        "cooperative",
        marks=pytest.mark.skipif(
            not _has_cooperative_topk(),
            reason="cooperative_topk requires SM90+, not SM110 or SM12x",
        ),
    ),
    pytest.param(
        "flashinfer",
        marks=pytest.mark.skipif(
            not _has_flashinfer_topk(), reason="requires flashinfer top-k"
        ),
    ),
    pytest.param("flashinfer_gvr2", marks=requires_flashinfer_gvr2),
    pytest.param("deep_select", marks=requires_sm100),
]


@pytest.mark.parametrize("next_n", [1, 4])
@pytest.mark.parametrize("backend", SPARSE_INDEXER_EXPLICIT_BACKENDS)
@torch.inference_mode()
def test_sparse_indexer_decode_topk_explicit_backends(
    backend: str, next_n: int, workspace_init
) -> None:
    """Every explicit sparse-indexer decode top-k backend must restrict each
    row to its seq_len (dirty data past the end must never be selected) and
    match torch.topk on the valid region."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk

    set_random_seed(0)
    torch.set_default_device("cuda:0")

    top_k = 2048
    batch_size = 4
    num_rows = batch_size * next_n

    # Per-row effective lens in the (B, next_n) "native spec decode" form.
    row_ends = torch.randint(4000, 16000, (num_rows,), dtype=torch.int32, device="cuda")
    seq_lens = row_ends.reshape(batch_size, next_n)
    max_seq_len = int(row_ends.max())
    # Pad the stride: multiple of 4 for cooperative_topk (TMA) and
    # 1024B-aligned (256 fp32) for DeepSelect.
    stride = (max_seq_len + 255) // 256 * 256

    row_starts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")

    logits = torch.randn(num_rows, stride, dtype=torch.float32, device="cuda")
    col_idx = torch.arange(stride, device="cuda")
    logits[col_idx[None, :] >= row_ends[:, None]] = 1e30  # dirty tail

    indices = torch.full((num_rows, top_k), -2, dtype=torch.int32, device="cuda")
    cfg = VllmConfig(kernel_config={"sparse_indexer_topk_backend": backend})
    with set_current_vllm_config(cfg):
        SparseIndexerTopk()(logits, seq_lens, next_n, indices, top_k, max_seq_len)
    torch.accelerator.synchronize()

    # k_i == top_k for every row here (row_ends >= 3997 > top_k).
    assert torch.all(indices >= 0)
    torch_indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")
    for i in range(num_rows):
        row_end = int(row_ends[i])
        torch_indices[i] = logits[i, :row_end].topk(top_k, dim=-1)[1]
        assert torch.all(indices[i] < row_end), (
            f"{backend}: row {i} selected indices past its seq_len"
        )

    assert compare_top_k_results(
        logits, indices, torch_indices, row_starts, row_ends, top_k
    ), f"{backend} results don't match torch.topk"


@pytest.mark.parametrize("seq_lens_rank", [1, 2])
@pytest.mark.parametrize("backend", SPARSE_INDEXER_EXPLICIT_BACKENDS)
@torch.inference_mode()
def test_sparse_indexer_decode_topk_short_seq_lens(
    backend: str, seq_lens_rank: int, workspace_init
) -> None:
    """seq_len < next_n: derived per-row ends must clamp at 0 (the reference
    kernels do max(0, ...)); negative ends are OOB for the ragged kernels."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk

    set_random_seed(0)
    next_n = 4
    top_k = 512
    vocab = 8192  # 1024B-aligned rows for DeepSelect
    # Per-request seq_lens, in both ranks it comes in: rows of a request share
    # its len and each kernel derives per-row ends (with clamping) itself.
    seq_lens = torch.tensor([2, 6], dtype=torch.int32, device="cuda")
    if seq_lens_rank == 2:
        seq_lens = seq_lens.reshape(-1, 1)
    num_rows = 2 * next_n
    logits = torch.randn(num_rows, vocab, dtype=torch.float32, device="cuda")
    indices = torch.full((num_rows, top_k), -2, dtype=torch.int32, device="cuda")

    cfg = VllmConfig(kernel_config={"sparse_indexer_topk_backend": backend})
    with set_current_vllm_config(cfg):
        SparseIndexerTopk()(logits, seq_lens, next_n, indices, top_k, vocab)
    torch.accelerator.synchronize()

    # Derived ends: [2,6] - next_n + 1 + arange(next_n) -> [-1,0,1,2] and
    # [3,4,5,6], clamped to [0,0,1,2] and [3,4,5,6].
    for row, end in enumerate([0, 0, 1, 2, 3, 4, 5, 6]):
        k_i = min(top_k, end)
        assert torch.all(indices[row, k_i:] == -1), f"{backend}: row {row}"
        if k_i:
            ref = logits[row, :end].topk(k_i).indices.sort().values
            got = indices[row, :k_i].sort().values
            assert torch.equal(got, ref), f"{backend}: row {row}"


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
@torch.inference_mode()
def test_persistent_topk_on_rocm_paged_mqa_logits(workspace_init) -> None:
    """rocm_fp8_paged_mqa_logits returns its logits in the shared workspace,
    where persistent_topk's multi-CTA launch also clears its row states."""
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_fp8_paged_mqa_logits,
    )

    set_random_seed(0)
    torch.set_default_device("cuda:0")
    fp8 = current_platform.fp8_dtype()
    batch_size, num_heads, head_dim, block_size, top_k = 4, 32, 128, 64, 2048
    seq_len = 81920
    num_pages = seq_len // block_size
    values = torch.randn(batch_size * num_pages, block_size * head_dim).to(fp8)
    scales = torch.rand(batch_size * num_pages, block_size) + 0.5
    kv_cache = torch.cat([values.view(torch.uint8), scales.view(torch.uint8)], 1)
    kv_cache = kv_cache.view(-1, block_size, 1, head_dim + 4)
    q = torch.randn(batch_size, 1, num_heads, head_dim).to(fp8)
    weights = torch.randn(batch_size, num_heads)
    seq_lens = torch.full((batch_size, 1), seq_len, dtype=torch.int32)
    block_tables = torch.arange(batch_size * num_pages, dtype=torch.int32).view(
        batch_size, num_pages
    )

    logits = rocm_fp8_paged_mqa_logits(
        q, kv_cache, weights, seq_lens, block_tables, None, seq_len, compress_ratio=4
    )
    expected = logits.clone()
    indices = torch.empty((batch_size, top_k), dtype=torch.int32)
    SparseIndexerTopk("persistent")(logits, seq_lens, 1, indices, top_k, seq_len)
    torch.accelerator.synchronize()

    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    _assert_topk_values_match_reference(expected, indices, seq_len, top_k)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
@torch.inference_mode()
def test_sparse_indexer_topk_backend_resolution() -> None:
    """Auto heuristic chain and fail-fast validation of explicit backends."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk

    # 1024B-aligned stride: 131072 * 4 bytes.
    logits = torch.randn(64, 131072, dtype=torch.float32, device="cuda")
    # 4-divisible (cooperative TMA ok) but not 1024B-aligned (DeepSelect no):
    # 131076 * 4 = 524304 bytes.
    unaligned_logits = torch.randn(128, 131076, dtype=torch.float32, device="cuda")[
        :, :131072
    ]

    def resolve(
        backend: str,
        t: torch.Tensor | None = None,
        k: int = 2048,
        num_rows: int = 64,
    ) -> str:
        cfg = VllmConfig(kernel_config={"sparse_indexer_topk_backend": backend})
        with set_current_vllm_config(cfg):
            return SparseIndexerTopk().resolve_backend(
                logits if t is None else t, k, num_rows
            )

    is_sm100 = current_platform.is_device_capability_family(100)
    has_coop = _has_cooperative_topk()
    has_fi = _has_flashinfer_topk()
    has_gvr2 = _has_flashinfer_gvr2()

    if has_gvr2:
        assert resolve("flashinfer_gvr2", num_rows=1) == "flashinfer_gvr2"
        with pytest.raises(RuntimeError, match="topk_tokens must be in"):
            resolve("flashinfer_gvr2", k=3000)
        with pytest.raises(RuntimeError, match="fp32"):
            resolve("flashinfer_gvr2", logits.to(torch.bfloat16))
        # Row pitch not a multiple of 4 (float4 loads).
        odd_pitch = torch.randn(64, 131074, dtype=torch.float32, device="cuda")[
            :, :131072
        ]
        with pytest.raises(RuntimeError, match="multiple of 4"):
            resolve("flashinfer_gvr2", odd_pitch)
        # A strided view whose last row ends at its width cannot be read as
        # [rows, stride]; as_fp32_logits output always can.
        from vllm.model_executor.layers.sparse_attn_indexer import as_fp32_logits

        def short_tail(dtype):
            return torch.empty_strided(
                (64, 131072), (131328, 1), dtype=dtype, device="cuda"
            )

        with pytest.raises(RuntimeError, match="full stride"):
            resolve("flashinfer_gvr2", short_tail(torch.float32))
        upcast = as_fp32_logits(
            short_tail(torch.bfloat16),
            torch.full((64,), 131072, dtype=torch.int32, device="cuda"),
        )
        assert upcast.stride(0) == 131328
        assert resolve("flashinfer_gvr2", upcast) == "flashinfer_gvr2"
    else:
        with pytest.raises(RuntimeError, match="gvr_2|SM100|CUDA"):
            resolve("flashinfer_gvr2")

    # "auto" is the chain cooperative -> persistent -> per_row, with the
    # cooperative/persistent switch at cooperative_topk's cluster-wave row
    # limit. It must never select the opt-in backends (gvr_2 included, whose
    # latency is data-dependent) by itself, even on wide rows.
    if has_coop:
        from vllm.model_executor.layers.indexer_topk import (
            AUTO_COOPERATIVE_MAX_ROWS,
        )

        # cooperative for every batch within its cluster-wave row limit...
        assert (
            resolve("auto", k=512, num_rows=AUTO_COOPERATIVE_MAX_ROWS) == "cooperative"
        )
        assert resolve("auto", k=512, num_rows=8) == "cooperative"
        # ...persistent past the row limit, even where DeepSelect would be
        # applicable.
        assert (
            resolve("auto", k=512, num_rows=AUTO_COOPERATIVE_MAX_ROWS + 1)
            == "persistent"
        )
        assert resolve("auto", k=512, num_rows=128) == "persistent"
        # 16B-aligned (cooperative TMA ok) but not DeepSelect-aligned: the
        # same row-limit logic applies.
        assert (
            resolve("auto", unaligned_logits, num_rows=AUTO_COOPERATIVE_MAX_ROWS)
            == "cooperative"
        )
    # ...and persistent past the row limit.
    assert resolve("auto", unaligned_logits, num_rows=128) == "persistent"
    # Unsupported topk (outside {512, 1024, 2048} for the workspace kernels)
    # -> per_row fallback.
    assert resolve("auto", k=5000) == "per_row"

    # Explicit values are returned as-is when constraints are met.
    assert resolve("per_row") == "per_row"
    assert resolve("torch") == "torch"
    assert resolve("persistent") == "persistent"
    if has_coop:
        assert resolve("cooperative") == "cooperative"
    if has_fi:
        assert resolve("flashinfer") == "flashinfer"
    if is_sm100:
        # Explicit deep_select has no row-count requirement.
        assert resolve("deep_select", num_rows=1) == "deep_select"
        with pytest.raises(RuntimeError, match="constraints"):
            resolve("deep_select", unaligned_logits)

    # Fail-fast on unmet constraints.
    with pytest.raises(RuntimeError, match="num_rows must be <= 64"):
        resolve("cooperative", num_rows=128)
    with pytest.raises(RuntimeError, match="topk_tokens must be in"):
        resolve("persistent", k=3000)
    with pytest.raises(RuntimeError, match="topk_tokens must be in"):
        resolve("cooperative", k=3000)
    if not is_sm100:
        with pytest.raises(RuntimeError, match="SM100a/SM103a"):
            resolve("deep_select")

    def takes_bf16(backend: str, t: torch.Tensor, num_rows: int = 64) -> bool:
        cfg = VllmConfig(kernel_config={"sparse_indexer_topk_backend": backend})
        with set_current_vllm_config(cfg):
            return SparseIndexerTopk().takes_bf16_logits(t, 2048, num_rows)

    # cooperative_topk reads BF16 rows as-is when they are 16B-aligned
    # (8 elements).
    assert takes_bf16("cooperative", logits.to(torch.bfloat16)) == has_coop
    # Row stride 131076 is 8B- but not 16B-aligned in BF16.
    bf16_unaligned = torch.randn(64, 131076, dtype=torch.bfloat16, device="cuda")[
        :, :131072
    ]
    assert not takes_bf16("cooperative", bf16_unaligned)


def _patch_aiter_topk(monkeypatch, decode_kernel, enabled: bool = True) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    _enable_aiter_topk(monkeypatch, enabled=enabled)
    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: enabled, raising=True)
    monkeypatch.setattr(rocm_aiter_ops, "indexer_top_k_decode", decode_kernel)


def _make_topk(backend: str):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk

    cfg = VllmConfig(kernel_config={"sparse_indexer_topk_backend": backend})
    with set_current_vllm_config(cfg):
        return SparseIndexerTopk()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
def test_sparse_indexer_topk_aiter_requires_rocm() -> None:
    """Explicitly requesting the ROCm-only backend must fail fast elsewhere."""
    logits = torch.randn(8, 4096, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="ROCm"):
        _make_topk("aiter").resolve_backend(logits, 2048, 8)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
def test_sparse_indexer_topk_backend_resolution_aiter(monkeypatch) -> None:
    """Aiter is opt-in only: "auto" never selects it (the shape-dependent perf
    gate lives at the call site), and an explicit request validates hard
    capability only."""

    def decode_kernel(*args, **kwargs) -> None:
        pass

    _patch_aiter_topk(monkeypatch, decode_kernel)
    logits = torch.randn(8, 4096, dtype=torch.float32, device="cuda")

    assert _make_topk("auto").resolve_backend(logits, 2048, 8) == "per_row"
    assert _make_topk("aiter").resolve_backend(logits, 2048, 8) == "aiter"
    # Shapes the call-site perf gate would decline still resolve.
    assert _make_topk("aiter").resolve_backend(logits, 512, 8) == "aiter"
    with pytest.raises(RuntimeError, match="topk_tokens must be in"):
        _make_topk("aiter").resolve_backend(logits, 3000, 8)

    _enable_aiter_topk(monkeypatch, enabled=False)
    with pytest.raises(RuntimeError, match="no tuned indexer top-k kernels"):
        _make_topk("aiter").resolve_backend(logits, 2048, 8)

    _patch_aiter_topk(monkeypatch, decode_kernel, enabled=False)
    assert _make_topk("auto").resolve_backend(logits, 2048, 8) == "per_row"
    with pytest.raises(RuntimeError, match="VLLM_ROCM_USE_AITER"):
        _make_topk("aiter").resolve_backend(logits, 2048, 8)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
@torch.inference_mode()
def test_sparse_indexer_topk_aiter_applies_no_shape_gate(monkeypatch) -> None:
    """Shape-dependent perf gating belongs to the call site: once "aiter" is
    requested the dispatcher must run it for every supported k, including the
    k=512 band the in-tree kernel wins on DSV4's compressed-KV logits."""
    from vllm.model_executor.layers import indexer_topk

    calls: list[tuple] = []
    _patch_aiter_topk(monkeypatch, lambda *args: calls.append(args))
    monkeypatch.setattr(
        indexer_topk.ops,
        "top_k_per_row_decode",
        lambda *args: pytest.fail("an explicit aiter request must not fall back"),
    )

    num_rows = 8
    logits = torch.randn(num_rows, 4096, dtype=torch.float32, device="cuda")
    seq_lens = torch.full((num_rows, 1), 4096, dtype=torch.int32, device="cuda")
    indices = torch.empty((num_rows, 512), dtype=torch.int32, device="cuda")
    op = _make_topk("aiter")

    op(logits, seq_lens, 1, indices, 512, 4096)
    # Past the compressed-context boundary the call-site gate declines on.
    op(logits, seq_lens, 1, indices, 512, 4 * (64 * 1024 + 1))
    assert len(calls) == 2


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
@torch.inference_mode()
def test_sparse_indexer_topk_auto_stays_on_per_row(monkeypatch) -> None:
    """The "auto" chain must not reach AITER on its own: the decode top-k runs
    through top_k_per_row_decode unless the caller asks for the aiter backend."""
    from vllm.model_executor.layers import indexer_topk

    def decode_kernel(*args, **kwargs) -> None:
        pytest.fail("AITER is opt-in only")

    _patch_aiter_topk(monkeypatch, decode_kernel)
    calls: list[tuple] = []
    monkeypatch.setattr(
        indexer_topk.ops, "top_k_per_row_decode", lambda *args: calls.append(args)
    )

    num_rows = 8
    logits = torch.randn(num_rows, 4096, dtype=torch.float32, device="cuda")
    seq_lens = torch.full((num_rows, 1), 4096, dtype=torch.int32, device="cuda")
    indices = torch.empty((num_rows, 1024), dtype=torch.int32, device="cuda")

    _make_topk("auto")(logits, seq_lens, 1, indices, 1024, 4096)
    assert len(calls) == 1


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
@torch.inference_mode()
def test_sparse_indexer_topk_aiter_expands_mtp_row_ends(monkeypatch) -> None:
    """AITER's decode kernel only implements the next_n == 1 form, so spec
    decode batches must be handed the equivalent expanded per-row ends."""
    from vllm.model_executor.layers import indexer_topk

    recorded: dict = {}

    def decode_kernel(logits, next_n, seq_lens, *args, **kwargs) -> None:
        recorded["next_n"] = next_n
        recorded["row_ends"] = seq_lens.tolist()

    _patch_aiter_topk(monkeypatch, decode_kernel)
    monkeypatch.setattr(
        indexer_topk.ops,
        "top_k_per_row_decode",
        lambda *args: pytest.fail("an explicit aiter request must not fall back"),
    )

    next_n = 2
    logits = torch.randn(4, 4096, dtype=torch.float32, device="cuda")
    seq_lens = torch.tensor([[100], [200]], dtype=torch.int32, device="cuda")
    indices = torch.empty((4, 1024), dtype=torch.int32, device="cuda")

    _make_topk("aiter")(logits, seq_lens, next_n, indices, 1024, 800)

    assert recorded["next_n"] == 1
    assert recorded["row_ends"] == [99, 100, 199, 200]


@requires_flashinfer_gvr2
@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize(
    "q_lens,ctx_lens,row_relative,backend",
    [
        ([2048], [0], True, "flashinfer_gvr2"),
        ([1536], [40000], True, "flashinfer_gvr2"),
        ([1024, 700, 300], [0, 33000, 1500], True, "flashinfer_gvr2"),
        ([96], [40000], True, "per_row"),
        ([1024, 700, 300], [0, 33000, 1500], False, "per_row"),
    ],
)
@torch.inference_mode()
def test_sparse_indexer_prefill_topk_gvr2(
    top_k: int,
    q_lens: list[int],
    ctx_lens: list[int],
    row_relative: bool,
    backend: str,
) -> None:
    """Explicit flashinfer_gvr2 runs prefill top-k on gvr_2 only for chunks
    of >= GVR2_PREFILL_MIN_ROWS row-relative rows (row_starts None); small
    chunks and logits with per-row starts fall back. Row r selects over
    logits[r, ks[r]:ke[r]] (uncleaned outside) with indices relative to ks[r],
    matching torch.topk."""
    set_random_seed(0)
    ks, ke, k_off = [], [], 0
    for q, c in zip(q_lens, ctx_lens):
        for i in range(q):
            ks.append(k_off)
            ke.append(k_off + c + i + 1)
        k_off += c + q
    row_starts = torch.tensor(ks, dtype=torch.int32, device="cuda")
    row_ends = torch.tensor(ke, dtype=torch.int32, device="cuda")
    if row_relative:
        row_ends -= row_starts
        row_starts.zero_()
    num_rows, width = len(ks), int(row_ends.max())
    pitch = (width + 255) // 256 * 256
    logits = torch.randn(num_rows, pitch, device="cuda")[:, :width]
    cols = torch.arange(width, device="cuda")
    outside = (cols < row_starts[:, None]) | (cols >= row_ends[:, None])
    logits[outside] = 1e30
    reference = logits.masked_fill(outside, float("-inf"))

    topk = _make_topk("flashinfer_gvr2")
    starts = None if row_relative else row_starts
    assert topk.resolve_prefill_backend(logits, top_k, starts) == backend
    indices = torch.full((num_rows, top_k), 7, dtype=torch.int32, device="cuda")
    topk.forward_prefill(logits, starts, row_ends, indices, top_k)

    lens = (row_ends - row_starts)[:, None]
    valid = torch.arange(top_k, device="cuda")[None, :] < lens
    assert ((indices == -1) | ((indices >= 0) & (indices < lens))).all()
    assert torch.equal((indices >= 0).sum(1), valid.sum(1))
    picked = reference.gather(
        1, (indices.long() + row_starts[:, None]).clamp(0, width - 1)
    ).masked_fill(indices < 0, 0)
    expected = reference.topk(top_k, dim=1).values.masked_fill(~valid, 0)
    torch.testing.assert_close(picked.sort(1).values, expected.sort(1).values)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
@pytest.mark.parametrize("backend", ["auto", "persistent"])
@pytest.mark.parametrize("rows", [8, 64, 65, 128])
@torch.inference_mode()
def test_sparse_indexer_resolved_persistent_bf16(
    backend: str, rows: int, workspace_init
) -> None:
    """Keep backend selection and exact scores across the BF16 row boundary."""
    set_random_seed(0)
    width, k = 32768, 512
    logits = torch.empty_strided(
        (rows, width), (33792, 1), dtype=torch.bfloat16, device="cuda"
    ).normal_()
    fp32 = logits.float()
    ends = torch.full((rows, 1), width, dtype=torch.int32, device="cuda")
    output = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    reference = torch.empty_like(output)
    selector = _make_topk(backend)
    resolved = selector.resolve_backend(logits, k, rows)
    assert resolved == (
        "cooperative"
        if backend == "auto" and rows <= 64 and _has_cooperative_topk()
        else "persistent"
    )
    assert selector.resolve_backend(fp32, k, rows) == resolved
    takes_bf16 = selector.takes_bf16_logits(logits, k, rows)
    assert takes_bf16 == (
        resolved == "cooperative" or current_platform.is_device_capability_family(100)
    )
    assert not selector.takes_bf16_logits(fp32, k, rows)
    assert not selector.takes_bf16_logits(logits[:, ::2], k, rows)
    assert not selector.takes_bf16_logits(logits, 256, rows)
    actual = logits if takes_bf16 else fp32
    selector(actual, ends, 1, output, k, width)
    selector(fp32, ends, 1, reference, k, width)
    assert torch.equal(fp32.view(torch.int32), logits.view(torch.int16).int() << 16)
    for selected in (output, reference):
        _assert_exact_topk(fp32, selected, ends)
    actual_scores = fp32.gather(1, output.long()).sort(1).values.view(torch.int32)
    reference_scores = fp32.gather(1, reference.long()).sort(1).values.view(torch.int32)
    assert torch.equal(actual_scores, reference_scores)


@pytest.mark.parametrize("itemsize", [2, 4])
@pytest.mark.parametrize(
    "rows,capacity",
    [(33, 32), (65, 64), (96, 64), (1025, 512), (8192, 1536), (8193, 2048)],
)
def test_decode_chunk_ranges_cover_rows_with_bounded_balanced_slices(
    rows, capacity, itemsize
):
    """No query is lost/duplicated; small tails share work with preceding chunks.
    The budget counts BF16 or FP32 logits bytes."""
    from vllm.model_executor.layers.sparse_attn_indexer import _decode_chunk_ranges

    width = 1024
    ranges = _decode_chunk_ranges(rows, width, capacity * width * itemsize, itemsize)
    assert ranges[0][0] == 0 and ranges[-1][1] == rows
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    lengths = [end - start for start, end in ranges]
    assert all(0 < n <= capacity for n in lengths)
    assert all(start % 16 == 0 for start, _ in ranges)
    assert max(lengths) - min(lengths) < 32
    assert lengths == sorted(lengths, reverse=True)


def test_decode_chunk_budget_disabled_fitting_and_invalid():
    from vllm.model_executor.layers.sparse_attn_indexer import _decode_chunk_ranges

    assert _decode_chunk_ranges(8192, 1024, 0, 2) == []
    assert _decode_chunk_ranges(32, 1024, 65536, 2) == []
    with pytest.raises(ValueError):
        _decode_chunk_ranges(32, 1024, -1, 2)
    with pytest.raises(ValueError, match="16 logits rows"):
        _decode_chunk_ranges(32, 1024, 1024, 2)


@pytest.mark.parametrize("width", [16_384, 65_536])
@requires_gfx950
@torch.inference_mode()
def test_sparse_indexer_candidate_topk_remap_gfx950(width: int) -> None:
    """The fused store equals vLLM's top-k followed by the consumers' remap."""
    from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import _remap_compact_topk

    rows, block, top_k = 8, 8, 512
    num_blocks = width // block
    generator = torch.Generator().manual_seed(width)
    ends = torch.tensor(
        [0, 1, 300, 511, 512, 513, width // 2, width], dtype=torch.int32
    ).cuda()
    logits = torch.rand(rows, width, generator=generator).argsort(1).float().cuda()
    starts = torch.rand(rows, 4 * num_blocks, generator=generator).argsort(1)
    positions = torch.full(
        (rows, num_blocks + 64), -5, dtype=torch.int32, device="cuda"
    )[:, :num_blocks]
    positions.copy_(starts[:, :num_blocks] * block)
    expected = torch.full((rows, top_k), -777, dtype=torch.int32, device="cuda")
    _run_topk_backend("top_k_per_row_decode", logits, ends, expected, top_k, width)
    _remap_compact_topk(expected, positions, block)
    out = torch.full_like(expected, -777)
    torch.ops._C.top_k_per_row_decode_remap(logits, ends, out, positions, block)
    assert torch.equal(out.sort(1).values, expected.sort(1).values)
    remap = torch.ops._C.top_k_per_row_decode_remap
    with pytest.raises(RuntimeError, match="on one GPU"):
        remap(logits, ends, out, positions.cpu(), block)
    with pytest.raises(RuntimeError, match="a length for every row"):
        remap(logits, ends[:4], out, positions, block)
    with pytest.raises(RuntimeError, match="block start"):
        remap(logits, ends, out, positions[:, :1], 2**31)


def _canonical_topk_reference(logits, row_starts, row_ends, topk):
    """Every key above a row's k-th score plus its lowest-index keys tied at
    it, ascending with `-1` fill (rows shorter than `topk` keep all keys)."""
    out = torch.full((logits.shape[0], topk), -1, dtype=torch.int32)
    for r in range(logits.shape[0]):
        start, end = int(row_starts[r]), int(row_ends[r])
        scores = logits[r, start:end].double().cpu()
        if end - start <= topk:
            out[r, : end - start] = torch.arange(end - start)
            continue
        kth = scores.topk(topk).values[-1]
        above = scores > kth
        ties = (scores == kth).nonzero().squeeze(1)[: topk - int(above.sum())]
        chosen = above.clone()
        chosen[ties] = True
        out[r] = chosen.nonzero().squeeze(1).to(torch.int32)
    return out


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA top-k kernels")
def test_prefill_topk_canonicalization_drops_out_of_range_indices() -> None:
    """An index outside its row (stale shared memory from top-k on NaN scores)
    must not be read: the canonical pass drops it and, as the key it replaced
    lies above the k-th score, still returns the exact top-k."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.indexer_topk import _canonicalize_topk_rows

    set_random_seed(0)
    topk, rows, width = 512, 2, 4096
    logits = torch.randn(rows, width, device="cuda")
    row_starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    row_ends = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    indices = torch.empty(rows, topk, dtype=torch.int32, device="cuda")
    ops.top_k_per_row_prefill(
        logits, row_starts, row_ends, indices, rows, width, 1, topk
    )
    for row, bad_index in enumerate([width, 2**30]):
        best = logits[row].argmax().to(torch.int32)
        indices[row, (indices[row] == best).nonzero()[0]] = bad_index

    _canonicalize_topk_rows(logits, None, row_ends, indices, topk)

    expected = _canonical_topk_reference(logits, row_starts, row_ends, topk)
    torch.testing.assert_close(indices.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA top-k kernels")
def test_prefill_topk_is_deterministic_and_sorted() -> None:
    """Prefill top-k rows hold the same keys in ascending order on every run,
    tied keys at the k-th score lowest index first: a tied row would
    otherwise pick its keys, and sparse MLA sum them, in atomic order."""
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk

    set_random_seed(0)
    topk, rows, width = 2048, 12, 9000
    # Few distinct values, so most rows tie at the k-th score.
    logits = torch.randint(0, 64, (rows, width), device="cuda").float()
    logits[1] = torch.randn(width, device="cuda")
    row_starts = torch.tensor(
        [0, 0, 5, 100, 0, 7, 0, 0, 3000, 0, 1, 0], dtype=torch.int32, device="cuda"
    )
    row_ends = torch.tensor(
        [9000, 9000, 4000, 2148, 2047, 9000, 0, 2048, 8999, 6000, 2050, 1],
        dtype=torch.int32,
        device="cuda",
    )
    expected = _canonical_topk_reference(logits, row_starts, row_ends, topk)
    topk_op = get_indexer_topk("auto")
    for _ in range(3):
        out = torch.full((rows, topk), 7, dtype=torch.int32, device="cuda")
        topk_op.forward_prefill(logits, row_starts, row_ends, out, topk)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def _skip_unordered_gfx950_decode(top_k: int) -> None:
    """On gfx950, unit-stride decode with k = 512 runs the topK512 kernel, which
    keeps the sorting path and is not index-ordered (nor is the k = 1024 split
    kernel for 64 < rows <= 256, which these tests do not reach)."""
    if top_k == 512 and _on_gfx950():
        pytest.skip("gfx950's k = 512 decode kernel is not index-ordered")


def _canonical_topk_expected(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    top_k: int,
    row_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Canonical top-k of each row's logits[start:end], as row-local columns
    in ascending order: every column above the k-th logit, then the
    lowest-index columns tied with it; -1 past a short row. Every NaN, of
    either sign, ties above +inf (as in torch.sort); +0 ranks above -0."""
    if row_starts is None:
        row_starts = torch.zeros_like(row_ends)
    # Order-preserving int32 key: a larger key is a larger logit.
    bits = logits.view(torch.int32)
    key = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    key = torch.where(torch.isnan(logits), torch.iinfo(torch.int32).max, key)
    cols = torch.arange(logits.shape[1], device=logits.device)
    in_row = (cols[None] >= row_starts[:, None]) & (cols[None] < row_ends[:, None])
    # Stable sorts, least significant first: key descending (equal keys keep
    # ascending columns), then the row's own columns first.
    order = torch.sort(key, dim=1, descending=True, stable=True).indices
    first = torch.sort(
        in_row.gather(1, order).to(torch.uint8), dim=1, descending=True, stable=True
    ).indices
    order = order.gather(1, first)[:, :top_k] - row_starts[:, None]
    ref = torch.sort(order, dim=1).values.to(torch.int32)
    row_lens = row_ends - row_starts
    short = row_lens < top_k
    if short.any():
        pos = torch.arange(top_k, device=logits.device)
        ref[short] = torch.where(
            pos[None] < row_lens[short, None], pos[None].to(torch.int32), -1
        )
    return ref


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "num_rows,num_cols,top_k",
    [
        (64, 4096, 512),  # GLM-5.3 kpool shape (512 pools of 2048 tokens)
        (64, 8192, 2048),
        (16, 32768, 2048),
        (13000, 4096, 2048),  # rows past 12288 take the radix-sort kernel
        (32, 8192, 3000),
    ],
)
@pytest.mark.parametrize("ties", [False, True])
@torch.inference_mode()
def test_top_k_per_row_prefill_canonical_and_repeatable(
    num_rows: int, num_cols: int, top_k: int, ties: bool
) -> None:
    """The prefill top-k is the canonical top-k (ties at the k-th logit taken
    by lowest index), in ascending index order, and bitwise identical across
    calls."""
    set_random_seed(0)
    logits = torch.randn(num_rows, num_cols, device="cuda", dtype=torch.float32)
    if ties:
        # 64 distinct values (none zero): many ties at the k-th logit.
        logits = torch.round(logits * 8) / 8 + 1 / 16
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")
    row_ends = torch.randint(
        top_k // 2, num_cols + 1, (num_rows,), dtype=torch.int32, device="cuda"
    )
    row_ends[0] = num_cols

    def run() -> torch.Tensor:
        out = torch.full((num_rows, top_k), -2, dtype=torch.int32, device="cuda")
        torch.ops._C.top_k_per_row_prefill(
            logits,
            row_starts,
            row_ends,
            out,
            num_rows,
            logits.stride(0),
            logits.stride(1),
            top_k,
        )
        return out

    first = run()
    torch.testing.assert_close(
        first, _canonical_topk_expected(logits, row_ends, top_k), rtol=0, atol=0
    )
    for _ in range(10):
        assert torch.equal(run(), first)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("num_cols,top_k", [(4096, 512), (16384, 2048), (262144, 2048)])
@pytest.mark.parametrize("ties", [False, True])
@torch.inference_mode()
def test_top_k_per_row_decode_canonical_and_repeatable(
    num_cols: int, top_k: int, ties: bool
) -> None:
    """Same contract for decode rows, including the split path (>= 200K)."""
    _skip_unordered_gfx950_decode(top_k)
    set_random_seed(0)
    batch_size = 32
    logits = torch.randn(batch_size, num_cols, device="cuda", dtype=torch.float32)
    if ties:
        logits = torch.round(logits * 8) / 8 + 1 / 16
    seq_lens = torch.randint(
        top_k // 2, num_cols + 1, (batch_size,), dtype=torch.int32, device="cuda"
    )

    def run() -> torch.Tensor:
        out = torch.full((batch_size, top_k), -2, dtype=torch.int32, device="cuda")
        torch.ops._C.top_k_per_row_decode(
            logits,
            1,
            seq_lens,
            out,
            batch_size,
            logits.stride(0),
            logits.stride(1),
            top_k,
        )
        return out

    first = run()
    torch.testing.assert_close(
        first, _canonical_topk_expected(logits, seq_lens, top_k), rtol=0, atol=0
    )
    for _ in range(10):
        assert torch.equal(run(), first)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "num_rows,num_cols,top_k",
    [(64, 4096, 512), (16, 32768, 2048), (13000, 4096, 2048)],
)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("ties", [False, True])
@torch.inference_mode()
def test_top_k_per_row_prefill_canonical_layouts(
    num_rows: int, num_cols: int, top_k: int, strided: bool, ties: bool
) -> None:
    """Non-zero row starts (odd and multiples of 4, so rows start both on and
    off a 16-byte boundary) and a column stride of 2 (logits[:, ::2])."""
    set_random_seed(0)
    width = num_cols + 37  # odd: row alignment varies from row to row
    logits = torch.randn(
        num_rows, 2 * width if strided else width, device="cuda", dtype=torch.float32
    )
    if ties:
        logits = torch.round(logits * 8) / 8 + 1 / 16
    if strided:
        logits = logits[:, ::2]
        assert logits.stride(1) == 2
    row_starts = torch.randint(0, 37, (num_rows,), dtype=torch.int32, device="cuda")
    row_starts[:4] = torch.tensor([1, 4, 7, 36], dtype=torch.int32)
    row_ends = row_starts + torch.randint(
        top_k // 2, num_cols + 1, (num_rows,), dtype=torch.int32, device="cuda"
    )
    row_ends[0] = row_starts[0] + num_cols

    def run() -> torch.Tensor:
        out = torch.full((num_rows, top_k), -2, dtype=torch.int32, device="cuda")
        torch.ops._C.top_k_per_row_prefill(
            logits,
            row_starts,
            row_ends,
            out,
            num_rows,
            logits.stride(0),
            logits.stride(1),
            top_k,
        )
        return out

    first = run()
    torch.testing.assert_close(
        first,
        _canonical_topk_expected(logits, row_ends, top_k, row_starts),
        rtol=0,
        atol=0,
    )
    for _ in range(3):
        assert torch.equal(run(), first)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("num_cols,top_k", [(4096, 512), (16384, 2048), (262144, 2048)])
@torch.inference_mode()
def test_top_k_per_row_decode_canonical_strided(num_cols: int, top_k: int) -> None:
    """Decode rows read with a column stride of 2, split decode included."""
    set_random_seed(0)
    batch_size = 32
    logits = torch.randn(batch_size, 2 * num_cols, device="cuda")[:, ::2]
    seq_lens = torch.randint(
        top_k // 2, num_cols + 1, (batch_size,), dtype=torch.int32, device="cuda"
    )
    seq_lens[0] = num_cols
    # Rows a little longer than top_k. On the split path (10 blocks) the first
    # two take a single block, as their split blocks would hold fewer than
    # top_k columns; the third splits into blocks of top_k columns or more.
    seq_lens[1:4] = torch.tensor(
        [top_k + 1, 3 * top_k + 5, min(10 * top_k + 9, num_cols)]
    )
    out = torch.full((batch_size, top_k), -2, dtype=torch.int32, device="cuda")
    torch.ops._C.top_k_per_row_decode(
        logits, 1, seq_lens, out, batch_size, logits.stride(0), 2, top_k
    )
    torch.testing.assert_close(
        out, _canonical_topk_expected(logits, seq_lens, top_k), rtol=0, atol=0
    )


def _nan_bits(
    n: int, generator: torch.Generator, sign_set: bool = False
) -> torch.Tensor:
    """NaNs with mixed signs and payloads (quiet, signaling, all-ones)."""
    patterns = torch.tensor(
        [0x7FC00000, -0x400000, 0x7F800001, -1], dtype=torch.int32, device="cuda"
    )  # -0x400000 == 0xFFC00000, -1 == 0xFFFFFFFF
    bits = patterns[torch.randint(0, 4, (n,), device="cuda", generator=generator)]
    if sign_set:
        bits = bits | torch.iinfo(torch.int32).min
    return bits.view(torch.float32)


def _special_value_rows(num_cols: int, top_k: int) -> torch.Tensor:
    """Rows where the k-th logit falls among finite values, NaNs, -0, -inf and
    +inf, with NaNs of both signs mixed in."""
    g = torch.Generator(device="cuda").manual_seed(0)
    rows = torch.randn(8, num_cols, device="cuda", generator=g)
    used = torch.zeros_like(rows, dtype=torch.bool)

    def put(row: int, count: int, values: torch.Tensor | float) -> None:
        free = torch.nonzero(~used[row]).flatten()
        pos = free[torch.randperm(free.numel(), device="cuda", generator=g)[:count]]
        rows[row, pos] = values
        used[row, pos] = True

    k = top_k
    # 0: a few NaNs, +-inf and +-0; the k-th logit is finite.
    put(0, k // 4, _nan_bits(k // 4, g))
    put(0, k // 8, float("inf"))
    put(0, k // 8, float("-inf"))
    put(0, 16, 0.0)
    put(0, 16, -0.0)
    # 1: more NaNs than the histogram's final pass holds (> 2048): the k-th
    # logit is a NaN, resolved by the later histogram steps.
    nans = min(num_cols - 1, max(3 * k // 2, 3000))
    put(1, nans, _nan_bits(nans, g))
    # 2: more NaNs than k, few enough for step 0's final pass.
    put(2, k + k // 2, _nan_bits(k + k // 2, g))
    # 3: all sign-set NaN.
    rows[3] = _nan_bits(num_cols, g, sign_set=True)
    # 4: the k-th logit is -0: +0 ranks above -0.
    rows[4] = -1.0
    put(4, k // 2, 1.0)
    put(4, k // 4, 0.0)
    put(4, k, -0.0)
    # 5: mostly -inf; sign-set NaNs still rank first.
    rows[5] = float("-inf")
    rows[5, :: max(1, num_cols // (k // 2))] = 1.0
    put(5, k // 8, _nan_bits(k // 8, g, sign_set=True))
    # 6: the k-th logit is +inf, behind NaNs.
    put(6, 2 * k, float("inf"))
    put(6, k // 4, _nan_bits(k // 4, g))
    # 7: plain.
    return rows


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "kernel,num_cols,top_k",
    [
        ("prefill", 4096, 512),
        ("prefill_radix", 4096, 512),  # behind 12288 rows: radix-sort kernel
        ("decode", 4096, 512),
        ("decode", 16384, 2048),
        ("decode", 262144, 2048),  # split decode
    ],
)
@torch.inference_mode()
def test_top_k_per_row_nan_and_special_values(
    kernel: str, num_cols: int, top_k: int
) -> None:
    """NaNs of either sign and payload rank as the largest values and tie with
    each other (lowest index first), as in torch.sort; every slot is filled."""
    if kernel == "decode":
        _skip_unordered_gfx950_decode(top_k)
    logits = _special_value_rows(num_cols, top_k)
    if kernel == "prefill_radix":
        set_random_seed(0)
        pad = torch.randn(12288, num_cols, device="cuda")
        logits = torch.cat([pad, logits])
    num_rows = logits.shape[0]
    row_ends = torch.full((num_rows,), num_cols, dtype=torch.int32, device="cuda")

    def run() -> torch.Tensor:
        out = torch.full((num_rows, top_k), -2, dtype=torch.int32, device="cuda")
        if kernel == "decode":
            torch.ops._C.top_k_per_row_decode(
                logits, 1, row_ends, out, num_rows, logits.stride(0), 1, top_k
            )
        else:
            torch.ops._C.top_k_per_row_prefill(
                logits,
                torch.zeros_like(row_ends),
                row_ends,
                out,
                num_rows,
                logits.stride(0),
                1,
                top_k,
            )
        return out

    first = run()
    torch.testing.assert_close(
        first, _canonical_topk_expected(logits, row_ends, top_k), rtol=0, atol=0
    )
    assert (first >= 0).all()
    for _ in range(3):
        assert torch.equal(run(), first)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("kernel", ["prefill", "decode"])
@pytest.mark.parametrize("nan_bits", [0x7FC00000, -0x400000])  # +NaN, sign-set NaN
@torch.inference_mode()
def test_top_k_per_row_nan_short_row(kernel: str, nan_bits: int) -> None:
    """[NaN, 3, 2, 1, 0.5, 0, -1] with k=2 gives [0, 1] for either NaN sign."""
    logits = torch.tensor([[0, 3, 2, 1, 0.5, 0, -1]], device="cuda")
    logits.view(torch.int32)[0, 0] = nan_bits
    lens = torch.tensor([7], dtype=torch.int32, device="cuda")
    out = torch.full((1, 2), -2, dtype=torch.int32, device="cuda")
    if kernel == "decode":
        torch.ops._C.top_k_per_row_decode(logits, 1, lens, out, 1, 7, 1, 2)
    else:
        torch.ops._C.top_k_per_row_prefill(
            logits, torch.zeros_like(lens), lens, out, 1, 7, 1, 2
        )
    assert out.tolist() == [[0, 1]]


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="This test requires CUDA or ROCm"
)
@pytest.mark.parametrize("top_k", [1024, 2048, 4096])
@torch.inference_mode()
def test_top_k_per_row_decode_split_special_values(top_k: int) -> None:
    """Split decode (>= 200K columns) of rows up to a few times k, where a
    split block would hold at most k columns: rows of -inf and -FLT_MAX still
    give the canonical top-k, and a row longer than k contains no -1."""
    num_cols, k = 262_144, top_k
    fmax = torch.finfo(torch.float32).max
    g = torch.Generator(device="cuda").manual_seed(0)
    lens = [k + 1, 2 * k, 3 * k + 5, 5 * k + 3, 7 * k + 1, 10 * k, 10 * k + 9]
    lens += [k - 1, num_cols]
    logits = torch.full((len(lens), num_cols), float("-inf"), device="cuda")

    def put(row: int, count: int, values: torch.Tensor | float) -> None:
        pos = torch.randperm(lens[row], device="cuda", generator=g)[:count]
        logits[row, pos] = values

    def randn(count: int) -> torch.Tensor:
        return torch.randn(count, device="cuda", generator=g)

    # 0: all -inf.
    put(1, k // 4, randn(k // 4))  # 1: fewer than k finite logits
    put(2, k // 2, randn(k // 2))  # 2: ... with NaNs and +inf
    put(2, k // 4, _nan_bits(k // 4, g))
    put(2, 16, float("inf"))
    logits[3] = -fmax  # 3: all -FLT_MAX, a few -inf
    put(3, k // 8, float("-inf"))
    logits[4, 6 * k :] = -fmax  # 4: -FLT_MAX in the last blocks only
    put(4, k // 4, randn(k // 4))
    put(5, k // 2, -fmax)  # 5: -FLT_MAX scattered
    put(5, k // 2, randn(k // 2))
    logits[6] = -fmax  # 6: the last block is longer than k
    put(6, k // 2, randn(k // 2))
    put(7, k - 1, randn(k - 1))  # 7: shorter than k, padded with -1
    put(8, k // 2, randn(k // 2))  # 8: a full row, mostly -inf
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")

    def run() -> torch.Tensor:
        out = torch.full((len(lens), k), -2, dtype=torch.int32, device="cuda")
        torch.ops._C.top_k_per_row_decode(
            logits, 1, seq_lens, out, len(lens), logits.stride(0), 1, k
        )
        return out

    first = run()
    assert (first[seq_lens > k] >= 0).all()
    torch.testing.assert_close(
        first, _canonical_topk_expected(logits, seq_lens, k), rtol=0, atol=0
    )
    for _ in range(3):
        assert torch.equal(run(), first)
