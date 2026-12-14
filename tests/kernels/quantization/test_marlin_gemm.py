# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the marlin kernel.

Run `pytest tests/kernels/quantization/test_marlin_gemm.py`.
"""

import itertools

import pytest
import torch

from tests.kernels.utils import opcheck
from tests.quantization.utils import is_quant_method_supported
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    get_marlin_workspace,
    marlin_make_empty,
    marlin_make_workspace_new,
    marlin_permute_bias,
    query_marlin_supported_quant_types,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    rand_marlin_weight_mxfp4_like,
    rand_marlin_weight_nvfp4_like,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    marlin_quant_fp8_torch,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
    awq_marlin_quantize,
    get_weight_perm,
    marlin_quantize,
    marlin_weights,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    awq_pack,
    gptq_pack,
    gptq_quantize_weights,
    quantize_weights,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.v1.worker.workspace import current_workspace_manager

if current_platform.is_rocm():
    pytest.skip(
        "These tests require marlin, which is not supported on ROCm.",
        allow_module_level=True,
    )

USE_ATOMIC_ADD_OPTS = [False, True]
USE_FP32_REDUCE_OPTS = [True]

MARLIN_K_CHUNKS = [128]
MARLIN_N_CHUNKS = [64, 256]

MARLIN_REPACK_NK_FACTORS = [
    (4, 8),
    (7, 5),
    (13, 11),
]

MNK_FACTORS = [
    (1, 1, 1),
    (1, 4, 8),
    (26, 37, 13),
    (257, 13, 11),
]

DTYPES = [torch.float16, torch.bfloat16]

DENSE_MARLIN_QUANT_TEST_CONFIGS = [
    # AWQ-INT4
    {"b_type": scalar_types.uint4, "group_blocks": [-1, 2, 4, 8]},
    # GPTQ-INT4
    {
        "b_type": scalar_types.uint4b8,
        "group_blocks": [-1, 2, 4, 8],
    },
    # GPTQ-INT8
    {
        "b_type": scalar_types.uint8b128,
        "group_blocks": [-1, 2, 4, 8],
    },
    # FP8
    {"b_type": scalar_types.float8_e4m3fn, "group_blocks": [-1, 8]},
    # NVFP4
    {"b_type": scalar_types.float4_e2m1f, "group_blocks": [1]},
    # MXFP4
    {
        "a_type": [scalar_types.bfloat16],
        "b_type": scalar_types.float4_e2m1f,
        "group_blocks": [2],
    },
]


def compute_max_diff(output, output_ref):
    return torch.mean(torch.abs(output - output_ref)) / torch.mean(
        torch.abs(output_ref)
    )


def rand_data(shape, dtype=torch.float16):
    return torch.randn(shape, dtype=dtype, device="cuda")


@pytest.mark.skipif(
    not is_quant_method_supported("gptq_marlin"),
    reason="Marlin is not supported on this GPU type.",
)
@pytest.mark.parametrize("k_chunk", MARLIN_K_CHUNKS)
@pytest.mark.parametrize("n_chunk", MARLIN_N_CHUNKS)
@pytest.mark.parametrize("quant_type", query_marlin_supported_quant_types(False, False))
@pytest.mark.parametrize("nk_factors", MARLIN_REPACK_NK_FACTORS)
def test_gptq_marlin_repack(k_chunk, n_chunk, quant_type, nk_factors):
    n_factor, k_factor = nk_factors

    size_k = k_chunk * k_factor
    size_n = n_chunk * n_factor
    group_size = 128

    # Normalize group_size
    if group_size == -1:
        group_size = size_k
    assert group_size <= size_k

    # Create input
    b_weight = rand_data((size_k, size_n))

    # Quantize
    _, q_w, _ = gptq_quantize_weights(b_weight, quant_type, group_size)

    # Pack to GPTQ format
    q_w_gptq = gptq_pack(q_w, quant_type.size_bits, size_k, size_n)

    # Pack to Marlin format
    weight_perm = get_weight_perm(quant_type.size_bits)
    marlin_q_w_1 = marlin_weights(
        q_w, size_k, size_n, quant_type.size_bits, weight_perm
    )

    opcheck(
        torch.ops._C.gptq_marlin_repack,
        (q_w_gptq, size_k, size_n, quant_type.size_bits),
    )

    # Run Marlin repack GPU kernel
    marlin_q_w_2 = ops.gptq_marlin_repack(
        q_w_gptq, size_k, size_n, quant_type.size_bits
    )
    torch.accelerator.synchronize()

    torch.testing.assert_close(marlin_q_w_1, marlin_q_w_2)


@pytest.mark.skipif(
    not is_quant_method_supported("gptq_marlin"),
    reason="Marlin is not supported on this GPU type.",
)
@pytest.mark.parametrize("k_chunk", MARLIN_K_CHUNKS)
@pytest.mark.parametrize("n_chunk", MARLIN_N_CHUNKS)
@pytest.mark.parametrize("quant_type", query_marlin_supported_quant_types(True))
@pytest.mark.parametrize("nk_factors", MARLIN_REPACK_NK_FACTORS)
def test_awq_marlin_repack(k_chunk, n_chunk, quant_type, nk_factors):
    n_factor, k_factor = nk_factors

    size_k = k_chunk * k_factor
    size_n = n_chunk * n_factor

    group_size = 128

    # Create input
    b_weight = rand_data((size_k, size_n))

    # Quantize
    w_ref, q_w, s, zp = quantize_weights(
        b_weight, quant_type, group_size, zero_points=True
    )

    # Pack to AWQ format
    q_w_awq = awq_pack(q_w, quant_type.size_bits, size_k, size_n)

    # Pack to Marlin format
    weight_perm = get_weight_perm(quant_type.size_bits)
    marlin_q_w_1 = marlin_weights(
        q_w, size_k, size_n, quant_type.size_bits, weight_perm
    )

    opcheck(
        torch.ops._C.awq_marlin_repack,
        (q_w_awq, size_k, size_n, quant_type.size_bits),
    )

    # Run Marlin repack GPU kernel
    marlin_q_w_2 = ops.awq_marlin_repack(q_w_awq, size_k, size_n, quant_type.size_bits)
    torch.accelerator.synchronize()

    torch.testing.assert_close(marlin_q_w_1, marlin_q_w_2)


def marlin_generate_valid_test_cases():
    all_combinations = itertools.product(
        DENSE_MARLIN_QUANT_TEST_CONFIGS,
        MNK_FACTORS,
        MARLIN_N_CHUNKS,
        MARLIN_K_CHUNKS,
        USE_ATOMIC_ADD_OPTS,
        USE_FP32_REDUCE_OPTS,
    )

    def is_invalid(
        a_type,
        b_type,
        c_type,
        group_blocks,
        size_m,
        size_n,
        size_k,
        use_atomic_add,
        use_fp32_reduce,
    ):
        if use_atomic_add:
            if use_fp32_reduce:
                return False
            if (
                c_type == scalar_types.bfloat16
                and torch.cuda.get_device_capability()[0] < 9
            ):
                return False

        group_size = group_blocks if group_blocks <= 0 else group_blocks * 16
        if group_size > 0 and size_k % group_size != 0:
            return False

        if group_size == size_k:
            return False

        return a_type is c_type

    cases = []
    for case in all_combinations:
        quant_test_config, mnk_factors, n_chunk, k_chunk, *_ = case
        size_m = mnk_factors[0]
        size_n = mnk_factors[1] * n_chunk
        size_k = mnk_factors[2] * k_chunk

        f16_types = [scalar_types.float16, scalar_types.bfloat16]
        inner_combinations = itertools.product(
            quant_test_config.get("a_type", f16_types),
            [quant_test_config["b_type"]],
            quant_test_config.get("c_type", f16_types),
            quant_test_config["group_blocks"],
        )  # type: ignore[call-overload]

        for sub_case in inner_combinations:
            args = sub_case + (size_m, size_n, size_k) + case[4:]
            if is_invalid(*args):
                cases.append(args)
    return cases


@pytest.mark.skipif(
    not is_quant_method_supported("gptq_marlin"),
    reason="Marlin is not supported on this GPU type.",
)
@pytest.mark.parametrize(
    (
        "a_type, b_type, c_type, group_blocks,"
        "size_m, size_n, size_k,"
        "use_atomic_add, use_fp32_reduce"
    ),
    marlin_generate_valid_test_cases(),
)
def test_marlin_gemm(
    a_type,
    b_type,
    c_type,
    group_blocks,
    size_m,
    size_n,
    size_k,
    use_atomic_add,
    use_fp32_reduce,
):
    has_zp = b_type in [scalar_types.uint4, scalar_types.uint8]

    group_size = group_blocks if group_blocks <= 0 else group_blocks * 16

    if c_type == scalar_types.float16:
        dtype = torch.float16
    elif c_type == scalar_types.bfloat16:
        dtype = torch.bfloat16
    else:
        raise RuntimeError("unsupported c_type")

    a_input = rand_data((size_m, size_k), dtype=dtype)
    b_weight = rand_data((size_k, size_n), dtype=dtype)

    if b_type == scalar_types.float4_e2m1f:
        if group_size == 16:
            w_ref, marlin_q_w, marlin_s, marlin_s2 = rand_marlin_weight_nvfp4_like(
                b_weight.T, group_size
            )
        else:
            w_ref, marlin_q_w, marlin_s = rand_marlin_weight_mxfp4_like(
                b_weight.T, group_size
            )
            marlin_s2 = None

        marlin_zp = None
    elif b_type == scalar_types.float8_e4m3fn:
        w_ref, marlin_q_w, marlin_s = marlin_quant_fp8_torch(b_weight.T, group_size)
        marlin_zp = None
        marlin_s2 = None
    elif has_zp:
        w_ref, marlin_q_w, marlin_s, marlin_zp = awq_marlin_quantize(
            b_weight, b_type, group_size
        )
        marlin_s2 = None
    else:
        w_ref, marlin_q_w, marlin_s = marlin_quantize(b_weight, b_type, group_size)

        marlin_zp = None
        marlin_s2 = None

    workspace = marlin_make_workspace_new(w_ref.device)

    output = torch.empty((size_m, size_n), dtype=dtype, device=a_input.device)

    output = ops.marlin_gemm(
        a_input,
        output,
        marlin_q_w,
        None,
        marlin_s,
        marlin_s2,
        marlin_zp,
        workspace,
        b_type,
        a_input.shape[0],
        b_weight.shape[1],
        a_input.shape[1],
        use_atomic_add=use_atomic_add,
        use_fp32_reduce=use_fp32_reduce,
        is_zp_float=False,
    )
    output_ref = torch.matmul(a_input, w_ref)

    max_diff = compute_max_diff(output, output_ref)
    assert max_diff < 0.04


@pytest.mark.skipif(
    not is_quant_method_supported("gptq_marlin")
    or not current_platform.has_device_capability(80),
    reason="BF16 Marlin requires an SM80 or newer GPU.",
)
@pytest.mark.parametrize(
    "size_m,size_k,size_n,layout",
    [
        *[
            (m, 4096, 18560, "contiguous")
            for m in (
                1,
                8,
                9,
                48,
                49,
                56,
                63,
                64,
                65,
                79,
                80,
                81,
                95,
                96,
                97,
                127,
                128,
                129,
                159,
                160,
                161,
                255,
                256,
                257,
                288,
                289,
                511,
                512,
                513,
                768,
                769,
                4095,
                4096,
                4097,
                1024,
                1025,
                8191,
                8192,
                8193,
            )
        ],
        *[(m, 4096, 18560, "strided") for m in (8, 49, 79, 96, 128)],
        *[(m, 4096, 18560, "minimal_workspace") for m in (8, 49, 96, 128, 1025)],
        *[(m, 4096, 18560, "below_profile_workspace") for m in (49, 96, 513)],
        *[
            (m, 4096, 10368, "contiguous")
            for m in (
                1,
                7,
                8,
                9,
                15,
                16,
                17,
                24,
                31,
                32,
                33,
                47,
                48,
                49,
                51,
                52,
                53,
                56,
                63,
                64,
                65,
                96,
                97,
                128,
                129,
                160,
                161,
                193,
                224,
                225,
                1024,
                1025,
                1057,
                4095,
                4096,
                4097,
                8192,
                8193,
            )
        ],
        *[(m, 4096, 10368, "strided") for m in (8, 65, 4097)],
        *[(m, 4096, 10368, "minimal_workspace") for m in (8, 97, 1025)],
        *[(m, 4096, 10368, "below_profile_workspace") for m in (65, 129, 4097)],
        *[
            (97, 4096, 10368, layout)
            for layout in ("bias", "atomic", "bf16_reduce", "undersized_workspace")
        ],
        *[
            (m, 8192, 4096, "contiguous")
            for m in (
                1,
                8,
                9,
                64,
                65,
                79,
                80,
                81,
                95,
                96,
                97,
                98,
                111,
                112,
                113,
                126,
                127,
                128,
                129,
                159,
                160,
                161,
                191,
                192,
                193,
                224,
                255,
                256,
                257,
                511,
                512,
                513,
                2047,
                2048,
                2049,
                1024,
                8191,
                8192,
                8193,
            )
        ],
        *[(m, 8192, 4096, "strided") for m in (79, 97, 256)],
        *[(m, 8192, 4096, "minimal_workspace") for m in (97, 111, 127, 256, 2049)],
        *[
            (97, 8192, 4096, layout)
            for layout in ("bias", "atomic", "bf16_reduce", "undersized_workspace")
        ],
    ],
)
def test_marlin_nvfp4_projection_profiles(size_m, size_k, size_n, layout):
    """Projection profiles preserve outputs and writes at boundaries and tails."""
    capability = current_platform.get_device_capability()
    has_profiles = capability is not None and capability.to_int() in (120, 121)
    torch.manual_seed(0)
    dtype = torch.bfloat16
    padded_input = rand_data((size_m, size_k + 8), dtype)
    strided_input = padded_input[:, :size_k]
    if layout == "strided":
        inputs = strided_input
    else:
        inputs = torch.empty(
            (size_m, size_k), dtype=dtype, device=padded_input.device
        ).copy_(strided_input)
        assert inputs.stride(0) == size_k
    weight_ref, weight, scales, global_scale = rand_marlin_weight_nvfp4_like(
        rand_data((size_n, size_k), dtype), 16
    )
    workspace = marlin_make_workspace_new(inputs.device, max_blocks_per_sm=2)
    workspace_guard = None
    if layout in (
        "minimal_workspace",
        "below_profile_workspace",
        "undersized_workspace",
    ):
        sms = torch.cuda.get_device_properties(inputs.device).multi_processor_count
        workspace_guard = torch.full(
            (2 * sms + 64,), 12345, dtype=torch.int32, device=inputs.device
        )
        lock_count = {
            "minimal_workspace": sms,
            "below_profile_workspace": 2 * sms - 1,
            "undersized_workspace": sms - 1,
        }[layout]
        workspace = workspace_guard[:lock_count]
        workspace.zero_()
    bias = rand_data((size_n,), dtype) if layout == "bias" else None
    packed_bias = marlin_permute_bias(bias) if bias is not None else None

    def run(inputs, output=None):
        return ops.marlin_gemm(
            inputs,
            output,
            weight,
            packed_bias,
            scales,
            global_scale,
            None,
            workspace,
            scalar_types.float4_e2m1f,
            size_m,
            size_n,
            size_k,
            use_atomic_add=layout == "atomic",
            use_fp32_reduce=layout != "bf16_reduce",
            is_zp_float=False,
        )

    if layout == "undersized_workspace":
        with pytest.raises(RuntimeError, match="below min_workspace_size"):
            run(inputs)
        return

    reference = torch.matmul(inputs, weight_ref)
    if bias is not None:
        reference += bias
    # A row stride other than K fails the profile gate, so this runs stock Marlin
    # on the same values. Only the FP32 summation order can differ.
    stock = run(strided_input) if has_profiles else None
    guarded_output = torch.full(
        (size_m + 128, size_n), 2048, dtype=dtype, device="cuda"
    )
    for _ in range(2):
        output_view = guarded_output[64 : 64 + size_m]
        output_view.fill_(float("nan"))
        output = run(inputs, output_view)
        assert compute_max_diff(output, reference) < 0.04
        if stock is not None:
            torch.testing.assert_close(
                output, stock, rtol=1e-2, atol=1e-2 * stock.abs().mean().item()
            )
        assert torch.isfinite(output).all()
        assert (guarded_output[:64] == 2048).all()
        assert (guarded_output[64 + size_m :] == 2048).all()
        assert torch.count_nonzero(workspace) == 0
        if workspace_guard is not None:
            assert (workspace_guard[workspace.numel() :] == 12345).all()

    expected_kernel = {
        (1024, 4096, 18560): ",128,4,8,4,false,3,1,false,8,true,false>",
        (96, 8192, 4096): ",128,2,8,4,false,4,1,false,8,true,false>",
        (127, 8192, 4096): ",256,4,16,4,false,4,1,false,1,true,true>",
    }.get((size_m, size_k, size_n))
    if expected_kernel is not None and layout == "contiguous" and has_profiles:
        from torch.profiler import ProfilerActivity, profile

        torch.accelerator.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            run(inputs)
            torch.accelerator.synchronize()
        kernels = [
            event.name.replace(" ", "")
            for event in prof.events()
            if "marlin::Marlin<" in event.name
        ]
        assert any(expected_kernel in name for name in kernels), kernels


def test_marlin_persistent_locks_cuda_graph_streams(workspace_init):
    """Compiled GEMMs select stream-local locks at runtime and survive replay."""
    size_m, size_k, size_n = 32, 1024, 2048
    inputs = [rand_data((size_m, size_k)) for _ in range(2)]
    weight = rand_data((size_k, size_n))
    quant_type = scalar_types.uint4b8
    w_ref, qweight, scales = marlin_quantize(weight, quant_type, 128)
    zeros = marlin_make_empty(scales.device)
    streams = [torch.cuda.Stream() for _ in inputs]
    graphs = [torch.cuda.CUDAGraph() for _ in inputs]
    locks = []
    outputs = []

    @torch.compile(backend="eager", fullgraph=True)
    def run(x):
        return torch.ops.vllm.marlin_gemm(
            x,
            qweight,
            None,
            scales,
            None,
            zeros,
            None,
            quant_type.id,
            size_m,
            size_n,
            size_k,
            use_atomic_add=False,
            use_fp32_reduce=True,
        )

    for stream, graph, x in zip(streams, graphs, inputs):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            locks.append(get_marlin_workspace(x.device))
            run(x)
            with torch.cuda.graph(graph, stream=stream):
                outputs.append(run(x))
        torch.cuda.current_stream().wait_stream(stream)

    assert locks[0].data_ptr() != locks[1].data_ptr()
    current_workspace_manager().lock()
    for _ in range(3):
        for stream, graph, x, lock in zip(streams, graphs, inputs, locks):
            with torch.cuda.stream(stream):
                assert get_marlin_workspace(x.device) is lock
                x.add_(0.1)
                graph.replay()
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        for x, output, lock in zip(inputs, outputs, locks):
            assert compute_max_diff(output, x @ w_ref) < 0.04
            assert torch.count_nonzero(lock) == 0


def test_marlin_gemm_subset_input():
    quant_type = scalar_types.uint4b8
    group_size = 128

    size_m, size_k, size_n = 32, 1024, 2048
    big_m = size_m * 2
    big_k = size_k * 2

    a_input = rand_data((big_m, big_k))[8 : size_m + 8, 8 : size_k + 8]
    b_weight = rand_data((size_k, size_n))

    w_ref, marlin_q_w, marlin_s = marlin_quantize(b_weight, quant_type, group_size)

    marlin_zp = marlin_make_empty(marlin_s.device)
    workspace = marlin_make_workspace_new(a_input.device)

    output = ops.marlin_gemm(
        a_input,
        None,
        marlin_q_w,
        None,
        marlin_s,
        None,
        marlin_zp,
        workspace,
        quant_type,
        a_input.shape[0],
        b_weight.shape[1],
        a_input.shape[1],
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    output_ref = torch.matmul(a_input, w_ref)

    torch.accelerator.synchronize()

    max_diff = compute_max_diff(output, output_ref)

    assert max_diff < 0.04


@pytest.mark.parametrize("size_m", [1, 256])
def test_marlin_gemm_with_bias(size_m):
    quant_type = scalar_types.uint4b8
    group_size = 128

    size_k, size_n = 1024, 2048
    a_input = rand_data((size_m, size_k))
    b_weight = rand_data((size_k, size_n))
    b_bias = rand_data((size_n,)) * 10

    marlin_bias = marlin_permute_bias(b_bias)

    w_ref, marlin_q_w, marlin_s = marlin_quantize(b_weight, quant_type, group_size)

    marlin_zp = marlin_make_empty(marlin_s.device)
    workspace = marlin_make_workspace_new(a_input.device)

    output = ops.marlin_gemm(
        a_input,
        None,
        marlin_q_w,
        marlin_bias,
        marlin_s,
        None,
        marlin_zp,
        workspace,
        quant_type,
        a_input.shape[0],
        b_weight.shape[1],
        a_input.shape[1],
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    output_ref = torch.matmul(a_input, w_ref) + b_bias.view(1, -1)

    torch.accelerator.synchronize()

    max_diff = compute_max_diff(output, output_ref)

    assert max_diff < 0.04
