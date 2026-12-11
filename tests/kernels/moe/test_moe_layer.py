# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the MOE layer.

Run `pytest tests/kernels/test_moe_layer.py`.
"""

import functools
import os
import sys
import tempfile
import traceback
import types
from collections.abc import Callable
from contextlib import suppress
from dataclasses import astuple, dataclass, fields, replace
from itertools import product
from typing import get_args

import pytest
import torch

import vllm.model_executor.layers.quantization.fp8
import vllm.model_executor.layers.quantization.utils.w8a8_utils
from tests.kernels.moe.modular_kernel_tools.parallel_utils import (
    ProcessGroupInfo,
    _set_vllm_config,
    parallel_launch_with_config,
)
from tests.kernels.moe.utils import TestMLP, make_test_weights, moe_quantize_weights
from tests.kernels.utils import torch_moe
from vllm.config import (
    CompilationConfig,
    EPLBConfig,
    KernelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    get_ep_group,
    get_eplb_group,
    init_distributed_environment,
    initialize_model_parallel,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.device_communicators.all_reduce_utils import (
    gpu_p2p_access_check,
)
from vllm.distributed.eplb.eplb_communicator import create_eplb_communicator
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.distributed.eplb.rebalance_execute import rearrange_expert_weights_inplace
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    MoERunner,
    fused_experts,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs
from vllm.model_executor.layers.fused_moe.router.fused_gate import (
    FusedGateBackend,
    FusedGateConfig,
    FusedGateMetadata,
    FusedGatePlan,
    prepare_fused_gate_routing_metadata,
)
from vllm.model_executor.layers.fused_moe.router.fused_gate_router import (
    FusedGateRouter,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fused_moe.router.router_factory import (
    create_fused_moe_router,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptFp8Config,
    ModelOptNvFp4Config,
)
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.platforms import current_platform
from vllm.utils.flashinfer import (
    has_flashinfer_nvlink_one_sided,
    has_flashinfer_nvlink_two_sided,
)
from vllm.utils.import_utils import has_deep_ep, has_mori, has_nixl_ep
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.utils.network_utils import get_open_port
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.workspace import (
    init_workspace_manager,
    is_workspace_manager_initialized,
)


def on_gfx950() -> bool:
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950 as rocm_on_gfx950

        return rocm_on_gfx950()
    return False


fp8_dtype = current_platform.fp8_dtype()

SHAPE_COMBOS = [
    (1, 128, 256),
    (32, 512, 512),
    (222, 1024, 2048),
]
MAX_M = max([x[0] for x in SHAPE_COMBOS])

NUM_EXPERTS = [8, 64]
TOP_KS = [2, 6]

# dp_size, tp_size, use_ep
# Note: DP+TP is not yet supported in the FusedMoEFactory layer.
PARALLEL_COMBOS = [
    [1, 2, False],
    [1, 4, False],
    [2, 1, True],
    [4, 1, True],
    # This combination indicates sequence parallel.
    # See ParallelConfig.use_sequence_parallel.
    [2, 2, True],
]

# TODO: should this even be set manually?  let oracles handle this
BACKENDS = ["allgather_reducescatter"]


@dataclass
class TorchGatePlan(FusedGatePlan):
    """Executable reference plan for the public fused-gate extension contract."""

    x: torch.Tensor
    weight: torch.Tensor
    config: FusedGateConfig
    metadata: FusedGateMetadata

    @torch.profiler.record_function("test_fused_gate_forward")
    def forward(self):
        logits = torch.mm(self.x, self.weight.T, out_dtype=torch.float32)
        scores = torch.nn.functional.softplus(logits).sqrt()
        bias = self.config.bias
        if self.metadata.image_token_mask is not None:
            assert self.config.image_bias is not None
            text_bias = (
                bias if bias is not None else torch.zeros_like(self.config.image_bias)
            )
            bias = torch.where(
                self.metadata.image_token_mask[:, None],
                self.config.image_bias,
                text_bias,
            )
        ranking = scores if bias is None else scores + bias
        ids = ranking.topk(self.config.top_k, dim=-1).indices
        if self.metadata.fixed_routing_mask is not None:
            ids = torch.where(
                self.metadata.fixed_routing_mask[:, None],
                self.metadata.fixed_expert_ids,
                ids,
            )
        weights = scores.gather(1, ids)
        if self.config.renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights * self.config.routed_scaling_factor
        if self.metadata.valid_token_mask is not None:
            active = self.metadata.valid_token_mask[:, None]
            ids = torch.where(active, ids, -1)
            weights = torch.where(active, weights, 0.0)
        return weights, ids


class TorchGateBackend(FusedGateBackend):
    def __init__(self, *, allow_routing_metadata=True, ep_rank=None):
        self.allow_routing_metadata = allow_routing_metadata
        self.ep_rank = ep_rank

    def is_supported(self, hidden_states, weight, config, *, has_padding):
        return (
            hidden_states.is_cuda
            and hidden_states.dtype == weight.dtype == torch.bfloat16
            and config.scoring_func == "sqrtsoftplus"
            and (self.ep_rank is None or config.ep_rank == self.ep_rank)
            and (
                self.allow_routing_metadata
                or not (
                    has_padding
                    or config.has_hash_routing
                    or config.image_bias is not None
                )
            )
        )

    def prepare(self, hidden_states, weight, config, metadata):
        return TorchGatePlan(hidden_states, weight, config, metadata)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="The reference gate requires CUDA"
)
@pytest.mark.parametrize("fuse_gate", [False, True])
@torch.inference_mode()
def test_fused_gate_router_preserves_shared_slots(
    fuse_gate, dist_init, default_vllm_config, monkeypatch
):
    """Factory-selected fusion and fallback append shared slots exactly once."""
    torch.manual_seed(42)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    with torch.device("cuda"):
        gate = GateLinear(256, 8, params_dtype=torch.bfloat16, out_dtype=torch.float32)
        gate.weight.normal_(std=0.02)
        x = torch.randn(3, 256, dtype=torch.bfloat16)
        bias = torch.arange(8, dtype=torch.float32)
    router_args = dict(
        top_k=3,
        global_num_experts=8,
        scoring_func="sqrtsoftplus",
        renormalize=True,
        routed_scaling_factor=1.5,
        e_score_correction_bias=bias,
        num_fused_shared_experts=2,
        shared_expert_weight=0.5,
    )
    router = create_fused_moe_router(gate=gate, **router_args)
    reference = create_fused_moe_router(**router_args)
    assert isinstance(router, FusedGateRouter)
    assert "gate" not in dict(router.named_children())
    assert not isinstance(reference, FusedGateRouter)
    router.set_fused_gate_backends([TorchGateBackend()] if fuse_gate else [])
    assert router.can_fuse_gate(x) == fuse_gate
    assert not reference.can_fuse_gate(x)
    logits, _ = gate(x)
    expected = reference.select_experts(x, logits, torch.int64)
    actual = router.select_experts(x, logits, torch.int64)
    torch.testing.assert_close(actual, expected)
    weights, ids = actual
    assert ids.shape == weights.shape == (3, 5)
    torch.testing.assert_close(ids[:, 3:], ids.new_tensor([8, 9]).expand(3, 2))
    torch.testing.assert_close(weights[:, 3:], weights.new_full((3, 2), 0.5))
    # Native consumers receive only routed slots and own shared-expert handling.
    logical = router.forward(x, indices_type=torch.int64)
    torch.testing.assert_close(logical, tuple(t[:, :3] for t in expected))


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="The reference gate requires CUDA"
)
@pytest.mark.parametrize("fuse_gate", [False, True])
@pytest.mark.parametrize("hash_and_vision", [False, True])
@torch.inference_mode()
def test_fused_gate_router_native_staging(
    fuse_gate, hash_and_vision, dist_init, default_vllm_config, monkeypatch
):
    """Native routing leaves EPLB and padding to staging, including graph replay."""
    torch.manual_seed(42)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    num_tokens, num_experts, top_k = 17, 8, 2
    with torch.device("cuda"):
        gate = GateLinear(
            256, num_experts, params_dtype=torch.bfloat16, out_dtype=torch.float32
        )
        gate.weight.normal_(std=0.02)
        x = torch.randn(num_tokens, 256, dtype=torch.bfloat16)
        bias = torch.arange(num_experts, dtype=torch.float32)
        table = (
            (torch.arange(64)[:, None] + torch.arange(top_k)) % num_experts
            if hash_and_vision
            else None
        )
        input_ids = torch.arange(num_tokens)
        if hash_and_vision:
            input_ids[0] = 1000
        padding = torch.arange(num_tokens) == num_tokens - 1
        load = torch.zeros(num_experts, dtype=torch.int32)
        eplb = EplbLayerState(
            expert_load_view=load,
            logical_to_physical_map=((torch.arange(num_experts) + 3) % num_experts)[
                :, None
            ],
            logical_replica_count=torch.ones(num_experts, dtype=torch.int64),
            should_record_tensor=torch.tensor(True),
            num_unpadded_tokens_tensors=[
                torch.tensor(num_tokens - 1, dtype=torch.int32)
            ],
        )
    router_args = dict(
        top_k=top_k,
        global_num_experts=num_experts,
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=1.5,
        e_score_correction_bias=bias,
        hash_indices_table=table,
        bias_vl=-bias if hash_and_vision else None,
        image_sentinel_lo=1000 if hash_and_vision else 0,
    )
    router = FusedGateRouter(
        **router_args,
        eplb_state=eplb,
        defer_padding=True,
        ep_rank=3,
        fused_gate_backends=[TorchGateBackend(ep_rank=3)] if fuse_gate else [],
    )
    router.set_gate(gate)
    captured_ids: list[torch.Tensor] = []
    router.set_capture_fn(captured_ids.append)
    reference = create_fused_moe_router(**router_args)
    metadata = prepare_fused_gate_routing_metadata(
        input_ids,
        has_hash_routing=hash_and_vision,
        image_sentinel_base_id=1000 if hash_and_vision else None,
    )

    def run(reference_path=False):
        with set_forward_context(None, default_vllm_config, is_padding=padding):
            if reference_path:
                logits, _ = gate(x)
                weights, ids = reference.select_experts(
                    x, logits, torch.int64, input_ids=input_ids
                )
            else:
                weights, ids = router.forward(
                    x,
                    indices_type=torch.int64,
                    input_ids=input_ids,
                    routing_metadata=metadata,
                )
            staged_weights, staged_ids = (
                torch.empty_like(weights),
                torch.empty_like(ids),
            )
            prepare_megamoe_inputs(
                x,
                weights,
                ids,
                torch.empty_like(x),
                None,
                staged_ids,
                staged_weights,
                is_padding=padding,
                hidden_quant=None,
                eplb_state=eplb,
            )
            return staged_weights, staged_ids

    expected = run(reference_path=True)
    expected_load = load.clone()
    load.zero_()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        actual = run()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(load, expected_load, rtol=0, atol=0)
    assert not captured_ids  # Capture belongs to the native experts.
    assert torch.all(actual[1][-1] == -1)
    assert (
        any(event.key == "test_fused_gate_forward" for event in prof.key_averages())
        == fuse_gate
    )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    x.normal_()
    if table is not None:
        table.copy_((table + 1) % num_experts)
    graph.replay()
    torch.testing.assert_close(captured, run(reference_path=True))


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="The reference gate requires CUDA"
)
@pytest.mark.parametrize("num_tokens", [3, 17])
@pytest.mark.parametrize("hash_and_vision", [False, True])
@pytest.mark.parametrize(
    "gate_backend", ["torch_plan", "declined", "default", "batch_invariant"]
)
@torch.inference_mode()
def test_fused_gate_backend_modular_moe(
    num_tokens,
    hash_and_vision,
    gate_backend,
    dist_init,
    default_vllm_config,
    workspace_init,
    monkeypatch,
):
    """Fuse routing through the real runner while retaining expert and graph outputs."""
    torch.manual_seed(42)
    monkeypatch.setenv(
        "VLLM_BATCH_INVARIANT", str(int(gate_backend == "batch_invariant"))
    )
    topk, hidden, num_experts = 2, 256, 8
    with torch.device("cuda"):
        gate = GateLinear(
            hidden, num_experts, params_dtype=torch.bfloat16, out_dtype=torch.float32
        )
        bias = torch.randn(num_experts, dtype=torch.float32)
        image_bias = torch.randn_like(bias) if hash_and_vision else None
        table = (
            (torch.arange(64)[:, None] + torch.arange(topk))
            .remainder(num_experts)
            .to(torch.int32)
            if hash_and_vision
            else None
        )
        input_ids = torch.arange(num_tokens, dtype=torch.int64)
        if hash_and_vision:
            input_ids[0] = 1000
        x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
        padding = torch.arange(num_tokens) == num_tokens - 1
        layer = FusedMoEFactory(
            num_experts=num_experts,
            top_k=topk,
            hidden_size=hidden,
            intermediate_size=256,
            params_dtype=torch.bfloat16,
            gate=gate,
            scoring_func="sqrtsoftplus",
            routed_scaling_factor=1.5,
            e_score_correction_bias=bias,
            hash_indices_table=table,
            bias_vl=image_bias,
            image_sentinel_lo=1000 if hash_and_vision else 0,
            prefix="test_fused_gate_backend",
            router_logits_dtype=torch.float32,
        )
    for parameter in layer.parameters():
        parameter.normal_(std=0.02)
    layer.routed_experts.quant_method.process_weights_after_loading(
        layer.routed_experts
    )
    assert isinstance(layer.router, FusedGateRouter)
    # A backend with fewer supported modes must decline before the gate is skipped.
    active_backends: list[FusedGateBackend] = [
        TorchGateBackend(allow_routing_metadata=False),
    ]
    if gate_backend in ("torch_plan", "batch_invariant"):
        active_backends.append(TorchGateBackend())
    elif gate_backend == "default":
        active_backends = []
    if gate_backend != "default":
        layer.router.set_fused_gate_backends(active_backends)
    logical_ids = []
    layer.router.set_capture_fn(lambda ids: logical_ids.append(ids.clone()))

    def run():
        with set_forward_context(None, default_vllm_config, is_padding=padding):
            return layer(x, x, input_ids=input_ids).clone()

    run()  # Warm up both the gate and the experts before profiling or capture.
    with set_forward_context(None, default_vllm_config, is_padding=padding):
        assert layer.router.can_fuse_gate(x) == (gate_backend == "torch_plan")
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        actual = run()
        torch.accelerator.synchronize()
    uses_fused_gate = any(
        event.key == "test_fused_gate_forward" for event in prof.key_averages()
    )
    assert uses_fused_gate == (gate_backend == "torch_plan")
    actual_ids = logical_ids[-1]
    # Compare every backend against the existing separate gate/top-k path.
    layer.router.set_fused_gate_backends([])
    expected = run()
    torch.testing.assert_close(actual_ids, logical_ids[-1], rtol=0, atol=0)
    torch.testing.assert_close(actual, expected)
    assert torch.all(actual_ids[-1] == -1)

    layer.router.set_fused_gate_backends(active_backends)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    x.normal_()
    graph.replay()
    layer.router.set_fused_gate_backends([])
    torch.testing.assert_close(captured, run())


@pytest.mark.skipif(
    not current_platform.has_device_capability(90),
    reason="DeepSeek V4 requires SM90 or newer",
)
@pytest.mark.parametrize(
    "native_mega_moe",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not (
                    current_platform.is_device_capability(90)
                    or current_platform.is_device_capability_family(100)
                ),
                reason="Native MegaMoE experts require SM90 or SM100",
            ),
        ),
    ],
)
@pytest.mark.parametrize("model_version", ["v4", "v41"])
def test_fused_gate_backend_llm(
    tmp_path, vllm_runner, monkeypatch, native_mega_moe, model_version
):
    """A registered gate's forward preserves LLM greedy tokens and logprobs."""
    from transformers import DeepseekV4Config

    from vllm import SamplingParams

    config = DeepseekV4Config(
        architectures=["DeepseekV4ForCausalLM"],
        hidden_size=256,
        num_hidden_layers=1,
        n_routed_experts=8,
        num_experts_per_tok=2,
        num_hash_layers=0,
        n_shared_experts=1,
        moe_intermediate_size=256,
        hidden_act="silu",
        swiglu_limit=10.0,
        norm_topk_prob=True,
        scoring_func="sqrtsoftplus",
        topk_method="noaux_tc",
        routed_scaling_factor=1.5,
        hc_mult=4,
        hc_eps=1e-5,
        rms_norm_eps=1e-5,
        index_topk=4,
        head_dim=512,
        num_attention_heads=4,
        vocab_size=256,
        n_mtp_layers=0,
        layer_types=["sliding_attention"],
        q_lora_rank=128,
        o_lora_rank=64,
        qk_rope_head_dim=64,
        o_groups=1,
        sliding_window=128,
        hc_sinkhorn_iters=1,
        max_position_embeddings=128,
    )
    if model_version == "v41":
        from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

        text_config = config.to_dict()
        text_config.pop("mlp_layer_types", None)
        text_config.update(
            compress_ratios=[2],
            kv_source_layer_ids=[0],
            index_source_layer_ids=[0],
            index_n_heads=32,
        )
        config = DeepseekV41Config(
            text_config=text_config,
            architectures=["DeepseekV41ForCausalLM"],
        )
    config.save_pretrained(tmp_path)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        limit_mm_per_prompt={"image": 0},
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=128,
        block_size=64 if model_version == "v41" else 256,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        gpu_memory_utilization=0.1,
        kv_cache_memory_bytes=16 * 1024 * 1024,
        distributed_executor_backend="uni",
        kernel_config={
            "moe_backend": "deep_gemm_mega_moe" if native_mega_moe else "auto"
        },
        enable_expert_parallel=native_mega_moe,
    ) as runner:
        prompts = [{"prompt_token_ids": [3, 4, 5, 6]}]
        params = SamplingParams(
            temperature=0,
            max_tokens=3,
            logprobs=5,
            ignore_eos=True,
            detokenize=False,
        )
        baseline = runner.llm.generate(prompts, params, use_tqdm=False)

        def start_profile(worker):
            num_routers = 0
            for layer in worker.model_runner.get_model().modules():
                router = getattr(layer, "router", None)
                if isinstance(router, FusedGateRouter):
                    router.set_fused_gate_backends([TorchGateBackend()])
                    num_routers += 1
            worker.fused_gate_profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            )
            worker.fused_gate_profiler.start()
            return num_routers

        def stop_profile(worker):
            worker.fused_gate_profiler.stop()
            return any(
                event.key == "test_fused_gate_forward"
                for event in worker.fused_gate_profiler.key_averages()
            )

        assert all(runner.collective_rpc(start_profile))
        actual = runner.llm.generate(prompts, params, use_tqdm=False)
        assert all(runner.collective_rpc(stop_profile))
        old, new = baseline[0].outputs[0], actual[0].outputs[0]
        assert old.token_ids == new.token_ids
        for token, old_probs, new_probs in zip(
            old.token_ids, old.logprobs, new.logprobs
        ):
            assert new_probs[token].logprob == pytest.approx(
                old_probs[token].logprob, abs=1e-5
            )


if has_mori():
    BACKENDS += ["mori_high_throughput", "mori_low_latency", "mori"]

if has_flashinfer_nvlink_two_sided():
    BACKENDS += ["flashinfer_nvlink_two_sided"]

if has_flashinfer_nvlink_one_sided():
    BACKENDS += ["flashinfer_nvlink_one_sided"]

if has_deep_ep():
    BACKENDS += ["deepep_high_throughput", "deepep_low_latency"]

if has_nixl_ep():
    BACKENDS += ["nixl_ep"]

DEEPEP_BACKENDS = {"deepep_high_throughput", "deepep_low_latency"}

# These tests run on one node, where NVSHMEM reaches peers over NVLink, so
# keep it off the NICs to avoid depending on IB setup on shared CI hosts.
DEEPEP_SINGLE_NODE_NVSHMEM_ENV = {
    "NVSHMEM_REMOTE_TRANSPORT": "none",
    # DeepEP forces IBGDA on, so also hide the NICs from it.
    "NVSHMEM_HCA_LIST": "none",
}
MORI_BACKENDS = {"mori_high_throughput", "mori_low_latency", "mori"}

QUANT_METHODS = [
    None,
    "fp8",
    "fp8_blocked",
    "modelopt_fp8",
    "modelopt_fp4",
]

# Which quantization methods each backend supports.
# fmt: off
BACKEND_SUPPORTED_QUANTS: dict[str, set[str | None]] = {
    "allgather_reducescatter":     {None,         "fp8", "modelopt_fp8", "modelopt_fp4"}, # noqa: E501
    "mori_high_throughput":        {None,         "fp8", "modelopt_fp8"},
    "mori_low_latency":            {None,         "fp8", "modelopt_fp8"},
    # Pinned to EPv2, which rejects per-tensor FP8 activations.
    "mori":                        {None, "fp8_blocked"},
    "flashinfer_nvlink_two_sided": {None, "fp8_blocked",                 "modelopt_fp4"}, # noqa: E501
    "flashinfer_nvlink_one_sided": {None, "fp8_blocked",                 "modelopt_fp4"}, # noqa: E501
    "deepep_low_latency":          {None, "fp8_blocked",                 "modelopt_fp4"}, # noqa: E501
    "deepep_high_throughput":      {None, "fp8_blocked", "modelopt_fp8", "modelopt_fp4"}, # noqa: E501
    "nixl_ep":                     {None, "fp8_blocked", "modelopt_fp8"},
}

# Map from backend -> (DP/EP support, DP support, TP support, SP support)
BACKEND_EP_DP_TP_SUPPORT: dict[str, tuple[bool, bool, bool, bool]] = {
    "allgather_reducescatter":     (True,  True,  True,  True),
    "mori_high_throughput":        (True, False, False,  True),
    "mori_low_latency":            (True, False, False,  True),
    "mori":                        (True, False, False,  True),
    "flashinfer_nvlink_two_sided": (False, True, False, False),
    "flashinfer_nvlink_one_sided": (True,  True, False, False),
    "deepep_low_latency":          (True, False, False,  True),
    "deepep_high_throughput":      (True, False, False,  True),
    "nixl_ep":                     (True, False, False,  True),
}
# fmt: on

# Which quantization methods support EPLB.
# ModelOptFp8MoEMethod inherits supports_eplb=False from FusedMoEMethodBase.
# TODO: double check modelopt fp8
# modelopt_fp4 excluded: get_expert_weights() can't handle NvFP4 packed format.
EPLB_SUPPORTED_QUANTS: list[str | None] = [None, "fp8"]

# Which backends support EPLB.
# deepep backends fail in get_expert_weights / rearrange_expert_weights_inplace.
# TODO(bnell): check this
EPLB_SUPPORTED_BACKENDS: list[str] = ["allgather_reducescatter"]


def mock_normalize_e4m3fn_to_e4m3fnuz(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
):
    return weight, weight_scale, input_scale


# Needed since weights will already be in e4m3fnuz format on platforms that
# use the fnuz fp8 format and the normalize_e4m3fn_to_e4m3fnuz() function
# is not being tested here.
# NOTE: The weights are quantized by moe_quantize_weights_2d in
# _quantize_fp8_halves.
# NOTE: Pass monkeypatch in the pytest process so the mock is undone after the
# test. Spawned workers exit afterwards and patch without it.
def override_normalize_e4m3fn_to_e4m3fnuz(
    monkeypatch: pytest.MonkeyPatch | None = None,
):
    patch = setattr if monkeypatch is None else monkeypatch.setattr
    for module in (
        vllm.model_executor.layers.quantization.utils.w8a8_utils,
        vllm.model_executor.layers.quantization.fp8,
    ):
        patch(module, "normalize_e4m3fn_to_e4m3fnuz", mock_normalize_e4m3fn_to_e4m3fnuz)


def sp_wrapper(
    fn: Callable | MoERunner, is_sequence_parallel: bool | None = None
) -> Callable:
    """Wrapper to handle sequence parallelism chunking and gathering.

    For SP with EP:
    - The TP group is created with the original tensor_parallel_size (e.g., 2)
    - get_tp_group() has the correct world_size for SP operations
    - sequence_parallel_chunk() uses get_tensor_model_parallel_world_size()
    - tensor_model_parallel_all_gather() uses get_tp_group()
    - Both should work correctly even when EP is enabled
    """
    if isinstance(fn, MoERunner):
        assert is_sequence_parallel is None
        is_sequence_parallel = fn.moe_config.moe_parallel_config.is_sequence_parallel
    else:
        assert is_sequence_parallel is not None

    if is_sequence_parallel:

        def wrapper(
            hidden_states: torch.Tensor,
            router_logits: torch.Tensor,
        ) -> torch.Tensor:
            # Split sequence across TP ranks
            # Both hidden_states and router_logits have [num_tokens, ...] shape
            hidden_states = sequence_parallel_chunk(hidden_states)
            router_logits = sequence_parallel_chunk(router_logits)
            # Run MoE on local chunk
            result = fn(hidden_states, router_logits)
            # Gather results from all TP ranks
            result = tensor_model_parallel_all_gather(result, 0)
            # Remove any padding added by SP.
            return result[: hidden_states.shape[0]]

        return wrapper
    return fn


def maybe_roundup_layer_hidden_size(
    hidden_size: int,
    act_dtype: torch.dtype,
    backend: str | None,
) -> int:
    """Given layer hidden size and MoE configurations, round up hidden_size
    if necessary.

    Args:
        hidden_size: Layer hidden-size
        act_dtype: Data type of the layer activations.
        moe_parallel_config: Fused MoE parallelization strategy configuration.

    Return:
        Rounded up hidden_size if rounding up is required based on the configs
        and all2all backend.
        Original hidden size otherwise.

    """
    if backend == "deepep_high_throughput":
        from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ht import (
            DeepEPHTPrepareAndFinalize,
        )

        hidden_size = DeepEPHTPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size, act_dtype
        )

    if backend == "deepep_low_latency":
        from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ll import (
            DeepEPLLPrepareAndFinalize,
        )

        hidden_size = DeepEPLLPrepareAndFinalize.maybe_roundup_layer_hidden_size(
            hidden_size
        )

    return hidden_size


def chunk_by_rank(
    t: torch.Tensor,
    r: int,
    w: int,
    dim: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    chunk = cdiv(t.shape[dim], w)
    t = t.narrow(dim, r * chunk, chunk)
    if device is not None:
        t = t.to(device)
    return t


def tp_chunk_gate_up(
    w: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    dim: int,
    device: torch.device | int | None = None,
) -> torch.Tensor:
    """TP-chunk a combined [gate; up] weight, splitting each half separately
    so every rank gets a portion of both gate and up."""
    half = w.shape[dim] // 2
    gate = chunk_by_rank(
        w.narrow(dim, 0, half), tp_rank, tp_size, dim=dim, device=device
    )
    up = chunk_by_rank(
        w.narrow(dim, half, half), tp_rank, tp_size, dim=dim, device=device
    )
    return torch.cat([gate, up], dim=dim)


@dataclass(slots=True)
class MoETestConfig:
    m: int
    n: int
    k: int
    num_experts: int
    top_k: int
    in_dtype: torch.dtype
    quantization: str | None
    use_shared_experts: bool
    use_gate: bool
    use_routed_input_transform: bool
    enable_eplb: bool = False
    backend: str | None = None
    ep_size: int = 1
    dp_size: int = 1
    tp_size: int = 1

    @property
    def is_sequence_parallel(self) -> bool:
        # Sequence parallelism: EP enabled + TP dimension used for sequence splitting
        # In test config: ep_size represents total expert parallel size
        # tp_size represents the original TP dimension (becomes sp_size in MoERunner)
        # dp_size represents data parallel size
        # For SP: we need EP enabled (ep_size > 1) and sequence splitting (tp_size > 1)
        return self.ep_size > 1 and self.tp_size > 1

    # TODO: add more error messages
    def id(self) -> str:
        def proc(s: str) -> str:
            return s.removeprefix("torch.")

        id_str = "-".join([proc(str(f)) for f in astuple(self)])
        return f"[{id_str}]"

    # TODO: add more error messages
    @staticmethod
    def from_id(id: str) -> "MoETestConfig":
        id = id[1:-1]
        str_values = id.split("-")

        def convert(v: str, ty):
            if isinstance(ty, types.UnionType):
                sub_ty = list(get_args(ty))
                assert len(sub_ty) == 2 and types.NoneType in sub_ty
                sub_ty.remove(types.NoneType)
                return sub_ty[0](v) if v != "None" else None
            elif ty is torch.dtype:
                ty_val = getattr(torch, v, None)
                assert isinstance(ty_val, torch.dtype)
                return ty_val
            elif ty is bool:
                return v == "True"
            else:
                return ty(v)

        values = tuple(
            [convert(v, f.type) for v, f in zip(str_values, fields(MoETestConfig))]
        )
        return MoETestConfig(*values)


def _group_configs_by_buffer_requirements(
    test_configs: list[MoETestConfig],
) -> list[list[MoETestConfig]]:
    """Group configs that can share one persistent all-to-all buffer."""
    groups: dict[tuple[int, int, int], list[MoETestConfig]] = {}
    for test_config in test_configs:
        # max_num_tokens and the remaining buffer arguments are fixed for one
        # outer pytest item. These are the arguments that can vary here.
        hidden_size = (
            test_config.k // 2
            if test_config.use_routed_input_transform
            else test_config.k
        )
        buffer_key = (
            hidden_size,
            test_config.ep_size,
            test_config.num_experts,
        )
        groups.setdefault(buffer_key, []).append(test_config)
    return list(groups.values())


@pytest.mark.cpu_test
@pytest.mark.parametrize("backend", ["deepep_low_latency", "nixl_ep"])
def test_group_configs_by_buffer_requirements(backend):
    config_a = MoETestConfig(
        1,
        128,
        2048,
        8,
        2,
        torch.bfloat16,
        None,
        False,
        False,
        False,
        backend=backend,
        ep_size=2,
        dp_size=2,
    )
    config_b = replace(config_a, num_experts=64)
    config_a_later = replace(config_a, m=32)
    config_c = replace(config_a, k=4096)
    config_d = replace(config_a, ep_size=4, dp_size=4)
    config_latent = replace(
        config_a, use_shared_experts=True, use_routed_input_transform=True
    )

    assert _group_configs_by_buffer_requirements(
        [config_a, config_b, config_a_later, config_c, config_d, config_latent]
    ) == [
        [config_a, config_a_later],
        [config_b],
        [config_c],
        [config_d],
        [config_latent],
    ]
    assert _group_configs_by_buffer_requirements([]) == []


def generate_valid_test_configs(
    backend: str,
    ep_size: int,
    dp_size: int,
    tp_size: int,
    enable_eplb: bool,
    verbosity: int = 0,
) -> list[MoETestConfig]:
    configs: list[MoETestConfig] = []

    for (
        shape,
        num_experts,
        top_k,
        quantization,
        use_shared_experts,
        use_gate,
        use_routed_input_transform,
    ) in product(
        SHAPE_COMBOS,
        NUM_EXPERTS,
        TOP_KS,
        QUANT_METHODS,
        [False, True],  # shared
        [False, True],  # gate
        [False, True],  # routed input exform
    ):
        config = MoETestConfig(
            shape[0],  # m
            shape[1],  # n
            shape[2],  # k
            num_experts,
            top_k,
            torch.bfloat16,
            quantization,
            use_shared_experts,
            use_gate,
            use_routed_input_transform,
            enable_eplb,
            backend,
            ep_size,
            dp_size,
            tp_size,
        )

        valid, reason = is_valid_config(config)
        if valid:
            configs.append(config)
        elif verbosity > 1:
            print(f"Skipping invalid config {config} - {reason}")

    return configs


@functools.cache
def visible_devices_have_peer_access(world_size: int) -> bool:
    if not current_platform.is_cuda():
        return True

    try:
        return all(
            gpu_p2p_access_check(src, dst)
            for src in range(world_size)
            for dst in range(world_size)
            if src != dst
        )
    except RuntimeError:
        return False


# TODO: break this up into sections
def is_valid_config(config: MoETestConfig) -> tuple[bool, str | None]:
    # routed_input_transform only makes sense with shared_experts (latent MoE)
    # TODO: not sure this is true
    if config.use_routed_input_transform and not config.use_shared_experts:
        return False, "routed_input_transform requires shared_experts"

    # TODO: disable for now
    if config.use_routed_input_transform and config.enable_eplb:
        return False, "routed_input_transform not supported with EPLB."

    # TODO: disable for now
    if config.use_routed_input_transform and config.use_gate:
        return (
            False,
            (
                "routed_input_transform not supported with gate because of "
                "padding problems"
            ),
        )

    # TODO: disable for now
    if config.use_routed_input_transform and config.backend in [
        "deepep_low_latency",
        "deepep_high_throughput",
    ]:
        return (
            False,
            (
                "routed_input_transform not supported with DeepEP backends because "
                "of padding problems"
            ),
        )

    # routed_input_transform + quantization + high hidden dimensions
    # TODO: Disable >= 2048 for now due to insane errors.
    if (
        config.use_routed_input_transform
        and config.quantization is not None
        and config.k >= 2048
    ):
        return (
            False,
            (
                "routed_input_transform + quantization + higher hidden dimensions "
                "leads to large differences."
            ),
        )

    # Skip modelopt_fp4 if not on B100+ (compute capability 10.0+) or gfx950.
    if config.quantization == "modelopt_fp4" and not (
        (current_platform.is_rocm() and on_gfx950())
        or current_platform.has_device_capability(100)
    ):
        return False, "modelopt_fp4 requires native NVFP4 or emulation"

    # Skip flashinfer_nvlink if not on H100+ (compute capability 10.0+)
    if (
        config.backend is not None
        and config.backend.startswith("flashinfer_nvlink")
        and not current_platform.has_device_capability(90)
    ):
        return False, "flashinfer_nvlink needs H100+ GPUs"

    # Backend-specific checks
    if config.backend is not None:
        supported_quants = BACKEND_SUPPORTED_QUANTS.get(config.backend)
        if supported_quants is not None and config.quantization not in supported_quants:
            return (
                False,
                f"{config.backend} does not support quantization={config.quantization}",
            )

        if (
            on_gfx950()
            and config.backend == "deepep_low_latency"
            and config.quantization == "modelopt_fp4"
        ):
            return (
                False,
                (
                    "DeepEP low latency requires a batched NVFP4 MoE backend, "
                    "which is not available on gfx950."
                ),
            )

        if config.backend in MORI_BACKENDS:
            if os.environ.get("VLLM_TEST_ENABLE_MORI_MOE_LAYER") != "1":
                return False, "mori MoE layer matrix is opt-in"

            from vllm._aiter_ops import rocm_aiter_ops

            if not rocm_aiter_ops.is_fused_moe_enabled():
                return False, "mori requires AITER fused MoE"
            if rocm_aiter_ops.is_fusion_moe_shared_experts_enabled():
                return False, "mori does not support AITER shared expert fusion"

        if config.backend == "deepep_low_latency":
            from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ll import (  # noqa: E501
                DeepEPLLPrepareAndFinalize,
            )

            if config.k not in DeepEPLLPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES:
                return (
                    False,
                    f"Skipping unsupported K {config.k} in {config.backend} w/o EP.",
                )

        if config.backend == "nixl_ep":
            from vllm.model_executor.layers.fused_moe.prepare_finalize.nixl_ep import (  # noqa: E501
                NixlEPPrepareAndFinalize,
            )

            if config.k not in NixlEPPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES:
                return (
                    False,
                    f"Skipping unsupported K {config.k} in {config.backend} w/o EP.",
                )

    if config.backend is not None:
        supports_ep_dp, supports_dp, supports_tp, supports_sp = (
            BACKEND_EP_DP_TP_SUPPORT[config.backend]
        )

        if config.tp_size > 1 and not supports_tp and not config.is_sequence_parallel:
            return False, f"{config.backend} does not support TP."

        if config.dp_size > 1 and config.ep_size == 1 and not supports_dp:
            return False, f"{config.backend} does not support DP."

        if config.dp_size > 1 and config.ep_size > 1 and not supports_ep_dp:
            return False, f"{config.backend} does not support EP/DP."

        if config.is_sequence_parallel and not supports_sp:
            return False, f"{config.backend} does not support SP."
    else:
        if config.tp_size > 1 or config.ep_size > 1 or config.dp_size > 1:
            return False, "An all2all backend is required for parallelism."

    # Sequence parallelism specific validations
    if config.is_sequence_parallel:
        if config.ep_size == 1:
            return False, "Sequence parallelism requires EP to be enabled (ep_size > 1)"

        if config.tp_size == 1:
            return (
                False,
                "Sequence parallelism requires tp_size > 1 for sequence splitting",
            )

        # SP is essentially EP + sequence splitting
        # Verify the relationship: ep_size should equal dp_size * tp_size
        # (when pcp_size=1).
        expected_ep_size = config.dp_size * config.tp_size
        if config.ep_size != expected_ep_size:
            return False, (
                f"For sequence parallelism: ep_size ({config.ep_size}) should equal "
                f"dp_size * tp_size ({expected_ep_size})"
            )

    if config.enable_eplb:
        if config.ep_size == 1:
            return False, "EPLB requires EP."

        if config.quantization not in EPLB_SUPPORTED_QUANTS:
            return False, f"EPLB not supported with {config.quantization} quantization."

        if config.backend not in EPLB_SUPPORTED_BACKENDS:
            return False, f"EPLB not supported with {config.backend}."

        if config.num_experts % config.dp_size != 0:
            return False, "EPLB requires num_experts divisible by ep_size"

    return True, None


def chunk_scales(
    t: torch.Tensor | None,
    start: int,
    end: int,
    device: torch.device | None = None,
) -> torch.Tensor | None:
    if t is not None and t.numel() > 1:
        t = t[start:end]

    if t is not None and device is not None:
        t = t.to(device)

    return t


@dataclass(slots=True)
class QuantizedWeights:
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    w13_weight_scale: torch.Tensor | None = None
    w2_weight_scale: torch.Tensor | None = None
    w13_weight_scale_2: torch.Tensor | None = None
    w2_weight_scale_2: torch.Tensor | None = None
    w13_input_scale: torch.Tensor | None = None
    w2_input_scale: torch.Tensor | None = None


def _quantize_fp8_halves(
    w1: torch.Tensor,
    w2: torch.Tensor,
    block_shape: list[int] | None = None,
) -> QuantizedWeights:
    """Quantize w13 gate/up halves separately to FP8, producing per-shard scales."""
    half = w1.shape[1] // 2
    w1q_a, w1s_a, _ = moe_quantize_weights(
        w1[:, :half, :],
        None,
        fp8_dtype,
        False,
        block_shape,
    )
    w1q_b, w1s_b, _ = moe_quantize_weights(
        w1[:, half:, :],
        None,
        fp8_dtype,
        False,
        block_shape,
    )
    assert w1s_a is not None and w1s_b is not None

    w2q, w2s, _ = moe_quantize_weights(w2, None, fp8_dtype, False, block_shape)
    assert w2s is not None

    if block_shape is not None:
        # Blocked quantization: scales have shape (E, n_tiles, k_tiles)
        # Concatenate gate and up scales along the n_tiles dimension (dim=1)
        # to match the concatenation of gate and up weights
        w13_weight_scale = torch.cat([w1s_a, w1s_b], dim=1)
        # w2 scales keep their blocked shape (E, k_tiles, n_tiles)
        w2_weight_scale = w2s
    else:
        # Non-blocked quantization: scales have shape (E, 1, 1)
        # Each w1s_x is (E, 1, 1) -> reshape to (E, 1), cat to (E, 2)
        w13_weight_scale = torch.cat([w1s_a.view(-1, 1), w1s_b.view(-1, 1)], dim=1)
        # w2s is (E, 1, 1) -> reshape to (E,)
        w2_weight_scale = w2s.view(-1)

    return QuantizedWeights(
        w13_weight=torch.cat([w1q_a, w1q_b], dim=1),
        w2_weight=w2q,
        w13_weight_scale=w13_weight_scale,
        w2_weight_scale=w2_weight_scale,
    )


def make_quant_config(
    quantization: str | None,
    w1: torch.Tensor,
    w2: torch.Tensor,
    num_experts: int,
) -> tuple[QuantizationConfig | None, QuantizedWeights]:
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    if quantization is None:
        return None, QuantizedWeights(w13_weight=w1, w2_weight=w2)

    if quantization == "fp8":
        return Fp8Config(), _quantize_fp8_halves(w1, w2)

    if quantization == "fp8_blocked":
        block_shape = [128, 128]
        return Fp8Config(weight_block_size=block_shape), _quantize_fp8_halves(
            w1, w2, block_shape
        )

    if quantization == "modelopt_fp8":
        qw = _quantize_fp8_halves(w1, w2)
        # why?
        qw.w13_input_scale = torch.ones(
            num_experts, dtype=torch.float32, device=w1.device
        )
        # why?
        qw.w2_input_scale = torch.ones(
            num_experts, dtype=torch.float32, device=w2.device
        )
        quant_config = ModelOptFp8Config(
            quant_method="FP8",
            is_checkpoint_fp8_serialized=True,
            kv_cache_quant_method=None,
            exclude_modules=[],
        )
        return quant_config, qw

    if quantization == "modelopt_fp4":
        # Quantize full w13 at once so both gate/up halves share the same
        # global scale per expert.  process_weights_after_loading uses
        # w13_weight_scale_2[:, 0] for the entire tensor, so the two shard
        # scales must match.
        w1q, w1s, w1gs = moe_quantize_weights(w1, None, "nvfp4", False, None)
        assert w1s is not None and w1gs is not None

        w2q, w2s, w2gs = moe_quantize_weights(w2, None, "nvfp4", False, None)
        assert w2s is not None and w2gs is not None

        qw = QuantizedWeights(
            w13_weight=w1q,
            w2_weight=w2q,
            w13_weight_scale=w1s,
            w2_weight_scale=w2s,
            # weight_scale_2 = 1/w_gs: the kernel computes
            # g_alphas = a_scale * w_scale_2, and correct dequant needs 1/w_gs.
            # Expand per-expert scalar to (E, 2) for the two shards.
            w13_weight_scale_2=(1.0 / w1gs).unsqueeze(1).expand(-1, 2).contiguous(),
            w2_weight_scale_2=1.0 / w2gs,
            w13_input_scale=torch.ones(
                (num_experts, 2), dtype=torch.float32, device=w1.device
            ),
            w2_input_scale=torch.ones(
                num_experts, dtype=torch.float32, device=w2.device
            ),
        )
        quant_config = ModelOptNvFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=None,
            exclude_modules=[],
        )
        return quant_config, qw

    raise NotImplementedError(f"Unsupported quantization: {quantization}")


@dataclass(slots=True)
class SharedExpertsConfig:
    w1: torch.Tensor
    w2: torch.Tensor
    w1_s: torch.Tensor | None = None
    w2_s: torch.Tensor | None = None
    quant_dtype: torch.dtype | str | None = None


@dataclass(slots=True)
class MoETestData:
    """Container for MOE test data and transforms."""

    w1: torch.Tensor
    w2: torch.Tensor
    hidden_states: torch.Tensor
    router_logits: torch.Tensor
    shared_experts_config: SharedExpertsConfig | None
    gate: torch.nn.Module | None
    routed_input_transform: torch.nn.Module | None
    routed_output_transform: torch.nn.Module | None
    routed_expert_hidden_size: int


class SimpleGate(torch.nn.Module):
    """Simple gate module for testing: computes router logits from hidden states."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        dtype: torch.dtype,
        device: str = "cuda",
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(num_experts, hidden_size, device=device, dtype=dtype) / 10
        )

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Returns (router_logits, None) to match expected signature."""
        router_logits = torch.nn.functional.linear(hidden_states, self.weight)
        return router_logits, None


class SimpleRoutedInputTransform(torch.nn.Module):
    """Simple linear transform for testing routed input transform
    (e.g., latent projection).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dtype: torch.dtype,
        device: str = "cuda",
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(out_features, in_features, device=device, dtype=dtype) / 10
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.weight)


def create_shared_experts_from_config(
    shared_experts_config: SharedExpertsConfig | None,
    in_dtype: torch.dtype,
    tp_size: int = 1,
    tp_rank: int = 0,
    is_sequence_parallel: bool = False,
    device: torch.device | str | None = "cuda",
) -> TestMLP | None:
    """Create TestMLP for shared experts from config.

    Args:
        shared_experts_config: Configuration for shared experts
        in_dtype: Output data type
        tp_size: Tensor parallel size (for weight chunking)
        tp_rank: Tensor parallel rank (for weight chunking)
        device: Device to move weights to (optional)

    Returns:
        TestMLP instance or None if config is None

    """
    if shared_experts_config is None:
        return None

    s_w1 = shared_experts_config.w1
    s_w2 = shared_experts_config.w2

    # Apply TP chunking if needed
    if tp_size > 1 and not is_sequence_parallel:
        s_w1 = tp_chunk_gate_up(s_w1, tp_rank, tp_size, dim=1, device=device)
        s_w2 = chunk_by_rank(s_w2, tp_rank, tp_size, dim=0, device=device)
    else:
        s_w1 = s_w1.to(device)
        s_w2 = s_w2.to(device)

    return TestMLP(w1=s_w1, w2=s_w2, out_dtype=in_dtype)


# Make version that takes a MoETestConfig?
def setup_moe_test_data(
    m: int,
    k: int,
    n: int,
    num_experts: int,
    in_dtype: torch.dtype,
    use_shared_experts: bool,
    use_gate: bool,
    use_routed_input_transform: bool,
    backend: str | None,
    device: str = "cuda",
) -> MoETestData:
    """Setup test data and transforms for MOE tests.

    Args:
        m: Number of tokens
        k: Hidden size
        n: Intermediate size
        num_experts: Number of experts
        in_dtype: Data type for tensors
        use_shared_experts: Whether to create shared experts config
        use_gate: Whether to create gate module
        use_routed_input_transform: Whether to create routed input/output transforms
        device: Device to create tensors on ("cuda" or "cpu")

    Returns:
        MoETestData containing all test data and transforms

    """
    # For latent MoE: latent_size = k // 2
    latent_size = k // 2

    # k = maybe_roundup_layer_hidden_size(k, in_dtype, backend)
    # latent_size = maybe_roundup_layer_hidden_size(latent_size, in_dtype, backend)

    # Determine dimensions for routed experts (may be transformed)
    # For latent MoE, routed experts operate entirely in latent space
    # (k//2). The routed_output_transform then projects back to k before
    # adding with shared experts.
    # w1: (E, 2*N, latent_size) - input latent_size
    # w2: (E, latent_size, N) - output latent_size (fused_experts returns
    # same shape as input)
    routed_expert_hidden_size = latent_size if use_routed_input_transform else k

    # Create expert weights
    (w1, _, _, _), (w2, _, _, _) = make_test_weights(
        num_experts,
        n,
        routed_expert_hidden_size,  # Both w1 input and w2 output use latent_size
        in_dtype=in_dtype,
    )

    # Create shared experts config if needed
    if use_shared_experts:
        shared_experts_config = SharedExpertsConfig(
            w1=torch.randn((k, n * 2), device=device, dtype=in_dtype) / 15,
            w2=torch.randn((n, k), device=device, dtype=in_dtype) / 15,
        )
    else:
        shared_experts_config = None

    # Create routed input transform if needed
    routed_input_transform = (
        SimpleRoutedInputTransform(k, latent_size, in_dtype, device=device)
        if use_routed_input_transform
        else None
    )

    # Create gate if needed
    # Note: gate is called AFTER routed_input_transform, so it should expect
    # the transformed dimension (latent_size) when routed_input_transform is used
    gate_input_dim = latent_size if use_routed_input_transform else k
    gate = (
        SimpleGate(gate_input_dim, num_experts, in_dtype, device=device)
        if use_gate
        else None
    )

    # Create routed output transform if needed (projects latent space back to original)
    routed_output_transform = (
        SimpleRoutedInputTransform(latent_size, k, in_dtype, device=device)
        if use_routed_input_transform
        else None
    )

    # Create test inputs
    hidden_states = torch.randn((m, k), device=device, dtype=in_dtype) / 10
    router_logits = torch.randn((m, num_experts), device=device, dtype=in_dtype)

    return MoETestData(
        w1=w1,
        w2=w2,
        hidden_states=hidden_states,
        router_logits=router_logits,
        shared_experts_config=shared_experts_config,
        gate=gate,
        routed_input_transform=routed_input_transform,
        routed_output_transform=routed_output_transform,
        routed_expert_hidden_size=routed_expert_hidden_size,
    )


def make_fused_moe_layer(
    quantization: str | None,
    use_ep: bool,
    hidden_size: int,
    intermediate_size: int,
    in_dtype: torch.dtype,
    tp_size: int,
    ep_size: int,
    dp_size: int,
    w1: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    global_num_experts: int,
    renormalize: bool = False,
    shared_experts: torch.nn.Module | None = None,
    use_grouped_topk: bool = False,
    topk_group: int | None = None,
    num_expert_group: int | None = None,
    custom_routing_function: Callable | None = None,
    scoring_func: str = "softmax",
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
    apply_router_weight_on_input: bool = False,
    activation: str = "silu",
    indices_type: torch.dtype | None = None,
    expert_map: torch.Tensor | None = None,
    enable_eplb: bool = False,
    expert_load_view: torch.Tensor | None = None,
    logical_to_physical_map: torch.Tensor | None = None,
    logical_replica_count: torch.Tensor | None = None,
    num_redundant_experts: int = 0,
    has_bias: bool = False,
    gate: torch.nn.Module | None = None,
    routed_input_transform: torch.nn.Module | None = None,
    routed_output_transform: torch.nn.Module | None = None,
    pcp_size: int | None = 1,
    is_sequence_parallel: bool = False,
) -> MoERunner:
    quant_config, qw = make_quant_config(quantization, w1, w2, global_num_experts)

    kwargs = dict()
    kwargs["shared_experts"] = shared_experts

    # Add gate and routed_input_transform if provided
    if gate is not None:
        kwargs["gate"] = gate

    if routed_input_transform is not None:
        kwargs["routed_input_transform"] = routed_input_transform
        kwargs["routed_output_transform"] = routed_output_transform

    layer = FusedMoEFactory(
        num_experts=global_num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        params_dtype=in_dtype,
        renormalize=renormalize,
        use_grouped_topk=use_grouped_topk,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        quant_config=quant_config,
        tp_size=tp_size,
        dp_size=dp_size,
        pcp_size=pcp_size,
        prefix="from_forward_context",
        custom_routing_function=custom_routing_function,
        scoring_func=scoring_func,
        routed_scaling_factor=routed_scaling_factor,
        e_score_correction_bias=e_score_correction_bias,
        apply_router_weight_on_input=apply_router_weight_on_input,
        activation=activation,
        enable_eplb=enable_eplb,
        num_redundant_experts=num_redundant_experts,
        has_bias=has_bias,
        is_sequence_parallel=is_sequence_parallel,
        **kwargs,
    )

    weight_scale_name = getattr(
        layer._quant_method, "weight_scale_name", "weight_scale"
    )

    for name, value in [
        ("w13_weight", qw.w13_weight),
        ("w2_weight", qw.w2_weight),
        (f"w13_{weight_scale_name}", qw.w13_weight_scale),
        (f"w2_{weight_scale_name}", qw.w2_weight_scale),
        ("w13_weight_scale_2", qw.w13_weight_scale_2),
        ("w2_weight_scale_2", qw.w2_weight_scale_2),
        ("w13_input_scale", qw.w13_input_scale),
        ("w2_input_scale", qw.w2_input_scale),
    ]:
        if value is not None:
            if quantization is None and name in ("w13_weight", "w2_weight"):
                param = layer.routed_experts.get_parameter(name)
                if param.shape != value.shape:
                    # Preserve backend-required hidden-size padding for latent MoE.
                    hidden_dim = 2 if name == "w13_weight" else 1
                    unpadded = param.narrow(hidden_dim, 0, value.size(hidden_dim))
                    assert unpadded.shape == value.shape
                    with torch.no_grad():
                        param.zero_()
                        unpadded.copy_(value)
                    continue
            layer.routed_experts.register_parameter(
                name, torch.nn.Parameter(value.clone(), requires_grad=False)
            )

    layer._quant_method.process_weights_after_loading(layer.routed_experts)

    return layer


def make_fake_moe_layer(
    w1: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    global_num_experts: int,
    in_dtype: torch.dtype,
    quantization: str | None,
    renormalize: bool = False,
    shared_experts_config: SharedExpertsConfig | None = None,
    use_grouped_topk: bool = False,
    topk_group: int | None = None,
    num_expert_group: int | None = None,
    custom_routing_function: Callable | None = None,
    scoring_func: str = "softmax",
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
    apply_router_weight_on_input: bool = False,
    activation: str = "silu",
    indices_type: torch.dtype | None = None,
    expert_map: torch.Tensor | None = None,
    expert_load_view: torch.Tensor | None = None,
    logical_to_physical_map: torch.Tensor | None = None,
    logical_replica_count: torch.Tensor | None = None,
    num_redundant_experts: int = 0,
    gate: torch.nn.Module | None = None,
    routed_input_transform: torch.nn.Module | None = None,
    routed_output_transform: torch.nn.Module | None = None,
    use_ep: bool = False,
    tp_size: int = 1,
    dp_size: int = 1,
    ep_size: int = 1,
    is_sequence_parallel: bool = False,
) -> Callable:
    quant_dtype = None
    activation = MoEActivation.from_str(activation)

    router = create_fused_moe_router(
        top_k=top_k,
        global_num_experts=global_num_experts,
        renormalize=renormalize,
        use_grouped_topk=use_grouped_topk,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        custom_routing_function=custom_routing_function,
        scoring_func=scoring_func,
        routed_scaling_factor=routed_scaling_factor,
        e_score_correction_bias=e_score_correction_bias,
        num_fused_shared_experts=0,  # TODO
    )

    if quant_dtype is not None:
        w1, w1_s, _ = moe_quantize_weights(w1, None, quant_dtype, False, None)
        w2, w2_s, _ = moe_quantize_weights(w2, None, quant_dtype, False, None)
    else:
        w1_s = None
        w2_s = None

    shared_experts = create_shared_experts_from_config(
        shared_experts_config,
        in_dtype,
    )

    quant_config = FusedMoEQuantConfig.make(
        quant_dtype,
        w1_scale=w1_s,
        w2_scale=w2_s,
    )

    def _moe(
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        # Save original hidden_states for shared experts (before transform)
        original_hidden_states = hidden_states

        # Apply routed input transform if provided
        if routed_input_transform is not None:
            hidden_states = routed_input_transform(hidden_states)

        # If gate provided, compute router_logits from hidden_states
        # Note: gate operates on transformed hidden_states (after
        # routed_input_transform)
        if gate is not None:
            router_logits, _ = gate(hidden_states)

        topk_weights, topk_ids = router.select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            topk_indices_dtype=indices_type,
        )

        # Shared experts use original (untransformed) hidden_states
        if shared_experts is not None:
            shared_output = shared_experts(original_hidden_states)
        else:
            shared_output = None

        # Routed experts use transformed hidden_states
        output = fused_experts(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            quant_config=quant_config,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
        )

        # Apply routed output transform if provided
        # (e.g., latent space -> original space)
        if routed_output_transform is not None:
            output = routed_output_transform(output)

        if shared_experts is not None:
            assert shared_output is not None
            output += shared_output

        # Apply TP/DP reduction if not already reduced
        # if (tp_size > 1 or dp_size > 1):
        #    output = tensor_model_parallel_all_reduce(output)

        return output

    return _moe


def _test_body_regular(
    moe_layer: MoERunner,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    vllm_config: VllmConfig,
    num_tokens: int,
    num_tokens_across_dp: torch.Tensor,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Regular MoE test body: compare layer output to baseline."""
    baseline_output = kwargs["baseline_output"]

    with set_forward_context(
        None,
        vllm_config,
        num_tokens=num_tokens,
        num_tokens_across_dp=num_tokens_across_dp,
    ):
        output = sp_wrapper(moe_layer)(hidden_states, router_logits)

    return baseline_output, output


def _test_body_eplb(
    moe_layer: MoERunner,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    vllm_config: VllmConfig,
    num_tokens: int,
    num_tokens_across_dp: torch.Tensor,
    cpu_group,
    in_dtype: torch.dtype,
    quantization: str | None,
    use_ep: bool,
    tp_size: int,
    ep_size: int,
    dp_size: int,
    w1: torch.Tensor,
    w2: torch.Tensor,
    num_experts: int,
    k: int,
    n: int,
    top_k: int,
    shared_experts,
    gate: torch.nn.Module | None,
    routed_input_transform: torch.nn.Module | None,
    routed_output_transform: torch.nn.Module | None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.accelerator.current_accelerator()

    is_sequence_parallel = moe_layer.moe_config.moe_parallel_config.is_sequence_parallel

    """EPLB test body: compare output before and after expert weight rearrangement."""
    # Get "before" output with original weight arrangement
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=num_tokens,
        num_tokens_across_dp=num_tokens_across_dp,
    ):
        output_before = sp_wrapper(moe_layer)(hidden_states, router_logits)

    # Create a fresh MoERunner layer with enable_eplb=True
    # Delete the original layer's registration so the constructor can
    # re-use the same "from_forward_context" prefix
    cc = vllm_config.compilation_config
    del cc.static_forward_context["from_forward_context"]
    cc.static_all_moe_layers.remove("from_forward_context")

    # Determine hidden size for MoE layer
    # When using routed_input_transform, experts operate in latent space
    hidden_size_for_layer = k // 2 if routed_input_transform is not None else k

    eplb_moe_layer = make_fused_moe_layer(
        quantization=quantization,
        use_ep=use_ep,
        hidden_size=hidden_size_for_layer,
        intermediate_size=n,
        in_dtype=in_dtype,
        tp_size=tp_size,
        ep_size=ep_size,
        dp_size=dp_size,
        w1=w1,
        w2=w2,
        top_k=top_k,
        global_num_experts=num_experts,
        shared_experts=shared_experts,
        enable_eplb=True,
        gate=gate,
        routed_input_transform=routed_input_transform,
        routed_output_transform=routed_output_transform,
        is_sequence_parallel=is_sequence_parallel,
    )

    # All ranks must generate the same permutation
    initial_indices = torch.arange(num_experts, dtype=torch.long)
    shuffled_indices = initial_indices[torch.randperm(num_experts)]

    expert_weights = [list(eplb_moe_layer.get_expert_weights())]

    expert_buffer = [torch.empty_like(w) for w in expert_weights[0]]
    assert vllm_config.parallel_config.eplb_config.communicator is not None, (
        "EPLB communicator backend must be set by ParallelConfig"
    )
    communicator = create_eplb_communicator(
        group_coordinator=get_eplb_group(),
        backend=vllm_config.parallel_config.eplb_config.communicator,
        expert_weights=expert_weights,
        expert_buffer=expert_buffer,
    )

    # Rearrange expert weights across EP ranks
    rearrange_expert_weights_inplace(
        old_global_expert_indices=initial_indices.unsqueeze(0),
        new_global_expert_indices=shuffled_indices.unsqueeze(0),
        expert_weights=expert_weights,
        expert_buffer=expert_buffer,
        ep_group=cpu_group,
        communicator=communicator,
    )

    # Build logical_to_physical_map from shuffled_indices
    # shuffled_indices[physical] = logical, we need the inverse
    logical_to_physical = torch.empty(num_experts, dtype=torch.int32, device=device)
    logical_to_physical[shuffled_indices.to(device)] = torch.arange(
        num_experts, dtype=torch.int32, device=device
    )

    eplb_moe_layer.set_eplb_state(
        moe_layer_idx=0,
        expert_load_view=torch.zeros(
            (1, num_experts),
            dtype=torch.int32,
            device=device,
        ),
        logical_to_physical_map=logical_to_physical.reshape(num_experts, 1).unsqueeze(
            0
        ),
        logical_replica_count=torch.ones(
            (1, num_experts),
            dtype=torch.int32,
            device=device,
        ),
    )

    assert eplb_moe_layer.router.eplb_state is not None
    eplb_moe_layer.router.eplb_state.should_record_tensor = torch.ones(
        (), dtype=torch.bool, device=device
    )
    eplb_moe_layer.router.eplb_state.num_unpadded_tokens_tensors = [
        torch.tensor(0, dtype=torch.int32, device=device)
    ]

    # Get "after" output with rearranged weights and EPLB routing
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=num_tokens,
        num_tokens_across_dp=num_tokens_across_dp,
    ):
        output_after = sp_wrapper(eplb_moe_layer)(hidden_states, router_logits)

    return output_before, output_after


# TODO: make this take a MoETestConfig
def _run_one_config(
    vllm_config: VllmConfig,
    ep_size: int,  # Expert parallel size (total across all ranks)
    dp_size: int,  # Data parallel size (number of DP groups)
    tp_size: int,  # Tensor parallel size OR sequence parallel size (when use_ep=True)
    dp_rank: int,  # Current rank in data parallel dimension
    tp_rank: int,  # Current rank in tensor/sequence parallel dimension
    is_sequence_parallel: bool,  # Whether to use sequence parallelism
    m: int,
    n: int,
    k: int,
    num_experts: int,
    top_k: int,
    quantization: str | None,
    backend: str | None,
    test_body_fn: Callable,
    use_shared_experts: bool,
    use_gate: bool,
    use_routed_input_transform: bool,
    input_scale: float = 1.0,
    **kwargs,
) -> None:
    """Generic test loop that sets up environment and delegates to test_body_fn.

    Parameter Interpretation:
    - When is_sequence_parallel=False (standard TP or EP):
      * ep_size: Number of expert parallel ranks (or 1 if no EP)
      * tp_size: Number of tensor parallel ranks (or 1 if no TP)
      * Weights are chunked by ep_size (experts) and tp_size (tensors)

    - When is_sequence_parallel=True (EP + sequence splitting):
      * ep_size: Number of expert parallel ranks (equals dp_size * tp_size)
      * tp_size: Number of ranks to split sequence across (becomes sp_size in
        MoERunner)
      * Weights are chunked by ep_size (experts) but NOT by tp_size
      * Input sequences are chunked by tp_size (via sp_wrapper)
    """
    try:
        set_random_seed(7)

        use_ep = ep_size > 1

        assert vllm_config.parallel_config.enable_expert_parallel == use_ep

        in_dtype = torch.bfloat16
        device = torch.accelerator.current_accelerator()

        if not is_workspace_manager_initialized():
            init_workspace_manager(device)

        # Create test data and transforms
        test_data = setup_moe_test_data(
            m=m,
            k=k,
            n=n,
            num_experts=num_experts,
            in_dtype=in_dtype,
            use_shared_experts=use_shared_experts,
            use_gate=use_gate,
            use_routed_input_transform=use_routed_input_transform,
            backend=backend,
            device=device,
        )

        # Extract data from test_data
        hidden_states = test_data.hidden_states
        if input_scale != 1.0:
            hidden_states = hidden_states * input_scale
        router_logits = test_data.router_logits
        w1 = test_data.w1
        w2 = test_data.w2
        shared_experts_config = test_data.shared_experts_config
        gate = test_data.gate
        routed_input_transform = test_data.routed_input_transform
        routed_output_transform = test_data.routed_output_transform
        activation = "silu"

        # Create baseline layer with FULL weights (no EP chunking)
        # Baseline represents the expected output using full model
        baseline_layer = make_fake_moe_layer(
            w1=w1,
            w2=w2,
            top_k=top_k,
            global_num_experts=num_experts,
            in_dtype=in_dtype,
            quantization=quantization,
            renormalize=False,
            shared_experts_config=shared_experts_config,
            gate=gate,
            routed_input_transform=routed_input_transform,
            routed_output_transform=routed_output_transform,
            use_ep=use_ep,
            tp_size=tp_size,
            ep_size=ep_size,
            dp_size=dp_size,
            activation=activation,
            is_sequence_parallel=is_sequence_parallel,
        )

        with set_current_vllm_config(vllm_config):
            # Compute baseline output with SP wrapper if needed
            # sp_wrapper handles sequence chunking/gathering for SP
            baseline_output = sp_wrapper(baseline_layer, is_sequence_parallel)(
                hidden_states, router_logits
            )

        del baseline_layer
        torch.accelerator.empty_cache()

        with set_current_vllm_config(vllm_config):
            # Chunk weights for EP BEFORE creating MoERunner.
            # MoERunner uses EP-chunked weights and handles reductions internally.
            if ep_size > 1:
                # Split experts across ranks (dimension 0 is the expert dimension)
                # When EP is enabled, use EP group rank and ep_size for chunking
                ep_rank = get_ep_group().rank_in_group
                w1 = chunk_by_rank(w1, ep_rank, ep_size, dim=0, device=device)
                w2 = chunk_by_rank(w2, ep_rank, ep_size, dim=0, device=device)

            # Chunk weights for TP (only if NOT doing sequence parallelism)
            # Sequence parallelism splits tokens/sequences, not weight tensors
            if tp_size > 1 and not is_sequence_parallel:
                w1 = tp_chunk_gate_up(w1, tp_rank, tp_size, dim=1, device=device)
                w2 = chunk_by_rank(w2, tp_rank, tp_size, dim=2, device=device)

            # Setup shared experts if needed
            # In SP mode, shared experts should NOT be TP-chunked (same as routed
            # experts).
            # tp_size is used for sequence splitting, not weight splitting
            shared_experts = create_shared_experts_from_config(
                shared_experts_config,
                in_dtype,
                tp_size,
                tp_rank,
                is_sequence_parallel,
                device,
            )

            # Determine hidden size for MoE layer
            # When using routed_input_transform, experts operate in latent space
            hidden_size_for_layer = k // 2 if routed_input_transform is not None else k

            # Create initial MoE layer
            moe_layer = make_fused_moe_layer(
                quantization=quantization,
                use_ep=use_ep,
                hidden_size=hidden_size_for_layer,
                intermediate_size=n,
                in_dtype=in_dtype,
                tp_size=tp_size,
                ep_size=ep_size,
                dp_size=dp_size,
                w1=w1,
                w2=w2,
                top_k=top_k,
                global_num_experts=num_experts,
                shared_experts=shared_experts,
                gate=gate,
                routed_input_transform=routed_input_transform,
                routed_output_transform=routed_output_transform,
                activation=activation,
                is_sequence_parallel=is_sequence_parallel,
            )

            num_tokens = m
            # num_tokens_across_dp should have one entry per DP group, not per
            # total rank.
            # When EP is enabled, dp_size represents the number of DP groups
            num_tokens_across_dp = torch.tensor(
                [num_tokens] * dp_size,
                device=device,
                dtype=torch.int,
            )

            # Call the test body function with all necessary context
            expected, actual = test_body_fn(
                moe_layer=moe_layer,
                hidden_states=hidden_states,
                router_logits=router_logits,
                vllm_config=vllm_config,
                num_tokens=num_tokens,
                num_tokens_across_dp=num_tokens_across_dp,
                in_dtype=in_dtype,
                quantization=quantization,
                use_ep=use_ep,
                tp_size=tp_size,
                ep_size=ep_size,
                dp_size=dp_size,
                w1=w1,
                w2=w2,
                num_experts=num_experts,
                k=k,
                n=n,
                m=m,
                top_k=top_k,
                shared_experts=shared_experts,
                gate=gate,
                routed_input_transform=routed_input_transform,
                routed_output_transform=routed_output_transform,
                baseline_output=baseline_output,
                **kwargs,
            )

        # Common tolerance logic
        # TODO: consider associating tolerances with quant methods.
        if quantization is None:
            if k >= 2048:
                atol, rtol = 7.6e-2, 7.6e-2
            else:
                atol, rtol = 3.5e-2, 3.5e-2
        elif quantization in ("fp8", "fp8_blocked", "modelopt_fp8"):
            atol, rtol = 6.5e-2, 6.5e-2
        elif quantization == "modelopt_fp4":
            if k >= 2048:
                atol = rtol = 1e-1 + (k * 1e-4)
            else:
                atol = rtol = 1e-1

            if backend == "allgather_reducescatter" and tp_size > 1:
                atol += 2e-1
                rtol += 2e-1
        else:
            atol, rtol = 6e-2, 6e-2

        torch.testing.assert_close(expected, actual, atol=atol, rtol=rtol)
    finally:
        torch.accelerator.synchronize()


# Test for non-parallel cases (world_size == 1) - backend doesn't matter
@pytest.mark.parametrize("m, n, k", SHAPE_COMBOS)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("top_k", TOP_KS)
@pytest.mark.parametrize("quantization", QUANT_METHODS)
@pytest.mark.parametrize("use_shared_experts", [False, True])
@pytest.mark.parametrize("use_gate", [False, True])
@pytest.mark.parametrize("use_routed_input_transform", [False, True])
def test_moe_layer_no_parallel(
    m: int,
    n: int,
    k: int,
    num_experts: int,
    top_k: int,
    quantization: str | None,
    use_shared_experts: bool,
    use_gate: bool,
    use_routed_input_transform: bool,
    monkeypatch,
):
    """Test MoE layer without parallelism (dp_size=1, tp_size=1, use_ep=False)."""
    if os.environ.get("VLLM_LOGGING_LEVEL") is None:
        monkeypatch.setenv("VLLM_LOGGING_LEVEL", "ERROR")

    # Needed since weights will already be in e4m3fnuz format and the
    # normalize_e4m3fn_to_e4m3fnuz() function is not being tested here.
    if current_platform.is_fp8_fnuz():
        override_normalize_e4m3fn_to_e4m3fnuz(monkeypatch)

    test_config = MoETestConfig(
        m,
        n,
        k,
        num_experts,
        top_k,
        torch.bfloat16,
        quantization,
        use_shared_experts,
        use_gate,
        use_routed_input_transform,
    )

    valid, reason = is_valid_config(test_config)
    if not valid:
        pytest.skip(reason)

    set_random_seed(7)

    parallel_config = ParallelConfig()
    compilation_config = CompilationConfig()
    compilation_config.pass_config.fuse_allreduce_rms = False

    vllm_config = VllmConfig(
        parallel_config=parallel_config, compilation_config=compilation_config
    )

    # Initialize distributed environment for single GPU
    _set_vllm_config(vllm_config, 1, rank=0, local_rank=0)

    _run_one_config(
        vllm_config,
        test_config.ep_size,
        test_config.dp_size,
        test_config.tp_size,
        0,
        0,
        False,
        test_config.m,
        test_config.n,
        test_config.k,
        test_config.num_experts,
        test_config.top_k,
        test_config.quantization,
        test_config.backend,
        _test_body_regular,
        use_shared_experts=test_config.use_shared_experts,
        use_gate=test_config.use_gate,
        use_routed_input_transform=test_config.use_routed_input_transform,
    )


def _test_body_config(test_config: MoETestConfig, cpu_group, **kwargs):
    if not test_config.enable_eplb:
        return _test_body_regular(**kwargs)
    else:
        return _test_body_eplb(**kwargs, cpu_group=cpu_group)


def _parallel_worker(
    pgi: ProcessGroupInfo,
    vllm_config: VllmConfig,
    cpu_group,
    test_configs: list[MoETestConfig],
    verbosity: int,
    failure_report_path: str | None = None,
    deep_ep_handle_keepalive: list[object] | None = None,
    **kwargs,
) -> None:
    set_random_seed(7)
    is_logging_rank = pgi.rank == 0

    total = 0
    passed = 0
    failed = 0
    failure_details = []

    dp_rank = vllm_config.parallel_config.data_parallel_rank

    if current_platform.is_fp8_fnuz():
        override_normalize_e4m3fn_to_e4m3fnuz()

    for test_config in test_configs:
        cc = vllm_config.compilation_config
        if "from_forward_context" in cc.static_forward_context:
            del cc.static_forward_context["from_forward_context"]
            cc.static_all_moe_layers.remove("from_forward_context")

        tp_rank = pgi.rank % test_config.tp_size

        if verbosity > 0 and is_logging_rank:
            print(f"subtest: {test_config.id()}", end="")

        local_failed = False
        local_error: str | None = None
        try:
            _run_one_config(
                vllm_config,
                test_config.ep_size,
                test_config.dp_size,
                test_config.tp_size,
                dp_rank,
                tp_rank,
                test_config.is_sequence_parallel,
                test_config.m,
                test_config.n,
                test_config.k,
                test_config.num_experts,
                test_config.top_k,
                test_config.quantization,
                test_config.backend,
                functools.partial(
                    _test_body_config, test_config=test_config, cpu_group=cpu_group
                ),
                use_shared_experts=test_config.use_shared_experts,
                use_gate=test_config.use_gate,
                use_routed_input_transform=test_config.use_routed_input_transform,
            )
        except Exception:
            local_failed = True
            local_error = traceback.format_exc()
        finally:
            # Independent test configs can change top_k and num_experts, unlike
            # the layers sharing a one-sided manager in a single model.
            if test_config.backend == "flashinfer_nvlink_one_sided":
                from vllm.distributed.device_communicators.all2all import (
                    FlashInferNVLinkOneSidedManager,
                )

                torch.accelerator.synchronize()
                communicator = get_ep_group().device_communicator
                assert communicator is not None
                manager = communicator.all2all_manager
                if manager is not None:
                    assert isinstance(manager, FlashInferNVLinkOneSidedManager)
                    manager.cleanup()
            # DeepEP managers are not reliably reusable across many subtests in
            # a single worker process. Tear them down after each DeepEP case so
            # later subtests do not inherit stale communication state. Skip this
            # on ROCm: rocSHMEM cannot reinitialize the allocator after a DeepEP
            # buffer is destroyed in the same process.
            if current_platform.is_cuda() and test_config.backend in DEEPEP_BACKENDS:
                torch.accelerator.synchronize()
                device_communicator = get_ep_group().device_communicator
                assert device_communicator is not None
                all2all_manager = device_communicator.all2all_manager
                if all2all_manager is not None:
                    all2all_manager.destroy()
            elif (
                deep_ep_handle_keepalive is not None
                and current_platform.is_rocm()
                and test_config.backend in DEEPEP_BACKENDS
            ):
                # The manager cache is weak. Keep its handle alive until the
                # launcher hard-exits this ROCm worker, otherwise each subtest
                # implicitly destroys and recreates the DeepEP buffer.
                device_communicator = get_ep_group().device_communicator
                assert device_communicator is not None
                all2all_manager = device_communicator.all2all_manager
                if all2all_manager is not None:
                    handle_cache = getattr(all2all_manager, "handle_cache", None)
                    if handle_cache is not None and not deep_ep_handle_keepalive:
                        with handle_cache._lock:
                            cached_handles = list(handle_cache._cache.values())
                        if cached_handles:
                            deep_ep_handle_keepalive.extend(cached_handles)
            total = total + 1
            torch.distributed.barrier()

        any_failed_tensor = torch.tensor(
            [int(local_failed)], device=pgi.device, dtype=torch.int32
        )
        torch.distributed.all_reduce(
            any_failed_tensor, op=torch.distributed.ReduceOp.MAX
        )
        any_failed = bool(any_failed_tensor.item())

        if any_failed:
            failed = failed + 1

            gathered_errors = [None] * pgi.world_size
            torch.distributed.all_gather_object(
                gathered_errors, local_error, group=cpu_group
            )
            first_error = next(
                (error for error in gathered_errors if error is not None),
                "unknown distributed failure",
            )
            assert first_error is not None
            failure_details.append(f"{test_config.id()}\n{first_error.rstrip()}")

            if verbosity > 0 and is_logging_rank:
                print(" FAILED")
                print(first_error.rstrip())
            elif is_logging_rank:
                print("F", end="")
        else:
            passed = passed + 1
            if verbosity > 0 and is_logging_rank:
                print(" PASSED")
            elif is_logging_rank:
                print(".", end="")

    skipped = total - (passed + failed)

    fails = f"{failed} failed" if failed > 0 else ""
    sep = ", " if fails != "" else ""
    skips = f"{sep}{skipped} skipped" if skipped > 0 else ""
    sep = ", " if skips != "" or fails != "" else ""
    passes = f"{sep}{passed} passed" if passed > 0 else ""

    report = (
        f"============= {fails}{skips}{passes} of {total} total subcases ============="
    )

    if is_logging_rank:
        sep = "\n" if verbosity == 0 else ""
        print(f"{sep}{report}")

    if failed > 0:
        failure_details_str = "\n\n".join(failure_details)
        failure_report = (
            f"\n============= Failed subcases =============\n"
            f"{failure_details_str}\n{report}"
        )
        if is_logging_rank and failure_report_path is not None:
            with open(failure_report_path, "a", encoding="utf-8") as report_file:
                report_file.write(failure_report)
        if is_logging_rank:
            raise RuntimeError(failure_report)


def _parallel_worker_rocm_deepep(
    pgi: ProcessGroupInfo,
    vllm_config: VllmConfig,
    cpu_group,
    test_configs: list[MoETestConfig],
    verbosity: int,
    failure_report_path: str | None = None,
    deep_ep_handle_keepalive: list[object] | None = None,
    **kwargs,
) -> None:
    """Run a ROCm DeepEP batch without unsafe Python/HIP teardown."""
    assert current_platform.is_rocm()
    assert deep_ep_handle_keepalive is not None

    exit_code = 1
    try:
        _parallel_worker(
            pgi,
            vllm_config,
            cpu_group,
            test_configs,
            verbosity,
            failure_report_path=failure_report_path,
            deep_ep_handle_keepalive=deep_ep_handle_keepalive,
            **kwargs,
        )
        exit_code = 0
    except BaseException as ex:
        print(ex)
        traceback.print_exc()
    finally:
        try:
            torch.accelerator.synchronize()
            # Do not run vLLM cleanup: it explicitly destroys the DeepEP
            # buffer. Destroy only the default group, matching the accepted
            # ROCm workaround in tests/kernels/moe/parallel_utils.py.
            torch.distributed.destroy_process_group()
        except BaseException:
            traceback.print_exc()
            exit_code = 1
        finally:
            # Bypass the HIP atexit use-after-free fixed upstream by
            # https://github.com/ROCm/rocm-systems/pull/6942.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(exit_code)


def _test_body_mori_graph(
    moe_layer: MoERunner,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    vllm_config: VllmConfig,
    num_tokens: int,
    num_tokens_across_dp: torch.Tensor,
    baseline_output: torch.Tensor,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterExperts,
    )
    from vllm.model_executor.layers.fused_moe.prepare_finalize.mori import (
        MoriPrepareAndFinalize,
    )

    kernel = moe_layer._quant_method.moe_kernel
    assert kernel is not None
    assert isinstance(kernel.prepare_finalize, MoriPrepareAndFinalize)
    assert isinstance(kernel.fused_experts, AiterExperts)
    assert not kernel.prepare_finalize.use_fp8_dispatch

    def check(actual: torch.Tensor, expected: torch.Tensor) -> None:
        torch.testing.assert_close(actual, expected, atol=3.5e-2, rtol=3.5e-2)
        # These inputs produce small outputs; an absolute-only budget can
        # accept all-zero output. Also bound error relative to the reference.
        ref_norm = expected.float().norm()
        assert ref_norm > 0
        assert (actual.float() - expected.float()).norm() < 3.5e-2 * ref_norm

    # Forward-context metadata belongs on CPU, outside graph capture.
    with set_forward_context(
        None,
        vllm_config,
        num_tokens=num_tokens,
        num_tokens_across_dp=num_tokens_across_dp.cpu(),
    ):
        initial_hidden = hidden_states.clone()
        initial_router = router_logits.clone()
        for _ in range(2):
            eager_output = moe_layer(hidden_states, router_logits)
        saved_eager_output = eager_output.clone()
        torch.accelerator.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_output = moe_layer(hidden_states, router_logits)
        graph.replay()
        original_output = captured_output.clone()
        check(original_output, baseline_output)

        for scale, shift in [(-0.5, 1), (1.75, 3)]:
            hidden_states.copy_(initial_hidden * scale)
            router_logits.copy_(initial_router.roll(shift, dims=-1))
            expected = moe_layer(hidden_states, router_logits).clone()
            graph.replay()
            check(captured_output, expected)
            assert (expected.float() - original_output.float()).norm() > (
                0.1 * original_output.float().norm()
            )

        # Later calls must not overwrite an earlier eager return tensor.
        check(eager_output, saved_eager_output)
        check(original_output, baseline_output)
        return baseline_output, original_output


def _mori_graph_worker(
    pgi: ProcessGroupInfo,
    vllm_config: VllmConfig,
    cpu_group,
    m: int,
    n: int,
) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    rocm_aiter_ops.refresh_env_variables()
    _run_one_config(
        vllm_config=vllm_config,
        ep_size=2,
        dp_size=2,
        tp_size=1,
        dp_rank=pgi.rank,
        tp_rank=0,
        is_sequence_parallel=False,
        m=m,
        n=n,
        k=512,
        num_experts=8,
        top_k=2,
        quantization=None,
        backend="mori_high_throughput",
        test_body_fn=_test_body_mori_graph,
        use_shared_experts=False,
        use_gate=False,
        use_routed_input_transform=False,
        input_scale=1.0 + pgi.rank,
    )


@pytest.mark.parametrize("m,n", [(1, 256), (32, 512), (45, 256)])
def test_moe_layer_mori_graph(m: int, n: int, monkeypatch):
    """BF16 EP dispatch/combine preserves routing and outputs across replays."""
    from vllm._aiter_ops import is_aiter_found_and_supported

    if not current_platform.is_rocm() or not has_mori():
        pytest.skip("Requires ROCm and MoRI")
    if not is_aiter_found_and_supported():
        pytest.skip("Requires supported AITER kernels")
    if current_platform.device_count() < 2:
        pytest.skip("Requires two GPUs")

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "0")
    compilation_config = CompilationConfig()
    compilation_config.pass_config.fuse_allreduce_rms = False
    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(
            data_parallel_size=2,
            tensor_parallel_size=1,
            enable_expert_parallel=True,
            all2all_backend="mori_high_throughput",
        ),
        compilation_config=compilation_config,
        scheduler_config=SchedulerConfig.default_factory(
            max_num_batched_tokens=64, max_num_seqs=64
        ),
    )
    parallel_launch_with_config(2, _mori_graph_worker, vllm_config, None, m, n)


# TODO: add torch.compile tests and graph coverage for other backends.
@pytest.mark.parametrize("dp_size, tp_size, use_ep", PARALLEL_COMBOS)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("enable_eplb", [False, True])
def test_moe_layer(
    dp_size: int,
    tp_size: int,
    use_ep: bool,
    backend: str,
    enable_eplb: bool,
    monkeypatch,
    pytestconfig,
    subtests,
):
    """Test MoE layer with parallelism (multi-GPU or TP/EP enabled).

    For non-parallel cases (world_size == 1), use test_moe_layer_no_parallel instead.
    """
    num_gpus = current_platform.device_count()
    world_size = tp_size * dp_size
    # When use_ep=True: FusedMoEParallelConfig flattens tp_size across dp ranks
    # Result: ep_size = dp_size * pcp_size * tp_size
    # Since pcp_size=1 in these tests: ep_size = dp_size * tp_size = world_size
    # When use_ep=False: no expert parallelism, ep_size = 1
    ep_size = 1 if not use_ep else world_size

    assert world_size > 1

    # Check if enough GPUs available
    if world_size is not None and num_gpus is not None and world_size > num_gpus:
        pytest.skip(f"Not enough GPUs got {num_gpus}, expected {world_size}.")

    if enable_eplb and not use_ep:
        pytest.skip("EPLB requires EP.")

    if backend in DEEPEP_BACKENDS and not visible_devices_have_peer_access(world_size):
        pytest.skip("DeepEP backends require peer access between visible GPUs.")

    verbosity = pytestconfig.getoption("verbose")

    if os.environ.get("VLLM_LOGGING_LEVEL") is None:
        monkeypatch.setenv("VLLM_LOGGING_LEVEL", "ERROR")

    if (
        backend in MORI_BACKENDS
        and os.environ.get("VLLM_TEST_ENABLE_MORI_MOE_LAYER") == "1"
    ):
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "0")
        from vllm._aiter_ops import rocm_aiter_ops

        rocm_aiter_ops.refresh_env_variables()

    # TODO: cover FlashInfer MoE backends via moe_backend, e.g.
    # moe_backend=flashinfer_trtllm / flashinfer_cutlass / flashinfer_cutedsl
    # (BF16, FP8 and NVFP4 paths), and VLLM_USE_FLASHINFER_MOE_INT4=1.

    # Repeated NIXL memory registration in this broad layer matrix fails on
    # gfx950. NIXL EPLB is covered by dedicated tests, so use Gloo here to
    # preserve the layer/EPLB coverage.
    eplb_config = EPLBConfig(
        communicator="torch_gloo" if enable_eplb and on_gfx950() else None
    )
    parallel_config = ParallelConfig(
        pipeline_parallel_size=1,
        data_parallel_size=dp_size,
        tensor_parallel_size=tp_size,
        enable_expert_parallel=use_ep,
        all2all_backend=backend,
        # Pin "mori" to EPv2; mori_high_throughput/mori_low_latency cover EPv1.
        mori_ep_v2=True if backend == "mori" else None,
        enable_eplb=enable_eplb,
        eplb_config=eplb_config,
    )

    compilation_config = CompilationConfig()
    # compilation_config.mode = CompilationMode.NONE  # for now
    compilation_config.pass_config.fuse_allreduce_rms = False  # for now

    vllm_config = VllmConfig(
        parallel_config=parallel_config,
        compilation_config=compilation_config,
        scheduler_config=SchedulerConfig.default_factory(
            max_num_batched_tokens=next_power_of_2(MAX_M)
        ),
    )

    test_configs = generate_valid_test_configs(
        backend, ep_size, dp_size, tp_size, enable_eplb, verbosity
    )

    if subtests is not None:
        new_test_configs = []
        for subtest in subtests.split(","):
            sub_test_config = MoETestConfig.from_id(subtest)
            if sub_test_config in test_configs:
                new_test_configs.append(sub_test_config)
            else:
                pytest.skip(
                    f"subtest config {subtest} does not match any valid test "
                    "configuration"
                )
        test_configs = new_test_configs

    if len(test_configs) == 0:
        pytest.skip("No supported configs found for this testpoint.")

    with tempfile.NamedTemporaryFile(
        prefix="moe-layer-failures-", delete=False
    ) as failure_report_file:
        failure_report_path = failure_report_file.name

    test_config_batches = [test_configs]
    if backend == "nixl_ep" or (
        current_platform.is_rocm() and backend == "deepep_low_latency"
    ):
        # NIXL retains a process-wide buffer with fixed geometry. Likewise,
        # rocSHMEM cannot recreate a differently sized low-latency buffer.
        # Use fresh workers for incompatible shapes, retaining every subcase.
        test_config_batches = _group_configs_by_buffer_requirements(test_configs)

    rocm_deepep = current_platform.is_rocm() and backend in DEEPEP_BACKENDS
    parallel_worker = _parallel_worker_rocm_deepep if rocm_deepep else _parallel_worker
    cuda_deepep = current_platform.is_cuda() and backend in DEEPEP_BACKENDS
    env_dict = DEEPEP_SINGLE_NODE_NVSHMEM_ENV if cuda_deepep else None
    launch_failures: list[str] = []

    try:
        for test_config_batch in test_config_batches:
            report_size_before = os.path.getsize(failure_report_path)
            try:
                parallel_launch_with_config(
                    world_size,
                    parallel_worker,
                    vllm_config,
                    env_dict,
                    test_config_batch,
                    verbosity,
                    failure_report_path=failure_report_path,
                    deep_ep_handle_keepalive=[] if rocm_deepep else None,
                )
            except Exception as ex:
                # Normal subtest failures are already in the shared report.
                # Preserve launcher/setup errors that occur before that write.
                if os.path.getsize(failure_report_path) == report_size_before:
                    launch_failures.append(str(ex))

        if os.path.getsize(failure_report_path) > 0:
            with open(failure_report_path, encoding="utf-8") as report_file:
                launch_failures.insert(0, report_file.read())
        if launch_failures:
            pytest.fail("\n\n".join(launch_failures))
    finally:
        with suppress(FileNotFoundError):
            os.remove(failure_report_path)
        torch.accelerator.synchronize()  # TODO: Is this needed?
        torch.accelerator.empty_cache()


def _biased_moe_tp_worker(rank: int, tp_size: int, port: int, result_path: str):
    if current_platform.is_cpu():
        device = torch.device("cpu")
        os.environ["VLLM_DIST_IDENT"] = f"moe-bias-{port}"
    else:
        device = torch.device(current_platform.device_type, rank)
        torch.accelerator.set_device_index(device)
    torch.set_default_device(device)
    # Unquantized FlashInfer CUTLASS drops expert biases, so pin a bias-aware
    # kernel on GPU; CPU only has its own backend.
    vllm_config = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=tp_size),
        kernel_config=KernelConfig(
            moe_backend="auto" if current_platform.is_cpu() else "triton"
        ),
    )
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=tp_size,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend=current_platform.dist_backend,
        )
        initialize_model_parallel(tensor_model_parallel_size=tp_size)
        if not is_workspace_manager_initialized():
            init_workspace_manager(device)

        num_experts, top_k, hidden, intermediate, num_tokens = 8, 2, 128, 256, 16
        dtype = torch.bfloat16
        generator = torch.Generator(device="cpu").manual_seed(0)

        def randn(*shape: int, scale: float = 1.0) -> torch.Tensor:
            sample = torch.randn(*shape, generator=generator, device="cpu")
            return (sample * scale).to(device=device, dtype=dtype)

        w13 = randn(num_experts, 2 * intermediate, hidden, scale=0.05)
        w2 = randn(num_experts, hidden, intermediate, scale=0.05)
        b13 = randn(num_experts, 2 * intermediate, scale=0.1)
        b2 = randn(num_experts, hidden)
        hidden_states = randn(num_tokens, hidden)
        router_logits = randn(num_tokens, num_experts)

        layer = FusedMoEFactory(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden,
            intermediate_size=intermediate,
            params_dtype=dtype,
            renormalize=False,
            prefix="model.layers.0.mlp.experts",
            has_bias=True,
        )
        experts = layer.routed_experts
        for e in range(num_experts):
            gate, up = w13[e].chunk(2)
            gate_bias, up_bias = b13[e].chunk(2)
            for param, weight, name, shard_id in [
                (experts.w13_weight, gate, "w13_weight", "w1"),
                (experts.w13_weight, up, "w13_weight", "w3"),
                (experts.w2_weight, w2[e], "w2_weight", "w2"),
                (experts.w13_bias, gate_bias, "w13_bias", "w1"),
                (experts.w13_bias, up_bias, "w13_bias", "w3"),
                (experts.w2_bias, b2[e], "w2_bias", "w2"),
            ]:
                assert experts.weight_loader(
                    param, weight, name, shard_id, e, return_success=True
                )
        layer._quant_method.process_weights_after_loading(experts)

        with set_forward_context(None, vllm_config, num_tokens=num_tokens):
            output = layer(hidden_states, router_logits)
        expected = torch_moe(
            hidden_states, w13, w2, router_logits, top_k, b_bias1=b13, b_bias2=b2
        )
        if rank == 0:
            torch.save((output.cpu(), expected.cpu()), result_path)
        cleanup_dist_env_and_memory()


@pytest.mark.parametrize("tp_size", [1, 2])
def test_moe_layer_tp_expert_bias(tp_size: int, tmp_path):
    """A biased MoE loaded through the expert weight loader matches the
    unsharded reference under TP, so the down-projection bias is added once."""
    if not current_platform.is_cpu() and current_platform.device_count() < tp_size:
        pytest.skip(f"Requires {tp_size} GPUs")
    result_path = str(tmp_path / "result.pt")
    torch.multiprocessing.spawn(
        _biased_moe_tp_worker,
        args=(tp_size, get_open_port(), result_path),
        nprocs=tp_size,
    )
    output, expected = torch.load(result_path)
    torch.testing.assert_close(output, expected, atol=3.5e-2, rtol=3.5e-2)
