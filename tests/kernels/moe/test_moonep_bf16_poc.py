# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test MoonEP dispatch / prefetch / combine logic (BF16 PoC).

Two paths, both compared against the pure-PyTorch reference MoE:
- MoonEPPrepareAndFinalize + a reference segment-loop expert runner over
  MoonEP's expert-grouped `[NvS, H]` layout;
- the full modular kernel, MoonEPPrepareAndFinalize + MoonEPExperts through
  FusedMoEKernel.
Requires NVSwitch multicast capable GPUs.
"""

import dataclasses
import types

import pytest
import torch
import torch.nn.functional as F
from torch.distributed import ProcessGroup

from tests.kernels.moe.utils import make_test_weights
from tests.kernels.utils import torch_experts
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import DPMetadata, ForwardContext, override_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.utils.import_utils import has_moonep
from vllm.utils.torch_utils import set_random_seed

from ...utils import multi_gpu_test
from .parallel_utils import ProcessGroupInfo, parallel_launch

if has_moonep():
    from vllm.model_executor.layers.fused_moe.prepare_finalize.moonep import (
        MoonEPExpertWeightLayout,
        MoonEPPrepareAndFinalize,
        make_moonep_weight_layout,
    )

requires_moonep = pytest.mark.skipif(
    not has_moonep(),
    reason="Requires MoonEP",
)


class MulticastNotAvailableError(RuntimeError):
    pass


@dataclasses.dataclass(slots=True)
class TestConfig:
    topk: int
    m: int
    k: int
    n: int
    num_experts: int
    router_skew: float
    apply_router_weight_on_input: bool = False
    sizes: tuple[int, ...] | None = None
    token_padding: int = 128
    capacity_limit: int | None = None
    expected_capacity: int | None = None

    @property
    def max_tokens(self) -> int:
        return self.capacity_limit or 128 * ((self.m + 127) // 128)


@dataclasses.dataclass(slots=True)
class TestTensors:
    rank_tokens: torch.Tensor
    topk: torch.Tensor
    topk_weights: torch.Tensor
    config: TestConfig

    @staticmethod
    def make(config: TestConfig) -> "TestTensors":
        rank_tokens = (
            torch.randn((config.m, config.k), device="cuda", dtype=torch.bfloat16) / 10
        )
        # Skewed routing via a per-expert bias: scaling logits by a scalar
        # preserves their ordering and would not change the selected topk
        # ids, but a shared bias makes a few experts hot on every token so
        # the planner has to fill redundant-expert prefetch slots.
        expert_bias = config.router_skew * torch.randn(
            1, config.num_experts, device="cuda", dtype=torch.float32
        )
        logits = (
            torch.randn(
                config.m, config.num_experts, device="cuda", dtype=torch.float32
            )
            + expert_bias
        )
        topk_weights, topk = torch.topk(logits, config.topk, dim=-1)
        topk_weights = torch.softmax(topk_weights, dim=-1)
        return TestTensors(
            rank_tokens=rank_tokens,
            topk=topk.to(dtype=torch.int64),
            topk_weights=topk_weights,
            config=config,
        )


def reference_moonep_experts(
    hidden_nvsh: torch.Tensor,
    route_weights_nvs: torch.Tensor,
    cu_seqlens: torch.Tensor,
    weight_layout: "MoonEPExpertWeightLayout",
) -> torch.Tensor:
    """Segment loop over MoonEP's expert-grouped layout.

    `prefetch_weight` has already materialized redundant experts' weights
    in rows `[E, E+B)`, so every segment reads its own row. Route weights
    are applied here; MoonEP's combine does the K-sum.
    """
    output = torch.empty_like(hidden_nvsh)
    prev = 0
    for row, cur in enumerate(cu_seqlens.tolist()):
        if cur == prev:
            continue
        x = hidden_nvsh[prev:cur]
        gate = F.linear(x, weight_layout.full_gate_weight[row])
        up = F.linear(x, weight_layout.full_up_weight[row])
        y = F.linear(F.silu(gate) * up, weight_layout.full_down_weight[row])
        y = y * route_weights_nvs[prev:cur].to(dtype=y.dtype).unsqueeze(-1)
        output[prev:cur].copy_(y)
        prev = cur
    if prev < hidden_nvsh.shape[0]:
        output[prev:].zero_()
    return output


def make_moonep_prepare_finalize(
    pg: ProcessGroup,
    pgi: ProcessGroupInfo,
    hidden_size: int,
    num_experts: int,
    topk: int,
    max_tokens_per_rank: int,
    weight_layout: "MoonEPExpertWeightLayout",
    pass_layout_to_pf: bool = True,
    token_padding: int = 128,
):
    from moonep._C import nvl_multicast_supported

    from vllm.model_executor.layers.fused_moe.prepare_finalize.moonep import (
        MoonEPBufferPool,
    )

    if not nvl_multicast_supported():
        raise MulticastNotAvailableError("NVSwitch multicast not available")

    pool = MoonEPBufferPool(
        dict(
            H=hidden_size,
            K=topk,
            E=num_experts,
            num_ep_ranks=pgi.world_size,
            B=weight_layout.num_prefetch_slots,
            token_padding=token_padding,
            group=pg,
            explicitly_destroy=True,
        ),
        max_tokens_per_rank=max_tokens_per_rank,
    )
    return pool, MoonEPPrepareAndFinalize(
        buffer_pool=pool,
        max_tokens_per_rank=max_tokens_per_rank,
        num_dispatchers=pgi.world_size,
        num_global_experts=num_experts,
        weight_layout=weight_layout if pass_layout_to_pf else None,
    )


def moonep_moe_impl(
    pg: ProcessGroup,
    pgi: ProcessGroupInfo,
    test_tensors: TestTensors,
    w1: torch.Tensor,
    w2: torch.Tensor,
    num_prefetch_slots: int,
) -> torch.Tensor:
    config = test_tensors.config
    hidden_size = test_tensors.rank_tokens.shape[1]
    max_tokens_per_rank = config.max_tokens

    weight_layout = make_moonep_weight_layout(w1, w2, num_prefetch_slots)
    pool, pf = make_moonep_prepare_finalize(
        pg,
        pgi,
        hidden_size,
        config.num_experts,
        config.topk,
        max_tokens_per_rank,
        weight_layout,
        token_padding=config.token_padding,
    )
    try:
        hidden_nvsh, _, _, _, route_weights_nvs = pf.prepare(
            test_tensors.rank_tokens,
            test_tensors.topk_weights,
            test_tensors.topk,
            num_experts=config.num_experts,
            expert_map=None,
            apply_router_weight_on_input=config.apply_router_weight_on_input,
            quant_config=_no_quant_config(),
        )
        assert route_weights_nvs is not None
        # Save the plan before finalize clears it. Check after collective work.
        plan, cu = pf.plan, pf.cu_seqlens
        if config.apply_router_weight_on_input:
            # prepare() already applied the weights to the inputs; the
            # runner must not apply them again.
            route_weights_nvs = torch.ones_like(route_weights_nvs)
        if config.router_skew >= 8 and config.m >= 100:
            # Heavy skew must actually engage the redundant-expert planner.
            assert (pf.plan.experts_to_copy >= 0).any(), (
                "no prefetch slot used despite heavy router skew"
            )
        expert_out = reference_moonep_experts(
            hidden_nvsh, route_weights_nvs, pf.cu_seqlens, weight_layout
        )
        output = torch.empty_like(test_tensors.rank_tokens)
        pf.finalize(
            output,
            expert_out,
            test_tensors.topk_weights,
            test_tensors.topk,
            apply_router_weight_on_input=False,
            weight_and_reduce_impl=TopKWeightAndReduceNoOP(),
        )
        torch.accelerator.synchronize()
        if config.sizes is not None:
            # All generated softmax weights are positive. Both kinds of
            # padding must contribute zero weight. Exclude the unused tail.
            end = cu[-1].item()
            real_routes = torch.count_nonzero(route_weights_nvs[:end])
            torch.distributed.all_reduce(real_routes, group=pg)
            assert real_routes.item() == sum(config.sizes) * config.topk
            assert end <= hidden_nvsh.shape[0]

            # Each destination owns S*K routes before segment alignment.
            segments = torch.diff(cu, prepend=cu.new_zeros(1))
            starts, pads = plan.zero_fill_ranges.unbind(1)
            assert config.expected_capacity is not None
            planned = config.expected_capacity * config.topk
            assert planned == plan.N
            assert (segments >= 0).all()
            assert (segments % config.token_padding == 0).all()
            assert ((pads >= 0) & (pads < config.token_padding)).all()
            assert (pads <= segments).all()
            assert ((pads == 0) | (starts + pads == cu)).all()
            assert (segments - pads).sum().item() == planned
        return output
    finally:
        pool.destroy()


def _no_quant_config():
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

    return FusedMoEQuantConfig.make(quant_dtype=None)


def moonep_modular_kernel_impl(
    pg: ProcessGroup,
    pgi: ProcessGroupInfo,
    test_tensors: TestTensors,
    w1: torch.Tensor,
    w2: torch.Tensor,
    num_prefetch_slots: int,
) -> torch.Tensor:
    """Full modular-kernel path: MoonEPPrepareAndFinalize + MoonEPExperts."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.experts.moonep_experts import (
        MoonEPExperts,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel

    config = test_tensors.config
    hidden_size = test_tensors.rank_tokens.shape[1]
    max_tokens_per_rank = config.max_tokens

    weight_layout = make_moonep_weight_layout(w1, w2, num_prefetch_slots)
    # weight_layout deliberately not passed to the P/F: the engine path
    # resolves it through post_init_setup + the experts' weight hook.
    pool, pf = make_moonep_prepare_finalize(
        pg,
        pgi,
        hidden_size,
        config.num_experts,
        config.topk,
        max_tokens_per_rank,
        weight_layout,
        pass_layout_to_pf=False,
        token_padding=config.token_padding,
    )
    try:
        moe_config = make_dummy_moe_config(
            num_experts=config.num_experts,
            experts_per_token=config.topk,
            hidden_dim=hidden_size,
            intermediate_size=config.n,
            max_num_tokens=max_tokens_per_rank,
        )
        experts = MoonEPExperts(moe_config=moe_config, quant_config=_no_quant_config())
        # Stand-in for the layer carrying the layout, as
        # convert_to_unquantized_kernel_format leaves it in the engine path.
        fake_layer = types.SimpleNamespace(_moonep_weight_layout=weight_layout)
        experts.process_weights_after_loading(fake_layer)
        kernel = FusedMoEKernel(prepare_finalize=pf, fused_experts=experts)
        out = kernel.apply(
            hidden_states=test_tensors.rank_tokens,
            w1=weight_layout.full_gate_weight,
            w2=weight_layout.full_down_weight,
            topk_weights=test_tensors.topk_weights,
            topk_ids=test_tensors.topk,
            activation=MoEActivation.SILU,
            global_num_experts=config.num_experts,
            expert_map=None,
            apply_router_weight_on_input=config.apply_router_weight_on_input,
        )
        torch.accelerator.synchronize()
        return out
    finally:
        pool.destroy()


def _moonep_moe(
    pgi: ProcessGroupInfo,
    config: TestConfig,
    w1: torch.Tensor,
    w2: torch.Tensor,
    num_prefetch_slots: int,
    use_modular_kernel: bool,
):
    from vllm.v1.worker.workspace import init_workspace_manager

    device_idx = torch.accelerator.current_device_index()
    init_workspace_manager(torch.device("cuda", device_idx))
    w1 = w1.to(device=device_idx)
    w2 = w2.to(device=device_idx)

    pg = torch.distributed.new_group(list(range(pgi.world_size)))
    set_random_seed(7 + pgi.rank)
    context = None
    if config.sizes is not None:
        config = dataclasses.replace(config, m=config.sizes[pgi.rank])
        # Every rank must construct and select the same collective buffer.
        context = ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            slot_mapping={},
            dp_metadata=DPMetadata(
                torch.tensor(config.sizes, dtype=torch.int32, device="cpu")
            ),
        )
    test_tensors = TestTensors.make(config)

    with set_current_vllm_config(VllmConfig()), override_forward_context(context):
        torch_combined = torch_experts(
            test_tensors.rank_tokens,
            w1,
            w2,
            test_tensors.topk_weights,
            test_tensors.topk,
            apply_router_weights_on_input=config.apply_router_weight_on_input,
        )
        impl = moonep_modular_kernel_impl if use_modular_kernel else moonep_moe_impl
        moonep_combined = impl(pg, pgi, test_tensors, w1, w2, num_prefetch_slots)

    torch.testing.assert_close(
        torch_combined,
        moonep_combined,
        atol=6e-2,
        rtol=6e-2,
    )
    if config.sizes is not None:
        # These small outputs can fit entirely inside the absolute tolerance.
        ref = torch_combined.float()
        error = torch.linalg.vector_norm(moonep_combined.float() - ref, dim=-1)
        assert (error <= 0.03 * torch.linalg.vector_norm(ref, dim=-1)).all()


MNKs = [
    (1, 256, 512),
    (37, 256, 512),
    (100, 512, 1024),
    (512, 768, 2048),
]


@pytest.mark.parametrize("m,n,k", MNKs)
@pytest.mark.parametrize("num_experts", [32])
@pytest.mark.parametrize("topk", [4])
@pytest.mark.parametrize("router_skew", [1.0, 8.0])
@pytest.mark.parametrize("num_prefetch_slots", [4])
@pytest.mark.parametrize("world_size", [2])
@pytest.mark.parametrize("use_modular_kernel", [False, True])
@multi_gpu_test(num_gpus=2)
@requires_moonep
def test_moonep_bf16_moe(
    m: int,
    n: int,
    k: int,
    num_experts: int,
    topk: int,
    router_skew: float,
    num_prefetch_slots: int,
    world_size: int,
    use_modular_kernel: bool,
):
    set_random_seed(7)
    config = TestConfig(
        topk=topk,
        m=m,
        k=k,
        n=n,
        num_experts=num_experts,
        router_skew=router_skew,
    )
    (_, w1, _, _), (_, w2, _, _) = make_test_weights(num_experts, n, k)

    try:
        parallel_launch(
            world_size,
            _moonep_moe,
            config,
            w1,
            w2,
            num_prefetch_slots,
            use_modular_kernel,
        )
    except Exception as exc:
        if "MulticastNotAvailableError" in str(exc):
            pytest.skip("NVSwitch multicast not available")
        raise


@pytest.mark.parametrize("use_modular_kernel", [False, True])
@multi_gpu_test(num_gpus=2)
@requires_moonep
def test_moonep_input_weighted_moe(use_modular_kernel: bool):
    """Llama-4-style routing applies route weights to the expert inputs."""
    set_random_seed(7)
    config = TestConfig(
        topk=1,
        m=100,
        k=1024,
        n=512,
        num_experts=32,
        router_skew=1.0,
        apply_router_weight_on_input=True,
    )
    (_, w1, _, _), (_, w2, _, _) = make_test_weights(
        config.num_experts, config.n, config.k
    )
    try:
        parallel_launch(2, _moonep_moe, config, w1, w2, 4, use_modular_kernel)
    except Exception as exc:
        if "MulticastNotAvailableError" in str(exc):
            pytest.skip("NVSwitch multicast not available")
        raise


@pytest.mark.parametrize(
    "sizes,topk,alignment,limit,expected",
    [
        ((128, 128), 4, 128, 2048, 128),  # no input padding
        ((37, 129), 4, 128, 2048, 256),  # local tiers would disagree
        ((37, 129), 4, 64, 2048, 256),
        ((37, 129), 4, 32, 2048, 256),
        ((37, 129), 4, 16, 2048, 256),  # same routes, different alignment
        ((37, 129), 4, 128, 129, 129),  # tight but rank 0 still needs padding
        ((700, 700), 6, 128, 2048, 1024),
        ((700, 700), 6, 128, 700, 700),
    ],
)
@pytest.mark.parametrize("use_modular_kernel", [False, True])
@multi_gpu_test(num_gpus=2)
@requires_moonep
def test_moonep_padding(sizes, topk, alignment, limit, expected, use_modular_kernel):
    """Both padding stages must preserve the unpadded MoE result on each rank."""
    set_random_seed(7)
    config = TestConfig(
        topk=topk,
        m=max(sizes),
        k=512,
        n=256,
        num_experts=32,
        router_skew=1.0,
        sizes=sizes,
        token_padding=alignment,
        capacity_limit=limit,
        expected_capacity=expected,
    )
    (_, w1, _, _), (_, w2, _, _) = make_test_weights(
        config.num_experts, config.n, config.k
    )
    try:
        parallel_launch(2, _moonep_moe, config, w1, w2, 4, use_modular_kernel)
    except Exception as exc:
        if "MulticastNotAvailableError" in str(exc):
            pytest.skip("NVSwitch multicast not available")
        raise
