# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test MoonEP dispatch / prefetch / combine logic (BF16).

Two paths, both compared against the pure-PyTorch reference MoE:
- MoonEPPrepareAndFinalize + a reference segment-loop expert runner over
  MoonEP's expert-grouped `[NvS, H]` layout;
- the full modular kernel, MoonEPPrepareAndFinalize + MoonEPExperts through
  FusedMoEKernel.
Each rank owns only its `epn = E / world_size` experts, placed through
`MoonEPExpertWeightPools` exactly as the engine path does.
Requires NVSwitch multicast capable GPUs.
"""

import dataclasses
import threading
import types

import pytest
import torch
import torch.nn.functional as F
from torch.distributed import ProcessGroup

from tests.kernels.moe.utils import make_test_weights
from tests.kernels.utils import torch_experts
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import create_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.prepare_finalize.moonep import (
    MoonEPExpertWeightPools,
    MoonEPExpertWeights,
    MoonEPPrepareAndFinalize,
    select_slot_set,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.utils.import_utils import has_moonep
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.ubatching import make_ubatch_contexts

from ...utils import create_new_process_for_each_test, multi_gpu_test
from .parallel_utils import ProcessGroupInfo, parallel_launch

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
    weights: "MoonEPExpertWeights",
) -> torch.Tensor:
    """Segment loop over MoonEP's expert-grouped layout.

    `prefetch_weight` has already materialized redundant experts' weights
    in rows `[epn, 2 * epn)`, so every segment reads its own row. Route
    weights are applied here; MoonEP's combine does the K-sum.
    """
    output = torch.empty_like(hidden_nvsh)
    prev = 0
    for row, cur in enumerate(cu_seqlens.tolist()):
        if cur == prev:
            continue
        x = hidden_nvsh[prev:cur]
        gate = F.linear(x, weights.gate[row])
        up = F.linear(x, weights.up[row])
        y = F.linear(F.silu(gate) * up, weights.down[row])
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
    weights: tuple[MoonEPExpertWeights, ...],
    pass_weights_to_pf: bool = True,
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
        expert_weights=weights if pass_weights_to_pf else None,
    )


def place_local_experts(
    pg: ProcessGroup,
    pgi: ProcessGroupInfo,
    w1: torch.Tensor,
    w2: torch.Tensor,
    num_slot_sets: int = 1,
) -> tuple[MoonEPExpertWeightPools, tuple[MoonEPExpertWeights, ...]]:
    """Place this rank's `epn` experts of the global `w1`/`w2` the way
    the engine's weight conversion does."""
    num_experts = w1.shape[0]
    assert num_experts % pgi.world_size == 0
    epn = num_experts // pgi.world_size
    local = slice(pgi.rank * epn, (pgi.rank + 1) * epn)
    pools = MoonEPExpertWeightPools(group=pg, num_slot_sets=num_slot_sets)
    weights = pools.build_expert_weights(w1[local].contiguous(), w2[local].contiguous())
    for slot_set in weights:
        torch.testing.assert_close(slot_set.local_gate, w1[local, : w2.shape[2], :])
        torch.testing.assert_close(slot_set.local_down, w2[local])
    return pools, weights


def moonep_moe_impl(
    pg: ProcessGroup,
    pgi: ProcessGroupInfo,
    test_tensors: TestTensors,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    config = test_tensors.config
    hidden_size = test_tensors.rank_tokens.shape[1]
    max_tokens_per_rank = 128 * ((config.m + 127) // 128)

    pools, weights = place_local_experts(pg, pgi, w1, w2)
    pool, pf = make_moonep_prepare_finalize(
        pg,
        pgi,
        hidden_size,
        config.num_experts,
        config.topk,
        max_tokens_per_rank,
        weights,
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
            hidden_nvsh, route_weights_nvs, pf.cu_seqlens, weights[0]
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
        return output
    finally:
        pool.destroy()
        pools.close()


def _no_quant_config():
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

    return FusedMoEQuantConfig.make(quant_dtype=None)


def moonep_modular_kernel_impl(
    pg: ProcessGroup,
    pgi: ProcessGroupInfo,
    test_tensors: TestTensors,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Full modular-kernel path: MoonEPPrepareAndFinalize + MoonEPExperts."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.experts.moonep_experts import (
        MoonEPExperts,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel

    config = test_tensors.config
    hidden_size = test_tensors.rank_tokens.shape[1]
    max_tokens_per_rank = 128 * ((config.m + 127) // 128)

    pools, weights = place_local_experts(pg, pgi, w1, w2)
    # weights deliberately not passed to the P/F: the engine path resolves
    # them through post_init_setup + the experts' weight hook.
    pool, pf = make_moonep_prepare_finalize(
        pg,
        pgi,
        hidden_size,
        config.num_experts,
        config.topk,
        max_tokens_per_rank,
        weights,
        pass_weights_to_pf=False,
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
        # Stand-in for the layer carrying the weights, as
        # convert_to_unquantized_kernel_format leaves it in the engine path.
        fake_layer = types.SimpleNamespace(_moonep_expert_weights=weights)
        experts.process_weights_after_loading(fake_layer)
        kernel = FusedMoEKernel(prepare_finalize=pf, fused_experts=experts)
        out = kernel.apply(
            hidden_states=test_tensors.rank_tokens,
            w1=weights[0].gate,
            w2=weights[0].down,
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
        pools.close()


def _moonep_moe(
    pgi: ProcessGroupInfo,
    config: TestConfig,
    w1: torch.Tensor,
    w2: torch.Tensor,
    use_modular_kernel: bool,
):
    from vllm.v1.worker.workspace import init_workspace_manager

    device_idx = torch.accelerator.current_device_index()
    init_workspace_manager(torch.device("cuda", device_idx))
    w1 = w1.to(device=device_idx)
    w2 = w2.to(device=device_idx)

    pg = torch.distributed.new_group(list(range(pgi.world_size)))
    set_random_seed(7 + pgi.rank)
    test_tensors = TestTensors.make(config)

    with set_current_vllm_config(VllmConfig()):
        torch_combined = torch_experts(
            test_tensors.rank_tokens,
            w1,
            w2,
            test_tensors.topk_weights,
            test_tensors.topk,
            apply_router_weights_on_input=config.apply_router_weight_on_input,
        )
        impl = moonep_modular_kernel_impl if use_modular_kernel else moonep_moe_impl
        moonep_combined = impl(pg, pgi, test_tensors, w1, w2)

    torch.testing.assert_close(
        torch_combined,
        moonep_combined,
        atol=6e-2,
        rtol=6e-2,
    )


def _moonep_weight_pool_aliasing(pgi: ProcessGroupInfo, num_experts: int):
    """Two same-shaped layers must own independent local weights but share
    one physical prefetch pool per slot set, the placed weights must
    outlive their source tensors, and a layer's slot sets must put disjoint
    prefetch slots behind the same physical local weights."""
    device_idx = torch.accelerator.current_device_index()
    pg = torch.distributed.new_group(list(range(pgi.world_size)))
    epn = num_experts // pgi.world_size
    n, k = 256, 512
    # Slot set fill values; bf16 holds these integers exactly.
    slot_fills = (pgi.rank + 1, pgi.rank + 101)
    pools = MoonEPExpertWeightPools(group=pg, num_slot_sets=2)
    try:
        layers = []
        for seed in (1, 2):
            set_random_seed(seed)
            (_, w1, _, _), (_, w2, _, _) = make_test_weights(epn, n, k)
            src1 = w1.to(device=device_idx)
            src2 = w2.to(device=device_idx)
            expected = (src1.clone(), src2.clone())
            layers.append((pools.build_expert_weights(src1, src2), expected))
            del src1, src2
        torch.accelerator.empty_cache()
        (a_sets, exp_a), (b_sets, exp_b) = layers
        a, b = a_sets[0], b_sets[0]

        # One pool per projection and slot set, not per layer.
        for a_s, b_s in zip(a_sets, b_sets, strict=True):
            assert a_s.gate_prefetch_buffer is b_s.gate_prefetch_buffer
        assert (
            a_sets[0].gate_prefetch_buffer.data_ptr()
            != a_sets[1].gate_prefetch_buffer.data_ptr()
        )

        # Local rows survive the release of their source tensors and are
        # independent between layers.
        torch.testing.assert_close(a.local_gate, exp_a[0][:, :n, :])
        torch.testing.assert_close(b.local_down, exp_b[1])
        assert a.gate.data_ptr() != b.gate.data_ptr()
        a.local_gate.fill_(3.0)
        torch.testing.assert_close(b.local_gate, exp_b[0][:, :n, :])

        # A layer's slot sets map one physical copy of its local rows.
        assert a_sets[1].local_gate.data_ptr() != a.local_gate.data_ptr()
        assert torch.all(a_sets[1].local_gate == 3.0)

        # A slot set's prefetch rows are distinct virtual mappings of the
        # same physical slots: a write through layer A is visible through
        # layer B and through this rank's slice of the all-rank prefetch
        # view. The two slot sets' slots are physically disjoint.
        for proj in ("gate", "up", "down"):
            for slot_set, fill in enumerate(slot_fills):
                va = getattr(a_sets[slot_set], proj)
                vb = getattr(b_sets[slot_set], proj)
                va[epn:].fill_(float(fill))
                torch.accelerator.synchronize()
                assert torch.equal(vb[epn:], va[epn:])
                assert torch.equal(
                    getattr(a_sets[slot_set], f"{proj}_prefetch_buffer")[pgi.rank],
                    va[epn:],
                )
                assert va[epn:].data_ptr() != vb[epn:].data_ptr()
            assert torch.all(getattr(a_sets[0], proj)[epn:] == float(slot_fills[0]))
        torch.distributed.barrier(group=pg)
        # Every rank sees every other rank's slots through the all-rank views.
        for r in range(pgi.world_size):
            assert torch.all(a_sets[0].gate_prefetch_buffer[r] == float(r + 1))
            assert torch.all(a_sets[1].gate_prefetch_buffer[r] == float(r + 101))
        torch.distributed.barrier(group=pg)
    finally:
        pools.close()


@pytest.mark.parametrize("num_experts", [32])
@multi_gpu_test(num_gpus=2)
@requires_moonep
def test_moonep_weight_pool_aliasing(num_experts: int):
    try:
        parallel_launch(2, _moonep_weight_pool_aliasing, num_experts)
    except Exception as exc:
        if "MulticastNotAvailableError" in str(exc):
            pytest.skip("NVSwitch multicast not available")
        raise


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
        parallel_launch(2, _moonep_moe, config, w1, w2, use_modular_kernel)
    except Exception as exc:
        if "MulticastNotAvailableError" in str(exc):
            pytest.skip("NVSwitch multicast not available")
        raise


def _any_rank(flag: bool, group: ProcessGroup) -> bool:
    t = torch.tensor([int(flag)], device="cuda")
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=group)
    return bool(t.item())


def _bf16_slot_sets(num_slot_sets: int) -> tuple[MoonEPExpertWeights, ...]:
    epn, hidden, intermediate = 1, 128, 128

    def views(*shape: int) -> torch.Tensor:
        return torch.zeros(shape, device="cuda", dtype=torch.bfloat16)

    return tuple(
        MoonEPExpertWeights(
            gate=views(2 * epn, intermediate, hidden),
            up=views(2 * epn, intermediate, hidden),
            down=views(2 * epn, hidden, intermediate),
            gate_prefetch_buffer=views(1, epn, intermediate, hidden),
            up_prefetch_buffer=views(1, epn, intermediate, hidden),
            down_prefetch_buffer=views(1, epn, hidden, intermediate),
            num_local_experts=epn,
        )
        for _ in range(num_slot_sets)
    )


# Own process: CUDA initialized in the pytest process would break the forked
# multi-GPU tests that follow.
@create_new_process_for_each_test()
def test_moonep_slot_set_follows_microbatch():
    """Each DBO microbatch reads its own prefetch slot set, and a microbatch
    without one fails loudly instead of sharing another microbatch's slots
    (which would silently corrupt expert weights)."""
    two_sets = _bf16_slot_sets(2)
    forward_context = create_forward_context(None, VllmConfig())
    ctxs = make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=torch.cuda.current_stream(),
        comm_stream=torch.cuda.Stream(),
        forward_contexts=[forward_context, forward_context],
        ready_barrier=threading.Barrier(1),
    )
    selected: dict[int, MoonEPExpertWeights] = {}
    errors: dict[int, RuntimeError] = {}

    def run(ctx) -> None:
        with ctx:
            selected[ctx.id] = select_slot_set(two_sets)
            try:
                select_slot_set(two_sets[:1])
            except RuntimeError as e:
                errors[ctx.id] = e

    threads = [threading.Thread(target=run, args=(ctx,)) for ctx in ctxs]
    for thread in threads:
        thread.start()
    # Each context hands the CPU to the next one on exit.
    ctxs[0].cpu_wait_event.set()
    for thread in threads:
        thread.join(timeout=60)
        assert not thread.is_alive()

    assert selected[0] is two_sets[0]
    assert selected[1] is two_sets[1]
    assert list(errors) == [1]
    assert "no prefetch slot set" in str(errors[1])
    # Outside DBO there is one microbatch, id 0.
    assert select_slot_set(two_sets[:1]) is two_sets[0]


def _moonep_slot_set_isolation(
    pgi: ProcessGroupInfo, w1: torch.Tensor, w2: torch.Tensor
) -> None:
    """Replay DBO's communication order on one stream: microbatch 1's
    dispatch and prefetch complete before microbatch 0's expert compute
    reads its prefetch slots. Microbatches sharing a slot set must corrupt
    microbatch 0; separate slot sets must not."""
    device_idx = torch.accelerator.current_device_index()
    w1 = w1.to(device=device_idx)
    w2 = w2.to(device=device_idx)
    pg = torch.distributed.new_group(list(range(pgi.world_size)))
    num_experts, hidden_size = w1.shape[0], w1.shape[2]
    epn = num_experts // pgi.world_size
    num_tokens = 128

    # All of microbatch u's tokens, on every rank, go to expert u. Both
    # experts live on rank 0, so balancing has to copy each one into rank
    # 1's prefetch slots.
    set_random_seed(11 + pgi.rank)
    hidden = [
        torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16) / 10
        for _ in range(2)
    ]
    topk_ids = [
        torch.full((num_tokens, 1), u, device="cuda", dtype=torch.int32)
        for u in range(2)
    ]
    topk_weights = torch.ones(num_tokens, 1, device="cuda", dtype=torch.float32)
    with set_current_vllm_config(VllmConfig()):
        expected = [
            torch_experts(hidden[u], w1, w2, topk_weights, topk_ids[u].long())
            for u in range(2)
        ]

    pools, weights = place_local_experts(pg, pgi, w1, w2, num_slot_sets=2)
    buffer_pool, _ = make_moonep_prepare_finalize(
        pg, pgi, hidden_size, num_experts, 1, num_tokens, weights
    )

    def run(slot_sets) -> tuple[list[torch.Tensor], bool]:
        """Returns each microbatch's output and whether microbatch 1's
        prefetch rewrote rows of microbatch 0's slot set on this rank."""
        _, buffer = buffer_pool.get(num_tokens)
        dispatched = []
        for u in range(2):
            tokens_per_expert = torch.bincount(
                topk_ids[u].reshape(-1), minlength=num_experts
            ).to(torch.int32)
            hidden_nvsh, route_weights_nvs, cu_seqlens, plan = buffer.dispatch(
                hidden[u], topk_weights, topk_ids[u], tokens_per_expert
            )
            buffer.prefetch_weight(plan=plan, **slot_sets[u].prefetch_kwargs())
            if u == 0:
                slots_after_ub0 = slot_sets[0].gate[epn:].clone()
            dispatched.append((hidden_nvsh, route_weights_nvs, cu_seqlens, plan))
        rewritten = not torch.equal(slots_after_ub0, slot_sets[0].gate[epn:])
        outputs = []
        for u, (hidden_nvsh, route_weights_nvs, cu_seqlens, plan) in enumerate(
            dispatched
        ):
            expert_out = reference_moonep_experts(
                hidden_nvsh, route_weights_nvs, cu_seqlens, slot_sets[u]
            )
            combined, _, _ = buffer.combine(plan=plan, hidden_nvsh=expert_out)
            outputs.append(combined[:num_tokens].clone())
        return outputs, rewritten

    def close(actual: torch.Tensor, ref: torch.Tensor) -> bool:
        return torch.allclose(actual, ref, atol=6e-2, rtol=6e-2)

    try:
        shared, rewritten = run((weights[0], weights[0]))
        # The scenario must actually reuse slots, or the control proves nothing.
        assert _any_rank(rewritten, pg), "microbatch 1 never reused a prefetch slot"
        assert _any_rank(not close(shared[0], expected[0]), pg), (
            "sharing a slot set did not corrupt microbatch 0"
        )

        separate, _ = run(weights)
        for u in range(2):
            torch.testing.assert_close(separate[u], expected[u], atol=6e-2, rtol=6e-2)
    finally:
        buffer_pool.destroy()
        pools.close()


@multi_gpu_test(num_gpus=2)
@requires_moonep
def test_moonep_dbo_slot_sets_isolate_ubatches():
    set_random_seed(7)
    (_, w1, _, _), (_, w2, _, _) = make_test_weights(16, 256, 512)
    try:
        parallel_launch(2, _moonep_slot_set_isolation, w1, w2)
    except Exception as exc:
        if "MulticastNotAvailableError" in str(exc):
            pytest.skip("NVSwitch multicast not available")
        raise


def _moonep_dbo_microbatches(
    pgi: ProcessGroupInfo,
    w1: torch.Tensor,
    w2: torch.Tensor,
    tokens_per_ubatch: tuple[int, int],
    padding_ubatch: bool,
) -> None:
    """Two real DBO microbatch threads through the modular kernel: the
    hand-offs order the calls prepare(0), prepare(1), finalize(0),
    finalize(1). In steady state the step must not synchronize the host."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.fused_moe.experts.moonep_experts import (
        MoonEPExperts,
    )
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
    from vllm.v1.worker.workspace import init_workspace_manager

    device_idx = torch.accelerator.current_device_index()
    # One workspace per microbatch, as the model runner sets up under DBO.
    init_workspace_manager(torch.device("cuda", device_idx), num_ubatches=2)
    w1 = w1.to(device=device_idx)
    w2 = w2.to(device=device_idx)
    pg = torch.distributed.new_group(list(range(pgi.world_size)))
    num_experts, hidden_size = w1.shape[0], w1.shape[2]
    epn = num_experts // pgi.world_size

    set_random_seed(7 + pgi.rank)
    inputs = [
        TestTensors.make(
            TestConfig(
                topk=4,
                m=m,
                k=hidden_size,
                n=w2.shape[2],
                num_experts=num_experts,
                router_skew=1.0,
            )
        )
        for m in tokens_per_ubatch
    ]
    # Microbatch u routes every token to experts [4u, 4u + 4), all on rank 0,
    # so balancing copies different experts into each microbatch's prefetch
    # slots on rank 1: reading the other microbatch's slot set is wrong.
    for u, t in enumerate(inputs):
        t.topk.copy_(torch.arange(4 * u, 4 * u + 4).expand_as(t.topk))
    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config):
        expected = [
            torch_experts(t.rank_tokens, w1, w2, t.topk_weights, t.topk) for t in inputs
        ]
    if padding_ubatch:
        # A microbatch made only of padding: no valid expert ids.
        inputs[1].topk.fill_(-1)
        expected[1] = torch.zeros_like(inputs[1].rank_tokens)

    max_tokens_per_rank = 128 * ((max(tokens_per_ubatch) + 127) // 128)
    pools, weights = place_local_experts(pg, pgi, w1, w2, num_slot_sets=2)
    buffer_pool, pf = make_moonep_prepare_finalize(
        pg,
        pgi,
        hidden_size,
        num_experts,
        4,
        max_tokens_per_rank,
        weights,
        pass_weights_to_pf=False,
    )
    try:
        with set_current_vllm_config(vllm_config):
            moe_config = make_dummy_moe_config(
                num_experts=num_experts,
                experts_per_token=4,
                hidden_dim=hidden_size,
                intermediate_size=w2.shape[2],
                max_num_tokens=max_tokens_per_rank,
            )
            experts = MoonEPExperts(
                moe_config=moe_config, quant_config=_no_quant_config()
            )
            # What convert_to_unquantized_kernel_format leaves on the layer.
            layer = torch.nn.Module()
            layer._moonep_expert_weights = weights
            experts.process_weights_after_loading(layer)
            kernel = FusedMoEKernel(prepare_finalize=pf, fused_experts=experts)

            compute_stream = torch.cuda.current_stream()
            comm_stream = torch.cuda.Stream()
            forward_contexts = [
                create_forward_context(None, vllm_config) for _ in range(2)
            ]

            def dbo_step() -> list[torch.Tensor]:
                ready = threading.Barrier(3)
                ctxs = make_ubatch_contexts(
                    num_micro_batches=2,
                    compute_stream=compute_stream,
                    comm_stream=comm_stream,
                    forward_contexts=forward_contexts,
                    ready_barrier=ready,
                    schedule="dispatch-combine-overlap",
                )
                outputs: dict[int, torch.Tensor] = {}
                errors: dict[int, BaseException] = {}

                def run(ctx) -> None:
                    t = inputs[ctx.id]
                    try:
                        torch.accelerator.set_device_index(device_idx)
                        with ctx:
                            outputs[ctx.id] = kernel.apply(
                                hidden_states=t.rank_tokens,
                                w1=weights[0].gate,
                                w2=weights[0].down,
                                topk_weights=t.topk_weights,
                                topk_ids=t.topk,
                                activation=MoEActivation.SILU,
                                global_num_experts=num_experts,
                                expert_map=None,
                                apply_router_weight_on_input=False,
                            )
                    except BaseException as e:  # noqa: BLE001
                        errors[ctx.id] = e

                threads = [threading.Thread(target=run, args=(c,)) for c in ctxs]
                for thread in threads:
                    thread.start()
                ready.wait()
                ctxs[0].cpu_wait_event.set()
                for thread in threads:
                    thread.join(timeout=300)
                    assert not thread.is_alive(), "DBO microbatch thread hung"
                if errors:
                    first = next(iter(errors))
                    raise RuntimeError(f"microbatch {first} failed") from errors[first]
                return [outputs[0], outputs[1]]

            # The first step creates the Buffers and compiles MoonEP's kernels.
            warmup = dbo_step()
            torch.accelerator.synchronize()
            for u in range(2):
                torch.testing.assert_close(warmup[u], expected[u], atol=6e-2, rtol=6e-2)

            sync_debug_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                steady = dbo_step()
            finally:
                torch.cuda.set_sync_debug_mode(sync_debug_mode)
            torch.accelerator.synchronize()
            for u in range(2):
                torch.testing.assert_close(steady[u], expected[u], atol=6e-2, rtol=6e-2)
            # Otherwise a microbatch reading the other's slot set goes unnoticed.
            assert _any_rank(
                not torch.equal(weights[0].gate[epn:], weights[1].gate[epn:]), pg
            ), "both microbatches left the same experts in their prefetch slots"
    finally:
        buffer_pool.destroy()
        pools.close()


@pytest.mark.parametrize(
    "tokens_per_ubatch",
    # Same capacity: both microbatches share one MoonEP Buffer.
    # Different capacities: each gets its own Buffer.
    [(200, 200), (200, 1)],
)
@pytest.mark.parametrize("padding_ubatch", [False, True])
@multi_gpu_test(num_gpus=2)
@requires_moonep
def test_moonep_dbo_microbatches(
    tokens_per_ubatch: tuple[int, int], padding_ubatch: bool
):
    set_random_seed(7)
    (_, w1, _, _), (_, w2, _, _) = make_test_weights(32, 512, 1024)
    try:
        parallel_launch(
            2, _moonep_dbo_microbatches, w1, w2, tokens_per_ubatch, padding_ubatch
        )
    except Exception as exc:
        if "MulticastNotAvailableError" in str(exc):
            pytest.skip("NVSwitch multicast not available")
        raise
