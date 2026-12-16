# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepGEMM MegaMoE experts: kernel-layout weight loading, shared-expert fusion,
input staging, and numerics against a dequantized reference for every routed
format, activation and shared-expert fusion in the feature matrix."""

import importlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.utils import multi_gpu_test
from vllm.config.load import LoadConfig
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_BF16,
    MEGA_MOE_FP8_BLOCK_SM90,
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP4_SM90,
    MEGA_MOE_MXFP8,
    MEGA_MOE_NVFP4,
    MEGA_MOE_WEIGHT_FORMATS,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
    MegaMoEWeightSpec,
)
from vllm.model_executor.layers.fused_moe.prepare_megamoe import (
    prepare_megamoe_inputs,
    prepare_megamoe_nvfp4_inputs,
)
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    bind_routed_experts_capturer,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kNvfp4DynamicToken,
)
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.models.ergo.nvidia.mega_moe import ErgoMegaMoEExperts
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import _import_deep_gemm, is_deep_gemm_supported

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="DeepGEMM MegaMoE requires CUDA"
)
is_sm90 = current_platform.is_device_capability(90)
is_sm100 = current_platform.is_device_capability_family(100)
has_sm90_mega_moe = (
    is_sm90
    and is_deep_gemm_supported()
    and hasattr(_import_deep_gemm(), "transform_fp4_sf_for_sm90_mega_moe")
)
requires_sm90_mega_moe_on_sm90 = pytest.mark.skipif(
    is_sm90 and not has_sm90_mega_moe,
    reason="The installed DeepGEMM has no SM90 MegaMoE kernel",
)
requires_sm100 = pytest.mark.skipif(
    not is_sm100, reason="NVFP4 MegaMoE input staging only feeds the SM100 kernel"
)
requires_sm90_or_sm100 = pytest.mark.skipif(
    not (is_sm90 or is_sm100),
    reason="MegaMoE input staging only feeds the SM90 and SM100 kernels",
)
# Hidden-state quantizations of the SM100 and SM90 fp8_fp4_mega_moe kernels.
FP8_HIDDEN_QUANTS = pytest.mark.parametrize(
    "hidden_quant",
    [kMxfp8Dynamic, MEGA_MOE_MXFP4_SM90.hidden_quant],
    ids=["mxfp8", "fp8_128_fp32"],
)


@pytest.fixture(autouse=True)
def skip_mega_moe_support_check(monkeypatch):
    """Skip the MegaMoE support check; kernels are gated per test."""
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe."
        "check_deep_gemm_mega_moe_supported",
        lambda *args: None,
    )


def _make_experts(**kwargs) -> DeepGemmMegaMoEExperts:
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    kwargs.setdefault("activation", MegaMoEActivation())
    kwargs.setdefault("weight_format", MEGA_MOE_MXFP4)
    return DeepGemmMegaMoEExperts(vllm_config, **kwargs)


def _native_megamoe_stats_registration_worker(rank: int, init_method: str) -> None:
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.config.expert_load import ExpertLoadStatsConfig
    from vllm.config.utils import hash_config_cached
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        get_tp_group,
    )
    from vllm.distributed.expert_load import ExpertLoadState
    from vllm.distributed.parallel_state import init_distributed_environment
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        DeepGemmMegaMoEExperts,
        MegaMoEActivation,
    )
    from vllm.v1.worker.expert_load_stats import (
        ExpertLoadStats,
        ExpertLoadStatsGroup,
    )

    world_size = 2
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    stats = None
    stats_group = None
    try:
        torch.accelerator.set_device_index(rank)
        device = torch.device("cuda", rank)
        native_config = VllmConfig(
            expert_load_stats_config=ExpertLoadStatsConfig(
                enabled=True, log_interval=1
            ),
            parallel_config=ParallelConfig(
                tensor_parallel_size=world_size,
                enable_expert_parallel=True,
                enable_eplb=True,
                is_moe_model=True,
                all2all_backend="allgather_reducescatter",
            ),
        )
        native_model_config = SimpleNamespace(
            model="native-test",
            is_moe=True,
            get_num_experts=lambda: 4,
            compile_factors=lambda: {},
            sleep_mode_offload_cudagraph=False,
        )
        native_config.model_config = native_model_config
        with set_current_vllm_config(native_config):
            init_distributed_environment(local_rank=rank)
            ensure_model_parallel_initialized(world_size, 1)
            metadata = ExpertLoadStats.create_metadata_owner(native_config)
            assert metadata is not None
            metadata.register_model(
                hash_config_cached(native_model_config), None, world_size, 2, 1, 4
            )
            with (
                torch.accelerator.device_index(rank),
                patch(
                    "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe."
                    "check_deep_gemm_mega_moe_supported",
                    lambda *args: None,
                ),
            ):
                experts = DeepGemmMegaMoEExperts(
                    native_config,
                    num_experts=4,
                    num_local_experts=2,
                    experts_start_idx=rank * 2,
                    num_logical_experts=4,
                    top_k=2,
                    hidden_size=128,
                    intermediate_size=128,
                    activation=MegaMoEActivation(),
                    weight_format=MEGA_MOE_MXFP4,
                    expert_load_sp_size=world_size,
                    prefix="model.layers.3.moe.experts",
                )
                mismatched_width = DeepGemmMegaMoEExperts(
                    native_config,
                    num_experts=4 if rank == 0 else 6,
                    num_local_experts=2 if rank == 0 else 3,
                    experts_start_idx=rank * (2 if rank == 0 else 3),
                    num_logical_experts=4,
                    top_k=2,
                    hidden_size=128,
                    intermediate_size=128,
                    activation=MegaMoEActivation(),
                    weight_format=MEGA_MOE_MXFP4,
                    expert_load_sp_size=1,
                    prefix="model.layers.4.moe.experts",
                )
                mismatched_layers = [experts]
                if rank == 1:
                    mismatched_layers.append(
                        DeepGemmMegaMoEExperts(
                            native_config,
                            num_experts=4,
                            num_local_experts=2,
                            experts_start_idx=rank * 2,
                            num_logical_experts=4,
                            top_k=2,
                            hidden_size=128,
                            intermediate_size=128,
                            activation=MegaMoEActivation(),
                            weight_format=MEGA_MOE_MXFP4,
                            expert_load_sp_size=1,
                            prefix="model.layers.5.moe.experts",
                        )
                    )

            assert not ExpertLoadStats.agree_registration_layout(
                torch.nn.ModuleList([mismatched_width]), "draft", required=False
            )
            assert not ExpertLoadStats.agree_registration_layout(
                torch.nn.ModuleList(mismatched_layers), "draft", required=False
            )

            assert (
                ExpertLoadStats.create_optional(
                    native_config,
                    torch.nn.ModuleList([experts]),
                    device,
                    attempted=True,
                    model_role="draft",
                )
                is None
            )

            load_owner = ExpertLoadState(device, history_size=0)
            load_state = load_owner.add_model(1, 4)
            load_buffer = load_state.current_buffer
            experts.set_eplb_state(
                0,
                load_buffer,
                torch.arange(4, device=device).view(1, 4, 1),
                torch.ones((1, 4), dtype=torch.int64, device=device),
            )
            experts.eplb_state.expert_load_state = load_state
            stats = ExpertLoadStats.create(
                native_config,
                torch.nn.ModuleList([experts]),
                device,
                map_metadata_owner=metadata,
            )
            assert stats is not None
            assert get_tp_group().rank_in_group == rank
            assert stats.shared_count_observers == [True]
            stats.warmup()
            stats_group = ExpertLoadStatsGroup([stats])
            stats_group.active = True
            stats_group.begin_step(4)
            rank_summary = torch.zeros(
                (1, world_size), dtype=torch.int64, device=device
            )
            stage_rank_summary = stats.reporter._stage_rank_summary

            def capture_rank_summary(*args, **kwargs):
                stage_rank_summary(*args, **kwargs)
                if rank == 0:
                    rank_summary.copy_(args[0])

            stats.reporter._stage_rank_summary = capture_rank_summary
            load_buffer[0].copy_(
                torch.tensor(
                    [1, 2, 0, 0] if rank == 0 else [0, 0, 3, 4],
                    dtype=torch.int32,
                    device=device,
                )
            )
            stats_group.finish_step()
            assert stats.report_snapshot.shape == (1, 1, 4)
            if rank == 0:
                torch.testing.assert_close(
                    rank_summary,
                    torch.tensor([[3, 7]], dtype=torch.int64, device=device),
                )
    finally:
        if stats_group is not None:
            stats_group.close()
        elif stats is not None:
            stats.close()
        destroy_model_parallel()
        destroy_distributed_environment()


@multi_gpu_test(num_gpus=2)
@pytest.mark.distributed
@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.distributed.is_nccl_available(),
    reason="CUDA and NCCL required",
)
def test_native_megamoe_stats_registration():
    import torch.multiprocessing as mp

    from vllm.utils.network_utils import get_open_port

    if not is_deep_gemm_supported():
        pytest.skip("DeepGEMM MegaMoE is unavailable")
    port = get_open_port()
    init_method = f"tcp://127.0.0.1:{port}"
    mp.spawn(
        _native_megamoe_stats_registration_worker,
        args=(init_method,),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("target_eplb_enabled", [False, True])
def test_expert_load_stats_records_standalone_mega_moe(dist_init, target_eplb_enabled):
    if target_eplb_enabled and torch.accelerator.device_count() < 2:
        pytest.skip("PCP=2 stats registration requires two visible GPUs")

    from vllm.config import ParallelConfig, VllmConfig
    from vllm.config.expert_load import ExpertLoadStatsConfig
    from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
        bind_routed_experts_capturer,
    )
    from vllm.v1.worker.expert_load_stats import ExpertLoadStats

    device = torch.device("cuda")
    with device:
        experts = _make_experts(
            num_experts=4,
            num_local_experts=4,
            experts_start_idx=0,
            num_logical_experts=4,
            top_k=2,
            hidden_size=128,
            intermediate_size=128,
            prefix="model.layers.0.moe.experts",
        )

    vllm_config = VllmConfig(
        expert_load_stats_config=ExpertLoadStatsConfig(enabled=True, log_interval=1),
        parallel_config=ParallelConfig(
            tensor_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=2 if target_eplb_enabled else 1,
            enable_expert_parallel=True,
            enable_eplb=target_eplb_enabled,
            is_moe_model=True,
            all2all_backend="deepep_high_throughput",
        ),
    )

    model = torch.nn.ModuleList([experts])
    if target_eplb_enabled:
        stats = ExpertLoadStats.create_optional(
            vllm_config,
            model,
            device,
            attempted=True,
            model_role="draft",
        )
    else:
        stats = ExpertLoadStats.create(vllm_config, model, device)

    assert stats is not None
    assert stats.model_role == ("draft" if target_eplb_enabled else "target")
    assert stats.shared_counts == [None]
    assert experts.capture_fn is None
    assert experts.expert_load_stats_fn is not None
    assert stats.slot_owners[0].tolist() == [0, 0, 0, 0]

    class Capturer:
        def __init__(self):
            self.rows = []

        def capture(self, layer_id, topk_ids):
            self.rows.append((layer_id, topk_ids.clone()))

    capturer = Capturer()
    bind_routed_experts_capturer(torch.nn.ModuleList([experts]), capturer)
    assert experts.capture_fn is not None
    stats.warmup()
    stats.active = True
    stats.begin_step(2)
    topk_ids = torch.tensor([[0, 1], [3, 3]], dtype=torch.int64, device=device)
    experts.capture_fn(topk_ids)
    experts.expert_load_stats_fn(topk_ids)
    assert len(capturer.rows) == 1
    assert capturer.rows[0][0] == 0
    torch.testing.assert_close(capturer.rows[0][1], topk_ids)
    torch.testing.assert_close(
        stats.counts[0],
        torch.tensor([1, 1, 0, 2], dtype=stats.counts.dtype, device=device),
    )
    stats.abort_step()
    stats.close()
    assert experts.expert_load_stats_fn is None
    assert experts.capture_fn is not None


def test_deep_gemm_mega_moe_capture_precedes_eplb(monkeypatch):
    """Routed-experts capture sees logical ids; staging maps them with EPLB."""
    experts = DeepGemmMegaMoEExperts.__new__(DeepGemmMegaMoEExperts)
    torch.nn.Module.__init__(experts)
    monkeypatch.setattr(experts, "_synchronize_first_launch", lambda: None)
    experts.prefix = "model.layers.3.ffn.experts"
    experts.expert_load_stats_fn = None
    experts.max_num_tokens = 4
    experts.num_shared_experts = 0
    experts.shared_spec = None
    experts.weight_format = MEGA_MOE_MXFP4
    experts._kernel_kwargs = {}
    experts._block_m_from_mean_tokens = False
    monkeypatch.setattr(
        experts,
        "get_symm_buffer",
        lambda: SimpleNamespace(
            x=torch.empty(4, 8),
            x_sf=torch.empty(4, 1),
            topk_idx=torch.empty(4, 2),
            topk_weights=torch.empty(4, 2),
        ),
    )
    experts.capture_fn = None
    experts.expert_load_sp_rank = 0
    experts.eplb_state = SimpleNamespace(
        logical_to_physical_map=torch.empty(1),
        expert_load_view=torch.empty(1),
        logical_replica_count=torch.empty(1),
        should_record_tensor=torch.empty(1),
        num_unpadded_tokens_tensors=None,
    )

    topk_ids = torch.tensor([[1, 2], [3, 4]])
    captured: list[tuple[int, torch.Tensor]] = []
    callback_order = []
    experts.expert_load_stats_fn = lambda ids: callback_order.append(("stats", ids))

    class Capturer:
        def capture(self, layer_id, ids):
            captured.append((layer_id, ids))
            callback_order.append(("capture", ids))

    bind_routed_experts_capturer(
        SimpleNamespace(modules=lambda: [experts]),
        Capturer(),
    )

    class StagingReached(Exception):
        pass

    def stage(hidden_states, topk_weights, ids, *args, eplb_state, **kwargs):
        assert captured == [(3, topk_ids)]
        assert callback_order == [("capture", topk_ids), ("stats", topk_ids)]
        assert ids is topk_ids
        assert eplb_state is experts.eplb_state
        raise StagingReached

    monkeypatch.setattr(
        f"{DeepGemmMegaMoEExperts.__module__}.prepare_megamoe_inputs", stage
    )

    with pytest.raises(StagingReached):
        experts(torch.empty(2, 8), torch.empty(2, 2), topk_ids)


@requires_sm90_mega_moe_on_sm90
def test_deep_gemm_mega_moe_weight_loader_uses_ep_expert_ownership():
    experts = _make_experts(
        num_experts=4,
        num_local_experts=2,
        experts_start_idx=2,
        top_k=2,
        hidden_size=128,
        intermediate_size=128,
    )

    nonlocal_weight = torch.ones(128, 64, dtype=torch.uint8)
    assert (
        experts.weight_loader(
            experts.w13_weight,
            nonlocal_weight,
            "experts.w13_weight",
            shard_id="w1",
            expert_id=1,
            return_success=True,
        )
        is False
    )

    # Bytes of two equal positive FP4 codes are the same in every kernel layout.
    w1 = torch.full((128, 64), 0x33, dtype=torch.uint8)
    w3 = torch.full((128, 64), 0x77, dtype=torch.uint8)
    w2 = torch.full((128, 64), 0x11, dtype=torch.uint8)

    assert experts.weight_loader(
        experts.w13_weight,
        w1,
        "experts.w13_weight",
        shard_id="w1",
        expert_id=2,
        return_success=True,
    )
    assert experts.weight_loader(
        experts.w13_weight,
        w3,
        "experts.w13_weight",
        shard_id="w3",
        expert_id=2,
        return_success=True,
    )
    assert experts.weight_loader(
        experts.w2_weight,
        w2,
        "experts.w2_weight",
        shard_id="w2",
        expert_id=2,
        return_success=True,
    )

    interleaved = experts.w13_weight[0].view(torch.uint8).view(16, 2, 8, 64)
    assert torch.equal(interleaved[:, 0], w1.view(16, 8, 64))
    assert torch.equal(interleaved[:, 1], w3.view(16, 8, 64))
    assert torch.equal(experts.w2_weight[0].view(torch.uint8), w2)
    assert torch.count_nonzero(experts.w13_weight[1]) == 0


def _reference_mega_moe_layout(w13, s13, w2, s2):
    """CPU copy of DeepGEMM's transform_weights_for_mega_moe on packed scales."""

    def interleave(t):
        g, n, k = t.shape
        halves = t.view(g, 2, n // 16, 8, k)
        return torch.stack([halves[:, 0], halves[:, 1]], dim=2).reshape(g, n, k)

    def utccp(sf):
        g, mn, k = sf.shape
        return sf.reshape(g, -1, 4, 32, k).transpose(2, 3).reshape(g, mn, k)

    return (
        interleave(w13),
        utccp(interleave(s13.view(torch.int32))),
        w2,
        utccp(s2.view(torch.int32)),
    )


def _make_mega_moe_experts(
    num_local_experts, num_logical_experts, weight_format=MEGA_MOE_MXFP4
):
    return _make_experts(
        num_experts=num_local_experts,
        num_local_experts=num_local_experts,
        experts_start_idx=0,
        top_k=1,
        hidden_size=256,
        intermediate_size=384,
        num_logical_experts=num_logical_experts,
        weight_format=weight_format,
    )


def _mega_moe_checkpoint(experts, num_logical_experts, seed):
    """A random checkpoint, stacked by logical expert, and its shards:
    `(param name, tensor, shard id, expert id)` as model loaders pass them."""
    hidden, inter = experts.hidden_size, experts.intermediate_size
    routed = experts.weight_format.routed
    group = routed.scale_group_k
    shapes = {
        "w13_weight": (num_logical_experts, 2 * inter, hidden // 2),
        "w13_weight_scale": (num_logical_experts, 2 * inter, hidden // group),
        "w2_weight": (num_logical_experts, hidden, inter // 2),
        "w2_weight_scale": (num_logical_experts, hidden, inter // group),
    }
    generator = torch.Generator().manual_seed(seed)
    # Scale exponents within the per-row span the SM90 kernel supports.
    ckpt = {
        name: torch.randint(
            *((118, 130) if name.endswith("scale") else (0, 256)),
            shape,
            dtype=torch.uint8,
            generator=generator,
        )
        for name, shape in shapes.items()
    }
    if routed.has_global_scale:
        for name in ("w13_weight_scale_2", "w2_weight_scale_2", "w2_input_scale"):
            ckpt[name] = torch.rand(num_logical_experts, generator=generator) + 0.5
    shards = []
    for expert_id in range(num_logical_experts):
        for name, tensor in ckpt.items():
            if name.endswith("weight_scale"):
                tensor = tensor.view(routed.scale_dtype)
            if name.startswith("w2_"):
                shards.append((name, tensor[expert_id], "w2", expert_id))
            elif tensor.dim() == 1:
                # w1 and w3 share one global scale.
                shards.append((name, tensor[expert_id], "w1", expert_id))
                shards.append((name, tensor[expert_id], "w3", expert_id))
            else:
                shards.append((name, tensor[expert_id, :inter], "w1", expert_id))
                shards.append((name, tensor[expert_id, inter:], "w3", expert_id))
    return ckpt, shards


def _load_mega_moe_checkpoint_shuffled(experts, num_logical_experts, seed):
    """Load a random checkpoint, one shard per `weight_loader` call in a
    shuffled order, then run post-load processing."""
    ckpt, shards = _mega_moe_checkpoint(experts, num_logical_experts, seed)
    generator = torch.Generator().manual_seed(seed)
    for i in torch.randperm(len(shards), generator=generator).tolist():
        name, loaded_weight, shard_id, expert_id = shards[i]
        # Through the parameter, as model loaders do (reload wraps it).
        param = getattr(experts, name)
        assert param.weight_loader(
            param,
            loaded_weight,
            f"experts.{name}",
            shard_id=shard_id,
            expert_id=expert_id,
            return_success=True,
        )
    experts.process_weights_after_loading()
    return ckpt


def _expected_mega_moe_layout(ckpt, num_local_experts, num_logical_experts):
    physical = torch.arange(num_local_experts) % num_logical_experts
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    ckpt = {name: ckpt[name][physical] for name in names}
    expected = _reference_mega_moe_layout(*ckpt.values())
    is_mxfp4 = ckpt["w13_weight_scale"].shape[-1] * 32 == ckpt["w2_weight"].shape[1]
    if is_sm90 and is_mxfp4:
        # SM90 also relays out the FP4 codes and repacks the scales per row.
        deep_gemm = _import_deep_gemm()
        w13, s13, w2, s2 = (t.cuda() for t in ckpt.values())
        transformed = deep_gemm.transform_weights_for_mega_moe(
            (w13.view(torch.int8), s13.view(torch.int32)),
            (w2.view(torch.int8), s2.view(torch.int32)),
        )
        return tuple(t.cpu() for pair in transformed for t in pair)
    if is_sm100 and is_deep_gemm_supported():
        deep_gemm = _import_deep_gemm()
        w13, s13, w2, s2 = (t.cuda() for t in ckpt.values())
        hidden, inter = w2.shape[1], w2.shape[2] * 2
        if s13.shape[-1] * 16 == hidden:
            # NVFP4: E4M3 bytes packed four per int32, MN-major.
            scales = [
                sf.view(torch.int32).transpose(1, 2).contiguous().transpose(1, 2)
                for sf in (s13, s2)
            ]
        else:
            scales = [
                deep_gemm.transform_sf_into_required_layout(
                    (sf.to(torch.int32) << 23).view(torch.float32),
                    mn,
                    k,
                    (1, 32),
                    num_local_experts,
                )
                for sf, mn, k in ((s13, 2 * inter, hidden), (s2, hidden, inter))
            ]
        (l1, l1_sf), (l2, l2_sf) = deep_gemm.transform_weights_for_mega_moe(
            (w13.view(torch.int8), scales[0]), (w2.view(torch.int8), scales[1])
        )
        for actual, reference in zip((l1, l1_sf, l2, l2_sf), expected):
            assert torch.equal(actual.cpu().view(reference.dtype), reference)
    return expected


def _assert_mega_moe_layout(experts, expected):
    actual = (*experts.l1_weights, *experts.l2_weights)
    for tensor, reference in zip(actual, expected):
        assert torch.equal(tensor.view(reference.dtype), reference)


@requires_sm90_mega_moe_on_sm90
@pytest.mark.parametrize("weight_format", [MEGA_MOE_MXFP4, MEGA_MOE_NVFP4])
def test_deep_gemm_mega_moe_loads_shards_into_kernel_layout(weight_format):
    """Shards in any order, including EPLB replicas, land in DeepGEMM's layout."""
    experts = _make_mega_moe_experts(4, 3, weight_format)
    ckpt = _load_mega_moe_checkpoint_shuffled(experts, 3, seed=0)
    _assert_mega_moe_layout(experts, _expected_mega_moe_layout(ckpt, 4, 3))
    # DeepGEMM's MN-major scale strides.
    group_k = 4 * weight_format.routed.scale_group_k
    assert experts.w13_weight_scale.stride() == (768 * 256 // group_k, 1, 768)
    assert experts.w2_weight_scale.stride() == (256 * 384 // group_k, 1, 256)
    if weight_format.routed.has_global_scale:
        physical = torch.arange(4) % 3
        l1_scale = ckpt["w13_weight_scale_2"][physical]
        assert torch.equal(experts.w13_weight_scale_2, l1_scale.expand(2, 4))
        assert torch.equal(
            experts.w2_weight_scale_2, ckpt["w2_weight_scale_2"][physical]
        )
        assert torch.equal(experts.w2_input_scale, ckpt["w2_input_scale"])
        assert experts.l2_activation_scale == ckpt["w2_input_scale"].max().item()


@requires_sm90_mega_moe_on_sm90
@pytest.mark.parametrize("weight_format", [MEGA_MOE_MXFP4, MEGA_MOE_NVFP4])
def test_deep_gemm_mega_moe_reload_overwrites_kernel_layout_in_place(weight_format):
    """A second load and post-load processing must update the live kernel
    tensors without reallocating."""
    experts = _make_mega_moe_experts(2, 2, weight_format)
    _load_mega_moe_checkpoint_shuffled(experts, 2, seed=0)
    data_ptrs = [t.data_ptr() for t in (*experts.parameters(), *experts.buffers())]
    ckpt = _load_mega_moe_checkpoint_shuffled(experts, 2, seed=1)
    assert [
        t.data_ptr() for t in (*experts.parameters(), *experts.buffers())
    ] == data_ptrs
    _assert_mega_moe_layout(experts, _expected_mega_moe_layout(ckpt, 2, 2))


@requires_sm90_mega_moe_on_sm90
def test_deep_gemm_mega_moe_layerwise_reload():
    """Layerwise reload first loads each real shard into a meta parameter."""
    experts = _make_mega_moe_experts(2, 2)
    _load_mega_moe_checkpoint_shuffled(experts, 2, seed=0)
    record_metadata_for_reloading(experts)
    initialize_layerwise_reload(experts)
    ckpt = _load_mega_moe_checkpoint_shuffled(experts, 2, seed=1)
    finalize_layerwise_reload(experts, model_config=None)
    _assert_mega_moe_layout(experts, _expected_mega_moe_layout(ckpt, 2, 2))


@pytest.mark.skipif(not has_sm90_mega_moe, reason="SM90 repacks MXFP4 scales per row")
def test_deep_gemm_mega_moe_sm90_rejects_scale_rows_beyond_kernel_range():
    """A scale row wider than the SM90 kernel range fails the load, naming the
    shard, and writes nothing."""
    experts = _make_mega_moe_experts(1, 1)
    scale = torch.full((384, 8), 120, dtype=torch.uint8)

    def load():
        experts.weight_loader(
            experts.w13_weight_scale,
            scale,
            "experts.w13_weight_scale",
            shard_id="w3",
            expert_id=0,
        )

    # 11 below the row maximum is the widest row the kernel takes.
    scale[5, 3] = 109
    load()
    loaded = experts.w13_weight_scale.clone()
    scale[5, 3] = 108
    with pytest.raises(ValueError, match=r"expert 0 w3 \(experts.w13_weight_scale\)"):
        load()
    assert torch.equal(experts.w13_weight_scale, loaded)


class _MegaMoEModel(torch.nn.Module):
    """One MegaMoE layer with per-expert checkpoint names,
    `experts.{expert}.{shard}.{param}`, as model loaders map them."""

    def __init__(self, weight_format):
        super().__init__()
        self.experts = _make_mega_moe_experts(4, 3, weight_format)

    def load_weights(self, weights):
        for name, loaded_weight in weights:
            _, expert_id, shard_id, param_name = name.split(".")
            param = getattr(self.experts, param_name)
            param.weight_loader(
                param,
                loaded_weight,
                f"experts.{param_name}",
                shard_id=shard_id,
                expert_id=int(expert_id),
            )


@requires_sm90_mega_moe_on_sm90
@pytest.mark.parametrize(
    "weight_format",
    [
        pytest.param(
            MEGA_MOE_MXFP4,
            marks=pytest.mark.skipif(
                is_sm90, reason="SM90 repacks MXFP4 shards in the loader"
            ),
        ),
        MEGA_MOE_NVFP4,
    ],
)
def test_deep_gemm_mega_moe_load_plan_is_direct_and_matches_cold_start(
    monkeypatch, weight_format
):
    """Every routed-expert name is direct in a load plan, and updates through
    the plan or through `load_weights` in another order end where a cold
    start on the new checkpoint does, at the same addresses."""
    from vllm.distributed.weight_transfer.base import ParamMeta
    from vllm.model_executor.model_loader.reload import (
        finish_reload,
        load_planned,
        plan_loads,
        start_reload,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    model_config = SimpleNamespace(
        word_embeddings_untied_by_checkpoint=False, quantization=None
    )
    device = torch.device("cpu")

    def checkpoint(model, seed):
        _, shards = _mega_moe_checkpoint(model.experts, 3, seed)
        return {f"experts.{e}.{s}.{name}": t for name, t, s, e in shards}

    def cold_start(seed):
        model = _MegaMoEModel(weight_format)
        model.load_weights(checkpoint(model, seed).items())
        process_weights_after_loading(model, model_config, device)
        return model

    def tensors(model):
        return dict((*model.named_parameters(), *model.named_buffers()))

    def assert_matches_cold_start(model, seed):
        fresh = cold_start(seed)
        actual, expected = tensors(model), tensors(fresh)
        assert actual.keys() == expected.keys()
        for name, tensor in actual.items():
            assert torch.equal(tensor, expected[name]), name
            assert tensor.data_ptr() == ptrs[name], f"{name} moved"
        assert model.experts.l2_activation_scale == fresh.experts.l2_activation_scale

    model = cold_start(seed=0)
    ptrs = {name: t.data_ptr() for name, t in tensors(model).items()}
    weights = checkpoint(model, seed=1)
    start_reload(model)
    plan = plan_loads(
        model, [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in weights.items()]
    )
    assert {n: e.reason for n, e in plan.entries.items() if e.writes is None} == {}
    load_planned(model, plan, weights.items())
    finish_reload(model, model_config, device)
    assert_matches_cold_start(model, seed=1)

    weights = list(checkpoint(model, seed=2).items())
    start_reload(model)
    order = torch.randperm(len(weights), generator=torch.Generator().manual_seed(2))
    model.load_weights(weights[i] for i in order.tolist())
    finish_reload(model, model_config, device)
    assert_matches_cold_start(model, seed=2)


@requires_sm90_mega_moe_on_sm90
@pytest.mark.parametrize("weight_format", [MEGA_MOE_MXFP4, MEGA_MOE_NVFP4])
def test_deep_gemm_mega_moe_layerwise_reload_waits_for_the_last_tensor(
    weight_format,
):
    """Layerwise reload does not process the layer before its last checkpoint
    tensor arrives; an over-count of the byte-copied block scales drops loads."""
    from vllm.model_executor.model_loader.reload import layerwise

    model = torch.nn.Module()
    model.experts = _make_mega_moe_experts(4, 3, weight_format)
    _load_mega_moe_checkpoint_shuffled(model.experts, 3, seed=0)
    layerwise.record_metadata_for_reloading(model)
    layerwise.initialize_layerwise_reload(model)
    # Processing resets the layer's info, after which it cannot load.
    info = layerwise.get_layerwise_info(model.experts)
    ckpt, shards = _mega_moe_checkpoint(model.experts, 3, seed=1)
    # Block scales last: an over-count of them would process the layer early.
    shards.sort(key=lambda shard: shard[0].endswith("weight_scale"))
    for name, loaded_weight, shard_id, expert_id in shards:
        assert info.can_load(), "processed before its last tensor"
        param = getattr(model.experts, name)
        param.weight_loader(
            param,
            loaded_weight,
            f"experts.{name}",
            shard_id=shard_id,
            expert_id=expert_id,
        )
    layerwise.finalize_layerwise_reload(model, SimpleNamespace(quantization=None))
    _assert_mega_moe_layout(model.experts, _expected_mega_moe_layout(ckpt, 4, 3))
    if weight_format.routed.has_global_scale:
        assert model.experts.l2_activation_scale == ckpt["w2_input_scale"].max().item()


def test_deep_gemm_mega_moe_nvfp4_l2_scale_covers_every_expert():
    """Every rank quantizes L2 inputs with the max input scale over all experts,
    including those it does not own, so EPLB can move experts between ranks."""
    experts = _make_experts(
        num_experts=4,
        num_local_experts=2,
        experts_start_idx=2,
        top_k=2,
        hidden_size=128,
        intermediate_size=128,
        weight_format=MEGA_MOE_NVFP4,
    )
    assert experts.l2_activation_scale == 1.0
    for expert_id, scale in enumerate((0.5, 4.0, 1.0, 2.0)):
        assert experts.weight_loader(
            experts.w2_input_scale,
            torch.tensor(scale),
            "experts.w2_input_scale",
            shard_id="w2",
            expert_id=expert_id,
            return_success=True,
        )
    experts.process_weights_after_loading()
    assert experts.l2_activation_scale == 4.0
    assert experts.w2_input_scale.tolist() == [0.5, 4.0, 1.0, 2.0]
    # A reload replaces the expert's scale rather than keeping the old max.
    experts.weight_loader(
        experts.w2_input_scale,
        torch.tensor(0.25),
        "experts.w2_input_scale",
        shard_id="w2",
        expert_id=1,
    )
    experts.process_weights_after_loading()
    assert experts.l2_activation_scale == 2.0
    # w2_input_scale is not moved; both w13_weight_scale_2 rows are.
    assert len(experts.get_expert_weights()) == 7
    # A dummy load with a fixed scale starts from it, so graphs capture it.
    fixed = _make_experts(
        num_experts=4,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=2,
        hidden_size=128,
        intermediate_size=128,
        weight_format=MEGA_MOE_NVFP4,
        l2_input_scale=1 / 16,
    )
    DummyModelLoader(LoadConfig()).load_weights(fixed, None)
    fixed.process_weights_after_loading()
    assert fixed.l2_activation_scale == 1 / 16


def test_deep_gemm_mega_moe_nvfp4_eplb_views_move_whole_experts():
    """Swapping two local experts through the EPLB views swaps every expert
    tensor the kernel reads, including both w13_weight_scale_2 rows."""
    experts = _make_mega_moe_experts(2, 2, MEGA_MOE_NVFP4)
    _load_mega_moe_checkpoint_shuffled(experts, 2, seed=0)
    for row, scale in enumerate(experts.w13_weight_scale_2):
        scale.copy_(torch.tensor([1.0, 2.0]) + 10 * row)
    before = {n: p.clone() for n, p in experts.named_parameters()}
    for view in experts.get_expert_weights():
        assert view.shape[0] == 2
        view.copy_(view.flip(0))
    for name, param in experts.named_parameters():
        if name == "w2_input_scale":  # per logical expert, not moved
            assert torch.equal(param, before[name])
        elif name == "w13_weight_scale_2":
            assert torch.equal(param, before[name].flip(1))
        else:
            assert torch.equal(param, before[name].flip(0)), name


def test_deep_gemm_mega_moe_nvfp4_rejects_mismatched_l1_scales():
    """The kernel takes one L1 alpha per expert, so w1 and w3 must agree."""
    experts = _make_mega_moe_experts(1, 1, MEGA_MOE_NVFP4)

    def load(shard_id, scale):
        experts.weight_loader(
            experts.w13_weight_scale_2,
            torch.tensor(scale),
            "experts.w13_weight_scale_2",
            shard_id=shard_id,
            expert_id=0,
        )

    load("w1", 0.5)
    load("w3", 0.5)
    experts.process_weights_after_loading()
    # Checked once all tensors are loaded, so the order does not matter.
    load("w3", 2.0)
    load("w1", 2.0)
    experts.process_weights_after_loading()
    load("w1", 1.0)
    load("w3", 4.0)
    # Each lands in its own row; row 0 (w1) is the kernel's L1 alpha.
    assert experts.w13_weight_scale_2[:, 0].tolist() == [1.0, 4.0]
    with pytest.raises(ValueError, match=r"w1 weight_scale_2 1\.0 != w3 .* 4\.0"):
        experts.process_weights_after_loading()


def test_deep_gemm_mega_moe_nvfp4_skips_post_load_processing_on_meta():
    """A layer still on meta (weight cache) skips post-load processing."""
    experts = _make_mega_moe_experts(1, 1, MEGA_MOE_NVFP4).to("meta")
    experts.process_weights_after_loading()
    assert experts.l2_activation_scale == 1.0


@pytest.mark.parametrize("intermediate_size", [512, 2304])
def test_deep_gemm_mega_moe_preserves_checkpoint_dimensions(intermediate_size):
    """Keep native widths so V4.1 routed and shared experts can fuse."""
    experts = _make_experts(
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=128,
        intermediate_size=intermediate_size,
    )

    assert experts.intermediate_size == intermediate_size
    assert experts.w13_weight.shape == (2, 2 * intermediate_size, 64)
    assert experts.w13_weight_scale.shape == (2, 2 * intermediate_size, 1)
    assert experts.w2_weight.shape == (2, 128, intermediate_size // 2)
    assert experts.w2_weight_scale.shape == (2, 128, intermediate_size // 128)
    transformed = (*experts.l1_weights, *experts.l2_weights)
    for actual, param in zip(transformed, experts.parameters()):
        assert actual.data_ptr() == param.data_ptr()


def _shared_mlp(
    hidden_size,
    shared_size,
    weight_dtype=torch.float8_e4m3fn,
    scale_dtype=torch.float8_e8m0fnu,
    scale_block=(1, 32),
):
    def linear(n, k):
        scale = None
        if scale_dtype is not None:
            scale = torch.empty(n // scale_block[0], k // scale_block[1]).to(
                scale_dtype
            )
        return SimpleNamespace(
            weight=torch.empty(n, k, dtype=weight_dtype), weight_scale_inv=scale
        )

    return SimpleNamespace(
        gate_up_proj=linear(2 * shared_size, hidden_size),
        down_proj=linear(hidden_size, shared_size),
    )


def test_deep_gemm_mega_moe_loads_shared_experts_into_kernel_layout(monkeypatch):
    """Shared expert shards land directly in the MegaMoE kernel layout."""
    monkeypatch.setattr(
        DeepGemmMegaMoEExperts, "_kernel_fuses_shared_experts", lambda self, spec: True
    )
    experts = _make_experts(
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=256,
        intermediate_size=384,
        shared_experts=_shared_mlp(256, 384),
    )
    assert experts.has_fused_shared_experts
    hidden, inter = 256, 384
    generator = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)

    w1, w3, w2 = rand(inter, hidden), rand(inter, hidden), rand(hidden, inter)
    s1, s3, s2 = (
        rand(inter, hidden // 32),
        rand(inter, hidden // 32),
        rand(hidden, inter // 32),
    )
    fp8, e8m0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
    # The down shard arrives as `.w2.` (MTP, DSpark) or `.down_proj.` (mapped).
    for name, data in [
        ("shared_experts.w1.weight", w1.view(fp8)),
        ("shared_experts.w3.weight", w3.view(fp8)),
        ("shared_experts.down_proj.weight", w2.view(fp8)),
        ("shared_experts.w1.weight_scale", s1.view(e8m0)),
        ("shared_experts.w3.weight_scale", s3.view(e8m0)),
        ("shared_experts.w2.weight_scale", s2.view(e8m0)),
    ]:
        loaded = experts.load_shared_expert_weight(f"ffn.{name}", data)
        # Weight tracking checks this name against the registered parameters.
        assert loaded in {f"ffn.experts.{n}" for n, _ in experts.named_parameters()}

    def l1_halves():
        return experts.shared_l1_weight.view(torch.uint8).view(-1, 2, 8, hidden)

    # Every tensor matches DeepGEMM's batched transform of the checkpoint.
    expected = _reference_mega_moe_layout(
        *(t.unsqueeze(0) for t in (torch.cat([w1, w3]), torch.cat([s1, s3]), w2, s2))
    )
    actual = (
        experts.shared_l1_weight,
        experts.shared_l1_weight_scale,
        experts.shared_l2_weight,
        experts.shared_l2_weight_scale,
    )
    for tensor, reference in zip(actual, expected):
        assert torch.equal(tensor.view(reference.dtype), reference[0])
    # A reload of one shard overwrites in place and leaves the other half alone.
    ptr = experts.shared_l1_weight.data_ptr()
    w1b = rand(inter, hidden)
    experts.load_shared_expert_weight("shared_experts.w1.weight", w1b.view(fp8))
    assert experts.shared_l1_weight.data_ptr() == ptr
    assert torch.equal(l1_halves()[:, 0], w1b.view(-1, 8, hidden))
    assert torch.equal(l1_halves()[:, 1], w3.view(-1, 8, hidden))
    with pytest.raises(ValueError):
        experts.load_shared_expert_weight("shared_experts.gate_up_proj.weight", w1)


@pytest.mark.skipif(
    not is_deep_gemm_supported()
    or not hasattr(_import_deep_gemm(), "requantize_fp8_weights_for_sm90_mega_moe"),
    reason="The installed DeepGEMM has no SM90 MegaMoE requantization",
)
def test_deep_gemm_mega_moe_sm90_requantizes_reloaded_shared_shards(monkeypatch):
    """SM90 requantizes the shared shards a load wrote and refuses a weight or a
    scale that arrived alone."""
    monkeypatch.setattr(
        DeepGemmMegaMoEExperts, "_kernel_fuses_shared_experts", lambda self, spec: True
    )
    hidden, inter = 256, 384
    experts = _make_experts(
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=hidden,
        intermediate_size=inter,
        shared_experts=_shared_mlp(hidden, inter),
    )
    experts.weight_format = MEGA_MOE_MXFP4_SM90
    generator = torch.Generator().manual_seed(0)

    def rand(low, high, *shape):
        return torch.randint(low, high, shape, dtype=torch.uint8, generator=generator)

    def checkpoint(n, k):
        # Finite E4M3 codes of both signs; scales that differ within 128 K.
        weight = rand(0, 0x7F, n, k) | (rand(0, 2, n, k) << 7)
        scale = rand(120, 124, n, k // 32)
        return weight.view(torch.float8_e4m3fn), scale.view(torch.float8_e8m0fnu)

    shards = {
        "w1": checkpoint(inter, hidden),
        "w3": checkpoint(inter, hidden),
        "w2": checkpoint(hidden, inter),
    }

    def load(*names):
        for name in names:
            shard, _, kind = name.partition(".")
            tensor = shards[shard][kind == "weight_scale"]
            experts.load_shared_expert_weight(f"shared_experts.{name}", tensor)
        finalize_model_weights(experts)
        return [
            param.data.contiguous().view(torch.uint8).clone()
            for name, param in experts.named_parameters()
            if name.startswith("shared_")
        ]

    everything = [f"{s}.{kind}" for s in shards for kind in ("weight", "weight_scale")]
    clean = load(*everything)
    # One exponent per (row, 128 K): the four bytes of every scale word agree.
    for scale in (experts.shared_l1_weight_scale, experts.shared_l2_weight_scale):
        exponents = scale.contiguous().view(torch.uint8).view(-1, 4)
        assert torch.equal(exponents, exponents[:, :1].expand(-1, 4))

    # Reloading one shard, or everything in another order, lands on the same bytes.
    assert all(map(torch.equal, load("w1.weight", "w1.weight_scale"), clean))
    assert all(map(torch.equal, load("w2.weight_scale", "w2.weight"), clean))
    assert all(map(torch.equal, load(*reversed(everything)), clean))
    # A weight or a scale alone would stay raw under requantized partners.
    for name in ("w3.weight", "w1.weight_scale", "w2.weight"):
        with pytest.raises(ValueError, match=name.partition(".")[0]):
            load(name)
        assert all(map(torch.equal, load(*everything), clean))


def _fake_deep_gemm(with_shared: bool):
    def old_buffer(group): ...

    def old_kernel(y): ...

    def new_buffer(group, num_shared_experts=0, shared_dtype=None): ...

    def new_kernel(y, shared_l1_weights=None, shared_l2_weights=None): ...

    kernel = new_kernel if with_shared else old_kernel
    buffer = new_buffer if with_shared else old_buffer
    return SimpleNamespace(
        get_symm_buffer_for_mega_moe=buffer,
        NVFP4SymmBuffer=buffer,
        fp8_fp4_mega_moe=kernel,
        bf16_mega_moe=kernel,
        nvfp4_mega_moe=kernel,
        get_block_m_for_mega_moe=lambda *args: 0,
        get_block_m_for_nvfp4_mega_moe=lambda *args: 0,
    )


@pytest.mark.parametrize(
    "weight_format,weight_dtype,scale_dtype,scale_block,shared_size,api,fused",
    [
        (
            MEGA_MOE_MXFP4,
            torch.float8_e4m3fn,
            torch.float8_e8m0fnu,
            (128, 128),
            128,
            True,
            True,
        ),
        (MEGA_MOE_MXFP4, torch.float8_e4m3fn, torch.uint8, (1, 32), 256, True, True),
        (
            MEGA_MOE_MXFP4,
            torch.float8_e4m3fn,
            torch.float8_e8m0fnu,
            (128, 128),
            128,
            False,
            False,
        ),
        (MEGA_MOE_MXFP4, torch.bfloat16, None, None, 128, True, False),
        (
            MEGA_MOE_MXFP4,
            torch.float8_e4m3fn,
            torch.float32,
            (128, 128),
            128,
            True,
            False,
        ),
        (MEGA_MOE_MXFP4, torch.float8_e4m3fn, torch.uint8, (1, 16), 128, True, False),
        # A TP-sharded shared MLP is not a whole multiple of the routed expert.
        (MEGA_MOE_MXFP4, torch.float8_e4m3fn, torch.uint8, (1, 32), 64, True, False),
        (MEGA_MOE_BF16, torch.bfloat16, None, None, 128, True, True),
        (MEGA_MOE_BF16, torch.float8_e4m3fn, torch.uint8, (1, 32), 128, True, False),
        (MEGA_MOE_NVFP4, torch.float8_e4m3fn, torch.uint8, (1, 32), 256, True, True),
        (MEGA_MOE_NVFP4, torch.bfloat16, None, None, 128, True, True),
        (MEGA_MOE_NVFP4, torch.bfloat16, None, None, 128, False, False),
        # NVFP4-style E4M3 block scales are not MXFP8.
        (
            MEGA_MOE_NVFP4,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            (1, 16),
            128,
            True,
            False,
        ),
    ],
)
def test_deep_gemm_mega_moe_decides_shared_fusion_at_construction(
    monkeypatch,
    weight_format,
    weight_dtype,
    scale_dtype,
    scale_block,
    shared_size,
    api,
    fused,
):
    """Fuse only shared experts in the format's shared precision, shaped as whole
    routed experts, and only when the installed kernel takes them."""
    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm", lambda: _fake_deep_gemm(api)
    )
    experts = _make_experts(
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=256,
        intermediate_size=128,
        weight_format=weight_format,
        shared_experts=_shared_mlp(
            256, shared_size, weight_dtype, scale_dtype, scale_block
        ),
    )

    assert experts.num_shared_experts == (shared_size // 128 if fused else 0)
    assert hasattr(experts, "shared_l1_weight") == fused
    if fused:
        assert experts.shared_spec in weight_format.shared
        assert experts.shared_l1_weight.dtype == weight_dtype


def test_deep_gemm_mega_moe_rejects_unsupported_activation():
    with pytest.raises(NotImplementedError, match="situ"):
        _make_experts(
            num_experts=2,
            num_local_experts=2,
            experts_start_idx=0,
            top_k=1,
            hidden_size=128,
            intermediate_size=128,
            weight_format=MEGA_MOE_BF16,
            activation=MegaMoEActivation("situ"),
        )
    with pytest.raises(ValueError, match="SiTU takes no clamp"):
        MegaMoEActivation("situ", clamp=10.0)


@pytest.mark.parametrize("fused", [False, True])
def test_deep_gemm_mega_moe_adds_unfused_shared_expert_once(monkeypatch, fused):
    """The fusion decided at init fixes the launch; forward adds only an
    unfused shared expert, and refuses one the layer already fused."""
    monkeypatch.setattr(
        DeepGemmMegaMoEExperts, "_kernel_fuses_shared_experts", lambda self, spec: True
    )
    launches = []

    def kernel(y, l1, l2, symm_buffer, **kwargs):
        launches.append(kwargs)
        y.fill_(1)

    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm",
        lambda: SimpleNamespace(
            fp8_fp4_mega_moe=kernel, get_block_m_for_mega_moe=lambda *args: 8
        ),
    )
    module = "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"
    monkeypatch.setattr(f"{module}.prepare_megamoe_inputs", lambda *a, **k: None)
    monkeypatch.setattr(f"{module}.get_ep_group", lambda: SimpleNamespace(world_size=1))
    shared = _shared_mlp(128, 128 if fused else 64)
    experts = _make_experts(
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=128,
        intermediate_size=128,
        shared_experts=shared,
    )
    assert experts.has_fused_shared_experts == fused
    symm_buffer = SimpleNamespace(
        x=torch.empty(4, 128),
        x_sf=torch.empty(4, 1),
        topk_idx=torch.empty(4, 1),
        topk_weights=torch.empty(4, 1),
        shared_l1_acts_sf=torch.empty(128, 1),
        num_max_tokens_per_rank=4,
    )
    monkeypatch.setattr(experts, "get_symm_buffer", lambda: symm_buffer)
    monkeypatch.setattr(experts, "_synchronize_first_launch", lambda: None)

    def shared_experts(x):
        return torch.full_like(x, 2)

    hidden_states = torch.zeros(2, 128, dtype=torch.bfloat16)
    topk = (torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int64))
    if fused:
        with pytest.raises(ValueError, match="pass shared_experts=None"):
            experts(hidden_states, *topk, shared_experts)
        output = experts(hidden_states, *topk)
    else:
        output = experts(hidden_states, *topk, shared_experts)

    assert torch.all(output == (1 if fused else 3))
    assert ("shared_l1_weights" in launches[-1]) == fused


@pytest.mark.parametrize("dp_num_tokens", [None, [0, 2, 4, 3]])
@pytest.mark.parametrize("build", ["new", "old", "upstream_only"])
@pytest.mark.parametrize(
    "weight_format,shared_dtype",
    [
        (MEGA_MOE_MXFP4, torch.float8_e4m3fn),
        (MEGA_MOE_NVFP4, torch.float8_e4m3fn),
        (MEGA_MOE_NVFP4, torch.bfloat16),
        (MEGA_MOE_BF16, torch.bfloat16),
    ],
)
def test_deep_gemm_mega_moe_block_m_follows_mean_tokens_per_rank(
    monkeypatch, weight_format, shared_dtype, build, dp_num_tokens
):
    """Each rank's experts receive the tokens of every rank, so with uneven DP
    ranks the kernel picks BLOCK_M from the mean tokens per EP rank
    (`num_tokens_for_block_m`), and scaled shared-expert inputs are laid out by
    the BLOCK_M of the same count. Builds whose SM100 kernels do not run the
    argument keep this rank's count: older ones, and ones with only upstream's
    `*_inference` argument, whose `fp8_fp4_mega_moe` still asserts SM90."""
    monkeypatch.setattr(
        DeepGemmMegaMoEExperts, "_kernel_fuses_shared_experts", lambda self, spec: True
    )
    launches, block_m_num_tokens, staged_block_m = [], [], []

    def with_hint(y, l1, l2, symm_buffer, num_tokens_for_block_m=None, **kwargs):
        launches.append(num_tokens_for_block_m)

    def sm90_hint(y, l1, l2, symm_buffer, num_tokens_for_block_m=None, **kwargs):
        assert is_sm90 or num_tokens_for_block_m is None, "SM90-only"
        launches.append(num_tokens_for_block_m)

    def without_hint(y, l1, l2, symm_buffer, **kwargs):
        assert "num_tokens_for_block_m" not in kwargs
        launches.append(None)

    def get_block_m(num_ranks, num_experts, num_max_tokens, num_tokens, *args):
        block_m_num_tokens.append(num_tokens)
        return 8

    def stage(*args, shared_block_m=None, **kwargs):
        staged_block_m.append(shared_block_m)

    new = build == "new"
    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm",
        lambda: SimpleNamespace(
            fp8_fp4_mega_moe=with_hint if new else sm90_hint,
            fp8_fp4_mega_moe_inference=without_hint if build == "old" else with_hint,
            bf16_mega_moe=with_hint if new else without_hint,
            nvfp4_mega_moe=with_hint if new else without_hint,
            get_block_m_for_mega_moe=get_block_m,
            get_block_m_for_nvfp4_mega_moe=get_block_m,
        ),
    )
    module = "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"
    dp_metadata = None
    if dp_num_tokens is not None:
        dp_metadata = SimpleNamespace(
            num_tokens_across_dp_cpu=torch.tensor(dp_num_tokens)
        )
    forward_context = SimpleNamespace(dp_metadata=dp_metadata, is_padding=None)
    monkeypatch.setattr(f"{module}.prepare_megamoe_inputs", stage)
    monkeypatch.setattr(f"{module}.prepare_megamoe_nvfp4_inputs", stage)
    monkeypatch.setattr(f"{module}.is_forward_context_available", lambda: True)
    monkeypatch.setattr(f"{module}.get_forward_context", lambda: forward_context)
    monkeypatch.setattr(f"{module}.get_ep_group", lambda: SimpleNamespace(world_size=4))
    scaled = shared_dtype == torch.float8_e4m3fn
    experts = _make_experts(
        num_experts=8,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=128,
        intermediate_size=128,
        weight_format=weight_format,
        shared_experts=_shared_mlp(
            128, 128, shared_dtype, torch.float8_e8m0fnu if scaled else None
        ),
    )
    assert experts.has_fused_shared_experts
    symm_buffer = SimpleNamespace(
        x=torch.empty(4, 128),
        x_sf=torch.empty(4, 1),
        x_scales=torch.empty(4),
        topk_idx=torch.empty(4, 1),
        topk_weights=torch.empty(4, 1),
        shared_l1_acts=torch.empty(4, 128),
        shared_l1_acts_sf=torch.empty(128, 1),
        num_max_tokens_per_rank=4,
    )
    monkeypatch.setattr(experts, "get_symm_buffer", lambda: symm_buffer)
    monkeypatch.setattr(experts, "_synchronize_first_launch", lambda: None)

    hidden_states = torch.zeros(2, 128, dtype=torch.bfloat16)
    experts(hidden_states, torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int64))

    # SM90 hosts run the SM90 kernel, which always takes the hint
    takes_hint = new or experts.weight_format.sm90
    assert experts._block_m_from_mean_tokens == takes_hint
    # 2 local tokens; cdiv(0 + 2 + 4 + 3, 4 EP ranks) = 3 with DP metadata
    mean_num_tokens = 2 if dp_num_tokens is None else 3
    assert launches == [mean_num_tokens if takes_hint else None]
    expected = [mean_num_tokens if takes_hint else 2] if scaled else []
    assert block_m_num_tokens == expected
    assert staged_block_m == [8 if scaled else None]


def _deep_gemm_module(name: str):
    """`deep_gemm.<name>` of the DeepGEMM vLLM runs: loading the vendored
    copy's extension next to an external `deep_gemm` aborts the process."""
    from vllm.utils.deep_gemm import _import_deep_gemm

    return importlib.import_module(f"{_import_deep_gemm().__name__}.{name}")


def _reference_fp8_cast(x: torch.Tensor, hidden_quant):
    """DeepGEMM's cast: packed UE8M0 per 32 K, or the bits of FP32 scales per 128 K."""
    per_token_cast_to_fp8 = _deep_gemm_module("utils").per_token_cast_to_fp8

    if hidden_quant.scale.dtype == torch.float32:
        x_fp8, sf = per_token_cast_to_fp8(x, use_ue8m0=False, gran_k=128)
        return x_fp8, sf.contiguous().view(torch.int32)
    return per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)


@requires_sm90_or_sm100
@FP8_HIDDEN_QUANTS
@pytest.mark.parametrize("num_tokens", [7, 63, 64, 65, 127, 128, 135, 434, 1025, 16384])
@pytest.mark.parametrize("hidden_size", [256, 5120])
def test_prepare_megamoe_inputs_is_bitwise_exact(num_tokens, hidden_size, hidden_quant):
    device = torch.device("cuda")
    top_k = 8

    generator = torch.Generator(device=device)
    generator.manual_seed(0)
    hidden_states = (
        torch.randn(
            num_tokens,
            hidden_size,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        * 17.0
    ).to(torch.bfloat16)
    hidden_states[0, :32] = 0
    hidden_states[1, 32:64] = 1.0e-6
    hidden_states[2, 64:96] = -1.0e-6

    topk_ids = torch.randint(
        0,
        256,
        (num_tokens, top_k),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    topk_weights = torch.randn(
        num_tokens,
        top_k,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )

    ref_x, ref_x_sf = _reference_fp8_cast(hidden_states, hidden_quant)
    ref_topk_idx = topk_ids.to(torch.int64)
    ref_topk_weights = topk_weights.clone()

    fused_x = torch.empty_like(ref_x)
    fused_x_sf = torch.empty_like(ref_x_sf)
    fused_topk_idx = torch.empty_like(ref_topk_idx)
    fused_topk_weights = torch.empty_like(ref_topk_weights)

    prepare_megamoe_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        fused_x,
        fused_x_sf,
        fused_topk_idx,
        fused_topk_weights,
        hidden_quant=hidden_quant,
    )
    torch.accelerator.synchronize()

    assert torch.equal(fused_x.view(torch.uint8), ref_x.view(torch.uint8))
    assert torch.equal(fused_x_sf, ref_x_sf)
    assert torch.equal(fused_topk_idx, ref_topk_idx)
    assert torch.equal(
        fused_topk_weights.view(torch.uint8),
        ref_topk_weights.view(torch.uint8),
    )


@requires_sm100
@pytest.mark.parametrize("nvfp4", [False, True])
@pytest.mark.parametrize(
    "num_tokens, num_unpadded_tokens, token_offset",
    [(7, 4, 0), (100, 97, 0), (4, 5, 4)],
)
@pytest.mark.parametrize("use_padding_mask", [False, True])
def test_prepare_megamoe_eplb_maps_and_records_under_graph_replay(
    monkeypatch,
    nvfp4,
    num_tokens,
    num_unpadded_tokens,
    token_offset,
    use_padding_mask,
):
    """Fused EPLB staging maps each routed id to a replica of its logical expert
    and records unpadded load, and a replayed graph sees map and record-flag
    updates."""
    from vllm.distributed.eplb.eplb_state import EplbLayerState, compute_logical_maps

    device = torch.device("cuda")
    hidden_size, top_k = 256, 6
    hidden = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)
    ids = torch.arange(num_tokens * top_k, device=device).reshape(-1, top_k) % 8
    ids = ids.int()
    ids[1, 0], ids[2, 0] = -1, 8
    weights = torch.rand(num_tokens, top_k, device=device)
    padding = (
        torch.arange(num_tokens, device=device) >= num_unpadded_tokens - token_offset
        if token_offset
        else torch.arange(num_tokens, device=device) % 11 == 0
    )
    replicas = torch.tensor([1, 2, 3, 1, 1, 1, 1, 1])
    num_physical = int(replicas.sum())
    mapping, counts = compute_logical_maps(
        torch.arange(8).repeat_interleave(replicas), 8
    )
    # Spare slots make the map stride differ from the max replica count.
    mapping = F.pad(mapping, (0, 2), value=-1)
    num_unpadded = [
        torch.tensor(0, dtype=torch.int32, device=device),
        torch.tensor(num_unpadded_tokens, dtype=torch.int32, device=device),
    ]
    state = EplbLayerState(
        logical_to_physical_map=mapping.to(device),
        logical_replica_count=counts.to(device),
        expert_load_view=torch.zeros(num_physical, dtype=torch.int32, device=device),
        should_record_tensor=torch.tensor(True, device=device),
        num_unpadded_tokens_tensors=num_unpadded,
    )
    # Staging must read this ubatch's count; ubatch 0 would record nothing.
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.prepare_megamoe.dbo_current_ubatch_id",
        lambda: 1,
    )
    topk_idx = torch.empty(num_tokens, top_k, dtype=torch.int64, device=device)
    topk_weights = torch.empty_like(weights)
    if nvfp4:
        x = torch.empty(num_tokens, hidden_size // 2, dtype=torch.int8, device=device)
        x_sf = torch.empty(
            num_tokens, hidden_size // 64, dtype=torch.int32, device=device
        )
        x_scales = torch.empty(num_tokens, device=device)

        def stage():
            prepare_megamoe_nvfp4_inputs(
                hidden,
                weights,
                ids,
                x,
                x_sf,
                x_scales,
                topk_idx,
                topk_weights,
                is_padding=padding if use_padding_mask else None,
                eplb_state=state,
                token_offset=token_offset,
            )
    else:
        x = torch.empty(
            num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device=device
        )
        x_sf = torch.empty(
            num_tokens, hidden_size // 128, dtype=torch.int32, device=device
        )

        def stage():
            prepare_megamoe_inputs(
                hidden,
                weights,
                ids,
                x,
                x_sf,
                topk_idx,
                topk_weights,
                is_padding=padding if use_padding_mask else None,
                eplb_state=state,
                token_offset=token_offset,
            )

    stage()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage()
    physical = state.logical_to_physical_map
    record_flag, load = state.should_record_tensor, state.expert_load_view
    assert physical is not None and record_flag is not None and load is not None
    logical = (
        (torch.where(padding[:, None], -1, ids) if use_padding_mask else ids)
        .long()
        .cpu()
    )
    valid = (logical >= 0) & (logical < 8)
    unpadded = torch.arange(num_tokens)[:, None] + token_offset < num_unpadded_tokens
    for record in (False, True):
        physical.copy_(
            torch.where(physical >= 0, num_physical - 1 - physical, physical)
        )
        record_flag.fill_(record)
        load.zero_()
        graph.replay()
        physical_to_logical = torch.full((num_physical,), -1, dtype=torch.long)
        for expert, slots in enumerate(physical.cpu()):
            physical_to_logical[slots[slots >= 0]] = expert
        mapped = topk_idx.cpu()
        assert (mapped[~valid] == -1).all()
        assert torch.equal(physical_to_logical[mapped[valid]], logical[valid])
        recorded = mapped[valid & unpadded] if record else mapped.new_empty(0)
        expected_load = torch.bincount(recorded, minlength=num_physical)
        assert torch.equal(load.cpu(), expected_load.to(load.dtype))
    for expert, replica_count in enumerate(replicas.tolist()):
        if replica_count < 2:
            continue
        expert_routes = (logical == expert) & valid & unpadded
        route_rows = expert_routes.any(dim=1).nonzero().flatten()
        replica_indices = ((route_rows * 2654435769) & 0xFFFFFFFF) % replica_count
        if replica_indices.unique().numel() > 1:
            assert mapped[expert_routes].unique().numel() > 1


def _shared_sf_tma_layout(sf: torch.Tensor, block_m: int) -> torch.Tensor:
    """Scatter per-token scales into DeepGEMM's padded MN-major UTCCP pages."""
    aligned_block_m = (block_m + 127) // 128 * 128
    num_rows = (sf.shape[0] + block_m - 1) // block_m * aligned_block_m
    m = torch.arange(sf.shape[0], device=sf.device)
    local = m % block_m
    rows = (
        m // block_m * aligned_block_m
        + local // 128 * 128
        + local % 32 * 4
        + local % 128 // 32
    )
    out = sf.new_zeros(num_rows, sf.shape[1])
    out[rows] = sf
    return out


@requires_sm90_or_sm100
@FP8_HIDDEN_QUANTS
@pytest.mark.parametrize("shared_block_m", [8, 16, 32, 64, 96, 128, 192])
def test_prepare_megamoe_inputs_stages_shared_scale_tma_layout(
    shared_block_m, hidden_quant
):
    device = torch.device("cuda")
    num_tokens = shared_block_m + 7
    hidden_size = 256
    top_k = 8
    generator = torch.Generator(device=device)
    generator.manual_seed(shared_block_m)
    hidden_states = torch.randn(
        num_tokens,
        hidden_size,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    topk_ids = torch.randint(
        0,
        256,
        (num_tokens, top_k),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    topk_weights = torch.randn(
        num_tokens,
        top_k,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )

    ref_x, ref_x_sf = _reference_fp8_cast(hidden_states, hidden_quant)
    ref_shared_x_sf = _shared_sf_tma_layout(ref_x_sf, shared_block_m)
    num_shared_rows = ref_shared_x_sf.shape[0]

    fused_x = torch.empty_like(ref_x)
    fused_x_sf = torch.empty_like(ref_x_sf)
    fused_shared_storage = torch.full(
        (hidden_size // 128, num_shared_rows),
        -1,
        dtype=torch.int32,
        device=device,
    )
    fused_shared_x_sf = fused_shared_storage.t()
    fused_topk_idx = torch.empty_like(topk_ids, dtype=torch.int64)
    fused_topk_weights = torch.empty_like(topk_weights)

    prepare_megamoe_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        fused_x,
        fused_x_sf,
        fused_topk_idx,
        fused_topk_weights,
        shared_x_sf=fused_shared_x_sf,
        shared_block_m=shared_block_m,
        hidden_quant=hidden_quant,
    )
    torch.accelerator.synchronize()

    populated = ref_shared_x_sf != 0
    assert torch.equal(fused_x.view(torch.uint8), ref_x.view(torch.uint8))
    assert torch.equal(fused_x_sf, ref_x_sf)
    assert torch.equal(fused_shared_x_sf[populated], ref_shared_x_sf[populated])
    assert torch.all(fused_shared_x_sf[~populated] == -1)


@requires_sm90_or_sm100
@pytest.mark.parametrize("quantize", [True, False])
@pytest.mark.parametrize("nonfinite_padding", [False, True])
@pytest.mark.parametrize("num_tokens", [7, 65, 135])
def test_prepare_megamoe_inputs_masks_padding(nonfinite_padding, num_tokens, quantize):
    """Padded tokens are unrouted; BF16 dispatch copies the hidden states."""
    per_token_cast_to_fp8 = _deep_gemm_module("utils").per_token_cast_to_fp8

    device = torch.device("cuda")
    hidden_size = 256
    top_k = 8

    generator = torch.Generator(device=device)
    generator.manual_seed(1)
    hidden_states = torch.randn(
        num_tokens,
        hidden_size,
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    topk_ids = torch.randint(
        0,
        256,
        (num_tokens, top_k),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    topk_weights = torch.randn(
        num_tokens,
        top_k,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    is_padding = torch.zeros(num_tokens, device=device, dtype=torch.bool)
    is_padding[1::3] = True
    is_padding[-1] = True
    if nonfinite_padding:
        topk_weights[is_padding] = float("nan")

    if quantize:
        ref_x, ref_x_sf = per_token_cast_to_fp8(
            hidden_states,
            use_ue8m0=True,
            gran_k=32,
            use_packed_ue8m0=True,
        )
    else:
        ref_x, ref_x_sf = hidden_states, None
    ref_topk_idx = topk_ids.to(torch.int64)
    ref_topk_idx[is_padding] = -1
    ref_topk_weights = topk_weights.clone()
    ref_topk_weights[is_padding] = 0.0

    fused_x = torch.empty_like(ref_x)
    fused_x_sf = None if ref_x_sf is None else torch.empty_like(ref_x_sf)
    fused_topk_idx = torch.empty_like(ref_topk_idx)
    fused_topk_weights = torch.empty_like(ref_topk_weights)

    prepare_megamoe_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        fused_x,
        fused_x_sf,
        fused_topk_idx,
        fused_topk_weights,
        is_padding=is_padding,
        hidden_quant=kMxfp8Dynamic if quantize else None,
    )
    torch.accelerator.synchronize()

    assert torch.equal(fused_x.view(torch.uint8), ref_x.view(torch.uint8))
    if quantize:
        assert torch.equal(fused_x_sf, ref_x_sf)
    assert torch.equal(fused_topk_idx, ref_topk_idx)
    assert torch.equal(
        fused_topk_weights.view(torch.uint8),
        ref_topk_weights.view(torch.uint8),
    )


@requires_sm100
@pytest.mark.parametrize("shared", [None, "mxfp8", "bf16"])
@pytest.mark.parametrize("num_tokens", [0, 7, 65, 135, 600])
def test_prepare_megamoe_nvfp4_inputs_is_bitwise_exact(num_tokens, shared):
    """Per-token NVFP4 dispatch, shared-expert inputs, unrouted padding and the
    L2 alphas match DeepGEMM's reference quantizers bit for bit."""
    per_token_cast_to_fp8 = _deep_gemm_module("utils").per_token_cast_to_fp8
    per_token_cast_to_nvfp4 = _deep_gemm_module("utils.nvfp4").per_token_cast_to_nvfp4

    device = torch.device("cuda")
    hidden_size, top_k, shared_block_m = 5120, 8, 32
    generator = torch.Generator(device=device).manual_seed(num_tokens)
    # Rows span four decades, which one tensor-wide scale cannot cover.
    row_scale = torch.logspace(-3, 1, max(num_tokens, 1), device=device)
    hidden_states = (
        torch.randn(num_tokens, hidden_size, device=device, generator=generator)
        * row_scale[:num_tokens, None]
    ).bfloat16()
    if num_tokens:
        hidden_states[0] = 0
    topk_ids = torch.randint(
        0, 256, (num_tokens, top_k), device=device, generator=generator
    ).int()
    topk_weights = torch.rand(num_tokens, top_k, device=device, generator=generator)
    is_padding = torch.zeros(num_tokens, device=device, dtype=torch.bool)
    is_padding[1::3] = True
    w2_global_scale = torch.rand(6, device=device, generator=generator)

    x = torch.empty(num_tokens, hidden_size // 2, dtype=torch.int8, device=device)
    x_sf = torch.empty(num_tokens, hidden_size // 64, dtype=torch.int32, device=device)
    x_scales = torch.empty(num_tokens, device=device)
    topk_idx_out = torch.empty(num_tokens, top_k, dtype=torch.int64, device=device)
    topk_weights_out = torch.empty_like(topk_weights)
    l2_alpha = torch.empty_like(w2_global_scale)
    shared_x = shared_x_sf = None
    if shared is not None:
        dtype = torch.float8_e4m3fn if shared == "mxfp8" else torch.bfloat16
        shared_x = torch.empty(num_tokens, hidden_size, dtype=dtype, device=device)
    if shared == "mxfp8":
        ref_shared_x, ref_shared_x_sf = per_token_cast_to_fp8(
            hidden_states, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
        )
        ref_shared_x_sf = _shared_sf_tma_layout(ref_shared_x_sf, shared_block_m)
        shared_x_sf = torch.full_like(ref_shared_x_sf.t(), -1).t()

    prepare_megamoe_nvfp4_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        x,
        x_sf,
        x_scales,
        topk_idx_out,
        topk_weights_out,
        is_padding=is_padding,
        shared_x=shared_x,
        shared_x_sf=shared_x_sf,
        shared_block_m=shared_block_m if shared == "mxfp8" else None,
        w2_global_scale=w2_global_scale,
        l2_alpha=l2_alpha,
        l2_activation_scale=0.37,
    )
    torch.accelerator.synchronize()

    # Written even without local tokens: other ranks route to these experts.
    assert torch.equal(l2_alpha, w2_global_scale * 0.37)
    ref_x_scales = hidden_states.float().abs().amax(-1).clamp_min(1e-12) * (1 / 2688)
    ref_x, ref_x_sf = per_token_cast_to_nvfp4(
        hidden_states.float() / ref_x_scales[:, None]
    )
    assert torch.equal(x_scales, ref_x_scales)
    assert torch.equal(x, ref_x)
    assert torch.equal(x_sf, ref_x_sf)
    ref_topk_idx = topk_ids.long().masked_fill(is_padding[:, None], -1)
    assert torch.equal(topk_idx_out, ref_topk_idx)
    ref_weights = topk_weights.masked_fill(is_padding[:, None], 0.0)
    assert torch.equal(topk_weights_out, ref_weights)
    if shared == "bf16":
        assert torch.equal(shared_x, hidden_states)
    elif shared == "mxfp8":
        assert shared_x is not None and shared_x_sf is not None
        assert torch.equal(shared_x.view(torch.uint8), ref_shared_x.view(torch.uint8))
        populated = ref_shared_x_sf != 0
        assert torch.equal(shared_x_sf[populated], ref_shared_x_sf[populated])
        assert torch.all(shared_x_sf[~populated] == -1)


NUM_EXPERTS, TOP_K, HIDDEN, INTER, NUM_TOKENS = 8, 2, 512, 256, 48

ACTIVATIONS = {
    "swiglu": MegaMoEActivation(),
    "swiglu_clamp": MegaMoEActivation(clamp=0.5),
    "swiglu_alpha_beta": MegaMoEActivation(alpha=1.702, beta=1.0),
    "situ": MegaMoEActivation("situ", alpha=2.0, beta=3.0),
}


def _quantize(w: torch.Tensor, spec: MegaMoEWeightSpec):
    """Return checkpoint `(weight, scale, global_scale)` and the dequantized
    weight; NVFP4 takes `global_scale` as `weight_scale_2`."""
    dg_math = _deep_gemm_module("utils.math")
    cast_back_from_fp4 = dg_math.cast_back_from_fp4
    cast_back_from_fp8 = dg_math.cast_back_from_fp8
    per_token_cast_to_fp4 = dg_math.per_token_cast_to_fp4
    per_token_cast_to_fp8 = dg_math.per_token_cast_to_fp8
    dg_nvfp4 = _deep_gemm_module("utils.nvfp4")
    cast_back_from_nvfp4 = dg_nvfp4.cast_back_from_nvfp4
    per_token_cast_to_nvfp4 = dg_nvfp4.per_token_cast_to_nvfp4

    if spec.scale_group_k is None:
        return w, None, None, w.float()
    if spec.has_global_scale:
        global_scale = w.float().abs().amax().item() / 2688
        q, sf = per_token_cast_to_nvfp4(w, global_scale)
        deq = cast_back_from_nvfp4(q, sf, global_scale)
        return q, sf.view(torch.float8_e4m3fn), torch.tensor(global_scale), deq
    if spec.values_per_element == 2:
        q, sf = per_token_cast_to_fp4(w, use_ue8m0=True, gran_k=32)
        deq = cast_back_from_fp4(q, sf, gran_k=32)
    else:
        q, sf = per_token_cast_to_fp8(w, use_ue8m0=True, gran_k=32)
        deq = cast_back_from_fp8(q, sf, gran_k=32)
    return q, (sf.view(torch.int32) >> 23).to(torch.uint8), None, deq


def _round_trip(x: torch.Tensor, quant, nvfp4_scale: float | None = None):
    """What the kernel computes on: x after `quant` (None keeps BF16)."""
    dg_math = _deep_gemm_module("utils.math")
    cast_back_from_fp8 = dg_math.cast_back_from_fp8
    per_token_cast_to_fp8 = dg_math.per_token_cast_to_fp8
    dg_nvfp4 = _deep_gemm_module("utils.nvfp4")
    cast_back_from_nvfp4 = dg_nvfp4.cast_back_from_nvfp4
    per_token_cast_to_nvfp4 = dg_nvfp4.per_token_cast_to_nvfp4

    if quant is None:
        return x.bfloat16().float()
    if quant == kNvfp4DynamicToken:
        if nvfp4_scale is not None:
            q = per_token_cast_to_nvfp4(x, nvfp4_scale)
            return cast_back_from_nvfp4(*q, nvfp4_scale)
        x = x.bfloat16().float()
        scales = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 2688
        return cast_back_from_nvfp4(*per_token_cast_to_nvfp4(x / scales)) * scales
    group_k = quant.scale.group_shape.col
    use_ue8m0 = quant.scale.dtype != torch.float32
    return cast_back_from_fp8(
        *per_token_cast_to_fp8(x.bfloat16(), use_ue8m0=use_ue8m0, gran_k=group_k),
        gran_k=group_k,
    )


def _activate(h: torch.Tensor, act: MegaMoEActivation) -> torch.Tensor:
    gate, up = h.bfloat16().float().chunk(2, dim=-1)
    if act.name == "situ":
        gate = act.alpha * torch.tanh(gate / act.alpha) * torch.sigmoid(gate)
        up = act.beta * torch.tanh(up / act.beta) if act.beta else up
        return gate * up
    if act.clamp is not None:
        gate, up = gate.clamp(max=act.clamp), up.clamp(-act.clamp, act.clamp)
    return gate * torch.sigmoid(act.alpha * gate) * (up + act.beta)


def _expert(x, w13, w2, weight, fmt, act, l2_scale):
    """Reference routed expert. MX and BF16 weight the activation before the
    L2 dispatch; NVFP4 quantizes the unweighted activation with the global
    `l2_scale` and weights the BF16 output."""
    a = _activate(x @ w13.t(), act)
    if fmt.hidden_quant == kNvfp4DynamicToken:
        a = _round_trip(a, fmt.hidden_quant, l2_scale)
        return (a @ w2.t()).bfloat16().float() * weight[:, None]
    return _round_trip(a * weight[:, None], fmt.hidden_quant) @ w2.t()


class _ReferenceSharedExpert(torch.nn.Module):
    def __init__(self, w13, w2, quant, act):
        super().__init__()
        self.w13, self.w2, self.quant, self.act = w13, w2, quant, act

    def forward(self, x):
        a = _activate(_round_trip(x, self.quant) @ self.w13.t(), self.act)
        return (_round_trip(a, self.quant) @ self.w2.t()).bfloat16()


def _calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double(), y.double()
    return (1 - 2 * (x * y).sum() / (x * x + y * y).sum()).item()


KERNEL_FORMATS = {"mxfp4": MEGA_MOE_MXFP4_SM90} if is_sm90 else MEGA_MOE_WEIGHT_FORMATS


@pytest.mark.skipif(
    not (has_sm90_mega_moe or (is_sm100 and is_deep_gemm_supported())),
    reason="DeepGEMM MegaMoE kernels require SM90 or SM100 and DeepGEMM",
)
@pytest.mark.parametrize(
    "fmt_name,shared,act_name",
    [
        pytest.param(
            name,
            shared,
            act_name,
            id=f"{act_name}-{name}-{str(shared).removeprefix('torch.')}",
        )
        for act_name, act in ACTIVATIONS.items()
        for name, fmt in KERNEL_FORMATS.items()
        if act.name in fmt.activations
        for shared in (None, *(spec.dtype for spec in fmt.shared))
    ],
)
def test_deep_gemm_mega_moe_matches_reference(dist_init, fmt_name, shared, act_name):
    """`shared` is the fused shared-expert dtype; None runs it unfused."""
    fmt, act = KERNEL_FORMATS[fmt_name], ACTIVATIONS[act_name]
    shared_spec = next(
        (spec for spec in fmt.shared if spec.dtype == shared), fmt.shared[0]
    )
    fuse_shared = shared is not None
    torch.manual_seed(0)
    device = torch.device("cuda")
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=NUM_TOKENS),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )

    def randn(*shape, fan_in):
        return (torch.randn(*shape, device=device) / fan_in**0.5).bfloat16()

    shared_ckpt = [
        _quantize(randn(*shape, fan_in=k), shared_spec)
        for shape, k in (((INTER, HIDDEN), HIDDEN),) * 2 + (((HIDDEN, INTER), INTER),)
    ]
    shared_mlp = SimpleNamespace(
        gate_up_proj=SimpleNamespace(
            weight=torch.cat([shared_ckpt[0][0], shared_ckpt[1][0]]),
            weight_scale_inv=None
            if shared_ckpt[0][1] is None
            else torch.cat([shared_ckpt[0][1], shared_ckpt[1][1]]),
        ),
        down_proj=SimpleNamespace(
            weight=shared_ckpt[2][0], weight_scale_inv=shared_ckpt[2][1]
        ),
    )

    with torch.device(device):
        experts = DeepGemmMegaMoEExperts(
            vllm_config,
            num_experts=NUM_EXPERTS,
            num_local_experts=NUM_EXPERTS,
            experts_start_idx=0,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            activation=act,
            weight_format=fmt,
            shared_experts=shared_mlp if fuse_shared else None,
            prefix=f"model.layers.0.{fmt_name}.{act_name}.{shared}",
        )
    assert experts.has_fused_shared_experts == fuse_shared
    assert experts.shared_spec == (shared_spec if fuse_shared else None)

    w13 = torch.empty(NUM_EXPERTS, 2 * INTER, HIDDEN, device=device)
    w2 = torch.empty(NUM_EXPERTS, HIDDEN, INTER, device=device)
    # NVFP4 L2 input scales; the kernel uses their max.
    l2_scales = [2e-3 * (e + 1) for e in range(NUM_EXPERTS)]
    for e in range(NUM_EXPERTS):
        # w1 and w3 are quantized together: NVFP4 needs one global scale.
        w13_ckpt = _quantize(randn(2 * INTER, HIDDEN, fan_in=HIDDEN), fmt.routed)
        w2_ckpt = _quantize(randn(HIDDEN, INTER, fan_in=INTER), fmt.routed)
        w13[e], w2[e] = w13_ckpt[3], w2_ckpt[3]
        for shard_id, param, rows, (weight, scale, global_scale, _) in (
            ("w1", "w13", slice(0, INTER), w13_ckpt),
            ("w3", "w13", slice(INTER, None), w13_ckpt),
            ("w2", "w2", slice(None), w2_ckpt),
        ):
            tensors = {
                "weight": weight[rows],
                "weight_scale": None if scale is None else scale[rows],
                "weight_scale_2": global_scale,
            }
            if shard_id == "w2" and global_scale is not None:
                tensors["input_scale"] = torch.tensor(l2_scales[e])
            for suffix, tensor in tensors.items():
                if tensor is None:
                    continue
                name = f"{param}_{suffix}"
                assert experts.weight_loader(
                    getattr(experts, name),
                    tensor,
                    f"experts.{name}",
                    shard_id=shard_id,
                    expert_id=e,
                    return_success=True,
                )
    experts.process_weights_after_loading()

    shared_w13 = torch.cat([shared_ckpt[0][3], shared_ckpt[1][3]])
    # NVFP4 dispatches a scaled shared expert in MXFP8.
    shared_quant = kMxfp8Dynamic if fmt.uses_nvfp4_api else fmt.hidden_quant
    reference_shared = _ReferenceSharedExpert(
        shared_w13,
        shared_ckpt[2][3],
        shared_quant if shared_spec.scale_group_k else None,
        act,
    )
    if fuse_shared:
        for (weight, scale, _, _), shard in zip(shared_ckpt, ("w1", "w3", "w2")):
            experts.load_shared_expert_weight(f"shared_experts.{shard}.weight", weight)
            if scale is not None:
                experts.load_shared_expert_weight(
                    f"shared_experts.{shard}.weight_scale", scale
                )
        finalize_model_weights(experts)

    hidden_states = torch.randn(NUM_TOKENS, HIDDEN, device=device).bfloat16()
    scores = torch.randn(NUM_TOKENS, NUM_EXPERTS, device=device)
    topk_weights, topk_ids = torch.topk(scores.softmax(-1), TOP_K, dim=-1)

    output = experts(
        hidden_states,
        topk_weights,
        topk_ids,
        None if fuse_shared else reference_shared,
    )

    x = _round_trip(hidden_states.float(), fmt.hidden_quant)
    l2_scale = experts.l2_activation_scale
    expected = reference_shared(hidden_states).float()
    for e in range(NUM_EXPERTS):
        token, slot = (topk_ids == e).nonzero(as_tuple=True)
        expected.index_add_(
            0,
            token,
            _expert(
                x[token], w13[e], w2[e], topk_weights[token, slot], fmt, act, l2_scale
            ),
        )

    assert output.dtype == torch.bfloat16
    assert _calc_diff(output, expected) < 1e-3
    assert F.cosine_similarity(output.float(), expected, dim=-1).min() > 0.99


@pytest.mark.skipif(
    not (is_sm100 and is_deep_gemm_supported()),
    reason="DeepGEMM MegaMoE with ReLU² needs SM100",
)
@pytest.mark.parametrize("fuse_shared", [False, True])
def test_deep_gemm_mega_moe_relu2_post_expert_norm_matches_reference(
    dist_init, fuse_shared
):
    """Ergo's MXFP8 ReLU² experts: each route RMS-normalized with its expert's
    scale before the weighted sum; the fused BF16 shared expert runs on the
    BF16 input with its own norm scale and weight 1."""
    fmt, eps = MEGA_MOE_MXFP8, 1e-6
    shared_inter = 2 * INTER
    torch.manual_seed(0)
    device = torch.device("cuda")
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=NUM_TOKENS),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    shared_kwargs = (
        {
            "shared_intermediate_size": shared_inter,
            "shared_spec": MEGA_MOE_BF16.routed,
            "prequantized": True,
        }
        if fuse_shared
        else {}
    )
    with torch.device(device):
        experts = (ErgoMegaMoEExperts if fuse_shared else DeepGemmMegaMoEExperts)(
            vllm_config,
            num_experts=NUM_EXPERTS,
            num_local_experts=NUM_EXPERTS,
            experts_start_idx=0,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            activation=MegaMoEActivation("relu2"),
            weight_format=fmt,
            post_expert_norm_eps=eps,
            **shared_kwargs,
            prefix=f"model.layers.0.relu2_post_expert_norm_{fuse_shared}",
        )
    assert experts.has_fused_shared_experts == fuse_shared

    def randn(*shape, fan_in):
        return (torch.randn(*shape, device=device) / fan_in**0.5).bfloat16()

    w1 = torch.empty(NUM_EXPERTS, INTER, HIDDEN, device=device)
    w2 = torch.empty(NUM_EXPERTS, HIDDEN, INTER, device=device)
    for e in range(NUM_EXPERTS):
        w1_ckpt = _quantize(randn(INTER, HIDDEN, fan_in=HIDDEN), fmt.routed)
        w2_ckpt = _quantize(randn(HIDDEN, INTER, fan_in=INTER), fmt.routed)
        w1[e], w2[e] = w1_ckpt[3], w2_ckpt[3]
        for shard_id, param, (weight, scale, _, _) in (
            ("w1", "w13", w1_ckpt),
            ("w2", "w2", w2_ckpt),
        ):
            for suffix, tensor in (("weight", weight), ("weight_scale", scale)):
                name = f"{param}_{suffix}"
                assert experts.weight_loader(
                    getattr(experts, name),
                    tensor,
                    f"experts.{name}",
                    shard_id=shard_id,
                    expert_id=e,
                    return_success=True,
                )
    norm_scale = 1 + 0.1 * torch.randn(NUM_EXPERTS, HIDDEN, device=device)
    param = experts.post_expert_norm_scale
    param.weight_loader(param, norm_scale)
    if fuse_shared:
        shared_w1 = randn(shared_inter, HIDDEN, fan_in=HIDDEN)
        shared_w2 = randn(HIDDEN, shared_inter, fan_in=shared_inter)
        shared_scale = 1 + 0.1 * torch.randn(HIDDEN, device=device)
        experts.load_shared_expert_weight("shared_experts.w1.weight", shared_w1)
        experts.load_shared_expert_weight("shared_experts.w2.weight", shared_w2)
        experts.shared_post_expert_norm_scale.data.copy_(shared_scale)

    hidden_states = torch.randn(NUM_TOKENS, HIDDEN, device=device).bfloat16()
    scores = torch.randn(NUM_TOKENS, NUM_EXPERTS, device=device).sigmoid()
    topk_weights, topk_ids = torch.topk(scores, TOP_K, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True) * 2.828

    output = experts(hidden_states, topk_weights, topk_ids)

    x = _round_trip(hidden_states.float(), fmt.hidden_quant)
    expected = torch.zeros(NUM_TOKENS, HIDDEN, device=device)
    if fuse_shared:
        a = F.relu(hidden_states.float() @ shared_w1.float().t()).square()
        y = a.bfloat16().float() @ shared_w2.float().t()
        rstd = torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
        expected += y * rstd * shared_scale
    for e in range(NUM_EXPERTS):
        token, slot = (topk_ids == e).nonzero(as_tuple=True)
        a = _round_trip(F.relu(x[token] @ w1[e].t()).square(), fmt.hidden_quant)
        y = a @ w2[e].t()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * norm_scale[e]
        expected.index_add_(0, token, y * topk_weights[token, slot, None])

    assert output.dtype == torch.bfloat16
    assert _calc_diff(output, expected) < 1e-3
    assert F.cosine_similarity(output.float(), expected, dim=-1).min() > 0.99


def _block_fp8_checkpoint(n: int, k: int, device: torch.device):
    """Block-FP8 weight, its 128x128 scales (spread so a misplaced one shows)
    and the dequantized weight."""
    weight = torch.randn(n, k, device=device).to(torch.float8_e4m3fn)
    scale = (torch.rand(n // 128, k // 128, device=device) + 0.5) / k**0.5
    full = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    return weight, scale, weight.float() * full


@pytest.mark.skipif(
    not (
        has_sm90_mega_moe
        and hasattr(_import_deep_gemm(), "transform_fp8_block_sf_for_sm90_mega_moe")
    ),
    reason="The SM90 block-FP8 MegaMoE kernel requires SM90 and DeepGEMM",
)
@pytest.mark.parametrize("fuse_shared", [False, True])
@pytest.mark.parametrize(
    "act_name",
    [
        name
        for name, act in ACTIVATIONS.items()
        if act.name in MEGA_MOE_FP8_BLOCK_SM90.activations
    ],
)
def test_deep_gemm_mega_moe_fp8_block_sm90_matches_reference(
    dist_init, act_name, fuse_shared
):
    """A 128x128 block-FP8 checkpoint loaded through the GLM experts matches
    the dequantized reference."""
    from vllm.models.glm5next.nvidia.mega_moe import Glm5NextMegaMoEExperts

    fmt, act = MEGA_MOE_FP8_BLOCK_SM90, ACTIVATIONS[act_name]
    torch.manual_seed(0)
    device = torch.device("cuda")
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=NUM_TOKENS),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    with torch.device(device):
        experts = Glm5NextMegaMoEExperts(
            vllm_config,  # type: ignore[arg-type]
            weight_block_size=(128, 128),
            num_shared_experts=int(fuse_shared),
            num_experts=NUM_EXPERTS,
            num_local_experts=NUM_EXPERTS,
            experts_start_idx=0,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            activation=act,
            prefix=f"model.layers.0.{fmt.name}.{act_name}.{fuse_shared}",
        )
    assert experts.weight_format == fmt
    assert experts.has_fused_shared_experts == fuse_shared

    def shards(w13_ckpt, w2_ckpt):
        """`(shard_id, param name, weight, block scale)` of one expert."""
        (w13, s13, _), (w2, s2, _) = w13_ckpt, w2_ckpt
        blocks = INTER // 128
        return (
            ("w1", "w13", w13[:INTER], s13[:blocks]),
            ("w3", "w13", w13[INTER:], s13[blocks:]),
            ("w2", "w2", w2, s2),
        )

    w13 = torch.empty(NUM_EXPERTS, 2 * INTER, HIDDEN, device=device)
    w2 = torch.empty(NUM_EXPERTS, HIDDEN, INTER, device=device)
    for e in range(NUM_EXPERTS):
        w13_ckpt = _block_fp8_checkpoint(2 * INTER, HIDDEN, device)
        w2_ckpt = _block_fp8_checkpoint(HIDDEN, INTER, device)
        w13[e], w2[e] = w13_ckpt[2], w2_ckpt[2]
        for shard_id, name, weight, scale in shards(w13_ckpt, w2_ckpt):
            for suffix, tensor in (("weight", weight), ("weight_scale_inv", scale)):
                param = getattr(experts, f"{name}_{suffix}")
                assert experts.weight_loader(
                    param,
                    tensor,
                    f"experts.{name}_{suffix}",
                    shard_id=shard_id,
                    expert_id=e,
                    return_success=True,
                )

    shared_ckpt = (
        _block_fp8_checkpoint(2 * INTER, HIDDEN, device),
        _block_fp8_checkpoint(HIDDEN, INTER, device),
    )
    reference_shared = _ReferenceSharedExpert(
        shared_ckpt[0][2], shared_ckpt[1][2], fmt.hidden_quant, act
    )
    if fuse_shared:
        projs = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
        for shard_id, _, weight, scale in shards(*shared_ckpt):
            prefix = f"mlp.shared_experts.{projs[shard_id]}"
            experts.load_shared_expert_weight(f"{prefix}.weight", weight)
            experts.load_shared_expert_weight(f"{prefix}.weight_scale_inv", scale)
    experts.finalize_block_fp8_weights()

    hidden_states = torch.randn(NUM_TOKENS, HIDDEN, device=device).bfloat16()
    scores = torch.randn(NUM_TOKENS, NUM_EXPERTS, device=device)
    topk_weights, topk_ids = torch.topk(scores.softmax(-1), TOP_K, dim=-1)

    output = experts(
        hidden_states,
        topk_weights,
        topk_ids,
        None if fuse_shared else reference_shared,
    )

    x = _round_trip(hidden_states.float(), fmt.hidden_quant)
    expected = reference_shared(hidden_states).float()
    for e in range(NUM_EXPERTS):
        token, slot = (topk_ids == e).nonzero(as_tuple=True)
        expected.index_add_(
            0,
            token,
            _expert(x[token], w13[e], w2[e], topk_weights[token, slot], fmt, act, 1.0),
        )

    assert output.dtype == torch.bfloat16
    assert _calc_diff(output, expected) < 1e-3
    assert F.cosine_similarity(output.float(), expected, dim=-1).min() > 0.99
