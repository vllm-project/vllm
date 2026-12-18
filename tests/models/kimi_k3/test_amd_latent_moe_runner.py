# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ROCm latent-MoE tail must equal the replicated up-projection.

A wrong shard offset or a dropped accumulation still runs and still produces
plausible text, so these pin the arithmetic rather than the behaviour.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.multiprocessing import spawn

from tests.utils import (
    ensure_current_vllm_config,
    init_test_distributed_environment,
    multi_gpu_marks,
    multi_gpu_test,
)
from vllm.distributed import get_tp_group
from vllm.model_executor.layers.activation import SituAndMul
from vllm.model_executor.layers.fused_moe.runner import moe_runner
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear
from vllm.models.kimi_k3.amd import latent_moe_runner
from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner
from vllm.models.kimi_k3.amd.linear import KimiMoE, KimiRoutedOutputTransform
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="ROCmLatentMoERunner is only wired up on ROCm",
)

HIDDEN_SIZE = 7168
LATENT_SIZE = 3584
SHARED_INTERMEDIATE = 6144
EPS = 1e-5
DTYPE = torch.bfloat16


def _build_transform(
    device: torch.device, *, row_sharded: bool = False
) -> tuple[KimiRoutedOutputTransform, torch.Tensor]:
    norm = RMSNorm(LATENT_SIZE, eps=EPS).to(device=device, dtype=DTYPE)

    torch.manual_seed(0)
    norm.weight.data.copy_(1 + 0.1 * torch.randn_like(norm.weight))
    full_weight = (
        torch.randn(HIDDEN_SIZE, LATENT_SIZE, device=device, dtype=DTYPE)
        / LATENT_SIZE**0.5
    )

    up_proj: ReplicatedLinear | ColumnParallelLinear
    if row_sharded:
        up_proj = ColumnParallelLinear(
            LATENT_SIZE,
            HIDDEN_SIZE,
            bias=False,
            gather_output=True,
            params_dtype=DTYPE,
            prefix="routed_expert_up_proj",
        ).to(device=device)
        up_proj.weight_loader(up_proj.weight, full_weight)
    else:
        up_proj = ReplicatedLinear(
            LATENT_SIZE,
            HIDDEN_SIZE,
            bias=False,
            params_dtype=DTYPE,
            prefix="routed_expert_up_proj",
        ).to(device=device)
        up_proj.weight.data.copy_(full_weight)
    return (
        KimiRoutedOutputTransform(norm, up_proj, row_sharded=row_sharded),
        full_weight,
    )


def _tail_runner(
    transform: KimiRoutedOutputTransform, tp_world: int, use_ep: bool = False
) -> ROCmLatentMoERunner:
    """A runner carrying only what the tail reads, so no engine is needed.

    `_maybe_reduce_final_output` is left as the real base-class method, so the
    all-reduce that stitches the shards is the real collective.

    `tp_world` is the size of the TP process group, which is what the hidden
    dim is split by. Under expert parallelism the MoE config reports
    `tp_size=1`/`ep_size=tp_world` for that same group, so `use_ep` pins
    that the final reduce still fires.
    """
    runner = object.__new__(ROCmLatentMoERunner)
    attrs = {
        "routed_output_transform": transform,
        "_up_proj_preshard": bool(getattr(transform, "row_sharded", False)),
        "_up_proj_shard_size": HIDDEN_SIZE // tp_world,
        "_logged_sharded_tail": False,
        "_tail_shardable": True,
        "_w_tail": None,
        "moe_config": SimpleNamespace(
            tp_size=1 if use_ep else tp_world,
            ep_size=tp_world if use_ep else 1,
            is_sequence_parallel=False,
            skip_final_all_reduce=False,
        ),
    }
    for name, value in attrs.items():
        object.__setattr__(runner, name, value)
    return runner


def _all_reduced(tensor: torch.Tensor, group) -> torch.Tensor:
    reduced = tensor.clone()
    dist.all_reduce(reduced, group=group)
    return reduced


def _rank_partials(
    num_tokens: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    routed = torch.randn(num_tokens, LATENT_SIZE, device=device, dtype=DTYPE)
    shared = torch.randn(num_tokens, HIDDEN_SIZE, device=device, dtype=DTYPE)
    return routed.mul_(0.01), shared


def _check_matches_replicated(
    device: torch.device,
    tp_world: int,
    rank: int,
    use_ep: bool = False,
    row_sharded: bool = False,
) -> None:
    transform, up_weight = _build_transform(device, row_sharded=row_sharded)
    assert transform.norm is not None
    runner = _tail_runner(transform, tp_world, use_ep)
    group = get_tp_group().device_group

    for iteration, num_tokens in enumerate((1, 5, 8, 16, 5)):
        torch.manual_seed(100 * iteration + rank + 1)
        routed_output, shared_output = _rank_partials(num_tokens, device)

        expected = F.linear(
            F.rms_norm(
                _all_reduced(routed_output, group),
                (LATENT_SIZE,),
                transform.norm.weight,
                EPS,
            ),
            up_weight,
        )
        expected.add_(_all_reduced(shared_output, group))

        actual = runner._shard_up_proj_tail(routed_output, shared_output, None)

        torch.testing.assert_close(actual, expected, atol=8e-2, rtol=3e-2)


def _check_matches_replicated_under_ep(
    device: torch.device, tp_world: int, rank: int
) -> None:
    """The served config: the routed experts are expert-parallel, so the MoE
    config reports no tensor parallelism at all for a group that still splits
    the hidden dim `tp_world` ways."""
    _check_matches_replicated(device, tp_world, rank, use_ep=True)


def _check_presharded_matches_replicated(
    device: torch.device, tp_world: int, rank: int
) -> None:
    _check_matches_replicated(device, tp_world, rank, row_sharded=True)


def _check_unfused_tail_gathers_full_hidden(
    device: torch.device, tp_world: int, rank: int
) -> None:
    transform, up_weight = _build_transform(device, row_sharded=True)
    assert transform.up_proj.weight.shape[0] == HIDDEN_SIZE // tp_world
    assert transform.norm is not None

    # all-gather reconstructs the full projection when all ranks feed the same
    # input, so use one seed for all ranks.
    torch.manual_seed(1234)
    latent = torch.randn(4, LATENT_SIZE, device=device, dtype=DTYPE).mul_(0.01)

    torch.testing.assert_close(
        transform(latent),
        F.linear(transform.norm(latent), up_weight),
        atol=8e-2,
        rtol=3e-2,
    )


def _check_writes_only_its_own_shard(
    device: torch.device, tp_world: int, rank: int
) -> None:
    """Two ranks that swapped both weight rows and write offsets still sum to
    the right total, so inspect each slice before the final collective."""
    transform, up_weight = _build_transform(device)
    assert transform.norm is not None
    runner = _tail_runner(transform, tp_world)
    group = get_tp_group().device_group

    torch.manual_seed(rank + 1)
    routed_output, shared_output = _rank_partials(8, device)
    before = shared_output.clone()
    latent = transform.norm(_all_reduced(routed_output, group))

    captured: dict = {}
    real_reduce = runner._maybe_reduce_final_output

    def _capture(states, trunc_size, output_is_reduced=None):
        captured["states"] = states.clone()
        captured["output_is_reduced"] = output_is_reduced
        return real_reduce(states, trunc_size, output_is_reduced)

    object.__setattr__(runner, "_maybe_reduce_final_output", _capture)
    runner._shard_up_proj_tail(routed_output, shared_output, None)
    # Restoring the method breaks the runner -> _capture -> runner cycle, so the
    # captured device tensor is freed before the process group is torn down.
    object.__setattr__(runner, "_maybe_reduce_final_output", real_reduce)

    assert captured["output_is_reduced"] is False

    shard = HIDDEN_SIZE // tp_world
    start, end = rank * shard, (rank + 1) * shard
    local = captured["states"]
    projected = F.linear(latent, up_weight[start:end])

    torch.testing.assert_close(
        local[:, start:end], before[:, start:end] + projected, atol=8e-2, rtol=3e-2
    )
    torch.testing.assert_close(local[:, :start], before[:, :start], atol=0, rtol=0)
    torch.testing.assert_close(local[:, end:], before[:, end:], atol=0, rtol=0)


def _kimi_k3_moe(prefix: str, tp_world: int, num_experts: int = 896) -> KimiMoE:
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizeMethodBase,
    )
    from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

    config = KimiLinearConfig(
        hidden_size=HIDDEN_SIZE,
        hidden_act="situ",
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        moe_intermediate_size=384 * tp_world,
        num_experts=num_experts,
        num_experts_per_token=16,
        num_shared_experts=2,
        routed_expert_hidden_size=LATENT_SIZE,
        latent_moe_use_norm=True,
        rms_norm_eps=EPS,
    )
    torch.manual_seed(0)
    moe = KimiMoE(config, prefix=prefix)
    for name, param in moe.named_parameters():
        if param.dim() == 1:
            param.data.fill_(1.0 if "norm" in name else 0.0)
        else:
            param.data.normal_(0.0, param.shape[-1] ** -0.5)
    for module in moe.modules():
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            quant_method.process_weights_after_loading(module)
    return moe


def _check_merged_front_matches_unmerged(
    device: torch.device, tp_world: int, rank: int
) -> None:
    from vllm.config import get_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
    from vllm.v1.worker.workspace import init_workspace_manager

    vllm_config = get_current_vllm_config()
    init_workspace_manager(device.index)
    torch.set_default_dtype(DTYPE)
    with (
        set_forward_context(None, vllm_config),
        torch.device(device),
        torch.inference_mode(),
    ):
        moe = _kimi_k3_moe("model.layers.0.mlp", tp_world)
        xs = {}
        for num_tokens in (64, 512, 4096, 8192):
            torch.manual_seed(num_tokens)
            xs[num_tokens] = torch.randn(num_tokens, HIDDEN_SIZE)
        unmerged = {num_tokens: moe(x) for num_tokens, x in xs.items()}
        finalize_model_weights(moe)
        assert moe.merged_front_weight is not None
        for num_tokens, x in xs.items():
            ref = unmerged[num_tokens]
            torch.testing.assert_close(
                moe(x), ref, atol=2**-6 * ref.abs().max().item(), rtol=0
            )

        other = _kimi_k3_moe("model.layers.1.mlp", tp_world, num_experts=384)
        finalize_model_weights(other)
        assert other.merged_front_weight is None


def _check_fused_matches_unfused(device: torch.device, tp_size: int, rank: int) -> None:
    """Per-rank partials differ once fused, so compare the reduced outputs."""
    transform = _build_transform(device)
    runner = _tail_runner(transform, tp_size)
    group = get_tp_group().device_group
    torch.manual_seed(1000 + rank)
    k = SHARED_INTERMEDIATE // tp_size
    w_down = torch.randn(HIDDEN_SIZE, k, device=device, dtype=DTYPE) / k**0.5
    shared_mlp = SimpleNamespace(
        down_proj=SimpleNamespace(weight=torch.nn.Parameter(w_down.clone(), False)),
        act_fn=SituAndMul(beta=4.0, linear_beta=25.0),
        down_proj_fused_into_tail=False,
    )

    assert runner.fuse_shared_down_proj_into_tail(shared_mlp)
    assert shared_mlp.down_proj_fused_into_tail

    for iteration, num_tokens in enumerate((1, 5, 16, 64)):
        torch.manual_seed(100 * iteration + rank + 1)
        routed_output, _ = _rank_partials(num_tokens, device)
        gate_up = torch.randn(num_tokens, 2 * w_down.shape[1], device=device)
        gate_up = gate_up.to(DTYPE)

        expected = F.linear(
            F.rms_norm(
                _all_reduced(routed_output, group),
                (LATENT_SIZE,),
                transform.norm.weight,
                EPS,
            ),
            transform.up_proj.weight,
        )
        shared = F.linear(shared_mlp.act_fn.forward_native(gate_up), w_down)
        expected.add_(_all_reduced(shared, group))

        actual = runner._shard_up_proj_tail(routed_output, gate_up, None)

        torch.testing.assert_close(actual, expected, atol=8e-2, rtol=3e-2)

        # Merged-front path: the shared input arrives already activated.
        activated = shared_mlp.act_fn.forward_native(gate_up)
        actual = runner._shard_up_proj_tail(routed_output, activated, None)
        torch.testing.assert_close(actual, expected, atol=8e-2, rtol=3e-2)


_CHECKS = {
    "matches_replicated": _check_matches_replicated,
    "matches_replicated_ep": _check_matches_replicated_under_ep,
    "presharded_matches_replicated": _check_presharded_matches_replicated,
    "unfused_gathers": _check_unfused_tail_gathers_full_hidden,
    "own_shard_only": _check_writes_only_its_own_shard,
    "merged_front_matches_unmerged": _check_merged_front_matches_unmerged,
    "fused_matches_unfused": _check_fused_matches_unfused,
}


def _worker(local_rank: int, world_size: int, port: str, check: str) -> None:
    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    with ensure_current_vllm_config():
        init_test_distributed_environment(
            world_size, 1, local_rank, port, local_rank=local_rank
        )
        _CHECKS[check](device, world_size, local_rank)


def _run_ranks(check: str, tp_size: int) -> None:
    spawn(
        _worker,
        args=(tp_size, str(get_open_port()), check),
        nprocs=tp_size,
        join=True,
    )


@multi_gpu_test(num_gpus=4)
def test_sharded_tail_tp4_matches_replicated_projection() -> None:
    _run_ranks("matches_replicated", 4)


@multi_gpu_test(num_gpus=8)
def test_sharded_tail_tp8_matches_replicated_projection() -> None:
    _run_ranks("matches_replicated", 8)


@multi_gpu_test(num_gpus=8)
def test_sharded_tail_tp8_ep8_matches_replicated_projection() -> None:
    _run_ranks("matches_replicated_ep", 8)


@multi_gpu_test(num_gpus=4)
def test_presharded_tail_tp4_matches_replicated_projection() -> None:
    _run_ranks("presharded_matches_replicated", 4)


@multi_gpu_test(num_gpus=4)
def test_presharded_unfused_tail_gathers_the_full_hidden_dim() -> None:
    _run_ranks("unfused_gathers", 4)


@multi_gpu_test(num_gpus=4)
def test_sharded_tail_tp4_writes_only_its_own_shard() -> None:
    _run_ranks("own_shard_only", 4)


@multi_gpu_test(num_gpus=4)
def test_fused_tail_tp4_matches_unfused_tail() -> None:
    _run_ranks("fused_matches_unfused", 4)


@multi_gpu_test(num_gpus=8)
def test_fused_tail_tp8_matches_unfused_tail() -> None:
    _run_ranks("fused_matches_unfused", 8)


def test_does_not_fuse_an_unshardable_tail() -> None:
    """Without the sharded tail there is no final reduce to sum the partials."""
    shared_mlp = SimpleNamespace(down_proj_fused_into_tail=False)
    runner = _runner(_tail_shardable=False)

    assert not runner.fuse_shared_down_proj_into_tail(shared_mlp)
    assert not shared_mlp.down_proj_fused_into_tail


def _runner(**attrs) -> ROCmLatentMoERunner:
    runner = object.__new__(ROCmLatentMoERunner)
    for name, value in attrs.items():
        object.__setattr__(runner, name, value)
    return runner


@pytest.mark.parametrize(
    "shardable,pre_reduced,expect_sharded",
    [
        (True, False, True),
        (True, True, False),
        (False, False, False),
        (False, True, False),
    ],
)
def test_forward_shards_only_when_the_tail_is_valid(
    shardable: bool,
    pre_reduced: bool,
    expect_sharded: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shard needs an un-reduced shared partial to accumulate into."""
    base_output, sharded_output = torch.zeros(1), torch.ones(1)
    monkeypatch.setattr(moe_runner.MoERunner, "forward", lambda *a, **k: base_output)
    monkeypatch.setattr(
        ROCmLatentMoERunner, "_fused_forward", lambda *a, **k: sharded_output
    )
    monkeypatch.setattr(
        ROCmLatentMoERunner, "_fused_output_is_reduced", property(lambda _: pre_reduced)
    )
    runner = _runner(_tail_shardable=shardable)

    result = runner.forward(torch.zeros(1), torch.zeros(1))

    assert result is (sharded_output if expect_sharded else base_output)


@pytest.fixture
def build_runner(monkeypatch: pytest.MonkeyPatch):
    """Construct through the real subclass `__init__`, stubbing only the base.

    `tp_world` is the size of the TP process group and is varied independently
    of `moe_config.tp_size`, because under expert parallelism those two are
    different numbers for the same eight ranks.
    """
    world = {"size": 8}

    def _base_init(
        self,
        *,
        tp_size: int = 8,
        ep_size: int = 1,
        hidden: int = HIDDEN_SIZE,
        is_sequence_parallel: bool = False,
        has_up_proj: bool = True,
        has_shared_experts: bool = True,
        routed_scaling_factor: float = 1.0,
    ) -> None:
        self.moe_config = SimpleNamespace(
            tp_size=tp_size,
            ep_size=ep_size,
            is_sequence_parallel=is_sequence_parallel,
        )
        self.routed_output_transform = SimpleNamespace(
            norm=None,
            up_proj=SimpleNamespace(weight=torch.zeros(hidden, LATENT_SIZE))
            if has_up_proj
            else None,
        )
        self.routed_scaling_factor = routed_scaling_factor
        self._shared_experts = object() if has_shared_experts else None

    monkeypatch.setattr(moe_runner.MoERunner, "__init__", _base_init)
    monkeypatch.setattr(
        latent_moe_runner,
        "get_tensor_model_parallel_world_size",
        lambda: world["size"],
    )

    def _build(*, tp_world: int = 8, **kwargs) -> ROCmLatentMoERunner:
        world["size"] = tp_world
        return ROCmLatentMoERunner(**kwargs)

    return _build


def test_shards_under_the_kimi_k3_serving_config(build_runner) -> None:
    """`--tensor-parallel-size 8`, MoE experts tensor-parallel."""
    runner = build_runner(tp_world=8, tp_size=8, ep_size=1)

    assert runner._tail_shardable
    assert runner._up_proj_shard_size == HIDDEN_SIZE // 8


def test_shards_under_the_kimi_k3_serving_config_with_expert_parallel(
    build_runner,
) -> None:
    """`--tensor-parallel-size 8 --enable-expert-parallel`, what is served.

    EP reports `moe_config.tp_size == 1` because each rank owns whole experts,
    but the hidden dim is still split across all eight TP ranks, so the tail
    must shard exactly as it does without EP.
    """
    runner = build_runner(tp_world=8, tp_size=1, ep_size=8)

    assert runner._tail_shardable
    assert runner._up_proj_shard_size == HIDDEN_SIZE // 8


def test_shards_by_the_process_group_not_the_dp_flattened_tp_size(
    build_runner,
) -> None:
    """Without EP, `moe_config.tp_size` is flattened across DP: TP=2 x DP=2
    reports 4 for a TP process group of 2.

    Only those 2 ranks share a hidden dim and take part in the final
    all-reduce, so sharding by 4 would leave half of it with no routed
    contribution on either rank.
    """
    runner = build_runner(tp_world=2, tp_size=4, ep_size=1)

    assert runner._tail_shardable
    assert runner._up_proj_shard_size == HIDDEN_SIZE // 2


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"tp_world": 1, "tp_size": 1}, id="single-rank"),
        pytest.param({"tp_world": 1, "tp_size": 4}, id="dp-without-tp"),
        pytest.param({"hidden": HIDDEN_SIZE + 2}, id="hidden-not-divisible-by-tp"),
        pytest.param({"has_up_proj": False}, id="no-up-proj"),
        pytest.param({"has_shared_experts": False}, id="no-shared-partial"),
        pytest.param({"is_sequence_parallel": True}, id="sequence-parallel"),
        pytest.param({"routed_scaling_factor": 2.0}, id="routed-scaling-factor"),
    ],
)
def test_falls_back_when_the_config_breaks_the_shard(
    build_runner, override: dict
) -> None:
    """Each of these makes the sharded tail wrong, not merely slower.

    `dp-without-tp` is DP=4 with no TP: the hidden dim is not split at all,
    so there is nothing to shard and no all-reduce to stitch shards back
    together, however large `moe_config.tp_size` claims to be.
    """
    runner = build_runner(**override)

    assert not runner._tail_shardable
    assert runner._up_proj_shard_size == 0


@pytest.mark.parametrize(
    "tp_size", [pytest.param(n, marks=multi_gpu_marks(num_gpus=n)) for n in (2, 4, 8)]
)
def test_merged_front_matches_unmerged(
    tp_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("The merged MoE front needs gfx950")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "0")
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")
    _run_ranks("merged_front_matches_unmerged", tp_size)
