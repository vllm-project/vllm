# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm.config import ParallelConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.models.common.ops import sequence_parallel as sp_ops
from vllm.models.kimi_k3.nvidia import model as kimi_model
from vllm.models.kimi_k3.nvidia import mtp as kimi_mtp
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv


class _IdentityNorm(nn.Module):
    def __init__(self, hidden_size: int = 2) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self.variance_epsilon = 1e-5

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ):
        if residual is None:
            return hidden_states
        return hidden_states, residual


class _RecordingMoE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_tokens = 0

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.num_tokens = hidden_states.shape[0]
        return hidden_states


class _Projection(nn.Module):
    def __init__(self, hidden_size: int = 2) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.ones(1, hidden_size),
            requires_grad=False,
        )


class _SequenceParallelMTPBlock:
    use_sequence_parallel = True

    def __call__(
        self,
        *,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ):
        assert residual is None
        return hidden_states * 2, None, hidden_states * 3


def _mock_sequence_parallel_collectives(monkeypatch):
    monkeypatch.setattr(
        kimi_model,
        "sp_reduce_scatter",
        lambda tensor: tensor.chunk(2, dim=0)[0],
    )
    monkeypatch.setattr(
        kimi_model,
        "sp_shard",
        lambda tensor: torch.nn.functional.pad(tensor, (0, 0, 0, 1))[:2],
    )
    monkeypatch.setattr(
        kimi_model,
        "sp_all_gather",
        lambda tensor: torch.cat([tensor, tensor], dim=0),
    )


@pytest.mark.parametrize(
    ("num_tokens", "is_padding", "tp_rank", "expected"),
    [
        (1, None, 0, [False]),
        (1, None, 1, [True]),
        (5, None, 2, [False, True]),
        (5, None, 3, [True, True]),
        (5, [False, True, False, False, False], 0, [False, True]),
    ],
)
def test_sp_padding_mask_marks_added_rows(
    monkeypatch,
    num_tokens: int,
    is_padding: list[bool] | None,
    tp_rank: int,
    expected: list[bool],
):
    monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_rank", lambda: tp_rank)

    hidden_states = torch.empty(num_tokens, 2)
    padding = torch.tensor(is_padding) if is_padding is not None else None
    actual = sp_ops.sp_padding_mask(padding, hidden_states)

    torch.testing.assert_close(actual, torch.tensor(expected))


@pytest.mark.parametrize(
    ("data_parallel_size", "expected"),
    [
        (1, False),
        (2, True),
    ],
)
def test_moe_sequence_parallel_requires_data_parallel(
    monkeypatch,
    data_parallel_size: int,
    expected: bool,
):
    monkeypatch.setattr(current_platform, "device_count", lambda: 2)
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        data_parallel_size=data_parallel_size,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
    )

    assert parallel_config.use_sequence_parallel_moe is expected


def test_kimi_decoder_layer_keeps_moe_states_sequence_sharded(monkeypatch):
    layer = object.__new__(kimi_model.KimiDecoderLayer)
    nn.Module.__init__(layer)
    layer.use_attn_res = False
    layer.use_sequence_parallel = True
    layer.input_layernorm = _IdentityNorm()
    layer.post_attention_layernorm = _IdentityNorm()
    layer.mlp = _RecordingMoE()
    monkeypatch.setattr(
        layer,
        "_run_self_attn",
        MethodType(lambda self, positions, hidden_states: hidden_states, layer),
    )

    _mock_sequence_parallel_collectives(monkeypatch)

    positions = torch.arange(3)
    full_hidden_states = torch.arange(6, dtype=torch.float32).view(3, 2)
    hidden_states = kimi_model.sp_shard(full_hidden_states)
    hidden_states, prefix_sum, residual = layer(
        positions=positions,
        hidden_states=hidden_states,
        residual=None,
    )

    assert prefix_sum is None
    assert hidden_states.shape == residual.shape == (2, 2)
    assert layer.mlp.num_tokens == 2

    hidden_states, prefix_sum, residual = layer(
        positions=positions,
        hidden_states=hidden_states,
        residual=residual,
    )

    assert prefix_sum is None
    assert hidden_states.shape == residual.shape == (2, 2)
    assert layer.mlp.num_tokens == 2


def test_kimi_attn_residual_states_stay_sequence_sharded(monkeypatch):
    layer = object.__new__(kimi_model.KimiDecoderLayer)
    nn.Module.__init__(layer)
    layer.use_attn_res = True
    layer.use_sequence_parallel = True
    layer.prev_valid_blocks = 0
    layer.block_write_idx = 0
    layer.is_block_write_layer = False
    layer.input_layernorm = _IdentityNorm()
    layer.post_attention_layernorm = _IdentityNorm()
    layer.self_attention_res_norm = _IdentityNorm()
    layer.mlp_res_norm = _IdentityNorm()
    layer.self_attention_res_proj = _Projection()
    layer.mlp_res_proj = _Projection()
    layer.mlp = _RecordingMoE()
    monkeypatch.setattr(
        layer,
        "_run_self_attn",
        MethodType(lambda self, positions, hidden_states: hidden_states, layer),
    )

    _mock_sequence_parallel_collectives(monkeypatch)
    monkeypatch.setattr(
        kimi_model,
        "attn_res",
        lambda prefix_sum, hidden_states, *args, **kwargs: (
            prefix_sum if hidden_states is None else prefix_sum + hidden_states
        ),
    )

    prefix_sum = kimi_model.sp_shard(torch.arange(6, dtype=torch.float32).view(3, 2))
    block_residual = torch.zeros(2, 1, 2)
    hidden_states, prefix_sum, block_residual = layer(
        positions=torch.arange(3),
        hidden_states=None,
        prefix_sum=prefix_sum,
        residual=block_residual,
    )

    assert hidden_states.shape == prefix_sum.shape == (2, 2)
    assert block_residual.shape == (2, 1, 2)
    assert layer.mlp.num_tokens == 2


def test_kimi_mtp_restores_sequence_parallel_output(monkeypatch):
    layer = object.__new__(kimi_mtp.KimiK3MultiTokenPredictorLayer)
    nn.Module.__init__(layer)
    layer.enorm = _IdentityNorm()
    layer.hnorm = _IdentityNorm()
    layer.eh_proj = nn.Identity()
    object.__setattr__(layer, "mtp_block", _SequenceParallelMTPBlock())

    final_norm = Mock(side_effect=lambda hidden_states: hidden_states + 1)
    object.__setattr__(
        layer,
        "shared_head",
        SimpleNamespace(norm=final_norm),
    )

    monkeypatch.setattr(
        kimi_mtp,
        "fused_mtp_input",
        lambda positions, inputs_embeds, *args: inputs_embeds,
    )
    monkeypatch.setattr(
        kimi_mtp,
        "sp_shard",
        lambda tensor: torch.nn.functional.pad(tensor, (0, 0, 0, 1))[:2],
    )
    monkeypatch.setattr(
        kimi_mtp,
        "sp_all_gather",
        lambda tensor: torch.cat([tensor, tensor], dim=0),
    )

    inputs_embeds = torch.arange(6, dtype=torch.float32).view(3, 2)
    logits_hidden_states, hidden_states = layer(
        input_ids=torch.zeros(3, dtype=torch.long),
        positions=torch.arange(3),
        previous_hidden_states=torch.zeros_like(inputs_embeds),
        inputs_embeds=inputs_embeds,
    )

    sharded_states = torch.nn.functional.pad(inputs_embeds, (0, 0, 0, 1))[:2]
    expected_hidden_states = torch.cat(
        [sharded_states * 5, sharded_states * 5],
        dim=0,
    )[:3]
    torch.testing.assert_close(hidden_states, expected_hidden_states)
    torch.testing.assert_close(logits_hidden_states, expected_hidden_states + 1)
    final_norm.assert_called_once()
    torch.testing.assert_close(final_norm.call_args.args[0], expected_hidden_states)


@pytest.mark.parametrize(
    ("enabled", "use_sequence_parallel", "eligible", "tp_size", "expected"),
    [
        (True, True, True, 8, True),
        (False, True, True, 8, False),  # opt-in only
        (True, False, True, 8, False),  # replication only exists under SP
        (True, True, False, 8, False),  # FusedMoE path owns the reduction
        (True, True, True, 1, False),  # nothing to shard
        (True, True, True, 5, False),  # 6144 % 5 -- would fail divide()
    ],
)
def test_shard_sequence_parallel_mlp_gating(
    monkeypatch,
    enabled: bool,
    use_sequence_parallel: bool,
    eligible: bool,
    tp_size: int,
    expected: bool,
):
    monkeypatch.setattr(kimi_model.envs, "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT", enabled)
    monkeypatch.setattr(
        kimi_model, "get_tensor_model_parallel_world_size", lambda: tp_size
    )

    assert (
        kimi_model.shard_sequence_parallel_mlp(
            hidden_size=7168,
            intermediate_size=6144,
            use_sequence_parallel=use_sequence_parallel,
            eligible=eligible,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("moe_backend", "all2all_backend", "expected"),
    [
        ("deep_gemm_mega_moe", "naive", True),
        ("auto", "deepep_v2", True),
        ("auto", "deepep_low_latency", False),
    ],
)
def test_shared_expert_sharding_backend_gate(
    moe_backend: str,
    all2all_backend: str,
    expected: bool,
):
    vllm_config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
        parallel_config=SimpleNamespace(all2all_backend=all2all_backend),
    )

    assert kimi_model.can_shard_sequence_parallel_shared_expert(vllm_config) is expected


def test_sharded_sequence_parallel_mlp_matches_replicated(default_vllm_config):
    """Sharded SP MLP must reproduce the replicated result for every token.

    Each rank owns a *disjoint* token shard, so a weight shard alone cannot
    finish a rank's own tokens: the ranks must gather the full token set,
    compute partial sums over their intermediate shard, and reduce-scatter.
    Splicing per-rank feature slices together instead silently mixes different
    tokens and produces plausible-looking garbage.
    """
    tp_size, hidden, intermediate, tokens_per_rank = 4, 16, 12, 3
    torch.manual_seed(0)
    num_tokens = tp_size * tokens_per_rank
    x = torch.randn(num_tokens, hidden)
    gate_weight = torch.randn(intermediate, hidden)
    up_weight = torch.randn(intermediate, hidden)
    down_weight = torch.randn(hidden, intermediate)
    act_fn = SiluAndMul()

    replicated = act_fn(x @ torch.cat([gate_weight, up_weight]).T) @ down_weight.T

    shard = intermediate // tp_size
    # Every rank all-gathers the full token set, then computes its partial.
    partials = [
        act_fn(
            x
            @ torch.cat(
                [
                    gate_weight[r * shard : (r + 1) * shard],
                    up_weight[r * shard : (r + 1) * shard],
                ]
            ).T
        )
        @ down_weight[:, r * shard : (r + 1) * shard].T
        for r in range(tp_size)
    ]
    reduced = torch.stack(partials).sum(0)
    # Reduce-scatter: rank r keeps only its own token shard.
    for r in range(tp_size):
        mine = reduced[r * tokens_per_rank : (r + 1) * tokens_per_rank]
        expected = replicated[r * tokens_per_rank : (r + 1) * tokens_per_rank]
        torch.testing.assert_close(mine, expected, atol=1e-5, rtol=1e-5)


def test_sp_all_gather_uses_custom_kernel(monkeypatch):
    hidden_states = torch.arange(4, dtype=torch.float32).view(2, 2)
    expected = torch.cat([hidden_states, hidden_states])
    custom_all_gather = Mock(return_value=expected)
    device_communicator = SimpleNamespace(
        custom_all_gather=custom_all_gather,
    )
    monkeypatch.setattr(
        sp_ops,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=device_communicator),
    )
    fallback = Mock(side_effect=AssertionError("unexpected fallback"))
    monkeypatch.setattr(sp_ops, "tensor_model_parallel_all_gather", fallback)

    output = sp_ops.sp_all_gather(hidden_states)

    torch.testing.assert_close(output, expected)
    custom_all_gather.assert_called_once_with(hidden_states)
    fallback.assert_not_called()


def test_sp_reduce_scatter_uses_custom_kernel_after_padding(monkeypatch):
    hidden_states = torch.arange(6, dtype=torch.float32).view(3, 2)
    expected = torch.arange(4, dtype=torch.float32).view(2, 2)
    custom_reduce_scatter = Mock(return_value=expected)
    device_communicator = SimpleNamespace(
        custom_reduce_scatter=custom_reduce_scatter,
    )
    monkeypatch.setattr(
        sp_ops,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=device_communicator),
    )
    monkeypatch.setattr(
        sp_ops,
        "get_tensor_model_parallel_world_size",
        lambda: 2,
    )
    fallback = Mock(side_effect=AssertionError("unexpected fallback"))
    monkeypatch.setattr(sp_ops, "tensor_model_parallel_reduce_scatter", fallback)

    output = sp_ops.sp_reduce_scatter(hidden_states)

    torch.testing.assert_close(output, expected)
    padded = custom_reduce_scatter.call_args.args[0]
    assert padded.shape == (4, 2)
    torch.testing.assert_close(padded[:3], hidden_states)
    torch.testing.assert_close(padded[3], torch.zeros(2))
    fallback.assert_not_called()


@pytest.mark.parametrize("shape", [(3,), (3, 2, 2)])
def test_sp_shard_pads_only_the_token_axis(monkeypatch, shape):
    hidden_states = torch.arange(math.prod(shape), dtype=torch.float32).view(shape)
    monkeypatch.setattr(
        sp_ops,
        "get_tensor_model_parallel_world_size",
        lambda: 2,
    )
    monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_rank", lambda: 1)

    output = sp_ops.sp_shard(hidden_states)

    padding = hidden_states.new_zeros((1, *shape[1:]))
    expected = torch.cat([hidden_states, padding])[2:]
    torch.testing.assert_close(output, expected)


def test_sp_collectives_fall_back_without_custom_kernel(monkeypatch):
    hidden_states = torch.arange(4, dtype=torch.float32).view(2, 2)
    monkeypatch.setattr(
        sp_ops,
        "get_tp_group",
        lambda: SimpleNamespace(device_communicator=None),
    )
    monkeypatch.setattr(
        sp_ops,
        "get_tensor_model_parallel_world_size",
        lambda: 2,
    )
    all_gather = Mock(return_value=hidden_states)
    reduce_scatter = Mock(return_value=hidden_states)
    monkeypatch.setattr(sp_ops, "tensor_model_parallel_all_gather", all_gather)
    monkeypatch.setattr(
        sp_ops,
        "tensor_model_parallel_reduce_scatter",
        reduce_scatter,
    )

    torch.testing.assert_close(sp_ops.sp_all_gather(hidden_states), hidden_states)
    torch.testing.assert_close(sp_ops.sp_reduce_scatter(hidden_states), hidden_states)
    all_gather.assert_called_once_with(hidden_states, 0)
    reduce_scatter.assert_called_once_with(hidden_states, 0)


class _SimpleRMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.variance_epsilon = eps

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ):
        if residual is not None:
            hidden_states = hidden_states + residual
            residual = hidden_states
        inv_rms = torch.rsqrt(
            hidden_states.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon
        )
        out = hidden_states * inv_rms * self.weight
        return (out, residual) if residual is not None else out


def _reference_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    *,
    num_blocks: int,
    block_write_idx: int,
    eps: float = 1e-5,
    output_norm_eps: float = 0.0,
) -> torch.Tensor:
    if delta is not None:
        prefix.add_(delta)
    if block_write_idx >= 0:
        blocks[:, block_write_idx, :].copy_(prefix)
    if num_blocks == 0:
        mixed = prefix
    else:
        sources = torch.cat([blocks[:, :num_blocks, :], prefix.unsqueeze(1)], dim=1)
        inv_rms = torch.rsqrt(sources.pow(2).mean(dim=-1, keepdim=True) + eps)
        scores = (sources * inv_rms * (norm_weight * qk_weight)).sum(dim=-1)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        mixed = (sources * weights).sum(dim=1)
    if output_norm_weight is None:
        return mixed
    out_inv_rms = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + output_norm_eps)
    return mixed * out_inv_rms * output_norm_weight


class _FakeTPGroupComm:
    """Two-rank barrier-synchronized SP collective harness on CPU threads."""

    def __init__(self, world_size: int, tls: threading.local) -> None:
        self.world_size = world_size
        self.tls = tls
        self._ag_slots: list[torch.Tensor | None] = [None] * world_size
        self._rs_slots: list[torch.Tensor | None] = [None] * world_size
        self._ag_barrier = threading.Barrier(world_size, timeout=2.0)
        self._rs_barrier = threading.Barrier(world_size, timeout=2.0)

    def custom_all_gather(self, x: torch.Tensor) -> torch.Tensor:
        rank = self.tls.tp_rank
        self._ag_slots[rank] = x.clone()
        self._ag_barrier.wait()
        gathered = torch.cat(
            [t for t in self._ag_slots if t is not None], dim=0
        ).contiguous()
        self._ag_barrier.wait()
        return gathered

    def custom_reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        rank = self.tls.tp_rank
        self._rs_slots[rank] = x.clone()
        self._rs_barrier.wait()
        reduced = torch.stack([t for t in self._rs_slots if t is not None], dim=0).sum(
            dim=0
        )
        chunk = reduced.shape[0] // self.world_size
        shard = reduced[rank * chunk : (rank + 1) * chunk].contiguous()
        self._rs_barrier.wait()
        return shard


def _build_stub_kimi_linear_model(
    layer_weights: list[tuple[torch.Tensor, torch.Tensor]],
    res_weights: dict[str, torch.Tensor],
    *,
    start_layer: int,
    end_layer: int,
    hidden_size: int,
    attn_res_block_size: int | None,
    use_sequence_parallel: bool,
    tp_size: int,
    tls: threading.local | None = None,
) -> kimi_model.KimiLinearModel:
    model = object.__new__(kimi_model.KimiLinearModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=hidden_size)
    model.attn_res_block_size = attn_res_block_size
    model.use_attn_res = attn_res_block_size is not None
    model.use_sequence_parallel = use_sequence_parallel
    model.start_layer = start_layer
    model.end_layer = end_layer
    model.num_attn_res_blocks = (
        cdiv(end_layer, attn_res_block_size) if attn_res_block_size is not None else 0
    )
    model.aux_hidden_state_layers = ()

    layers: list[nn.Module | None] = [None] * len(layer_weights)
    for idx in range(start_layer, end_layer):
        attn_w, mlp_w = layer_weights[idx]
        layer = object.__new__(kimi_model.KimiDecoderLayer)
        nn.Module.__init__(layer)
        layer.layer_idx = idx
        layer.use_attn_res = model.use_attn_res
        layer.use_sequence_parallel = use_sequence_parallel
        layer.input_layernorm = _SimpleRMSNorm(res_weights[f"in_norm_{idx}"])
        layer.post_attention_layernorm = _SimpleRMSNorm(res_weights[f"post_norm_{idx}"])
        if model.use_attn_res:
            assert attn_res_block_size is not None
            layer.attn_res_block_size = attn_res_block_size
            layer.is_block_write_layer = idx % attn_res_block_size == 0
            layer.block_write_idx = idx // attn_res_block_size
            layer.prev_valid_blocks = cdiv(idx, attn_res_block_size)
            layer.self_attention_res_norm = _SimpleRMSNorm(
                res_weights[f"attn_res_norm_{idx}"]
            )
            layer.mlp_res_norm = _SimpleRMSNorm(res_weights[f"mlp_res_norm_{idx}"])
            layer.self_attention_res_proj = SimpleNamespace(
                weight=res_weights[f"attn_res_proj_{idx}"].unsqueeze(0)
            )
            layer.mlp_res_proj = SimpleNamespace(
                weight=res_weights[f"mlp_res_proj_{idx}"].unsqueeze(0)
            )
        if use_sequence_parallel and tp_size > 1:
            assert tls is not None
            split_attn = attn_w / tp_size
            layer.self_attn = (  # type: ignore[method-assign]
                lambda positions, hidden_states, w=split_attn: hidden_states @ w.T
            )
        else:
            layer.self_attn = (  # type: ignore[method-assign]
                lambda positions, hidden_states, w=attn_w: hidden_states @ w.T
            )
        layer._run_self_attn = MethodType(  # type: ignore[method-assign]
            lambda self, positions, hidden_states: self.self_attn(
                positions, hidden_states
            ),
            layer,
        )
        layer.mlp = lambda hidden_states, w=mlp_w: hidden_states @ w.T
        layers[idx] = layer

    model.layers = layers  # type: ignore[assignment]
    if model.use_attn_res:
        model.output_attn_res_norm = _SimpleRMSNorm(res_weights["out_res_norm"])
        model.output_attn_res_proj = SimpleNamespace(
            weight=res_weights["out_res_proj"].unsqueeze(0)
        )
    return model


def _install_pp_sp_runtime(
    monkeypatch,
    tls: threading.local,
    tp_size: int,
    pp_state: SimpleNamespace,
    *,
    is_forward_ctx_available: bool = False,
) -> None:
    comm = _FakeTPGroupComm(tp_size, tls)
    monkeypatch.setattr(kimi_model, "attn_res", _reference_attn_res)
    monkeypatch.setattr(kimi_model, "get_pp_group", lambda: pp_state)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group", lambda: pp_state
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.model_parallel_is_initialized",
        lambda: True,
    )
    monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(sp_ops, "get_tensor_model_parallel_rank", lambda: tls.tp_rank)
    monkeypatch.setattr(
        sp_ops, "get_tp_group", lambda: SimpleNamespace(device_communicator=comm)
    )
    monkeypatch.setattr(
        kimi_model,
        "is_forward_context_available",
        lambda: is_forward_ctx_available,
    )
    monkeypatch.setattr(kimi_model, "get_forward_context", lambda: tls.forward_context)


@pytest.mark.parametrize(
    ("pp_size", "tp_size", "dp_size", "enable_ep", "moe_backend", "expected"),
    [
        (2, 8, 1, True, "deep_gemm_mega_moe", True),
        (2, 8, 2, True, "auto", True),
        (2, 8, 1, True, "auto", False),
        (2, 1, 1, True, "deep_gemm_mega_moe", False),
        (2, 8, 1, False, "deep_gemm_mega_moe", False),
        (1, 8, 1, True, "deep_gemm_mega_moe", True),
    ],
)
def test_use_sequence_parallel_with_pipeline_parallel(
    pp_size: int,
    tp_size: int,
    dp_size: int,
    enable_ep: bool,
    moe_backend: str,
    expected: bool,
):
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp_size,
            tensor_parallel_size=tp_size,
            data_parallel_size=dp_size,
            enable_expert_parallel=enable_ep,
        ),
        kernel_config=SimpleNamespace(moe_backend=moe_backend),
    )

    assert kimi_model._use_sequence_parallel(vllm_config) is expected


def _make_stub_weights(
    num_layers: int, hidden_size: int
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict[str, torch.Tensor]]:
    layer_weights = [
        (
            torch.randn(hidden_size, hidden_size) * 0.2,
            torch.randn(hidden_size, hidden_size) * 0.2,
        )
        for _ in range(num_layers)
    ]
    res_weights = {
        "out_res_norm": torch.rand(hidden_size) + 0.5,
        "out_res_proj": torch.randn(hidden_size) * 0.2,
    }
    for i in range(num_layers):
        res_weights[f"in_norm_{i}"] = torch.rand(hidden_size) + 0.5
        res_weights[f"post_norm_{i}"] = torch.rand(hidden_size) + 0.5
        res_weights[f"attn_res_norm_{i}"] = torch.rand(hidden_size) + 0.5
        res_weights[f"mlp_res_norm_{i}"] = torch.rand(hidden_size) + 0.5
        res_weights[f"attn_res_proj_{i}"] = torch.randn(hidden_size) * 0.2
        res_weights[f"mlp_res_proj_{i}"] = torch.randn(hidden_size) * 0.2
    return layer_weights, res_weights


@pytest.mark.parametrize("use_attn_res", [False, True])
def test_kimi_linear_model_pp_sp_matches_single_stage(monkeypatch, use_attn_res: bool):
    torch.manual_seed(42)
    num_layers, num_tokens, hidden_size, tp_size = 5, 5, 4, 2
    split_layer = 3
    attn_res_block_size = 2 if use_attn_res else None
    layer_weights, res_weights = _make_stub_weights(num_layers, hidden_size)

    inputs_embeds = torch.randn(num_tokens, hidden_size)
    positions = torch.arange(num_tokens)

    # Single-stage non-SP reference.
    pp_single = SimpleNamespace(world_size=1, is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(kimi_model, "attn_res", _reference_attn_res)
    monkeypatch.setattr(kimi_model, "get_pp_group", lambda: pp_single)
    ref_model = _build_stub_kimi_linear_model(
        layer_weights,
        res_weights,
        start_layer=0,
        end_layer=num_layers,
        hidden_size=hidden_size,
        attn_res_block_size=attn_res_block_size,
        use_sequence_parallel=False,
        tp_size=1,
    )
    ref_out = ref_model(
        input_ids=None,
        positions=positions,
        intermediate_tensors=None,
        inputs_embeds=inputs_embeds.clone(),
    )
    assert isinstance(ref_out, torch.Tensor)

    # 2-stage PP + 2-rank SP execution.
    tls = threading.local()
    pp_state = SimpleNamespace(world_size=2, is_first_rank=True, is_last_rank=False)
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    _install_pp_sp_runtime(
        monkeypatch, tls, tp_size, pp_state, is_forward_ctx_available=True
    )

    stage0 = _build_stub_kimi_linear_model(
        layer_weights,
        res_weights,
        start_layer=0,
        end_layer=split_layer,
        hidden_size=hidden_size,
        attn_res_block_size=attn_res_block_size,
        use_sequence_parallel=True,
        tp_size=tp_size,
        tls=tls,
    )
    stage1 = _build_stub_kimi_linear_model(
        layer_weights,
        res_weights,
        start_layer=split_layer,
        end_layer=num_layers,
        hidden_size=hidden_size,
        attn_res_block_size=attn_res_block_size,
        use_sequence_parallel=True,
        tp_size=tp_size,
        tls=tls,
    )

    base_padding = torch.tensor([False, False, False, False, True])
    stage0_pad_lens: list[int] = []
    stage1_pad_lens: list[int] = []

    def _run_stage0(rank: int) -> IntermediateTensors:
        tls.tp_rank = rank
        tls.forward_context = SimpleNamespace(is_padding=base_padding.clone())
        out = stage0(
            input_ids=None,
            positions=positions,
            intermediate_tensors=None,
            inputs_embeds=inputs_embeds.clone(),
        )
        stage0_pad_lens.append(tls.forward_context.is_padding.shape[0])
        assert isinstance(out, IntermediateTensors)
        return out

    with ThreadPoolExecutor(max_workers=tp_size) as pool:
        stage0_outs = list(pool.map(_run_stage0, range(tp_size)))

    assert stage0_pad_lens == [cdiv(num_tokens, tp_size)] * tp_size
    expected_template = stage1.make_empty_intermediate_tensors(
        num_tokens, inputs_embeds.dtype, inputs_embeds.device
    )
    assert set(stage0_outs[0].tensors) == set(expected_template.tensors)
    for k, expected_tensor in expected_template.tensors.items():
        t0, t1 = stage0_outs[0][k], stage0_outs[1][k]
        assert t0.shape == expected_tensor.shape
        assert t0.is_contiguous() and t1.is_contiguous()
        torch.testing.assert_close(t0, t1)

    pp_state.is_first_rank = False
    pp_state.is_last_rank = True

    def _run_stage1(rank: int) -> torch.Tensor:
        tls.tp_rank = rank
        tls.forward_context = SimpleNamespace(is_padding=base_padding.clone())
        inter = IntermediateTensors(
            {k: v.clone() for k, v in stage0_outs[rank].tensors.items()}
        )
        out = stage1(
            input_ids=None,
            positions=positions,
            intermediate_tensors=inter,
            inputs_embeds=None,
        )
        stage1_pad_lens.append(tls.forward_context.is_padding.shape[0])
        assert isinstance(out, torch.Tensor)
        return out

    with ThreadPoolExecutor(max_workers=tp_size) as pool:
        stage1_outs = list(pool.map(_run_stage1, range(tp_size)))

    assert stage1_pad_lens == [cdiv(num_tokens, tp_size)] * tp_size
    torch.testing.assert_close(stage1_outs[0], stage1_outs[1])
    torch.testing.assert_close(stage1_outs[0], ref_out, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("use_attn_res", "aux_attn_res_stream"),
    [(False, False), (True, False), (True, True)],
)
def test_kimi_linear_model_pp_sp_aux_hidden_states(
    monkeypatch, use_attn_res: bool, aux_attn_res_stream: bool
):
    torch.manual_seed(7)
    num_layers, num_tokens, hidden_size, tp_size = 5, 5, 4, 2
    split_layer = 3
    aux_layers = (1, 4)
    attn_res_block_size = 2 if use_attn_res else None
    layer_weights, res_weights = _make_stub_weights(num_layers, hidden_size)

    inputs_embeds = torch.randn(num_tokens, hidden_size)
    positions = torch.arange(num_tokens)

    monkeypatch.setenv(
        "VLLM_KIMI_K3_AUX_ATTN_RES_STREAM", "1" if aux_attn_res_stream else "0"
    )
    pp_state = SimpleNamespace(world_size=1, is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(kimi_model, "attn_res", _reference_attn_res)
    monkeypatch.setattr(kimi_model, "get_pp_group", lambda: pp_state)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group", lambda: pp_state
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.model_parallel_is_initialized",
        lambda: True,
    )
    ref_model = _build_stub_kimi_linear_model(
        layer_weights,
        res_weights,
        start_layer=0,
        end_layer=num_layers,
        hidden_size=hidden_size,
        attn_res_block_size=attn_res_block_size,
        use_sequence_parallel=False,
        tp_size=1,
    )
    ref_model._set_aux_hidden_state_layers(aux_layers)
    ref_out, ref_aux = ref_model(
        input_ids=None,
        positions=positions,
        intermediate_tensors=None,
        inputs_embeds=inputs_embeds.clone(),
    )

    tls = threading.local()
    pp_state.world_size = 2
    pp_state.is_first_rank = True
    pp_state.is_last_rank = False
    _install_pp_sp_runtime(monkeypatch, tls, tp_size, pp_state)

    stage0 = _build_stub_kimi_linear_model(
        layer_weights,
        res_weights,
        start_layer=0,
        end_layer=split_layer,
        hidden_size=hidden_size,
        attn_res_block_size=attn_res_block_size,
        use_sequence_parallel=True,
        tp_size=tp_size,
        tls=tls,
    )
    stage0._set_aux_hidden_state_layers(aux_layers)

    # A non-last rank returns the IntermediateTensors it hands to the next
    # stage, not a tuple, so the aux states are read by key from it.
    with ThreadPoolExecutor(max_workers=tp_size) as pool:

        def run_stage0(r):
            tls.tp_rank = r
            out = stage0(
                input_ids=None,
                positions=positions,
                intermediate_tensors=None,
                inputs_embeds=inputs_embeds.clone(),
            )
            assert isinstance(out, IntermediateTensors)
            return out

        stage0_outs = list(pool.map(run_stage0, range(tp_size)))

    assert "aux_hidden_states_0" in stage0_outs[0].tensors
    aux0 = stage0_outs[0]["aux_hidden_states_0"]
    assert aux0.shape == (num_tokens, hidden_size)
    assert aux0.is_contiguous()
    torch.testing.assert_close(aux0, ref_aux[0], atol=1e-5, rtol=1e-5)

    pp_state.is_first_rank = False
    pp_state.is_last_rank = True
    stage1 = _build_stub_kimi_linear_model(
        layer_weights,
        res_weights,
        start_layer=split_layer,
        end_layer=num_layers,
        hidden_size=hidden_size,
        attn_res_block_size=attn_res_block_size,
        use_sequence_parallel=True,
        tp_size=tp_size,
        tls=tls,
    )
    stage1._set_aux_hidden_state_layers(aux_layers)

    # The last rank returns (hidden_states, aux_hidden_states).
    with ThreadPoolExecutor(max_workers=tp_size) as pool:

        def run_stage1(r):
            tls.tp_rank = r
            out = stage1(
                input_ids=None,
                positions=positions,
                intermediate_tensors=IntermediateTensors(
                    {k: v.clone() for k, v in stage0_outs[r].tensors.items()}
                ),
                inputs_embeds=None,
            )
            assert isinstance(out, tuple)
            return out

        stage1_outs = list(pool.map(run_stage1, range(tp_size)))

    out1, local_aux1 = stage1_outs[0]
    assert len(local_aux1) == 1
    torch.testing.assert_close(out1, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(local_aux1[0], ref_aux[1], atol=1e-5, rtol=1e-5)
