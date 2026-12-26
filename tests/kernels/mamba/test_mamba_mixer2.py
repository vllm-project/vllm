# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace

import pytest
import torch

from tests.utils import ensure_current_vllm_config, multi_gpu_test
from vllm.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    MAMBA2_IN_PROJ_SLICES,
    MambaMixer2,
    Mixer2RMSNormGated,
    _normalize_time_step_limit,
)
from vllm.utils.system_utils import update_environment_variables
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("batch_size", [8])
@pytest.mark.parametrize("seq_len", [128])
@pytest.mark.parametrize(
    "hidden_size_n_groups",
    [
        (64, 1),
        (64, 2),
        (64, 4),  # hidden_size be divisible by num_gpus
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16])
def test_mixer2_gated_norm_multi_gpu(
    batch_size: int,
    seq_len: int,
    hidden_size_n_groups: tuple[int, int],
    dtype: torch.dtype,
    device: str = "cuda",
):
    hidden_size, n_groups = hidden_size_n_groups
    num_processes = 2

    def run_torch_spawn(fn, nprocs):
        # need to use torch.mp.spawn otherwise will have problems with
        # torch.distributed and cuda
        torch.multiprocessing.spawn(
            fn,
            args=(
                num_processes,
                batch_size,
                seq_len,
                hidden_size,
                n_groups,
                dtype,
                device,
            ),
            nprocs=nprocs,
        )

    run_torch_spawn(mixer2_gated_norm_tensor_parallel, 2)


def mixer2_gated_norm_tensor_parallel(
    local_rank: int,
    world_size: int,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    n_groups: int,
    dtype: torch.dtype,
    device: str,
):
    set_random_seed(0)

    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)

    update_environment_variables(
        {
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": "12345",
        }
    )

    # initialize distributed
    init_distributed_environment()
    with ensure_current_vllm_config():
        initialize_model_parallel(tensor_model_parallel_size=world_size)

    # create random weights an inputs
    weight = torch.rand((hidden_size,), dtype=dtype, device=device)
    hidden_states = torch.randn(batch_size, seq_len, hidden_size)
    gate_states = torch.randn(batch_size, seq_len, hidden_size)

    # create gated-norm with TP
    with ensure_current_vllm_config():
        mixer = Mixer2RMSNormGated(
            full_hidden_size=hidden_size,
            full_n_groups=n_groups,
        )
    mixer.weight.weight_loader(mixer.weight, weight)  # load

    # create gated-norm without TP to compute reference
    # - utilize mock patching to disable TP when
    with (
        ensure_current_vllm_config(),
        unittest.mock.patch(
            "vllm.model_executor.layers.mamba.mamba_mixer2."
            "get_tensor_model_parallel_world_size",
            return_value=1,
        ),
        unittest.mock.patch(
            "vllm.model_executor.layers.mamba.mamba_mixer2."
            "get_tensor_model_parallel_rank",
            return_value=0,
        ),
    ):
        mixer_single_gpu = Mixer2RMSNormGated(
            full_hidden_size=hidden_size,
            full_n_groups=n_groups,
        )
    # assign weight to single-gpu mixer
    mixer_single_gpu.weight.data = weight

    # generate and compare
    N = hidden_size // world_size
    output = mixer(
        hidden_states[..., local_rank * N : (local_rank + 1) * N],
        gate_states[..., local_rank * N : (local_rank + 1) * N],
    )
    ref_output = mixer_single_gpu(hidden_states, gate_states)
    torch.testing.assert_close(
        output,
        ref_output[..., local_rank * N : (local_rank + 1) * N],
        atol=5e-3,
        rtol=1e-3,
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, (0.0, float("inf"))),
        ([0.001, float("inf")], (0.001, float("inf"))),
        ((0.001, 0.1), (0.001, 0.1)),
        ([None, 0.5], (0.0, 0.5)),
        ((0.01, None), (0.01, float("inf"))),
    ],
)
def test_normalize_time_step_limit_valid(raw, expected):
    assert _normalize_time_step_limit(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        (),
        (0.01,),
        (0.01, 0.1, 1.0),
        (0.2, 0.1),
        (float("nan"), 1.0),
        (0.0, float("nan")),
    ],
)
def test_normalize_time_step_limit_invalid(raw):
    with pytest.raises(ValueError):
        _normalize_time_step_limit(raw)


def _make_stub_mamba_mixer2(
    *,
    time_step_limit: tuple[float, float] = (0.0, float("inf")),
) -> MambaMixer2:
    mixer = MambaMixer2.__new__(MambaMixer2)
    torch.nn.Module.__init__(mixer)
    mixer.prefix = "mixer"
    mixer.in_proj_groups = [MAMBA2_IN_PROJ_SLICES]
    mixer.tp_size = 1
    mixer.num_heads = 2
    mixer.head_dim = 4
    mixer.n_groups = 1
    mixer.ssm_state_size = 4
    mixer.intermediate_size = 8
    mixer.tped_intermediate_size = 0
    mixer.tped_conv_size = 16
    mixer.tped_dt_size = 2
    mixer.num_spec = 0
    mixer.use_replayssm = False
    mixer.use_flashinfer_prefill = False
    mixer.ssm_state_quantized = False
    mixer.is_blackwell = False
    mixer.cache_config = SimpleNamespace(
        mamba_block_size=16, enable_prefix_caching=False
    )
    mixer.model_config = None
    mixer.activation = "silu"
    mixer.conv_weights = torch.empty(16, 4)
    mixer.conv1d = SimpleNamespace(bias=None)
    mixer.A = torch.full((2,), -1.0, dtype=torch.float32)
    mixer.D = torch.ones(2, dtype=torch.float32)
    mixer.dt_bias = torch.tensor([-10.0, 2.0], dtype=torch.float32)
    mixer.time_step_limit = time_step_limit
    mixer.has_time_step_limit = time_step_limit[0] > 0.0 or time_step_limit[1] < float(
        "inf"
    )
    mixer.register_buffer(
        "_zero_dt_bias",
        torch.zeros_like(mixer.dt_bias) if mixer.has_time_step_limit else None,
        persistent=False,
    )
    mixer.split_hidden_states_B_C_fn = lambda t: torch.split(t, [8, 4, 4], dim=-1)
    mixer.kv_cache = (
        torch.zeros(2, 16, 3),
        torch.zeros(2, 2, 4, 4),
    )
    return mixer


def test_mamba_mixer2_prefill_forwards_time_step_limit(monkeypatch):
    import vllm.model_executor.layers.mamba.mamba_mixer2 as mod

    limit = (0.001, 0.5)
    mixer = _make_stub_mamba_mixer2(time_step_limit=limit)

    metadata = Mamba2AttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=4,
        num_decodes=0,
        num_decode_tokens=0,
        num_reqs=1,
        has_initial_states_p=torch.tensor([False]),
        query_start_loc_p=torch.tensor([0, 4], dtype=torch.int32),
        state_indices_tensor_p=torch.tensor([0], dtype=torch.int32),
        state_indices_tensor_d=None,
        query_start_loc_d=None,
        num_accepted_tokens=None,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        cu_chunk_seqlen_p=torch.tensor([0, 4], dtype=torch.int32),
        last_chunk_indices_p=torch.tensor([0], dtype=torch.int32),
        prep_initial_states=False,
        chunk_size=4,
        seq_idx_p=torch.zeros(1, dtype=torch.int32),
    )

    captured: dict[str, object] = {}

    def fake_ssd(*args, **kwargs):
        captured.update(kwargs)
        return torch.zeros(1, 2, 4, 4)

    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"mixer": metadata}),
    )
    monkeypatch.setattr(mod, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(mod, "causal_conv1d_fn", lambda x, *a, **kw: x)
    monkeypatch.setattr(mod, "mamba_chunk_scan_combined_varlen", fake_ssd)

    projected = torch.zeros(4, 18, dtype=torch.float32)
    output = torch.zeros(4, 8, dtype=torch.float32)
    mixer.conv_ssm_forward(projected, output)

    assert captured["dt_limit"] == limit
    assert captured["dt_softplus"] is True


@pytest.mark.parametrize(
    ("limit", "expect_softplus"),
    [
        ((0.0, float("inf")), True),
        ((0.01, 0.5), False),
    ],
)
def test_mamba_mixer2_decode_respects_time_step_limit(
    monkeypatch, limit, expect_softplus
):
    import vllm.model_executor.layers.mamba.mamba_mixer2 as mod

    mixer = _make_stub_mamba_mixer2(time_step_limit=limit)

    metadata = Mamba2AttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=1,
        num_decode_tokens=1,
        num_reqs=1,
        has_initial_states_p=None,
        query_start_loc_p=None,
        state_indices_tensor_p=None,
        state_indices_tensor_d=torch.tensor([[0]], dtype=torch.int32),
        query_start_loc_d=torch.tensor([0, 1], dtype=torch.int32),
        num_accepted_tokens=None,
        seq_lens=torch.tensor([1], dtype=torch.int32),
    )

    captured: dict[str, object] = {}

    def fake_ssu(
        ssm_state,
        hidden_states_d,
        dt_d,
        A_d,
        B_d,
        C_d,
        D_d,
        dt_bias,
        *,
        dt_softplus,
        **kwargs,
    ):
        captured["dt"] = dt_d.clone()
        captured["dt_bias"] = dt_bias.clone()
        captured["dt_softplus"] = dt_softplus

    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"mixer": metadata}),
    )
    monkeypatch.setattr(mod, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(mod, "causal_conv1d_update", lambda x, *a, **kw: x)
    monkeypatch.setattr(mod, "selective_state_update", fake_ssu)

    projected = torch.zeros(1, 18, dtype=torch.float32)
    raw_dt = torch.tensor([[-5.0, 5.0]], dtype=torch.float32)
    projected[:, 16:] = raw_dt
    output = torch.zeros(1, 8, dtype=torch.float32)
    mixer.conv_ssm_forward(projected, output)

    assert captured["dt_softplus"] is expect_softplus
    if expect_softplus:
        torch.testing.assert_close(captured["dt"], raw_dt[:, :, None].expand(-1, -1, 4))
        torch.testing.assert_close(
            captured["dt_bias"], mixer.dt_bias[:, None].expand(-1, 4)
        )
    else:
        expected_dt = (
            torch.nn.functional.softplus(raw_dt.float() + mixer.dt_bias.float())
            .clamp(min=limit[0], max=limit[1])
            .to(raw_dt.dtype)
        )
        torch.testing.assert_close(
            captured["dt"], expected_dt[:, :, None].expand(-1, -1, 4)
        )
        torch.testing.assert_close(
            captured["dt_bias"], torch.zeros(2, 4, dtype=torch.float32)
        )
