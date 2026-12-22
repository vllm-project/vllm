# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused Gated DeltaProduct mixer against the stock one over several verify steps:
corrupt conv or recurrent state only degrades accuracy later, so every step compares
the whole state pools, slots that no request owns included."""

from types import MappingProxyType

import pytest
import torch
import torch.nn.functional as F
from torch.testing import assert_close
from transformers import LlamaConfig

from tests.config_utils import create_test_vllm_config
from vllm.config import CompilationConfig, SpeculativeConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.models.mistral.mistral5.nvidia import gdp
from vllm.models.mistral.mistral5.nvidia.gdp_decode_prep import gdn_decode_prep
from vllm.models.mistral.mistral5.nvidia.specialized_decode import DecodeConfig
from vllm.models.mistral.mistral5.nvidia.specialized_decode.gdp import FusedGdp
from vllm.models.mistral.mistral5.nvidia.specialized_decode.gdp_recurrence import (
    HOUSEHOLDER,
    KEY,
    TOKENS,
    VALUE,
    gdp_recurrence,
)
from vllm.models.mistral.mistral5.nvidia.specialized_decode.policy import Policy
from vllm.models.mistral.mistral5.nvidia.specialized_decode.stages import Read, Step
from vllm.platforms import current_platform
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not any(current_platform.is_device_capability(cap) for cap in (100, 103)),
    reason="needs SM10x",
)

ROWS = (4, 8, 16, 32, 64)
STEPS = 5
# One rank's (heads, hidden size, decay lower bound).
GEOMETRY = MappingProxyType({"nano": (24, 3072, None), "flash": (10, 5632, -20.0)})


def build_mixers(geometry: str, count: int = 1):
    heads, hidden, lower_bound = GEOMETRY[geometry]
    config = create_test_vllm_config(
        LlamaConfig(
            hidden_size=hidden,
            num_hidden_layers=1,
            linear_num_key_heads=heads,
            linear_num_value_heads=heads,
            linear_key_head_dim=KEY,
            linear_value_head_dim=VALUE,
            linear_conv_kernel_dim=4,
            linear_num_householder=HOUSEHOLDER,
            linear_decay_lower_bound=lower_bound,
            rms_norm_eps=1e-5,
        ),
        model_config_kwargs={"dtype": "bfloat16"},
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )
    config.speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=TOKENS - 1,
        target_model_config=config.model_config,
        target_parallel_config=config.parallel_config,
    )
    torch.manual_seed(0)
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(config), torch.device("cuda"):
            mixers = [
                gdp.MistralGDPAttention(
                    vllm_config=config,
                    prefix=f"layers.{i}.mixer",
                    reduce_results=False,
                )
                for i in range(count)
            ]
    finally:
        torch.set_default_dtype(dtype)
    for mixer in mixers:
        for name, param in mixer.named_parameters():
            if name in ("A_log", "dt_bias"):
                param.data.normal_()
            elif name == "o_norm.weight":
                param.data.uniform_(0.5, 1.5)
            elif name == "conv1d.weight":
                param.data.normal_(std=0.5)
            else:
                param.data.normal_(std=param.shape[1] ** -0.5)
    return mixers, config


def state_pools(heads: int, slots: int):
    """The mixer's KV cache in the default layout, [slots, inputs, dim]."""
    conv = torch.randn(slots, TOKENS + 2, 704 * heads, device="cuda").bfloat16()
    state = torch.randn(slots, heads, VALUE, KEY, device="cuda") * 0.1
    return conv, state


def windows(requests: int, step: int, slots: torch.Tensor):
    """The step's slots and accepted counts: every request accepts another count, one
    window ends early (its last snapshots have no slot) and one is graph padding."""
    slots = slots.clone()
    accepted = (torch.arange(requests, device="cuda") + step) % TOKENS + 1
    if step == 2:
        slots[0, 2:] = 0
    if step in (2, 3):
        accepted[0] = 2
    if requests > 1 and step % 2:
        slots[-1], accepted[-1] = 0, 1
    return slots, accepted.int()


def assert_equal(actual: torch.Tensor, expected: torch.Tensor):
    assert_close(actual, expected, atol=0, rtol=0)


def capture(run) -> torch.cuda.CUDAGraph:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    return graph


@pytest.fixture(autouse=True)
def _context(dist_init, workspace_init):
    with torch.inference_mode():
        yield


@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("geometry", GEOMETRY)
def test_recurrence_is_bitwise_the_stock_kernels(geometry: str, rows: int, graph: bool):
    """Given the same projections and no lower bound, which Cake lacks:
    `gdn_decode_prep`, Cake and `RMSNormGated`."""
    (mixer,), _ = build_mixers(geometry)
    heads, hidden = mixer.local_v_heads, mixer.hidden_size
    requests = rows // TOKENS
    conv_expected, state_expected = state_pools(heads, 2 * rows + 1)
    conv_expected = conv_expected.transpose(1, 2)
    conv, state = conv_expected.clone(), state_expected.clone()
    pool = torch.randperm(2 * rows, device="cuda")[:rows].view(requests, TOKENS).int()
    offsets = torch.arange(requests + 1, device="cuda", dtype=torch.int32) * TOKENS

    x = torch.empty(rows, 768 * heads, device="cuda", dtype=torch.bfloat16)
    logits = torch.empty(rows, 4 * heads, device="cuda", dtype=torch.bfloat16)
    slots = torch.zeros(requests, TOKENS, device="cuda", dtype=torch.int32)
    accepted = torch.ones(requests, device="cuda", dtype=torch.int32)
    out = torch.empty(rows, VALUE * heads, device="cuda", dtype=torch.bfloat16)

    def run():
        gdp_recurrence(
            x, logits, mixer.conv1d.weight, mixer.o_norm.weight, mixer.A_log,
            mixer.dt_bias, None, mixer.o_norm.eps, conv, state, slots, accepted, out,
        )  # fmt: skip

    if graph:
        replay = capture(run).replay
    for step, scale in zip(range(STEPS), (1.0, 3.0, 0.1, 30.0, 1.0), strict=True):
        step_slots, step_accepted = windows(requests, step, pool + 1)
        slots.copy_(step_slots)
        accepted.copy_(step_accepted)
        x.normal_(std=scale)
        hidden_states = torch.randn(rows, hidden, device="cuda").bfloat16()
        mixed, gate = x.clone().split([704 * heads, VALUE * heads], -1)
        decay, beta = gdn_decode_prep(
            mixed, conv_expected, mixer.conv1d.weight, slots[:, 0], hidden_states,
            mixer.w_decay_beta.weight, heads, HOUSEHOLDER, 0,
            query_start_loc=offsets, num_accepted_tokens=accepted,
        )  # fmt: skip
        logits.copy_(torch.cat([decay, beta.reshape(rows, -1)], 1))
        expected = torch.zeros(rows, heads, VALUE, device="cuda", dtype=x.dtype)
        gdp.gated_delta_net_decode_fp32_state(
            *mixer._split_qkv(mixed), decay, beta, mixer.A_log, mixer.dt_bias, None,
            state_expected, slots, accepted, expected,
        )  # fmt: skip
        expected[(slots[:, 0] == 0).repeat_interleave(TOKENS)] = 0
        out.fill_(float("nan"))
        replay() if graph else run()
        assert_equal(conv, conv_expected)
        assert_equal(state, state_expected)
        # Row by row: the stock kernel's reduction order depends on its row count.
        expected = expected.flatten(1)
        normed = [
            mixer.o_norm(expected[r : r + 1], gate[r : r + 1]) for r in range(rows)
        ]
        assert_equal(out, torch.cat(normed))


@pytest.mark.parametrize("lower_bound", [None, -20.0])
def test_recurrence_clamps_the_log_decay(lower_bound: float | None):
    """States so large that a decay of e^-20 leaves something, against float64."""
    (mixer,), _ = build_mixers("flash")
    heads = mixer.local_v_heads
    conv, state = state_pools(heads, TOKENS + 1)
    conv = conv.transpose(1, 2)
    state *= 1e10
    mixer.A_log.data.copy_(torch.linspace(-2, 6, heads))
    x = torch.randn(TOKENS, 768 * heads, device="cuda").bfloat16()
    logits = torch.randn(TOKENS, 4 * heads, device="cuda").bfloat16()
    slots = torch.arange(1, TOKENS + 1, device="cuda", dtype=torch.int32)[None]
    accepted = torch.tensor([3], device="cuda", dtype=torch.int32)

    taps = torch.cat([conv[1, :, 2:5], x[:, : 704 * heads].t()], 1)
    mixed = (taps.unfold(1, 4, 1) * mixer.conv1d.weight[:, None]).float().sum(-1)
    q, k, v = mixer._split_qkv(F.silu(mixed).t().bfloat16().double())
    q, k = F.normalize(q, dim=-1) * KEY**-0.5, F.normalize(k, dim=-1)
    log_decay = -mixer.A_log.double().exp() * F.softplus(
        logits[:, :heads].double() + mixer.dt_bias
    )
    if lower_bound is not None:
        log_decay = log_decay.clamp_min(lower_bound)
    beta = logits[:, heads:].double().sigmoid().view(TOKENS, heads, HOUSEHOLDER)
    gate = x[:, 704 * heads :].double().view(TOKENS, heads, VALUE)
    expected, outputs, current = [], [], state[3].double()
    for t in range(TOKENS):
        current = current * log_decay[t].exp()[:, None, None]
        for j in range(HOUSEHOLDER):
            error = v[t, :, j] - (current @ k[t, :, j, :, None]).squeeze(-1)
            current = current + (
                beta[t, :, j, None, None] * error[:, :, None] * k[t, :, j, None]
            )
        expected.append(current)
        read = (current @ q[t, :, :, None]).squeeze(-1) * F.silu(gate[t])
        mean_square = read.square().mean(-1, keepdim=True)
        outputs.append(read / (mean_square + mixer.o_norm.eps).sqrt())

    out = gdp_recurrence(
        x, logits, mixer.conv1d.weight, mixer.o_norm.weight, mixer.A_log,
        mixer.dt_bias, lower_bound, mixer.o_norm.eps, conv, state, slots, accepted,
        x.new_empty(TOKENS, VALUE * heads),
    )  # fmt: skip
    for t in range(TOKENS):
        scale = expected[t].abs().amax(2, keepdim=True)
        error = (state[t + 1].double() - expected[t]).abs() / scale
        assert error.max() < 1e-5, t
    expected_out = torch.stack(outputs).flatten(1) * mixer.o_norm.weight
    # The readout and the output are each rounded to BF16.
    assert_close(out.double(), expected_out, atol=1e-5, rtol=2**-7)


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("geometry", GEOMETRY)
def test_stage_matches_the_stock_mixer(geometry: str, rows: int):
    """The whole mixer, replayed from a CUDA graph. Its GEMMs round differently, and
    Flash's stock recurrence is another kernel, so this has a tolerance."""
    (mixer,), config = build_mixers(geometry)
    requests = rows // TOKENS
    hidden_states = torch.empty(
        rows, mixer.hidden_size, device="cuda", dtype=torch.bfloat16
    )
    slots = torch.zeros(requests, TOKENS, device="cuda", dtype=torch.int32)
    accepted = torch.ones(requests, device="cuda", dtype=torch.int32)
    metadata = {
        mixer.prefix: GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=requests,
            num_spec_decode_tokens=rows,
            num_actual_tokens=rows,
            spec_query_start_loc=torch.arange(requests + 1, device="cuda").int()
            * TOKENS,
            spec_state_indices_tensor=slots,
            num_accepted_tokens=accepted,
        )
    }
    pools = state_pools(mixer.local_v_heads, 2 * rows + 1)
    if mixer.decay_lower_bound is not None:
        # A head whose state outlives a token only because its log decay is clamped.
        mixer.A_log.data[-1], mixer.dt_bias.data[-1] = 8, 0
        pools[1][:, -1] *= 1e9
    expected_pools = tuple(pool.clone() for pool in pools)
    out = torch.empty_like(hidden_states)
    stage = FusedGdp(
        [mixer], DecodeConfig(geometry, 1, TOKENS, (requests,), Policy({}))
    )
    assert stage.supports(rows)
    stage.prepare([rows])
    mixer.kv_cache = pools
    graph = capture(
        lambda: out.copy_(
            stage(Step(rows, metadata), mixer, Read(hidden_states, hidden_states))
        )
    )
    mixer.kv_cache = expected_pools
    pool = torch.randperm(2 * rows, device="cuda")[:rows].view(requests, TOKENS).int()
    for step in range(STEPS):
        if step == STEPS - 1:  # new weights, written in place as by a reload
            for linear in (mixer.wqkv_gate, mixer.w_decay_beta, mixer.o_proj):
                linear.weight.data.copy_(linear.weight.data.flip(1))
        step_slots, step_accepted = windows(requests, step, pool + 1)
        slots.copy_(step_slots)
        accepted.copy_(step_accepted)
        hidden_states.normal_()
        graph.replay()
        with set_forward_context(metadata, config):
            expected = mixer(None, hidden_states, qkv_gate_input=hidden_states)
        padding = (slots[:, 0] == 0).repeat_interleave(TOKENS)
        assert not out[padding].any()
        # On top of a BF16 ulp, 1.5 to 2.5 times the largest difference over 20 seeds
        # on GB200: 0.010 (output), 8e-6 (conv state) and 0.0105 (recurrent state).
        assert_close(out[~padding], expected[~padding], atol=2**-6, rtol=2**-7)
        assert_close(pools[0], expected_pools[0], atol=2e-5, rtol=2**-7)
        assert_close(pools[1], expected_pools[1], atol=0.02, rtol=0)
