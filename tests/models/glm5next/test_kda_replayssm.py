# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA ReplaySSM verification and prefix caching."""

import pytest
import torch
import torch.nn.functional as F

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
from vllm.models.glm5next.common.model import Glm5NextForCausalLM
from vllm.models.glm5next.nvidia import kda_replayssm
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayout, MambaSpec
from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext
from vllm.v1.worker.replayssm_utils import ReplaySSMModelContext
from vllm.v1.worker.utils import allocate_kv_cache, bind_kv_cache_to_layers

D, LOWER_BOUND, EPS, STEPS = 128, -5.0, 1e-5, 8
L, R = kda_replayssm.WINDOW, kda_replayssm.RING_LEN


class _Case:
    def __init__(self, n, t, h, g):
        rand = lambda *shape, scale=1.0: (
            torch.randn(*shape, generator=g, device="cuda") * scale
        )
        self.n, self.t, self.h, self.g = n, t, h, g
        self.conv_weight = rand(3, 4, h, D, scale=0.5)
        self.a_log = (torch.rand(h, generator=g, device="cuda") * 15 + 1).log()
        self.dt_bias = rand(h, D, scale=0.5)
        self.norm = (1 + rand(D, scale=0.1)).bfloat16().float()
        self.f_b = rand(h, D, D, scale=D**-0.5).bfloat16()
        self.g_b = rand(h, D, D, scale=D**-0.5).bfloat16()
        conv0 = rand(n, t + 2, 3, h, D).bfloat16()
        state0 = rand(n, h, D, D, scale=0.05)

        conv_bytes, state_bytes = conv0[0].nbytes, state0[0].nbytes
        ring_bytes = h * R * D * 12  # fp32 u, k, g
        page = max(conv_bytes + state_bytes, ring_bytes)
        pages = torch.empty(2 * n + 1, page, dtype=torch.int8, device="cuda")
        pages.view(torch.bfloat16).normal_(generator=g)
        self.conv = pages[:, :conv_bytes].view(torch.bfloat16).view(-1, *conv0[0].shape)
        self.state = (
            pages[:, conv_bytes : conv_bytes + state_bytes]
            .view(torch.float32)
            .view(-1, h, D, D)
        )
        self.rings = kda_replayssm.ring_views(pages, h, D)
        blocks = torch.randperm(2 * n, generator=g, device="cuda").int() + 1
        self.slot, self.ring_slot = blocks[:n], blocks[n:]
        self.conv[self.slot.long()] = conv0
        self.state[self.slot.long()] = state0

        self.idx = torch.arange(1, n * t + 1, device="cuda", dtype=torch.int32)
        self.idx = self.idx.view(n, t)
        self.stock_conv = conv0.new_zeros(n * t + 1, t + 2, 3 * h * D)
        self.stock_state = state0.new_zeros(n * t + 1, h, D, D)
        self.stock_conv[self.idx[:, 0].long()] = conv0.flatten(2)
        self.stock_state[self.idx[:, 0].long()] = state0

        self.c = torch.zeros(n, dtype=torch.int32, device="cuda")
        self.r0 = torch.randint(0, R, (n,), generator=g, device="cuda").int()
        self.acc_prev = torch.ones(n, dtype=torch.int32, device="cuda")

    def draw(self):
        n, t, g = self.n, self.t, self.g
        q = torch.randint(1, t + 1, (n,), generator=g, device="cuda").int()
        q[0] = t
        acc = (torch.rand(n, generator=g, device="cuda") * q).int() + 1
        acc[0] = t
        qsl = F.pad(q.cumsum(0), (1, 0)).int()
        pitch = 3 * self.h * D + self.h + 2 * D
        proj = torch.randn(int(qsl[-1]), pitch, generator=g, device="cuda")
        return q, acc, qsl, proj.bfloat16()

    def split(self, proj):
        return proj.split((3 * self.h * D, self.h, D, D), -1)

    def replayssm(self, qsl, proj):
        qkv, beta, f_a, g_a = self.split(proj)
        u_ring, k_ring, g_ring = self.rings
        shape, nan = (self.n * self.t, self.h, D), float("nan")
        out = torch.full(shape, nan, dtype=torch.bfloat16, device="cuda")
        kda_replayssm.kda_replayssm_step(
            qkv.unflatten(-1, (3, self.h, D)), beta, f_a, g_a, self.conv_weight,
            self.a_log, self.dt_bias, self.f_b, self.g_b, self.norm, qsl,
            self.slot, self.ring_slot, self.acc_prev, self.r0, self.c,
            self.conv, self.state, u_ring, k_ring, g_ring, out, LOWER_BOUND,
            D**-0.5, EPS,
        )  # fmt: skip
        return out

    def reference(self, qsl, proj):
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_update,
        )
        from vllm.models.glm5next.nvidia.ops.third_party.kda import (
            fused_recurrent_kda,
        )
        from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated

        qkv, beta, f_a, g_a = self.split(proj.float())
        h, m = self.h, proj.shape[0]
        weight = self.conv_weight.permute(0, 2, 3, 1).reshape(3 * h * D, 4)
        qkv = causal_conv1d_update(
            qkv,
            self.stock_conv.transpose(-1, -2),
            weight.contiguous(),
            None,
            activation="silu",
            conv_state_indices=self.idx[:, 0],
            num_accepted_tokens=self.acc_prev,
            query_start_loc=qsl,
            max_query_len=self.t,
            out=torch.empty_like(qkv),
        )
        query, key, value = (x.reshape(1, m, h, D) for x in qkv.split(h * D, -1))
        core = torch.empty(1, m, h, D, device="cuda", dtype=torch.float32)
        fused_recurrent_kda(
            q=query,
            k=key,
            v=value,
            g=F.linear(f_a, self.f_b.float().view(h * D, D)).view(1, m, h, D),
            beta=beta.unsqueeze(0),
            initial_state=self.stock_state,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=qsl,
            ssm_state_indices=self.idx,
            num_accepted_tokens=self.acc_prev,
            out=core,
            sigmoid_beta=True,
            a_log=self.a_log.view(1, 1, h, 1),
            g_bias=self.dt_bias.view(-1),
            compute_gate=True,
            lower_bound=LOWER_BOUND,
        )
        gate = F.linear(g_a, self.g_b.float().view(h * D, D)).view(m, h, D)
        out = rms_norm_gated(
            core[0], gate, self.norm, None, activation="sigmoid", eps=EPS
        )
        return out.view(m, h, D).bfloat16()

    def advance(self, q, acc):
        """A step with c + q > L flushes the committed records into the
        checkpoint and its records start the ring."""
        flush = self.c + q > L
        self.r0 = torch.where(flush, (self.r0 + self.c) % R, self.r0)
        self.c = torch.where(flush, acc, self.c + acc)
        self.acc_prev = acc

    def effective_state(self, s=None, c=None):
        s = self.state[self.slot.long()].clone() if s is None else s
        c = self.c if c is None else c
        u, k, g = (ring[self.ring_slot.long()].to(s.dtype) for ring in self.rings)
        n = torch.arange(self.n, device="cuda")
        for j in range(int(c.max())):
            row = (self.r0 + j) % R
            u_j, k_j, g_j = (x[n, :, row] for x in (u, k, g))
            step = s * g_j.exp()[:, :, None] + u_j[..., None] * k_j[:, :, None]
            s = torch.where((c > j).view(-1, 1, 1, 1), step, s)
        return s


requires_replayssm_gpu = pytest.mark.skipif(
    current_platform.get_device_capability() not in ((9, 0), (10, 0), (10, 3)),
    reason="Requires SM90, SM100 or SM103",
)


@requires_replayssm_gpu
@pytest.mark.parametrize("n", [1, 7, 256])
@pytest.mark.parametrize("heads", [8, 16], ids=["tp8", "tp4"])
@pytest.mark.parametrize("t", [6, 9])
def test_kda_replayssm_matches_per_token_state(t, heads, n):
    g = torch.Generator(device="cuda").manual_seed(1000 * t + heads + n)
    case = _Case(n, t, heads, g)
    for _ in range(STEPS):
        q, acc, qsl, proj = case.draw()
        m = proj.shape[0]
        expected = case.reference(qsl, proj)
        out = case.replayssm(qsl, proj)
        torch.testing.assert_close(out[:m], expected, atol=3e-2, rtol=1.6e-2)
        assert not out[m:].any()
        torch.testing.assert_close(
            case.conv[case.slot.long()].flatten(2),
            case.stock_conv[case.idx[:, 0].long()],
            atol=0,
            rtol=0,
        )
        case.advance(q, acc)
    requests = torch.arange(n, device="cuda")
    torch.testing.assert_close(
        case.effective_state(),
        case.stock_state[case.idx[requests, case.acc_prev - 1].long()],
        atol=3e-3,
        rtol=1e-2,
    )
    records = (case.r0[0] + torch.arange(int(case.c[0]), device="cuda")) % R
    keys = case.rings[1][int(case.ring_slot[0]), :, records]
    assert (keys != keys.bfloat16().float()).any(), "keys stored at bf16 precision"


@requires_replayssm_gpu
@pytest.mark.parametrize("t", [6, 9])
def test_kda_replayssm_checkpoint_matches_fp64_fold(t):
    g = torch.Generator(device="cuda").manual_seed(t)
    case = _Case(4, t, 16, g)
    expected = case.state[case.slot.long()].double()
    for _ in range(128):
        q, acc, qsl, proj = case.draw()
        case.replayssm(qsl, proj)
        # a flushing step folds the ring's c records into the checkpoint
        flushed = torch.where(case.c + q > L, case.c, 0)
        expected = case.effective_state(expected, flushed)
        case.advance(q, acc)
    actual = case.state[case.slot.long()].double()
    assert (actual - expected).norm() / expected.norm() < 1e-5


@pytest.fixture
def replay_layers(model_dir, dist_init):
    config = create_vllm_config(
        model_name=model_dir,
        dtype=torch.bfloat16,
        hf_config_override={"linear_num_heads": 16},
    )
    config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=5
    )
    config.cache_config.use_replayssm = True
    config.cache_config.enable_prefix_caching = True
    config.cache_config.mamba_block_size = 16
    config.additional_config = {"kda_prefill_backend": "triton"}
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        layers = [
            Glm5NextLinearAttention(
                config.model_config.hf_text_config, config, f"layers.{i}.kda"
            )
            for i in range(2)
        ]
    return config, layers


@requires_replayssm_gpu
def test_materialize_matches_fp64_replay(replay_layers):
    g = torch.Generator(device="cuda").manual_seed(0)
    flush = list(range(L + 1)) + [-1]
    n = len(flush)
    config, layers = replay_layers
    config.cache_config.kv_cache_layout = KVCacheLayout.BLHNC.name
    group = KVCacheGroup.from_layers(
        {m.prefix: m.get_kv_cache_config(config) for m in layers}
    )
    spec = group.kv_cache_specs[layers[0].prefix]
    assert isinstance(spec, MambaSpec)
    plan = get_kv_cache_config_from_groups(config, [group], num_blocks=3 * n + 1)
    pages = allocate_kv_cache(plan, torch.device("cuda"), KVCacheLayout.BLHNC)
    bind_kv_cache_to_layers(pages, {m.prefix: m for m in layers})
    for layer in layers:
        assert layer.kv_cache[2].data_ptr() % 16 == 0
        layer.kv_cache[1].normal_(generator=g).mul_(0.1)
        u, k, g_ring = layer.kv_cache[2:5]
        rings = slice(n + 1, 2 * n + 1)
        u[rings].normal_(generator=g)
        k[rings] = torch.randn(k[rings].shape, generator=g, device="cuda")
        g_ring[rings].uniform_(-5.0, 0.0, generator=g)
    originals = [layer.kv_cache[1].clone() for layer in layers]

    cuda = dict(dtype=torch.int32, device="cuda")
    src = torch.randperm(n, generator=g, device="cuda").int() + 1
    ring, dst = src + n, src + 2 * n
    start = torch.randint(0, R, (n,), generator=g, device="cuda").int()
    # Put the inactive request between active rows and move one live slot.
    batch = torch.arange(n, **cuda).roll(2)
    live_cols = torch.ones(n, **cuda)
    live_cols[1] = 2
    table = torch.stack((dst, src, ring, ring), dim=1)
    table[1, 1:] = table[1, :3].clone()
    ctx = ReplaySSMModelContext.create(
        [(layers, spec, table[batch])], n, materialize_prefixes=True
    )
    for layer in layers:
        trackers = layer.kv_cache[-1]
        trackers[src, 0] = start
        trackers[src, 1] = torch.tensor(flush, **cuda).sub(1).clamp_min(0)
    query_lens = torch.ones(n, **cuda)
    query_lens[0] = spec.block_size
    query_lens = query_lens[batch]
    computed = torch.full((n,), spec.block_size, **cuda)
    computed[-1] -= 1
    ctx.postprocess(
        idx_mapping=batch,
        query_metadata=query_lens,
        query_metadata_is_cumulative=False,
        num_computed_tokens=computed,
        num_computed_is_post_step=True,
        num_accepted_tokens=torch.ones_like(query_lens),
        is_prefilling=query_lens > 1,
        live_cols=live_cols,
        num_reqs=n,
    )

    for layer, original in zip(layers, originals):
        state = layer.kv_cache[1]
        u, k, g_ring = layer.kv_cache[2:5]
        expected = original.clone()
        for i in range(n - 1):
            s = original[src[i]].double()
            for j in range(flush[i]):
                row = (int(start[i]) + j) % R
                u_j, k_j, g_j = (x[ring[i], :, row].double() for x in (u, k, g_ring))
                s = s * g_j.exp()[:, None] + u_j[:, :, None] * k_j[:, None]
            expected[dst[i]] = s.float()
        torch.testing.assert_close(state, expected, atol=1e-5, rtol=1e-5)


def _precopy_context(config, layer, table, num_blocks):
    group = KVCacheGroup.from_layers({layer.prefix: layer.get_kv_cache_config(config)})
    device = table.device
    kv_config = get_kv_cache_config_from_groups(config, [group], num_blocks=num_blocks)
    forward_context = {layer.prefix: layer}
    bind_kv_cache_to_layers(
        allocate_kv_cache(kv_config, device, KVCacheLayout.LBNHC), forward_context
    )
    copy = Glm5NextForCausalLM.get_mamba_state_copy_funcs({layer.mamba_type})
    ctx = MambaSpecDecodeGPUContext.create(
        len(table), kv_config, copy, forward_context, device
    )
    ctx.initialize_from_forward_context(
        kv_config, forward_context, copy, [table], [table]
    )
    return ctx


@requires_replayssm_gpu
@pytest.mark.parametrize("stale", [[31, 2], [-1090470143, 1065353216]])
@torch.inference_mode()
def test_detached_prefill_checkpoint_survives_precopy(
    replay_layers, workspace_init, stale
):
    config, (layer, _) = replay_layers
    device = torch.device("cuda")
    config.cache_config.mamba_block_size = 64
    table = torch.tensor([[0, 3, 0], [4, 0, 0]], dtype=torch.int32, device=device)
    ctx = _precopy_context(config, layer, table, num_blocks=5)
    assert ctx.replayssm is not None
    _, state, u, k, g, trackers = layer.kv_cache
    for weight in layer.parameters():
        weight.zero_()
    layer.process_weights_after_loading()
    state[1].fill_(9)
    state[2].fill_(5)
    u[2].fill_(1)
    k[2].fill_(2)
    g[2].zero_()
    trackers[:2] = trackers.new_tensor([[7, 3], stale])
    lens = [70, 8]
    common = create_common_attn_metadata(BatchSpec(lens, lens), 64, device)
    common.block_table_tensor = table
    common.mamba_prefill_checkpoints = {0: (64, 1)}
    builder = layer.get_attn_backend().get_builder_cls()(
        layer.get_kv_cache_spec(config), [layer.prefix], config, device
    )
    meta = builder.build(0, common)
    hidden = torch.zeros(
        78, config.model_config.get_hidden_size(), dtype=torch.bfloat16, device=device
    )
    with (
        set_current_vllm_config(config),
        set_forward_context({layer.prefix: meta}, config),
    ):
        layer(hidden, torch.arange(len(hidden), device=device))
    one = table.new_ones(2)
    zero = torch.zeros_like(one)
    query = table.new_tensor(lens)
    ctx.replayssm.postprocess(
        idx_mapping=None,
        query_metadata=query,
        query_metadata_is_cumulative=False,
        num_computed_tokens=query,
        num_computed_is_post_step=True,
        num_accepted_tokens=one,
        is_prefilling=one.bool(),
        live_cols=table.new_tensor([1, 0]),
        num_reqs=2,
    )
    assert trackers[:2].tolist() == [[7, 3], [0, 0]]
    table[0] = table.new_tensor([1, 2, 3])
    ctx.run_fused_precopy(1, one, zero, one, None)
    ctx.replayssm.reset_new_slots(
        idx_mapping=None, src_cols=zero, dst_cols=one, num_reqs=1
    )
    assert (state[1:3] == 0).all()


@requires_replayssm_gpu
def test_ring_block_folds_before_precopy_and_publishes(replay_layers):
    config, (layer, _) = replay_layers
    device = torch.device("cuda")
    table = torch.tensor([[1, 2, 3]], dtype=torch.int32, device=device)
    ctx = _precopy_context(config, layer, table, num_blocks=4)
    conv, state, u, k, g, trackers = layer.kv_cache
    conv[1].fill_(3)
    state[1].fill_(1)
    trackers[1] = torch.tensor([31, 2], device=device)
    u[2].fill_(1)
    k[2].fill_(2)
    g[2].zero_()
    src_col = torch.tensor([0], dtype=torch.int32, device=device)
    live_col = torch.ones_like(src_col)
    ctx.run_fused_precopy(1, live_col, src_col, live_col, None)
    assert ctx.replayssm is not None
    ctx.replayssm.reset_new_slots(
        idx_mapping=None, src_cols=src_col, dst_cols=live_col, num_reqs=1
    )
    assert (state[1:3] == 5).all()
    assert trackers[1:3].tolist() == [[1, 0], [1, 0]]
    assert (conv[2, :-1] == 3).all()

    u[3].fill_(3)
    k[3].fill_(2)
    g[3].zero_()
    ctx.replayssm.postprocess(
        idx_mapping=None,
        query_metadata=live_col * 4,
        query_metadata_is_cumulative=False,
        num_computed_tokens=live_col * 17,
        num_computed_is_post_step=True,
        num_accepted_tokens=live_col * 2,
        is_prefilling=torch.zeros(1, dtype=torch.bool, device=device),
        live_cols=live_col,
        num_reqs=1,
    )
    assert (state[1] == 11).all() and (state[2] == 5).all()
    assert trackers[1:3].tolist() == [[0, 0], [1, 2]]


@pytest.mark.parametrize("enable_prefix_caching", [False, True], ids=["no_pc", "pc"])
def test_verify_rows_get_state_and_ring_block(enable_prefix_caching):
    block_size, num_spec, device = 16, 3, torch.device("cpu")
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", block_size=block_size
    )
    vllm_config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=num_spec
    )
    vllm_config.cache_config.use_replayssm = True
    vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    builder = kda_replayssm.KDAReplaySSMVerifyBackend.get_builder_cls()(
        kv_cache_spec=MambaSpec(
            block_size=block_size, shapes=((16, 64),), dtypes=(torch.float16,)
        ),
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=device,
    )

    seq_lens = [20, 47, 64]
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=[num_spec + 1] * len(seq_lens)),
        block_size,
        device,
    )
    if enable_prefix_caching:
        num_cols = vllm_config.model_config.max_model_len // block_size
        state_col = torch.tensor([(s - 1) // block_size for s in seq_lens])
    else:
        num_cols, state_col = 2, torch.zeros(len(seq_lens), dtype=torch.long)
    table = torch.arange(len(seq_lens) * num_cols, dtype=torch.int32).view(
        len(seq_lens), num_cols
    )
    common.block_table_tensor = table

    meta = builder.build(
        0,
        common,
        num_accepted_tokens=torch.ones(len(seq_lens), dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.full((len(seq_lens),), num_spec),
    )

    expected = table.gather(1, state_col[:, None] + torch.arange(2))
    assert meta.num_spec_decodes == len(seq_lens)
    torch.testing.assert_close(meta.spec_state_indices_tensor, expected)

    # A one-token chunk inside a prompt must update the checkpoint directly.
    mid = create_common_attn_metadata(BatchSpec([12], [1]), block_size, device)
    mid.block_table_tensor = table[:1]
    mid.is_prefilling = torch.tensor([True])
    assert builder.build(0, mid).num_prefills == 1
