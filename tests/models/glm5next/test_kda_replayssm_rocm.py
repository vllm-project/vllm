# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash ROCm KDA ReplaySSM: multi-step verify parity, CUDA graph
capture, prefix-cache materializer, verify metadata, and startup checks."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig
from vllm.config.mamba import MambaBackendEnum
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.models.glm5next.amd import kda_replayssm
from vllm.models.glm5next.amd.ops.third_party.kda import fused_recurrent_kda
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated
from vllm.v1.kv_cache_interface import MambaSpec

D, W, LOWER_BOUND, EPS, STEPS = 128, 4, -5.0, 1e-5, 8
L, R = kda_replayssm.WINDOW, kda_replayssm.RING_LEN


class _Case:
    """Weights, ReplaySSM pages (state block `slot[n]`, ring block
    `ring_slot[n]`), and stock pool (`T` state blocks per request)."""

    def __init__(self, n: int, t: int, h: int, state_dtype: torch.dtype, g):
        rand = lambda *shape, scale=1.0: (
            torch.randn(*shape, generator=g, device="cuda") * scale
        )
        self.n, self.t, self.h, self.state_dtype, self.g = n, t, h, state_dtype, g
        self.conv_weight = rand(3 * h * D, W, scale=0.5)
        self.a_log = (torch.rand(h, generator=g, device="cuda") * 15 + 1).log()
        self.dt_bias = rand(h, D, scale=0.5)
        self.norm = (1 + rand(D, scale=0.1)).bfloat16()
        self.f_b = rand(h * D, D, scale=D**-0.5).bfloat16()
        self.g_b = rand(h * D, D, scale=D**-0.5).bfloat16()
        conv0 = rand(n, t + 2, 3 * h * D).bfloat16()
        state0 = rand(n, h, D, D, scale=0.05).to(state_dtype)

        conv_bytes, state_bytes = conv0[0].nbytes, state0[0].nbytes
        ring_bytes = sum(
            h * R * D * dt.itemsize for dt in kda_replayssm.ring_dtypes(state_dtype)
        )
        page = max(conv_bytes + state_bytes, ring_bytes)
        pages = torch.empty(2 * n + 1, page, dtype=torch.int8, device="cuda")
        pages.view(torch.bfloat16).normal_(generator=g)
        self.conv = pages[:, :conv_bytes].view(torch.bfloat16).view(-1, *conv0[0].shape)
        self.state = (
            pages[:, conv_bytes : conv_bytes + state_bytes]
            .view(state_dtype)
            .view(-1, h, D, D)
        )
        self.rings = kda_replayssm.ring_views(pages, h, D, state_dtype)
        blocks = torch.randperm(2 * n, generator=g, device="cuda").int() + 1
        self.slot, self.ring_slot = blocks[:n], blocks[n:]
        self.conv[self.slot.long()] = conv0
        self.state[self.slot.long()] = state0

        self.idx = torch.arange(1, n * t + 1, device="cuda", dtype=torch.int32).view(
            n, t
        )
        self.stock_conv = conv0.new_zeros(n * t + 1, t + 2, 3 * h * D)
        self.stock_state = state0.new_zeros(n * t + 1, h, D, D)
        self.stock_conv[self.idx[:, 0].long()] = conv0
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
        proj = torch.randn(int(qsl[-1]), pitch, generator=g, device="cuda").bfloat16()
        return q, acc, qsl, proj

    def split(self, proj):
        return proj.split((3 * self.h * D, self.h, D, D), -1)

    def replayssm(self, qsl, proj):
        qkv, beta, f_a, g_a = self.split(proj)
        h, m = self.h, proj.shape[0]
        qkv_conv = causal_conv1d_update(
            qkv.clone(),
            self.conv.transpose(-1, -2),
            self.conv_weight,
            None,
            activation="silu",
            conv_state_indices=self.slot,
            num_accepted_tokens=self.acc_prev,
            query_start_loc=qsl,
            max_query_len=self.t,
        )
        q_s, k_s, v_s = qkv_conv.split(h * D, -1)
        g1 = F.linear(f_a, self.f_b).view(1, m, h, D)
        g2 = F.linear(g_a, self.g_b).view(m, h, D)
        u_ring, k_ring, g_ring = self.rings
        core = kda_replayssm.kda_replayssm_verify(
            q=q_s,
            k=k_s,
            v=v_s,
            g=g1,
            beta=beta.unsqueeze(0),
            a_log=self.a_log.view(1, 1, h, 1),
            dt_bias=self.dt_bias.view(-1),
            query_start_loc=qsl,
            slot=self.slot,
            ring_slot=self.ring_slot,
            ring_start=self.r0,
            num_committed=self.c,
            checkpoint=self.state,
            u_ring=u_ring,
            k_ring=k_ring,
            g_ring=g_ring,
            lower_bound=LOWER_BOUND,
            scale=D**-0.5,
            window=L,
        )
        return rms_norm_gated(
            core[0], g2, self.norm, None, activation="sigmoid", eps=EPS
        ).view(m, h, D)

    def stock(self, qsl, proj):
        qkv, beta, f_a, g_a = self.split(proj)
        h, m = self.h, proj.shape[0]
        qkv_conv = causal_conv1d_update(
            qkv.clone(),
            self.stock_conv.transpose(-1, -2),
            self.conv_weight,
            None,
            activation="silu",
            conv_state_indices=self.idx[:, 0],
            num_accepted_tokens=self.acc_prev,
            query_start_loc=qsl,
            max_query_len=self.t,
        )
        q_s, k_s, v_s = (x.reshape(1, m, h, D) for x in qkv_conv.split(h * D, -1))
        g1 = F.linear(f_a, self.f_b).view(1, m, h, D)
        g2 = F.linear(g_a, self.g_b).view(m, h, D)
        core = torch.empty(1, m, h, D, device="cuda", dtype=torch.bfloat16)
        fused_recurrent_kda(
            q=q_s,
            k=k_s,
            v=v_s,
            g=g1,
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
        return rms_norm_gated(
            core[0], g2, self.norm, None, activation="sigmoid", eps=EPS
        ).view(m, h, D)

    def advance(self, q, acc):
        flush = self.c + q > L
        self.r0 = torch.where(flush, (self.r0 + self.c) % R, self.r0)
        self.c = torch.where(flush, acc, self.c + acc)
        self.acc_prev = acc

    def effective_state(self):
        s = self.state[self.slot.long()].float().clone()
        u, k, g = (ring[self.ring_slot.long()].float() for ring in self.rings)
        n = torch.arange(self.n, device="cuda")
        for j in range(int(self.c.max())):
            row = (self.r0 + j) % R
            u_j, k_j, g_j = (x[n, :, row] for x in (u, k, g))
            step = s * g_j.exp()[:, :, None] + u_j[..., None] * k_j[:, :, None]
            s = torch.where((self.c > j).view(-1, 1, 1, 1), step, s)
        return s.to(self.state_dtype)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Requires ROCm")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n", [1, 7, 64])
@pytest.mark.parametrize("heads", [8, 16], ids=["tp8", "tp4"])
@pytest.mark.parametrize("t", [6, 9])
def test_kda_replayssm_matches_per_token_state(t, heads, n, state_dtype):
    g = torch.Generator(device="cuda").manual_seed(1000 * t + heads + n)
    case = _Case(n, t, heads, state_dtype, g)
    out_atol = 2e-2 if state_dtype == torch.float32 else 4e-2
    out_rtol = 1.6e-2 if state_dtype == torch.float32 else 3e-2
    for _ in range(STEPS):
        q, acc, qsl, proj = case.draw()
        expected = case.stock(qsl, proj)
        out = case.replayssm(qsl, proj)
        torch.testing.assert_close(out, expected, atol=out_atol, rtol=out_rtol)
        torch.testing.assert_close(
            case.conv[case.slot.long()],
            case.stock_conv[case.idx[:, 0].long()],
            atol=0,
            rtol=0,
        )
        case.advance(q, acc)
    requests = torch.arange(n, device="cuda")
    ref_state = case.stock_state[case.idx[requests, case.acc_prev - 1].long()]
    if state_dtype == torch.float32:
        torch.testing.assert_close(
            case.effective_state(), ref_state, atol=1e-4, rtol=1e-4
        )
    else:
        torch.testing.assert_close(
            case.effective_state(), ref_state, atol=2e-2, rtol=2e-2
        )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Requires ROCm")
def test_kda_replayssm_dep_64_heads_and_null_slot():
    """Verify TP1/DEP (64 local heads) and padded null slots zero their output."""
    n, t, h = 4, 6, 64
    g = torch.Generator(device="cuda").manual_seed(77)
    case = _Case(n, t, h, torch.float32, g)
    q, _, qsl, proj = case.draw()
    qkv, beta, f_a, _ = case.split(proj)
    m = proj.shape[0]
    g1 = F.linear(f_a, case.f_b).view(1, m, h, D)
    q_s, k_s, v_s = qkv.split(h * D, -1)
    # Mark request 2 as a padded NULL_BLOCK_ID slot.
    slot = case.slot.clone()
    slot[2] = 0
    out = torch.full((1, m, h, D), float("nan"), dtype=torch.bfloat16, device="cuda")
    kda_replayssm.kda_replayssm_verify(
        q=q_s,
        k=k_s,
        v=v_s,
        g=g1,
        beta=beta.unsqueeze(0),
        a_log=case.a_log.view(1, 1, h, 1),
        dt_bias=case.dt_bias.view(-1),
        query_start_loc=qsl,
        slot=slot,
        ring_slot=case.ring_slot,
        ring_start=case.r0,
        num_committed=case.c,
        checkpoint=case.state,
        u_ring=case.rings[0],
        k_ring=case.rings[1],
        g_ring=case.rings[2],
        lower_bound=LOWER_BOUND,
        scale=D**-0.5,
        window=L,
        out=out,
    )
    bos2, eos2 = int(qsl[2]), int(qsl[3])
    assert torch.isfinite(out).all()
    assert (out[0, bos2:eos2] == 0).all()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Requires ROCm")
def test_kda_replayssm_cudagraph_matches_eager():
    n, t, h = 8, 9, 16
    g = torch.Generator(device="cuda").manual_seed(123)
    case = _Case(n, t, h, torch.float32, g)
    # Seed non-zero committed ring entries so replay & flush both run in graph.
    case.c.fill_(10)
    for ring in case.rings:
        ring[case.ring_slot.long()].normal_(generator=g).mul_(0.1)
    case.rings[2][case.ring_slot.long()].uniform_(-2.0, 0.0, generator=g)

    _, _, qsl, proj = case.draw()
    qkv, beta, f_a, _ = case.split(proj)
    m = proj.shape[0]
    g1 = F.linear(f_a, case.f_b).view(1, m, h, D)
    q_s, k_s, v_s = qkv.split(h * D, -1)

    state_backup = case.state.clone()
    rings_backup = [r.clone() for r in case.rings]

    out_eager = torch.empty((1, m, h, D), dtype=torch.bfloat16, device="cuda")
    kda_replayssm.kda_replayssm_verify(
        q=q_s,
        k=k_s,
        v=v_s,
        g=g1,
        beta=beta.unsqueeze(0),
        a_log=case.a_log.view(1, 1, h, 1),
        dt_bias=case.dt_bias.view(-1),
        query_start_loc=qsl,
        slot=case.slot,
        ring_slot=case.ring_slot,
        ring_start=case.r0,
        num_committed=case.c,
        checkpoint=case.state,
        u_ring=case.rings[0],
        k_ring=case.rings[1],
        g_ring=case.rings[2],
        lower_bound=LOWER_BOUND,
        scale=D**-0.5,
        window=L,
        out=out_eager,
    )
    state_eager = case.state.clone()

    # Restore inputs and run inside HIP/CUDA graph
    case.state.copy_(state_backup)
    for r, b in zip(case.rings, rings_backup):
        r.copy_(b)
    out_graph = torch.empty_like(out_eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kda_replayssm.kda_replayssm_verify(
            q=q_s,
            k=k_s,
            v=v_s,
            g=g1,
            beta=beta.unsqueeze(0),
            a_log=case.a_log.view(1, 1, h, 1),
            dt_bias=case.dt_bias.view(-1),
            query_start_loc=qsl,
            slot=case.slot,
            ring_slot=case.ring_slot,
            ring_start=case.r0,
            num_committed=case.c,
            checkpoint=case.state,
            u_ring=case.rings[0],
            k_ring=case.rings[1],
            g_ring=case.rings[2],
            lower_bound=LOWER_BOUND,
            scale=D**-0.5,
            window=L,
            out=out_graph,
        )
    case.state.copy_(state_backup)
    for r, b in zip(case.rings, rings_backup):
        r.copy_(b)
    graph.replay()
    torch.testing.assert_close(out_graph, out_eager, atol=0, rtol=0)
    torch.testing.assert_close(case.state, state_eager, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Requires ROCm")
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_materialize_matches_fp64_replay(state_dtype):
    g = torch.Generator(device="cuda").manual_seed(0)
    num_layers, heads, max_num_reqs = 2, 16, 32
    flush = list(range(L + 9 + 1)) + [-1]
    n = len(flush)
    layers = []
    for _ in range(num_layers):
        page_bytes = heads * D * D * state_dtype.itemsize
        pages = torch.empty(3 * n + 1, page_bytes, dtype=torch.int8, device="cuda")
        state = pages.view(state_dtype).view(-1, heads, D, D)
        state.normal_(generator=g).mul_(0.1)
        u, k, g_ring = kda_replayssm.ring_views(pages, heads, D, state_dtype)
        rings = slice(n + 1, 2 * n + 1)
        u[rings].normal_(generator=g)
        k[rings].normal_(generator=g)
        g_ring[rings].uniform_(-5.0, 0.0, generator=g)
        layers.append(SimpleNamespace(kv_cache=(None, state, u, k, g_ring)))
    originals = [layer.kv_cache[1].clone() for layer in layers]

    cuda = dict(dtype=torch.int32, device="cuda")
    src = torch.randperm(n, generator=g, device="cuda").int() + 1
    ring, dst = src + n, src + 2 * n
    start = torch.randint(0, R, (n,), generator=g, device="cuda").int()
    flush_count = torch.full((max_num_reqs,), -1, **cuda)
    flush_count[:n] = torch.tensor(flush, **cuda)
    ring_start = torch.zeros(max_num_reqs, **cuda)
    ring_start[:n] = start
    slots = []
    for column in (src, ring, dst):
        table = torch.zeros(num_layers, max_num_reqs, **cuda)
        table[:, :n] = column
        slots.append(table)
    active = torch.full((max_num_reqs,), -1, **cuda)
    active[: n - 1] = torch.arange(n - 1, **cuda)

    kda_replayssm.replayssm_materializer(layers)(
        *slots, ring_start, flush_count, active, n
    )

    atol = 1e-5 if state_dtype == torch.float32 else 2e-2
    rtol = 1e-5 if state_dtype == torch.float32 else 2e-2
    for layer, original in zip(layers, originals):
        state, u, k, g_ring = layer.kv_cache[1:]
        expected = original.clone()
        for i in range(n - 1):
            s = original[src[i]].double()
            for j in range(flush[i]):
                row = (int(start[i]) + j) % R
                u_j, k_j, g_j = (x[ring[i], :, row].double() for x in (u, k, g_ring))
                s = s * g_j.exp()[:, None] + u_j[:, :, None] * k_j[:, None]
            expected[dst[i]] = s.to(state_dtype)
        # Compare all dst slots (including untouched inactive slot) and src slots;
        # ring pages hold fp32 g_ring bits whose lower half can alias bf16 NaN.
        checked = torch.cat([src.long(), dst.long()])
        assert torch.isfinite(state[checked]).all()
        torch.testing.assert_close(
            state[checked], expected[checked], atol=atol, rtol=rtol
        )


@pytest.mark.parametrize("enable_prefix_caching", [False, True], ids=["no_pc", "pc"])
def test_verify_rows_get_state_and_ring_block(enable_prefix_caching):
    block_size, num_spec, device = 16, 5, torch.device("cpu")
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


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Requires ROCm")
def test_check_supported_validation():
    def _cfg(
        num_spec=5,
        buffer_len=16,
        backend=MambaBackendEnum.TRITON,
        dtype=torch.bfloat16,
    ):
        return SimpleNamespace(
            num_speculative_tokens=num_spec,
            cache_config=SimpleNamespace(replayssm_buffer_len=buffer_len),
            mamba_config=SimpleNamespace(backend=backend),
            model_config=SimpleNamespace(dtype=dtype),
        )

    # Valid configs (MTP5, DSpark8, DEP 64 heads, bf16/fp32 state)
    kda_replayssm.check_supported(
        _cfg(num_spec=5), 16, 128, (torch.bfloat16, torch.float32), -5.0
    )
    kda_replayssm.check_supported(
        _cfg(num_spec=8), 64, 128, (torch.bfloat16, torch.bfloat16), -5.0
    )

    # Invalid: no spec decode
    with pytest.raises(ValueError, match="speculative tokens"):
        kda_replayssm.check_supported(
            _cfg(num_spec=0), 16, 128, (torch.bfloat16, torch.float32), -5.0
        )
    # Invalid: flashinfer backend
    with pytest.raises(ValueError, match="--mamba-backend"):
        kda_replayssm.check_supported(
            _cfg(backend=MambaBackendEnum.FLASHINFER),
            16,
            128,
            (torch.bfloat16, torch.float32),
            -5.0,
        )
    # Invalid: head_dim=64 does not fit RING_LEN=32 rings in one Mamba page
    with pytest.raises(ValueError, match="head_dim"):
        kda_replayssm.check_supported(
            _cfg(num_spec=5), 16, 64, (torch.bfloat16, torch.float32), -5.0
        )
    # Invalid: non-negative lower_bound
    with pytest.raises(ValueError, match="lower bound"):
        kda_replayssm.check_supported(
            _cfg(num_spec=8), 16, 128, (torch.bfloat16, torch.float32), 0.0
        )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Requires ROCm")
@pytest.mark.parametrize("conv_dim_first", [False, True], ids=["SD", "DS"])
def test_glm5next_kda_layer_forward_replayssm_vs_stock(conv_dim_first):
    """Exercise Glm5NextLinearAttention._forward directly with use_replayssm=True
    (pure spec-verify and mixed prefill+spec) against stock fused_recurrent_kda."""
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context
    from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    device = torch.device("cuda")
    h, t, n = 8, 6, 3
    g = torch.Generator(device=device).manual_seed(99)

    def _make_layer(use_replayssm: bool):
        layer = object.__new__(Glm5NextLinearAttention)
        torch.nn.Module.__init__(layer)
        layer.prefix = "model.layers.0.linear_attn"
        layer.head_dim = D
        layer.num_heads = h
        layer.local_num_heads = h
        layer.local_projection_size = h * D
        layer.conv_size = W
        layer.num_spec = t - 1
        layer.tp_size = 1
        layer.kda_safe_gate = True
        layer.kda_lower_bound = LOWER_BOUND
        layer.kda_prefill_backend = "triton"
        layer.kda_prefill_conv = "triton"
        layer.kda_decode_backend = "replayssm" if use_replayssm else "triton"
        layer._conv_state_dim_first = conv_dim_first
        layer._triton_checkpoint_spec = None
        layer._checkpoint_exporter = None
        layer.use_replayssm = use_replayssm
        layer.replayssm_buffer_len = L
        layer.conv1d = SimpleNamespace(
            weight=torch.randn(3 * h * D, 1, W, generator=g, device=device) * 0.5,
            bias=None,
        )
        layer.A_log = (
            torch.rand(1, 1, h, 1, generator=g, device=device) * 15 + 1
        ).log()
        layer.dt_bias = torch.randn(h * D, generator=g, device=device) * 0.5
        layer.o_norm = None
        return layer

    layer_r = _make_layer(True)
    layer_s = _make_layer(False)
    # Share exact weights
    layer_s.conv1d.weight = layer_r.conv1d.weight.clone()
    layer_s.A_log = layer_r.A_log.clone()
    layer_s.dt_bias = layer_r.dt_bias.clone()

    conv0_sd = torch.randn(n, t + 2, 3 * h * D, generator=g, device=device).bfloat16()
    conv0 = conv0_sd.transpose(-1, -2).contiguous() if conv_dim_first else conv0_sd
    conv_shape = (3 * h * D, t + 2) if conv_dim_first else (t + 2, 3 * h * D)
    state0 = torch.randn(n, h, D, D, generator=g, device=device) * 0.05

    # Allocate ReplaySSM pages (n spec slots + n ring slots + 1 prefill slot)
    conv_bytes, state_bytes = conv0[0].nbytes, state0[0].nbytes
    page = max(conv_bytes + state_bytes, h * R * D * 12)
    num_pages_r = 2 * n + 2
    pages = torch.zeros(num_pages_r, page, dtype=torch.int8, device=device)
    conv_r = pages[:, :conv_bytes].view(torch.bfloat16).view(-1, *conv_shape)
    state_r = (
        pages[:, conv_bytes : conv_bytes + state_bytes]
        .view(torch.float32)
        .view(-1, h, D, D)
    )
    rings_r = kda_replayssm.ring_views(pages, h, D, torch.float32)
    slot_r = torch.arange(1, n + 1, device=device, dtype=torch.int32)
    ring_slot_r = torch.arange(n + 1, 2 * n + 1, device=device, dtype=torch.int32)
    prefill_slot_r = 2 * n + 1
    conv_r[slot_r.long()] = conv0
    state_r[slot_r.long()] = state0
    layer_r.kv_cache = (conv_r, state_r, *rings_r)
    layer_r._replayssm_ring_start = torch.zeros(
        num_pages_r, dtype=torch.int32, device=device
    )
    layer_r._replayssm_prev_num_accepted = torch.zeros(
        num_pages_r, dtype=torch.int32, device=device
    )

    # Stock cache (n * t blocks + 1 prefill slot)
    idx_s = torch.arange(1, n * t + 1, device=device, dtype=torch.int32).view(n, t)
    prefill_slot_s = n * t + 1
    conv_s = torch.zeros(n * t + 2, *conv_shape, dtype=torch.bfloat16, device=device)
    state_s = torch.zeros(n * t + 2, h, D, D, dtype=torch.float32, device=device)
    conv_s[idx_s[:, 0].long()] = conv0
    state_s[idx_s[:, 0].long()] = state0
    layer_s.kv_cache = (conv_s, state_s)

    # Run 4 consecutive pure spec-verify steps through Glm5NextLinearAttention._forward
    acc_prev = torch.ones(n, dtype=torch.int32, device=device)
    for step in range(4):
        q = torch.tensor([t, max(1, t - 2), t - 1], dtype=torch.int32, device=device)
        qsl = F.pad(q.cumsum(0), (1, 0)).int()
        m = int(qsl[-1])
        qkv = torch.randn(m, 3 * h * D, generator=g, device=device).bfloat16()
        g1 = torch.randn(1, m, h, D, generator=g, device=device).bfloat16()
        beta = torch.randn(1, m, h, generator=g, device=device).bfloat16()
        g2 = torch.randn(m, h, D, generator=g, device=device).bfloat16()

        meta_r = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=n,
            num_spec_decode_tokens=m,
            num_actual_tokens=m,
            has_initial_state=None,
            spec_query_start_loc=qsl,
            non_spec_query_start_loc=None,
            spec_state_indices_tensor=torch.stack([slot_r, ring_slot_r], dim=1),
            non_spec_state_indices_tensor=None,
            spec_sequence_masks=torch.ones(n, dtype=torch.bool, device=device),
            spec_token_indx=torch.arange(m, dtype=torch.int32, device=device),
            non_spec_token_indx=torch.empty(0, dtype=torch.int32, device=device),
            num_accepted_tokens=acc_prev,
        )
        meta_s = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=n,
            num_spec_decode_tokens=m,
            num_actual_tokens=m,
            has_initial_state=None,
            spec_query_start_loc=qsl,
            non_spec_query_start_loc=None,
            spec_state_indices_tensor=idx_s,
            non_spec_state_indices_tensor=None,
            spec_sequence_masks=torch.ones(n, dtype=torch.bool, device=device),
            spec_token_indx=torch.arange(m, dtype=torch.int32, device=device),
            non_spec_token_indx=torch.empty(0, dtype=torch.int32, device=device),
            num_accepted_tokens=acc_prev,
        )
        out_r = torch.empty(1, m, h, D, dtype=torch.bfloat16, device=device)
        out_s = torch.empty(1, m, h, D, dtype=torch.bfloat16, device=device)

        with set_forward_context({layer_r.prefix: meta_r}, vllm_config=VllmConfig()):
            layer_r._forward(qkv.clone(), g1, beta, out_r, g2)
        with set_forward_context({layer_s.prefix: meta_s}, vllm_config=VllmConfig()):
            layer_s._forward(qkv.clone(), g1, beta, out_s, g2)

        torch.testing.assert_close(out_r, out_s, atol=2e-2, rtol=1.6e-2)
        torch.testing.assert_close(
            conv_r[slot_r.long()], conv_s[idx_s[:, 0].long()], atol=0, rtol=0
        )

        # Advance trackers
        acc = torch.clamp(q - (step % 2), min=1).int()
        c_cur = layer_r._replayssm_prev_num_accepted[slot_r.long()]
        r0_cur = layer_r._replayssm_ring_start[slot_r.long()]
        flush = c_cur + q > L
        layer_r._replayssm_ring_start[slot_r.long()] = torch.where(
            flush, (r0_cur + c_cur) % R, r0_cur
        )
        layer_r._replayssm_prev_num_accepted[slot_r.long()] = torch.where(
            flush, acc, c_cur + acc
        )
        acc_prev = acc

    # Step 5: mixed prefill + spec-verify batch through Glm5NextLinearAttention._forward
    q_spec = torch.tensor([t, max(1, t - 2), t - 1], dtype=torch.int32, device=device)
    qsl_spec = F.pad(q_spec.cumsum(0), (1, 0)).int()
    m_spec = int(qsl_spec[-1])
    m_prefill = 10
    m_tot = m_prefill + m_spec
    from vllm.v1.attention.backends.gdn_attn import compute_causal_conv1d_metadata

    qsl_ns_cpu = torch.tensor([0, m_prefill], dtype=torch.int32)
    qsl_ns = qsl_ns_cpu.to(device)
    nums_dict, batch_ptr, token_chunk_offset_ptr = compute_causal_conv1d_metadata(
        qsl_ns_cpu, device=device
    )
    qkv = torch.randn(m_tot, 3 * h * D, generator=g, device=device).bfloat16()
    g1 = torch.randn(1, m_tot, h, D, generator=g, device=device).bfloat16()
    beta = torch.randn(1, m_tot, h, generator=g, device=device).bfloat16()
    g2 = torch.randn(m_tot, h, D, generator=g, device=device).bfloat16()
    ns_idx = torch.arange(0, m_prefill, dtype=torch.long, device=device)
    sp_idx = torch.arange(m_prefill, m_tot, dtype=torch.long, device=device)
    has_init = torch.tensor([False], dtype=torch.bool, device=device)
    seq_masks = torch.tensor([False] + [True] * n, dtype=torch.bool, device=device)

    meta_r = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=m_prefill,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=n,
        num_spec_decode_tokens=m_spec,
        num_actual_tokens=m_tot,
        has_initial_state=has_init,
        spec_query_start_loc=qsl_spec,
        non_spec_query_start_loc=qsl_ns,
        prefill_query_start_loc=qsl_ns,
        spec_state_indices_tensor=torch.stack([slot_r, ring_slot_r], dim=1),
        non_spec_state_indices_tensor=torch.tensor(
            [prefill_slot_r], dtype=torch.int32, device=device
        ),
        prefill_state_indices=torch.tensor(
            [prefill_slot_r], dtype=torch.int32, device=device
        ),
        prefill_has_initial_state=has_init,
        spec_sequence_masks=seq_masks,
        spec_token_indx=sp_idx,
        non_spec_token_indx=ns_idx,
        num_accepted_tokens=acc_prev,
        nums_dict=nums_dict,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=token_chunk_offset_ptr,
    )
    meta_s = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=m_prefill,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=n,
        num_spec_decode_tokens=m_spec,
        num_actual_tokens=m_tot,
        has_initial_state=has_init,
        spec_query_start_loc=qsl_spec,
        non_spec_query_start_loc=qsl_ns,
        prefill_query_start_loc=qsl_ns,
        spec_state_indices_tensor=idx_s,
        non_spec_state_indices_tensor=torch.tensor(
            [prefill_slot_s], dtype=torch.int32, device=device
        ),
        prefill_state_indices=torch.tensor(
            [prefill_slot_s], dtype=torch.int32, device=device
        ),
        prefill_has_initial_state=has_init,
        spec_sequence_masks=seq_masks,
        spec_token_indx=sp_idx,
        non_spec_token_indx=ns_idx,
        num_accepted_tokens=acc_prev,
        nums_dict=nums_dict,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=token_chunk_offset_ptr,
    )
    out_r = torch.empty(1, m_tot, h, D, dtype=torch.bfloat16, device=device)
    out_s = torch.empty(1, m_tot, h, D, dtype=torch.bfloat16, device=device)
    with set_forward_context({layer_r.prefix: meta_r}, vllm_config=VllmConfig()):
        layer_r._forward(qkv.clone(), g1, beta, out_r, g2)
    with set_forward_context({layer_s.prefix: meta_s}, vllm_config=VllmConfig()):
        layer_s._forward(qkv.clone(), g1, beta, out_s, g2)
    torch.testing.assert_close(out_r, out_s, atol=2e-2, rtol=1.6e-2)
    torch.testing.assert_close(
        conv_r[slot_r.long()], conv_s[idx_s[:, 0].long()], atol=0, rtol=0
    )
    torch.testing.assert_close(
        state_r[prefill_slot_r], state_s[prefill_slot_s], atol=1e-4, rtol=1e-4
    )


def test_verify_builder_full_cudagraph_staging_and_update_block_table():
    """Full CUDA-graph staging and update_block_table must narrow wider block
    tables (e.g. 3 columns when a prefill checkpoint block is allocated) to the
    2-column `[state_slot, ring_slot]` ReplaySSM buffer without shape errors."""
    block_size, num_spec, device = 16, 5, torch.device("cpu")
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", block_size=block_size
    )
    vllm_config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=num_spec
    )
    vllm_config.cache_config.use_replayssm = True
    vllm_config.cache_config.enable_prefix_caching = False
    builder = kda_replayssm.KDAReplaySSMVerifyBackend.get_builder_cls()(
        kv_cache_spec=MambaSpec(
            block_size=block_size, shapes=((16, 64),), dtypes=(torch.float16,)
        ),
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=device,
    )
    builder.use_full_cuda_graph = True

    seq_lens = [20, 47]
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=[num_spec + 1] * len(seq_lens)),
        block_size,
        device,
    )
    # 3 columns (state, ring, extra checkpoint column) > 2-column staging buffer
    table = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    common.block_table_tensor = table
    meta = builder.build(
        0,
        common,
        num_accepted_tokens=torch.ones(len(seq_lens), dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.full((len(seq_lens),), num_spec),
    )
    torch.testing.assert_close(meta.spec_state_indices_tensor, table[:, :2])

    table2 = torch.tensor([[11, 12, 13], [14, 15, 16]], dtype=torch.int32)
    updated = builder.update_block_table(meta, table2, common.slot_mapping)
    torch.testing.assert_close(updated.spec_state_indices_tensor, table2[:, :2])


def test_glm5next_model_state_prepare_attn_sets_replayssm_trackers(monkeypatch):
    """Glm5NextModelState.prepare_attn must populate _replayssm_query_start_loc
    and _is_prefilling_gpu from GDNAttentionMetadata (pure spec, pure prefill,
    and mixed batches) so _publish_replayssm_trackers succeeds."""
    from vllm.models.glm5next.nvidia.model_state import Glm5NextModelState
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    state = object.__new__(Glm5NextModelState)
    state._use_replayssm_trackers = True
    state._replayssm_query_start_loc = None
    state._is_prefilling_gpu = torch.zeros(8, dtype=torch.bool)

    qsl = torch.tensor([0, 6, 12, 20], dtype=torch.int32)
    batch = SimpleNamespace(num_reqs=3, query_start_loc=qsl)

    for masks, expected_prefill in [
        (torch.tensor([True, True, False]), [False, False, True]),
        (None, [True, True, True]),
        (torch.tensor([True, True, True]), [False, False, False]),
    ]:
        meta = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=0,
            spec_sequence_masks_cpu=masks,
        )
        monkeypatch.setattr(
            MambaHybridModelState,
            "prepare_attn",
            lambda self, *a, _m=meta, **kw: {"layers.0.linear_attn": _m},
        )
        state.prepare_attn(batch)
        assert state._replayssm_query_start_loc is qsl
        assert state._is_prefilling_gpu[:3].tolist() == expected_prefill
