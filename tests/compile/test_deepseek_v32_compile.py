# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn as nn

import vllm.envs as envs
import vllm.models.common.ops.fused_allreduce_rms_norm as ar_rms_mod
import vllm.models.deepseek_v32.nvidia.glm52_low_latency_gemm as glm52_mod
from vllm.compilation.wrapper import (
    TorchCompileWithNoGuardsWrapper,
    reset_compile_wrapper,
)
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    ParallelConfig,
    ParallelGroup,
    VllmConfig,
)
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    override_forward_context,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import _encode_layer_name


def test_deepseek_v32_model_supports_torch_compile() -> None:
    """DeepseekV32Model is decorated with @support_torch_compile, gates SP-MoE
    and DCP query replication, and registers its attention/norm-rope splitting
    ops in CompilationConfig."""
    from vllm.models.deepseek_v32.nvidia.model import (
        DeepseekV32Model,
        _enable_deepseek_v32_compile,
    )

    assert issubclass(DeepseekV32Model, TorchCompileWithNoGuardsWrapper)
    assert not getattr(DeepseekV32Model, "_ignore_compile_vllm", False)

    # enable_if allows compilation by default and disables it for SP-MoE and
    # DCP query replication (-tp.q_proj < tp_size).
    cfg_default = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE),
        parallel_config=ParallelConfig(),
    )
    cfg_sp_moe = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            data_parallel_size=2,
            nnodes=2,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
        ),
    )
    cfg_dcp_qrep = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE),
        parallel_config=ParallelConfig(
            tensor_parallel_size=2,
            decode_context_parallel_size=2,
            tensor_parallel_group_sizes={ParallelGroup.Q_PROJ: 1},
        ),
    )
    assert cfg_default.parallel_config.use_sequence_parallel_moe is False
    assert cfg_sp_moe.parallel_config.use_sequence_parallel_moe is True
    assert _enable_deepseek_v32_compile(cfg_default) is True
    assert _enable_deepseek_v32_compile(cfg_sp_moe) is False
    assert _enable_deepseek_v32_compile(cfg_dcp_qrep) is False

    # Subclasses that bypass the decorated __init__ (e.g. Dots3NoteModel) must
    # not raise AttributeError in reset_compile_wrapper.
    class _BypassInitSubclass(DeepseekV32Model):
        def __init__(self) -> None:
            nn.Module.__init__(self)

    reset_compile_wrapper(_BypassInitSubclass())

    # Custom ops used by DeepseekV32Attention, kernels.py, and GLM-5.2 GEMMs.
    assert hasattr(torch.ops.vllm, "deepseek_v32_fused_q")
    assert hasattr(torch.ops.vllm, "deepseek_v32_fused_norm_rope")
    assert hasattr(torch.ops.vllm, "deepseek_v32_sparse_indexer_and_attn")
    assert hasattr(torch.ops.vllm, "glm52_low_latency_gemm")

    # Default VLLM_COMPILE splitting_ops include the DSA attention boundary.
    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            use_inductor_graph_partition=False,
        )
    )
    splitting_ops = vllm_config.compilation_config.splitting_ops
    assert splitting_ops is not None
    assert "vllm::deepseek_v32_sparse_indexer_and_attn" in splitting_ops
    assert "vllm::deepseek_v32_fused_norm_rope" in splitting_ops

    vllm_config_inductor_part = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            use_inductor_graph_partition=True,
        )
    )
    inductor_splitting_ops = vllm_config_inductor_part.compilation_config.splitting_ops
    assert inductor_splitting_ops is not None
    assert "vllm::deepseek_v32_sparse_indexer_and_attn" in inductor_splitting_ops


def test_deepseek_v32_custom_ops_guardless_dynamic_dispatch() -> None:
    """Under skip_all_guards_unsafe + mark_dynamic, compiling during warmup
    (attn_metadata=None) must still dispatch live slot_mapping / attn_metadata
    at runtime across dynamic batch sizes (T=8 -> T=1, T=5)."""
    # Ensure ops are registered.
    import vllm.models.deepseek_v32.attention  # noqa: F401

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layer_name = "model.layers.0.self_attn.attn"
    observed: list[tuple[str, int, bool]] = []

    class _FakeAttnLayer:
        def _run_fused_norm_rope(
            self,
            cache_positions,
            q_c,
            kv_c,
            k_pe,
            index_k,
            rope_cache,
            indexer_rope_cache,
            q_c_out,
            kv_c_out,
            k_pe_out,
            index_k_out,
        ):
            ctx = get_forward_context()
            has_meta = ctx.attn_metadata is not None
            if has_meta:
                assert isinstance(ctx.slot_mapping, dict)
                assert layer_name in ctx.slot_mapping
            observed.append(("norm_rope", q_c.shape[0], has_meta))
            scale = 2.0 if has_meta else 1.0
            q_c_out.copy_(q_c * scale)
            kv_c_out.copy_(kv_c)
            k_pe_out.copy_(k_pe)
            return None

        def _sparse_indexer_and_attn(
            self,
            positions,
            q_c,
            q_nope,
            q_pe,
            index_q_fp8,
            index_k,
            index_weights_out,
            kv_c,
            k_pe,
            ql_nope,
            mqa_q,
            output,
            layer_name_str,
        ):
            ctx = get_forward_context()
            has_meta = ctx.attn_metadata is not None
            observed.append(("attn", positions.shape[0], has_meta))
            if not has_meta:
                output.zero_()
            else:
                output.copy_(q_c[:, : output.shape[-1]] + 3.0)

    layer = _FakeAttnLayer()
    encoded = _encode_layer_name(layer_name)

    def fn(positions, q_c, kv_c, k_pe):
        q_c_out = torch.empty_like(q_c)
        kv_c_out = torch.empty_like(kv_c)
        k_pe_out = torch.empty_like(k_pe)
        rope_cache = torch.zeros((16, 4), dtype=q_c.dtype, device=q_c.device)
        dep = torch.ops.vllm.deepseek_v32_fused_norm_rope(
            positions,
            q_c,
            kv_c,
            k_pe,
            None,
            rope_cache,
            None,
            q_c_out,
            kv_c_out,
            k_pe_out,
            None,
            encoded,
        )
        out = torch.empty((positions.shape[0], 4), dtype=q_c.dtype, device=q_c.device)
        torch.ops.vllm.deepseek_v32_sparse_indexer_and_attn(
            positions,
            q_c_out,
            q_c_out,
            k_pe_out,
            None,
            None,
            None,
            kv_c_out,
            k_pe_out,
            q_c_out,
            k_pe_out,
            out,
            encoded,
            dep,
        )
        return out

    torch._dynamo.reset()
    compiled = torch.compile(
        fn,
        fullgraph=True,
        dynamic=False,
        backend="eager",
        options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
    )

    def _run_step(num_tokens: int, attn_metadata: object | None) -> torch.Tensor:
        pos = torch.arange(num_tokens, dtype=torch.int64, device=device)
        q_c = torch.ones((num_tokens, 8), dtype=torch.float32, device=device)
        kv_c = torch.ones((num_tokens, 8), dtype=torch.float32, device=device)
        k_pe = torch.ones((num_tokens, 4), dtype=torch.float32, device=device)
        if num_tokens == 8:
            for t in (pos, q_c, kv_c, k_pe):
                torch._dynamo.mark_dynamic(t, 0)
        ctx = ForwardContext(
            no_compile_layers={layer_name: layer},
            attn_metadata=attn_metadata,
            slot_mapping={} if attn_metadata is None else {layer_name: pos},
        )
        with override_forward_context(ctx):
            return compiled(pos, q_c, kv_c, k_pe)

    # 1. Warmup compile at T=8 with attn_metadata=None -> output is zero.
    out_warmup = _run_step(8, None)
    assert torch.all(out_warmup == 0.0)

    # 2. Live steps at T=1 and T=5 with non-None metadata -> must execute live
    #    custom op paths (q_c * 2.0 + 3.0 == 5.0), never baked warmup zeros.
    out_t1 = _run_step(1, {"live": True})
    torch.testing.assert_close(out_t1, torch.full((1, 4), 5.0, device=device))

    out_t5 = _run_step(5, {"live": True})
    torch.testing.assert_close(out_t5, torch.full((5, 4), 5.0, device=device))

    assert observed == [
        ("norm_rope", 8, False),
        ("attn", 8, False),
        ("norm_rope", 1, True),
        ("attn", 1, True),
        ("norm_rope", 5, True),
        ("attn", 5, True),
    ]


def test_glm52_low_latency_gemm_compile_gating(monkeypatch) -> None:
    """GLM52LowLatencyLinearMethod routes through glm52_low_latency_gemm under
    compile only when batch-invariance is off and default _gemm_impl is active."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight = torch.randn(16, 8, dtype=torch.float32, device=device)
    layer = nn.Module()
    layer.weight = nn.Parameter(weight, requires_grad=False)

    # Case 1: default _gemm_impl + VLLM_BATCH_INVARIANT=False -> hits custom op
    # across dynamic shapes (T=8 -> T=1, T=5) under skip_all_guards_unsafe.
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    plan_calls: list[int] = []

    def fake_run_plan(_plan, x, w):
        plan_calls.append(x.shape[0])
        return torch.nn.functional.linear(x, w) + 7.0

    monkeypatch.setattr(glm52_mod, "run_glm52_plan", fake_run_plan)

    method = glm52_mod.GLM52LowLatencyLinearMethod(plan={})
    method._gemm_impl = glm52_mod.default_unquantized_gemm

    torch._dynamo.reset()
    compiled = torch.compile(
        lambda x: method.apply(layer, x),
        fullgraph=True,
        dynamic=False,
        backend="eager",
        options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
    )
    x8 = torch.randn(8, 8, device=device)
    torch._dynamo.mark_dynamic(x8, 0)
    torch.testing.assert_close(compiled(x8), torch.nn.functional.linear(x8, weight) + 7)
    x1 = torch.randn(1, 8, device=device)
    torch.testing.assert_close(compiled(x1), torch.nn.functional.linear(x1, weight) + 7)
    x5 = torch.randn(5, 8, device=device)
    torch.testing.assert_close(compiled(x5), torch.nn.functional.linear(x5, weight) + 7)
    assert plan_calls == [8, 1, 5]

    # Case 2: non-default _gemm_impl (e.g. --linear-backend) must NOT bypass to
    # glm52_low_latency_gemm under compile.
    plan_calls.clear()
    custom_gemm_calls: list[int] = []

    def custom_gemm(_layer, x, w, bias=None):
        custom_gemm_calls.append(x.shape[0])
        return torch.nn.functional.linear(x, w, bias) - 3.0

    method_custom = glm52_mod.GLM52LowLatencyLinearMethod(plan={})
    method_custom._gemm_impl = custom_gemm

    torch._dynamo.reset()
    compiled_custom = torch.compile(
        lambda x: method_custom.apply(layer, x), fullgraph=True, backend="eager"
    )
    out_custom = compiled_custom(x1)
    torch.testing.assert_close(out_custom, torch.nn.functional.linear(x1, weight) - 3.0)
    assert plan_calls == []
    assert custom_gemm_calls == [1]

    # Case 3: VLLM_BATCH_INVARIANT=True must NOT route to glm52_low_latency_gemm.
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    super_calls: list[int] = []
    monkeypatch.setattr(
        glm52_mod.UnquantizedLinearMethod,
        "apply",
        lambda self, _layer, x, bias=None: (
            super_calls.append(x.shape[0])
            or torch.nn.functional.linear(x, _layer.weight, bias)
        ),
    )

    torch._dynamo.reset()
    compiled_bi = torch.compile(
        lambda x: method.apply(layer, x), fullgraph=True, backend="eager"
    )
    out_bi = compiled_bi(x1)
    torch.testing.assert_close(out_bi, torch.nn.functional.linear(x1, weight))
    assert plan_calls == []
    assert super_calls == [1]


def test_fused_allreduce_rms_norm_fullgraph_tp(monkeypatch) -> None:
    """Under torch.compile(fullgraph=True) at TP>1, fused_allreduce_rms_norm
    bypasses eager-only FlashInfer/AITER checks and traces standard
    all-reduce + RMSNorm with zero graph breaks."""
    monkeypatch.setattr(ar_rms_mod, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        ar_rms_mod, "tensor_model_parallel_all_reduce", lambda x: x * 2.0
    )

    def _fail_if_called(*_args, **_kwargs):
        raise AssertionError("eager-only FlashInfer check must not run under compile")

    monkeypatch.setattr(ar_rms_mod, "flashinfer_trtllm_fused_allreduce_norm", object())
    monkeypatch.setattr(ar_rms_mod, "_can_use_flashinfer", _fail_if_called)

    class _DummyNorm:
        weight = torch.ones(8)
        variance_epsilon = 1e-6

        def __call__(self, x: torch.Tensor, residual: torch.Tensor | None = None):
            if residual is None:
                return x + 1.0
            new_res = x + residual
            return new_res + 1.0, new_res

    norm = _DummyNorm()

    def fn(x: torch.Tensor, res: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return ar_rms_mod.fused_allreduce_rms_norm(x, res, norm)  # type: ignore[arg-type]

    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True, backend="eager")
    x = torch.ones(4, 8)
    res = torch.full((4, 8), 3.0)
    out, new_res = compiled(x, res)
    torch.testing.assert_close(new_res, x * 2.0 + res)
    torch.testing.assert_close(out, new_res + 1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("has_indexer", [True, False])
@pytest.mark.parametrize("quantize_mqa", [False, True])
def test_deepseek_v32_fused_q_fullgraph_cuda(
    has_indexer: bool, quantize_mqa: bool
) -> None:
    """fused_q traces cleanly under torch.compile(fullgraph=True, backend=inductor)
    across dynamic shapes (T=8 -> T=1) for both bf16 and fp8 aliased paths."""
    if not current_platform.has_device_capability(80):
        pytest.skip("Triton fp8e4nv in _fused_q_kernel requires SM80+")
    if quantize_mqa and not current_platform.has_device_capability(89):
        pytest.skip("FP8 quantize_mqa requires SM89+")

    from vllm.models.deepseek_v32.common.kernels import fused_q

    device = torch.device("cuda")
    num_heads, nope_dim, rope_dim = 4, 512, 64
    idx_heads, idx_dim = 4, 128
    cos_sin = torch.randn(32, rope_dim, dtype=torch.float32, device=device)
    q_scale = torch.ones(1, dtype=torch.float32, device=device)

    def make_inputs(num_tokens: int):
        positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
        q_pe = torch.randn(
            num_tokens, num_heads, rope_dim, dtype=torch.bfloat16, device=device
        )
        ql_nope = torch.randn(
            num_tokens, num_heads, nope_dim, dtype=torch.bfloat16, device=device
        )
        index_q = (
            torch.randn(
                num_tokens, idx_heads, idx_dim, dtype=torch.bfloat16, device=device
            )
            if has_indexer
            else None
        )
        index_weights = (
            torch.randn(num_tokens, idx_heads, dtype=torch.float32, device=device)
            if has_indexer
            else None
        )
        return (
            positions,
            q_pe,
            cos_sin,
            index_q,
            cos_sin if has_indexer else None,
            ql_nope,
            q_scale,
            index_weights,
        )

    def run(pos, qp, cs, iq, ics, qln, qs, iw):
        return fused_q(
            pos,
            qp,
            cs,
            iq,
            ics,
            qln,
            qs,
            iw,
            idx_dim**-0.5,
            idx_heads**-0.5,
            has_indexer=has_indexer,
            index_rope_interleave=True,
            quantize_mqa=quantize_mqa,
        )

    args_t8 = make_inputs(8)
    for t in (args_t8[0], args_t8[1], args_t8[3], args_t8[5], args_t8[7]):
        if t is not None:
            torch._dynamo.mark_dynamic(t, 0)

    torch._dynamo.reset()
    compiled = torch.compile(
        run,
        fullgraph=True,
        dynamic=False,
        backend="inductor",
        options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
    )

    for args in (args_t8, make_inputs(1)):
        eager_out = run(*args)
        compiled_out = compiled(*args)
        torch.testing.assert_close(compiled_out[2].float(), eager_out[2].float())
        if has_indexer:
            torch.testing.assert_close(compiled_out[1], eager_out[1])
            torch.testing.assert_close(compiled_out[0].float(), eager_out[0].float())
