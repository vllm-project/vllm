# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from tests.compile.backend import TestBackend
from vllm.compilation.passes.utility.noop_elimination import NoOpEliminationPass
from vllm.compilation.passes.utility.post_cleanup import PostCleanupPass
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    PassConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.kernels.linear.scaled_mm import deep_gemm  # noqa: F401
from vllm.model_executor.layers import quack_fp8_mlp
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.quack_fp8_mlp import quack_fp8_mlp_available
from vllm.model_executor.layers.quantization.utils import fp8_utils
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

requires_quack_fp8 = pytest.mark.skipif(
    not (quack_fp8_mlp_available() and is_deep_gemm_e8m0_used()),
    reason="needs SM100/SM103, quack-kernels, flashinfer and DeepGEMM UE8M0",
)

HIDDEN, INTER = 1024, 3072


def _block_fp8(w: torch.Tensor, use_e8m0: bool):
    n, k = w.shape
    blocks = w.float().reshape(n // 128, 128, k // 128, 128)
    scale = (blocks.abs().amax(dim=(1, 3)) / 448.0).contiguous()
    wq = (blocks / scale[:, None, :, None]).reshape(n, k).to(torch.float8_e4m3fn)
    if not use_e8m0:
        # FP32 block scales as stored in the checkpoint (not powers of two).
        return wq, scale
    return fp8_utils.deepgemm_post_process_fp8_weight_block(
        wq=wq, ws=scale, quant_block_shape=(128, 128), use_e8m0=True
    )


class _Owner:
    """Stands in for the linear layer that owns a weight."""

    def __init__(self, prefix: str, inter: int):
        self.prefix = prefix
        self.output_partition_sizes = [inter, inter]


class Fp8Mlp(torch.nn.Module):
    """quant -> DeepGEMM gate_up -> SiLU-and-mul -> quant -> DeepGEMM down_proj,
    as Fp8BlockScaledMMLinearKernel emits it."""

    def __init__(self, use_e8m0: bool = True, extra_use: bool = False):
        super().__init__()
        self.use_e8m0 = use_e8m0
        self.extra_use = extra_use
        torch.manual_seed(0)
        wg = torch.randn(2 * INTER, HIDDEN, device="cuda") * 0.02
        wd = torch.randn(HIDDEN, INTER, device="cuda") * 0.02
        self.owners = []
        for name, w in (("gate_up", wg), ("down", wd)):
            wq, ws = _block_fp8(w, use_e8m0)
            self.register_buffer(f"w_{name}", wq)
            self.register_buffer(f"ws_{name}", ws)
            if use_e8m0:
                # What the post-load hook does for a real gate_up_proj /
                # down_proj layer; without it the op keeps the DeepGEMM path.
                owner = _Owner(f"mlp.{name}_proj", INTER)
                quack_fp8_mlp.prepare_fp8_mlp_weight(owner, wq, ws)
                self.owners.append(owner)
        self.act = SiluAndMul()

    def linear(self, x, w, ws):
        if self.use_e8m0:
            q, s = fp8_utils.per_token_group_quant_fp8_packed_for_deepgemm(
                x, 128, use_ue8m0=True
            )
        else:
            q, s = fp8_utils.per_token_group_quant_fp8(
                x, 128, column_major_scales=True, use_ue8m0=False
            )
        out = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
        torch.ops.vllm.fp8_gemm_nt_op(q, s, w, ws, out, self.use_e8m0)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.linear(x, self.w_gate_up, self.ws_gate_up)
        out = self.linear(self.act(gate_up), self.w_down, self.ws_down)
        if self.extra_use:
            # A second consumer of the gate_up output: the MLP is not private
            # to the pattern and must be left alone.
            out = out + gate_up[:, :HIDDEN]
        return out


def _run(num_tokens, custom_silu, min_tokens=128, **model_kwargs):
    from vllm.compilation.passes.fusion.quack_fp8_mlp_fusion import (
        QuackFp8MlpFusionPass,
    )

    custom_ops = ["none"] + (["+silu_and_mul"] if custom_silu else [])
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=custom_ops,
            backend="eager",
            pass_config=PassConfig(
                fuse_gemm_swiglu_quack=True,
                eliminate_noops=True,
                quack_fp8_mlp_min_tokens=min_tokens,
            ),
        ),
    )
    with set_current_vllm_config(config):
        fusion = QuackFp8MlpFusionPass(config)
        backend = TestBackend(
            NoOpEliminationPass(config), fusion, PostCleanupPass(config)
        )
        model = Fp8Mlp(**model_kwargs)
        x = torch.randn(num_tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(x, 0)
        ref = model(x)
        out = torch.compile(model, backend=backend)(x)
    return fusion, backend, out, ref


def _assert_not_rewritten(backend):
    graph = backend.graph_post_pass
    gemm = torch.ops.vllm.fp8_gemm_nt_op.default
    fused = torch.ops.vllm.quack_fp8_mlp.default
    assert len(graph.find_nodes(op="call_function", target=fused)) == 0
    assert sum(gemm in n.args for n in graph.nodes) == 2


@requires_quack_fp8
@pytest.mark.parametrize("num_tokens", [16, 127, 128, 300, 777])
@pytest.mark.parametrize("custom_silu", [True, False])
def test_fp8_mlp_fusion(num_tokens, custom_silu):
    fusion, backend, out, ref = _run(num_tokens, custom_silu)
    assert fusion.matched_count == 1
    backend.check_after_ops([torch.ops.vllm.quack_fp8_mlp.default])
    backend.check_before_ops(
        [
            torch.ops.vllm.fp8_gemm_nt_op.default,
            torch.ops._C.per_token_group_fp8_quant_packed.default,
        ],
        fully_replaced=True,
    )
    if num_tokens < 128 and custom_silu:
        # Below the threshold the op runs the original kernels, including the
        # silu_and_mul custom op the pattern matched.
        assert torch.equal(out, ref)
    elif num_tokens < 128:
        # Native form: the op matches what Inductor compiles (one rounding,
        # tested bit for bit in tests/kernels/test_quack_fp8_mlp.py); `ref`
        # is eager, which rounds SiLU to BF16 first.
        rel = (out.float() - ref.float()).norm() / ref.float().norm()
        assert rel < 0.05
    else:
        # MXFP8 activations (1x32 scales) and one rounding after SiLU-and-mul.
        rel = (out.float() - ref.float()).norm() / ref.float().norm()
        assert rel < 0.05


@requires_quack_fp8
def test_no_rewrite_without_ue8m0(monkeypatch):
    """With DeepGEMM UE8M0 off the weight scales are not powers of two and
    cannot be expanded exactly; the graph must be left alone."""

    # DeepGEMM on SM100 only runs with UE8M0 scales, so the FP32-scale graph is
    # compiled but its GEMMs are stubbed out.
    def gemm_stub(a, b, out, **kwargs):
        out.zero_()

    monkeypatch.setattr(deep_gemm, "fp8_gemm_nt", gemm_stub)
    fusion, backend, out, ref = _run(300, custom_silu=False, use_e8m0=False)
    assert fusion.matched_count == 0
    _assert_not_rewritten(backend)


@requires_quack_fp8
def test_pass_not_added_without_ue8m0(monkeypatch):
    import vllm.utils.deep_gemm as dg
    from vllm.compilation.passes.fusion.quack_fp8_mlp_fusion import (
        QuackFp8MlpFusionPass,
    )
    from vllm.compilation.passes.pass_manager import PostGradPassManager

    def has_pass(e8m0: bool) -> bool:
        monkeypatch.setattr(dg, "is_deep_gemm_e8m0_used", lambda: e8m0)
        config = VllmConfig(
            compilation_config=CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE,
                pass_config=PassConfig(fuse_gemm_swiglu_quack=True),
            ),
        )
        with set_current_vllm_config(config):
            manager = PostGradPassManager()
            manager.configure(config)
        return any(isinstance(p, QuackFp8MlpFusionPass) for p in manager.passes)

    assert has_pass(True)
    assert not has_pass(False)


@requires_quack_fp8
@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_pass_manager_gating(monkeypatch, flag, batch_invariant):
    """The pass needs the flag and is off in batch-invariant mode (the MXFP8
    path and the DeepGEMM path round differently, so a token's output would
    depend on its step's batch size)."""
    from vllm import envs
    from vllm.compilation.passes.fusion.quack_fp8_mlp_fusion import (
        QuackFp8MlpFusionPass,
    )
    from vllm.compilation.passes.pass_manager import PostGradPassManager

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(fuse_gemm_swiglu_quack=flag),
        ),
    )
    manager = PostGradPassManager()
    with set_current_vllm_config(config):
        manager.configure(config)
    has_pass = any(isinstance(p, QuackFp8MlpFusionPass) for p in manager.passes)
    assert has_pass == (flag and not batch_invariant)


def test_op_is_registered_without_the_pass():
    """A graph loaded from the compile cache calls the op without the pass
    ever being constructed; importing the linear layers must register it."""
    import subprocess
    import sys

    code = (
        "import torch, vllm.model_executor.layers.linear; "
        "assert hasattr(torch.ops.vllm, 'quack_fp8_mlp')"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@requires_quack_fp8
def test_no_rewrite_when_gate_up_output_is_used_elsewhere():
    fusion, backend, out, ref = _run(300, custom_silu=False, extra_use=True)
    assert fusion.matched_count == 0
    _assert_not_rewritten(backend)


def test_off_outside_sm100_family(monkeypatch):
    """The BF16 fusion may support other architectures; this one must not
    follow it there."""
    from vllm.model_executor.layers import quack_swiglu

    monkeypatch.setattr(quack_swiglu, "quack_swiglu_available", lambda: True)
    monkeypatch.setattr(
        quack_fp8_mlp.current_platform,
        "is_device_capability_family",
        lambda family: False,
    )
    assert not quack_fp8_mlp.quack_fp8_mlp_available.__wrapped__()


def test_no_extra_compile_range():
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(
                fuse_gemm_swiglu_quack=True, quack_swiglu_min_tokens=16
            ),
        ),
    )
    endpoints = config.compilation_config.compile_ranges_endpoints or []
    assert config.compilation_config.pass_config.quack_fp8_mlp_min_tokens - 1 not in (
        endpoints
    )
