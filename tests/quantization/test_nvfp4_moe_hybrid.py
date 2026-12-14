# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 routed experts on SM12x: FlashInfer CUTLASS W4A4 for prefill rows,
B12X W4A16 for decode rows, on one weight set. CPU tests cover selection, the
row routing of a step, the scale check and the MoE forward entry; GPU tests
compare a mixed step with separate A16 and A4 calls bitwise, under CUDA graph
replay and torch.compile, and check W4A16 against an FP32 reference with
non-unit folded scales (the scale bug gives a relative L2 of about 1)."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.forward_context as forward_context
import vllm.model_executor.layers.fused_moe.nvfp4_hybrid as hybrid
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend

H = 32


def _context(monkeypatch, mode, metadata):
    context = SimpleNamespace(
        cudagraph_runtime_mode=mode, attn_metadata=metadata, no_compile_layers={}
    )
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)
    return context


def _split(decode, prefills=1):
    return {
        "mamba": SimpleNamespace(
            num_decodes=decode, num_decode_tokens=decode, num_prefills=prefills
        )
    }


class _Recorder:
    """Stub kernels: A16 rows get 1, A4 rows get 2; calls are recorded."""

    def __init__(self, moe):
        self.calls = []
        moe.a16 = self.a16
        moe.a4 = self.a4

    def a16(self, x, topk_weights, topk_ids, out):
        assert x.dtype == torch.bfloat16 and out.shape == x.shape
        self.calls.append(("a16", x.shape[0]))
        return out.fill_(1.0)

    def a4(self, x, topk_weights, topk_ids):
        self.calls.append(("a4", x.shape[0]))
        return torch.full_like(x, 2.0)


def _moe(capacity=8, query=1, single_request=False):
    moe = object.__new__(hybrid.NvFp4HybridMoE)
    moe.decode_capacity, moe.decode_query = capacity, query
    moe.single_request = single_request
    moe.decode_bound = None  # outside an engine: host rule only
    return moe


def _step(moe, rows):
    x = torch.zeros(rows, H, dtype=torch.bfloat16)
    out = moe.run(x, torch.ones(rows, 2), torch.zeros(rows, 2, dtype=torch.int32))
    return [{1.0: "a16", 2.0: "a4"}[v] for v in out[:, 0].tolist()]


def test_mixed_step_runs_decode_rows_a16_and_prefill_rows_a4(monkeypatch):
    moe = _moe()
    rec = _Recorder(moe)
    _context(monkeypatch, CUDAGraphMode.NONE, _split(3))
    assert _step(moe, 7) == ["a16"] * 3 + ["a4"] * 4
    assert rec.calls == [("a16", 3), ("a4", 4)]


def test_routed_hybrid_splits_rows_on_the_gpu_count(monkeypatch):
    """With the GPU decode count (Model Runner V2 steps with prefill rows), a
    call of more rows than the decode bound runs A4 on all rows and A16 on the
    first `bound` rows (pieces of the decode capacity); rows below the count
    keep A16. Smaller calls run all rows A16. The host split is not read."""
    count = torch.tensor([3], dtype=torch.int32)
    context = SimpleNamespace(num_decode_tokens=count)
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)
    moe = _moe(capacity=2)
    moe.decode_bound = 4
    monkeypatch.setattr(
        moe, "decode_rows", lambda rows: pytest.fail("host split read"), raising=False
    )
    rec = _Recorder(moe)
    assert _step(moe, 10) == ["a16"] * 3 + ["a4"] * 7
    assert rec.calls == [("a4", 10), ("a16", 2), ("a16", 2)]
    rec.calls.clear()
    assert _step(moe, 4) == ["a16"] * 4
    assert rec.calls == [("a16", 2), ("a16", 2)]
    # No GPU count (decode-only and dummy steps, Model Runner V1): host rule.
    context.num_decode_tokens = None
    monkeypatch.setattr(moe, "decode_rows", lambda rows: 1, raising=False)
    rec.calls.clear()
    assert _step(moe, 10) == ["a16"] + ["a4"] * 9


def test_pure_prefill_full_graph_and_unknown_split(monkeypatch):
    moe = _moe()
    rec = _Recorder(moe)
    # Pure prefill chunk: one A4 call.
    _context(monkeypatch, CUDAGraphMode.NONE, _split(0))
    assert _step(moe, 6) == ["a4"] * 6
    # FULL graph (uniform decode): all rows A16.
    _context(monkeypatch, CUDAGraphMode.FULL, None)
    assert _step(moe, 4) == ["a16"] * 4
    # A step with prefill tokens and no backend split: all rows A16, in
    # pieces of at most the decode capacity.
    rec.calls.clear()
    _context(monkeypatch, CUDAGraphMode.NONE, {"a": SimpleNamespace(max_query_len=9)})
    assert _step(moe, 20) == ["a16"] * 20
    assert rec.calls == [("a16", 8), ("a16", 8), ("a16", 4)]
    # The same step with one scheduled request is pure prefill.
    moe.single_request = True
    assert _step(moe, 20) == ["a4"] * 20


def test_speculative_steps_run_a4_only_for_proven_pure_prefill(monkeypatch):
    from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata

    moe = _moe(capacity=16, query=4)
    _Recorder(moe)
    # A split that does not prove the verification queries: all rows A16.
    _context(monkeypatch, CUDAGraphMode.NONE, _split(1))
    assert _step(moe, 9) == ["a16"] * 9
    # Mamba2 with acceptance counts counts every verification query as
    # decode: zero proves a pure prefill chunk. Without them (a standalone
    # drafter) it proves nothing.
    metadata = object.__new__(Mamba2AttentionMetadata)
    for name, value in (
        ("num_decodes", 0),
        ("num_decode_tokens", 0),
        ("num_prefills", 1),
        ("max_query_len", 9),
        ("num_accepted_tokens", None),
    ):
        object.__setattr__(metadata, name, value)
    _context(monkeypatch, CUDAGraphMode.NONE, {"m": metadata})
    assert _step(moe, 9) == ["a16"] * 9
    object.__setattr__(metadata, "num_accepted_tokens", torch.ones(1))
    _context(monkeypatch, CUDAGraphMode.NONE, {"m": metadata})
    assert _step(moe, 9) == ["a4"] * 9


def test_piecewise_capture_of_the_hybrid_is_refused(monkeypatch):
    moe = _moe()
    _Recorder(moe)
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(2))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    x = torch.zeros(4, H, dtype=torch.bfloat16)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    with pytest.raises(RuntimeError, match="piecewise"):
        moe.run(x, torch.ones(4, 2), torch.zeros(4, 2, dtype=torch.int32))


def test_breakable_capture_runs_the_call_as_an_eager_break(monkeypatch):
    moe = _moe()
    calls = []
    monkeypatch.setattr(hybrid, "_breakable_capturing", lambda: True)
    monkeypatch.setattr(
        hybrid,
        "_nvfp4_hybrid_moe_into",
        lambda out, x, w, ids, m: calls.append((out.shape, m)),
    )
    x = torch.zeros(3, H, dtype=torch.bfloat16)
    out = moe(x, torch.ones(3, 2), torch.zeros(3, 2, dtype=torch.int32))
    assert calls == [(out.shape, moe)]


def test_scale_check_compares_a16_with_a4():
    moe = object.__new__(hybrid.NvFp4HybridMoE)
    moe.topk = 2
    moe.ones = torch.ones(4)
    moe.layer = SimpleNamespace(
        w2_weight=torch.zeros(4, H, 8, dtype=torch.uint8),
        w13_input_scale=torch.full((4,), 0.01),
    )
    moe.a4 = lambda x, w, ids: x * 3
    # A16 reads the weight-only scale: close to A4.
    moe.a16 = lambda x, w, ids, out: out.copy_(x * 3.1)
    assert (rel := moe.check_scales("layer")) is not None and rel < 0.05
    # A16 reads the scale with the input scale folded in: far smaller than A4.
    moe.a16 = lambda x, w, ids, out: out.copy_(x * 3 * 0.01)
    with pytest.raises(RuntimeError, match="scale check failed for layer"):
        moe.check_scales("layer")
    # W4A4 clips large FC2 inputs: the check retries with smaller rows.
    amax = 6 * 448 * 0.01
    moe.a4 = lambda x, w, ids: x.clamp(-amax / 8, amax / 8) * 3
    moe.a16 = lambda x, w, ids, out: out.copy_(x * 3)
    assert (rel := moe.check_scales("layer")) is not None and rel < 1e-6
    # W4A4 clips at every probe while W4A16 is not smaller: inconclusive, the
    # layer keeps W4A4 (a correct checkpoint must still load).
    moe.a4 = lambda x, w, ids: x.clamp(-amax / 1000, amax / 1000) * 3
    assert moe.check_scales("layer") is None


def test_layers_share_one_scratch_buffer(monkeypatch):
    monkeypatch.setattr(hybrid, "_SCRATCH", {})
    monkeypatch.setattr(hybrid, "_RETIRED_SCRATCH", [])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    spec = SimpleNamespace(shape=(64,), dtype=torch.uint8)
    big = SimpleNamespace(shape=(128,), dtype=torch.uint8)
    layers = []
    for _ in range(3):
        moe = object.__new__(hybrid.NvFp4HybridMoE)
        moe.ones = torch.ones(1)
        layers.append(moe)
    views = [moe._scratch(8, spec) for moe in layers]
    assert len({v.untyped_storage().data_ptr() for v in views}) == 1
    # Growth before any capture frees the smaller buffer.
    grown = layers[0]._scratch(16, big)
    assert grown.numel() == 128 and hybrid._RETIRED_SCRATCH == []
    assert layers[2]._scratch(1, spec).untyped_storage().data_ptr() == (
        grown.untyped_storage().data_ptr()
    )
    assert hybrid.scratch_report() == (128, [])
    # A buffer that a capture used stays alive when a larger one replaces it.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    layers[1]._scratch(8, spec)
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        layers[1]._scratch(8, SimpleNamespace(shape=(256,), dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    layers[1]._scratch(8, SimpleNamespace(shape=(256,), dtype=torch.uint8))
    assert hybrid.scratch_report() == (256, [128])


def test_a_layer_that_kept_w4a4_stays_on_w4a4_on_reload(monkeypatch):
    from vllm.model_executor.layers.quantization import modelopt

    method = object.__new__(modelopt.ModelOptNvFp4FusedMoE)
    method.moe_kernel = SimpleNamespace(can_overlap_shared_experts=False)
    method.nvfp4_hybrid, method.nvfp4_hybrid_loaded = None, True
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: None)

    def no_hybrid(*args, **kwargs):
        raise AssertionError("a W4A4 layer must not get a hybrid on reload")

    monkeypatch.setattr(hybrid, "NvFp4HybridMoE", no_hybrid)
    method._build_nvfp4_hybrid(torch.nn.Module(), torch.ones(2), torch.ones(2))
    assert method.nvfp4_hybrid is None


class _ReloadModel(torch.nn.Module):
    """An earlier dense layer, then a routed-experts layer whose quant method
    runs the hybrid. load_weights writes in checkpoint order."""

    def __init__(self, method):
        super().__init__()
        self.embed = torch.nn.Module()
        self.embed.weight = torch.nn.Parameter(torch.zeros(4, 4), requires_grad=False)
        self.experts = torch.nn.Module()
        self.experts.quant_method = method
        self.experts.w13_weight = torch.nn.Parameter(
            torch.zeros(2, 4), requires_grad=False
        )

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            params[name].data.copy_(tensor)
            loaded.add(name)
        return loaded


@pytest.mark.parametrize("checkpoint_format", [True, False])
def test_weight_reload_of_a_hybrid_layer_is_refused_before_any_write(
    checkpoint_format,
):
    """Weight reloading (checkpoint or kernel format) is not supported with
    the hybrid: the reload entry refuses it before it writes any parameter,
    including those of earlier layers, and the error names the opt-out."""
    from vllm.config import LoadConfig
    from vllm.model_executor.layers.quantization import modelopt
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    method = object.__new__(modelopt.ModelOptNvFp4FusedMoE)
    method.nvfp4_hybrid = object()
    from vllm.model_executor.kernels.linear.nvfp4.hybrid import HybridNoReload

    model = _ReloadModel(method)
    model.experts._hybrid_no_reload = HybridNoReload()
    config = SimpleNamespace(
        model_config=SimpleNamespace(quantization="modelopt"),
        load_config=LoadConfig(),
        device_config=SimpleNamespace(device="cpu"),
        lora_config=None,
    )
    weights = [
        ("embed.weight", torch.ones(4, 4)),  # written first without the check
        ("experts.w13_weight", torch.ones(2, 4)),
    ]
    with pytest.raises(RuntimeError, match="VLLM_STRICT_QUANT_SCHEME=1"):
        reload_weights(config, model, iter(weights), None, checkpoint_format)
    assert torch.equal(model.embed.weight, torch.zeros(4, 4))
    assert torch.equal(model.experts.w13_weight, torch.zeros(2, 4))
    # Without a hybrid layer the same kernel-format reload writes both.
    if not checkpoint_format:
        method.nvfp4_hybrid = None
        del model.experts._hybrid_no_reload
        reload_weights(config, model, iter(weights), None, checkpoint_format)
        assert torch.equal(model.embed.weight, torch.ones(4, 4))
    # The quant method's own guard stays as a backstop.
    method.nvfp4_hybrid = object()
    with pytest.raises(RuntimeError, match="VLLM_STRICT_QUANT_SCHEME=1"):
        method.process_weights_after_loading(model.experts)


@pytest.mark.parametrize(
    "error,keeps_w4a4",
    [
        (ValueError("no valid W4A16 tile config for M/N/K=16/960/960"), True),
        (ValueError("some other planning error"), False),
    ],
)
def test_expert_shape_without_a_b12x_tile_keeps_w4a4(monkeypatch, error, keeps_w4a4):
    """B12X has no W4A16 tile for some expert shapes (e.g. H = I = 960): the
    layer keeps W4A4 with a warning; other errors still fail the load."""
    from vllm.model_executor.layers.quantization import modelopt

    method = object.__new__(modelopt.ModelOptNvFp4FusedMoE)
    method.moe_kernel = SimpleNamespace(can_overlap_shared_experts=False)
    method.nvfp4_hybrid, method.nvfp4_hybrid_loaded = None, False
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: None)

    def planner(*args, **kwargs):
        raise error

    monkeypatch.setattr(hybrid, "NvFp4HybridMoE", planner)
    if keeps_w4a4:
        method._build_nvfp4_hybrid(torch.nn.Module(), torch.ones(2), torch.ones(2))
        assert method.nvfp4_hybrid is None
    else:
        with pytest.raises(ValueError, match="other"):
            method._build_nvfp4_hybrid(torch.nn.Module(), torch.ones(2), torch.ones(2))


def _method(**overrides):
    parallel = SimpleNamespace(
        use_ep=False,
        ep_size=1,
        use_all2all_kernels=False,
        enable_eplb=False,
        dp_size=1,
        pcp_size=1,
        tp_size=1,
    )
    moe = SimpleNamespace(
        in_dtype=torch.bfloat16,
        has_bias=False,
        activation=MoEActivation.GELU_TANH,
        moe_parallel_config=parallel,
    )
    method = SimpleNamespace(
        nvfp4_backend=NvFp4MoeBackend.FLASHINFER_CUTLASS,
        use_a16=False,
        per_token_activation=False,
        moe=moe,
    )
    for name, value in overrides.items():
        target = parallel if hasattr(parallel, name) else moe
        target = method if hasattr(method, name) else target
        setattr(target, name, value)
    return method


def _config(mode="FULL_AND_PIECEWISE", lora=None):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(name=mode)),
        lora_config=lora,
        offload_config=None,
    )


def _sm12x(monkeypatch, family=120, b12x=True):
    monkeypatch.setattr(
        hybrid,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda f: f == family,
        ),
    )
    module = SimpleNamespace(is_supported=lambda: True) if b12x else None
    monkeypatch.setattr(hybrid, "get_b12x_fused_moe", lambda: module)
    import vllm.model_executor.layers.fused_moe.b12x as b12x

    monkeypatch.setattr(b12x, "_b12x_supports_gelu_tanh", lambda: True)
    monkeypatch.setattr(hybrid.envs, "VLLM_STRICT_QUANT_SCHEME", False)


def test_selection_default_on_sm12x_with_b12x(monkeypatch):
    _sm12x(monkeypatch)

    reason = hybrid.unsupported_reason

    def why(method, config) -> str:
        """The rejection message (the selector must reject)."""
        message = reason(method, config)
        assert message is not None
        return message

    # Gemma 4 GeGLU and Nemotron ReLU2 experts take the hybrid.
    assert reason(_method(), _config()) is None
    assert reason(_method(activation=MoEActivation.RELU2_NO_MUL), _config()) is None
    assert reason(_method(activation=MoEActivation.GELU), _config()) is not None
    # Other backends, W4A16 checkpoints, per-token activations, strict mode.
    assert "backend" in why(
        _method(nvfp4_backend=NvFp4MoeBackend.VLLM_CUTLASS), _config()
    )
    assert reason(_method(use_a16=True), _config()) is not None
    assert reason(_method(per_token_activation=True), _config()) is not None
    monkeypatch.setattr(hybrid.envs, "VLLM_STRICT_QUANT_SCHEME", True)
    assert "STRICT" in why(_method(), _config())
    monkeypatch.setattr(hybrid.envs, "VLLM_STRICT_QUANT_SCHEME", False)
    monkeypatch.setattr(hybrid.envs, "VLLM_BATCH_INVARIANT", True)
    assert reason(_method(), _config()) == "VLLM_BATCH_INVARIANT"
    monkeypatch.setattr(hybrid.envs, "VLLM_BATCH_INVARIANT", False)
    # Expert, data and context parallelism keep today's kernels.
    for name, value in (
        ("use_ep", True),
        ("ep_size", 2),
        ("dp_size", 2),
        ("pcp_size", 2),
        ("enable_eplb", True),
    ):
        assert "parallelism" in why(_method(**{name: value}), _config())
    # cudagraph_mode=FULL captures mixed batches; LoRA replaces moe_forward.
    assert "FULL" in why(_method(), _config(mode="FULL"))
    assert reason(_method(), _config(lora=object())) == "LoRA"
    # One GPU only: tensor parallelism keeps today's kernel.
    assert reason(_method(tp_size=2), _config()) == "tensor parallelism"
    pipeline = _config()
    pipeline.parallel_config.pipeline_parallel_size = 2
    assert reason(_method(), pipeline) == "pipeline parallelism"
    transfer = _config()
    transfer.weight_transfer_config = SimpleNamespace(backend="nccl")
    assert reason(_method(), transfer) == "weight transfer"
    # Sleep mode (level 2 discards the weights; the reload is not supported).
    sleeping = _config()
    sleeping.model_config = SimpleNamespace(enable_sleep_mode=True)
    assert reason(_method(), sleeping) == "sleep mode"
    # A standalone draft model gets its own ModelConfig without the flag; the
    # target's sleep mode still keeps W4A4.
    draft = _config()
    draft.model_config = SimpleNamespace(enable_sleep_mode=False)
    draft.speculative_config = SimpleNamespace(
        target_model_config=SimpleNamespace(enable_sleep_mode=True),
        draft_model_config=draft.model_config,
    )
    assert reason(_method(), draft) == "sleep mode"
    draft.speculative_config.target_model_config.enable_sleep_mode = False
    assert reason(_method(), draft) is None
    # SwiGLU-OAI uninterleaved experts: B12X may plan them gate-first.
    assert "activation" in why(
        _method(activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE), _config()
    )
    assert reason(_method(in_dtype=torch.float16), _config()) is not None


def test_selection_keeps_other_gpus_and_missing_b12x(monkeypatch):
    _sm12x(monkeypatch, family=100)
    assert "12x" in str(hybrid.unsupported_reason(_method(), _config()))
    _sm12x(monkeypatch, b12x=False)
    assert "B12X" in str(hybrid.unsupported_reason(_method(), _config()))


def test_method_entry_and_splitting_op(monkeypatch):
    """A hybrid layer enters through vllm::prq_moe_forward_out, which joins the
    splitting ops; other layers keep the default MoE forward op."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner
    from vllm.model_executor.layers.quantization import modelopt
    from vllm.model_executor.layers.quantization import modelopt_prq as prq

    method = object.__new__(modelopt.ModelOptNvFp4FusedMoE)
    method.nvfp4_backend = NvFp4MoeBackend.FLASHINFER_CUTLASS
    ops = ["vllm::unified_attention"]
    config = SimpleNamespace(compilation_config=SimpleNamespace(splitting_ops=ops))
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(hybrid, "unsupported_reason", lambda m, c: None)
    layer = SimpleNamespace(apply_router_weight_on_input=False)
    method._select_nvfp4_hybrid(layer)
    assert method.moe_forward_entry(False) is prq._prq_moe_entry
    assert method.moe_forward_entry(True) is prq._prq_moe_shared_entry
    assert ops == ["vllm::unified_attention", "vllm::prq_moe_forward_out"]
    # Router weight on input keeps the CUTLASS kernel and the default op.
    method._select_nvfp4_hybrid(SimpleNamespace(apply_router_weight_on_input=True))
    assert method.moe_forward_entry(False) is None

    monkeypatch.setattr(
        moe_runner, "register_layer_for_moe_forward_op", lambda *a: None
    )
    monkeypatch.setattr(moe_runner, "get_current_vllm_config", lambda: None)
    runner = moe_runner.MoERunner(
        "layer",
        moe_config=SimpleNamespace(),
        router=SimpleNamespace(),
        routed_experts=SimpleNamespace(quant_method=method),
    )
    assert runner._forward_entry is not None
    assert runner._forward_entry is not prq._prq_moe_entry


def test_shared_experts_stream_under_breakable_graphs_keeps_w4a4(monkeypatch):
    """A layer with shared experts that may run on their own stream keeps W4A4
    under breakable CUDA graphs (an eager break would end a capture segment
    while that stream runs); a layer without shared experts keeps the hybrid."""
    from vllm.model_executor.layers.quantization import modelopt
    from vllm.model_executor.layers.quantization import modelopt_prq as prq

    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            splitting_ops=[], use_breakable_cudagraph=True
        )
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.delenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", raising=False)

    def method():
        m = object.__new__(modelopt.ModelOptNvFp4FusedMoE)
        m.nvfp4_hybrid_reason = None
        return m

    plain = method()
    assert plain.moe_forward_entry(False) is prq._prq_moe_entry
    shared = method()
    assert shared.moe_forward_entry(True) is None
    assert "shared-experts stream" in shared.nvfp4_hybrid_reason
    monkeypatch.setenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "1")
    assert method().moe_forward_entry(True) is prq._prq_moe_shared_entry


def test_graph_rows_cover_capture_sizes_and_speculative_rounding():
    def config(sizes, k=0, seqs=4):
        spec = (
            None
            if not k
            else SimpleNamespace(
                num_speculative_tokens=k, max_num_new_slots_for_drafting=0
            )
        )
        return SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            compilation_config=SimpleNamespace(
                cudagraph_mode=SimpleNamespace(name="FULL_AND_PIECEWISE"),
                cudagraph_capture_sizes=sizes,
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=seqs),
            speculative_config=spec,
        )

    from vllm.model_executor.layers.quantization.utils.phase_split import (
        decode_capacity,
    )

    plain = config([1, 2, 4, 8, 16, 32])
    capacity = decode_capacity(plain)
    assert capacity == 4
    assert hybrid.graph_rows(plain, capacity) == (1, 2, 4)
    # Piecewise graphs never hold the hybrid call: no warmup rows.
    plain.compilation_config.cudagraph_mode = SimpleNamespace(name="PIECEWISE")
    assert hybrid.graph_rows(plain, capacity) == ()
    plain.compilation_config.cudagraph_mode = SimpleNamespace(name="FULL_AND_PIECEWISE")
    spec = config([1, 2, 4, 8, 16, 32], k=3)
    capacity = decode_capacity(spec)
    assert capacity == 16
    rows = hybrid.graph_rows(spec, capacity)
    # Rounded up to whole requests of 1 + K = 4 tokens.
    assert {1, 4, 8, 16} <= set(rows) and max(rows) == 16


# --------------------------------------------------------------------------
# GPU (SM12x with B12X and FlashInfer CUTLASS)
# --------------------------------------------------------------------------


def _sm12x_b12x() -> bool:
    if not torch.cuda.is_available():
        return False
    from vllm.platforms import current_platform
    from vllm.utils.b12x import get_b12x_fused_moe

    fm = get_b12x_fused_moe()
    return (
        current_platform.is_device_capability_family(120)
        and fm is not None
        and fm.is_supported()
    )


_GPU_SKIP = pytest.mark.skipif(not _sm12x_b12x(), reason="requires SM12x + B12X")
_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_LUT = _LUT + [-v for v in _LUT]
# Gemma 4 26B-A4B (GeGLU, I 704) and Nemotron Super (ReLU2, latent 1024).
SHAPES: dict[str, dict[str, Any]] = {
    "small_silu": dict(e=8, h=512, i=256, topk=2, act=MoEActivation.SILU),
    "w960": dict(e=8, h=960, i=960, topk=2, act=MoEActivation.SILU),
    "small_gelu": dict(e=8, h=512, i=256, topk=2, act=MoEActivation.GELU_TANH),
    "gemma4": dict(e=128, h=2816, i=704, topk=8, act=MoEActivation.GELU_TANH),
    "super": dict(e=64, h=1024, i=2688, topk=8, act=MoEActivation.RELU2_NO_MUL),
}


def _skip_unsupported(shape):
    """flashinfer-python 0.7.4 B12X does not plan GELU-tanh experts."""
    import vllm.model_executor.layers.fused_moe.b12x as b12x

    if SHAPES[shape]["act"] == MoEActivation.GELU_TANH and (
        not b12x._b12x_supports_gelu_tanh()
    ):
        pytest.skip("the installed B12X does not plan gelu_tanh experts")


def _random_source(shape, seed=0):
    s = SHAPES[shape]
    e, h, i, act = s["e"], s["h"], s["i"], s["act"]
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    rows13 = 2 * i if act.is_gated else i
    return dict(
        w13=torch.randint(0, 256, (e, rows13, h // 2), generator=g, device=dev).to(
            torch.uint8
        ),
        w13s=(
            torch.rand((e, rows13, h // 16), generator=g, device=dev) * 1.5 + 0.25
        ).to(torch.float8_e4m3fn),
        w2=torch.randint(0, 256, (e, h, i // 2), generator=g, device=dev).to(
            torch.uint8
        ),
        w2s=(torch.rand((e, h, i // 16), generator=g, device=dev) * 1.5 + 0.25).to(
            torch.float8_e4m3fn
        ),
        w13_gs=torch.rand(e, generator=g, device=dev) * 0.004 + 0.001,
        w2_gs=torch.rand(e, generator=g, device=dev) * 0.004 + 0.001,
        a13=torch.rand(e, generator=g, device=dev) * 0.02 + 0.005,
        a2=torch.rand(e, generator=g, device=dev) * 0.02 + 0.005,
    )


def _load(layer, src):
    """Checkpoint values into the ModelOpt parameters (weight_scale_2 and
    input_scale per expert and shard)."""
    e = src["w13"].shape[0]
    layer.w13_weight.data.copy_(src["w13"])
    layer.w13_weight_scale.data.copy_(src["w13s"])
    layer.w2_weight.data.copy_(src["w2"])
    layer.w2_weight_scale.data.copy_(src["w2s"])
    layer.w13_weight_scale_2.data.copy_(src["w13_gs"][:, None].expand(e, -1))
    layer.w2_weight_scale_2.data.copy_(src["w2_gs"])
    layer.w13_input_scale.data.copy_(src["a13"][:, None].expand(e, -1))
    layer.w2_input_scale.data.copy_(src["a2"])


def _gpu_method(shape, seed=0, expect_hybrid=True):
    """A real ModelOptNvFp4FusedMoE (FlashInfer CUTLASS) on random NVFP4
    weights with non-unit per-expert weight and input scales, after
    process_weights_after_loading. Returns (method, layer, source tensors)."""
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization import modelopt

    _skip_unsupported(shape)
    s = SHAPES[shape]
    e, h, i, topk, act = s["e"], s["h"], s["i"], s["topk"], s["act"]
    dev = torch.device("cuda")
    src = _random_source(shape, seed)
    moe_config = make_dummy_moe_config(
        num_experts=e,
        experts_per_token=topk,
        hidden_dim=h,
        intermediate_size=i,
        in_dtype=torch.bfloat16,
        activation=act,
    )
    moe_config.moe_backend = "flashinfer_cutlass"
    quant = modelopt.ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
        group_size=16,
    )
    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config):
        method = modelopt.ModelOptNvFp4FusedMoE(quant, moe_config)
        layer = torch.nn.Module()
        layer.moe_config = moe_config
        layer.activation = act
        layer.apply_router_weight_on_input = False
        layer.layer_name = f"test.{shape}"
        layer.global_num_experts = e
        layer.expert_map = None
        layer._expert_routing_tables = lambda: None
        with torch.device(dev):
            method.create_weights(layer, e, h, i, torch.bfloat16, global_num_experts=e)
        assert method.nvfp4_hybrid_reason is None, method.nvfp4_hybrid_reason
        _load(layer, src)
        method.process_weights_after_loading(layer)
    if expect_hybrid:
        assert method.nvfp4_hybrid is not None
    return method, layer, src


def _inputs(n, h, e, topk, seed=1, scale=0.5):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(n, h, generator=g, device="cuda") * scale).bfloat16()
    ids = (
        torch.argsort(torch.rand(n, e, generator=g, device="cuda"), dim=1)[:, :topk]
        .to(torch.int32)
        .contiguous()
    )
    w = torch.softmax(torch.randn(n, topk, generator=g, device="cuda"), -1)
    return x, w.float().contiguous(), ids


def _dequant(packed, sf, gs):
    lut = torch.tensor(_LUT, device=packed.device)
    vals = torch.stack(
        (lut[(packed & 0xF).long()], lut[(packed >> 4).long()]), -1
    ).flatten(-2)
    return vals * sf.float().repeat_interleave(16, -1) * gs


def _reference(src, x, w, ids, act, i):
    """FP32 dequantized experts with BF16 activations (W4A16)."""
    ref = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for ex in ids.unique().tolist():
        rr, slots = (ids == ex).nonzero(as_tuple=True)
        w13 = _dequant(src["w13"][ex], src["w13s"][ex], src["w13_gs"][ex])
        hid = (x[rr].float() @ w13.T).bfloat16().float()
        if act.is_gated:
            # ModelOpt stores [gate (w1), up (w3)].
            gate = hid[:, :i]
            if act == MoEActivation.GELU_TANH:
                gate = torch.nn.functional.gelu(gate, approximate="tanh")
            else:
                gate = torch.nn.functional.silu(gate)
            a = gate * hid[:, i:]
        else:
            a = hid.relu().square()
        w2 = _dequant(src["w2"][ex], src["w2s"][ex], src["w2_gs"][ex])
        ref.index_add_(0, rr, (a.bfloat16().float() @ w2.T) * w[rr, slots, None])
    return ref


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("shape", ["small_silu", "small_gelu", "gemma4", "super"])
def test_a16_matches_fp32_reference_with_folded_scales(
    shape, workspace_init, dist_init
):
    """Non-unit per-expert weight and input scales, folded by FlashInferExperts
    (weight_scale_2 *= input_scale): W4A16 must use the weight-only scale. The
    bound 1e-2 is BF16 level; the folded-scale bug gives about 1."""
    method, layer, src = _gpu_method(shape)
    s = SHAPES[shape]
    moe = method.nvfp4_hybrid
    for n in (1, 8, 16):
        x, w, ids = _inputs(n, s["h"], s["e"], s["topk"], seed=n)
        out = moe.a16(x, w, ids, torch.empty_like(x)).float()
        ref = _reference(src, x, w, ids, s["act"], s["i"])
        rel = ((out - ref).norm() / ref.norm()).item()
        print(f"{shape} N{n} W4A16 rel L2 vs FP32 reference {rel:.5f}")
        assert rel < 1e-2


@_GPU_SKIP
@torch.inference_mode()
def test_load_check_catches_the_folded_scale(workspace_init, dist_init):
    method, layer, _ = _gpu_method("small_silu")
    moe = method.nvfp4_hybrid
    assert moe.check_scales("ok") < hybrid._CHECK_REL_L2
    # The folded scale (weight scale x input scale) read as the weight scale.
    moe.w13_global_scale.copy_(layer.w13_weight_scale_2.reshape(-1))
    moe.w2_global_scale.copy_(layer.w2_weight_scale_2.reshape(-1))
    with pytest.raises(RuntimeError, match="scale check failed"):
        moe.check_scales("folded")


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("shape", ["small_silu", "small_gelu", "gemma4", "super"])
def test_mixed_step_equals_separate_a16_and_a4_calls(
    monkeypatch, shape, workspace_init, dist_init
):
    method, layer, _ = _gpu_method(shape)
    s = SHAPES[shape]
    moe = method.nvfp4_hybrid
    rows, decode = 40, 5
    x, w, ids = _inputs(rows, s["h"], s["e"], s["topk"], scale=0.05)
    _context(monkeypatch, CUDAGraphMode.NONE, _split(decode))
    out = method.apply(layer, x, w, ids, None, None)
    a16 = moe.a16(x[:decode], w[:decode], ids[:decode], torch.empty_like(x[:decode]))
    a4 = method.apply_a4(layer, x[decode:], w[decode:], ids[decode:])
    assert torch.equal(out[:decode], a16)
    assert torch.equal(out[decode:], a4)
    # Pure prefill: the stock CUTLASS call on all rows.
    _context(monkeypatch, CUDAGraphMode.NONE, _split(0))
    assert torch.equal(
        method.apply(layer, x, w, ids, None, None), method.apply_a4(layer, x, w, ids)
    )


@_GPU_SKIP
@torch.inference_mode()
def test_decode_graph_replay_equals_eager(monkeypatch, workspace_init, dist_init):
    method, layer, _ = _gpu_method("small_silu")
    s = SHAPES["small_silu"]
    _context(monkeypatch, CUDAGraphMode.FULL, None)
    x, w, ids = _inputs(4, s["h"], s["e"], s["topk"])
    eager = method.apply(layer, x, w, ids, None, None).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = method.apply(layer, x, w, ids, None, None)
    # Fresh inputs at replay.
    x2, w2, ids2 = _inputs(4, s["h"], s["e"], s["topk"], seed=7)
    eager2 = method.apply(layer, x2, w2, ids2, None, None).clone()
    x.copy_(x2), w.copy_(w2), ids.copy_(ids2)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(captured, eager2)
    assert not torch.equal(eager, eager2)


@_GPU_SKIP
@torch.inference_mode()
def test_moe_runner_under_torch_compile_keeps_the_split(workspace_init, dist_init):
    """A real MoE layer (FusedMoEFactory: router, ModelOpt NVFP4 routed experts,
    MoERunner) enters through vllm::prq_moe_forward_out. Compiled once, the same
    shape then runs with two decode counts: each matches eager, and the two
    outputs differ in the rows that change mode, so no choice is frozen."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
    from vllm.model_executor.layers.quantization import modelopt
    from vllm.model_executor.layers.quantization import modelopt_prq as prq

    s = SHAPES["small_silu"]
    e, h, i, topk = s["e"], s["h"], s["i"], s["topk"]
    config = VllmConfig()
    quant = modelopt.ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True, group_size=16
    )
    with set_current_vllm_config(config):
        with torch.device("cuda"):
            runner = FusedMoEFactory(
                num_experts=e,
                top_k=topk,
                hidden_size=h,
                intermediate_size=i,
                params_dtype=torch.bfloat16,
                quant_config=quant,
                prefix="model.layers.0.mlp.experts",
                activation="silu",
            )
        experts = runner.routed_experts
        method = experts.quant_method
        assert isinstance(method, modelopt.ModelOptNvFp4FusedMoE)
        assert method.nvfp4_hybrid_reason is None, method.nvfp4_hybrid_reason
        assert runner._forward_entry is prq._prq_moe_entry
        _load(experts, _random_source("small_silu"))
        method.process_weights_after_loading(experts)
        assert method.nvfp4_hybrid is not None

        rows = 16
        g = torch.Generator(device="cuda").manual_seed(5)
        x = (torch.randn(rows, h, generator=g, device="cuda") * 0.05).bfloat16()
        logits = torch.randn(rows, e, generator=g, device="cuda").bfloat16()

        def fn(x, logits):
            return runner(x, logits) + 0

        torch.compiler.reset()
        compiled = torch.compile(fn, fullgraph=True, backend="eager")
        outs = {}
        for decode in (5, 11):
            with set_forward_context(_split(decode), config, num_tokens=rows):
                got = compiled(x, logits)
                want = fn(x, logits)
            assert torch.equal(got, want)
            outs[decode] = got
        # Rows 5-10 run A4 with 5 decode rows and A16 with 11.
        assert not torch.equal(outs[5][5:11], outs[11][5:11])


@_GPU_SKIP
@torch.inference_mode()
def test_breakable_graph_replay_keeps_the_split_per_step(
    monkeypatch, workspace_init, dist_init
):
    """One breakable (piecewise) CUDA graph replayed with two decode counts: the
    hybrid call is an eager break, so each replay takes the split of its own
    step and matches eager execution of that step."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    method, layer, _ = _gpu_method("small_silu")
    s = SHAPES["small_silu"]
    rows = 16
    x, w, ids = _inputs(rows, s["h"], s["e"], s["topk"], scale=0.05)
    eager = {}
    for decode in (5, 11):
        _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(decode))
        eager[decode] = method.apply(layer, x, w, ids, None, None).clone()
    assert not torch.equal(eager[5], eager[11])
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(5))
    capture = BreakableCUDAGraphCapture()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    # Capture needs a non-default stream.
    with torch.cuda.stream(stream), capture:
        out = method.apply(layer, x * 1, w, ids, None, None) + 0
    torch.cuda.current_stream().wait_stream(stream)
    assert capture.num_eager_breaks == 1
    for decode in (11, 5):
        _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(decode))
        with torch.cuda.stream(stream):
            capture.replay()
        torch.accelerator.synchronize()
        assert torch.equal(out, eager[decode])


@_GPU_SKIP
@torch.inference_mode()
def test_expert_shape_without_a_tile_keeps_the_stock_w4a4_path(
    monkeypatch, workspace_init, dist_init
):
    """H = I = 960: B12X has no W4A16 tile, so the layer keeps W4A4 at load
    (no error), and a decode step equals the stock CUTLASS call."""
    method, layer, _ = _gpu_method("w960", expect_hybrid=False)
    if method.nvfp4_hybrid is not None:
        pytest.skip("this B12X build has a W4A16 tile for 960-wide experts")
    s = SHAPES["w960"]
    x, w, ids = _inputs(4, s["h"], s["e"], s["topk"], scale=0.05)
    _context(monkeypatch, CUDAGraphMode.FULL, None)  # all rows decode rows
    out = method.apply(layer, x, w, ids, None, None)
    assert torch.equal(out, method.apply_a4(layer, x, w, ids))


@pytest.mark.parametrize("accepted", [True, False])
def test_gpu_row_count_is_requested_only_by_an_accepted_layer(monkeypatch, accepted):
    """A layer that keeps W4A4 (inconclusive scale check, no tile) does not ask
    Model Runner V2 for the GPU decode count; an accepted hybrid does."""
    from vllm.model_executor.layers.quantization import modelopt
    from vllm.model_executor.layers.quantization.utils import phase_split

    method = object.__new__(modelopt.ModelOptNvFp4FusedMoE)
    method.moe_kernel = SimpleNamespace(can_overlap_shared_experts=False)
    method.nvfp4_hybrid, method.nvfp4_hybrid_loaded = None, False
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: None)

    class Candidate:
        scratch_bytes = separate_scratch_bytes = 0

        def __init__(self, *args, **kwargs):
            pass

        def check_scales(self, prefix):
            return 0.1 if accepted else None

        def warmup(self):
            pass

    monkeypatch.setattr(hybrid, "NvFp4HybridMoE", Candidate)
    layer = torch.nn.Module()
    method._build_nvfp4_hybrid(layer, torch.ones(2), torch.ones(2))
    assert (method.nvfp4_hybrid is not None) is accepted
    assert phase_split.model_uses_device_split(layer) is accepted


@pytest.mark.parametrize("value", [0, 1, 3, 4])
def test_select_decode_rows_in_place_equals_the_out_of_place_select(value):
    """select_decode_rows writes into the output prefix in place; the result is
    bitwise the old out-of-place torch.where + copy_ for counts 0, 1, bound - 1
    and bound (bound 4), on a 2-D and a 3-D output."""
    from vllm.model_executor.layers.quantization.utils.phase_split import (
        select_decode_rows,
    )

    bound = 4
    for shape in ((10, 6), (10, 2, 3)):
        g = torch.Generator().manual_seed(value)
        out = torch.randn(shape, generator=g).bfloat16()
        a16 = torch.randn((bound, *shape[1:]), generator=g).bfloat16()
        count = torch.tensor([value], dtype=torch.int32)
        expected = out.clone()
        keep = torch.arange(bound, dtype=torch.int32) < count
        head = expected[:bound]
        head.copy_(torch.where(keep.view(bound, *([1] * (a16.dim() - 1))), a16, head))
        select_decode_rows(out, a16, count)
        assert torch.equal(out, expected)
        assert torch.equal(out[:value], a16[:value])
