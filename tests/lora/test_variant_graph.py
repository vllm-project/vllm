# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for per-variant LoRA CUDA graphs (`--lora-variants`)."""

import json
import shutil
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.models.utils import check_logprobs_close
from vllm.compilation.counter import compilation_counter
from vllm.config import CUDAGraphMode, LoRAConfig
from vllm.forward_context import set_forward_context
from vllm.lora import variant_graph_capture as vgc
from vllm.lora.layers import LoRAMapping
from vllm.lora.lora_model import LoRAModel
from vllm.lora.model_manager import LoRAModelManager
from vllm.lora.ops.triton_ops.utils import LORA_DUAL_STREAM_MAX_TOKENS
from vllm.lora.punica_wrapper import get_punica_wrapper
from vllm.lora.request import LoRARequest
from vllm.lora.utils import from_layer
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
from vllm.v1.worker.gpu.lora_utils import (
    create_lora_capture_hook,
    set_lora_variant_for_dispatch,
)


@pytest.mark.parametrize(
    "spec,expected",
    [
        (None, {}),
        ("o_proj", {"o_proj": {"o_proj"}}),
        (
            " o_proj ; q_proj,k_proj,v_proj ;;",
            {
                "o_proj": {"o_proj"},
                "k_proj,q_proj,v_proj": {"q_proj", "k_proj", "v_proj"},
            },
        ),
    ],
)
def test_parse_variants(spec, expected):
    assert vgc.parse_variants(LoRAConfig(lora_variants=spec)) == expected


def test_variant_for_modules_picks_smallest_cover():
    variants = vgc.parse_variants(
        LoRAConfig(
            lora_variants="o_proj;q_proj,k_proj,v_proj;q_proj,k_proj,v_proj,o_proj"
        )
    )

    def pick(*sets):
        return vgc.variant_for_modules(variants, sets)

    assert pick(frozenset({"o_proj"})) == "o_proj"
    assert pick(frozenset({"q_proj", "v_proj"})) == "k_proj,q_proj,v_proj"
    # A batch resolves by the union of its adapters' modules.
    assert pick(frozenset({"o_proj"}), frozenset({"q_proj"})) == (
        "k_proj,o_proj,q_proj,v_proj"
    )
    assert pick(frozenset({"down_proj"})) == vgc.ALL_VARIANT
    assert pick(frozenset({"o_proj"}), None) == vgc.ALL_VARIANT
    assert pick() == vgc.ALL_VARIANT


def _manager(model, vllm_config, lora_variants):
    if not current_platform.is_cuda():
        pytest.skip("--lora-variants is CUDA only")
    config = LoRAConfig(
        max_lora_rank=8,
        max_loras=2,
        lora_dtype=torch.float16,
        lora_variants=lora_variants,
    )
    manager = LoRAModelManager(
        model, 1, 1, 1, config, torch.device("cuda"), vllm_config
    )
    vgc.install_variants(manager, config)
    return manager


def _skipped(manager):
    return {
        n for n, m in manager.modules.items() if getattr(m, "variant_skip_cpu", None)
    }


def test_layer_flags_follow_variant(
    default_vllm_config, dist_init, dummy_model_gate_up
):
    """Capturing (or running) a variant skips LoRA on the layers outside it."""
    manager = _manager(dummy_model_gate_up, default_vllm_config, "up_proj;dense2")
    assert manager.modules["dense1"].variant_skip_cpu.device.type == "cpu"
    assert _skipped(manager) == set()
    manager.lora_variants.set_flags("up_proj")
    assert _skipped(manager) == {"dense1", "dense2", "layer1.dense1", "layer1.dense2"}
    manager.lora_variants.set_flags("dense2")
    assert _skipped(manager) == {"dense1", "layer1.dense1", "gate_up_proj"}
    manager.lora_variants.set_flags(vgc.ALL_VARIANT)
    assert _skipped(manager) == set()


def test_capture_hook_sets_variant_flags(
    default_vllm_config, dist_init, dummy_model_gate_up
):
    """Each variant's graphs are captured with that variant's layer flags."""
    manager = _manager(dummy_model_gate_up, default_vllm_config, "up_proj;dense2")
    runner = SimpleNamespace(
        lora_manager=SimpleNamespace(_adapter_manager=manager),
        maybe_select_dummy_loras=lambda *args, **kwargs: nullcontext(),
    )
    hook = create_lora_capture_hook(manager.lora_config, runner)
    hook(1, 2, 2, "dense2")
    assert _skipped(manager) == {"dense1", "layer1.dense1", "gate_up_proj"}
    hook(1, 2, 2, vgc.ALL_VARIANT)
    assert _skipped(manager) == set()


def _cuda_kernels(fn) -> int:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        fn()
        torch.accelerator.synchronize()
    return sum(e.device_type == torch.autograd.DeviceType.CUDA for e in p.events())


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA graphs")
@pytest.mark.parametrize("prefix", ["", "proj"])
def test_flagged_layer_records_no_lora(default_vllm_config, dist_init, prefix):
    """A layer flagged while a CUDA graph is captured records no LoRA work, on
    the plain path (no prefix) and the dual-stream path, so the graph replays
    the base layer even after the flag is cleared, and an eager step launches
    only the base layer's kernels."""
    torch.manual_seed(0)
    config = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.float16)
    with torch.device("cuda"), torch.inference_mode():
        base = ColumnParallelLinear(
            64, 32, bias=False, params_dtype=torch.float16, prefix=prefix
        )
        base.weight.copy_(torch.randn_like(base.weight) / 8)
        layer = from_layer(base, 1, config, [])
        punica = get_punica_wrapper(8, 1, base.weight.device, lora_config=config)
        layer.set_mapping(punica)
        layer.set_lora(
            0,
            torch.randn(8, 64, dtype=torch.float16) / 8,
            torch.randn(32, 8, dtype=torch.float16) / 8,
        )
        punica.update_metadata(LoRAMapping([1] * 8, [1], is_prefill=False), [1], 1, 128)
        x = torch.randn(8, 64, dtype=torch.float16)
        with set_forward_context(None, default_vllm_config):
            expected = base(x)[0]
            layer(x)
            with_lora = _cuda_kernels(lambda: layer(x))
            layer.variant_skip_cpu = torch.ones(1, dtype=torch.bool, device="cpu")
            assert torch.equal(layer(x)[0], expected)
            if prefix:
                # Flagged, the dual-stream path returns the base output before
                # punica on both sides of its token cutoff; unflagged, it calls it.
                big = torch.randn(LORA_DUAL_STREAM_MAX_TOKENS + 1, 64).half()
                with patch.object(
                    punica, "add_lora_linear", wraps=punica.add_lora_linear
                ) as spy:
                    layer(x)
                    assert torch.equal(layer(big)[0], base(big)[0])
                    assert spy.call_count == 0
                    layer.variant_skip_cpu[0] = False
                    layer(x)
                    assert spy.call_count == 1
                    layer.variant_skip_cpu[0] = True
            assert _cuda_kernels(lambda: layer(x)) == _cuda_kernels(lambda: base(x))
            assert with_lora > _cuda_kernels(lambda: base(x))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = layer(x)[0]
            layer.variant_skip_cpu[0] = False
            assert not torch.equal(layer(x)[0], expected)
            graph.replay()
            assert torch.equal(out, expected)


@pytest.mark.parametrize(
    "spec,match",
    [
        ("dense3", "unknown modules"),
        ("gate_up_proj", "unknown modules"),
        ("__all__", "must not name"),
    ],
)
def test_unknown_variant_modules_are_rejected(
    default_vllm_config, dist_init, dummy_model_gate_up, spec, match
):
    with pytest.raises(ValueError, match=match):
        _manager(dummy_model_gate_up, default_vllm_config, spec)


def test_fully_sharded_loras_rejected():
    with pytest.raises(ValueError, match="fully_sharded_loras"):
        LoRAConfig(lora_variants="o_proj", fully_sharded_loras=True)


@pytest.mark.parametrize("spec", [";", " , ;"])
def test_variant_spec_without_modules_rejected(spec):
    with pytest.raises(ValueError, match="names no modules"):
        LoRAConfig(lora_variants=spec)


def test_expert_parallel_moe_lora_rejected(
    default_vllm_config, dist_init, dummy_model_gate_up, monkeypatch
):
    """EP ranks load only their experts' weights, so they could pick
    different variants for one batch."""
    monkeypatch.setattr(
        LoRAModelManager, "_build_moe_ep_load_spec", lambda self: range(0, 1)
    )
    with pytest.raises(ValueError, match="expert-parallel"):
        _manager(dummy_model_gate_up, default_vllm_config, "dense2")


@pytest.mark.parametrize(
    "registered,load_inplace,modules,expected",
    [
        (True, False, {"dense2", "lm_head"}, "dense2"),
        (False, False, {"dense2"}, "__all__"),
        (True, True, {"dense2"}, "__all__"),
        # A layer's own name that is no target still reaches that layer.
        (True, False, {"dense2", "gate_up_proj"}, "__all__"),
    ],
)
def test_dispatch_variant_fails_closed(
    default_vllm_config,
    dist_init,
    dummy_model_gate_up,
    registered,
    load_inplace,
    modules,
    expected,
):
    """An adapter that is not loaded yet, or is reloaded this step, must not
    narrow the variant, even when the previous batch used a narrow one. Its
    modules of no linear LoRA layer (here `lm_head`) do not count."""
    manager = _manager(dummy_model_gate_up, default_vllm_config, "up_proj;dense2")
    if registered:
        loras = manager.create_dummy_lora(1, 8, {}).loras
        mods = frozenset(modules)
        manager.add_adapter(LoRAModel(1, 8, loras, active_modules=mods))
    manager.lora_variants.set_flags("up_proj")
    req = LoRARequest("a", 1, "/not/real", load_inplace=load_inplace)
    runner = SimpleNamespace(
        lora_manager=SimpleNamespace(_adapter_manager=manager),
        lora_state=SimpleNamespace(get_activate_loras=lambda _ids: {req}),
        cudagraph_manager=SimpleNamespace(lora_variant="up_proj"),
    )
    set_lora_variant_for_dispatch(runner, ["req0"], dummy_run=False)
    assert runner.cudagraph_manager.lora_variant == expected
    assert ("dense1" in _skipped(manager)) == (expected == "dense2")


def test_dispatch_variant_covers_every_adapter(
    default_vllm_config, dist_init, dummy_model_gate_up
):
    """A batch's variant covers the modules of all its adapters, so a dense2
    adapter batched with a dense1 adapter uses the default graphs, although
    each alone has a variant."""
    manager = _manager(dummy_model_gate_up, default_vllm_config, "dense1;dense2")
    reqs = set()
    for i, mods in ((1, {"dense2"}), (2, {"dense1"})):
        loras = manager.create_dummy_lora(i, 8, {}).loras
        manager.add_adapter(LoRAModel(i, 8, loras, active_modules=frozenset(mods)))
        reqs.add(LoRARequest(f"a{i}", i, "/not/real"))
    manager.lora_variants.set_flags("dense2")
    runner = SimpleNamespace(
        lora_manager=SimpleNamespace(_adapter_manager=manager),
        lora_state=SimpleNamespace(get_activate_loras=lambda _ids: reqs),
        cudagraph_manager=SimpleNamespace(lora_variant="dense2"),
    )
    set_lora_variant_for_dispatch(runner, ["req0", "req1"], dummy_run=False)
    assert runner.cudagraph_manager.lora_variant == vgc.ALL_VARIANT
    assert _skipped(manager) == set()


def _keep_modules(adapter_dir, out_dir, modules):
    """A copy of a PEFT adapter that targets only `modules`."""
    shutil.copytree(adapter_dir, out_dir, copy_function=shutil.copyfile)
    # The loader prefers safetensors; keep only the filtered .bin.
    (out_dir / "adapter_model.safetensors").unlink(missing_ok=True)
    weights = out_dir / "adapter_model.bin"
    tensors = torch.load(weights, weights_only=True)
    torch.save(
        {k: v for k, v in tensors.items() if any(f".{m}." in k for m in modules)},
        weights,
    )
    config_path = out_dir / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config["target_modules"] = list(modules)
    config_path.write_text(json.dumps(config))
    return str(out_dir)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA graphs")
def test_variant_graph_matches_default_graph(
    vllm_runner, monkeypatch, qwen3_meowing_lora_files, tmp_path
):
    """An attention-only adapter served through its variant graphs must give
    the output of the default graphs, which run LoRA on every module, and a
    full adapter served next must switch back to the default graphs."""
    # Dispatch runs in the engine process.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    adapter = _keep_modules(
        qwen3_meowing_lora_files, tmp_path / "qv", ("q_proj", "v_proj")
    )
    prompts = [f"Tell me about animal number {i}." for i in range(4)]
    # A prefill above the largest graph runs eagerly on the layer flags.
    long_prompt = ["Describe every animal you know. " * 16]
    narrow = [LoRARequest("qv", 1, adapter)] * len(prompts)
    full = [LoRARequest("full", 2, qwen3_meowing_lora_files)] * len(prompts)
    dispatched: list = []
    dispatch = CudaGraphManager.dispatch

    def spy(self, *args, **kwargs):
        desc = dispatch(self, *args, **kwargs)
        dispatched.append((desc.cg_mode, desc.lora_variant))
        return desc

    monkeypatch.setattr(CudaGraphManager, "dispatch", spy)

    def generate(**kwargs):
        with vllm_runner(
            "Qwen/Qwen3-0.6B",
            enable_lora=True,
            max_loras=1,
            max_lora_rank=8,
            max_num_seqs=8,
            max_model_len=1024,
            gpu_memory_utilization=0.3,
            compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64]},
            **kwargs,
        ) as runner:
            results = []
            for lora in (narrow, full):
                # Batches with an adapter that is not loaded yet use the default
                # graphs, so load it first.
                runner.generate_greedy(prompts[:1], max_tokens=1, lora_request=lora[:1])
                dispatched.clear()
                captured = compilation_counter.num_cudagraph_captured
                out = [
                    o
                    for batch in (prompts, long_prompt)
                    for o in runner.generate_greedy_logprobs(
                        batch,
                        max_tokens=32,
                        num_logprobs=5,
                        lora_request=lora[: len(batch)],
                    )
                ]
                # Every dispatched key was captured at startup.
                assert compilation_counter.num_cudagraph_captured == captured
                results.append((out, set(dispatched)))
        return results

    variant = generate(lora_variants="q_proj,v_proj")
    default = generate()

    # The prefill (PIECEWISE), decode (FULL) and eager long-prefill steps of the
    # narrow adapter use the variant; the full adapter that follows, and the
    # engine without variants, use the default graphs.
    assert {
        (CUDAGraphMode.FULL, "q_proj,v_proj"),
        (CUDAGraphMode.PIECEWISE, "q_proj,v_proj"),
        (CUDAGraphMode.NONE, "q_proj,v_proj"),
    } <= variant[0][1]
    for _, dispatched_variants in (variant[1], *default):
        assert {v for _, v in dispatched_variants} == {vgc.ALL_VARIANT}
    for (out, _), (ref, _) in zip(variant, default):
        check_logprobs_close(
            outputs_0_lst=ref, outputs_1_lst=out, name_0="default", name_1="variant"
        )
