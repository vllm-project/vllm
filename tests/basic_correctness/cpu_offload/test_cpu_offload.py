# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from operator import attrgetter
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import maybe_offload_embeddings
from vllm.model_executor.offloader import (
    PrefetchOffloader,
    UVAOffloader,
    get_offloader,
    set_offloader,
)
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from ...utils import compare_two_settings


def _model_with_direct_embedding() -> tuple[nn.Module, VocabParallelEmbedding]:
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    embedding = VocabParallelEmbedding(16, 8, disable_tp=True)
    model.language_model.model.embed_tokens = embedding
    return model, embedding


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_uva_available(),
    reason="UVA is not available.",
)
@pytest.mark.parametrize(
    "tie,selectors,expected",
    [
        ("none", set(), (False, False)),
        ("none", {"outer.language_model.model.embed_tokens"}, (True, False)),
        ("none", {"weight", "other.lm_head"}, (True, False)),
        ("none", {"lm_head"}, (False, True)),
        ("none", {"embed_tokens", "lm_head"}, (True, True)),
        ("weight", set(), (False, False)),
        ("weight", {"embed_tokens"}, (False, False)),
        pytest.param(
            "weight", {"weight", "lm_head.bias"}, (False, False), id="bias-only"
        ),
        ("weight", {"embed_tokens", "lm_head"}, (True, True)),
        ("module", {"embed_tokens"}, (False, False)),
        ("module", {"outer.lm_head.weight"}, (True, True)),
    ],
)
def test_direct_embedding_offload(
    monkeypatch, default_vllm_config, tie, selectors, expected
):
    model, embedding = _model_with_direct_embedding()
    with_bias = "lm_head.bias" in selectors
    model.lm_head = ParallelLMHead(16, 8, bias=with_bias, disable_tp=True)
    model.cuda()
    if tie == "weight":
        model.lm_head.tie_weights(embedding)
    elif tie == "module":
        model.lm_head = embedding
    monkeypatch.setattr(
        "vllm.model_executor.offloader.uva.should_pin_memory", lambda: False
    )
    offloader = UVAOffloader(
        cpu_offload_max_bytes=2 * embedding.weight.nbytes,
        cpu_offload_params=selectors,
    )
    monkeypatch.setattr(
        "vllm.model_executor.offloader.get_offloader", lambda: offloader
    )

    maybe_offload_embeddings(model, prefix="outer")

    weights = (embedding.weight, model.lm_head.weight)
    assert (
        tuple(getattr(w, "_vllm_is_uva_offloaded", False) for w in weights) == expected
    )
    count = sum(expected) if tie == "none" else int(any(expected))
    expected_bytes = embedding.weight.nbytes * count
    if with_bias:
        assert getattr(model.lm_head.bias, "_vllm_is_uva_offloaded", False)
        expected_bytes += model.lm_head.bias.nbytes
    assert offloader.cpu_offload_bytes == expected_bytes
    assert all(w.is_cuda for w in weights)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not is_uva_available(),
    reason="UVA is not available.",
)
def test_direct_embedding_budget(monkeypatch, default_vllm_config):
    head = ParallelLMHead(16, 8, bias=True, disable_tp=True).cuda()
    budget = head.bias.nbytes
    offloader = UVAOffloader(
        cpu_offload_max_bytes=budget, cpu_offload_params={"lm_head"}
    )
    warn = Mock()
    monkeypatch.setattr("vllm.model_executor.offloader.uva.logger.warning_once", warn)

    offloader.offload_embedding(head, "lm_head", is_head=True)

    assert not getattr(head.weight, "_vllm_is_uva_offloaded", False)
    assert getattr(head.bias, "_vllm_is_uva_offloaded", False)
    assert offloader.cpu_offload_bytes == budget
    warn.assert_called_once()
    assert warn.call_args.args[1:] == ("lm_head.weight", head.weight.nbytes, budget)


@pytest.mark.parametrize("selector", ["outer.lm_head.weight", "lm_head.bias"])
def test_direct_embedding_tied_warning(monkeypatch, default_vllm_config, selector):
    model, embedding = _model_with_direct_embedding()
    model.lm_head = ParallelLMHead(16, 8, bias=True, disable_tp=True)
    model.lm_head.tie_weights(embedding)
    offloader = UVAOffloader(
        cpu_offload_max_bytes=1, cpu_offload_params={"embed_tokens", selector}
    )
    monkeypatch.setattr(offloader, "uva_offloading", True)
    monkeypatch.setattr(
        "vllm.model_executor.offloader.get_offloader", lambda: offloader
    )
    warn = Mock()
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.logger.warning_once", warn
    )
    maybe_offload_embeddings(model, prefix="outer")
    assert warn.call_count == int(selector == "lm_head.bias")


@pytest.mark.parametrize(
    "uva,selectors", [(True, None), (True, set()), (False, {"embed_tokens"})]
)
def test_direct_embedding_offload_skips_traversal(monkeypatch, uva, selectors):
    model = Mock(spec=nn.Module)
    monkeypatch.setattr(
        "vllm.model_executor.offloader.uva.is_uva_available", lambda: uva
    )
    monkeypatch.setattr(
        "vllm.model_executor.offloader.uva.should_pin_memory", lambda: False
    )
    monkeypatch.setattr(envs, "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", False)
    offloader = UVAOffloader(cpu_offload_max_bytes=1024, cpu_offload_params=selectors)
    monkeypatch.setattr(
        "vllm.model_executor.offloader.get_offloader", lambda: offloader
    )

    maybe_offload_embeddings(model)

    model.named_modules.assert_not_called()


@pytest.mark.parametrize("disable_pin_memory", [False, True])
@pytest.mark.parametrize("disable_uva", [False, True])
def test_cpu_offload(disable_pin_memory, disable_uva):
    env_vars = {
        "VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY": str(int(disable_pin_memory)),
        "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA": str(int(disable_uva)),
    }

    args = ["--cpu-offload-gb", "1"]

    # cuda graph only works with UVA offloading
    if disable_uva:
        args.append("--enforce-eager")

    compare_two_settings(
        model="vllm/tiny-random-LlamaForCausalLM",
        arg1=[],
        arg2=args,
        env1=None,
        env2=env_vars,
    )


def test_cpu_offload_online_quantization():
    """Serving with online quantization and CPU offloading must not raise.

    Online quantization creates its weights on the meta device, which the
    offloader leaves for the online method to materialize: online-quantized
    weights are not offloaded (see `test_uva_offloader_skips_meta_weights`).
    """
    compare_two_settings(
        model="hmellor/tiny-random-LlamaForCausalLM",
        arg1=["--quantization", "fp8_per_tensor"],
        arg2=["--quantization", "fp8_per_tensor", "--cpu-offload-gb", "1"],
    )


def test_uva_offloader_skips_meta_weights():
    """Weights online quantization will create are not offloaded."""
    offloader = UVAOffloader(cpu_offload_max_bytes=1 << 30)
    layer = nn.Linear(8, 8, device="meta")
    offloader.wrap_modules(iter([layer]))
    assert layer.weight.is_meta and offloader.cpu_offload_bytes == 0


@pytest.mark.parametrize(
    ("offload_kwargs", "offloader_type"),
    [
        ({"cpu_offload_gb": 1}, UVAOffloader),
        (
            {
                "offload_group_size": 1,
                "offload_num_in_group": 1,
                "offload_prefetch_step": 1,
            },
            PrefetchOffloader,
        ),
    ],
)
def test_mrv2_weight_offloading(
    vllm_runner, monkeypatch, offload_kwargs, offloader_type
):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()
    original_offloader = get_offloader()

    try:
        with vllm_runner(
            "vllm/tiny-random-LlamaForCausalLM",
            enforce_eager=True,
            gpu_memory_utilization=0.03,
            max_model_len=128,
            max_num_seqs=1,
            **offload_kwargs,
        ) as vllm_model:
            engine_core = vllm_model.llm.llm_engine.engine_core.engine_core
            model_runner = engine_core.model_executor.driver_worker.worker.model_runner
            assert isinstance(model_runner, GPUModelRunner)

            offloader = get_offloader()
            assert isinstance(offloader, offloader_type)
            if isinstance(offloader, UVAOffloader):
                assert offloader.cpu_offload_bytes > 0
            else:
                assert offloader.total_offloaded_bytes > 0
                assert offloader.buffer_pool is not None
    finally:
        set_offloader(original_offloader)
        envs.disable_envs_cache()


def _is_offloaded(p: nn.Parameter) -> bool:
    return p.device.type == "cpu" or getattr(p, "_vllm_is_uva_offloaded", False)


@pytest.mark.parametrize(
    ("model", "model_impl", "tower_name"),
    [
        ("Qwen/Qwen3.5-0.8B", "auto", "visual"),
        # Transformers backend builds towers on the meta device
        ("HuggingFaceTB/SmolVLM-256M-Instruct", "transformers", "vision_model"),
    ],
)
@pytest.mark.parametrize("disable_uva", [False, True])
def test_tower_weight_offloading(
    vllm_runner, monkeypatch, model, model_impl, tower_name, disable_uva
):
    """`cpu_offload_params` segments must reach towers built outside make_layers.

    Regression test: `wrap_modules` was only called from `make_layers`, so a
    directly-constructed vision tower never reached the offloader and segments
    targeting it silently matched nothing.
    """
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if disable_uva:
        monkeypatch.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "1")
    envs.disable_envs_cache()
    original_offloader = get_offloader()

    try:
        with vllm_runner(
            model,
            model_impl=model_impl,
            enforce_eager=True,
            # allocate more vram as Qwen 3.5 has 1.6 GiB of weights
            gpu_memory_utilization=0.3,
            max_model_len=128,
            max_num_seqs=1,
            enable_prefix_caching=False,
            cpu_offload_gb=1,
            cpu_offload_params={tower_name},
        ) as vllm_model:
            engine_core = vllm_model.llm.llm_engine.engine_core.engine_core
            model_runner = engine_core.model_executor.driver_worker.worker.model_runner

            offloader = get_offloader()
            assert isinstance(offloader, UVAOffloader)
            assert offloader.cpu_offload_bytes > 0

            model = model_runner.get_model()
            assert model._tower_model_names
            for name in model._tower_model_names:
                tower = attrgetter(name)(model)
                params = list(tower.parameters())
                assert params
                assert all(_is_offloaded(p) for p in params)
                if disable_uva:
                    # non-UVA fallback: weights live on CPU and are moved
                    # back on first forward
                    assert "forward" in vars(tower)

            # Everything outside the towers must stay resident.
            towers = tuple(f"{name}." for name in model._tower_model_names)
            offloaded = {
                _is_offloaded(p)
                for n, p in model.named_parameters()
                if not n.startswith(towers)
            }
            assert offloaded == {False}
    finally:
        set_offloader(original_offloader)
        envs.disable_envs_cache()


@pytest.mark.parametrize(
    "model", ["vllm/tiny-random-LlamaForCausalLM", "TitanML/tiny-mixtral"]
)
def test_transformers_backend_weight_offloading(vllm_runner, monkeypatch, model):
    """Transformers backend decoder layers (including MoE experts) are offloaded as
    each one is built."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()
    original_offloader = get_offloader()
    original_wrap_modules = UVAOffloader.wrap_modules

    # Device memory as each layer reaches the offloader, and after all are offloaded
    on_arrival: list[int] = []
    layer_bytes: list[int] = []
    after_offload: list[int] = []

    def wrap_modules(self, modules_generator, prefix=""):
        def spy():
            for module in modules_generator:
                on_arrival.append(torch.accelerator.memory_allocated())
                layer_bytes.append(
                    sum(p.numel() * p.element_size() for p in module.parameters())
                )
                yield module

        modules = original_wrap_modules(self, spy(), prefix)
        after_offload.append(torch.accelerator.memory_allocated())
        return modules

    monkeypatch.setattr(UVAOffloader, "wrap_modules", wrap_modules)
    num_layers = 8

    try:
        with vllm_runner(
            model,
            model_impl="transformers",
            # Random weights, so the layers can be made large enough to measure
            load_format="dummy",
            hf_overrides={
                "num_hidden_layers": num_layers,
                "hidden_size": 1024,
                "intermediate_size": 4096,
            },
            enforce_eager=True,
            gpu_memory_utilization=0.1,
            max_model_len=128,
            max_num_seqs=1,
            # More than the decoder layers, so every one of them is offloaded
            cpu_offload_gb=4,
        ) as vllm_model:
            engine_core = vllm_model.llm.llm_engine.engine_core.engine_core
            model_runner = engine_core.model_executor.driver_worker.worker.model_runner
            layers = model_runner.get_model().model.get_decoder().layers
            assert all(_is_offloaded(p) for p in layers.parameters())
    finally:
        set_offloader(original_offloader)
        envs.disable_envs_cache()

    assert len(on_arrival) == num_layers, on_arrival
    assert len(after_offload) == 1, after_offload
    # About one layer is on the device at a time, not the whole decoder
    peak_above_resident = max(on_arrival) - after_offload[0]
    assert peak_above_resident <= 1.5 * max(layer_bytes), (
        peak_above_resident,
        layer_bytes,
    )


PREFETCH_ARGS = [
    "--offload-group-size",
    "1",
    "--offload-num-in-group",
    "1",
    "--offload-prefetch-step",
    "1",
]


@pytest.mark.parametrize(
    ("offload_args", "env"),
    [
        pytest.param(["--cpu-offload-gb", "1"], None, id="uva"),
        pytest.param(
            # cuda graph only works with UVA offloading
            ["--cpu-offload-gb", "1", "--enforce-eager"],
            {"VLLM_WEIGHT_OFFLOADING_DISABLE_UVA": "1"},
            id="no-uva",
        ),
        pytest.param(PREFETCH_ARGS, None, id="prefetch"),
    ],
)
def test_transformers_backend_cpu_offload_outputs(offload_args, env):
    """The Transformers backend gives the same outputs with weights offloaded."""
    compare_two_settings(
        model="vllm/tiny-random-LlamaForCausalLM",
        arg1=["--model-impl", "transformers"],
        arg2=["--model-impl", "transformers", *offload_args],
        env1=None,
        env2=env,
    )
