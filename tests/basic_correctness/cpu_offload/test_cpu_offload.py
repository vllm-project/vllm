# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from operator import attrgetter

import pytest
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.model_executor.offloader import (
    PrefetchOffloader,
    UVAOffloader,
    get_offloader,
    set_offloader,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from ...models.utils import check_logprobs_close
from ...utils import compare_two_settings

requires_accelerator = pytest.mark.skipif(
    current_platform.is_cpu(), reason="requires an accelerator"
)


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


class _MixedDeviceModule(nn.Module):
    """Module with an accelerator weight plus CPU and non-persistent state."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4, 4, device=device))
        self.alias = self.weight
        self.host_table = nn.Parameter(torch.zeros(4, 4))
        self.register_buffer("cpu_buffer", torch.ones(4))
        self.register_buffer("scratch", torch.zeros(4), persistent=False)

    def forward(self):
        return self.weight, self.alias, self.host_table, self.cpu_buffer, self.scratch


@requires_accelerator
def test_uva_fallback_stages_only_offloaded_parameters(monkeypatch):
    """The fallback stages the parameters the offloader moved, nothing else."""
    device_type = current_platform.device_type
    with monkeypatch.context() as env:
        env.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "1")
        envs.disable_envs_cache()
        offloader = UVAOffloader(cpu_offload_max_bytes=1 << 30)
    envs.disable_envs_cache()

    module = _MixedDeviceModule(torch.device(device_type))
    host_table_ptr = module.host_table.data_ptr()

    offloader.wrap_modules(iter([module]))
    # process_weights_after_loading may replace a parameter object after
    # wrapping; the replacement is restored to CPU by device_loading_context.
    replacement = nn.Parameter(module.weight.detach().clone())
    module.weight = replacement
    module.alias = replacement
    weight, alias, host_table, cpu_buffer, scratch = module()

    assert weight.device.type == device_type
    assert alias is weight
    assert host_table.device.type == "cpu"
    assert host_table.data_ptr() == host_table_ptr
    assert cpu_buffer.device.type == device_type
    assert scratch.device.type == "cpu"
    assert module.weight.device.type == "cpu"
    expected_bytes = module.weight.numel() * module.weight.element_size()
    assert offloader.cpu_offload_bytes == expected_bytes


def test_prefetch_skips_cpu_and_meta_parameters():
    """Layers without accelerator parameters are not offloaded."""
    offloader = PrefetchOffloader(group_size=1, num_in_group=1, prefetch_step=1)
    layer = nn.Linear(4, 4)
    layer.meta_weight = nn.Parameter(torch.empty(4, 4, device="meta"))

    offloader.wrap_modules(iter([layer]))

    assert not offloader.module_offloaders


@requires_accelerator
def test_prefetch_offloads_only_accelerator_parameters():
    """CPU host tables and meta weights are excluded from the whitelist."""
    device = torch.device(current_platform.device_type)
    offloader = PrefetchOffloader(group_size=1, num_in_group=1, prefetch_step=1)
    layer = nn.Linear(4, 4, device=device)
    layer.host_table = nn.Parameter(torch.ones(4, 4))
    layer.meta_weight = nn.Parameter(torch.empty(4, 4, device="meta"))

    offloader.wrap_modules(iter([layer]))
    (module_offloader,) = offloader.module_offloaders
    module_offloader.post_init()

    expected_bytes = sum(
        param.numel() * param.element_size() for param in (layer.weight, layer.bias)
    )
    assert module_offloader.offloaded_bytes == expected_bytes


@requires_accelerator
def test_prefetch_rejects_parameters_shared_across_layers():
    device = torch.device(current_platform.device_type)
    layers = [nn.Linear(4, 4, device=device) for _ in range(2)]
    layers[1].weight = layers[0].weight
    offloader = PrefetchOffloader(group_size=1, num_in_group=1, prefetch_step=1)

    with pytest.raises(ValueError, match="shared"):
        offloader.wrap_modules(iter(layers))


@requires_accelerator
def test_prefetch_rejects_shared_parameter_from_unselected_layer():
    device = torch.device(current_platform.device_type)
    layers = [nn.Linear(4, 4, device=device) for _ in range(2)]
    layers[1].weight = layers[0].weight
    offloader = PrefetchOffloader(group_size=2, num_in_group=1, prefetch_step=1)

    with pytest.raises(ValueError, match="shared"):
        offloader.wrap_modules(iter(layers))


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
    ("model", "tied"),
    [("vllm/tiny-random-LlamaForCausalLM", False), ("Qwen/Qwen3.5-0.8B", True)],
)
def test_embedding_weight_offloading(vllm_runner, monkeypatch, model, tied):
    """`cpu_offload_params` segments must reach token embeddings built outside
    make_layers. A tied output head shares the offloaded table; an untied one
    stays resident.
    """
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()
    original_offloader = get_offloader()
    prompts = ["The capital of France is"]
    kwargs = dict(
        enforce_eager=True,
        gpu_memory_utilization=0.3,
        max_model_len=128,
        max_num_seqs=1,
        enable_prefix_caching=False,
    )

    try:
        with vllm_runner(model, **kwargs) as vllm_model:
            expected = vllm_model.generate_greedy_logprobs(
                prompts, max_tokens=8, num_logprobs=5
            )

        with vllm_runner(
            model, cpu_offload_gb=1, cpu_offload_params={"embed_tokens"}, **kwargs
        ) as vllm_model:
            engine_core = vllm_model.llm.llm_engine.engine_core.engine_core
            model_runner = engine_core.model_executor.driver_worker.worker.model_runner
            params = dict(
                model_runner.get_model().named_parameters(remove_duplicate=False)
            )
            embed = next(
                p for n, p in params.items() if n.endswith("embed_tokens.weight")
            )
            head = next(p for n, p in params.items() if n.endswith("lm_head.weight"))
            offloaded = {n for n, p in params.items() if _is_offloaded(p)}
            assert _is_offloaded(embed)
            assert (head is embed) == tied
            assert _is_offloaded(head) == tied
            assert all(params[n] is embed for n in offloaded)
            offloader = get_offloader()
            assert isinstance(offloader, UVAOffloader)
            assert offloader.cpu_offload_bytes == embed.nbytes

            check_logprobs_close(
                outputs_0_lst=expected,
                outputs_1_lst=vllm_model.generate_greedy_logprobs(
                    prompts, max_tokens=8, num_logprobs=5
                ),
                name_0="resident",
                name_1="offloaded",
            )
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
