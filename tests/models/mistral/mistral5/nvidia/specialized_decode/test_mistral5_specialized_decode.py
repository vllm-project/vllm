# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 specialized decode: configuration, and the executors on stock stages."""

import argparse
import json
import os
from dataclasses import replace

import pytest
import torch

import vllm.benchmarks.forward.capture as forward_capture
from tests.models.mistral.test_mistral5 import (
    _mistral5_flash_params,
    _mistral5_nano_params,
)
from tests.utils import multi_gpu_marks
from vllm import LLM, SamplingParams
from vllm.benchmarks.forward.capture import ForwardBench
from vllm.benchmarks.forward.main import add_cli_args, run_case
from vllm.benchmarks.forward.shapes import parse_case
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.distributed.parallel_state import graph_capture
from vllm.engine.arg_utils import EngineArgs
from vllm.forward_context import get_forward_context, override_forward_context
from vllm.models.mistral.mistral5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral5.nvidia.sparse_mqa import SparseMQAMetadata
from vllm.models.mistral.mistral5.nvidia.specialized_decode import (
    DecodeConfig,
    _model,
    specialized_decode_config,
    stock,
)
from vllm.models.mistral.mistral5.nvidia.specialized_decode.policy import (
    IMPLEMENTATIONS,
    Policy,
    Stages,
    _load,
    rows_table,
)
from vllm.models.mistral.mistral5.nvidia.specialized_decode.runtime.decode import (
    captured_step,
)
from vllm.models.mistral.mistral5.nvidia.specialized_decode.stages import STAGES
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.mistral import adapt_config_dict
from vllm.utils.network_utils import get_open_port

PARAMS = {"nano": _mistral5_nano_params, "flash": _mistral5_flash_params}
# Every kind of block: GDP and sparse MQA, with a dense FFN, an MoE and none.
PATTERN = "M-M*EMEM*EM-"
NUM_REQUESTS = (1, 5, 16)
BACKEND = {"decode_backend": "latency_specialized"}
needs_blackwell = pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ),
    reason="needs SM100 or SM103",
)


def test_rows_table_later_items_win():
    assert rows_table("1-3:a,2:stock") == {1: "a", 2: "stock", 3: "a"}


@pytest.mark.parametrize(
    ("entries", "error"),
    [
        ({"mixer": "1:stock"}, "Unknown"),
        ({"moe": "1:missing"}, "Unknown"),
        ({"moe": "stock"}, "is not 'rows:implementation'"),
    ],
)
def test_policy_rejects_bad_entries(entries: dict[str, str], error: str):
    with pytest.raises(ValueError, match=error):
        Policy(entries)


def test_registered_implementations_exist():
    for stage in STAGES:
        for choice in IMPLEMENTATIONS[stage.name]:
            assert issubclass(_load(stage.name, choice), stage)


class _EvenRowsMoe(stock.Moe):
    def supports(self, rows):
        return rows % 2 == 0


def test_stage_runs_only_the_rows_it_was_prepared_for(monkeypatch):
    monkeypatch.setattr(stock, "EvenRowsMoe", _EvenRowsMoe, raising=False)
    monkeypatch.setitem(IMPLEMENTATIONS["moe"], "even", "stock:EvenRowsMoe")
    policy = Policy({"moe": "1-4:even"})
    stages = Stages(DecodeConfig("nano", 1, 4, (1, 2), policy), {"moe": []})
    stages.prepare({"moe": range(1, 9)})
    even = [r for r in range(1, 9) if type(stages.select("moe", r)) is _EvenRowsMoe]
    assert even == [2, 4]


@pytest.mark.parametrize("model", list(PARAMS))
def test_model_geometry(model: str):
    """Both released configs match exactly; another width names what differs."""
    config = adapt_config_dict(PARAMS[model](with_vision=False), defaults={})
    assert _model(config) == (model, [])
    config.moe_latent_size += 256
    name, differences = _model(config)
    assert name == model
    assert [d.partition("=")[0] for d in differences] == ["moe_latent_size"]


def config_checkpoint(path, model: str) -> str:
    """A config-only checkpoint with the released widths and a short pattern."""
    params = PARAMS[model](with_vision=False)
    del params["dtype"]
    sharing = ",".join("full" if c == "*" else "off" for c in PATTERN)
    params["dsa"] |= {"sharing": sharing}
    params |= {
        "n_layers": len(PATTERN),
        "hybrid_layer_pattern": PATTERN,
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": model == "nano",
            "dsa": params["dsa"] | {"sharing": None},
        },
    }
    (path / "params.json").write_text(json.dumps(params))
    return str(path)


@needs_blackwell
def test_opt_in_and_deployment_checks(tmp_path):
    vllm_config = EngineArgs(
        config_checkpoint(tmp_path, "nano"),
        config_format="mistral",
        skip_tokenizer_init=True,
        max_model_len=8192,
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    ).create_engine_config()
    assert specialized_decode_config(vllm_config) is None
    vllm_config.additional_config = BACKEND
    config = specialized_decode_config(vllm_config)
    assert config is not None and config.requests[-1] == 16
    vllm_config.additional_config = BACKEND | {"policy": "4:stock"}
    with pytest.raises(ValueError, match="is not a dict"):
        specialized_decode_config(vllm_config)
    draft_config = vllm_config.speculative_config.draft_model_config.hf_text_config
    draft_config.ffn_layer_types = ["dense"]
    vllm_config.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="parallel size 1 for nano; a one-layer MoE"):
        specialized_decode_config(vllm_config)


def _check_other_batches_run_stock(rows: int) -> None:
    """A captured verify step of up to 16 requests is planned, but not in a PIECEWISE
    graph, nor if any layer's metadata has a prompt."""
    if not torch.cuda.is_current_stream_capturing():
        return
    assert (captured_step(rows, (4,)) is not None) == (rows <= 64)
    context = get_forward_context()
    layers = context.attn_metadata
    assert isinstance(layers, dict)
    others = [replace(context, cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE)]
    for name, layer in layers.items():
        prompts = "prefill" if isinstance(layer, SparseMQAMetadata) else "num_prefills"
        metadata = layers | {name: replace(layer, **{prompts: 1})}
        others.append(replace(context, attn_metadata=metadata))
    for other in others:
        with override_forward_context(other):
            assert captured_step(rows, (4,)) is None


class _ExecutorBench(ForwardBench):
    """Runs one speculative step as stock eagerly, then as the executors' CUDA graph."""

    def _capture_and_time(self) -> torch.Tensor:
        target = self.runner.model
        draft = self.runner.speculator.model
        (draft_layer,) = draft.model.layers.values()
        blocks = [*target.model.layers, draft_layer]
        # Stock's sparse attention and MoE differ from run to run. The graph gets the
        # eager run's outputs, so everything around them has to match exactly.
        ops = [b.self_attn.attn for b in blocks if hasattr(b.self_attn, "attn")]
        ops += [b.mlp.experts for b in blocks if isinstance(b.mlp, MistralLatentMoE)]
        reference: list[torch.Tensor] | None = None
        inputs: list[torch.Tensor] = []
        outputs: list[torch.Tensor] = []
        drafted: list[torch.Tensor] = []

        def reuse_output(module, args, output):
            inputs.extend(x.clone() for x in args)
            outputs.append(output.clone())
            if reference is not None:
                return reference[len(outputs) - 1].clone()

        hooks = [op.register_forward_hook(reuse_output) for op in ops]
        hooks += [
            draft.register_forward_hook(
                lambda m, args, out: drafted.append(out.clone())
            ),
            blocks[0].self_attn.register_forward_hook(
                lambda m, args, out: _check_other_batches_run_stock(len(out))
            ),
        ]
        saved = [view.clone() for view in self.state_views]

        def run() -> list[torch.Tensor]:
            for results in (inputs, outputs, drafted):
                results.clear()
            for view, state in zip(self.state_views, saved, strict=True):
                view.copy_(state)
            hidden = self._run_model()
            return [hidden, self.drafter.tokens, *drafted, *inputs]

        stock = [x.clone() for x in run()]
        stock_state = [view.clone() for view in self.state_views]
        reference = list(outputs)
        with graph_capture(self.device) as context:
            run()
            context.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=context.stream):
                hidden = run()
        graph.replay()
        torch.accelerator.synchronize()
        self.result["equal"] = [
            torch.equal(a, b)
            for a, b in zip(
                [*stock, *stock_state], [*hidden, *self.state_views], strict=True
            )
        ]
        for hook in hooks:
            hook.remove()
        return hidden[0]


def run_bench(
    rank: int,
    tp_size: int,
    port: int,
    path: str,
    bench: type[ForwardBench] = _ExecutorBench,
    policy: dict[str, str] | None = None,
    context: int = 4096,
) -> None:
    os.environ |= {
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "WORLD_SIZE": str(tp_size),
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
    }
    llm = LLM(
        path,
        load_format="dummy",
        config_format="mistral",
        skip_tokenizer_init=True,
        tensor_parallel_size=tp_size,
        distributed_executor_backend="external_launcher",
        max_model_len=8192,
        max_num_seqs=24,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.5,
        enable_prefix_caching=False,
        compilation_config={"cudagraph_mode": "NONE"},
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        additional_config=BACKEND | {"policy": policy or {}},
    )
    runner = llm.llm_engine.model_executor.driver_worker.worker.model_runner
    # Dummy weights use one seed: tell parameters of the same shape apart.
    with torch.no_grad():
        for model in (runner.model, runner.speculator.model):
            for i, param in enumerate(model.parameters()):
                if param.dtype in (torch.bfloat16, torch.float32):
                    param.mul_(1 + (i % 64) / 64)
    parser = argparse.ArgumentParser()
    add_cli_args(parser)
    args = parser.parse_args(["--load-format=dummy", "--exclude-sampler"])
    forward_capture.ForwardBench = bench
    with torch.inference_mode(), set_current_vllm_config(runner.vllm_config):
        for num_reqs in (*NUM_REQUESTS, 24):  # 24 requests run stock
            case = parse_case(f"v{num_reqs}={num_reqs}*4@{context}:3")
            result = run_case(runner, case, args, SamplingParams(temperature=0))
            assert all(result["equal"]), (num_reqs, result["equal"])


@needs_blackwell
@pytest.mark.parametrize(
    ("model", "tp_size"),
    [("nano", 1), pytest.param("flash", 4, marks=multi_gpu_marks(num_gpus=4))],
)
def test_stock_stages_match_stock_decode(
    tmp_path, capfd: pytest.CaptureFixture, model: str, tp_size: int
):
    """With an empty policy, the executors' graphs give the stock forward's hidden
    states (target and every draft step), draft tokens, attention and MoE inputs, KV
    cache and recurrent states, bit for bit."""
    torch.multiprocessing.spawn(
        run_bench,
        args=(tp_size, get_open_port(), config_checkpoint(tmp_path, model)),
        nprocs=tp_size,
    )
    log = capfd.readouterr().out
    for num_reqs in NUM_REQUESTS:
        assert f"captures {4 * num_reqs} target rows" in log
        assert f"captures {4 * num_reqs} draft rows." in log
        assert f"captures {num_reqs} draft rows." in log
    assert "captures 24 draft rows" not in log
    assert "the engine captures none" in log
    assert "the policy specializes no stage" in log
