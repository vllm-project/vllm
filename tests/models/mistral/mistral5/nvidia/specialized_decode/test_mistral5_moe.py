# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The overlapped MoE stage against the stock one, on a dummy MTP draft's MoE."""

import json
from functools import partial
from unittest.mock import patch

import pytest
import torch

from tests.models.glm5next.tp4 import run_tp4
from tests.models.mistral.test_mistral5 import (
    _mistral5_flash_params,
    _mistral5_nano_params,
)
from vllm.config import set_current_vllm_config
from vllm.distributed.parallel_state import get_tp_group
from vllm.engine.arg_utils import EngineArgs
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader import get_model
from vllm.models.mistral.mistral5.nvidia import moe
from vllm.models.mistral.mistral5.nvidia.specialized_decode import DecodeConfig
from vllm.models.mistral.mistral5.nvidia.specialized_decode.policy import Policy, Stages
from vllm.models.mistral.mistral5.nvidia.specialized_decode.stages import Read
from vllm.models.mistral.mistral5.nvidia.specialized_decode.stock import Moe
from vllm.platforms import current_platform
from vllm.v1.worker.workspace import init_workspace_manager

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.is_device_capability(100)),
    reason="Requires SM100",
)

PARAMS = {"nano": _mistral5_nano_params, "flash": _mistral5_flash_params}
ROWS = (1, 2, 4, 8, 13, 16, 32, 64)


def _build(path, model, tp_size, device):
    """The draft's MoE with random weights, alike on every rank but for the experts."""
    params = PARAMS[model](with_vision=False)
    del params["dtype"]
    params["mtp"] = {
        "n_layers": 1,
        "depth": 3,
        "norm_strategy": "megatron",
        "is_moe": True,
        "nope": "nope",
        "shortcut_moe": model == "nano",
        "dsa": params["dsa"] | {"sharing": None},
    }
    path = path / str(device.index)
    path.mkdir()
    (path / "params.json").write_text(json.dumps(params))
    config = EngineArgs(
        model=str(path),
        config_format="mistral",
        skip_tokenizer_init=True,
        load_format="dummy",
        tensor_parallel_size=tp_size,
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        max_model_len=8192,
    ).create_engine_config()
    with set_current_vllm_config(config):
        init_workspace_manager(device)
        draft = get_model(
            vllm_config=config,
            model_config=config.speculative_config.draft_model_config,
        )
    (layer,) = draft.model.layers.values()
    mlp = layer.mlp
    generator = torch.Generator(device).manual_seed(0)
    for linear in (mlp.gate, mlp.routed_expert_down_proj, mlp.routed_expert_up_proj):
        linear.weight.data.normal_(0, 0.02, generator=generator)
    mlp.router_biases.data.normal_(0, 0.05, generator=generator)
    mlp.routed_expert_norm.weight.data.uniform_(0.2, 2.0, generator=generator)
    generator.manual_seed(1 + device.index)
    experts = mlp.experts.routed_experts
    kernel = experts.quant_method.moe_kernel.fused_experts
    for weight in (experts.w13_weight, experts.w2_weight):
        weight.data.random_(0, 256, generator=generator)
    for scale in (kernel.w1_scale, kernel.w2_scale):
        # E8M0 2^-6 .. 2^-3: some of FC1's outputs reach the activation's clamp.
        scale.copy_(
            torch.randint(121, 125, scale.shape, generator=generator, device=device)
        )
    return config, mlp, kernel


def _check_stage(mlp, stage, rows, generator, tolerance, cleared_on, aux):
    """The stage gives the stock stage's output, eagerly and from a CUDA graph, while
    either stream is behind the other."""
    device = generator.device
    hidden = mlp.gate.weight.size(1)
    x, ffn = (
        torch.empty(rows, hidden, dtype=torch.bfloat16, device=device) for _ in range(2)
    )
    busy = torch.randn(2048, 2048, generator=generator, device=device)
    stock = Moe([mlp], stage.config)
    if mlp.fuse_routed_ar_norm:
        target = moe, "flashinfer_trtllm_fused_allreduce_norm"
    else:
        target = get_tp_group(), "all_reduce"
    reduce, reduced_on = getattr(*target), []

    def all_reduce(*args, **kwargs):
        reduced_on.append(torch.cuda.current_stream())
        return reduce(*args, **kwargs)

    def run(late_side):
        main = torch.cuda.current_stream()
        if late_side:
            stage.side.wait_stream(main)
            with torch.cuda.stream(stage.side):
                for _ in range(16):
                    busy @ busy
        shortcut = Read(x.clone(), x)
        reduced_on.clear()
        with patch.object(*target, all_reduce):
            started = stage.start(mlp, shortcut)
            del shortcut
            # The main stream must not get the branch's memory meanwhile.
            work = [torch.empty_like(x).fill_(float("nan")) for _ in range(8)]
            work.append(busy @ busy)
            out = stage(mlp, Read(ffn, ffn), started)
        # Every rank's collectives need one order, so they stay on the main stream.
        assert reduced_on == [main] * (stage.config.tp_size > 1)
        assert cleared_on.pop() == stage.memset
        return out

    def check(replay):
        # New inputs: what an earlier run left in memory is wrong.
        for y in (x, ffn):
            y.normal_(generator=generator)
        expected = stock(mlp, Read(ffn, ffn), stock.start(mlp, Read(x, x)))
        assert all(y.isfinite().all() and y.count_nonzero() for y in expected)
        assert cleared_on.pop() == aux  # stock keeps its own stream
        out = replay()
        assert torch.equal(out.partial, expected.partial)
        error = (out.replicated.float() - expected.replicated.float()).norm()
        assert error <= tolerance * expected.replicated.float().norm()

    for late_side in (False, True):
        check(partial(run, late_side))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(late_side)
        for _ in range(2):
            check(lambda graph=graph, out=captured: graph.replay() or out)


def _check(path, model, tp_size, rank, device):
    vllm_config, mlp, kernel = _build(path, model, tp_size, device)
    policy = Policy({"moe": "1-64:overlap"})
    config = DecodeConfig(model, tp_size, 4, (1, 4, 16), policy)
    generator = torch.Generator(device).manual_seed(0)
    run_moe, tactics, aux = kernel._run_moe, kernel._tactics, kernel._aux_stream
    cleared_on = []

    def experts(fused, *args, use_fused_finalize, aux_stream, **kwargs):
        cleared_on.append(aux_stream)
        kwargs |= {"use_fused_finalize": fused, "aux_stream": aux_stream}
        return run_moe(*args, **kwargs)

    with (
        torch.inference_mode(),
        set_current_vllm_config(vllm_config),
        vllm_config.kernel_config.ir_op_priority.set_priority(),
    ):
        stages = Stages(config, {"moe": [mlp]})
        stages.prepare({"moe": ROWS})
        stage = stages.select("moe", ROWS[0])
        for rows in ROWS:
            with set_forward_context(None, vllm_config, num_tokens=rows):
                # The fused finalize adds a token's experts in the order they finish.
                for fused, tolerance in ((True, 2e-2), (False, 0)):
                    kernel._run_moe = partial(experts, fused)
                    # Stock's all-reduce, plain and fused with the norm.
                    fuse_norm = tp_size > 1 and not fused
                    mlp.fuse_routed_ar_norm = fuse_norm
                    mlp.experts.moe_config.skip_final_all_reduce = fuse_norm
                    _check_stage(
                        mlp, stage, rows, generator, tolerance, cleared_on, aux
                    )
        pool = {torch.cuda.Stream().cuda_stream for _ in range(64)}
        assert not pool & {stage.side.cuda_stream, stage.memset.cuda_stream}
        assert stage.side != stage.memset
        kernel._tactics = None  # what FlashInfer's autotuning leaves
        with pytest.raises(ValueError, match="autotuning"):
            type(stage)([mlp], config)
        kernel._tactics = tactics


@pytest.mark.usefixtures("dist_init")
def test_nano_moe(tmp_path):
    _check(tmp_path, "nano", 1, 0, torch.device("cuda", 0))


@pytest.mark.distributed(num_gpus=4)
def test_flash_moe(tmp_path):
    run_tp4(partial(_check, tmp_path, "flash", 4))
