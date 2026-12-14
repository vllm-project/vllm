# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU GLM-5.3-Flash dense FFN comparison using synthetic block-FP8 weights.

TP only determines the local projection width. No collectives are timed.
Compare the original projections and activation to the fused kernel on the
same weights, both with and without down_proj. Force fusion for the comparison
even where production dispatch falls back. Report CUDA graph replay times in
microseconds, alternating order between rounds.
"""

import argparse
import statistics
import tempfile

import torch
from transformers import Glm5NextConfig

from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.models.glm5next.common.model import Glm5NextMLP
from vllm.models.glm5next.nvidia.ops.fp8_gate_up import fused_gate_up
from vllm.utils.deep_gemm import per_block_cast_to_fp8
from vllm.utils.torch_utils import set_default_torch_dtype


def make_layer(width: int) -> Glm5NextMLP:
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        mlp = Glm5NextMLP(
            4096,
            width,
            "silu",
            quant_config=Fp8Config(weight_block_size=[128, 128]),
            swiglu_limit=10.0,
        )
        for proj in (mlp.gate_up_proj, mlp.down_proj):
            w, scale = per_block_cast_to_fp8(torch.randn(proj.weight.shape) * 0.125)
            proj.weight.copy_(w)
            proj.weight_scale_inv.copy_(scale)
            proj.quant_method.process_weights_after_loading(proj)
    return mlp


def capture(fn):
    for _ in range(5):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


def compare(mlp, tokens, rounds, replays):
    x = torch.randn(tokens, 4096, dtype=torch.bfloat16, device="cuda")

    def original():
        return mlp.act_fn(mlp.gate_up_proj(x)[0])

    def fused():
        return fused_gate_up(x, mlp.gate_up_proj, mlp.round_silu)

    cases = [
        original,
        fused,
        lambda: mlp.down_proj(original())[0],
        lambda: mlp.down_proj(fused())[0],
    ]
    graphs, outputs = zip(*(capture(fn) for fn in cases))
    x.normal_()
    for _ in range(12):
        for g in graphs:
            g.replay()
    for ref, new in [(outputs[0], outputs[1]), (outputs[2], outputs[3])]:
        torch.testing.assert_close(new, ref, atol=0, rtol=0)
    torch.testing.assert_close(mlp(x), outputs[2], atol=0, rtol=0)
    events = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in cases]
    samples = []
    for r in range(rounds):
        order = [0, 1, 2, 3] if r % 2 == 0 else [3, 2, 1, 0]
        if r % 4 >= 2:
            order = order[2:] + order[:2]
        for i in order:
            start, end = events[i]
            start.record()
            for _ in range(replays):
                graphs[i].replay()
            end.record()
        torch.accelerator.synchronize()
        samples.append(
            [round(a.elapsed_time(b) * 1000 / replays, 2) for a, b in events]
        )
    medians = [round(statistics.median(c), 2) for c in zip(*samples)]
    print(f"M={tokens} median_us={medians}")
    print(f"raw_us={samples}", flush=True)


@torch.inference_mode()
def main(args):
    torch.accelerator.set_device_index(0)
    torch.manual_seed(42)
    config = VllmConfig()
    if args.cuda_activation:
        config.compilation_config.custom_ops = ["all"]
    with set_current_vllm_config(config), tempfile.TemporaryDirectory() as td:
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"file://{td}/init",
        )
        initialize_model_parallel(1, 1)
        Glm5NextConfig(
            architectures=["Glm5NextForConditionalGeneration"]
        ).save_pretrained(td)
        config.model_config = ModelConfig(
            model=td, skip_tokenizer_init=True, dtype="bfloat16", max_model_len=8192
        )
        try:
            print("Order: original, fused, original + down, fused + down")
            for tp in args.tp:
                width = 12288 // tp
                mlp = make_layer(width)
                backend = type(mlp.gate_up_proj.quant_method.fp8_linear).__name__
                print(
                    f"TP={tp} width={width} backend={backend} "
                    f"round_silu={mlp.round_silu} "
                    f"min_tokens={mlp.fused_gate_up_min_tokens}"
                )
                for m in args.tokens:
                    compare(mlp, m, args.rounds, args.replays)
        finally:
            cleanup_dist_env_and_memory()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tp", nargs="+", type=int, choices=[1, 2, 4, 8], default=[1, 2, 4, 8]
    )
    parser.add_argument(
        "--tokens", nargs="+", type=int, default=[1024, 2048, 4096, 8192]
    )
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--replays", type=int, default=16)
    parser.add_argument("--cuda-activation", action="store_true")
    main(parser.parse_args())
