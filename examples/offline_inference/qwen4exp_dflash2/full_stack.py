"""Check local checkpoints, test generation, or serve a linear DFlash2 drafter."""

import argparse
import json
import os
from pathlib import Path

from draft.settings import HEADS, draft_settings


def check_checkpoint(directory):
    config = json.loads((directory / "config.json").read_text())
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
    else:
        shards = {"model.safetensors"}
    if not shards:
        raise ValueError(f"Empty checkpoint index in {directory}")
    for shard in sorted(shards):
        if not (directory / shard).is_file():
            raise ValueError(f"Missing checkpoint shard {directory / shard}")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "serve", "smoke"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--drafter", type=Path)
    parser.add_argument("--target-only", action="store_true")
    parser.add_argument("--head", choices=HEADS, default="bf16")
    parser.add_argument("--body", choices=("bf16", "nvfp4"), default="nvfp4")
    parser.add_argument("--factor", type=Path)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if not args.target_only and not args.drafter:
        parser.error("--drafter is required for speculative decoding")
    if args.target_only and args.factor:
        parser.error("--factor requires a drafter")
    target = str(args.model.resolve())
    try:
        check_checkpoint(args.model)
        spec = None
        env = {}
        if not args.target_only:
            draft_config = check_checkpoint(args.drafter)
            spec, env = draft_settings(
                model=str(args.drafter.resolve()),
                config=draft_config,
                head=args.head,
                body=args.body,
                factors=args.factor,
            )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    if args.action == "check":
        print(
            json.dumps(
                {"target": target, "speculative_config": spec, "env": env}, indent=2
            )
        )
        return

    os.environ.update(env)
    if args.action == "serve":
        command = [
            "vllm",
            "serve",
            target,
            "--served-model-name",
            "qwen",
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--max-model-len",
            str(args.max_model_len),
            "--max-num-seqs",
            "1",
            "--no-enable-prefix-caching",
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--mamba-ssm-cache-dtype",
            "bfloat16",
        ]
        if spec is not None:
            command.extend(("--speculative-config", json.dumps(spec)))
        os.execvp(command[0], command)

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=target,
        speculative_config=spec,
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        enable_prefix_caching=False,
        gpu_memory_utilization=args.gpu_memory_utilization,
        mamba_ssm_cache_dtype="bfloat16",
    )
    (result,) = llm.chat(
        [{"role": "user", "content": "What number comes after seven?"}],
        SamplingParams(temperature=0, max_tokens=32),
        use_tqdm=False,
    )
    if not result.finished or not result.outputs or not result.outputs[0].token_ids:
        raise RuntimeError("The smoke request did not produce a completed generation")
    print(result.outputs[0].text)


if __name__ == "__main__":
    main()
