# SPDX-License-Identifier: Apache-2.0
"""Collect dense DFlash2 states and fit a calibration-weighted sparse candidate head."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from settings import DRAFT_MODEL, DRAFT_REVISION, draft_block_length


class CalibrationWorker:
    def flush_dflash2_calibration(self):
        from vllm.model_executor.models.qwen3_dflash2 import flush_dflash_calibration

        flush_dflash_calibration()


def collect(args):
    # The dump hook is selected when vLLM imports the drafter.
    args.dump_dir.mkdir(parents=True, exist_ok=True)
    if any(args.dump_dir.iterdir()):
        raise ValueError(f"Use a new empty dump directory: {args.dump_dir}")
    os.environ["VLLM_DFLASH_CALIBRATION_DIR"] = str(args.dump_dir.resolve())
    os.environ["VLLM_DFLASH_SPARSE_HEAD"] = ""
    from transformers import PretrainedConfig

    from vllm import LLM, SamplingParams

    model = str(args.draft)
    revision = DRAFT_REVISION if model == DRAFT_MODEL else None
    config, _ = PretrainedConfig.get_config_dict(model, revision=revision)
    spec = {
        "method": "dflash",
        "model": model,
        "num_speculative_tokens": draft_block_length(config),
    }
    if revision:
        spec["revision"] = revision
    llm = LLM(
        model=args.target,
        speculative_config=spec,
        worker_extension_cls="prepare_sph4.CalibrationWorker",
        enforce_eager=True,
        enable_prefix_caching=False,
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=0,
        mamba_ssm_cache_dtype="bfloat16",
        max_model_len=args.max_model_len,
    )
    sampling = SamplingParams(temperature=0, max_tokens=args.output_tokens)
    prompts = [
        json.loads(line)["prompt"]
        for line in args.prompts.read_text().splitlines()
        if line.strip()
    ]
    if not prompts:
        raise ValueError("Calibration prompt file is empty")
    completed = 0
    generated_tokens = 0
    for start in range(0, len(prompts), args.batch_size):
        batch = [
            [{"role": "user", "content": prompt}]
            for prompt in prompts[start : start + args.batch_size]
        ]
        results = llm.chat(
            batch,
            sampling,
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": False},
        )
        if len(results) != len(batch) or not all(
            result.finished and len(result.outputs) == 1 for result in results
        ):
            raise RuntimeError(f"Incomplete calibration batch at prompt {start}")
        completed += len(results)
        generated_tokens += sum(len(result.outputs[0].token_ids) for result in results)

    llm.collective_rpc("flush_dflash2_calibration")
    if not list(args.dump_dir.glob("part_*.pt")):
        raise RuntimeError(
            "Missing DFlash2 candidate-head dumps. "
            "Use the integrated source with the dense drafter."
        )
    receipt = {
        "draft_revision": spec.get("revision"),
        "prompts": len(prompts),
        "completed": completed,
        "generated_tokens": generated_tokens,
        "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        "output_tokens": args.output_tokens,
        "batch_size": args.batch_size,
    }
    (args.dump_dir / "collection.json").write_text(json.dumps(receipt, indent=2) + "\n")


def load_head(target, device):
    index = target / "model.safetensors.index.json"
    name = "lm_head.weight"
    shard = (
        target / json.loads(index.read_text())["weight_map"][name]
        if index.is_file()
        else target / "model.safetensors"
    )
    with safe_open(shard, framework="pt", device="cpu") as f:
        head = f.get_tensor(name)
    if head.dtype != torch.bfloat16 or head.ndim != 2:
        raise ValueError("SPH4 fitting expects a dense BF16 target lm_head.weight")
    return head.to(device).contiguous()


@torch.inference_mode()
def fit(args):
    weight = load_head(args.target, args.device)
    vocab, hidden = weight.shape
    if not 0 < args.static < vocab or args.rank > hidden:
        raise ValueError("Static row count and projection rank must fit the head")
    cov = torch.zeros(hidden, hidden, device=args.device, dtype=torch.float32)
    f16 = torch.zeros(vocab, device=args.device, dtype=torch.int64)
    f1 = torch.zeros_like(f16)
    n = 0
    files = sorted(args.dump_dir.glob("part_*.pt"))
    for path in files:
        hidden_states = torch.load(path, weights_only=True, map_location="cpu")["h"]
        if hidden_states.ndim != 2 or hidden_states.shape[1] != hidden:
            raise ValueError(f"Unexpected hidden shape in {path}")
        for block in hidden_states.split(2048):
            block = block.to(args.device)
            block = block[block.float().norm(dim=1) > 1e-3]
            if not block.numel():
                continue
            n += len(block)
            values = block.float()
            cov.addmm_(values.T, values)
            top = (block.to(weight.dtype) @ weight.T).float().topk(16, dim=1).indices
            f16 += torch.bincount(top.flatten(), minlength=vocab)
            f1 += torch.bincount(top[:, 0], minlength=vocab)
    if not n:
        raise ValueError(f"No usable candidate-head rows in {args.dump_dir}")
    eig, vectors = torch.linalg.eigh(cov.div_(n))
    eig = eig.clamp(min=eig.max() * 1e-6)
    lower = vectors * eig.sqrt()
    inverse_t = vectors / eig.sqrt()
    gram = torch.zeros_like(cov)
    for block in weight.split(32768):
        m = block.float() @ lower
        gram.addmm_(m.T, m)
    energy, basis = torch.linalg.eigh(gram)
    top_basis = basis[:, -args.rank :].flip(1)
    # Break ties in top-16 frequency using the top-1 frequency.
    order = torch.argsort(f16.double() * 1e9 + f1.double(), descending=True)
    ids = order[: args.static].to(torch.int32).sort().values
    meta = {
        "rank": args.rank,
        "static": args.static,
        "calib_rows": n,
        "drafter": "DFlash2",
        "weighted_energy": (energy[-args.rank :].sum() / energy.sum()).item(),
        "static_top16_coverage": (f16[ids.long()].sum().double() / f16.sum()).item(),
        "static_top1_coverage": (f1[ids.long()].sum().double() / f1.sum()).item(),
    }
    collection = args.dump_dir / "collection.json"
    if collection.exists():
        summary = json.loads(collection.read_text())
        meta["collection"] = {
            key: summary[key]
            for key in ("prompts_sha256", "completed", "generated_tokens")
            if key in summary
        }
    tensors = {
        "P": (lower @ top_basis).cpu().contiguous(),
        "V": (inverse_t @ top_basis).cpu().contiguous(),
        "static": ids.cpu().contiguous(),
    }
    out = args.output
    if out.suffix != ".safetensors":
        raise ValueError("Use a .safetensors output filename")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".safetensors") as tmp:
        save_file(tensors, tmp.name, metadata={"sph4": json.dumps(meta)})
        os.link(tmp.name, out)
    print(json.dumps(meta, indent=2))
    print(f"Wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    c = cmds.add_parser(
        "collect", help="collect from normal dense DFlash2 chat requests"
    )
    c.add_argument("--target", required=True)
    c.add_argument("--draft", default=DRAFT_MODEL)
    c.add_argument(
        "--prompts",
        type=Path,
        required=True,
        help="user-supplied JSONL with a prompt string per row",
    )
    c.add_argument("--dump-dir", type=Path, required=True)
    c.add_argument("--output-tokens", type=int, default=192)
    c.add_argument("--batch-size", type=int, default=16)
    c.add_argument("--max-model-len", type=int, default=32768)
    c.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    f = cmds.add_parser(
        "fit", help="fit P, V and the static vocabulary from collected states"
    )
    f.add_argument(
        "--target", type=Path, required=True, help="local target checkpoint directory"
    )
    f.add_argument("--dump-dir", type=Path, required=True)
    f.add_argument("--rank", type=int, choices=(16, 32, 64, 128, 256), default=128)
    f.add_argument("--static", type=int, default=32768)
    f.add_argument("--device", default="cuda")
    f.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
