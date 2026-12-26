# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrate VecInfer KV-cache codebooks for a model.

Runs the Hugging Face model over a text dataset, captures post-RoPE keys and
values from its KV cache, and writes per-layer smoothing factors and K/V
codebooks to a safetensors file for `--kv-cache-dtype vecinfer_2bit`.

Example:
    python examples/features/vecinfer/calibrate_vecinfer.py \
        --model Qwen/Qwen3-8B --output qwen3-8b-vecinfer.safetensors

"""

import argparse

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from vllm.model_executor.layers.quantization.vecinfer.codec import (
    compute_smooth_factors,
    kmeans,
    transform_keys,
)
from vllm.model_executor.layers.quantization.vecinfer.config import (
    VecInferCalibration,
    VecInferConfig,
    VecInferLayerParams,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default="Salesforce/wikitext")
    parser.add_argument("--dataset-config", default="wikitext-103-raw-v1")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--codebook-tokens",
        type=int,
        default=8192,
        help="Tokens per layer kept for codebook training.",
    )
    parser.add_argument(
        "--kmeans-samples",
        type=int,
        default=262144,
        help="Sub-vectors per codebook used for k-means.",
    )
    parser.add_argument("--kmeans-iters", type=int, default=30)
    parser.add_argument("--sub-vector-dim", type=int, default=4)
    parser.add_argument("--codebook-bits", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def calibration_batches(tokenizer, args) -> list[torch.Tensor]:
    ds = load_dataset(args.dataset, args.dataset_config, split=args.split)
    ds = ds.shuffle(seed=args.seed)
    needed = args.num_samples * args.seq_len
    ids: list[int] = []
    for row in ds:
        text = row[args.text_field]
        if text.strip():
            ids.extend(tokenizer(text, add_special_tokens=False).input_ids)
        if len(ids) >= needed:
            break
    tokens = torch.tensor(ids[:needed]).view(args.num_samples, args.seq_len)
    return list(tokens.split(args.batch_size))


def layer_kv(cache: DynamicCache, i: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers"):
        return cache.layers[i].keys, cache.layers[i].values
    return cache.key_cache[i], cache.value_cache[i]


def sample_rows(x: torch.Tensor, n: int, gen: torch.Generator) -> torch.Tensor:
    if len(x) <= n:
        return x
    return x[torch.randperm(len(x), generator=gen, device=x.device)[:n]]


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    vq_config = VecInferConfig(args.sub_vector_dim, args.codebook_bits)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(
        args.device
    )
    text_config = model.config.get_text_config()
    num_layers = text_config.num_hidden_layers
    num_kv_heads = text_config.num_key_value_heads
    head_dim = getattr(text_config, "head_dim", None) or (
        text_config.hidden_size // text_config.num_attention_heads
    )
    vq_config.codes_per_head(head_dim)

    batches = calibration_batches(tokenizer, args)
    tokens_per_batch = args.codebook_tokens // len(batches) + 1
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    amax = [None] * num_layers
    keys = [[] for _ in range(num_layers)]
    values = [[] for _ in range(num_layers)]

    for step, batch in enumerate(batches):
        cache = DynamicCache()
        model(batch.to(args.device), past_key_values=cache, use_cache=True)
        for i in range(num_layers):
            k, v = layer_kv(cache, i)
            k = k.transpose(1, 2).flatten(0, 1)
            v = v.transpose(1, 2).flatten(0, 1)
            batch_amax = k.float().abs().amax(dim=0)
            amax[i] = batch_amax if amax[i] is None else amax[i].max(batch_amax)
            idx = sample_rows(
                torch.arange(len(k), device=args.device), tokens_per_batch, gen
            )
            keys[i].append(k[idx].float().cpu())
            values[i].append(v[idx].float().cpu())
        print(f"captured batch {step + 1}/{len(batches)}")

    layers = {}
    for i in range(num_layers):
        smooth = compute_smooth_factors(amax[i].unsqueeze(0))
        k_t = transform_keys(torch.cat(keys[i]).to(args.device), smooth)
        v = torch.cat(values[i]).to(args.device)
        k_sub = sample_rows(
            k_t.reshape(-1, vq_config.sub_vector_dim), args.kmeans_samples, gen
        )
        v_sub = sample_rows(
            v.reshape(-1, vq_config.sub_vector_dim), args.kmeans_samples, gen
        )
        layers[i] = VecInferLayerParams(
            k_smooth=smooth.cpu(),
            k_codebook=kmeans(
                k_sub, vq_config.num_centroids, args.kmeans_iters, args.seed
            ).cpu(),
            v_codebook=kmeans(
                v_sub, vq_config.num_centroids, args.kmeans_iters, args.seed
            ).cpu(),
        )
        print(f"trained codebooks for layer {i + 1}/{num_layers}")

    VecInferCalibration(
        config=vq_config,
        head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        layers=layers,
        model=args.model,
    ).save(args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
