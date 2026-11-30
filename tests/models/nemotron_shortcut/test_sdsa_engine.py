# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA through the whole engine on a tiny random-weight Nemotron Shortcut, so
no checkpoint is needed: build, compile, the KV cache shared with GDP layers,
chunked prefill, CUDA graphs, TP2 and MTP. The sdsa/ tests check the selection."""

import random

import torch

from tests.conftest import VllmRunner
from tests.models.nemotron_shortcut.utils import (
    make_config,
    realistic_weights,
    save_checkpoint_config,
)
from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_marks
from vllm import SamplingParams

pytestmark = multi_gpu_marks(num_gpus=2)

K = 512  # each query attends to its Top-K keys
VOCAB = 32  # few tokens, so that random MTP drafts are often accepted
rng = random.Random(0)
# Two prompts of at most K tokens, and one of 3K tokens, prefilled in chunks.
# The last token id is the image token, so the prompts do not use it.
PROMPTS = [[rng.randrange(VOCAB - 1) for _ in range(n)] for n in (300, K - 8, 3000)]
# Decode context parallelism: two long prompts and a short one, then two that
# share the first one's prefix.
LONG = [[rng.randrange(VOCAB - 1) for _ in range(n)] for n in (3000, 2500, 300)]
SHARED = [
    LONG[0][:2560] + [rng.randrange(VOCAB - 1) for _ in range(n)] for n in (99, 120)
]


def save_tiny_checkpoint(path) -> None:
    """The model's config.json: 2 x (3 GDP layers, an attention layer), MTP."""
    # No MoE layers: router near-ties would flip experts between the two runs.
    layers = ["linear_attention"] * 3 + ["full_attention"]
    text = make_config(
        layer_types=layers * 2,
        vocab_size=VOCAB,
        hidden_size=1024,
        num_attention_heads=8,
        head_dim=256,
        # GDP's kernels take 64-dim heads and 128-dim keys.
        gdp_num_heads=8,
        gdp_num_groups=8,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        max_position_embeddings=4096,
        num_nextn_predict_layers=1,
        tie_word_embeddings=False,
    )
    save_checkpoint_config(path, text, image_token_id=VOCAB - 1)


def refit_weight_buckets(model: torch.nn.Module) -> None:
    """A validated sparse model accepts later buckets without indexer weights."""
    parameters = dict(model.named_parameters())
    indexer = next(name for name in parameters if ".indexer." in name)
    # A replicated norm's local tensor also has the full checkpoint shape at TP2.
    norm = next(name for name in parameters if name.endswith(".input_layernorm.weight"))
    for name in (indexer, norm):
        value = parameters[name].detach().clone()
        assert name in model.load_weights([(name, value)])
        torch.testing.assert_close(parameters[name], value, atol=0, rtol=0)
    assert model.load_weights([]) == set()


def run(path, index_topk, **kwargs) -> tuple[list, dict]:
    """Greedy outputs for PROMPTS at TP2, with SDSA (`index_topk`) or full
    attention (None), and the engine's metrics."""
    generate = kwargs.pop("generate", None)  # outputs of other prompts
    with VllmRunner(
        str(path),
        trust_remote_code=True,  # the checkpoint's config is remote code
        load_format="dummy",
        skip_tokenizer_init=True,
        hf_overrides={"text_config": {"index_topk": index_topk}},
        tensor_parallel_size=2,
        dtype="bfloat16",
        max_model_len=4096,
        block_size=None,  # the hybrid model picks it
        enable_chunked_prefill=True,
        max_num_batched_tokens=512,
        limit_mm_per_prompt={"image": 0, "video": 0},
        disable_log_stats=False,
        **kwargs,
    ) as vllm:
        vllm.llm.apply_model(realistic_weights)
        if index_topk is not None:
            vllm.llm.apply_model(refit_weight_buckets)
        if generate is not None:
            return generate(vllm.llm), {m.name: m for m in vllm.llm.get_metrics()}
        params = SamplingParams(
            temperature=0, max_tokens=256, logprobs=5, prompt_logprobs=0
        )
        outputs = vllm.llm.generate([{"prompt_token_ids": p} for p in PROMPTS], params)
        return outputs, {m.name: m for m in vllm.llm.get_metrics()}


def prompt_logprobs(output) -> torch.Tensor:
    """Entry i is the log prob of prompt token i + 1, which sees i + 1 keys."""
    tokens, steps = output.prompt_token_ids[1:], output.prompt_logprobs[1:]
    return torch.tensor([step[token].logprob for token, step in zip(tokens, steps)])


def test_sdsa_engine(tmp_path, monkeypatch) -> None:
    """Up to K keys SDSA keeps every key, so it scores the prompts as full
    attention does, within 0.05 (the kernels differ; measured at most 0.03).
    Past K it attends to K keys, so the long prompt's scores move away, by 0.03
    on average (measured 0.06). MTP drafts do not change greedy decoding, so
    SDSA with drafts picks full attention's tokens on the short prompts, and
    some drafts are accepted."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # apply_model sends realistic_weights to the workers by pickle.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    save_tiny_checkpoint(tmp_path)

    mtp = {"method": "mtp", "num_speculative_tokens": 2}
    sdsa, metrics = run(tmp_path, K, speculative_config=mtp)
    full, _ = run(tmp_path, None)

    for sdsa_prompt, full_prompt in zip(sdsa, full):
        difference = prompt_logprobs(sdsa_prompt) - prompt_logprobs(full_prompt)
        assert difference[:K].abs().max() < 0.05
    difference = prompt_logprobs(sdsa[-1]) - prompt_logprobs(full[-1])
    assert difference[K:].abs().mean() > 0.03
    check_logprobs_close(
        outputs_0_lst=[
            (o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in sdsa[:2]
        ],
        outputs_1_lst=[
            (o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in full[:2]
        ],
        name_0="sdsa_mtp",
        name_1="full",
    )
    assert metrics["vllm:spec_decode_num_accepted_tokens"].value > 0


def long_then_shared(llm) -> list:
    """Greedy outputs of LONG (chunked; prompt logprobs, prefill rows, for all
    but the first: a request with them reads no cache), then of SHARED, which
    hit the first one's cached prefix and prefill in one step past the prefill
    gather's capacity under DCP (so as one-row decodes)."""
    greedy = dict(temperature=0, max_tokens=48, logprobs=1)
    params = [SamplingParams(**greedy)]
    params += [SamplingParams(**greedy, prompt_logprobs=0) for _ in range(2)]
    outputs = llm.generate([{"prompt_token_ids": p} for p in LONG], params)
    shared = [{"prompt_token_ids": p} for p in SHARED]
    return outputs + llm.generate(shared, SamplingParams(**greedy))


def run_dcp(path, dcp: int) -> tuple[list, dict]:
    """long_then_shared over `dcp` DCP ranks, with MTP, FULL decode CUDA
    graphs and prefix caching."""
    return run(
        path,
        K,
        generate=long_then_shared,
        decode_context_parallel_size=dcp,
        max_num_seqs=4,
        enable_prefix_caching=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        # Decode steps of 1 to 4 requests verifying 2 drafts each.
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [3, 6, 9, 12],
        },
        kernel_config={"enable_jit_warmup": True},  # as served
    )


def test_sdsa_engine_dcp(tmp_path, monkeypatch) -> None:
    """Two DCP ranks match tensor parallelism alone. Under DCP a decode row's
    attention is each rank's over its keys, a BF16 partial merged by LSE in
    FP32, so a decode logprob moves by a few BF16 roundings through the layers:
    within 0.1, 0.02 on average, on the tokens both greedy runs agree on (they
    may part after a near-tie). Prefill rows attend over the context gathered
    from the ranks as TP does: their logprobs move only where the batches do
    (MTP acceptance), within the 0.05 of a kernel change. Both runs hit the
    prefix cache and accept drafts."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    save_tiny_checkpoint(tmp_path)
    tp, tp_metrics = run_dcp(tmp_path, 1)
    dcp, dcp_metrics = run_dcp(tmp_path, 2)

    errors, generated = [], 0
    for x, y in zip(tp, dcp):
        x, y = x.outputs[0], y.outputs[0]
        generated += len(x.token_ids)
        for i, (u, v) in enumerate(zip(x.token_ids, y.token_ids)):
            if u != v:
                break
            errors.append(abs(x.logprobs[i][u].logprob - y.logprobs[i][v].logprob))
    error = torch.tensor(errors + [0.0])  # a 0 keeps max() defined
    # Prompt logprobs of the second and third prompts (the first has none).
    pairs = zip(tp[1:3], dcp[1:3])
    prompt = torch.cat(
        [(prompt_logprobs(x) - prompt_logprobs(y)).abs() for x, y in pairs]
    )
    print(
        f"DCP vs TP: {len(errors)} of {generated} generated tokens agree; their "
        f"logprob error max {error.max():.4f} mean {error[:-1].mean():.4f}; "
        f"prompt logprob error max {prompt.max():.4f} mean {prompt.mean():.4f}"
    )
    for name, metrics in (("TP", tp_metrics), ("TP + DCP", dcp_metrics)):
        hits = metrics["vllm:prefix_cache_hits"].value
        accepted = metrics["vllm:spec_decode_num_accepted_tokens"].value
        print(f"{name}: {hits} prefix cache hit tokens, {accepted} accepted drafts")
    assert 2 * len(errors) >= generated
    assert error.max() < 0.1 and error[:-1].mean() < 0.02
    assert prompt.max() < 0.05
    for metrics in (tp_metrics, dcp_metrics):
        assert metrics["vllm:prefix_cache_hits"].value > 0
        assert metrics["vllm:spec_decode_num_accepted_tokens"].value > 0
