# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA through the whole engine on a tiny random-weight Nemotron Shortcut, so
no checkpoint is needed: build, compile, the KV cache shared with GDP layers,
chunked prefill, CUDA graphs, TP2, MTP, and decode context parallelism with
BF16 and NVFP4 K/V. The sdsa/ tests check the selection."""

import random
from copy import deepcopy

import pytest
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
from vllm.config import set_current_vllm_config
from vllm.model_executor.model_loader.reload import finish_reload, start_reload
from vllm.models.nemotron_shortcut.nvidia import gdp_front
from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import SdsaAttentionImpl
from vllm.models.nemotron_shortcut.nvidia.sdsa.flashinfer_ops import (
    has_nvfp4_kv_conversion,
)

pytestmark = multi_gpu_marks(num_gpus=2)

K = 512  # each query attends to its Top-K keys
VOCAB = 32  # few tokens, so that random MTP drafts are often accepted
rng = random.Random(0)
# Two prompts of at most K tokens, and one of 3K tokens, prefilled in chunks.
# The last token id is the image token, so the prompts do not use it.
PROMPTS = [[rng.randrange(VOCAB - 1) for _ in range(n)] for n in (300, K - 8, 3000)]
# Decode context parallelism: two long prompts and a short one, two that extend
# the first one (as a next turn does), and more past K tokens. By default the
# prefix cache keeps the GDP layers' state only where a request is expected to
# resume, such as the last block boundary of a prompt, not at every block.
LONG = [[rng.randrange(VOCAB - 1) for _ in range(n)] for n in (3000, 2500, 300)]
SHARED = [LONG[0] + [rng.randrange(VOCAB - 1) for _ in range(n)] for n in (99, 120)]
MORE = [
    [rng.randrange(VOCAB - 1) for _ in range(rng.randrange(K, 3 * K))]
    for _ in range(12)
]


def save_tiny_checkpoint(path, **text) -> None:
    """The model's config.json: 2 x (3 GDP layers, an attention layer), MTP,
    and `text` config fields."""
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
        **text,
    )
    save_checkpoint_config(path, text, image_token_id=VOCAB - 1)


def refit_weight_buckets(worker) -> None:
    """Dummy-start sessions and later plain refits accept partial buckets."""
    with set_current_vllm_config(worker.vllm_config):
        model = worker.get_model()
        parameters = dict(model.named_parameters())
        indexer = next(name for name in parameters if ".indexer." in name)
        # A replicated norm's local tensor also has the full checkpoint shape at TP2.
        norm = next(
            name for name in parameters if name.endswith(".input_layernorm.weight")
        )
        start_reload(model)
        for name in (norm, indexer):
            value = parameters[name].detach().clone()
            assert name in model.load_weights([(name, value)])
            torch.testing.assert_close(parameters[name], value, atol=0, rtol=0)
        assert model.load_weights([]) == set()
        finish_reload(model, worker.model_config, worker.device)
        # Outside a session, the indexer validates the model for later buckets.
        for name in (indexer, norm):
            value = parameters[name].detach().clone()
            assert name in model.load_weights([(name, value)])
            torch.testing.assert_close(parameters[name], value, atol=0, rtol=0)
        assert model.load_weights([]) == set()


def sdsa_decode_paths(model: torch.nn.Module) -> list[tuple[bool, bool, int]]:
    """Each SDSA layer's decode path on this worker: NVFP4 K/V; their decode
    from the cache (on wherever K/V are NVFP4); and the attention requests per
    decode row under DCP (0 without DCP; 1 takes the decode from the cache)."""
    paths = []
    for module in model.modules():
        impl = getattr(module, "impl", None)
        if isinstance(impl, SdsaAttentionImpl):
            requests = getattr(impl, "dcp_requests_per_token", 0)
            paths.append((impl.nvfp4_kv, impl.nvfp4_native, requests))
    return paths


def gdp_front_counters(worker) -> dict:
    """This worker's GDP front-end fusion counters ('calls': fused launches)."""
    return dict(gdp_front.STATS)


def run(path, index_topk, **kwargs) -> tuple[list, dict]:
    """Greedy outputs for PROMPTS at TP2 (by default), with SDSA (`index_topk`)
    or full attention (None), and the engine's metrics."""
    generate = kwargs.pop("generate", None)  # outputs of other prompts
    tensor_parallel_size = kwargs.pop("tensor_parallel_size", 2)
    with VllmRunner(
        str(path),
        trust_remote_code=True,  # the checkpoint's config is remote code
        load_format="dummy",
        skip_tokenizer_init=True,
        hf_overrides={"text_config": {"index_topk": index_topk}},
        tensor_parallel_size=tensor_parallel_size,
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
            vllm.llm.collective_rpc(refit_weight_buckets)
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
    # Prompt 0's GDP in_proj GEMM rounds one way at its own 300 rows and another
    # when Inductor pads the 2316 columns per rank (a timing choice in each
    # compile) or when prompt 1's first block joins its step (out of process,
    # a matter of when the engine core sees prompt 1). Both engines pad every
    # eligible matmul, which also keeps the fused GDP front path engaged, and
    # run the engine core in process.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    padded = {"inductor_compile_config": {"force_shape_pad": True}}
    save_tiny_checkpoint(tmp_path)

    # The two engines must batch the prompts alike: the random-weight model
    # amplifies batch-dependent rounding past the tolerance. With prefix
    # caching, prefill chunks end at the Mamba blocks, whose size differs
    # between the SDSA model (block-outer KV cache) and the full attention
    # one; and how requests share a step depends on when they arrive.
    alike = {"enable_prefix_caching": False, "max_num_seqs": 1}
    mtp = {"method": "mtp", "num_speculative_tokens": 2}
    sdsa, metrics = run(
        tmp_path, K, speculative_config=mtp, compilation_config=padded, **alike
    )
    full, _ = run(tmp_path, None, compilation_config=padded, **alike)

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


def test_adaptive_verification_keeps_greedy_tokens(tmp_path, monkeypatch) -> None:
    """Adaptive verification sizes each request's drafts on the device, and
    draft early exit stops drafting inside the draft decode CUDA graph: SDSA
    and GDP verify windows of 1 to 3 tokens a request in FULL decode graphs,
    and greedy decoding picks fixed-size verification's tokens."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN", "512")
    save_tiny_checkpoint(tmp_path)
    mtp = {
        "method": "mtp",
        "num_speculative_tokens": 2,
        "use_local_argmax_reduction": False,
    }
    adaptive = {"enable_adaptive_verification": True, "draft_early_exit": True}
    graphs = {"cudagraph_mode": "FULL_AND_PIECEWISE"}
    (fixed, _), (varlen, metrics) = (
        run(
            tmp_path,
            K,
            speculative_config=config,
            compilation_config=graphs,
            max_num_seqs=4,
            # Under TP, draft early exit's symmetric memory all-gather buffer
            # holds the draft logits, less than the tiny model's hidden states.
            tensor_parallel_size=1,
        )
        for config in (mtp, {**mtp, **adaptive})
    )
    fixed, varlen = (
        [(o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in outputs]
        for outputs in (fixed, varlen)
    )
    check_logprobs_close(
        outputs_0_lst=fixed, outputs_1_lst=varlen, name_0="fixed", name_1="adaptive"
    )
    # Adaptive verification verified some drafts, but not all of them.
    drafts = metrics["vllm:spec_decode_num_drafts"].value
    verified = metrics["vllm:spec_decode_num_verified_tokens"].value
    assert metrics["vllm:spec_decode_num_accepted_tokens"].value > 0
    assert 0 < verified < 2 * drafts, (verified, drafts)


def long_then_shared(llm) -> list:
    """LONG[1] alone for one token, for its prompt logprobs (prefill rows:
    alone, its chunks are the same in every run); then 8 greedy tokens of each
    of LONG[0], LONG[2] and MORE (chunked prefill, decode); then of SHARED,
    which both hit LONG[0]'s cached prompt and prefill side by side past the
    prefill gather's capacity under DCP (so in two gather rounds)."""
    alone = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0)
    outputs = llm.generate([{"prompt_token_ids": LONG[1]}], alone)
    greedy = SamplingParams(temperature=0, max_tokens=8, logprobs=1)
    for prompts in ([LONG[0], LONG[2], *MORE], SHARED):
        outputs += llm.generate([{"prompt_token_ids": p} for p in prompts], greedy)
    return outputs


# Inductor's matmul padding, the same in every engine of a run: forced pads the
# GDP in_proj's 2316 columns per rank to 2320, whose rows take the fused GDP
# front end; disabled keeps 2316, whose rows take the unfused path. Left to
# Inductor's timing in each compile, two engines could take different paths.
SHAPE_PADDING = {
    "forced": {"force_shape_pad": True},
    "disabled": {"shape_padding": False},
}


def run_dcp(
    path, dcp: int, kv_cache_dtype: str, padding: str
) -> tuple[list, dict, list]:
    """long_then_shared over `dcp` DCP ranks on `kv_cache_dtype` K/V, with
    MTP, FULL decode CUDA graphs, prefix caching and SHAPE_PADDING[padding];
    and each worker's SDSA decode paths after it. Every worker launches the
    fused GDP front end with padding forced, and never with it disabled."""

    def generate(llm) -> tuple[list, list, list]:
        outputs = long_then_shared(llm)
        paths = llm.apply_model(sdsa_decode_paths)
        return outputs, paths, llm.collective_rpc(gdp_front_counters)

    (outputs, paths, counters), metrics = run(
        path,
        K,
        generate=generate,
        decode_context_parallel_size=dcp,
        kv_cache_dtype=kv_cache_dtype,
        max_num_seqs=4,
        enable_prefix_caching=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        # Decode steps of 1 to 4 requests verifying 2 drafts each.
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [3, 6, 9, 12],
            "inductor_compile_config": SHAPE_PADDING[padding],
        },
        kernel_config={"enable_jit_warmup": True},  # as served
    )
    calls = [stats.get("calls", 0) for stats in counters]
    if padding == "forced":
        assert all(n > 0 for n in calls), counters
    else:
        assert not any(calls), counters
    return outputs, metrics, paths


def logprob_errors(a: list, b: list) -> tuple[torch.Tensor, torch.Tensor, list]:
    """Two runs' |logprob| differences: on the prompt prefilled alone, and on
    the other requests' greedy tokens up to their first different token; and
    how many of each request's tokens agree."""
    prompt = (prompt_logprobs(a[0]) - prompt_logprobs(b[0])).abs()
    decode, agree = [], []
    for x, y in zip(a[1:], b[1:]):
        x, y = x.outputs[0], y.outputs[0]
        same = 0
        for u, v, p, q in zip(x.token_ids, y.token_ids, x.logprobs, y.logprobs):
            if u != v:
                break
            decode.append(abs(p[u].logprob - q[v].logprob))
            same += 1
        agree.append(same)
    return prompt, torch.tensor(decode or [0.0]), agree


# Past twice the floor, the largest and the mean |logprob| difference of DCP's
# decode rows from TP's on the greedy tokens both runs agree on; and at least
# 1 / n of the greedy tokens agree.
DCP_DECODE_BOUNDS = {"auto": (0.1, 0.02, 2), "nvfp4": (0.1, 0.02, 2)}


@pytest.mark.parametrize(
    "kv_cache_dtype",
    [
        "auto",
        pytest.param(
            "nvfp4",
            marks=pytest.mark.skipif(
                not has_nvfp4_kv_conversion(),
                reason="needs FlashInfer's NVFP4 K/V conversion by key position",
            ),
        ),
    ],
    ids=["bf16", "nvfp4"],
)
@pytest.mark.parametrize("padding", list(SHAPE_PADDING))
def test_sdsa_engine_dcp(tmp_path, monkeypatch, kv_cache_dtype, padding) -> None:
    """Two DCP ranks against tensor parallelism alone, bounded by two runs
    without DCP (the floor). The dense prefill selector and the union prefill
    core keep prefill selections the same run to run, under DCP as without
    (the fused selector samples its thresholds at random per step, and the
    token core's rows can differ run to run, as measured without DCP). Prefill
    rows attend over the context gathered from the ranks as TP's do, so a
    prompt prefilled alone matches TP's rows bit for bit given the same
    compiled kernels. The engines compile the model separately (the repeat
    run loads the first run's compiled graphs), so every engine of a case
    takes the same matmul padding, with the fused GDP front end (forced) and
    with the unfused path (disabled). Prefill rows keep the decode rows'
    bound: 0.1 past twice the floor (0.002 on average). The layer tests check
    the gather itself.
    Decode rows merge each rank's BF16 partial output by LSE in FP32: their
    logprobs also move by a few BF16 roundings through the layers, at most
    0.1 (0.02 on average) past twice the floor, on the greedy tokens both runs
    agree on: at least half of them. A near-tie parts two runs for the rest of
    a request, so each request takes a few tokens. Both runs hit the prefix
    cache and accept drafts.
    NVFP4 K/V take the same steps through the same collectives: the FP8 query
    is gathered, each rank's decode rows attend with every head straight from
    its NVFP4 cache, and the ranks merge by LSE, in FULL decode CUDA graphs
    with MTP. Only the token prefill core reads NVFP4 K/V, so the floor holds
    its run-to-run differences. Each rank rounds P to E4M3 against the running
    maxima of its own keys (BF16 K/V: to BF16), yet its decode rows stay within
    the BF16 bounds: 0.1 (0.02 on average) past twice the floor, with at least
    half of the greedy tokens agreeing. After the runs every worker's SDSA
    layers still decode NVFP4 K/V from the cache, under DCP with every head of
    a row in one request."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    nvfp4 = kv_cache_dtype == "nvfp4"
    core = "token" if nvfp4 else "union"
    save_tiny_checkpoint(tmp_path, sdsa_prefill_fused=False, sdsa_prefill_core=core)
    tp, tp_metrics, tp_paths = run_dcp(tmp_path, 1, kv_cache_dtype, padding)
    repeat, _, _ = run_dcp(tmp_path, 1, kv_cache_dtype, padding)
    dcp, dcp_metrics, dcp_paths = run_dcp(tmp_path, 2, kv_cache_dtype, padding)

    for name, paths, requests in (("TP", tp_paths, 0), ("TP + DCP", dcp_paths, 1)):
        layers = [layer for worker in paths for layer in worker]
        print(f"{name}: {len(layers)} SDSA layers, decode paths {set(layers)}")
        assert layers and set(layers) == {(nvfp4, nvfp4, requests)}
    generated = sum(len(o.outputs[0].token_ids) for o in tp[1:])
    errors = {
        "TP vs TP": logprob_errors(tp, repeat),
        "DCP vs TP": logprob_errors(tp, dcp),
    }
    for name, (prompt, decode, agree) in errors.items():
        print(
            f"{name}: prompt logprob |error| max {prompt.max():.2e} mean "
            f"{prompt.mean():.2e} ({len(prompt)} prefill rows); {sum(agree)} of "
            f"{generated} greedy tokens agree {agree}, their logprob |error| max "
            f"{decode.max():.4f} mean {decode.mean():.4f}"
        )
    for name, metrics in (("TP", tp_metrics), ("TP + DCP", dcp_metrics)):
        hits = metrics["vllm:prefix_cache_hits"].value
        accepted = metrics["vllm:spec_decode_num_accepted_tokens"].value
        print(f"{name}: {hits} prefix cache hit tokens, {accepted} accepted drafts")
        assert hits > 0 and accepted > 0
    max_error, mean_error, parts = DCP_DECODE_BOUNDS[kv_cache_dtype]
    (floor_prompt, floor_decode, _), (prompt, decode, agree) = errors.values()
    assert prompt.max() <= 2 * floor_prompt.max() + 0.1
    assert prompt.mean() <= 2 * floor_prompt.mean() + 0.002
    assert parts * sum(agree) >= generated
    assert decode.max() <= 2 * floor_decode.max() + max_error
    assert decode.mean() <= 2 * floor_decode.mean() + mean_error


def test_mtp_index_sharing_preserves_target_outputs(tmp_path, monkeypatch) -> None:
    """Compiled MTP reuses selections across chunked prefill and verification."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    text = make_config(
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        vocab_size=VOCAB,
        hidden_size=1024,
        num_attention_heads=8,
        head_dim=256,
        gdp_num_heads=8,
        gdp_num_groups=8,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        max_position_embeddings=4096,
        num_nextn_predict_layers=1,
        mtp_use_repeated_layer=True,
        tie_word_embeddings=False,
    )
    outputs = []
    for sharing, include_drafts in ((False, None), (True, False), (True, None)):
        case_text = deepcopy(text)
        if include_drafts is not None:
            case_text.sdsa_mtp_include_draft_tokens = include_drafts
        save_checkpoint_config(tmp_path, case_text, image_token_id=VOCAB - 1)
        output, metrics = run(
            tmp_path,
            K,
            speculative_config={
                "method": "mtp",
                "num_speculative_tokens": 3,
                "index_share_for_mtp_iteration": sharing,
            },
        )
        outputs.append(
            [(o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in output]
        )
        assert metrics["vllm:spec_decode_num_accepted_tokens"].value > 0
    for name, output in zip(
        ("frozen selections", "default draft-token inclusion"), outputs[1:]
    ):
        check_logprobs_close(
            outputs_0_lst=outputs[0],
            outputs_1_lst=output,
            name_0="fresh MTP selections",
            name_1=name,
        )
