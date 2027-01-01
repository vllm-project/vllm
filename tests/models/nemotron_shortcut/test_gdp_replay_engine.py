# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP replay with prefix caching through the whole engine, on a tiny
random-weight Nemotron Shortcut with an MTP head. The first turn decodes
across a Mamba block boundary, which saves its state there after sampling;
the second turn extends that conversation, so it hits the saved block and
prefills from it. Then a new prompt generates one token, and a fourth request
shares that prompt but its last tokens: it hits the first block, or with
`--prefix-match-unit` the third prompt's checkpoint inside the second block.
Two further turns exercise a 96-token suffix edit after chunked prefill.
All turns must decode as they do without prefix caching. Needs FlashInfer with
`gdp_conv_replay_decode` on B200 / B300."""

import random

import pytest
import torch

from tests.conftest import VllmRunner
from tests.models.nemotron_shortcut.utils import (
    make_config,
    realistic_weights,
    save_checkpoint_config,
    triton_compiles,
)
from tests.models.utils import check_logprobs_close
from vllm import RequestOutput, SamplingParams
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="gdp_conv_replay runs on sm_100a / sm_103a",
)

VOCAB = 32
DECODE_TOKENS = 48
PREFILL_BUDGET = 1024
# The first turn's prompt ends this many tokens before a block boundary, so
# its decode crosses it.
MARGIN = 8
# A prefix-cache hit unit finer than the Mamba block: a prompt's checkpoint
# lands MARGIN tokens before its end.
MATCH_UNIT = 2 * MARGIN
# The fourth request drops this many of the third prompt's last tokens. Under
# the MTP drafter a prefix-cache hash also covers the token after it, so a hit
# at the checkpoint needs that token too: fewer than MARGIN.
DROPPED = MARGIN // 2


def _mamba_block_size(worker) -> int:
    from vllm.v1.core.kv_cache_utils import is_mamba_group

    sizes = {
        group.block_size
        for group in worker.model_runner.kv_cache_config.kv_cache_groups
        if is_mamba_group(group)
    }
    assert len(sizes) == 1, sizes
    return sizes.pop()


def _launches(worker) -> tuple[dict[str, int], bool, torch.dtype]:
    """Verify graph capture and that serving reuses the warmup binaries."""
    from vllm.models.nemotron_shortcut.nvidia.gdp_replay import _plan_step_kernel
    from vllm.v1.worker.mamba_utils import precopy_mamba_align_fused_kernel
    from vllm.v1.worker.replayssm_utils import (
        _compact_replayssm_requests_kernel,
        _postprocess_replayssm_kernel,
    )

    replay = worker.model_runner.model_state._mamba_ctx.replayssm
    kernels = {
        "plan": _plan_step_kernel,
        "commit": _postprocess_replayssm_kernel,
        "copy": precopy_mamba_align_fused_kernel,
        "publish": _compact_replayssm_requests_kernel,
    }
    ran = {name: n for name, k in kernels.items() if (n := triton_compiles(k))}
    (dtype,) = {layer.kv_cache[1].dtype for layer in replay.mixers}
    return ran, replay.materialize.capture_failed, dtype


def _check_preemption(llm, prompts, params, uninterrupted):
    """Cancel one request and evict the published prefix of another in flight."""
    engine = llm.llm_engine
    assert engine.reset_prefix_cache()
    for name, prompt in [("resume", prompts[0]), ("cancel", prompts[2])]:
        engine.add_request(name, {"prompt_token_ids": prompt}, params.clone())

    # Both requests have crossed a block boundary and still have live history.
    crossed = set()
    while engine.has_unfinished_requests() and len(crossed) < 2:
        for out in engine.step():
            assert isinstance(out, RequestOutput) and not out.finished
            if len(out.outputs[0].token_ids) > MARGIN:
                crossed.add(out.request_id)
    assert crossed == {"resume", "cancel"}
    engine.abort_request(["cancel"])
    assert engine.reset_prefix_cache(reset_running_requests=True)
    completed = []
    while engine.has_unfinished_requests():
        for out in engine.step():
            assert isinstance(out, RequestOutput) and out.request_id == "resume"
            if out.finished:
                result = out.outputs[0]
                completed.append((result.token_ids, "", result.logprobs))
    assert len(completed) == 1
    check_logprobs_close(
        outputs_0_lst=[uninterrupted],
        outputs_1_lst=completed,
        name_0="uninterrupted",
        name_1="preempted",
    )
    assert engine.reset_prefix_cache()
    (fresh,) = llm.generate([{"prompt_token_ids": prompts[1]}], params)
    assert fresh.num_cached_tokens == 0


def _turns(
    path,
    prefix_caching: bool,
    prompts: list[list[int]] | None = None,
    prefix_match_unit: int | None = None,
    ssm_dtype: str = "auto",
):
    """The six requests, greedy and one after the other (so each finds the
    earlier ones' blocks cached), with their outputs, prompts and cached
    token counts, the Mamba block size, and the trackers' launches after
    start-up and after the requests. Without `prompts`, the first and third
    prompts end MARGIN tokens before a block boundary of the engine's Mamba
    block size, the second extends the first's conversation by 16, and the
    fourth keeps the third prompt but its last DROPPED tokens, then adds 32.
    The third generates one token: a request that fills an attention block
    drops the finer hits inside it, and here the attention block is the
    Mamba block."""
    with VllmRunner(
        str(path),
        trust_remote_code=True,  # the checkpoint's config is remote code
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        block_size=None,  # type: ignore[arg-type]  # the hybrid model picks it
        enable_chunked_prefill=True,
        max_num_batched_tokens=PREFILL_BUDGET,
        enable_prefix_caching=prefix_caching,
        prefix_match_unit=prefix_match_unit,
        use_replayssm=True,
        mamba_ssm_cache_dtype=ssm_dtype,
        moe_backend="triton",
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        limit_mm_per_prompt={"image": 0, "video": 0},
    ) as vllm:
        vllm.llm.apply_model(realistic_weights)
        (block_size,) = set(vllm.llm.collective_rpc(_mamba_block_size))
        (warm,) = vllm.llm.collective_rpc(_launches)
        rng = random.Random(0)

        def tokens(n: int) -> list[int]:
            # The last token id is the image token.
            return [rng.randrange(VOCAB - 1) for _ in range(n)]

        # A random end-of-sequence token must not cut the first turn short of
        # the boundary.
        def params(max_tokens: int) -> SamplingParams:
            return SamplingParams(
                temperature=0, max_tokens=max_tokens, logprobs=5, ignore_eos=True
            )

        def next_prompt(turn: int, earlier: list[list[int]]) -> list[int]:
            if turn == 1:
                return earlier[0] + list(outputs[0][0]) + tokens(16)
            if turn == 2:
                return tokens(2 * block_size - MARGIN)
            if turn == 3:
                return earlier[2][:-DROPPED] + tokens(32)
            if turn == 4:
                # GDP applies the edit lookback only on a resumed prefill.
                pages = PREFILL_BUDGET // block_size + 2
                return tokens(pages * block_size - MARGIN)
            return earlier[4][:-96] + tokens(32)

        if prompts is None:
            prompts = [tokens(2 * block_size - MARGIN)]
        outputs, cached = [], []
        for turn in range(6):
            if turn == len(prompts):
                prompts.append(next_prompt(turn, prompts))
            max_tokens = 1 if turn in (2, 4) else DECODE_TOKENS
            (out,) = vllm.llm.generate(
                [{"prompt_token_ids": prompts[turn]}], params(max_tokens)
            )
            completion = out.outputs[0]
            outputs.append((completion.token_ids, "", completion.logprobs))
            cached.append(out.num_cached_tokens or 0)
        if prefix_caching:
            _check_preemption(vllm.llm, prompts, params(DECODE_TOKENS), outputs[0])
        (served,) = vllm.llm.collective_rpc(_launches)
        return outputs, prompts, cached, block_size, (warm, served)


@pytest.mark.parametrize(
    "prefix_match_unit,ssm_dtype",
    [
        (None, "float16"),
        (MATCH_UNIT, "auto"),
        (None, "bfloat16"),
        (MATCH_UNIT, "float32"),
    ],
    ids=["block", "match_unit", "bf16", "fp32"],
)
def test_later_requests_prefill_from_the_states_the_first_saved(
    tmp_path, monkeypatch, prefix_match_unit: int | None, ssm_dtype: str
) -> None:
    pytest.importorskip("flashinfer.gdp_conv_replay_decode")
    # The skip check above initialized CUDA in this process.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # apply_model sends realistic_weights to the engine core by pickle.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    # No MoE layers in the target: router near-ties would flip experts
    # between the two runs. The MTP head's MoE only changes drafts.
    layers = ["linear_attention", "mlp", "full_attention", "mlp"]
    text = make_config(
        layer_types=layers * 2,
        vocab_size=VOCAB,
        hidden_size=1024,
        num_attention_heads=8,
        # More KV heads shrink the hybrid's block size towards the replay page.
        num_key_value_heads=8,
        head_dim=128,
        # The replay op's geometry.
        gdp_num_heads=8,
        gdp_num_groups=8,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        gdp_num_householder=3,
        gdp_conv_kernel=4,
        moe_intermediate_size=256,
        moe_latent_size=256,
        moe_shared_expert_intermediate_size=256,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
        num_nextn_predict_layers=1,
        mtp_use_repeated_layer=True,
    )
    save_checkpoint_config(tmp_path, text, image_token_id=VOCAB - 1)

    expected_dtype = torch.float16 if ssm_dtype == "auto" else getattr(torch, ssm_dtype)
    cached_turns, prompts, cached, block_size, launches = _turns(
        tmp_path, True, prefix_match_unit=prefix_match_unit, ssm_dtype=ssm_dtype
    )
    # Start-up's warmup steps compiled the plan, the migration and the publish and
    # captured the materialize launch; serving compiled nothing more.
    (names, capture_failed, dtype), served = launches
    assert dtype == expected_dtype
    assert {"copy", "commit", "plan", "publish"} <= set(names), names
    assert not capture_failed
    assert served == launches[0], launches
    # The same prompts: a greedy flip in the first turn must not change what
    # the later requests are compared on.
    baseline, _, uncached, _, launches = _turns(
        tmp_path, False, prompts, ssm_dtype=ssm_dtype
    )
    # Without prefix caching the runner only commits after sampling.
    (names, capture_failed, dtype), served = launches
    assert dtype == expected_dtype
    assert set(names) == {"commit", "plan"} and not capture_failed, launches
    assert served == launches[0], launches
    assert uncached == [0] * len(prompts)

    check_logprobs_close(
        outputs_0_lst=baseline,
        outputs_1_lst=cached_turns,
        name_0="no_prefix_caching",
        name_1="prefix_caching",
    )
    # The hit reaches past the first prompt: into the block its decode saved.
    assert cached[1] >= 2 * block_size > len(prompts[0]), (cached, block_size)
    # The fourth request hits the first block, or, hashed finer, the third
    # prompt's checkpoint inside the second.
    shared = len(prompts[2]) - MARGIN if prefix_match_unit else block_size
    assert cached[2:4] == [0, shared], (cached, block_size)
    # A resumed prefill saves an earlier checkpoint, up to 128 tokens
    # before the last eligible prompt hash and no earlier than the page.
    last_page = len(prompts[4]) // block_size * block_size
    expected = last_page
    if prefix_match_unit:
        tail = (len(prompts[4]) - 1) // prefix_match_unit * prefix_match_unit
        expected = max(last_page, tail - 128)
    assert cached[4:] == [0, expected], (cached, block_size)
