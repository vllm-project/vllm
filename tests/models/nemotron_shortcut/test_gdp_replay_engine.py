# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP replay with prefix caching through the whole engine, on a tiny
random-weight Nemotron Shortcut with an MTP head. The first turn decodes
across a Mamba block boundary, which saves its state there after sampling;
the second turn extends that conversation, so it hits the saved block and
prefills from it. Then a new prompt generates one token, and a fourth request
shares that prompt but its last tokens: it hits the first block, or with
`--prefix-match-unit` the third prompt's checkpoint inside the second block.
All four must decode as they do without prefix caching. Needs FlashInfer with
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
from vllm import SamplingParams
from vllm.config import KVTransferConfig
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Counter

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="gdp_conv_replay runs on sm_100a / sm_103a",
)

VOCAB = 32
DECODE_TOKENS = 48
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


# GDP replay's kernels, by the name the assertions use.
_KERNELS = {
    "plan": "_plan_step_kernel",
    "commit": "_commit_sampled_kernel",
    "publish": "_commit_publish_kernel",
    "migrate": "_migrate_select_kernel",
    "copy": "_migrate_copy_kernel",
}


def _launches(worker) -> tuple[dict[str, int], bool]:
    """The binaries Triton built for each GDP replay kernel that ran, and
    whether capturing the publish's materialize launch failed."""
    from vllm.models.nemotron_shortcut.nvidia import gdp_replay

    context = worker.model_runner.compilation_config.static_forward_context
    managers = {
        id(layer.state_manager): layer.state_manager
        for layer in context.values()
        if getattr(layer, "state_manager", None) is not None
    }
    (trackers,) = managers.values()
    compiles = {
        name: triton_compiles(getattr(gdp_replay, kernel))
        for name, kernel in _KERNELS.items()
    }
    ran = {name: count for name, count in compiles.items() if count}
    return ran, trackers._materialize_graph is False


def _turns(
    path,
    prefix_caching: bool,
    prompts: list[list[int]] | None = None,
    prefix_match_unit: int | None = None,
):
    """The four requests, greedy and one after the other (so each finds the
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
        enable_prefix_caching=prefix_caching,
        prefix_match_unit=prefix_match_unit,
        use_replayssm=True,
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
            return earlier[2][:-DROPPED] + tokens(32)

        if prompts is None:
            prompts = [tokens(2 * block_size - MARGIN)]
        outputs, cached = [], []
        for turn in range(4):
            if turn == len(prompts):
                prompts.append(next_prompt(turn, prompts))
            max_tokens = 1 if turn == 2 else DECODE_TOKENS
            (out,) = vllm.llm.generate(
                [{"prompt_token_ids": prompts[turn]}], params(max_tokens)
            )
            completion = out.outputs[0]
            outputs.append((completion.token_ids, "", completion.logprobs))
            cached.append(out.num_cached_tokens or 0)
        (served,) = vllm.llm.collective_rpc(_launches)
        return outputs, prompts, cached, block_size, (warm, served)


def _save_checkpoint(path) -> None:
    """The tiny checkpoint every test here serves."""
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
    save_checkpoint_config(path, text, image_token_id=VOCAB - 1)


@pytest.mark.parametrize(
    "prefix_match_unit", [None, MATCH_UNIT], ids=["block", "match_unit"]
)
def test_later_requests_prefill_from_the_states_the_first_saved(
    tmp_path, monkeypatch, prefix_match_unit: int | None
) -> None:
    pytest.importorskip("flashinfer.gdp_conv_replay_decode")
    # The skip check above initialized CUDA in this process.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # apply_model sends realistic_weights to the engine core by pickle.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    _save_checkpoint(tmp_path)

    cached_turns, prompts, cached, block_size, launches = _turns(
        tmp_path, True, prefix_match_unit=prefix_match_unit
    )
    # Start-up's warmup steps compiled the plan, the migration and the publish and
    # captured the materialize launch; serving compiled nothing more.
    (names, capture_failed), served = launches
    assert {"copy", "migrate", "plan", "publish"} <= set(names), names
    assert not capture_failed
    assert served == launches[0], launches
    # The same prompts: a greedy flip in the first turn must not change what
    # the later requests are compared on.
    baseline, _, uncached, _, launches = _turns(tmp_path, False, prompts)
    # Without prefix caching the runner only commits after sampling.
    (names, capture_failed), served = launches
    assert set(names) == {"commit", "plan"} and not capture_failed, launches
    assert served == launches[0], launches
    assert uncached == [0, 0, 0, 0]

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
    assert cached[2:] == [0, shared], (cached, block_size)


def test_a_finished_decode_state_resumes_from_cpu(tmp_path, monkeypatch) -> None:
    """With the offloading connector storing finished decode states, a second
    turn that misses the GPU prefix cache reloads, from CPU, the block the
    first turn's decode published, and decodes as the same turn does with
    nothing cached."""
    pytest.importorskip("flashinfer.gdp_conv_replay_decode")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    _save_checkpoint(tmp_path)
    transfer = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 1 << 30,
            "offload_prompt_only": False,
        },
    )
    with VllmRunner(
        str(tmp_path),
        trust_remote_code=True,
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        block_size=None,  # type: ignore[arg-type]
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        use_replayssm=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        # A KV consumer accepts image embeddings unless it is text-only.
        language_model_only=True,
        kv_transfer_config=transfer,
        disable_log_stats=False,
    ) as vllm:
        llm = vllm.llm
        llm.apply_model(realistic_weights)
        (block_size,) = set(llm.collective_rpc(_mamba_block_size))
        rng = random.Random(0)
        prompt = [rng.randrange(VOCAB - 1) for _ in range(2 * block_size - MARGIN)]

        def generate(ids: list[int], max_tokens: int = DECODE_TOKENS):
            params = SamplingParams(
                temperature=0, max_tokens=max_tokens, logprobs=5, ignore_eos=True
            )
            (out,) = llm.generate([{"prompt_token_ids": ids}], params)
            return out

        def reset(connector: bool) -> None:
            # Fails while the connector's stores still hold GPU blocks; a
            # step lets them finish.
            for _ in range(100):
                if llm.reset_prefix_cache(reset_connector=connector):
                    return
                generate([0], max_tokens=1)
            raise AssertionError("the prefix cache did not reset")

        def external_hits() -> float:
            return sum(
                metric.value
                for metric in llm.get_metrics()
                if isinstance(metric, Counter)
                and metric.name.removesuffix("_total")
                == "vllm:external_prefix_cache_hits"
            )

        first = generate(prompt)
        reset(connector=False)
        second = [*prompt, *first.outputs[0].token_ids, *prompt[:16]]
        before = external_hits()
        from_cpu = generate(second)
        reloaded = external_hits() - before
        reset(connector=True)
        cold = generate(second)

    # The reload reaches past the first prompt: into the block its decode saved.
    assert from_cpu.num_cached_tokens == reloaded >= 2 * block_size > len(prompt)
    assert not cold.num_cached_tokens
    check_logprobs_close(
        outputs_0_lst=[_completion(cold)],
        outputs_1_lst=[_completion(from_cpu)],
        name_0="nothing_cached",
        name_1="cpu_offload",
    )


def _completion(out) -> tuple:
    completion = out.outputs[0]
    return completion.token_ids, "", completion.logprobs
