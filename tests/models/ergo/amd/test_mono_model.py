# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Ergo mono decode through the whole engine: the four-layer Ergo of
`mono_reference` (the dense layer 0, MoE layers 1-3) on random real-shape
weights at TP8 on CDNA4, served by `vllm_runner` with `--monokernel` on and
off, FULL decode CUDA graphs, the recipe's KV cache (fp8, the sliding-window
layers bf16). Greedy decodes of the same prompts must agree.

`test_mono_layers.py` checks one step of `ErgoModel.forward` against the stock
layers; this runs what the engine runs around it: the model state, the
captured graphs and their replays, the KV cache the launch writes and the
attention backend reads at later steps, and the sampler.
"""

import json

import pytest
import torch

from tests.models.ergo.amd import mono_reference as M
from tests.models.utils import check_logprobs_close
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

TP = 8
LOAD_FORMAT = "ergo_mono_random"
STEPS = 8  # decode tokens a request
# wide enough that a token parted at a near-tie routing flip (MXFP8 vs BF16
# activations) is still among the other decode's top tokens
NUM_LOGPROBS = 20


@register_model_loader(LOAD_FORMAT)
class RandomWeightLoader(DummyModelLoader):
    """Dummy loading with every weight in the checkpoint's ranges
    (`mono_reference._fill`), before post-load processing: plain dummy weights
    leave the MXFP4 scales at random E8M0 codes."""

    def load_weights(self, model, model_config) -> None:
        from vllm.distributed import get_tensor_model_parallel_rank

        super().load_weights(model, model_config)
        rank = get_tensor_model_parallel_rank()
        for name, p in model.named_parameters():
            M._fill(name, p.data, rank)


class MonoProbe:
    """Worker extension: the mono state of this rank's model."""

    def mono_state(self):
        model = self.model_runner.model  # ty: ignore[missing-attribute]
        mono = model.model.mono
        if mono is None:
            return None
        return {"widths": list(mono.widths), "epoch": int(mono.epoch[0])}


def _decode(vllm_runner, model_dir, mono: bool, batches):
    """Greedy decodes of each batch of prompts on one engine -> (each batch's
    outputs, each rank's launch epoch moved by each batch: None without the
    launch)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    with vllm_runner(
        str(model_dir),
        tensor_parallel_size=TP,
        enable_expert_parallel=True,
        load_format=LOAD_FORMAT,
        skip_tokenizer_init=True,
        worker_extension_cls=f"{__name__}.MonoProbe",
        moe_backend="aiter",
        monokernel=mono,
        kv_cache_dtype="fp8",
        kv_cache_dtype_skip_layers=["sliding_window"],
        block_size=M.KV_BLOCK,
        max_model_len=M.CONFIG["max_position_embeddings"],
        max_num_seqs=8,
        enable_prefix_caching=False,
        compilation_config={
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "decode_cudagraph_capture_request_sizes": [1, 2, 8],
        },
        gpu_memory_utilization=0.5,
    ) as runner:
        params = SamplingParams(
            temperature=0.0,
            max_tokens=STEPS,
            ignore_eos=True,
            logprobs=NUM_LOGPROBS,
            detokenize=False,
        )
        outs, moved = [], []
        for prompts in batches:
            before = runner.llm.collective_rpc("mono_state")
            got = runner.llm.generate(
                [TokensPrompt(prompt_token_ids=p) for p in prompts], params
            )
            after = runner.llm.collective_rpc("mono_state")
            outs.append(
                [(list(o.outputs[0].token_ids), "", o.outputs[0].logprobs) for o in got]
            )
            moved.append(
                [
                    None if a is None else (a["widths"], a["epoch"] - b["epoch"])
                    for a, b in zip(after, before)
                ]
            )
        if mono:
            # the launch keeps weights it derived at load: a reload is refused
            with pytest.raises(Exception, match="reloading or updating"):
                runner.llm.collective_rpc("reload_weights")
    return outs, moved


@pytest.mark.skipif(not M.on_gfx950(), reason="the launch targets gfx950")
def test_mono_decode_matches_the_model(vllm_runner, monkeypatch, tmp_path):
    """One request whose prompt fits a served width (its prefill is not a FULL
    capture and must run the stock layers), then a batch of 8."""
    if torch.accelerator.device_count() < TP:
        pytest.skip(f"needs {TP} GPUs")
    pytest.importorskip("flydsl")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    (tmp_path / "config.json").write_text(json.dumps(M.CONFIG))
    g = torch.Generator().manual_seed(0)
    vocab = M.CONFIG["vocab_size"]
    batches = [
        [torch.randint(3, vocab, (12,), generator=g).tolist()],
        [
            torch.randint(3, vocab, (n,), generator=g).tolist()
            for n in torch.randint(100, 600, (8,), generator=g).tolist()
        ],
    ]
    on, moved_on = _decode(vllm_runner, tmp_path, True, batches)
    off, moved_off = _decode(vllm_runner, tmp_path, False, batches)

    # every rank built the launch for the captured decode widths and ran it at
    # each decode step of each batch (the epoch moves once a step, in the graph)
    assert all(m is None for ranks in moved_off for m in ranks), moved_off
    for ranks in moved_on:
        for widths, delta in ranks:
            assert widths == [1, 2, 8], widths
            assert delta >= STEPS - 1, delta

    # vLLM is not batch invariant, and the launch runs the routed experts on
    # MXFP8 activations where vLLM's run them on bf16 ones: greedy tokens may
    # part at a near-tie, where each must be in the other decode's top tokens.
    for a, b in zip(off, on, strict=True):
        check_logprobs_close(
            outputs_0_lst=a, outputs_1_lst=b, name_0="stock", name_1="mono"
        )


@pytest.mark.skipif(not M.on_gfx950(), reason="the attention routes target gfx950")
def test_breakable_graph_replays_mixed_steps(vllm_runner, monkeypatch, tmp_path):
    """With 8 tokens a step and 8 sequences, the breakable graph of 8 tokens is
    captured on one-token decode rows. A 40-token prompt chunked next to a
    decoding one replays it with extend rows, which need their new K/V."""
    if torch.accelerator.device_count() < TP:
        pytest.skip(f"needs {TP} GPUs")
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    (tmp_path / "config.json").write_text(json.dumps(M.CONFIG))
    g = torch.Generator().manual_seed(0)
    vocab = M.CONFIG["vocab_size"]
    prompts = [
        TokensPrompt(
            prompt_token_ids=torch.randint(3, vocab, (n,), generator=g).tolist()
        )
        for n in (3, 40)
    ]
    params = SamplingParams(
        temperature=0.0, max_tokens=4, logprobs=NUM_LOGPROBS, detokenize=False
    )
    outs = []
    for eager in (True, False):
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=TP,
            enable_expert_parallel=True,
            load_format=LOAD_FORMAT,
            skip_tokenizer_init=True,
            worker_extension_cls=f"{__name__}.MonoProbe",
            moe_backend="aiter",
            attention_backend="ROCM_AITER_FA",
            kv_cache_dtype="fp8",
            kv_cache_dtype_skip_layers=["sliding_window"],
            block_size=M.KV_BLOCK,
            max_model_len=128,
            max_num_seqs=8,
            max_num_batched_tokens=8,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            enforce_eager=eager,
            compilation_config={"use_breakable_cudagraph": not eager},
            gpu_memory_utilization=0.5,
        ) as runner:
            got = runner.llm.generate(prompts, params)
        outs.append(
            [(list(o.outputs[0].token_ids), "", o.outputs[0].logprobs) for o in got]
        )
    check_logprobs_close(
        outputs_0_lst=outs[0], outputs_1_lst=outs[1], name_0="eager", name_1="breakable"
    )
