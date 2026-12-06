# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma 4's last layer run on the rows a step reads (VLLM_GEMMA4_LAST_LAYER_SKIP)
against the whole layer, on a tiny random-weight target with a Q-only MTP
drafter and prompt lookup.

One engine per process runs the same requests without and with the skip:
zero-output warm-ups alone, a reply that resumes a warm-up's cached prefix,
allowed-token (safety) requests, decoding requests joined by prefills, and a
request with prompt logprobs. Every KV page must be byte-equal after every
step, and the logits rows equal up to rounding. On SM100 the model takes the
fused QKV kernel with an FP8 KV cache and FlashInfer.

Eager runs compare against the model without the switch. Compiled runs compare
against the same compiled model with the skip switched off at runtime: the
switch compiles the model as two modules, which moves bf16 rounding in every
layer.
"""

import hashlib
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest
import torch

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)

VOCAB = 1024
ROPE = {
    "full_attention": {
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "rope_type": "proportional",
    },
    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
}


def _profile() -> dict:
    """SM100 runs the production attention path: Gemma 4 31B's head layout
    with the fused QKV kernel (FP8 KV) and FlashInfer. Other GPUs run Triton
    attention."""
    from vllm.platforms import current_platform

    if current_platform.is_device_capability_family(100):
        return {
            "num_attention_heads": 32,
            "num_key_value_heads": 16,
            "head_dim": 256,
            "num_global_key_value_heads": 4,
            "global_head_dim": 512,
            "attention_backend": "FLASHINFER",
            "kv_cache_dtype": "fp8",
            # FULL graphs for decode, piecewise for mixed steps, as served.
            "cudagraph_mode": "FULL_AND_PIECEWISE",
        }
    return {
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_global_key_value_heads": 1,
        "global_head_dim": 128,
        "attention_backend": None,
        "kv_cache_dtype": "fp8",
        # Triton takes mixed steps in FULL graphs, which run the whole layer.
        "cudagraph_mode": "PIECEWISE",
    }


def _text_config(profile: dict, **overrides) -> dict:
    return {
        "model_type": "gemma4_text",
        "vocab_size": VOCAB,
        "vocab_size_per_layer_input": 0,
        "hidden_size_per_layer_input": 0,
        "num_attention_heads": profile["num_attention_heads"],
        "num_key_value_heads": profile["num_key_value_heads"],
        "head_dim": profile["head_dim"],
        "num_global_key_value_heads": profile["num_global_key_value_heads"],
        "global_head_dim": profile["global_head_dim"],
        "attention_k_eq_v": True,
        "sliding_window": 64,
        "max_position_embeddings": 4096,
        "final_logit_softcapping": 30.0,
        "rope_parameters": ROPE,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 1,
        "bos_token_id": 2,
        "pad_token_id": 0,
        "tie_word_embeddings": True,
        "dtype": "bfloat16",
        **overrides,
    }


def _write_models(root: Path, profile: dict) -> tuple[str, str]:
    target = root / "target"
    draft = root / "draft"
    target.mkdir(exist_ok=True)
    draft.mkdir(exist_ok=True)
    target_config = _text_config(
        profile,
        architectures=["Gemma4ForCausalLM"],
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=6,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
    )
    draft_config = {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 256,
        "use_ordered_embeddings": False,
        "tie_word_embeddings": True,
        "dtype": "bfloat16",
        "text_config": _text_config(
            profile,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_kv_shared_layers=2,
            layer_types=["sliding_attention", "full_attention"],
        ),
    }
    (target / "config.json").write_text(json.dumps(target_config))
    (draft / "config.json").write_text(json.dumps(draft_config))
    return str(target), str(draft)


@torch.no_grad()
def _randomize(worker) -> None:
    """Replace the dummy loader's near-zero weights so tokens differ by row."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    runner = worker.model_runner
    seen = set()
    for model in (runner.model, runner.speculator.model):
        tensors = list(model.named_parameters()) + [
            (name, buffer)
            for name, buffer in model.named_buffers()
            if name.endswith("layer_scalar")
        ]
        for _, tensor in tensors:
            if not tensor.is_floating_point() or tensor.data_ptr() in seen:
                continue
            seen.add(tensor.data_ptr())
            if tensor.dim() < 2:
                tensor.fill_(1.0)
            else:
                values = torch.randn(
                    tensor.shape, generator=generator, device=tensor.device
                )
                tensor.copy_(values * tensor.shape[-1] ** -0.5)
    for cache in runner.kv_caches:
        cache.zero_()


def _instrument(worker, records: dict, forced_drafts: list | None) -> None:
    """Record each step's batch, the rows the last layer ran on, the logits
    computed, and what the drafter read and drafted.

    With `forced_drafts`, the target verifies those drafts instead of its
    drafter's: drafts depend on hidden states equal only up to rounding, and
    different drafts are different inputs.
    """
    runner = worker.model_runner
    records["last_layer_skip"] = runner.last_layer_skip is not None
    prepare_inputs = runner.prepare_inputs

    def recording_prepare_inputs(scheduler_output, *args, **kwargs):
        input_batch = prepare_inputs(scheduler_output, *args, **kwargs)
        fast_prefill = input_batch.fast_prefill
        records["steps"].append(
            {
                "batch": [
                    (req_id.rsplit("-", 1)[0], int(n))
                    for req_id, n in zip(
                        input_batch.req_ids, input_batch.num_scheduled_tokens
                    )
                ],
                "num_tokens": input_batch.num_tokens,
                "rows": None
                if fast_prefill is None
                else fast_prefill.num_logits_indices,
            }
        )
        return input_batch

    runner.prepare_inputs = recording_prepare_inputs

    model = runner.model
    compute_logits = model.compute_logits

    def recording_compute_logits(hidden_states):
        logits = compute_logits(hidden_states)
        records["logits"].append((hidden_states.float().cpu(), logits.float().cpu()))
        return logits

    model.compute_logits = recording_compute_logits

    compute_allowed_argmax = model.compute_allowed_argmax

    def recording_allowed_argmax(hidden_states, row_ids, row_mask):
        tokens, logits = compute_allowed_argmax(hidden_states, row_ids, row_mask)
        records["logits"].append((hidden_states.float().cpu(), logits.float().cpu()))
        records["allowed_steps"] += 1
        return tokens, logits

    model.compute_allowed_argmax = recording_allowed_argmax

    if hasattr(model, "compute_logits_before_soft_cap"):
        compute_before_soft_cap = model.compute_logits_before_soft_cap

        def recording_before_soft_cap(hidden_states):
            logits = compute_before_soft_cap(hidden_states)
            records["logits"].append(
                (hidden_states.float().cpu(), logits.float().cpu())
            )
            return logits

        model.compute_logits_before_soft_cap = recording_before_soft_cap

    speculator = runner.speculator
    assert speculator.q_only_draft and speculator.skip_prefill_draft
    propose = speculator.propose

    def checking_propose(*args, **kwargs):
        if not kwargs.get("dummy_run") and not kwargs.get("is_profile"):
            # Called positionally: input_batch, attn_metadata, slot_mappings,
            # hidden_states, aux_hidden_states, num_sampled, num_rejected, ...
            input_batch, hidden_states, num_rejected = args[0], args[3], args[6]
            num_reqs = input_batch.num_reqs
            # The Q-only drafter reads each request's last accepted row.
            rows = (
                input_batch.query_start_loc[1 : num_reqs + 1]
                - num_rejected[:num_reqs]
                - 1
            )
            logits_rows = set(input_batch.logits_indices.tolist())
            records["drafter"].append(
                {
                    "rows_in_logits_rows": set(rows.tolist()) <= logits_rows,
                    "rows_finite": bool(
                        torch.isfinite(hidden_states[rows.long()]).all()
                    ),
                    "all_finite": bool(
                        torch.isfinite(hidden_states[: input_batch.num_tokens]).all()
                    ),
                }
            )
        drafts = propose(*args, **kwargs)
        if not kwargs.get("dummy_run") and not kwargs.get("is_profile"):
            records["drafts"].append(drafts.clone().cpu())
            index = len(records["drafts"]) - 1
            # The shared requests only; the skip run adds some of its own.
            if forced_drafts is not None and index < len(forced_drafts):
                forced = forced_drafts[index]
                assert forced.shape == drafts.shape
                drafts.copy_(forced)
        return drafts

    speculator.propose = checking_propose


def _kv_digest(worker) -> dict[str, str]:
    torch.accelerator.synchronize()
    return {
        name: hashlib.sha256(
            cache.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()
        for name, cache in worker.model_runner.kv_caches_by_layer.items()
    }


def _prompt(seed: int, length: int) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(3, VOCAB, (length,), generator=generator).tolist()


def _serve(engine) -> tuple[dict, list[dict]]:
    from vllm import SamplingParams

    def greedy(n, **kwargs):
        return SamplingParams(
            temperature=0.0, max_tokens=n, ignore_eos=True, detokenize=False, **kwargs
        )

    warmup = SamplingParams(max_tokens=1, prefill_only=True, detokenize=False)
    outputs: dict = {}
    digests: list[dict] = []

    def add(req_id, prompt, params):
        engine.add_request(req_id, {"prompt_token_ids": prompt}, params)

    def step():
        for output in engine.step():
            if output.finished:
                prompt_logprobs = output.prompt_logprobs
                outputs[output.request_id] = {
                    "tokens": list(output.outputs[0].token_ids),
                    "prompt_logprobs": None
                    if prompt_logprobs is None
                    else [
                        None
                        if position is None
                        else {t: lp.logprob for t, lp in position.items()}
                        for position in prompt_logprobs
                    ],
                }
        digests.append(engine.collective_rpc(_kv_digest)[0])

    def drain():
        while engine.has_unfinished_requests():
            step()

    # Zero-output warm-ups alone: no row is read.
    shared = _prompt(0, 300)
    add("warmup0", shared, warmup)
    add("warmup1", _prompt(1, 180), warmup)
    drain()
    # A reply resuming the first warm-up's cached prefix, then decoding.
    add("reply0", shared + _prompt(2, 60), greedy(12))
    drain()
    # Safety requests (allowed tokens) with a warm-up.
    allowed = list(range(100, 116))
    for i in range(3):
        add(
            f"safety{i}",
            _prompt(10 + i, 90 + 20 * i),
            greedy(1, allowed_token_ids=allowed),
        )
    add("warmup2", _prompt(13, 200), warmup)
    drain()
    # Decoding requests joined by a warm-up, a reply and a one-token request.
    for i in range(3):
        add(f"decode{i}", _prompt(20 + i, 60 + 8 * i), greedy(24))
    step()
    step()
    add("warmup3", _prompt(23, 250), warmup)
    add("reply1", _prompt(24, 300), greedy(8))
    add("single", _prompt(25, 70), greedy(1))
    drain()
    # Prompt logprobs read every prompt row.
    add("decode3", _prompt(30, 64), greedy(16))
    step()
    step()
    add("logprobs", _prompt(31, 120), greedy(2, prompt_logprobs=3))
    drain()
    return outputs, digests


def _run(mode: str, eager: bool, root: Path, forced_drafts: list | None) -> dict:
    """`mode`: "off" without the switch, "on" with it, "unarmed" with it but
    switched off at runtime before any request."""
    os.environ["VLLM_GEMMA4_LAST_LAYER_SKIP"] = "0" if mode == "off" else "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    profile = _profile()
    target, draft = _write_models(root, profile)
    compilation_config = (
        {}
        if eager
        else {
            "cudagraph_mode": profile["cudagraph_mode"],
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256],
        }
    )
    engine = LLMEngine.from_engine_args(
        EngineArgs(
            model=target,
            load_format="dummy",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=1024,
            max_num_seqs=8,
            max_num_batched_tokens=256,
            block_size=16,
            num_gpu_blocks_override=256,
            gpu_memory_utilization=0.5,
            enable_prefix_caching=True,
            # One step per engine.step(), so KV digests line up across runs.
            async_scheduling=False,
            enforce_eager=eager,
            compilation_config=compilation_config,
            kv_cache_dtype=profile["kv_cache_dtype"],
            attention_backend=profile["attention_backend"],
            speculative_config={
                "method": "mtp",
                "model": draft,
                "num_speculative_tokens": 15,
                "draft_sample_method": "greedy",
                "enable_adaptive_verification": False,
            },
        )
    )
    # Schedule warm-ups without the reply-first wait so both runs match.
    engine.engine_core.engine_core.scheduler.reply_first_holdback_s = 0.0
    records: dict = {
        "steps": [],
        "logits": [],
        "drafter": [],
        "allowed_steps": 0,
        "drafts": [],
    }
    engine.collective_rpc(_randomize)
    engine.collective_rpc(_instrument, args=(records, forced_drafts))
    if mode == "unarmed":
        assert engine.collective_rpc("set_last_layer_skip", args=(False,)) == [
            {
                "enabled": False,
                "supported": True,
                "applies_from_recorder_step": None,
            }
        ]
    outputs, digests = _serve(engine)
    served = {
        key: list(records[key]) for key in ("steps", "logits", "drafter", "drafts")
    }

    if mode == "on":
        # Switched off at runtime, a prefill runs the whole layer.
        assert engine.collective_rpc("set_last_layer_skip", args=(False,)) == [
            {
                "enabled": False,
                "supported": True,
                "applies_from_recorder_step": None,
            }
        ]
        engine.add_request(
            "off",
            {"prompt_token_ids": _prompt(40, 200)},
            SamplingParams(
                temperature=0.0, max_tokens=4, ignore_eos=True, detokenize=False
            ),
        )
        while engine.has_unfinished_requests():
            engine.step()
        num_steps = len(served["steps"])
        records["rows_when_off"] = [s["rows"] for s in records["steps"][num_steps:]]

    return {
        "outputs": outputs,
        "digests": digests,
        **served,
        "allowed_steps": records["allowed_steps"],
        "last_layer_skip": records["last_layer_skip"],
        "rows_when_off": records.get("rows_when_off"),
    }


def _run_in_subprocess(
    mode: str, eager: bool, root: Path, forced_drafts: Path | None = None
) -> dict:
    out = root / f"{mode}_{int(eager)}.pkl"
    subprocess.run(
        [
            sys.executable,
            __file__,
            mode,
            str(int(eager)),
            str(root),
            str(out),
            str(forced_drafts or ""),
        ],
        check=True,
    )
    with out.open("rb") as f:
        return pickle.load(f)


def compare(off: dict, on: dict) -> dict:
    """What differs between the two runs; the test asserts on it."""
    assert on["last_layer_skip"]
    report: dict = {}
    batches_off = [s["batch"] for s in off["steps"]]
    batches_on = [s["batch"] for s in on["steps"]]
    report["same_batches"] = batches_off == batches_on
    if not report["same_batches"]:
        first = next(
            (i for i, (a, b) in enumerate(zip(batches_off, batches_on)) if a != b),
            min(len(batches_off), len(batches_on)),
        )
        report["first_differing_batches"] = (
            first,
            batches_off[first : first + 2],
            batches_on[first : first + 2],
        )
    report["same_tokens"] = {k: v["tokens"] for k, v in off["outputs"].items()} == {
        k: v["tokens"] for k, v in on["outputs"].items()
    }
    kv_diffs = [
        (i, layer)
        for i, (a, b) in enumerate(zip(off["digests"], on["digests"], strict=True))
        for layer in a
        if a[layer] != b[layer]
    ]
    report["kv_pages_differing"] = kv_diffs
    report["steps"] = len(on["steps"])
    rows = [s["rows"] for s in on["steps"]]
    report["steps_skipping"] = sum(1 for r in rows if r)
    report["steps_skipping_all_rows"] = sum(1 for r in rows if r == 0)
    report["rows_skipped"] = sum(
        s["num_tokens"] - s["rows"] for s in on["steps"] if s["rows"] is not None
    )
    report["logprobs_steps_rows"] = [
        s["rows"] for s in on["steps"] if any(r == "logprobs" for r, _ in s["batch"])
    ]
    report["same_logits_shapes"] = [(h.shape, lg.shape) for h, lg in off["logits"]] == [
        (h.shape, lg.shape) for h, lg in on["logits"]
    ]
    hidden_diff = logits_diff = 0.0
    argmax_mismatches = 0
    per_call = []
    for (h_off, l_off), (h_on, l_on) in zip(off["logits"], on["logits"], strict=True):
        hidden_diff = max(hidden_diff, (h_off - h_on).abs().max().item())
        diff = (l_off - l_on).abs().max().item()
        per_call.append((tuple(l_off.shape), round(diff, 4)))
        logits_diff = max(logits_diff, diff)
        argmax_mismatches += int((l_off.argmax(-1) != l_on.argmax(-1)).sum())
    report["logits_diff_per_call"] = per_call
    report["logits_calls"] = len(on["logits"])
    report["max_abs_diff_hidden"] = hidden_diff
    report["max_abs_diff_logits"] = logits_diff
    report["argmax_mismatches"] = argmax_mismatches
    plp_off = off["outputs"]["logprobs"]["prompt_logprobs"]
    plp_on = on["outputs"]["logprobs"]["prompt_logprobs"]
    report["prompt_logprobs_max_abs_diff"] = max(
        abs(a[t] - b[t])
        for a, b in zip(plp_off[1:], plp_on[1:], strict=True)
        for t in a.keys() & b.keys()
    )
    report["prompt_logprobs_same_tokens"] = all(
        set(a) == set(b) for a, b in zip(plp_off[1:], plp_on[1:], strict=True)
    )
    report["drafter_steps"] = len(on["drafter"])
    report["drafter_rows_in_logits_rows"] = all(
        d["rows_in_logits_rows"] for d in on["drafter"]
    )
    report["drafter_rows_finite"] = all(d["rows_finite"] for d in on["drafter"])
    report["all_rows_finite"] = all(d["all_finite"] for d in on["drafter"])
    report["allowed_steps"] = (off["allowed_steps"], on["allowed_steps"])
    same = total = 0
    for a, b in zip(off["drafts"], on["drafts"], strict=True):
        same += int((a == b).sum())
        total += a.numel()
    report["own_drafts_equal_share"] = round(same / max(total, 1), 4)
    report["rows_when_switched_off"] = on["rows_when_off"]
    return report


@requires_cuda
@pytest.mark.parametrize("eager", [True, False], ids=["eager", "compiled"])
def test_last_layer_skip_matches_the_whole_layer(tmp_path, eager):
    base = "off" if eager else "unarmed"
    off = _run_in_subprocess(base, eager, tmp_path)
    # The skip run verifies the drafts of the run without it.
    on = _run_in_subprocess(
        "on", eager, tmp_path, forced_drafts=tmp_path / f"{base}_{int(eager)}.pkl"
    )
    report = compare(off, on)
    print(json.dumps(report, indent=1, default=str))

    assert report["same_batches"] and report["same_tokens"]
    assert report["same_logits_shapes"]
    assert report["kv_pages_differing"] == []
    # Skips happened, including steps that read no row.
    assert report["steps_skipping"] > 0 and report["steps_skipping_all_rows"] > 0
    # The prompt-logprobs request's steps run the whole layer.
    assert report["logprobs_steps_rows"] and all(
        r is None for r in report["logprobs_steps_rows"]
    )
    assert report["argmax_mismatches"] == 0
    assert report["max_abs_diff_logits"] < 0.25, report
    assert report["prompt_logprobs_same_tokens"]
    assert report["prompt_logprobs_max_abs_diff"] < 0.05, report
    assert report["drafter_steps"] > 0
    assert report["drafter_rows_in_logits_rows"] and report["drafter_rows_finite"]
    assert report["all_rows_finite"]
    # Allowed-token requests take the allowed-rows head where it is active.
    assert report["allowed_steps"][0] == report["allowed_steps"][1]
    assert report["rows_when_switched_off"] and all(
        r is None for r in report["rows_when_switched_off"]
    )


def test_last_layer_skip_switch_needs_dev_mode(monkeypatch):
    from types import SimpleNamespace

    import vllm.envs as envs
    from vllm.v1.worker.gpu_worker import Worker

    monkeypatch.setattr(envs, "VLLM_SERVER_DEV_MODE", False, raising=False)
    with pytest.raises(RuntimeError, match="VLLM_SERVER_DEV_MODE"):
        Worker.get_last_layer_skip(None)
    with pytest.raises(RuntimeError, match="VLLM_SERVER_DEV_MODE"):
        Worker.set_last_layer_skip(None, False)

    monkeypatch.setattr(envs, "VLLM_SERVER_DEV_MODE", True, raising=False)
    helper = SimpleNamespace(enabled=True)
    worker = object.__new__(Worker)
    worker.model_runner = SimpleNamespace(last_layer_skip=helper)
    assert worker.get_last_layer_skip() == {
        "enabled": True,
        "supported": True,
        "applies_from_recorder_step": None,
    }
    assert worker.set_last_layer_skip(False) == {
        "enabled": False,
        "supported": True,
        "applies_from_recorder_step": None,
    }
    assert helper.enabled is False
    with pytest.raises(ValueError, match="bool"):
        worker.set_last_layer_skip(1)  # type: ignore[arg-type]

    unsupported = object.__new__(Worker)
    unsupported.model_runner = SimpleNamespace(last_layer_skip=None)
    assert unsupported.set_last_layer_skip(True) == {
        "enabled": False,
        "supported": False,
        "applies_from_recorder_step": None,
    }


def test_uses_last_layer_skip_blocks_unsupported_configs(monkeypatch):
    from types import SimpleNamespace

    import vllm.envs as envs
    from vllm.model_executor.models.gemma4 import uses_last_layer_skip

    monkeypatch.setattr(envs, "VLLM_GEMMA4_LAST_LAYER_SKIP", True, raising=False)

    def make_cfg(**overrides):
        cfg = SimpleNamespace(
            cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    num_kv_shared_layers=0,
                    hidden_size_per_layer_input=0,
                    num_experts=None,
                ),
                is_diffusion=False,
                runner_type="generate",
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            lora_config=None,
            aux_output_config=SimpleNamespace(enabled=False),
            speculative_config=None,
            compilation_config=SimpleNamespace(
                use_breakable_cudagraph=False,
                cudagraph_mode=None,
                splitting_ops=[],
                custom_ops=[],
            ),
            kv_transfer_config=None,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    assert uses_last_layer_skip(make_cfg()) is True
    assert (
        uses_last_layer_skip(
            make_cfg(compilation_config=SimpleNamespace(use_breakable_cudagraph=True))
        )
        is False
    )
    # Production CPU KV tier (step-level connector) is allowed.
    assert (
        uses_last_layer_skip(
            make_cfg(
                kv_transfer_config=SimpleNamespace(
                    kv_connector="SimpleCPUOffloadConnector"
                )
            )
        )
        is True
    )
    # Layerwise KV connectors, EAGLE3 aux hidden states, LoRA, aux outputs,
    # and pooling are blocked before model split-compilation.
    assert (
        uses_last_layer_skip(
            make_cfg(
                kv_transfer_config=SimpleNamespace(kv_connector="LMCacheConnectorV1")
            )
        )
        is False
    )
    assert (
        uses_last_layer_skip(
            make_cfg(speculative_config=SimpleNamespace(uses_aux_hidden_states=True))
        )
        is False
    )
    assert uses_last_layer_skip(make_cfg(lora_config=object())) is False
    assert (
        uses_last_layer_skip(make_cfg(aux_output_config=SimpleNamespace(enabled=True)))
        is False
    )
    pooling_cfg = make_cfg()
    pooling_cfg.model_config.runner_type = "pooling"
    assert uses_last_layer_skip(pooling_cfg) is False


def test_uses_last_layer_skip_default_on_and_quiet_when_unset(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from vllm.model_executor.models import gemma4 as gemma4_mod

    monkeypatch.delenv("VLLM_GEMMA4_LAST_LAYER_SKIP", raising=False)
    warn = MagicMock()
    monkeypatch.setattr(gemma4_mod.logger, "warning_once", warn)

    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                num_kv_shared_layers=0,
                hidden_size_per_layer_input=0,
                num_experts=None,
            ),
            is_diffusion=False,
            runner_type="generate",
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        lora_config=None,
        aux_output_config=SimpleNamespace(enabled=False),
        speculative_config=None,
        compilation_config=SimpleNamespace(
            use_breakable_cudagraph=False,
            cudagraph_mode=None,
            splitting_ops=[],
            custom_ops=[],
        ),
        kv_transfer_config=None,
    )
    assert gemma4_mod.uses_last_layer_skip(cfg) is True

    # Unsupported config stays quiet when the env var is not explicitly set.
    cfg.lora_config = object()
    assert gemma4_mod.uses_last_layer_skip(cfg) is False
    warn.assert_not_called()

    # Explicitly forcing the env var warns when unsupported.
    monkeypatch.setenv("VLLM_GEMMA4_LAST_LAYER_SKIP", "1")
    assert gemma4_mod.uses_last_layer_skip(cfg) is False
    warn.assert_called_once()

    # Explicitly setting "0" disables even on supported configs.
    cfg.lora_config = None
    monkeypatch.setenv("VLLM_GEMMA4_LAST_LAYER_SKIP", "0")
    assert gemma4_mod.uses_last_layer_skip(cfg) is False


def test_prompt_logprobs_worker_reads_prompt_rows():
    import numpy as np

    from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

    worker = object.__new__(PromptLogprobsWorker)
    worker.uses_prompt_logprobs = np.array([False, True, False], dtype=bool)
    worker.token_id_scores = {"req-score": object()}

    assert worker.reads_prompt_rows(["req-a", "req-b"], np.array([0, 2])) is False
    assert worker.reads_prompt_rows(["req-a", "req-b"], np.array([0, 1])) is True
    assert worker.reads_prompt_rows(["req-a", "req-score"], np.array([0, 2])) is True


if __name__ == "__main__":
    mode, eager, root, out, forced_path = sys.argv[1:]
    forced_drafts = None
    if forced_path:
        with open(forced_path, "rb") as f:
            forced_drafts = pickle.load(f)["drafts"]
    result = _run(mode, bool(int(eager)), Path(root), forced_drafts)
    with open(out, "wb") as f:
        pickle.dump(result, f)
    # Skip engine teardown; the parent only needs the result.
    os._exit(0)
