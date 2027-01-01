# JetSpec++ for Qwen3.8-27B

This experimental plugin uses vLLM for target verification and supports a
dedicated GPU for JetSpec++ drafting. It uses the published adapter, drafter,
and calibration artifacts. [JetSpec++ paper](https://arxiv.org/abs/2610.19792) ·
[JetSpec source and MIT license](https://github.com/hao-ai-lab/JetSpec)

The example uses one text request at a time, greedy sampling, Qwen3.8-27B
with BF16 activations, and a 16-token block with up to 15 drafts. It uses synchronous
scheduling and full prefill, with prefix caching disabled. Make three NVIDIA
GPUs visible in one Linux process. The first two run the TP2 verifier. Logical
GPU 2 runs the drafter and requires CUDA peer access in both directions with
logical GPU 0.

## Install

Run the install commands from the vLLM checkout containing this example.

```bash
uv venv --python 3.14
source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
uv pip install -e examples/features/speculative_decoding/jetspecpp_qwen38
```

Fetch the reference code and matching weights. Existing local files can be used
if they match the pinned releases.

```bash
jetspecpp_assets="${XDG_CACHE_HOME:-$HOME/.cache}/vllm-jetspecpp-qwen38"
mkdir -p "$jetspecpp_assets"

git clone --filter=blob:none --no-checkout \
  https://github.com/hao-ai-lab/JetSpec.git "$jetspecpp_assets/JetSpec"
git -C "$jetspecpp_assets/JetSpec" checkout --detach \
  41a30357dc7fa8953a6cebee3e3fa8b4aaa40875

.venv/bin/hf download Qwen/Qwen3.8-27B \
  --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
  --local-dir "$jetspecpp_assets/target"
.venv/bin/hf download JetSpec/jetspec-plus-plus-qwen3p8-27b \
  --revision 3147a3513f7cc7d81bc82e40e4ce3f28ad7d8047 \
  --local-dir "$jetspecpp_assets/release"
```

## Run

Select the three GPUs for the experiment. CUDA assigns their logical indexes in
the order listed in `CUDA_VISIBLE_DEVICES`. Adjust the example IDs to match
your allocation.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2
export VLLM_PLUGINS=jetspecpp
export VLLM_WORKER_MULTIPROC_METHOD=spawn

jetspecpp_config="$(
  uv run --no-sync .venv/bin/python - "$jetspecpp_assets" <<'PY'
import json
import sys
from pathlib import Path

assets = Path(sys.argv[1]).resolve()
print(json.dumps({
    "method": "jetspecpp",
    "num_speculative_tokens": 15,
    "speculator_options": {
        "reference_root": str(assets / "JetSpec"),
        "release_root": str(assets / "release"),
        "schedule": "J1-R1",
        "overlap": True,
        "batch_rows": True,
        "publish_first": True,
    },
}))
PY
)"

uv run --no-sync .venv/bin/vllm serve "$jetspecpp_assets/target" \
  --served-model-name qwen38 \
  --host 127.0.0.1 \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --distributed-executor-backend mp \
  --language-model-only \
  --max-model-len 4096 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 4112 \
  --gpu-memory-utilization 0.87 \
  --no-enable-chunked-prefill \
  --no-enable-prefix-caching \
  --no-async-scheduling \
  --enforce-eager \
  --speculative-config "$jetspecpp_config"
```

Send a greedy request with enough output budget to exercise a draft round.

```bash
curl -sS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen38",
    "prompt": "Explain why the first 20 odd numbers sum to 400.",
    "temperature": 0,
    "max_tokens": 128
  }'
```

### Use FP8 target weights

Use a local `Qwen/Qwen3.8-27B-FP8` checkpoint as the model passed to
`vllm serve`. Keep `--dtype bfloat16` and the default BF16 KV cache. Add
`"draft_decoder_root": "/path/to/pinned/bf16/target"` to
`speculator_options`, pointing to the BF16 checkpoint downloaded above.
The target retains its FP8 quantization. JetSpec++ uses the pinned BF16
checkpoint for its frozen decoder, including its embedding and output head.
The two checkpoints must have matching text configurations and tokenizers.

For FP8 TP1, expose two GPUs, set `--tensor-parallel-size 1` and keep
`--distributed-executor-backend mp`. Logical GPU 0 runs the verifier and
logical GPU 1 runs the drafter. The verifier and the context must fit on GPU 0.

### Use two GPUs for FP8 TP2 with serial drafting

Expose only the two verifier GPUs and keep `--tensor-parallel-size 2`.
In `speculator_options`, set `"device": "cuda:0"`, `"overlap": false`, and
`"publish_first": false`, with `draft_decoder_root` still pointing to the
pinned BF16 checkpoint. The first verifier GPU also runs the draft model
after verification returns. This mode saves the dedicated GPU and places
draft work on the request's critical path.

Keep automatic KV cache sizing and `--max-model-len` at most 4096. vLLM
profiles the co-located draft before sizing the KV cache on both ranks.
The usable KV capacity depends on the free memory on the first rank.

For an A/B run, use the same tokenized prompts and output budget in both arms.
With a dedicated draft GPU, set `"overlap": false` and omit `batch_rows` and
`publish_first` to compare serial drafting on the same GPU allocation.
Warm up the draft weights and inspect `vllm:spec_decode_num_draft_tokens` and
`vllm:spec_decode_num_accepted_tokens` to confirm the draft path ran. Compare
output token IDs before interpreting timing.

### Run native drafting with a dedicated drafter

On NVIDIA SM89 and SM120, the plugin can use the pinned JetSpec CUDA Graphs
to rank four outcome keys and run three draft refinement passes. Use the FP8
TP1 setup above and remove `--enforce-eager` to enable CUDA Graphs.
In `speculator_options`, set `"native_j3": true`,
`"schedule": "J3-R3"`, `"batch_rows": false`, and `"publish_first": false`.
Keep `"overlap": true`. This graph uses the MATH-500 calibration. Pin
`fla-core==0.5.2` and `flash-linear-attention==0.5.2` for the reference graph.
If JetSpec builds its CUDA extensions at startup, use a matching CUDA toolkit
with its development headers, including `cusparse.h`. Use the reference
checkout's original LF line endings for source verification.

If the compiler cannot find `cusparse.h`, check whether the CUDA 13 Python
packages installed it alongside PyTorch. The following command adds that
directory to `CPATH` when the header is present.

```bash
cuda_headers=$(uv run --no-sync .venv/bin/python -c \
  'from pathlib import Path; import torch; print(Path(torch.__file__).parents[1] / "nvidia/cu13/include")')
test -f "$cuda_headers/cusparse.h" && export CPATH="$cuda_headers${CPATH:+:$CPATH}"
```

With a TP1 verifier and BF16 KV cache, set `"transfer_target_tail": true` to
send the accepted recurrent state, convolution history, and attention KV rows
to the draft GPU. Use the FlashAttention backend and disable prefix caching
and ReplaySSM. The verifier may use BF16 or FP8 weights. Choose the model
length to fit GPU memory.
The native graph handles up to 2,560 committed tokens. The runtime uses its
Torch path beyond that limit or when a native forecast is unavailable.

J3-R3 joins the matching draft round at verification so it can use that
round's finalized candidates. A missed candidate key triggers the original
one-row J0 graph on the verified prefix. Inspect `exact_native_j3_joins`,
`target_tail_accepted`, `forecast_hits`, and `native_j0_redrafts` in the draft
telemetry to verify which paths ran.

#### Enable Stage A early publication

Add `"native_early_j0": true` to the native options above. The background
forecast publishes after the first J0 pass. At verification, the worker
can use a ready candidate from the active round when its accepted draft count
and bonus token match the sampled outcome. A late or missing candidate
uses verified-prefix J0.

The measured L20 setup uses an FP8 TP1 verifier, a dedicated BF16 drafter,
BF16 KV, and `"transfer_target_tail": true`. Inspect
`forecasts_native-j0_ready`, `forecast_native-j0_hits`, and
`native_j0_redrafts` to measure reuse.
