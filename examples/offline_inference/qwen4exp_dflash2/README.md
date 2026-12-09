# Serve Qwen3.8 with DFlash2 speculative decoding

This single-GPU example uses the vLLM DFlash2 proposer to draft a linear sequence for the Qwen target to verify. The default configuration uses an NVFP4 W4A16 draft body and a shared BF16 vocabulary head. You can also select a BF16 draft body, a full NVFP4 vocabulary head, or a calibrated sparse head.

## Install and download the models

Run the following from the root of this checkout on a machine set up for a vLLM CUDA source build. Set `WORK` to a writable directory with enough space for both checkpoints, the CUDA build and a Python environment. Activate the environment in the shell that will run the example.

```bash
: "${WORK:?set WORK to your working directory}"
EXAMPLE=examples/offline_inference/qwen4exp_dflash2
export HF_HOME="$WORK/huggingface"
bash "$EXAMPLE/prepare_runtime.sh" "$WORK/env"
source "$WORK/env/bin/activate"

hf download local-inference-lab/Qwen3.8-Flash-Next-NVFP4 \
  --revision 6c01ac378d22f6652c9f392c87700496eca8e5dc --local-dir "$WORK/target"
hf download incoai/Qwen3.8-Flash-Next-DFlash2 \
  --revision a22a1744e85c17364dcc54a6a420af7135d4c7f6 --local-dir "$WORK/draft"
```

## Check and serve

`check` verifies that the checkpoint indexes resolve to local shards, checks the drafter architecture and prints the speculative configuration. `smoke` runs a greedy generation on the GPU. `serve` starts the standard vLLM OpenAI-compatible server.

```bash
args=(--model "$WORK/target" --drafter "$WORK/draft")
python "$EXAMPLE/full_stack.py" check "${args[@]}"
python "$EXAMPLE/full_stack.py" smoke "${args[@]}"
python "$EXAMPLE/full_stack.py" serve "${args[@]}"
```

In another terminal, send a request to the server.

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"What number comes after seven?"}],"temperature":0,"max_tokens":32}'
```

Use `--target-only` for a greedy target baseline. The example reads the draft block size from the checkpoint. The pinned drafter has eight positions and proposes seven tokens after the last target token. Pass `--max-model-len` and `--gpu-memory-utilization` to adjust memory use.

| Draft option | Values |
| --- | --- |
| `--body` | `bf16`, `nvfp4` |
| `--head` | `bf16`, `nvfp4`, `sph4-r128`, `sph4-r256` |
| `--factor` | Local calibration table for the selected sparse head |

The sparse vocabulary design draws on Stecasta's work, and the private vocabulary-head loader incorporates Ekintel's DFlash adaptation. [Sparse-head proposal](https://github.com/vllm-project/vllm/pull/59740) · [DFlash loader](https://github.com/vllm-project/vllm/pull/65236)

For a sparse head, generate the calibration table from a BF16 vocabulary head before starting the server. [Calibration instructions](draft/README_zh.md)
