# GPQA Diamond Accuracy Evaluation

GPQA Diamond is 198 graduate-level four-choice science questions. Unlike
GSM8K, where current models score above 90% and run-to-run noise hides real
regressions, it leaves headroom for small and mid-size models. Each question is
asked `--num-repeats` times (default 8) with the choices reshuffled, and the
accuracy is reported with its standard error across repeats, i.e. how much a
rerun on the same questions varies.

`gpqa_eval.py` needs only the chat completions endpoint, so it works with any
chat model. It uses the [simple-evals](https://github.com/openai/simple-evals)
copy of the dataset and multiple-choice prompt. The GPQA authors ask that
examples not be published online, so the script never prints or saves question
text.

## Usage

```bash
vllm serve Qwen/Qwen3.5-4B --max-model-len 20480 --reasoning-parser qwen3

python tests/evals/gpqa/gpqa_eval.py --port 8000 \
    --request-params '{"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                       "presence_penalty": 1.5}'
```

Like the GSM8K eval, thinking is disabled by default
(`chat_template_kwargs: {"enable_thinking": false}`), which keeps a run to
minutes. `--request-params` is merged into every request; fields left out take
the server's defaults, i.e. the model's generation config. Many checkpoints
ship none, which leaves plain temperature 1.0 sampling, so pass the model
card's recommended settings.

Only a finished response can be correct: one cut off at `--max-tokens`
(`Truncated responses`) or with no answer letter (`Invalid responses`, which
includes the truncated ones) counts as wrong. `--save-results out.json` keeps
per-sample results (question index, correct and predicted letter, finish
reason, output tokens).

## Reference results

8 repeats on H200, default `--max-tokens 16384`:

| Model | Request params | Accuracy | Time |
| --- | --- | --- | --- |
| `Qwen/Qwen3.5-4B` (TP1) | model card non-thinking reasoning settings, as above | 0.737 ± 0.006 | 10 min |
| `Qwen/Qwen3.8-Flash-Next-FP8` (TP4) | none (generation config) | 0.852 ± 0.005 | 14 min |
