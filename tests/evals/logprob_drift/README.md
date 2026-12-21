# Logprob Drift Evaluation

Measures how far a candidate build's next-token logprobs move from a reference build's, for the same model on the same GPU type. It catches numerical drift from kernels, quantization and attention backends, often before a task score such as GSM8K accuracy moves.

The eval scores fixed passages by teacher forcing: each passage is sent as a prompt to `/v1/completions` with `prompt_logprobs` and `return_token_ids`, one request at a time, so every position's logprobs are conditioned on the same text in both builds. No engine change is needed; any vLLM build whose completions endpoint has those two fields, and returns a `rank` with each prompt logprob, can be scored.

The passages are the first 64 GSM8K test questions with their worked answers, from the same dataset files the [gsm8k eval](../gsm8k/README.md) downloads, so no data is checked in.

When the reference build's own freshly started servers disagree, this exact comparison cannot gate a candidate, and `compare` exits 3. A second stage, `compare-restarts`, then decides: it compares several freshly started servers of each build with a permutation test, and can also score greedy decode and batched traffic (see "Server restarts").

## Usage

### Run the test with pytest

```bash
pytest -s -v tests/evals/logprob_drift/test_logprob_drift.py \
    --config-list-file=configs/models-small.txt
```

For each config, this records a reference on 3 freshly started servers, each with its own empty vLLM, Triton and FlashInfer-autotune cache directories (FlashInfer's compiled-kernel cache stays shared). If they disagree, the model has restart noise on that machine and the test checks that `compare` stops with its restart-noise error (see "Server restarts"). If they agree, it compares the last server against the reference, which should pass; the test's docstring gives the small chance that it does not. Which of the two paths a run takes depends on the machine; the CPU tests cover both. Every server also records greedy generation (`--generation`), and the test runs `compare-restarts` with the first 2 servers as the reference and the last as the candidate. With 3 servers that stage cannot read a change, so the test checks only that the recordings give it usable KL matrices. It does not compare two builds.

### Compare two builds

Record on the reference build (for a PR, the merge-base), then compare on the candidate (the PR head), with the same model, server arguments and GPU type. Run both steps from the repository root, with this version of `tests/evals/logprob_drift/` (a merge-base from before this eval was added has none). Switching builds means installing the other build into the environment that runs `vllm serve`. On the reference build:

```bash
# 3 freshly started servers, each with new empty caches
(
set +e  # run the cleanup after a failed step
for i in 1 2 3; do
    curl -s --max-time 5 -o /dev/null localhost:8000; [ $? -eq 7 ] || { echo "port 8000 is in use"; exit 2; }
    C=$(mktemp -d)
    VLLM_CACHE_ROOT=$C TRITON_CACHE_DIR=$C/triton VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=$C/flashinfer \
        vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 --enforce-eager &
    SERVER=$!
    trap '[ -n "$SERVER" ] && kill $SERVER 2> /dev/null && wait $SERVER 2> /dev/null; rm -rf "$C"' EXIT  # also stops the server and removes its caches on Ctrl-C or an early exit
    timeout 1200 sh -c "until curl -sf --max-time 5 localhost:8000/health > /dev/null; do kill -0 $SERVER 2> /dev/null || exit; sleep 5; done"
    kill -0 $SERVER 2> /dev/null || { echo "the server exited before it was ready"; exit 2; }
    curl -sf --max-time 5 localhost:8000/health > /dev/null || { echo "the server was not ready in 20 minutes"; kill $SERVER; wait $SERVER; SERVER=; exit 2; }
    # If record warns that the passes differ, start again in a new file and add the --num-runs N it names to every record command
    python -m tests.evals.logprob_drift.logprob_drift_eval record --generation \
        --port 8000 --output "$HOME/reference.json" $([ $i -gt 1 ] && echo --append)
    RC=$?; kill $SERVER; wait $SERVER; SERVER=; rm -rf "$C"; [ $RC -eq 0 ] || [ $RC -eq 3 ] || exit $RC  # 2: an error; 3: these servers disagree, keep them for compare-restarts (see "Server restarts")
done
exit $RC  # 3 when the 3 servers disagree
)
```

Then switch to the candidate build and compare on a freshly started server with new empty caches:

```bash
(
set +e
curl -s --max-time 5 -o /dev/null localhost:8000; [ $? -eq 7 ] || { echo "port 8000 is in use"; exit 2; }
C=$(mktemp -d)
VLLM_CACHE_ROOT=$C TRITON_CACHE_DIR=$C/triton VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=$C/flashinfer \
    vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 --enforce-eager &
SERVER=$!
trap '[ -n "$SERVER" ] && kill $SERVER 2> /dev/null && wait $SERVER 2> /dev/null; rm -rf "$C"' EXIT  # also stops the server and removes its caches on Ctrl-C or an early exit
timeout 1200 sh -c "until curl -sf --max-time 5 localhost:8000/health > /dev/null; do kill -0 $SERVER 2> /dev/null || exit; sleep 5; done"
kill -0 $SERVER 2> /dev/null || { echo "the server exited before it was ready"; exit 2; }
curl -sf --max-time 5 localhost:8000/health > /dev/null || { echo "the server was not ready in 20 minutes"; kill $SERVER; wait $SERVER; SERVER=; exit 2; }
python -m tests.evals.logprob_drift.logprob_drift_eval compare \
    --port 8000 --reference "$HOME/reference.json" --save-results result.json
RC=$?; kill $SERVER; wait $SERVER; SERVER=; exit $RC
)
```

`record` and `compare` must be given the same `--server-args`, or neither, or `compare` stops with an error. The script stores the string you type; it does not read the server's configuration, so the check catches a forgotten or mistyped argument, not a server started differently. The string is saved in the reference file, so leave secrets such as `--api-key` out of it. `record` scores the passages `--num-runs` times (default 2) and stores the first pass, its metadata (model, vLLM version, `--server-args` if given, a SHA-256 of the passages, top-k) and the drift between the passes as the reference's rerun noise. `compare` scores the same passages once on the candidate and gates the drift. Nothing else may send requests to the server while either runs. `compare` and `compare-restarts` read files written by `record` (with `--append`); files edited by hand are out of scope.

`--top-k` (default 20) must not exceed the server's `--max-logprobs`. The script stops with an error if the server does not return a position's own-token logprob, returns fewer than top-k logprobs, or returns values that cannot be logprobs (above 1e-4, or summing to more than probability 1, as raw logits often do). These checks catch many but not all non-default `--logprobs-mode` settings; serve both builds with the default.

Exit codes: 0 when the gates pass, 1 when one fails, 2 on an error (server unreachable, missing logprobs or files, a different model, tokenization or dataset, or, for `compare`, a reference with too few passes for its rerun noise; `record` only warns then), 3 when the reference's own servers disagree (restart noise, see below; it is checked first, so it wins over too few passes); `record --append` also exits 3 then, after saving the recording. Such a reference cannot gate a candidate with `compare`; `compare-restarts` takes over (see "Server restarts"). A rerun noise that is not finite makes the reference unusable whatever its restarts: `compare` and `record` both exit 2 then, and `record` saves nothing. When the servers' own passes differ, rerun noise alone can also make them disagree, and this check then reports it as restart noise.

## Reading the output

| Metric | Meaning |
| --- | --- |
| Identical positions | Positions whose own-token logprob and top-k logprobs equal the reference's, a value above 0 (rounding) read as 0 and tokens with equal logprobs in any order. |
| Mean NLL change | Relative change of the mean negative log-likelihood of the passages' own tokens. Exact: every position's own-token logprob is returned, also below the top-k. |
| Top-1 agreement | Share of positions where a token tied for first in the reference is also tied for first in the candidate. Ties are seen only among the top-k. |
| Top-k overlap | Mean share of the reference's top-k tokens that are in the candidate's top-k. |
| KL estimate | KL(reference ‖ candidate) over the reference's top-k plus one bucket for the rest of the vocabulary, in nats per position. An estimate, see below. |

### Gates and their defaults

Each gate's bar is the looser of the reference's rerun noise and a tolerance given to `compare`:

- `--max-nll-rel-change` (default 0): allowed absolute relative change of the mean NLL.
- `--min-top1-agreement` (default 1.0): lowest allowed top-1 agreement.
- `--max-kl-estimate` (default 0): allowed absolute KL estimate.

The defaults add nothing to the rerun noise, because the measured rerun noise of this scoring is zero. With one request at a time, repeated scoring passes on one server returned bit-identical logprobs at all 11,744 positions in every run (`Qwen/Qwen2.5-1.5B-Instruct`, vLLM 0.33.0, one RTX 5090). Restarts are covered below. The reruns on vLLM 0.32.0 reported in #61698 were bit-identical too. So by default a change that moves the mean NLL, the top-1 agreement or the KL estimate (in either direction) at all fails, and the report says how large it is. The count of identical positions is reported but not gated. The bars stay zero whenever the reference's passes all agree, also on a server whose passes differ only sometimes and happened to agree: the 1 in 20 below covers only bars set by measured noise, so on such a server a candidate identical to the reference can fail. More `--num-runs` make that less likely, but no number of agreeing passes rules it out.

A fixed absolute bar would hide real bugs: two past numerics fixes, #42379 (RMSNorm weight upcast) and #31931 (MoE router weight cast), changed the logprobs at every position, yet #42379 read a mean NLL change of +0.07% with a top-1 agreement of 99.3% (`Qwen/Qwen3-0.6B`), and #31931 a mean NLL change of +0.07% with a top-1 agreement of 98.1% (`ibm-granite/granite-3.1-1b-a400m-base`). Both pass both halves of a bar such as 1% NLL and 97% top-1. These numbers were measured with an earlier version of this eval.

A PR that is meant to change numerics (a new kernel, a quantization scheme) is expected to fail the default gates. Its author reads the drift and, if it is acceptable, states it in the PR or reruns `compare` with tolerances chosen for that change. When the reference's own passes differ (on any of its servers), the bars widen to the measured noise, which is the largest drift over `--num-runs` minus 1 reruns. A candidate identical to the reference has a drift drawn like the rerun drifts, so each of them is equally likely to be the largest, whatever the noise distribution. The candidate then exceeds the bar with chance 1 in `--num-runs` for each such gate; with 2 passes it fails each such gate about half the time. Over several gates the chance is at most their number divided by `--num-runs`. `compare` keeps that chance at or below 1 in 20: it stops with an error, which names the `--num-runs` needed, unless the reference has 20 passes for each gate whose bar the noise sets (60 for all three), or every tolerance is looser than the measured noise: above it for the NLL change and KL estimate, below it for top-1 agreement. The 1 in 20 is a chosen risk, not a measurement, and with several servers it assumes they share one rerun-noise distribution.

### Server restarts

The rerun noise is measured inside one server process, but comparing two builds always crosses processes. A server makes choices at start-up (autotuning, compilation, CUDA-graph capture) that stay fixed for its lifetime, so the noise between server starts never enters the rerun noise. Measured on one RTX 5090, 8 freshly started servers per row, one recording each, grouped by bit-identity:

| vLLM | Model | Caches | States among 8 servers |
| --- | --- | --- | --- |
| 0.34.0 | Qwen/Qwen2.5-1.5B-Instruct | shared | 1 |
| 0.34.0 | Qwen/Qwen2.5-1.5B-Instruct | empty | 4 |
| 0.34.0 | Qwen/Qwen3-0.6B | empty | 1 |
| 0.22.1 | Qwen/Qwen2.5-1.5B-Instruct | empty | 1 |

In the 4-state row most servers differed from the first one by a few positions (KL near 1e-11), but one kept only 397 of 11,744 positions identical (top-1 agreement 99.86%, KL 7e-4), the size of a real numerics fix. A shared cache hides this: every restart replays the first server's start-up choices, while a candidate build cannot reuse them and makes its own. So record the reference on freshly started servers with empty caches: the first with `record --output`, the others with `record --output <same file> --append`, which checks that they run the same model, vLLM version, server arguments, passages and top-k. It cannot tell whether the server was restarted: recording the same running server twice gives two identical recordings of the passages when its passes are identical, so start each one afresh. It also cannot tell builds apart that report the same version string, such as source installs that report `dev`. Three servers are a sensible minimum; in the 4-state row, 5 of the 28 pairs of servers were bit-identical (18%), so a 2-server reference would miss it about 1 time in 5.

`compare` then checks the reference before scoring anything. If its servers are identical at every position, the gates take their bars as before (zero, or the worst rerun noise of the servers) and the report says how many servers agreed. If they disagree, it exits 3 and lists the states: a candidate would fail the gates without any change of its own, and telling a change from this noise needs `compare-restarts`, below. A reference from a single server still works as before, with a note that restart noise is unchecked. A candidate that fails can be in a rare start-up state the reference servers missed: start it again with empty caches and compare once more. A second failure makes a change likely, but an unchanged build can land in the same unseen state twice, so it does not rule out restart noise; `compare-restarts` can settle it.

### Comparing over restarts

`compare-restarts` reads two `record` files, one per build, each with one recording per freshly started server. It asks whether the candidate's servers differ from the reference's by more than servers of one build differ from each other (for traffic, the reference's servers only), and it sends no requests. Record the candidate's servers with the reference's loop above, run on the candidate build with `--output "$HOME/candidate.json"` and `for i in 1` (later stages add servers with `--append`), then run:

```bash
python -m tests.evals.logprob_drift.logprob_drift_eval compare-restarts \
    --reference "$HOME/reference.json" --candidate "$HOME/candidate.json" --save-results restarts.json
```

Each part of a recording gives a matrix of KL divergences between the servers, one per passage or output. The parts are the passages and, when every server was recorded with `--generation`, two kinds of greedy generation, taken from the closed #69278:

- **Decode**: the first half of each passage's tokens, continued for 128 tokens, one request at a time, so decode kernels run without batching.
- **Traffic**: 250 GSM8K questions behind a shared 5-shot prefix, 256 tokens each, all sent at once in an order shuffled per server, so they are batched together, which prompt logprobs scored one at a time are not.

Two outputs are compared up to and including their first differing token. The KL is taken over each side's top-k tokens and is a lower bound on the full-vocabulary KL (except that a tail mass below 1e-9 counts as 1e-9), unlike the estimate `compare` reports. Each part is scored as the mean KL across builds over the mean KL between restarts, about 1 when nothing changed, and a split of the servers scores the largest of its parts. Traffic takes its noise from the reference's servers alone, since a bug that corrupts the KV cache at random can make the candidate's servers disagree with each other.

The verdict is a permutation test. If the builds are the same, the real split of the servers into reference and candidate is just one of many equally likely splits, so it rarely scores highest. The builds separate when it scores above every other split. The candidate needs fewer servers than the reference, which has at most 5, and the check grows in stages:

| Reference servers | Candidate servers | Same builds separate | Then |
| --- | --- | --- | --- |
| 2 to 5 | 1 | 1 time in 3 to 1 in 6 | same: stop (exit 0). Separate: add servers (exit 3) |
| 4 or 5 | 2 | 1 time in 15 or 1 in 21 | same: stop. Separate: add servers (exit 3) |
| 5 | 4 | 1 time in 126 | same (exit 0), or changed (exit 1) |

A reference from the loop above has 3 servers, so the first stage is 3 against 1. On exit 3 the report names the next stage's servers; add them to each file with `--append` and run it again. A verdict of "changed" needs a chance of at most 1 in 100, which only the last stage reaches. The rate holds for any model, settings or GPU, provided nothing but the build differs between the servers. So `compare-restarts` refuses files that differ in model, recorded `--server-args`, passages, top-k, generation settings or traffic prompts, a side with two vLLM versions, and a `--generation` recording given twice (each has its own random seed). It exits 2 on an error. When the builds separate, it also prints where they differ most. It misses a change smaller than the score needed, which every report prints, and a bug that strikes too few servers; a stage that reads the same stops, so a change the first servers do not show is missed too.

Measured on one RTX 5090 with `Qwen/Qwen2.5-1.5B-Instruct`, vLLM 0.34.0 in compiled mode and empty caches, all servers recorded with `--generation`: the reference's 5 servers fell into 4 states, so `compare` exited 3. Four more servers of the same build read the same at every stage (at 5/4, 1.02× against the 1.46× needed). Four servers started with `--kv-cache-dtype fp8` (recorded with the reference's `--server-args` string, so the check does not see it), a known change, read undecided at 3/1 and 4/2 and changed at 5/4 (decode 7,665×). Each `record --generation` took 36 to 50 seconds, and a file holds about 28 MB per server.

## Limits

- **The KL estimate is neither an upper nor a lower bound.** The candidate's probability of a reference top-k token that is outside the candidate's own top-k is unknown; the script gives it an equal share of the candidate's remaining mass, capped at the candidate's k-th probability. When the candidate's top-k holds all its mass, that share is floored at probability 1e-12, so the token adds up to 27.6 nats times its reference probability. The estimate can even be negative. Use it for trends; the NLL change and top-1 agreement are exact. `/v1/completions` cannot return the logprob of a chosen token outside the top-k, so the eval cannot score the reference's tokens on the candidate exactly.
- **Prefill only, in `compare`.** Prompt logprobs are computed in prefill, so they do not pass through the decode path; requests that ask for them also skip prefix-cache reads by default. Each request still decodes one token, which the eval ignores. A bug on the decode path (block reuse, CUDA-graph padding, a stale cache slot) does not show here. Two past bugs of that kind, #30915 (FlexAttention block reuse) and #36580 (CUDA-graph padding), left prompt logprobs at the rerun noise and showed only in batched greedy generation (see the discussion in #61698). `compare-restarts` on recordings made with `--generation` scores greedy decode and batched traffic, but only against restart noise, with a lower-bound KL, and from several reference servers and fewer candidate servers.
- **Quantized KV caches that prefill on raw keys and values.** In vLLM 0.34.0, for the TurboQuant (`turboquant_*`) and UltraQuant (`ultraquant_4bit`) KV-cache dtypes, a prefill whose keys and values all arrive in the current step runs on the unquantized `key` and `value`; only continuation chunks and prefix-cache hits read the compressed cache. With the default `--max-num-batched-tokens` (on CUDA GPUs 2048 to 16384 depending on GPU memory, above the longest passage here, 310 tokens), each passage is prefilled in one step, so for these dtypes the scores do not depend on how the cache is quantized, and the eval does not check it (the other quantized dtypes that run on CUDA, such as `fp8`, read the cache in every prefill and are covered, for models without MLA attention and at the default `--decode-context-parallel-size` of 1; MLA backends, and a `--decode-context-parallel-size` above 1, prefill a step without earlier context from the current keys and values, as these dtypes do). With `--max-num-batched-tokens` below the shortest passage (77 tokens here; vLLM then requires `--max-num-seqs` no larger than it), the positions past each passage's first chunk are prefilled in continuation chunks, which read the cache; but on an RTX 5090 (Qwen3-0.6B, vLLM 0.34.0) servers started with empty compile caches disagreed, for `auto` as well as for `turboquant_k8v4`, so `compare` stopped with exit 3 (see "Server restarts"). The disagreement between servers comes from torch.compile's start-up tuning, not from the cache: with that tuning made deterministic (`--compilation-config '{"inductor_compile_config": {"deterministic": true}}'`, which leaves compilation and CUDA graphs on), `turboquant_k8v4` servers agreed; with `--enforce-eager` instead (no compilation config) they agreed too, and against a `turboquant_k8v4` recording made that way a `turboquant_4bit_nc` candidate failed `compare` (exit 1), so `--max-num-batched-tokens 64 --max-num-seqs 16` with `--enforce-eager` on every server does check the TurboQuant cache (on the eager path, not the compiled one). `ultraquant_4bit` does not start on CUDA in vLLM 0.34.0, with or without `--attention-backend ULTRAQUANT`, so for it this comes from the code alone.
- **Compiled mode across builds.** The exact comparison fits eager mode. In vLLM's default compiled mode (torch.compile and CUDA graphs on), two builds whose engine code is the same can still fail `compare`: of the identical-code pairs from #69278's replay set, run on an RTX 5090, one (the commits around #42379, Qwen3-0.6B) passed in eager mode and failed in compiled mode: the reference build's 3 freshly started servers agreed with each other, but a server of the other build had only 215 of 11,744 positions identical (top-1 agreement 99.966%). That is one pair, so it shows that this happens, not how often. In compiled mode, freshly started servers of one build can also disagree (see "Server restarts"). So the "Compare two builds" procedure starts every server with `--enforce-eager`. The CI config instead sets `--compilation-config '{"inductor_compile_config": {"deterministic": true}}'`, which makes torch.compile's start-up tuning deterministic and keeps compilation and CUDA graphs on: on an RTX 5090 it made the 3 freshly started servers of one build agree, but whether it makes two builds with the same engine code agree was not measured.
- **Same GPU type and server arguments.** Kernels differ between GPU generations, so a reference recorded on one GPU type does not transfer to another. Record both builds back to back on the same machine: if the machine changes in between, say a driver update, identical builds can fail `compare`.
- **One request at a time.** `record` and `compare` score the passages one at a time: concurrent scoring would add batch-composition noise that the exact comparison does not measure. Only the traffic of `--generation` is sent at once.

## Related work

- #65815 (open) measures the KL of a KV-cache dtype against the `auto` cache within one build, from the client side. This eval compares two builds at the same settings.
- #35961 computes full-vocabulary KL divergence inside the engine against stored reference logits, which needs engine changes. This eval runs against an unmodified server, at the cost of the top-k estimate above.
- #69278 (closed) compared builds over repeated server starts with a permutation test, and also scored decode and batched traffic, for the same catalog item. `compare-restarts` takes its statistics and its decode and traffic requests, on this eval's recordings.

## Configuration Format

Model configs in the `configs/` directory use this YAML format:

```yaml
model_name: "Qwen/Qwen2.5-1.5B-Instruct"
num_passages: 64                    # GSM8K test passages to score
top_k: 20                           # Logprobs per position
server_args: "--max-model-len 4096" # Arguments for `vllm serve`
env:                                # Environment variables (optional)
  VLLM_LOGGING_LEVEL: "DEBUG"
```

The test starts the server with `model_name` and sends that name in every request, so it must be the name the server serves: leave `--served-model-name` out of `server_args`. Leave `--seed` out too: the test's server helper (`RemoteOpenAIServer` in `tests/utils.py`) sets the seed itself; it refuses a separate `--seed` argument, and a `--seed=N` one would be overridden.
