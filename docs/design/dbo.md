# Dual Batch Overlap

## Motivation

The core motivation of the DBO system in vLLM is to overlap the sparse all-to-all communication in the MoE layer with the surrounding computation. This targets DP+EP deployments. For TP deployments on one DP rank, with or without expert parallelism, the `all-reduce-overlap` [schedule](#schedules) overlaps the TP all-reduces instead.

## Introduction

The Dual Batch Overlap system works by splitting the batch in the model runner, creating two worker threads, and then running the model on each of these worker threads. When DBO is enabled, yield points within the `FusedMoEModularKernel` allow the two CPU worker threads (also called UBatch threads) to ping-pong between each other so that when one is running compute, the other is waiting on communication. Throughout the code, ubatch may be used as a short form of microbatch; this is an ASCII-friendly version of the short form µ-batch.

The DBO system includes modifications to `GPUModelRunner` and `ModularKernel`, and defines two utility classes: `UBatchRunner` and `UBatchContext`. `UBatchRunner` splits the batch and manages the lifecycle of the UBatch threads. `UBatchContext` wraps `ForwardContext` to coordinate synchronization between the two UBatch threads.

Below is the overlap schedule that is currently implemented in vLLM.

```python
# Schedule notation legend:
#    S = Shared expert
#    A0 = MLA qkv proj,
#    A1 = Core attn + out proj + MoE gate
#    D = Dispatch
#    C = Combine

# Comp: |-A0₀-A1₀-||-MLP₁-||-S₁-MLP₀-||-S₀-A0₁-A1₁-|
# Comm: |----D₁---||--D₀--||----C₁---||-----C₀-----|
# Order: D₁ send, A0₀, A1₀, D₁ recv, D₀ send, MLP₁, D₀ recv,
#        C₁ send, S₁, MLP₀, C₁ recv, C₀ send, S₀, A0₁, A1₁, C₀ recv.
# MLP_SHARED_OVERLAP = "mlp_shared_overlap"
```

## Running with DBO

To enable the DBO system pass in the `--enable-dbo` argument to your vllm serve command. To overlap the all-to-all, this must be run in conjunction with `--data-parallel-size N` where N is greater than 1 and `--enable-expert-parallel`. With tensor parallelism on one DP rank and no expert parallelism, `--enable-dbo` runs the `all-reduce-overlap` [schedule](#schedules) by default; with expert parallelism on one DP rank, pass `--dbo-schedule all-reduce-overlap` to opt in. Additionally, there are two configuration knobs.

* `--dbo-decode-token-threshold` the minimum number of tokens in a decode-only batch required to enable DBO for that batch
* `--dbo-prefill-token-threshold` the minimum number of tokens in a batch containing at least one prefill required to enable DBO for that batch

Currently, DBO is only supported with DeepEP, so DeepEP must be installed and the `--all2all-backend` argument must be set to `deepep_low_latency` if your workload is primarily decode requests, or `deepep_high_throughput` if your workload is primarily prefill requests.

Below is a command that will spin up a two DP rank server with expert parallelism and DBO enabled.
EX: `vllm serve deepseek-ai/DeepSeek-V2-Lite --trust-remote-code --data-parallel-size 2 --enable-expert-parallel --enable-dbo --all2all-backend deepep_low_latency`

Note that there must be at least two GPUs visible in `CUDA_VISIBLE_DEVICES`

## Limitations

DBO cannot be combined with LoRA, pipeline parallelism, prefill context parallelism, encoder-decoder models, or encoder-only models. Multimodal models are supported under `all-reduce-overlap` (without EP) and `tp-ep-overlap`, and hybrid models are supported under `tp-ep-overlap`. CUDA graphs must be Full or disabled: the runner rejects `PIECEWISE`. With HiSparse, only decode steps are microbatched.

## DBO Components

* GPUModelRunner
* UBatchRunner
* UBatchContext

### GPU Model Runner

Before each step, the DP ranks agree on whether to microbatch, in `sync_cudagraph_and_dp_padding`. Microbatching must be uniform across all DP ranks. It only happens if every rank allows it and the rank with the fewest tokens meets the applicable threshold. Every rank then pads to the token count of the largest rank, since the expert all-to-all requires all ranks to split and pad equally. The result is a `BatchExecutionDescriptor` with `num_ubatches` set to 2, which selects a captured Full CUDA graph if one matches, and otherwise runs the step eagerly.

For a step with `num_ubatches > 1`, the runner calls `UBatchRunner.prepare` to split the batch and then `UBatchRunner.run` to execute it, instead of calling the model directly.

### UBatchRunner

`UBatchRunner`, in `vllm/v1/worker/gpu/ubatch_utils.py`, is built by `maybe_build_ubatch_runner` when DBO is enabled and there is more than one DP rank, or the [schedule](#schedules) is `all-reduce-overlap` or `tp-ep-overlap`.

The batch is sliced before its attention metadata is built. `prepare` splits the batch at the midpoint of the DP-padded token count. A uniform batch of multi-token queries (speculative decoding verification) is split on a request boundary instead, so that each microbatch stays a uniform decode. `prepare` then builds the attention metadata for each microbatch and stores it in that microbatch's own `ForwardContext`. A microbatch that falls entirely inside the padding has no query tokens, and runs like a dummy batch.

`run` starts one UBatch thread per microbatch, each of which runs the model on its slice of the model inputs, then joins them and merges their outputs. The threads are synchronized using `UBatchContext`.

Capture uses the same path through `begin_capturable_run`, which parks the threads before the caller enters the capture context. `CudaGraphManager` adds a microbatched capture candidate for each eligible uniform Full graph. Once a DBO CUDA graph has been captured, it can be replayed without any multithreading or CPU synchronization.

### UBatchContext

`UBatchContext`, in `vllm/v1/worker/ubatching.py`, is a `ForwardContext` wrapper class that is used by `UBatchRunner` to synchronize the two UBatch threads. It should only be instantiated by using `make_ubatch_contexts`.

When one of the UBatch threads reaches a `dbo_yield` call, it pauses, and starts the other thread which will run until it reaches the same `dbo_yield` call. This "ping-pong" dynamic continues, with threads swapping at each `dbo_yield call`, until the model's execution is complete.

The `dbo_yield` and `dbo_maybe_run_recv_hook` calls are in the `FusedMoEModularKernel` forward path and the prepare/finalize classes it uses for all-to-all communication.

#### Interfaces

The `make_ubatch_contexts` function initializes one `UBatchContext` for each UBatch thread. It takes the compute and communication CUDA streams, the `ForwardContexts` built for each microbatch and a CPU thread barrier. This function should be used exclusively to instantiate `UBatchContexts`. It will handle all of the event initialization.

The `dbo_register_recv_hook` method registers a callback that can be returned by the `FusedMoEPrepareAndFinalizeModular` class in the other UBatch thread’s `UBatchContext`. The callback will be run when the other thread calls `dbo_maybe_run_recv_hook`. This is typically used to wait on an all-to-all kernel.

The `dbo_maybe_run_recv_hook` method runs a callback that’s set by the `dbo_register_recv_hook` function if that callback exists.

The `dbo_yield` method puts the current thread to sleep and wakes up the other UBatch thread.

## Schedules

`--dbo-schedule` selects what the two microbatches overlap. Left unset, it is `all-reduce-overlap` with tensor parallelism on one DP rank without expert parallelism, and `dispatch-combine-overlap` otherwise. With expert parallelism on one DP rank, pass `--dbo-schedule all-reduce-overlap` or `--dbo-schedule tp-ep-overlap` to opt in. All schedules run on the same runtime (`UBatchContext`, the token thresholds); they differ in where the microbatches hand off.

* `dispatch-combine-overlap` is the schedule above: the hand-offs are the all-to-all yield points inside the `FusedMoEModularKernel`, and one microbatch's dispatch / combine overlaps the other's compute.
* `all-reduce-overlap` makes each TP all-reduce in `GroupCoordinator._all_reduce_out_place` a hand-off. The all-reduce runs on the communication stream while the other microbatch computes. With one DP rank, the supported EP path shards experts across the TP group and reduces their outputs with TP all-reduce.
* `tp-ep-overlap` overlaps TP collectives (`all_reduce`, `all_gather`, `reduce_scatter`) and EP `allgather_reducescatter` dispatch/combine with the other microbatch's compute on one DP rank (`TP > 1`, `--enable-expert-parallel`). It splits prefill batches above `--dbo-prefill-token-threshold` (hybrid models split on whole-request boundaries) and leaves decode single-batch.

Under `all-reduce-overlap` there is no DP handshake: the runner decides per step by the thresholds alone, a split step runs eagerly, and the worker skips capturing unused two-microbatch CUDA graphs on one DP rank. No all-to-all backend is needed. Without EP, multimodal models are supported since the vision encoder runs outside the split. Model-specific residual sequence parallelism (such as HY V4 iHC or CUDA DeepSeek V3.2 / GLM MoE DSA) is excluded under `all-reduce-overlap`.

With EP on one DP rank, opt into `--dbo-schedule all-reduce-overlap` for text generation with replicated token rows, and tune `--dbo-prefill-token-threshold` / `--dbo-decode-token-threshold` for the workload (for example, raising the decode threshold keeps decode steps on single-batch `FULL` CUDA graphs). Multimodal models and MoE backends that handle their own communication are excluded.

Under `tp-ep-overlap`, `--all2all-backend` resolves to `allgather_reducescatter` automatically, split prefill steps run eagerly, and decode stays single-batch. Pass `--dbo-schedule tp-ep-overlap` without `--enable-dbo` to benchmark the same sequence-parallel TP+EP baseline.

```bash
vllm serve Qwen/Qwen3-30B-A3B \
    --tensor-parallel-size 4 --enable-expert-parallel \
    --dbo-schedule tp-ep-overlap --enable-dbo \
    --max-num-batched-tokens 16384
```
