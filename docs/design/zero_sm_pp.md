# Zero-SM Sampled-Token PP Broadcast

`VLLM_PP_SAMPLED_BROADCAST=rma` selects NCCL host-initiated RMA for Model
Runner V2's sampled-token feedback in CUDA PP >= 2 deployments without speculative
decoding. It requires NCCL 2.29 or newer and a transport supporting its RMA
operations. `nccl` is the default; `cpu` selects the Gloo relay. Unsupported RMA
configurations fail at initialization rather than silently reverting to a receive
kernel that occupies an SM. The CPU option with speculative decoding warns and
uses NCCL, which also carries the draft-token broadcast.

This is an experimental alternative to the default NCCL broadcast and the
`VLLM_PP_SAMPLED_BROADCAST=cpu` relay. IntermediateTensors still use the
existing PP transport.

Only `nccl`, `cpu`, and `rma` are accepted; there is no `auto` value or legacy
boolean alias. All three implement the same sampled-relay interface. Selecting
CPU or RMA does not create an unused NCCL broadcast group or stream. This runtime
transport choice is excluded from model compilation cache factors.

The CPU relay also supports PP >= 2 without speculative decoding. It broadcasts
from the last stage to the entire PP group over Gloo, using pinned D2H/H2D buffers
and one ordered worker thread per rank. Its buffer pool and delayed-consumption
queue scale with PP size. Shutdown drains pending broadcasts and copies before
joining the thread; all ranks must submit matching broadcasts. Gloo's process
group timeout applies to failed or missing peers. The shutdown join is also
bounded by the configured CPU distributed timeout (PyTorch's default when unset).
The bounded pinned-buffer pool can apply host-side backpressure when exhausted;
this path does not guarantee nonblocking submission.

```bash
VLLM_PP_SAMPLED_BROADCAST=rma \
  vllm serve MODEL --tensor-parallel-size 8 --pipeline-parallel-size 2
```

The relay allocates one fixed symmetric window per rank with `ncclMemAlloc`
and registers it once. Pure Python ctypes bindings and the CUDA Array Interface
expose its private slots to PyTorch without compiling an extension. Each message
contains sampled token IDs and sampled/rejected counts; each receiver copies them
to ordinary allocator-owned tensors before acknowledging the slot. FIFO full
and empty signals prevent overwriting unread data. The last PP rank sends to
every earlier rank and waits for one acknowledgment from each before reusing a
slot. Signals are tracked per peer, so a fast receiver cannot return credit on
behalf of a slower receiver. Each slot reserves one int64 token and two int32
counts per request, without page-alignment padding. Stream events preserve the
existing delayed PP consumption and request-generation checks without adding
host synchronization to the execution path.

Initialization and shutdown are synchronous. The relay is submitted outside
model CUDA graph capture and can overlap captured model execution. Its private
window must outlive all in-flight transfers; graceful model-runner shutdown
drains acknowledgments before deregistration and release. It does not rely on
`Tensor.record_stream` to manage externally allocated window memory.

All ranks must submit matching messages in the same order and call `close`
together. Close checks submitted message counts over the CPU group before
waiting on GPU work, and reports mismatched counts without freeing in-flight
windows. Such an error requires worker termination. A missing peer is subject
to the CPU process group's timeout; there is no per-message RMA watchdog, so
divergence that blocks execution before close still needs external supervision.

The RMA signal/wait operations do not require a resident NCCL compute CTA on
supported hardware. Packing and copying the payload still uses GPU resources;
this option does not promise a particular end-to-end speedup. Distributed peers
must remain on a trusted, isolated network, as with other vLLM transports.
