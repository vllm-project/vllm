# Assemble a source-conditioned EPLB trace

Use `capture_trace()` in `vllm.benchmarks.eplb_trace_capture` to assemble a
[replay trace](eplb_source_trace_replay.md) from trusted, externally collected
logical routing batches. Supply each batch's layer, dispatcher rank, committed
placement epoch, original router-local row indices, and logical top-k IDs.
Use `-1` for padding. Pass the matching committed placement and topology when
assembling the window. Mixed placement epochs are rejected.

The producer counts every valid token–expert route and retains a uniform sample
without replacement of at most `max_samples` non-padding rows. A fixed seed and
batch ordering reproduce the same sample. Set `max_samples=0` for counts only.
Call `save()` on the result to write the NPZ archive.

The batch producer is responsible for excluding duplicated token ownership
across parallelism dimensions. The epoch is checked while assembling the trace.
The archive stores the committed map. This API has no serving-path hooks.
