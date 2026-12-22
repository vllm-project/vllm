# Nemotron Shortcut GDP checkpoint conversion

GDP prefill should be able to hand off to any supported decode state format
from any state dtype supported by the selected prefill backend. Define the
conversion at checkpoint publication. The prefill kernel can keep using its
native state and the decode kernel receives the layout it already consumes.
The standalone converter is the baseline. A prefill kernel that can emit the
same checkpoint directly can later replace the conversion for that pair.

This design covers the recurrent GDP state and the convolution state needed
to resume it. It applies to local prefill-to-decode transitions, CPU offload
of decode checkpoints, and NIXL prefill/decode disaggregation (P/D).

## What the component PRs cover

| Work | What the design reuses |
| --- | --- |
| vLLM main and [#75264](https://github.com/vllm-project/vllm/pull/75264) | The standard GDP FP32 cache, checkpoint selection, and the declaration of the convolution-state components for tensor parallel (TP) transfer. |
| [#73935](https://github.com/vllm-project/vllm/pull/73935) | CAKE prefill, decode, and MTP verification with a common FP16 state pool. Direct FP16 output is the precedent for a fused store. |
| [#69431](https://github.com/vllm-project/vllm/pull/69431) | The local FP32-result-to-checkpoint cast and the canonical replay page. |
| [#74590](https://github.com/vllm-project/vllm/pull/74590) | NIXL and CPU offload of canonical replay pages, the replay component declarations, and destination cursor reset on request arrival. |
| FP8/MXFP8 decode work | The decoder's value and scale encoding, layout, and state update rules. These define the target format for the converter once the kernel contract is available. |

The missing path is a producer that holds state in one format and publishes a
checkpoint in another, independent of which prefill backend produced it.

## Format and configuration

Keep the existing state dtype option for a worker's native GDP cache. Add an
optional decode checkpoint format to the GDP configuration for mixed-format
deployments. Resolve it at startup alongside the selected decode backend. In
a co-located worker this selects the decode cache format independently of the
prefill working format. In P/D the producer configures one export format per
pool and the decoder derives its receive format from its selected kernel.
Omitting the option retains the existing same-format behavior. Resolve
`auto` to its concrete format before comparing peers.

Describe the format by the consumer's page kind (standard or replay), the
logical recurrent and convolution shapes, and the component dtypes, layout,
and packing version. A block-scaled format also declares its FP8 element
encoding, scale dtype, scale axis and group size, and scale layout. A change
in group size defines a different format even if both options are described
as FP8. OCP MXFP8 uses E8M0 scales for groups of 32 values. Other supported
group sizes should use explicit block-scaled FP8 profiles. The scale
selection, zero-block encoding, rounding, and saturation rules come from the
decode format's codec. Share those rules with the decode implementation.
[OCP Microscaling Formats specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

Keep the format separate from the prefill compute dtype. Check capability
against the actual input and output formats and the decode hardware. Any
accepted pair must have an identity path or a converter. A prefill-only
format can participate as soon as it can expose its logical checkpoint. A new
decode format can participate as soon as it has an encoder and a receiving
kernel. Reject an unsupported pair at startup with both resolved formats in
the error.

## Conversion and checkpoint publication

1. Let prefill consume and update its native state. Use the existing checkpoint
   positions selected by the scheduler, including a terminal P/D checkpoint
   and any prefix checkpoint being published for decode reuse. Work that only
   resumes on the prefill worker keeps using its native state.
2. Read the recurrent matrix and convolution tail at the **same computed
   token position**. Carry that boundary through the existing block metadata.
   For example, default NIXL Mamba backoff can hand off state through
   `N - 1` prompt tokens and leave the last token to decode. With checkpoint
   backoff enabled, the receiver may also have a prefill tail to run.
   [NIXL connector usage](../features/nixl_connector_usage.md)
3. Reuse the native page when its full descriptor and canonical form match
   the destination and its lifetime permits reuse. Otherwise, write the
   selected slots into a separate destination-format page on the producer
   GPU. For FP16, start with a round-to-nearest-even cast as in the current
   replay prefill store. For a block-scaled target, encode the values and
   scales from the logical recurrent matrix together. Dequantize scaled
   sources before encoding a different scale layout. Preserve the native
   prefill page for subsequent chunks and prefix hits.
4. Pack the convolution tail for the destination layout. For replay, store the
   tail in the canonical ring rows, with the recurrent checkpoint at the
   handoff boundary and empty logical history. Materialize accepted history
   first if exporting a decode-produced replay checkpoint. Use the replay
   state manager to clear the destination cursors on import, including a local
   phase transition on a resident request. Standard GDP receives its normal
   initial-state slot.
5. Make the page readable after its GPU writes complete. Local decode waits
   in stream order. Offload and NIXL wait on producer completion before the
   converted page can be read. Keep the exported page immutable through any
   outstanding copy or transfer lease. Retries reuse those bytes, including
   the original rounding result. A recycled slot belongs to its new block
   only after the prior readers release it.

Implement the converter in the Nemotron Shortcut GDP model path. Use a
batched operation over the selected slots in each layer, with device-side
indexing and the existing null and padding handling. The reference
implementation can decode and encode through FP32 when needed. Its layout
and numerical policy are the reference for an optimized GPU implementation
that can cast or quantize directly. Keep conversion off paths where a matching
canonical page is already available. The publication path should add no
device-to-host reads or blocking GPU synchronization.

## Cache and connector integration

**Local decode.** Use the existing logical block identity for the handoff.
Write the converted checkpoint into the decode state's slot before the
scheduler admits its first consumer step. A receiver that must execute a
prefill tail or resume a prefix in its native prefill cache imports the
checkpoint through the same conversion interface. It resumes at the recorded
boundary using the values actually represented by the checkpoint.

**NIXL.** A producer with mixed formats needs a registered GDP export view in
addition to its native GPU cache. Budget the export bytes in the cache plan.
For the first implementation, index the export view by the existing logical
Mamba block IDs and use their lifetime. Replace only the GDP connector-facing
view and spec on this path. The receiver registers its native decode layout
and NIXL moves bytes between those views. Validate the format identity at
handshake alongside the existing block size and group constraints. For
heterogeneous TP, the descriptors pair whole scale groups with their values
under the existing component slicing. Choose groups within each TP-sharded
head so none crosses a shard boundary. Limit admission to compatible
checkpoint grids and TP layouts. [NIXL compatibility](../features/nixl_connector_compatibility.md)

**CPU offload.** Store the completed decode-format page through the existing
offload path and reload it directly into matching decode storage. Include the
format and page kind in the offload cache identity, or use separate storage
namespaces for native and decode pages. A producer that needs a lossless
native prefill prefix hit keeps its native checkpoint eligible for the native
offload path. If only a quantized decode copy survives, that copy can resume
decode, and a native-only hit falls back to an eligible native checkpoint or
recomputation.

Start with one registered export layout per producer pool. This adds GPU
storage for mixed-format P/D. Account for it explicitly and retain the current
single-view path for matching formats. Reuse the model-runner, cache, and
connector lifecycle for allocation and ordering. Keep dtype dispatch,
quantization, and page packing within GDP.

## Implementation order and acceptance

1. **Standalone converter.** Introduce the format descriptor and GDP
   publication path. Start with FP32 and FP16 sources and destinations
   supported by the selected kernels. Reuse the existing replay cast and
   arrival reset. Test standard and replay packing, exact deterministic
   checkpoint encoding, and local decode continuation.
2. **Offload and P/D.** Register the producer export view and route CPU
   stores through it for decode checkpoints. Test the first decoder step and
   subsequent steps against local decode from the same encoded checkpoint.
   Cover chunked prefill, terminal and intermediate boundaries, MTP accepted
   states, prefix hits, different supported TP sizes, and recycled destination
   slots. Assert that the receiver imported the checkpoint and processed only
   the scheduled prompt tail. Exercise stream ordering with
   `VLLM_GPU_SYNC_CHECK=error` and delayed copies.
3. **FP8/MXFP8 codec.** Add the decoder's format profiles and use the same
   publication path. Check values and scales against a reference for every
   advertised grouping, including zero blocks and range limits. Test
   transcoding across distinct group sizes when both codecs support the pair.
   Compare logits and multiple decode updates or replay folds with a local
   reference consuming the same encoded state. Evaluate task accuracy
   separately against the higher-precision serving baseline.
4. **Direct kernel output.** Allow each prefill backend to advertise the
   input/output format pairs and checkpoint positions it can emit directly.
   Require the same page layout and rounding policy as the converter.
   Compare encoded results with controlled rounding and compare decode
   continuation with production rounding. Measure publication time, P/D
   time to first token, and throughput with chunked prefill before choosing
   the fused store. Keep the standalone path for other pairs and backends.
