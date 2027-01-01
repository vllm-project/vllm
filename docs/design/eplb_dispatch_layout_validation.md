# Check EPLB replay against dispatch layout metadata

Use `compare_dispatch_layout(trace, observed_rank_mask)` from
`vllm.benchmarks.eplb_replay` to check the all-replica control against a
dispatch layout from the captured placement.

Supply a boolean mask shaped `[samples, ranks]`. Align rows with the original
trace samples and use the same EP rank numbering. For DeepEP high-throughput
dispatch, select those rows from the per-token `is_token_in_rank` mask produced
by `get_dispatch_layout`. Include the source rank in the mask when it is a
destination. The comparison checks rank membership, deduplicated remote node
membership, and total remote node sends separately. Equal aggregate sends can
hide errors in the selected destination.

The tool compares dispatch membership. Network bytes, combine traffic, and
serving latency require separate measurement. The caller supplies the captured
mask and is responsible for matching its sample and placement identity.
