# Archived results: commit 5e072b0120 (pre ghost-identity fix)

These CSVs/JSON/logs were produced BEFORE the ghost queues were re-keyed from
physical `block_id` to logical `block_hash`.

Do NOT cite these numbers: they describe a policy implementation that could
report ghost hits for unrelated content after slot reuse. Kept only as
provenance for the review that found the bug. Current, citable numbers are in
the parent directory.
