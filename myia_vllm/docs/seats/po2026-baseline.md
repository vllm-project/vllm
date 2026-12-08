# po-2026 provisional baseline

On 2026-11-26, a provisional local-only baseline was started, then **stopped and its restart policy disabled at user direction**: Qwen2.5 is too old for the intended baseline. It was never routed through the fleet hub. The details below are a historical experiment, not a running service.

- GPU: RTX 3080 Ti Laptop, 16 GiB; measured 12,265 MiB used after startup, including desktop.
- Model: `Qwen/Qwen2.5-7B-Instruct-AWQ`, revision `b25037543e9394b818fdfca67ab2a00ecc7dd641`; served name `po2026-baseline`.
- Image: `vllm/vllm-openai:v0.23.0`, locally resolved image ID `sha256:7a1c6e6b731836f87fe90982d41623038e38cc96dcce022142a0009644ad12df`.
- Endpoint: `http://127.0.0.1:5026/v1`, no authentication, bound to loopback only. Do not expose it without a separate security and routing decision.
- Docker restart policy: `unless-stopped`; this is configured, but a host reboot/recovery has not been tested. No dedicated liveness watchdog is installed.
- Config: `--gpu-memory-utilization 0.75 --max-model-len 8192 --max-num-seqs 4`, host memory limit 18 GiB, `po2026-model-cache` volume. The original container is not defined by a checked-in compose file yet.
- Real generation returned `42` to `6 × 7`. Portable quality corpus: 81/120, no API errors or length finishes; scores by category: arithmetic 3/15, extract 15/15, transform 15/15, count 3/15, JSON 15/15, grounded 15/15, constraint 0/15, sort 15/15. These are the existing mechanical oracles, not a general quality score; output and report are in ignored local `.tmp/qwen25-baseline-20261126.json` and have not been independently audited.
- Alternatives, including Inkling Q2 and multi-agent harnesses, remain under evaluation in issue #628. Do not treat this provisional model as the selected optimum.
