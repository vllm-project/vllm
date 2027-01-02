# Benchmark Suites

vLLM provides comprehensive benchmarking tools for performance testing and evaluation.

- **[Benchmark CLI](./cli.md)**: `vllm bench` CLI tools and specialized benchmark scripts for interactive performance testing.
- **[Parameter Sweeps](./sweeps.md)**: Automate `vllm bench` runs for multiple configurations, useful for [optimization and tuning](../configuration/optimization.md).
- **[Performance Dashboard](./dashboard.md)**: Automated CI that publishes benchmarks on each commit.
- **[Benchmark using vLLM Recipes](https://github.com/vllm-project/vllm/blob/main/tools/recipes/README.md)**: Use the Recipe conversion tool to generate `config.yaml` and `env.sh` from [vLLM Recipes](https://recipes.vllm.ai/) for benchmarking.
  The optional [context-length sweep](https://github.com/vllm-project/vllm/blob/main/tools/recipes/docs/SWEEP_TUNING.md#optional-context-length-capacity-sweep) excludes candidates with failed requests, even if their P99 latencies meet the targets.
