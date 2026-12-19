# Benchmark Suites

vLLM provides comprehensive benchmarking tools for performance testing and evaluation.

- **[Benchmark CLI](./cli.md)**: `vllm bench` CLI tools and specialized benchmark scripts for interactive performance testing.
- The **[multi-turn serving benchmark](../../benchmarks/multi_turn/README.md)** measures `runtime_sec` from the first start to the last completion among requests retained after warmup. It divides the retained request count by that duration to report `requests_per_sec`.
- **[Parameter Sweeps](./sweeps.md)**: Automate `vllm bench` runs for multiple configurations, useful for [optimization and tuning](../configuration/optimization.md).
- **[Performance Dashboard](./dashboard.md)**: Automated CI that publishes benchmarks on each commit.
- **[Benchmark using vLLM Recipes](https://github.com/vllm-project/vllm/blob/main/tools/recipes/README.md)**: Use the Recipe conversion tool to generate `config.yaml` and `env.sh` from [vLLM Recipes](https://recipes.vllm.ai/) for Benchmarking.
