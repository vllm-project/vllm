# compile test folder structure

- `compile/test_*.py` : various unit tests meant for testing particular code path/features. Future tests are most likely added here. New test files added here will be included in CI automatically
- `compile/fullgraph/` : full model tests, including all tests previously in compile/piecewise. These tests do not target particular features. New test files added here will be included in CI automatically
- `compile/passes/` : compilation-pass tests. Multi-GPU tests live in `compile/passes/distributed/`.
- `compile/correctness_e2e/`, `compile/dynamic_shapes/`, `compile/fusions_e2e/`, and `compile/h100/` : end-to-end correctness, dynamic-shape, fusion, and H100-specific tests.
