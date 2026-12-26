# Vendored flash-linear-attention kernels

This directory contains Triton kernels adapted from the
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
project (FLA) by Songlin Yang, Yu Zhang, and other FLA contributors. Some files
have been reworked for vLLM and no longer have a direct upstream counterpart.

## License

FLA is distributed under the MIT license. Its license text is kept in this
directory as [`LICENSE`](./LICENSE) and is also shipped in the vLLM wheel (see
the corresponding entry in the `package_data` table of
[`setup.py`](../../../setup.py)).

vLLM itself is distributed under Apache-2.0 (see the repository
[`LICENSE`](../../../LICENSE)). MIT permits sublicensing as long as the original
copyright and permission notices are retained, which is why every file in this
directory carries:

```python
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
```

followed by a comment pointing back to the MIT-licensed original. The `LICENSE`
file next to these sources is therefore an upstream attribution artifact, not
the license under which the files are distributed. Other code vendored into
`vllm/third_party` follows the same pattern.

## Provenance and updates

The FLA kernels were first added to vLLM in
[#24518](https://github.com/vllm-project/vllm/pull/24518) (September 2025) and
moved to `vllm/third_party/` in
[#48500](https://github.com/vllm-project/vllm/pull/48500) (July 2026). The
upstream revision imported at that time was not recorded, and the code has been
modified substantially since, so this is not a drop-in copy of any FLA release.

There is no automated synchronization with upstream. When porting an upstream
change or fixing a kernel:

1. Diff the local file against the current FLA implementation and port only the
   parts that apply to vLLM.
2. Keep the SPDX header and the upstream copyright attribution intact.
3. If you add a file derived from FLA, carry the same header comment and keep
   [`LICENSE`](./LICENSE) in sync with the upstream license text.
