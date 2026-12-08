# This folder is frozen — the live nb_coder harness lives elsewhere

**Frozen at `7a09e1caec22441d9402ab25a222206c8905bfe1` (2026-11-22).** Do not edit these files,
re-copy anything over them, or run a lot from here. The source of truth is
`servers/sk-agent/harness/nb_coder/` in `jsboige/jsboige-mcp-servers` (the `mcps/internal`
submodule of roo-extensions), since the 22/11 cutover (roo-extensions #4781,
jsboige-mcp-servers #1860). Fix bugs there.

## What this copy is

A snapshot taken at the cutover, not a fork to resynchronise. Measured on 2026-12-02 with
read-only `git ls-tree` and `git cat-file` on both trees:

- The 58 Python files here are byte-identical to the blobs at the freeze SHA.
- At the cutover commit (`1507a9f6c6`) every one of them is present in the sk-agent tree,
  **octet for octet**, behind a 6-line provenance header that cites this SHA.
- Since then the sk-agent tree moved on (`53031e4570`, 2026-12-01): 31 of the 58 are unchanged,
  27 changed (411 lines of this copy modified or removed, 13 947 lines added), and 37 files
  exist only there (27 tests, 9 modules, `INVOCATION.md`). No file exists only here.
- Of the 1 406 `def` and `class` names in this copy, 3 are absent from the sk-agent harness
  tree. All three are tests, and each was replaced in the same file by the commit that changed
  the behaviour (jsboige-mcp-servers #1885, #1981, #2018). Their bodies were not compared.

## Where to go

| Need | Go to |
| --- | --- |
| Run a lot, read the invocation contract | `INVOCATION.md` in the sk-agent tree |
| Report or fix a defect | the tree that serves, not this copy |
| History before the 22/11 | this repository, `git log -- myia_vllm/scripts/adoption/nb_coder` |

Record of the measurement: jsboige/vllm#659.
