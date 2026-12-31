# Specialized Decode Numerics

A *specialized decode* is a hand-written kernel that stands in for an entire decoder layer: a `specialized_decode/` or `mono/` package under `vllm/models/<model>/amd/`. This page is how you show that one computes the right thing.

!!! note
    This guide is a work in progress. It describes the contract as the first models to adopt it use it, and it will grow as more specialized decodes land. [RFC #68016](https://github.com/vllm-project/vllm/issues/68016) is the reference for the T1/T2/T3 numerical contract behind it. If your decode needs something the contract cannot express yet, say so there.

## Why the usual tolerance test is not enough

A specialized decode replaces a whole layer, so there is nothing to compare it against that runs the same arithmetic in the same order. The usual answer is `torch.testing.assert_close` with a tolerance the author picks, and that has a failure mode specific to this kind of kernel: when the kernel and its tolerance are written by the same person at the same time, the tolerance records whatever the kernel happened to produce. Loosen it once to get a green run and the test keeps passing through a real regression.

So a specialized decode supplies no tolerance at all. It supplies a **declaration**: one walk of its own decode through [bounds.py](../../../tests/models/common/specialized_decode/bounds.py), naming each operation with its reduction depth and storage format. The float64 reference and the error bound both come out of that single expression, so they cannot disagree about what the kernel computes, and the bound moves when the arithmetic moves.

## What you write

Two things: a spec describing your decode, and a short subclass that names your package.

### The spec

`DecodeSpec` in [numerics.py](../../../tests/models/common/specialized_decode/numerics.py) is a `Protocol`, so any object carrying these members satisfies it. A dataclass is the usual shape.

| Member | What it is |
| --- | --- |
| `widths` | The token counts your kernel merges to, its own `MERGE_WIDTHS`. |
| `max_width` | The largest token count it accepts. |
| `max_undetermined` | Fraction of rows allowed to route differently and be excused as a near-tie. Start at `0.0`. |
| `max_excused` | Fraction of elements the ordinary vLLM path may excuse. Start at `0.0`. |
| `build(width, seed)` | Weights and activations for a decode of `width` tokens. |
| `declare(inputs)` | Your decode walked through `bounds`, returning a `Bounded`. |
| `run(inputs)` | Launch the kernel, return its output. |
| `supports(width)` | Whether the kernel accepts this token count at all. |
| `vllm(inputs)` | The ordinary vLLM path on the same inputs, or `None`. Advisory: it can excuse a failing element, never cause one. |
| `route(inputs)` | A `Routing` for a decode with a router, otherwise `None`. |

Import `widths` and `max_width` from the kernel rather than copying the numbers, so that a change to the kernel's merge widths shows up here as a failure instead of as a quietly narrower sweep.

### The declaration

`declare` is the part that carries the argument. A `Bounded` carries the float64 value and the accumulated error bound together: `Bounded.exact` and `Bounded.stored` start the chain from a tensor, and every helper in `bounds` takes a `Bounded` and returns one.

```python
from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode import reference as R

def declare(self, inputs: FFNInputs) -> B.Bounded:
    x = B.Bounded.stored(inputs.hidden, R.bf16_rne)  # arrives already bf16
    w = B.Bounded.exact(inputs.weight)               # arrives bit-exact
    h = B.dot(x, w, depth=inputs.k)                  # one MFMA, K terms deep
    h = B.rms_norm(h, eps=1e-6)
    return B.rounded(h, relative=2**-8)              # stored back to bf16
```

`stored` takes the rounding rule from `reference` rather than a tolerance, because the rounding is emulated: the reference holds the rounded value, so arriving in bf16 costs no error at all. `rounded` is the other direction, a result stored back out, and that one does widen the bound.

`depth` is what keeps the bound honest: a reduction over K terms can be off by roughly K times the per-step roundoff, so understating it fails loudly rather than buying slack. Overstating it buys slack silently, which is why the second test below exists.

### The adapter

```python
from tests.models.common.specialized_decode import numerics as N

PACKAGE = "vllm/models/<model>/amd/mono"

class TestMyDecodeNumerics(N.DecodeNumerics):
    package = PACKAGE
    widths = MERGE_WIDTHS
    max_width = MAX_TOKENS

    @pytest.fixture
    def spec(self) -> N.DecodeSpec:
        return MyDecodeSpec(...)
```

Name the class `Test...`, or pytest will not collect it and none of the four tests below will ever run. The CI check reads the declaration without importing the file, so it cannot tell a collected class from an uncollected one: a name pytest skips still turns the coverage step green, which is the one way to end up with a green step and no tests at all.

The exception is a decode that needs more than one GPU. Its suite cannot be collected in the test process, so it is built inside the spawned workers and the declaring class is deliberately not named `Test...`. The check reads it the same way, which means nothing is checking that the workers really run it: if you take this route, make the entry point that spawns them a collected test of its own.

`package` is what CI reads to decide your decode is covered. It has to be a string literal or a module-level string constant, since it is matched statically. Naming it on a shared base class, or deriving from a base spelled anything other than `DecodeNumerics`, is not read. Put the file at `tests/models/<model>/amd/mono/test_decode_numerics.py`.

## What you get

Subclassing gives you four tests, identical for every model:

| Test | What it establishes |
| --- | --- |
| `test_the_decode_lands_within_its_declared_bound` | Every output element, at every swept width, is within the error the declared arithmetic can produce. |
| `test_the_declared_bound_can_tell_the_answer_from_a_wrong_one` | The bound is narrower than the reference itself, so it rejects the all-zero output. A bound wide enough to admit anything has decided nothing. |
| `test_the_routing_matches_the_reference_exactly` | The experts the kernel chose could be the top-k within the declared score bounds. Which expert ran is a discrete choice, so it is an equality and not a tolerance. |
| `test_a_width_past_the_maximum_is_refused` | The kernel refuses more tokens than it merges to, rather than silently dropping them. |

The widths are swept from your `widths` and `max_width` rather than listed by hand: the small counts, every declared width, each declared width's neighbours (where an off-by-one in the padding shows up), and the top of the supported range.

## The CI check

[.buildkite/check-decode-numerics.py](../../../.buildkite/check-decode-numerics.py) walks `vllm/models/` for specialized-decode packages and `tests/` for `DecodeNumerics` subclasses, then reports the difference:

```text
error: vllm/models/<model>/amd/mono has no DecodeNumerics adapter: add a numerics test for it, see docs/contributing/model/specialized_decode_numerics.md
```

A package with no adapter fails the `Decode Numerics Coverage` step, so the PR that adds it goes red. The step runs on the AMD arm, which is the only test image that ships the model source. It needs no GPU and takes under a second.

The fix is the adapter. The allowlist is not a way to get there without one: do not add yourself to `.buildkite/decode_numerics_allowlist.txt`, or to `KNOWN_GAPS` in `tests/tools/test_check_decode_numerics.py`, to turn a red step green. If your decode genuinely cannot carry a test yet, say so in review: a maintainer adds the line, not you.

`.buildkite/decode_numerics_allowlist.txt` lists the packages that predate the contract, with a reason on each line, so the check starts clean on an unchanged tree. `test_the_allowlist_only_ever_shrinks` in `tests/tools/test_check_decode_numerics.py` freezes the set of names it may hold: deleting a line is free, adding one is the maintainer's call above. The list only ever shrinks, and the file is deleted once every package it names has an adapter.

## Reference

- [RFC #68016](https://github.com/vllm-project/vllm/issues/68016), the T1/T2/T3 numerical contract.
- [numerics.py](../../../tests/models/common/specialized_decode/numerics.py): the suite, `DecodeSpec`, and `Routing`.
- [bounds.py](../../../tests/models/common/specialized_decode/bounds.py): the declaration helpers.
- [reference.py](../../../tests/models/common/specialized_decode/reference.py): float64 references for shared primitives (quantization formats, RoPE, MLA decode, sinkhorn routing).
- [inputs.py](../../../tests/models/common/specialized_decode/inputs.py): input generators, including the edge-case draws.
