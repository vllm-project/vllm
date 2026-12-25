# Reload-Safe Weights

This guide is for authors of models, layers, quantization methods, kernel
backends and weight-transfer engines. It states what your code must do so
that a running model's weights can be updated in place, and how to test it.

RL frameworks update a running model's weights many times without restarting
vLLM. By default (`VLLM_RELOAD_MODE=auto`) these updates
[reload directly](../../training/weight_updates/direct_reload.md), unless the
configuration is refused (see the
[Support Matrix](../../training/weight_updates/direct_reload.md#support-matrix)
for what is tested and what is refused).

Direct reload replaces the deprecated
[layerwise reload](../../training/weight_updates/layerwise.md), which `auto`
still falls back to for refused configurations. Direct reload writes the
incoming weights straight into the live tensors, so it:

- needs no staging memory;
- checks completeness once, at finish, by name;
- supports [load plans](#load-plans), which skip the Python loaders and let
  engines send each rank only its shards.

The steps:

1. **Cold start** loads the checkpoint and records each tensor's checkpoint
   layout. Then it runs post-load processing: each quant method's
   `process_weights_after_loading(layer)` and each module's own
   `process_weights_after_loading()` hook.
2. **Begin** views every re-laid-out tensor back to its checkpoint layout, on
   the same storage.
3. **Load**: `load_weights` and the weight loaders write the new checkpoint
   tensors in place, possibly in many calls.
4. **Finish** reruns post-load processing.

Captured CUDA graphs keep reading the cold-start addresses. A reload is
correct only if it ends in the state a cold start on the new weights would
reach, **at the cold-start addresses**. The rules below make that hold. Code
that breaks one usually fails silently: the model serves stale or garbage
weights after an update. [Test it](#how-to-test).

The helpers live in `vllm.model_executor.utils` (`copy_weight_`,
`replace_parameter`, `register_or_replace_parameter`, `retire_parameter`,
`move_parameter`, `set_kernel_parameter`, `refill_derived`, `get_live_param`,
`kernel_parameters`), `vllm.model_executor.model_loader.reload`
(`start_reload`, `finish_reload`, `weight_update_active`, load plans) and
`vllm.model_executor.model_loader.reload.direct` (`mark_loaded`).

## Model Authors: `load_weights`

- **Write checkpoint tensors through the weight loader.** Begin hands the
  loaders tensors at fixed addresses, so rebinding `param.data` or creating
  parameters here breaks captured graphs and the next reload. Instead, call
  the parameter's `weight_loader` (else `default_weight_loader`), and register
  every parameter in `__init__` or the quant method's `create_weights`.
  Where you must copy by hand, which skips the loader's sharding, padding
  and quantize-on-load logic, use `copy_weight_` rather than
  `param.copy_()`.
- **Write each tensor as it arrives; combine them after loading.** An update
  may send a weight and its partner (its scale, `w1` and `w3`) in separate
  calls, in either order, so a loader that holds one until the other arrives
  may never write it. Instead, load each into its own parameter, or its slice
  of a fused one, and compute what needs both in
  `process_weights_after_loading`, which runs once after the whole update.
  Don't count what arrived either: return the names you loaded and let
  finish check completeness. (The online NVFP4 MoE loader holds the first of
  `w1`/`w3` until the other arrives, because both are quantized with one
  global scale; it raises at finish if a partner never came. See
  [Direct Weight Reload](../../training/weight_updates/direct_reload.md#online-quantization).)
- **Leave the incoming tensor untouched.** It may be the trainer's buffer,
  which the trainer reuses. Instead, write it into the parameter and modify
  the parameter, or work on a copy: `torch.zeros_like(w)`, not `w.zero_()`.
- **Prefer plain copies.** A loader that only views and copies can be
  replayed by a [load plan](#load-plans); one that computes still works,
  but its tensors are sent in full.
- **Return the loaded parameter names.** Return a `set[str]` of the
  parameters this call wrote on this rank: add a name right after its loader
  runs, not for a name you skipped (another EP rank's expert, a dropped
  scale). Finish raises if an update skipped one that cold start loaded;
  a name reported but never written hides a gap. Returning `None` turns the
  check off.
- **Accept partial calls.** An update may call `load_weights` once per chunk,
  so an "every weight arrived" check inside it fails on the first chunk.
  Instead, skip such checks while `weight_update_active()` is true and rely
  on the names you return: a direct reload's finish checks them once the
  whole update is in.
- **Do post-load work in `process_weights_after_loading`, not
  `load_weights`.** Fusing, stacking or caching inside `load_weights` runs
  per chunk on partial weights, and not at all after a dummy-weight start.
  Instead, put it in the module's `process_weights_after_loading()` hook:
  every load path runs those hooks after the weights land, children first.
  Submodules of a layer with a quant method are skipped: its quant method
  processes them.

```python
# Don't: bypasses the loader and moves the parameter
param.data = loaded_weight.to(param.device)

# Do
weight_loader = getattr(param, "weight_loader", default_weight_loader)
weight_loader(param, loaded_weight)
```

## Load Plans

A load plan is a second way to deliver weights, beside the weight loaders.
Instead of passing every checkpoint tensor through `load_weights` on every
update, the engine asks the plan where each tensor's bytes go: which slice of
the checkpoint tensor this rank needs, and which region of live memory it
lands in. The engine then copies those bytes itself. This is faster in two
ways:

- **No per-tensor Python.** An update is a batch of plain copies; no loader
  runs.
- **Shards are exposed.** The engine knows which slices each rank needs, so
  it can send or read only those instead of every full tensor.

The plan is compiled from your loaders. At the first update the engine runs
`load_weights` once (`plan_loads`, between `start_reload` and
`finish_reload`) on data-free stand-ins for the checkpoint tensors, against
the live parameters, and records each `copy_` as a box of the checkpoint
tensor and a region of live memory; that record serves every later update. Only
what a loader does as copies can be recorded: a name whose loader does
anything else stays on the loader path (a *fallback*). The
[NCCL](../../training/weight_updates/engines/nccl.md) engine with
`use_load_plan`, [sharded](../../training/weight_updates/engines/sharded.md),
[NCCL M2N](../../training/weight_updates/engines/m2n.md) and
[sparse disk](../../training/weight_updates/engines/sparse_disk.md) use one.

A plan accepts fewer operations than the direct reload contract, so a loader
has two more rules to be planned:

- **Only view and copy each incoming tensor.** A name is planned (*direct*)
  only if every element it writes is a copy of one incoming element. Instead
  of computing in the loader, copy the raw checkpoint bytes into the
  parameter and derive the rest in `process_weights_after_loading`.
- **Write to the same place on every update.** The plan holds for every
  later update, so where a loader writes may depend only on the name, the
  shapes and the configuration. Instead of branching on tensor values or on
  what earlier calls loaded, decide from those.

What the tracer accepts, and what makes a name fall back:

| Loader does | Planned? | Instead |
| - | - | - |
| Tensor methods `narrow`, `view`, `reshape`, `unsqueeze`/`squeeze`, `transpose`/`t`/`permute`, `flatten`/`unflatten`, `contiguous`, `chunk`/`split`/`unbind`, and indexing with ints and unit-step slices, then `param.copy_(w)` or `param[...] = w` | Yes | |
| Function or property forms (`torch.narrow(w, ...)`, `w.T`, `w.detach()`, `w.data`), step slices (`w[::2]`), or a `reshape`/`flatten`/`view` that is not a view of the checkpoint tensor | Falls back | Use the tensor method on a unit-step slice; transpose after reshaping, not before |
| `copy_` that casts from the checkpoint dtype, or reinterprets an integer type of the same width | Yes | |
| Any other op on the incoming tensor (`-w`, `w.exp()`, `w.to(dtype)`, indexing with a tensor) | Falls back | Copy the bytes; derive in post-load processing |
| Reads the destination, e.g. transforms the parameter after copying into it | Falls back | Copy the bytes; derive in post-load processing |
| Combines several incoming tensors (`torch.cat`, `a + b`, a scale from another tensor) | Planning raises | Load each as is; combine in `process_weights_after_loading` |
| Reads tensor values (`.item()`, `bool()`) | Falls back | Decide from names, shapes and config |
| Writes without `copy_` (an in-place op, `out=`) | Falls back | Use `param.copy_(w)` through the weight loader |
| Copies into a temporary that is not a checkpoint tensor | Falls back | Copy straight into the parameter |
| Broadcasting `copy_`, or a reshape at `copy_` that is not a view | Falls back | Shape the source as a view of the destination's shape |
| Copies into a destination viewed with another element size | Falls back | Copy in the parameter's dtype |
| Writes the same bytes twice, from one name or two | Those names fall back | Give each name its own region, written once |
| Keeps an incoming tensor across `load_weights` calls | The next `load_weights` raises | Write each tensor as it arrives |

A fallback is not an error: that name is sent in full through
`load_weights` on every update, which is correct but slower and never
slice-only. The first update logs
`load plan: N names: X direct (...), Y fallback (...)` at info, with the
fallbacks grouped by reason; every name and its reason is logged at debug.
Check that log when you add a model or change a loader.

`check_plannable` refuses a configuration no plan supports, before the first
update: a rank that reloads layerwise (see
[Known Limitations](../../training/weight_updates/direct_reload.md#known-limitations)),
EPLB, and online quantization (layers that quantize on load). The engine
raises at init. Instead, use the NCCL engine without `use_load_plan`, which
sends every tensor through `load_weights` (with EPLB, see the
[known limitation](../../training/weight_updates/direct_reload.md#known-limitations)).

Not yet supported on main: several checkpoint tensors that view one fused
storage (the sparse-attention indexer's `wk` and `weights_proj`). The plan
writes the right bytes but reports them all under the first tensor, so a
planned update fails finish's completeness check (fix:
[#69074](https://github.com/vllm-project/vllm/pull/69074)).

## Layers and Quant Methods: Post-Load Processing

These rules cover `process_weights_after_loading` on quant methods and on
modules.

- **Create checkpoint tensors in `create_weights` / `__init__`,** in the
  layout their weight loader writes, each with its own storage (no `expand`
  views). Cold start records this layout before post-load processing.
- **Keep parameter objects and their storage.** Change a parameter with
  `replace_parameter(layer, name, new)` (not for tied or shared weights). It
  keeps the object and its loader attributes, and copies into its storage
  when the result fits. To add a derived parameter of a vLLM parameter class,
  use `register_or_replace_parameter`. Don't assign `layer.weight = Parameter(...)` or
  `register_parameter` under a checkpoint name: begin raises. Don't free a
  checkpoint tensor's storage (`param.data = param.data.new_empty(0)`): begin
  views the checkpoint layout back onto it. To reuse that memory for a kernel
  layout, write the result into it with `replace_parameter`. Keep buffers as
  buffers, in the dtype you refill them with.
- **Don't delete checkpoint parameters.** If post-load processing consumes a
  tensor (a folded scale, unused zero points), call
  `retire_parameter(layer, name)`. It stays loadable, and
  `get_live_param` and `kernel_parameters` skip it.
- **Don't rename parameters.** If a kernel reads a tensor under another name,
  `move_parameter(layer, ckpt_name, runtime_name)` registers the same object
  under both names.
- **Refill derived tensors in place.** Store a tensor computed from weights
  (a fused copy, an fp32 mirror, a shuffled scale) with
  `refill_derived(obj, name, new)`. It copies into the held tensor when shape,
  dtype and device match, so the address stays. `new` must own its storage:
  pass a fresh tensor, never a parameter or a view of one.
- **Allocate once.** A rerun must not reallocate what kernels hold. Allocate
  scratch space once (skip it if the attribute exists). Refill value-carrying
  tensors, such as sort indices and constants, with `refill_derived`.
- **Make post-load processing rerunnable.** Each run starts from the
  checkpoint-layout bytes and must reach the cold-start result, layout
  included. Don't skip work behind an "already processed" flag: finish resets
  only `_already_called_process_weights_after_loading`, and only on layers
  with a quant method. Don't read a local alias (`w = layer.weight.data`)
  after `replace_parameter` on it.
- **Read inputs by checkpoint name.** A rerun still sees the previous run's
  `retired` flags and `move_parameter` aliases. Read checkpoint tensors with
  plain `getattr(layer, ckpt_name)`, not `get_live_param`.
  `set_kernel_parameter` makes a retired parameter live again.
- **Flag padding.** Padding no checkpoint tensor writes must be zero on every
  update: set `param.fill_on_reload = True` at construction. Begin zeroes the
  whole tensor, so every update must resend it. `MergedColumnParallelLinear(padding_size=...)` and
  `RoutedExperts` already do this.
- **Mark entries a checkpoint may omit.** Post-load processing overwrites the
  value they were constructed with. Set `param.reset_on_reload = value` at
  construction to start every update from it, as `ModelOptNvFp4FusedMoE` does
  with NaN for its scales. Use it on linear and MoE layers only: a partial
  update restores no other layer it leaves out.
- **Wrappers delegate.** A quant method that wraps another (as
  `FusedMoEModularMethod` does for LoRA MoE) forwards
  `process_weights_after_loading` to the wrapped one.

```python
# Don't: a new object, a deleted checkpoint tensor, a new tensor each run
layer.weight = torch.nn.Parameter(shuffle(layer.weight), requires_grad=False)
del layer.input_scale
self.w_fp32 = self.norm.weight.float()

# Do
replace_parameter(layer, "weight", shuffle(layer.weight))
retire_parameter(layer, "input_scale")
refill_derived(self, "w_fp32", self.norm.weight.float().clone())
```

## Kernel Backends

The layer rules above apply to tensors kernels derive or allocate. In
addition:

- **Keep MoE kernel constants on the layer.** Post-load processing builds a
  new fused MoE experts object on every run, so tensors it allocates would
  move. Name them in the experts class's `kept_constants`. The quant method
  calls `keep_constants(layer)` after building the kernel: the tensors then
  live on the layer (as `_experts_<name>`) and are refilled in place.
- **Keep layer-lifetime state on the layer,** not on an object post-load
  processing rebuilds.
- **At run time, read only live parameters.** Use `get_live_param` and
  `kernel_parameters`, which skip retired parameters.

```python
class MyExperts(FusedMoEExpertsModular):
    kept_constants = ("gemm1_alpha",)  # attributes set in __init__

# in the quant method's process_weights_after_loading
self.moe_kernel.fused_experts.keep_constants(layer)
```

## Weight Transfer Engines

See also [Base Classes and Custom Engines](../../training/weight_updates/engines/base.md).

- **Bracket each update** with `start_reload(model)` and
  `finish_reload(model, model_config, device)`, once each. The model must not
  run in between. There is no rollback: after a failed update, only a new
  full update (a new `start_reload`) repairs the model.
- **Write through the model.** Call `model.load_weights`, or use a
  [load plan](#load-plans):
  `check_plannable` before `start_reload`, `plan_loads` after it at the first
  update, then `load_planned` on every update. Keep each tensor you pass
  `load_planned` unchanged until it returns. If you write a tensor in place
  yourself, report it with `mark_loaded(model, param_name)`, using the
  model's parameter name, not the checkpoint name.
- **Order your streams.** Writes on a side stream must wait on the caller's
  stream, which begin uses to fill padding and `reset_on_reload` parameters.
- **Send every weight.** Each update covers every checkpoint parameter the
  model owns, with the exceptions listed in
  [Direct Weight Reload](../../training/weight_updates/direct_reload.md#how-it-works).
  Finish raises otherwise, if the model reports what it loads.

## Anti-Patterns We Have Fixed

| Anti-pattern | Symptom | Fix | Examples |
| - | - | - | - |
| New tensor for a weight or derived tensor in post-load processing | Garbage after an update: graphs read the freed tensor | `replace_parameter`, `refill_derived` | [#40390], [#60389], [#71541], [#73175] |
| Rerun reaches a different layout than cold start | Graphs read wrong rows | Keep the cold-start layout (padding) in place | [#71171] |
| Kernel objects own their constants, workspaces or state | Stale constants or workspace | `kept_constants`, allocate once, keep state on the layer | [#64692], [#48438], [#59455] |
| `Parameter(...)` re-created, deleted or renamed in post-load processing | Loader can't find the parameter, or loses its metadata | `replace_parameter`, `retire_parameter`, `move_parameter` | [#62405], [#62407] |
| A buffer rebound as a `Parameter`, or a `Parameter` stored as an attribute | NaNs after sleep; `KeyError` on reload | Keep buffers as buffers; store plain tensors | [#57163], [#65296] |
| "Already processed" flags | Transform skipped on reload | Drop the flag: transform each tensor in its loader, or rerun every time | [#60080], [#60064], [#69037] |
| Out-of-place conversion that changes the parameter's shape | Extra copies; rerun unstable | Convert in place, keep the checkpoint shape | [#54699] |
| Derived state built in `load_weights` or `forward` | Built from partial chunks, or never after a dummy start | Module `process_weights_after_loading()` hook | [#64357], [#51368], [#61207] |
| Loader bypasses `weight_loader` | Some shards never updated | Call `param.weight_loader` | [#57797], [#71540] |
| Loader keeps state across calls or derives from values | Wrong or stale scales on split updates | Copy each tensor on its own; derive later | [#65254], [#66118] |
| Completeness checked in each `load_weights` call | Partial update rejected | `weight_update_active()`; finish checks once | [#71546], [#64357], [#73186] |
| Padding left to allocation or loader fills | Stale padding bytes | `fill_on_reload`, `padding_size` | [#64352], [#67563], [#66784] |
| Checkpoint storage freed after conversion | Begin raises: storage has 0 bytes | Write the converted tensor into it with `replace_parameter` | [#73186] |
| Loader reports names it did not write (other EP ranks' experts) | Completeness check misses gaps; a load plan's update fails it | Add each name after its loader runs | [#72955] |
| Engine side streams not ordered after the caller | Padding fill erases loaded weights | `wait_stream(caller_stream)` | [#65487] |
| Loader mutates the incoming tensor | Trainer buffer zeroed | `zeros_like` instead of `zero_()` | [#65353] |
| Parameters sharing memory through `expand` (stride 0) | Reload write fails | Give each its own storage | [#49489] |

[#40390]: https://github.com/vllm-project/vllm/pull/40390
[#48438]: https://github.com/vllm-project/vllm/pull/48438
[#49489]: https://github.com/vllm-project/vllm/pull/49489
[#51368]: https://github.com/vllm-project/vllm/pull/51368
[#54699]: https://github.com/vllm-project/vllm/pull/54699
[#57163]: https://github.com/vllm-project/vllm/pull/57163
[#57797]: https://github.com/vllm-project/vllm/pull/57797
[#59455]: https://github.com/vllm-project/vllm/pull/59455
[#60064]: https://github.com/vllm-project/vllm/pull/60064
[#60080]: https://github.com/vllm-project/vllm/pull/60080
[#60389]: https://github.com/vllm-project/vllm/pull/60389
[#61207]: https://github.com/vllm-project/vllm/pull/61207
[#62405]: https://github.com/vllm-project/vllm/pull/62405
[#62407]: https://github.com/vllm-project/vllm/pull/62407
[#64352]: https://github.com/vllm-project/vllm/pull/64352
[#64357]: https://github.com/vllm-project/vllm/pull/64357
[#64692]: https://github.com/vllm-project/vllm/pull/64692
[#65254]: https://github.com/vllm-project/vllm/pull/65254
[#65296]: https://github.com/vllm-project/vllm/pull/65296
[#65353]: https://github.com/vllm-project/vllm/pull/65353
[#65487]: https://github.com/vllm-project/vllm/pull/65487
[#66118]: https://github.com/vllm-project/vllm/pull/66118
[#66784]: https://github.com/vllm-project/vllm/pull/66784
[#67563]: https://github.com/vllm-project/vllm/pull/67563
[#69037]: https://github.com/vllm-project/vllm/pull/69037
[#71171]: https://github.com/vllm-project/vllm/pull/71171
[#71540]: https://github.com/vllm-project/vllm/pull/71540
[#71541]: https://github.com/vllm-project/vllm/pull/71541
[#71546]: https://github.com/vllm-project/vllm/pull/71546
[#72955]: https://github.com/vllm-project/vllm/pull/72955
[#73175]: https://github.com/vllm-project/vllm/pull/73175
[#73186]: https://github.com/vllm-project/vllm/pull/73186

## How to Test

1. **Refit test, for a model.** Add a case to `REFIT_CASES` in
   [tests/model_executor/model_loader/test_reload_refit.py](../../../tests/model_executor/model_loader/test_reload_refit.py),
   with a small checkpoint where you can (mark slow cases `marks=NIGHTLY`).
   This is the check that proves a model reload-safe. The engine cold-starts
   on checkpoint A with CUDA graphs, reloads a perturbed B, then A, in
   chunks and optionally inside a level-2 sleep. After each reload, on every
   rank:

    | Checks | Catches |
    | - | - |
    | Every tensor and scalar reachable from the model, buffers and kernel state included, equals a fresh engine started on the same weights | Missed writes, and derived state that post-load processing did not rebuild |
    | No tensor moved | Captured CUDA graphs reading freed memory |
    | No allocator block appeared or disappeared; peak memory stays bounded | Reallocation and leaks |
    | Reloaded A decodes exactly as cold A, reloaded B close to a fresh B | End-to-end output errors |

2. **Quant methods and kernels.** Add your method to `CASES` (and
   `RELOAD_CASES` for a kernel backend) in
   [test_keep_param_objects.py](../../../tests/quantization/test_keep_param_objects.py),
   which reloads one layer and checks parameter objects, kernel tensor
   addresses and values against a fresh start.
   [test_reload_moe_kernels.py](../../../tests/model_executor/model_loader/test_reload_moe_kernels.py)
   does the same on a served MoE model.
3. **Toy model.**
   [test_direct_reload.py](../../../tests/model_executor/model_loader/test_direct_reload.py)
   covers each hazard on a small model, without a checkpoint.
4. **Strict mode.** Run with `VLLM_RELOAD_MODE=direct`, which raises on most
   refused configurations (see
   [Known Limitations](../../training/weight_updates/direct_reload.md#known-limitations))
   instead of logging and reloading layerwise.
5. **On your deployment.** The
   [Weight Checker](../../training/weight_updates/weight_checker.md) is a
   smoke test of your trainer and transport: it hashes the parameters, zeroes
   them, and checks that resending the same weights restores them. It checks
   parameters only, and only a same-weight round trip, so it misses stale
   derived state and moved tensors; it does not replace the refit test. To
   push a checkpoint without a trainer, see
   [Verifying a New Model Without a Trainer](../../training/weight_updates/README.md#verifying-a-new-model-without-a-trainer).
