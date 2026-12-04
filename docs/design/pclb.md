# Predict-and-correct expert load balancing (PCLB)

Expert-parallel (EP) MoE layers run at the speed of their most loaded rank.
[Periodic EPLB](../serving/expert_parallel_deployment.md#expert-parallel-load-balancer-eplb)
rearranges experts from the load of thousands of steps, so it cannot follow a
request mix that changes from one batch to the next. PCLB
(`--enable-eplb --eplb-config '{"mode":"pclb"}'`) instead gives every EP rank
one or two redundant expert slots and re-places their experts on every prefill
step:

- **Predict.** After the last MoE layer of a prefill step, a planner on a side
  CUDA stream folds each layer's exact routing histogram into a forecast of the
  next step, picks the replica moves that best relieve the most loaded rank,
  and pulls the new replicas' weights from their owners over NVLink while the
  step finishes.
- **Correct.** Before each MoE layer of the next prefill step, a router splits
  the tokens of each replicated expert between its home slot and its replica
  by the layer's actual histogram, so the forecast only decides where replicas
  are, not how many tokens they take.

The code is in `vllm/distributed/eplb/pclb/` (runtime, layout, settings and op
wrappers) and `csrc/moe/pclb/` (kernels).

## Expert layout

With `R` EP ranks and `E` routed experts, rank `r` holds its `EH = E / R` home
experts followed by `K` replica slots, `LP = EH + K` physical experts per rank
and `P = R * LP` in total. `K` is `num_redundant_experts / R`, either 2 (the
default) or 1:

- the home slot of expert `e` is `(e // EH) * LP + e % EH`;
- replica `q = K * r + k` is slot `r * LP + EH + k`.

A replica that holds an expert homed on its own rank is idle: no router sends
tokens to it. The initial layout fills the `K` replica slots of every rank
with copies of its own first `K` experts, so PCLB starts out routing exactly
like static EP, and each rank loads only its own experts from the checkpoint.
`EplbState.build_initial_global_physical_to_logical_map(..., mode="pclb")`
builds this layout for all weight loaders. The EPLB logical-to-physical maps
list only home slots; PCLB maps the expert ids itself.

On decode steps, PCLB can instead hand the logical ids to the experts (see
Decode steps), with a logical expert map of `P` int32 entries per rank: entry
`e < E` is `e % EH` on the rank that homes `e`, the entry of the physical
expert map at `e`'s home slot, and every other entry is -1.
`global_num_experts` stays `P`, so no workspace or kernel shape changes.

## Step protocol

`EplbState.prepare_forward` calls `PclbRuntime.begin_step` before every
forward pass. A pass is a balanced prefill step unless the stream is being
captured, it replays a CUDA graph, or its largest token count over the
data-parallel ranks is below 2048 tokens (tensor-parallel EP) or 256 tokens
(data-parallel EP). The decision uses the DP-synchronized host token counts
and the CUDA graph mode, which the model runner synchronizes to the minimum
over the data-parallel ranks, so all ranks agree on it without a device
synchronization. With data-parallel EP, `begin_step` raises for a step that
comes without the synchronized token counts: ranks that classified it
differently would compute wrong experts in the layers that take logical ids
(see Decode steps).

### Prefill steps

1. `begin_step` advances two epochs. After decode steps it also clears the
   per-layer counts and republishes this rank's replica directory under the
   new epoch.
2. `BaseRouter._apply_eplb_mapping` calls the layer's `PclbLayer.map_ids`
   after routed-expert capture, so capture still records logical ids. The
   router rewrites `topk_ids` in place into physical slots and adds the layer's
   histogram to `cnt`:
    - **Tensor-parallel EP** (`pclb_route_tp`): every rank routes the same
      tokens. The kernel counts the layer, and its last CTA water-fills the at
      most `K * R` replicas over loads counted in `block_m` tiles, as the grouped
      GEMM computes them, then publishes a threshold per replica. Every id
      then goes to the replica if a Weyl hash of its position and expert falls
      below the threshold. The result depends only on the histogram and the
      directory, so every rank routes identically without communication.
    - **Data-parallel EP** (`pclb_route_dp`): each rank publishes its local
      histogram on its symmetric board and reads its peers' histograms of the
      layer. It water-fills the global loads with at most four sweeps, which
      stop early once no quota moves by half a `block_m` or more, then splits
      each moved expert's global quota `m` by prefix: rank `r` moves
      `floor(pa * m / H) - floor(pb * m / H)` of its tokens, with `pb` and `pa`
      the expert's token counts summed over the ranks before `r` and up to `r`,
      so the ranks move exactly `m` tokens together. It writes the global
      totals into `cnt`.
3. After the last MoE layer has enqueued its experts, the main stream records
   an event, the copy stream waits for it, and `pclb_plan_and_pull` runs on the
   copy stream:
    - The planner runs one CTA per balanced layer. It updates the forecast
      `ema = decay * cos^6 * ema + hist`, where `cos` is the cosine similarity
      of the old forecast and the new histogram, and rescales it to the step's
      token count.
    - Starting from the current replicas, it repeatedly takes the most loaded
      rank, picks the coldest replica slot on another rank (idle slots first)
      and tries that rank's best-fitting expert there. It evaluates each
      candidate with a fractional water-fill and, with tensor-parallel EP, a
      whole-expert model of the router. Of up to four accepted moves (at most
      two away from one rank) it keeps the prefix with the largest peak-load
      gain net of `swap_cost * cos^2` (at least `swap_cost_floor`) per move.
    - It commits the new replicas to `cur_all` (the replicated directory of all
      ranks' replicas) and `own_cur`, publishes this rank's directory entries
      tagged with the next epoch, and writes the pull plan.
    - The pull kernel copies the owners' home rows of every new replica into
      this rank's replica slots through peer pointers.
4. The copy stream records an event, and the first balanced MoE layer of the
   next prefill step makes the main stream wait for it.

### Decode steps

By default, decode steps are not balanced: every token goes to its home
expert, and the step is capturable in CUDA graphs. At the first decode step
after prefill steps, the main stream waits for the copy stream, so the work of
that step on the device starts only once the last end-of-step plan and pull
have finished. A layer without decode re-placement sends its tokens home in
one of two ways:

- **Logical ids, no PCLB kernel.** Some MoE kernels hand every EP rank every
  token and keep each rank's own by looking `expert_map` up by expert id:
  `MoEPrepareAndFinalizeNoDPEPModular` with tensor-parallel EP, and
  `MoEPrepareAndFinalizeNaiveDPEPModular` with data-parallel EP over
  `--all2all-backend allgather_reducescatter` without sequence parallelism,
  each with `DeepGemmExperts`, `TritonExperts` or `TritonOrDeepGemmExperts`.
  For such a layer, `PclbLayer.map_ids` returns the logical ids unchanged and
  points the routed experts' `expert_map` at the logical expert map (see
  Expert layout). Each rank then computes exactly what `pclb_route_home` ids
  and its physical map would make it compute, and PCLB launches nothing. A
  prefill step points the experts back at their physical map before it
  routes.
- **`pclb_route_home`.** The other layers rewrite the ids into home slots,
  for example with `deep_gemm_mega_moe`, the all-to-all dispatchers (DeepEP,
  MoonEP, MoRI, NIXL-EP, FlashInfer NVLink), the passthrough backend, or
  FlashInfer or TRT-LLM experts. Dispatchers send a token to the rank that
  owns its physical slot, and experts such as FlashInfer's keep a contiguous
  range of physical ids, so logical ids would compute other experts.

`PclbRuntime` decides once at startup which layers take logical ids, with
`logical_decode_blocker`. It compares classes exactly, not by inheritance,
because a subclass can dispatch tokens or read the map differently:
`PassThroughPrepareAndFinalize` subclasses
`MoEPrepareAndFinalizeNoDPEPModular` but dispatches, and `TritonWNA16Experts`
subclasses `TritonExperts`. It also rules out experts that read an expert mask
instead of the map, layers that fuse shared experts into the routed ones, and
layers whose `expert_map` is not an int32 map of `P` entries on the device
whose entries at the home slots equal the logical map. The map must also be a
non-persistent buffer, because a weight reload copies into persistent buffers
in place and would overwrite the logical map that the layers share. With
data-parallel EP each rank's experts read the ids of every rank through their
own map, so all ranks must decide alike: they take the minimum of their
decisions over the EP group. An error while inspecting a layer only rules the
layer out, so every rank reaches that all-reduce. The ranks also agree on
which steps are decode steps (see Step protocol).

`map_ids` chooses the ids and the map in one call, from one predicate:
whether a prefill step is active. They therefore agree in eager steps and
during CUDA graph capture, and a replay repeats both without running Python.
For such a layer, a captured decode graph holds no PCLB kernel: its experts
read the logical ids and the logical expert map, whose address the graph
keeps. The map is allocated once at startup and never freed or written, and a
later prefill step that points the experts back at their physical map does not
change what the graph reads. `map_ids` swaps the experts' `_expert_map` buffer
on the host only when the step kind changes, and `RoutedExperts.expert_map`
reads that buffer on every call.

With tensor-parallel EP, `pclb.decode_rebalance_interval` set to N makes
decode steps re-place replicas too, for the first
`pclb.decode_max_balanced_layers` MoE layers, which keep physical ids;
data-parallel EP rejects the setting:

- Inside the CUDA graphs, `pclb_route_tp_decode` counts the experts of each of
  these layers at their home slots and routes the layer: every rank sees the
  same batch, so each one moves whole experts to their resident replicas while
  that relieves the more loaded of the two ranks, with no cross-rank traffic.
- Every N decode steps, `begin_step` runs `pclb_plan_and_pull_decode` on the
  main stream between two graph replays. It folds the window's counts into a
  forecast (`pclb.decode_forecast_decay`), plans whole-expert moves only, so
  that no expert's weights are read on two ranks in a step, and pulls the new
  replicas' weights. A decode re-placement keeps up to eight moves per layer,
  at most four away from one rank.
- Decode is bound by weight reads when experts are large: a step reads the
  weights of every active expert. With `pclb.decode_active_weight` w, an
  expert with a forecast load of g tokens for the N steps of a window weighs
  `g + w * N * (1 - exp(-g / N))`, its tokens plus the weight reads of the
  steps it is expected to be active in.

## Streams and races

- **Pull versus experts of the current step.** The pull overwrites replica
  slots that the current step's experts read, so the copy stream waits for an
  event recorded after the last MoE layer's experts are enqueued.
- **Next step versus pull.** The routers read `cur_all` and the experts read
  the new replica weights, so the first balanced layer of the next prefill step
  waits for the copy stream's event; later layers follow by stream order, and
  decode steps are ordered by the wait at the transition.
- **Peers.** Pulls read only home rows, which never change in PCLB mode
  because periodic rearrangement is off. With data-parallel EP, a prefill
  router accepts a peer's directory entry only if it carries the current
  epoch, and a peer publishes its histogram only after its main stream waited
  for its own end-of-step work, so seeing the published epoch also means the
  peer's directory and replica weights are ready. If a peer does not publish a
  layer within 200 ms, the rank routes that layer home and drops its counts,
  so it plans that layer from other counts than the peer. From then on the
  ranks may keep planning that layer from diverged `cur_all` rows and
  forecasts. This costs balance, not correctness: a router takes a replica
  only from its owner's directory entry of the current epoch.
- **Tensor-parallel agreement.** All ranks plan from identical counts, so they
  compute identical plans without communication.
- **Tensor-parallel decode re-placement.** `pclb_plan_and_pull_decode` and its
  pull run on the main stream between graph replays, after the previous step's
  experts and before the next step's, so the next step routes to landed
  replicas and no step reads a replica while it is overwritten.
- **Shared workspace.** All layers share one router workspace. This is safe
  because the routers run in order on the main stream and restore its zeroed
  parts.
- **CUDA graphs.** `pclb_route_home` and `pclb_route_tp_decode` are
  graph-safe, and a decode step of a layer that takes logical ids launches no
  PCLB kernel (see Decode steps). `pclb_route_tp`, `pclb_route_dp`,
  `pclb_plan_and_pull` and `pclb_plan_and_pull_decode` take per-launch host
  values (a barrier generation or epochs) that a replayed graph would repeat,
  so they raise while the stream is being captured, and PCLB launches none of
  them in a captured pass: `begin_step` neither balances it nor re-places
  replicas for it. A graph therefore holds the decode path, and `begin_step`
  makes every step that replays one, full or piecewise, a decode step. So that
  mixed batches run eagerly and can be balanced, PCLB rewrites
  `cudagraph_mode` when the configuration is built: `FULL` and
  `FULL_AND_PIECEWISE` become `FULL_DECODE_ONLY`, and `PIECEWISE` becomes
  `NONE`. The model runner can still lower `FULL_DECODE_ONLY` to `PIECEWISE`
  for an attention backend without full CUDA graph support, which no in-tree
  model that PCLB supports uses. Steps that replay those piecewise graphs are
  decode steps: their outputs are correct, but PCLB balances none of them and
  logs a warning.
- **Quiescing.** Before the model runner synchronizes the device or frees
  cached memory outside a forward pass, `EplbState.quiesce` makes the current
  stream wait for in-flight copies.

## Memory

At startup, `PclbRuntime` moves the expert tensors of every balanced MoE layer,
on prefill or decode steps, in place into one symmetric-memory allocation per
layer, which every EP rank can address; the other layers route every token home
and keep their storage. The model keeps its tensor objects: they and their
aliases are re-pointed with `Tensor.set_`, and the old storage is freed layer by
layer. The pull addresses the slabs through two pointer tables: the base of
every rank's slab per layer and tensor, and the addresses of this rank's `K`
replica rows; their rows for the other layers are zero.

Each rank also allocates a symmetric board of int32 words, which the planner
and the data-parallel router address on the device:

| Region | Offset (words) | Size (words) |
| ------ | -------------- | ------------ |
| Header | 0 | 16 |
| Reserved | 16 | `4 * NL * E` |
| Done flags | `16 + 4 * NL * E` | `NL` |
| Replica directory, int64 `[2, NL, K]` | `dir = (done + NL + 1) & ~1` | `4 * K * NL` |
| Data-parallel histograms `[2, NL, E]` | `(dir + 4 * K * NL + 3) & ~3` | `2 * NL * E` |
| Data-parallel epochs `[NL]` | histograms + `2 * NL * E` | `NL` |

`NL` is the number of MoE layers. A directory entry is `(epoch << 32) |
expert`, double-buffered by epoch parity, and so are the histograms. Nothing
uses the reserved region; the kernels still place the later regions after it.

## Ops

The kernels register in `torch.ops._moe_C` for the SM100 family and CUDA 12.9
or newer. They are built for 8 EP ranks with 256 or 384 routed experts, which
`pclb_supported(R, E)` reports; tensor-parallel EP supports 256 routed experts
only. A decode step of a layer that takes logical ids launches none of them.

| Op | Used by | Graph-safe |
| -- | ------- | ---------- |
| `pclb_route_home(topk_ids, home_map)` | decode steps of layers that cannot take logical ids, unbalanced layers of prefill steps | yes |
| `pclb_route_tp_decode(topk_ids, cur_all_row, cnt_row, active_weight)` | decode steps of the layers with tensor-parallel decode re-placement | yes |
| `pclb_route_tp(topk_ids, cur_all_row, cnt_row, workspace, block_m, mtile)` | tensor-parallel prefill steps | no |
| `pclb_route_dp(topk_ids, board_ptrs, split_row, cnt_row, workspace, rank, layer, num_layers, board_epoch, dir_epoch, block_m, min_quota, timeout_us)` | data-parallel prefill steps | no |
| `pclb_plan_and_pull(cnt, ema, own_cur, cur_all, plan, stats, scratch, own_dir, mirror_ptrs, dst_ptrs, slot_nbytes, rank, active_layers, next_dir_epoch, block_m, mtile, whole_expert, min_quota, swap_cost, swap_cost_floor, ema_decay)` | end of each prefill step, on the copy stream | no |
| `pclb_plan_and_pull_decode(cnt, ema, own_cur, cur_all, split, plan, stats, scratch, own_dir, mirror_ptrs, dst_ptrs, slot_nbytes, rank, active_layers, next_dir_epoch, min_quota, swap_cost, swap_cost_floor, ema_decay, active_weight, window_steps)` | every `decode_rebalance_interval` decode steps with tensor-parallel EP, on the main stream | no |

Settings that are not in `EPLBConfig.pclb` are fixed by the EP mode:

| Setting | Tensor-parallel EP | Data-parallel EP |
| ------- | ------------------ | ---------------- |
| Prefill threshold (largest DP rank) | 2048 tokens | 256 tokens |
| Load granularity (`block_m`) | 128 tokens | 16 tokens |
| Loads counted in `block_m` tiles | yes | no |
| Whole-expert planner model | yes | no |
| Peer timeout | — | 200 ms |

`tests/kernels/moe/pclb_reference.py` holds CPU references of the routers and
the end-of-step planner, which the kernel tests compare against. The decode
planner is tested against properties of its output instead.

## Observability

With `VLLM_NVTX_SCOPES_FOR_PROFILING=1`, PCLB wraps its host work in NVTX
ranges: `pclb.begin_step`, `pclb.route[<layer>]` around each layer it routes,
and the end-of-step launch `pclb.plan_and_pull`; otherwise the hot path only
tests a precomputed flag. A decode step of a layer that takes logical ids has
no `pclb.route` range, because PCLB launches nothing for it. The names of all
PCLB kernels start with `pclb_`.

At startup, EP rank 0 logs how many of the MoE layers take logical ids and so
launch no PCLB kernel on decode steps, and the distinct reasons why layers
cannot take them; the `PCLB enabled` line reports the same count as
`logical_decode`.

With `log_balancedness`, rank 0 logs the numbers of prefill steps, decode
steps and decode re-placements, and the planner counters: planned layers
(`plans`), layers that kept their replicas (`kept`), expert copies
(`copies`), published directory entries (`stamps`) and replica slots left in
place (`skipped`). Every `log_balancedness_interval` steps, if a prefill step
or a decode re-placement ran since the last snapshot, rank 0 copies the
counters from the device without a host synchronization and logs them at a
later step, once the copy has completed.
