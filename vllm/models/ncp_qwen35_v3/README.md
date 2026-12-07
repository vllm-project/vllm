# NCP Qwen3.5 v3 in vLLM

This directory serves one model. Read this file before changing anything in it,
and before changing the engine files listed at the end: the model's correctness
rests on properties of the engine that are not obvious from either side alone.

## 1. What the model is

Three towers, run in order on every step:

| tower | depth | clock | reads | injects a concept |
|---|---|---|---|---|
| encoder | 8 | text | nothing | no |
| predictor | 16 | concept | the encoder's bank | no |
| decoder | 8 | text | the encoder's and predictor's banks | yes |

Within a tower, layers alternate by position: three gated delta nets then one
MLA, repeating, so layers 3, 7, 11, 15 are MLA and the rest are recurrent. Each
layer takes four streams, rebuilt per layer by a self-MUDD route from the
outputs the tower retained, plus one cross-MUDD route per predecessor bank. Only
every fourth layer's output is retained, because only those are read.

### The two clocks

A text position advances once per token. A **concept** covers a chunk of
`concept_stride` consecutive text positions and is the mean of what the encoder
produced for them, so concept `j` exists only once text position
`stride*j + stride-1` has been encoded. Text position `p` reads concept
`(p+1)//stride - 1`: the last position of a chunk reads the concept its own
chunk produced, and the next `stride-1` positions read that same one. Positions
before the first complete chunk read an exact zero.

The predictor runs on the concept clock, so it runs on one step in `stride`
rather than on all of them. That is the architecture's compute saving: 16 of 32
layers doing a quarter of the work.

A request's **phase** is `position % stride`. It is fixed by the prompt length
and then advances cyclically, so nothing but a delay changes it.

### The dataflow of a decode step

Only the braced part runs on a step that closes a chunk, one step in `stride`:

    token_input      = embed(input_ids)
    encoded, ends    = encoder(token_input)                      # text clock
    encoder_bank     = (token_input, *ends)
    accumulate       encoded and encoder_bank into this chunk's running sum
  { predictor_input,
    predictor_cross  = the running sum divided by stride         # text -> concept
    concept_hidden,
    predictor_ends   = predictor(predictor_input, encoder_bank)  # concept clock
    concept          = codebook mixture of the packed heads' logits
    store            concept and (predictor_input, *predictor_ends)         }
    concept, bank    = this request's current concept and bank
    decoder_input    = norm(encoded) + alpha * norm(concept)     # concept -> text
    decoded          = decoder(decoder_input, (stack(encoder_bank), bank), concept)

A step carrying a prompt is a different case and takes a different method: every
position of a chunk is present, so chunks are averaged where they stand and no
running sum is needed. `forward` picks between the two by the step's widest
query length, which is how vLLM itself tells a decode step apart.

## 2. The KV cache layout

This is the part that constrains everything else, because vLLM keeps **one
unified block pool**: block ids are shared across cache groups, so every group's
page must be the same number of bytes.

### What a group stores

| group | count | spec | what a page holds |
|---|---|---|---|
| recurrent layers | 24 | `MambaSpec` | one state: conv `(3, 8192)` and ssm `(32, 128, 128)`, bfloat16, 1,097,728 bytes |
| text-clock MLA | 4 | `MLAAttentionSpec`, `tokens_per_state=1` | one row per text position |
| concept-clock MLA | 4 | `MLAAttentionSpec`, `tokens_per_state=stride` | one row per concept |
| concept store | 1 | `MambaSpec` | one concept `(hidden,)` and one bank `(banks, hidden)` |

An MLA row holds a token's whole contribution to attention: a `latent`-wide
vector, a `pos`-wide positional key shared by every head, and one RMS scale per
head. `page_row_slots` rounds that to an alignment, giving 768 slots and so
1,536 bytes a position.

### How the sizes are forced

A recurrent state is **per request** and does not scale with the block size,
while an attention page does. Equal pages therefore means

    a group's block, in text positions = page bytes / that group's bytes per position

The platform picks the block size so that an attention page covers a recurrent
state, and pads the recurrent page up to it. For that arithmetic to be right it
must know what a position of *this* attention costs, and it asks the model
configuration, which reports a head count and a head size that do not describe
an absorbed MLA. `NCPConceptMLABackend.customize_spec` answers with the true
cost, which puts the block at 768: `768 * 1536` just clears 1,097,728, leaving
7.5% to pad rather than 43%.

The concept MLA spends a quarter of the bytes per position, so a full page of it
spans four times the positions. The resulting groups are 768 for everything on
the text clock and 3072 for the concept MLA. **That ratio is forced, not
chosen:** a fine block, a full page and quarter density cannot coexist.

### How many groups those layers become

Four kinds of spec with 24, 4, 4 and 1 layers do not become four groups. Every
group holds the same number of layers, so the engine picks a size and cuts each
kind into groups of it, padding the remainder. The size is chosen for the model
-- the fewest groups whose padding stays within a tenth of the layers -- which
gives four, and so nine groups: six of the recurrent layers, one of each MLA
kind, and the concept store's, holding one real layer and three of padding.

The size matters because a step's host cost is paid per group: the scheduler
walks every group of every request and so does metadata building. Taking the
smallest kind's count instead, which is the store's one layer, gives
thirty-three groups for thirty-two layers, and a step of 128 positions at a
batch of sixty-four then costs 12.13 ms against 6.40.

The padding is this model's to remove and it has a price: three layers of
padding are 6.25% of the cache (775,600 tokens against 727,125). All three are
the store's bucket holding a single layer -- were its state declared as four
layers of a quarter each, the size would still be four and nothing would be
padded.

### Prefix caching

Prefix caching is **required**, not optional. The engine selects
`mamba_cache_mode="align"` -- recurrent state kept at block boundaries, so it
can be shared and migrated -- exactly when prefix caching is on, and this model
declares its concept state as a mamba group so the engine owns its lifecycle.
`verify_and_update_config` refuses to build without it.

A hit must be found in **every** group, so the alignment a hit lands on would be
the least common multiple of the group blocks. The engine has a finer path:
`resolve_block_hashes` returns the pool's fine hashes unchanged for managers
that support fine-grained lookup, so a hit may end inside a physical block. That
path is gated on an align-mode recurrent block **strictly greater** than the
hash unit, and the hash unit defaults to the greatest common divisor of the
groups' blocks -- which for a model whose recurrent block *is* that divisor can
never pass. So `verify_and_update_config` names the unit instead:

    cache_config.prefix_match_unit = 64

64 divides every block the platform can choose here and is a multiple of the
stride, which the engine requires of a hit boundary because a concept covers
`stride` positions. A shared prefix then leaves at most 63 positions to
recompute.

### The concept state

`NCPConceptStore` declares the per-request concept and bank as a mamba layer's
two state shapes, so the engine allocates them, migrates them at block
boundaries and shares them on a hit. They are addressed by **page**, never by
seat.

The running sum of the chunk being accumulated is deliberately not engine-owned.
A block boundary is a multiple of the mamba block size and the stride divides
that size, so a boundary is always a chunk boundary and the step after it has
phase 0; a phase-0 step opens a chunk, which scales the carried sum to nothing.
A request resuming from a hit resumes at a boundary, so the sum needs no sharing
and stays in a per-seat buffer.

## 3. Scheduling

The scheduler must deliver steps this model can describe. Three rules, all in
`vllm/v1/core/sched/scheduler.py`:

**A decoding request runs on the steps whose counter stands in its phase.** A
decoding request advances one position a step and so does the step counter, so
the phase a step stands in *is* the counter's own, and a request belongs to the
steps where the two agree. A request joining out of phase waits, at most
`stride-1` steps; waiting does not move its own phase, only the step's, so it
aligns once and stays aligned. This is why a decode step closes a chunk for
every request or for none, and the predictor runs on one step in `stride`.

**A prompt's piece ends on a chunk boundary.** `_concept_aligned_split` trims a
mid-prompt piece to a multiple of the stride, so no chunk is left half-summed
between two steps. The final piece is exempt: the prompt ends where it ends, and
its remainder is the trailing partial every prompt has.

**A piece may not start mid-chunk.** Every boundary the engine can resume from
is a multiple of the block size, and the block size is a multiple of the stride,
so this holds by construction; the scheduler raises if it ever does not, because
a chunk pooled from part of itself produces a wrong answer and no error.

`verify_and_update_config` also raises `max_num_batched_tokens` to
`min(4096, max_model_len)`, where a step's prefill stops getting cheaper per
token, and refuses speculative decoding: a step of drafted positions spans
several phases, and a rejected draft would have to take back the concept its
step closed.

## 4. How a step is described

The engine counts text positions. A tower holding one row per `stride` of them
would be handed a batch several times larger than its tensors, so this directory
restates the step in rows: `clock_metadata.in_rows` converts the offsets, the
lengths, the block table and the slot mapping from one clock to the other, and
the concept-clock backends inherit everything else from the tree.

Four invariants hold that code together:

- **One description per step, shared.** A step is described once and the answer
  is kept for every cache group that asks (seventy-four times a step), which is
  also what stops the host issuing the same copies repeatedly.
  `concept_clock_utils.begin_step` is how it learns a step is new.
- **Every `_STATED` name is stated on every path.** A name in `_STATED` is one
  `_per_request` does not carry, so stating it on one path only leaves the other
  holding the engine's own array -- a field as long as the engine's requests
  meeting a field as long as this clock's. `_stated_in_full` raises instead.
- **The row count is not a function of the step's width, so a step carrying a
  prompt is not captured.** 14208 positions are 3552 chunks as fourteen prompts
  of 768 beside eighteen of 192, and 3520 as another division of the same
  width. A graph is keyed by the width, so the first division to arrive
  captures its row count and the second replays it -- writing the rows the
  capture had, which the attention after it refuses as "3520 rows and 3552
  slots". The count cannot join the key without a graph per division of every
  width, so `_carries_a_prompt` keeps such a step eager, where its cost is its
  chunk's arithmetic rather than its launches. `presented_rows` therefore
  reports what the step closes and nothing pads.
- **A builder's own field follows the same step.** `carried_requests()` and
  `carried_rows()` answer which requests the step carries and how many rows its
  description has, so a field the engine writes on a builder object is gathered
  and sized from the one description.

## 5. Attention

The MLA page is read two ways, and both score against the same numbers.

A **decode** reads it absorbed, in three launches: the query enters the latent
basis, a program per row and split accumulates there, and the combine projects
out and writes the layer output. No cached key is ever expanded. The only part
of a key the up-projection cannot absorb is the per-head RMS scale, because the
scale belongs to the key: with `k = (W_k c) * gamma * r`,
`q . k = r * ((W_k^T (gamma * q)) . c)`. So gamma folds into the up-projection
once after loading, and `r` multiplies a score -- which is why a row stores its
scales beside its latent.

A **prefill** reads its request's rows back, runs the same up-projection and the
same content norm the write path ran, and hands the expanded key and value to
flash attention. A write happens for every scheduled row whatever kind of step
it is in.

The rotary base comes from the checkpoint's own `rotary_base` field, which the
checkpoint states instead of carrying a `rope_parameters` dictionary; building
that dictionary from it is the model configuration's job, because `get_rope`
defaults to 10000 for an absent key and the weights are trained at 10,000,000.

## 6. Graphs

Decode steps are captured and everything else runs eager, which the backends
declare through `UNIFORM_SINGLE_TOKEN_DECODE` and the runner enforces for a
step carrying a prompt (`_carries_a_prompt`, section 5). Phases differ in
*which layers they launch*, not merely in a grid size, so a FULL graph is
captured per phase and the phase travels on the batch descriptor. A dummy batch's contexts are as
long as its queries, which is phase zero, so `input_batch` takes a
`context_phase` and lengthens the contexts: a graph for another phase must be
captured against a step that is in it.

`_capture_reqs` decides how many requests a capture of a given width describes.
A width spread over `max_num_seqs` requests closes no chunk at narrow widths, so
a capture must present at least `num_tokens // stride` requests for the braced
part of the step to be in the graph at all.

## 7. What must not regress

- **No device reads in a step.** Reading a tensor's values synchronises the host
  with the device. `VLLM_GPU_SYNC_CHECK=error` must pass; a check that needs a
  value, however useful while diagnosing, does not belong in a step.
- **No fallbacks.** There is no mixed-phase path, no non-prefix-cached path, and
  no branch that quietly accepts a step this directory cannot describe. Every
  such case raises with the step's own numbers in the message.
- **Agreement with the checkpoint's own implementation.** The checkpoint ships
  `modeling_ncp_qwen35_v3.py`, which is what the weights were exported from and
  therefore ground truth for any numerical question. Comparing against it
  elementwise -- not by a norm, which cannot see a permutation -- is how a
  numerical fault is attributed. Comparing this port against itself cannot: two
  runs agree on the same wrong answer.

## 8. The engine files this model needs

| file | what it carries |
|---|---|
| `config/model.py` | `concept_stride` on `ModelConfig` |
| `forward_context.py` | the step's phase, for the model and for the descriptor |
| `model_executor/models/config.py` | this model's `verify_and_update_config` |
| `model_executor/models/registry.py` | the architecture's name |
| `transformers_utils/config.py`, `configs/__init__.py` | the checkpoint's config class |
| `v1/core/kv_cache_planning.py` | how many layers a cache group holds (section 2) |
| `v1/core/sched/scheduler.py` | phase alignment and chunk-aligned splits |
| `v1/worker/gpu/concept_clock_utils.py` | the step counter the description is keyed by |
| `v1/worker/gpu/attn_utils.py` | where a new step is announced, and spec customization |
| `v1/worker/gpu/cudagraph_utils.py` | a graph per phase, and a capture's request count |
| `v1/worker/gpu/dp_utils.py` | the phase across data-parallel ranks |
| `v1/worker/gpu/input_batch.py` | a dummy batch whose contexts carry a phase |
| `v1/worker/gpu/model_runner.py` | deriving the step's phase, and which steps are captured |
| `v1/worker/gpu/model_states/mamba_hybrid.py` | aligned state pages for this model's groups |

## 9. Known gaps

- Identical rows agree, which rests on the pooling that makes a concept row
  summing in float32. `index_add_` accumulates with atomics, so a chunk's rows
  are added in no fixed order, and bfloat16's eight mantissa bits round two
  orders of the same four rows to adjacent values: one last place, 2^-8, on
  the predictor's input. The gate there exponentiates what it is given, over
  twenty-four recurrent layers, which is enough to carry one last place into a
  different token -- so a float32 sum is what makes two requests with the same
  prompt answer alike, and it matches the accumulator that holds the same
  quantity across steps.
- Preemption holds: two hundred requests growing past a cache of 656,323
  tokens were preempted 241 times, and all two hundred still answered with
  their own buried fact (`scripts/h200/preempt_check.py` in the lab).
- Tensor parallelism greater than one is untested, and not wanted for this
  model: the only weights here are the small one.
- The concept store's bucket holds one layer, which pads the cache by 6.25%
  (section 2). Declaring its state as four layers of a quarter each would
  remove the padding and touch the store's page layout.
