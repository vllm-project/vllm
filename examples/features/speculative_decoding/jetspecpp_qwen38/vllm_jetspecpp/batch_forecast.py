# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental batched Jacobi passes for Qwen3.8-27B JetSpec++ forecasts.

This uses the pinned JetSpec++ reference operations (Hao AI Lab, MIT license).
Forecast outcome selection and publication are handled by the caller.
"""

from __future__ import annotations

import torch

from .draft_runtime import BLOCK_SIZE, DraftBlock


def supports_batched_rows(config) -> bool:
    return (
        config.operations == ("J0", "R1", "J1")
        and not config.pin_agreed
        and not config.freeze_converged
    )


def _refresh_row(runtime, view, exact, ids, tail_tokens, tail_hidden, cutoff):
    """Apply the pinned hybrid decoder's refresh with private recurrent state."""
    from jetspec.engines.jetspec_plus_plus.draft.reference.refresh import RefreshSwap

    driver = runtime._forecast_driver
    tail_count = tail_tokens.shape[1]
    predicted = driver.predict(exact, torch.cat((tail_tokens, ids), dim=1))
    block_hidden = predicted[:, tail_count:]
    slot_counts = cutoff.clamp(max=BLOCK_SIZE - 2) + 1
    decoded, rows, slots = runtime._refresh_decoder_logits(
        driver.decoder,
        view,
        length=exact.shape[1],
        tail_hidden=tail_hidden[0, :, -driver.decoder.hidden_size :],
        tail_counts=[tail_count],
        block_hidden=block_hidden,
        slot_counts=slot_counts,
    )
    decoder_logits = decoded.new_zeros(1, BLOCK_SIZE - 1, decoded.shape[-1])
    decoder_logits[rows, slots] = decoded
    swap = RefreshSwap(rows=1, lanes=BLOCK_SIZE, device=ids.device, pin_agreed=False)
    active = torch.ones(1, dtype=torch.bool, device=ids.device)
    entries = swap.apply(
        decoder_logits,
        ids=ids,
        khat=cutoff,
        slot_counts=slot_counts,
        active=active,
        finished=torch.zeros_like(active),
    )
    return block_hidden, entries - 1, *swap.pins()


def _publishable_j0(runtime, source, keys, logits, first):
    pins = torch.zeros_like(first.tokens, dtype=torch.bool)
    pins[:, 0] = True
    converged = first.fixed.tolist()
    rows = {}
    for row, key in enumerate(keys):
        row_slice = slice(row, row + 1)
        result = runtime._round_result(
            first.tokens[row_slice].clone(),
            logits[row_slice].clone(),
            first.p_top1[row_slice].clone(),
            None,
            "J0d0",
            ("J0",),
            (),
            converged[row],
            1,
            pins[row_slice].clone(),
        )
        rows[tuple(key)] = DraftBlock(
            source.generation,
            source.round_index + 1,
            key[1],
            result.ids[0, 1:],
            result,
        )
    return rows, sum(converged)


@torch.inference_mode()
def run_batched_rows(
    runtime,
    snapshot,
    view,
    result,
    predicted,
    keys,
    *,
    publish=None,
    should_refine=None,
):
    """Draft selected outcomes and optionally publish their independent J0 blocks.

    The publish callback owns recording device readiness before handing off its
    rows. The refinement predicate runs once, after the early publication.
    """
    from jetspec.engines.jetspec_plus_plus.draft.method.refresh import refresh_cutoff
    from jetspec.engines.jetspec_plus_plus.draft.reference.refresh import inject

    if not keys:
        return {}
    config = runtime.config
    if not supports_batched_rows(config):
        raise ValueError("Batched forecasts require J1-R1 with single-swap pins")

    driver = runtime._forecast_driver
    exact = snapshot.true_taps.to(next(driver.head.parameters()))
    consumed = [accepted + 1 for accepted, _ in keys]
    contexts, valid_keys, positions = runtime._hypothesis_contexts(
        exact,
        predicted_hidden=predicted,
        k_hypotheses=consumed,
        adapted_position_embedding=driver.head.adapted_position_embedding,
        block_size=BLOCK_SIZE,
    )
    draft_tokens = (
        runtime._noise_ids(
            snapshot.context_ids,
            block_size=BLOCK_SIZE,
            seed=config.seed,
            prompt_index=snapshot.prompt_index,
            mode="kth",
        )
        .expand(len(keys), -1)
        .clone()
    )
    anchors = draft_tokens.new_tensor([anchor for _, anchor in keys])
    draft_tokens[:, 0] = anchors
    initial = runtime._draft_forward(
        driver.head,
        driver.embed_tokens,
        driver.lm_head,
        draft_tokens,
        contexts,
        position_ids=positions,
        attention_mask=valid_keys,
    )
    first = runtime._reference_pass(initial.logits, draft_tokens, anchors)
    early = None
    if publish is not None:
        early = _publishable_j0(runtime, snapshot.source, keys, initial.logits, first)
        publish(early[0])
    if should_refine is not None and not should_refine():
        if early is None:
            early = _publishable_j0(
                runtime, snapshot.source, keys, initial.logits, first
            )
        early_rows, initial_converged = early
        driver.counts["J"] += len(keys)
        driver.counts["converged"] += initial_converged
        driver.counts["rounds"] += len(keys)
        return early_rows

    if config.refresh_full:
        cutoffs = anchors.new_full(anchors.shape, BLOCK_SIZE - 1)
    else:
        cutoffs = refresh_cutoff(
            first.p_top1[:, 1:], config.refresh_threshold, final=BLOCK_SIZE - 1
        )

    ids = first.tokens
    driver.decoder._prefix(view, exact.shape[1])
    tails = [result.ids[:, :count] for count in consumed]
    refresh = [
        _refresh_row(
            runtime,
            view,
            exact,
            ids[row : row + 1],
            tails[row],
            predicted[:, :count],
            cutoffs[row : row + 1],
        )
        for row, count in enumerate(consumed)
    ]
    refreshed_hidden, injection_cutoff, pin_slots, pin_tokens = (
        torch.cat(values) for values in zip(*refresh, strict=True)
    )
    base_length = contexts.shape[1]
    contexts, _, mask = inject(
        contexts, refreshed_hidden, injection_cutoff, block_size=BLOCK_SIZE
    )
    # Each hypothesis is left padded. Its refresh and query entries share the
    # same original positions, and its padding stays invisible to both passes.
    query_positions = positions[:, base_length:]
    positions = torch.cat((positions, query_positions), dim=1)
    mask[..., :base_length].masked_fill_(
        ~valid_keys[..., :base_length], torch.finfo(contexts.dtype).min
    )
    refined = runtime._draft_forward(
        driver.head,
        driver.embed_tokens,
        driver.lm_head,
        ids,
        contexts,
        position_ids=positions,
        attention_mask=mask,
    )
    final = runtime._reference_pass(
        refined.logits, ids, anchors, pins=(pin_slots, pin_tokens)
    )
    lanes = torch.arange(BLOCK_SIZE, device=ids.device)
    pins = (lanes[None, :] == pin_slots[:, None]) | (lanes[None, :] == 0)
    cutoff_values = cutoffs.tolist()
    converged = final.fixed.tolist()
    driver.counts["J"] += 2 * len(keys)
    initial_converged = early[1] if early is not None else int(first.fixed.sum())
    driver.counts["converged"] += initial_converged + sum(converged)
    driver.counts["swaps"] += int((pin_slots >= 0).sum())
    driver.counts["R"] += len(keys)
    driver.counts["rounds"] += len(keys)

    source = snapshot.source
    candidates = {}
    for row, key in enumerate(keys):
        row_slice = slice(row, row + 1)
        row_ids = final.tokens[row_slice]
        row_hidden = driver.predict(exact, torch.cat((tails[row], row_ids), dim=1))
        candidate = runtime._round_result(
            row_ids,
            refined.logits[row_slice],
            final.p_top1[row_slice],
            row_hidden[:, consumed[row] :],
            "J1",
            config.operations,
            (cutoff_values[row],),
            converged[row],
            2,
            pins[row_slice],
        )
        candidates[tuple(key)] = DraftBlock(
            source.generation,
            source.round_index + 1,
            key[1],
            candidate.ids[0, 1:],
            candidate,
        )
    return candidates
