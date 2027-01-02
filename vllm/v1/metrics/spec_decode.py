# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from dataclasses import dataclass, field
from functools import partial

import msgspec
import numpy as np
import prometheus_client

from vllm.config import SpeculativeConfig
from vllm.logger import init_logger
from vllm.v1.metrics.utils import create_metric_per_engine

logger = init_logger(__name__)


class SpecDecodeOutputStats(msgspec.Struct, array_like=True):  # type: ignore[call-arg]
    """Verification steps for one request since its previous engine output."""

    num_spec_tokens: int
    detailed: bool
    # (drafted, accepted, verified) for each verification in order.
    steps: list[tuple[int, int, int]]


@dataclass(slots=True)
class SpecDecodingStats:
    """Per-step iteration decoding stats from scheduler.

    Each scheduler step, statistics on spec decoding performance are
    aggregated across requests by the scheduler and returned to the
    frontend in EngineCoreOutputs->SchedulerStats.
    """

    num_spec_tokens: int
    num_drafts: int = 0
    num_draft_tokens: int = 0
    num_verified_tokens: int = 0
    num_accepted_tokens: int = 0
    num_accepted_tokens_per_pos: list[int] = field(default_factory=list)
    num_draft_tokens_per_pos: list[int] = field(default_factory=list)
    num_verified_tokens_per_pos: list[int] = field(default_factory=list)

    @classmethod
    def new(cls, num_spec_tokens: int) -> "SpecDecodingStats":
        return cls(
            num_spec_tokens=num_spec_tokens,
            num_accepted_tokens_per_pos=[0] * num_spec_tokens,
            num_draft_tokens_per_pos=[0] * num_spec_tokens,
            num_verified_tokens_per_pos=[0] * num_spec_tokens,
        )

    def observe_draft_stats_per_req(
        self,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_verified_tokens: int,
    ):
        self.num_drafts += 1
        self.num_draft_tokens += num_draft_tokens
        self.num_accepted_tokens += num_accepted_tokens
        self.num_verified_tokens += num_verified_tokens
        for i in range(num_verified_tokens):
            self.num_verified_tokens_per_pos[i] += 1
        assert num_accepted_tokens <= self.num_spec_tokens
        for i in range(num_accepted_tokens):
            self.num_accepted_tokens_per_pos[i] += 1
        for i in range(num_draft_tokens):
            self.num_draft_tokens_per_pos[i] += 1


class SpecDecodingLogging:
    """Aggregate and log spec decoding metrics.

    LoggingStatLogger aggregates per-iteration metrics over a set
    time interval using observe() and then logs them using log()
    before resetting to zero.
    """

    def __init__(self, is_diffusion: bool = False):
        # Diffusion (dLLM) models reuse the spec-decode data path with
        # overloaded semantics, so the raw spec-decode framing (drafts, bonus
        # token, per-position vector) is logged with diffusion-native terms.
        self.is_diffusion = is_diffusion
        self.reset()

    def reset(self):
        self.num_drafts: list[int] = []
        self.num_draft_tokens: list[int] = []
        self.num_verified_tokens: list[int] = []
        self.num_accepted_tokens: list[int] = []
        self.accepted_tokens_per_pos_lists: list[list[int]] = []
        self.draft_tokens_per_pos_lists: list[list[int]] = []
        self.verified_tokens_per_pos_lists: list[list[int]] = []
        self.last_log_time = time.monotonic()

    def observe(self, spec_decoding_stats: SpecDecodingStats):
        self.num_drafts.append(spec_decoding_stats.num_drafts)
        self.num_draft_tokens.append(spec_decoding_stats.num_draft_tokens)
        self.num_verified_tokens.append(spec_decoding_stats.num_verified_tokens)
        self.num_accepted_tokens.append(spec_decoding_stats.num_accepted_tokens)
        self.accepted_tokens_per_pos_lists.append(
            spec_decoding_stats.num_accepted_tokens_per_pos
        )
        self.draft_tokens_per_pos_lists.append(
            spec_decoding_stats.num_draft_tokens_per_pos
        )
        self.verified_tokens_per_pos_lists.append(
            spec_decoding_stats.num_verified_tokens_per_pos
        )

    def log(self, log_fn=logger.info):
        if not self.num_drafts:
            self.reset()
            return
        num_drafts = np.sum(self.num_drafts)
        num_draft_tokens = np.sum(self.num_draft_tokens)
        num_verified_tokens = np.sum(self.num_verified_tokens)
        num_accepted_tokens = np.sum(self.num_accepted_tokens)
        draft_throughput = 0
        accepted_throughput = 0

        elapsed_time = time.monotonic() - self.last_log_time
        if elapsed_time > 0:
            draft_throughput = num_draft_tokens / elapsed_time
            accepted_throughput = num_accepted_tokens / elapsed_time

        if self.is_diffusion:
            self._log_diffusion(
                log_fn,
                num_denoising_steps=num_drafts,
                num_canvas_tokens=num_draft_tokens,
                num_committed_tokens=num_accepted_tokens,
                committed_throughput=accepted_throughput,
            )
            self.reset()
            return

        draft_acceptance_rate = (
            num_accepted_tokens / num_draft_tokens * 100
            if num_draft_tokens > 0
            else float("nan")
        )

        # Conventionally, mean acceptance length includes the bonus token
        mean_acceptance_length = 1 + (num_accepted_tokens / num_drafts)
        mean_draft_length = num_draft_tokens / num_drafts

        # Over the drafts that reached each position: a draft can be shorter
        # than num_speculative_tokens, e.g. under dynamic speculative decoding.
        # A position no draft reached reports nan.
        accepted_per_pos = np.sum(self.accepted_tokens_per_pos_lists, axis=0)

        def format_rates(counts_per_pos_lists: list[list[int]]) -> str:
            counts_per_pos = np.sum(counts_per_pos_lists, axis=0)
            rates = np.divide(
                accepted_per_pos,
                counts_per_pos,
                out=np.full(counts_per_pos.shape, np.nan),
                where=counts_per_pos > 0,
            )
            return ", ".join(f"{p:.3f}" for p in rates)

        rates_str = format_rates(self.draft_tokens_per_pos_lists)
        # Verification can skip drafted tokens (e.g. adaptive verification). A
        # skipped token is never accepted, so also report the verified ones.
        if num_verified_tokens < num_draft_tokens:
            rates_str += (
                ", Per-position acceptance rate of verified tokens: "
                + format_rates(self.verified_tokens_per_pos_lists)
            )

        log_fn(
            "SpecDecoding metrics: "
            "Mean acceptance length: %.2f, "
            "Mean draft length: %.2f, "
            "Accepted throughput: %.2f tokens/s, "
            "Drafted throughput: %.2f tokens/s, "
            "Accepted: %d tokens, "
            "Drafted: %d tokens, "
            "Verified: %d tokens, "
            "Per-position acceptance rate: %s, "
            "Avg Draft acceptance rate: %.1f%%",
            mean_acceptance_length,
            mean_draft_length,
            accepted_throughput,
            draft_throughput,
            num_accepted_tokens,
            num_draft_tokens,
            num_verified_tokens,
            rates_str,
            draft_acceptance_rate,
        )
        self.reset()

    def _log_diffusion(
        self,
        log_fn,
        num_denoising_steps: int,
        num_canvas_tokens: int,
        num_committed_tokens: int,
        committed_throughput: float,
    ):
        # Each "draft" is one denoising step that re-evaluates the canvas block
        # and finalizes some of its positions.
        mean_committed_per_step = (
            num_committed_tokens / num_denoising_steps
            if num_denoising_steps > 0
            else float("nan")
        )
        mean_steps_per_canvas = (
            num_canvas_tokens / num_committed_tokens
            if num_committed_tokens > 0
            else float("nan")
        )

        log_fn(
            "DiffusionDecoding metrics: "
            "Committed token throughput: %.2f tokens/s, "
            "Mean denoising steps per canvas: %.2f, "
            "Mean tokens committed per denoising step: %.2f, "
            "Committed: %d tokens, "
            "Denoising steps: %d, "
            "Canvas positions evaluated: %d",
            committed_throughput,
            mean_steps_per_canvas,
            mean_committed_per_step,
            num_committed_tokens,
            num_denoising_steps,
            num_canvas_tokens,
        )


class SpecDecodingProm:
    """Record spec decoding metrics in Prometheus.

    The acceptance rate can be calculated using a PromQL query:

      rate(vllm:spec_decode_num_accepted_tokens_total[$interval]) /
      rate(vllm:spec_decode_num_draft_tokens_total[$interval])

    The mean acceptance length (conventionally including bonus tokens)
    can be calculated using:

      1 + (
      rate(vllm:spec_decode_num_accepted_tokens_total[$interval]) /
      rate(vllm:spec_decode_num_drafts_total[$interval]))

    The mean draft length, which is below num_speculative_tokens when drafts
    are shortened (e.g. by draft_early_exit), can be calculated using:

      rate(vllm:spec_decode_num_draft_tokens_total[$interval]) /
      rate(vllm:spec_decode_num_drafts_total[$interval])

    A per-position acceptance rate vector can be computed using

      vllm:spec_decode_num_accepted_tokens_per_pos_total[$interval] /
      vllm:spec_decode_num_draft_tokens_per_pos_total[$interval]

    Dividing by vllm:spec_decode_num_drafts_total instead under-reports later
    positions whenever drafts are shorter than num_speculative_tokens, e.g.
    under dynamic speculative decoding.

    When verification skips drafted tokens (e.g. adaptive verification), a
    skipped token is never accepted. The rate over the verified tokens is

      vllm:spec_decode_num_accepted_tokens_per_pos_total[$interval] /
      vllm:spec_decode_num_verified_tokens_per_pos_total[$interval]
    """

    _counter_cls = prometheus_client.Counter

    def __init__(
        self,
        speculative_config: SpeculativeConfig | None,
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
        is_diffusion: bool = False,
        registry: prometheus_client.CollectorRegistry | None = None,
    ):
        # Diffusion (dLLM) models reuse the spec-decode counters but expose them
        # under diffusion-native names; the per-position acceptance vector does
        # not apply, so it is omitted.
        self.is_diffusion = is_diffusion
        self.spec_decoding_enabled = speculative_config is not None or is_diffusion
        if not self.spec_decoding_enabled:
            return

        if registry is not None:
            self._counter_cls = partial(self._counter_cls, registry=registry)

        if is_diffusion:
            counter_specs = [
                ("vllm:diffusion_num_denoising_steps", "Number of denoising steps."),
                (
                    "vllm:diffusion_num_canvas_positions",
                    "Number of canvas positions evaluated.",
                ),
                (
                    "vllm:diffusion_num_committed_tokens",
                    "Number of committed (finalized) tokens.",
                ),
            ]
        else:
            counter_specs = [
                ("vllm:spec_decode_num_drafts", "Number of spec decoding drafts."),
                ("vllm:spec_decode_num_draft_tokens", "Number of draft tokens."),
                ("vllm:spec_decode_num_accepted_tokens", "Number of accepted tokens."),
                (
                    "vllm:spec_decode_num_verified_tokens",
                    "Number of draft tokens verified by the target.",
                ),
            ]

        counters = [
            create_metric_per_engine(
                self._counter_cls(name=name, documentation=doc, labelnames=labelnames),
                per_engine_labelvalues,
            )
            for name, doc in counter_specs
        ]
        # num_drafts/num_draft_tokens/num_accepted_tokens map onto denoising
        # steps/canvas positions/committed tokens in the diffusion path.
        self.counter_spec_decode_num_drafts = counters[0]
        self.counter_spec_decode_num_draft_tokens = counters[1]
        self.counter_spec_decode_num_accepted_tokens = counters[2]
        self.counter_spec_decode_num_verified_tokens = (
            None if is_diffusion else counters[3]
        )

        self.counter_spec_decode_num_accepted_tokens_per_pos: dict[
            int, list[prometheus_client.Counter]
        ] = {}
        self.counter_spec_decode_num_verified_tokens_per_pos: dict[
            int, list[prometheus_client.Counter]
        ] = {}
        self.counter_spec_decode_num_draft_tokens_per_pos: dict[
            int, list[prometheus_client.Counter]
        ] = {}
        if not is_diffusion:
            assert speculative_config is not None
            num_spec_tokens = speculative_config.num_speculative_tokens
            pos_labelnames = labelnames + ["position"]
            accepted_counter = self._counter_cls(
                name="vllm:spec_decode_num_accepted_tokens_per_pos",
                documentation="Accepted tokens per draft position.",
                labelnames=pos_labelnames,
            )
            verified_counter = self._counter_cls(
                name="vllm:spec_decode_num_verified_tokens_per_pos",
                documentation="Verified draft tokens per draft position.",
                labelnames=pos_labelnames,
            )
            draft_counter = self._counter_cls(
                name="vllm:spec_decode_num_draft_tokens_per_pos",
                documentation="Draft tokens per draft position.",
                labelnames=pos_labelnames,
            )
            self.counter_spec_decode_num_accepted_tokens_per_pos = (
                create_metric_per_engine_and_pos(
                    accepted_counter, per_engine_labelvalues, num_spec_tokens
                )
            )
            self.counter_spec_decode_num_verified_tokens_per_pos = (
                create_metric_per_engine_and_pos(
                    verified_counter, per_engine_labelvalues, num_spec_tokens
                )
            )
            self.counter_spec_decode_num_draft_tokens_per_pos = (
                create_metric_per_engine_and_pos(
                    draft_counter, per_engine_labelvalues, num_spec_tokens
                )
            )

    def observe(self, spec_decoding_stats: SpecDecodingStats, engine_idx: int = 0):
        if not self.spec_decoding_enabled:
            return
        self.counter_spec_decode_num_drafts[engine_idx].inc(
            spec_decoding_stats.num_drafts
        )
        self.counter_spec_decode_num_draft_tokens[engine_idx].inc(
            spec_decoding_stats.num_draft_tokens
        )
        self.counter_spec_decode_num_accepted_tokens[engine_idx].inc(
            spec_decoding_stats.num_accepted_tokens
        )
        if self.counter_spec_decode_num_verified_tokens is not None:
            self.counter_spec_decode_num_verified_tokens[engine_idx].inc(
                spec_decoding_stats.num_verified_tokens
            )
        for pos, counter in enumerate(
            self.counter_spec_decode_num_verified_tokens_per_pos.get(engine_idx, [])
        ):
            counter.inc(spec_decoding_stats.num_verified_tokens_per_pos[pos])
        for pos, counter in enumerate(
            self.counter_spec_decode_num_accepted_tokens_per_pos.get(engine_idx, [])
        ):
            counter.inc(spec_decoding_stats.num_accepted_tokens_per_pos[pos])
        for pos, counter in enumerate(
            self.counter_spec_decode_num_draft_tokens_per_pos.get(engine_idx, [])
        ):
            counter.inc(spec_decoding_stats.num_draft_tokens_per_pos[pos])


def create_metric_per_engine_and_pos(
    metric: prometheus_client.Counter,
    per_engine_labelvalues: dict[int, list[object]],
    num_positions: int,
) -> dict[int, list[prometheus_client.Counter]]:
    """Create a labeled metric child for each engine index and position."""
    return {
        idx: [metric.labels(*lv, str(pos)) for pos in range(num_positions)]
        for idx, lv in per_engine_labelvalues.items()
    }
