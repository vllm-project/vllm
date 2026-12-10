# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import wraps
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from vllm.config import ModelConfig
from vllm.config.expert_load import (
    ExpertLoadStatsConfig,
    resolve_expert_load_stats_mode,
)
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.distributed.expert_load import ExpertLoadState
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import (
    MixtureOfExperts,
    get_mixture_of_experts_model,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def eplb_draft_model_name(model_config: ModelConfig) -> str:
    """Return the EPLB step-log display name for a draft model."""
    return f"{model_config.model} (draft)"


def draft_model_supports_eplb(
    speculative_config: Any | None,
    draft_moe_model: MixtureOfExperts | None,
) -> bool:
    """Return whether a draft MoE model should register with EPLB."""
    if draft_moe_model is None:
        return False
    if speculative_config is None or speculative_config.draft_model_config is None:
        return False
    if not getattr(speculative_config, "draft_enable_eplb", True):
        return False
    return type(speculative_config.speculator_config).supports_draft_eplb(
        speculative_config.draft_model_config
    )


def finish_eplb_step(
    model_runner: Any,
    *,
    is_dummy: bool = False,
    is_profile: bool = False,
    skip_eplb: bool = False,
    skip_policy_recording: bool = False,
    skip_counter_clear: bool = False,
    stats_scheduler_step: bool = False,
    advance_eplb: bool = True,
) -> None:
    stats = getattr(model_runner, "expert_load_stats", None)
    eplb = model_runner.eplb
    history_step = eplb.prepare_load_step(
        is_dummy=is_dummy,
        is_profile=is_profile,
        skip_eplb=skip_eplb,
        skip_policy_recording=skip_policy_recording,
        skip_counter_clear=skip_counter_clear,
        stats_scheduler_step=stats_scheduler_step,
    )
    if eplb.suppressed:
        if stats is not None:
            stats.discard_step()
        eplb.finish_load_step()
        return
    if stats is not None and (not is_dummy or stats_scheduler_step):
        stats.finish_step(
            clear_shared=skip_eplb,
            history_step=history_step,
        )
    if skip_eplb:
        eplb.finish_load_step()
        return
    if advance_eplb:
        eplb.step(is_dummy=is_dummy, is_profile=is_profile if is_dummy else False)
    else:
        eplb.finish_load_step()


def finish_eplb_step_no_forward(model_runner: Any) -> None:
    finish_eplb_step(
        model_runner,
        skip_policy_recording=True,
        skip_counter_clear=True,
        advance_eplb=False,
    )


def step_eplb_after(*, is_dummy: bool = False) -> Callable:
    """Step EPLB after a model runner method completes successfully."""

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(self: Any, *args, **kwargs) -> Any:
            stats = getattr(self, "expert_load_stats", None)
            try:
                if kwargs.get("skip_eplb", False):
                    # The router kernel records load before step() is reached.
                    with self.eplb.suppress(
                        stats_active=(stats is not None and stats.recording_enabled)
                    ):
                        result = fn(self, *args, **kwargs)
                else:
                    result = fn(self, *args, **kwargs)
            except BaseException:
                if stats is not None:
                    stats.abort_step()
                self.eplb.abort_load_step()
                raise

            finish_eplb_step(
                self,
                is_dummy=is_dummy,
                is_profile=kwargs.get("is_profile", False),
                skip_eplb=kwargs.get("skip_eplb", False),
                stats_scheduler_step=kwargs.get("stats_scheduler_step", False),
            )
            return result

        return wrapper

    return decorator


@contextmanager
def preserve_serving_state(model_runner: "GPUModelRunner") -> Generator[None]:
    """Keep the elastic EP warmup out of the request pool and the KV cache."""
    # After the drain only parked streaming sessions still hold a slot, and
    # those are re-added from NewRequestData on their next chunk.
    _remove_all_requests(model_runner)
    model_runner.block_tables.redirect_writes_to_null_block = True
    try:
        yield
    finally:
        _remove_all_requests(model_runner)
        model_runner.block_tables.redirect_writes_to_null_block = False
        if model_runner.kv_block_zeroer is not None:
            model_runner.kv_block_zeroer.zero_block_ids([0])


def _remove_all_requests(model_runner: "GPUModelRunner") -> None:
    for req_id in list(model_runner.req_states.req_id_to_index):
        model_runner._remove_request(req_id)


class EPLBController:
    def __init__(
        self,
        parallel_config: Any,
        device: torch.device,
        stats_config: ExpertLoadStatsConfig | None = None,
        summary_job_owner: Any | None = None,
    ):
        self.parallel_config = parallel_config
        self.device = device
        self.stats_config = stats_config
        self.state: EplbState | None = None
        self.expert_load_state: ExpertLoadState | None = None
        self.suppressed = False
        self._has_registered_models = False
        self.stats_owner = False
        stats_mode = resolve_expert_load_stats_mode(
            stats_config,
            (
                parallel_config.eplb_config.log_balancedness
                if stats_config is None and parallel_config.enable_eplb
                else False
            ),
            eplb_enabled=parallel_config.enable_eplb,
        )
        self.legacy_policy_recording = stats_mode == "legacy"
        self.stats_enabled = stats_mode == "explicit"
        self.legacy_stats_reporter: Any | None = None
        if self.legacy_policy_recording:
            from vllm.v1.worker.expert_load_stats import ExpertLoadReporter

            self.legacy_stats_reporter = ExpertLoadReporter(
                summary_job_owner=summary_job_owner
            )
        self.stats_recording = False
        self._load_step_prepared = False
        self._load_step_clear = False
        self._suppressed_clear_pending = False

    @contextmanager
    def suppress(self, *, stats_active: bool = False) -> Generator[None]:
        """Keep warmup forwards from stepping EPLB or recording expert load."""
        should_record = (
            self.state.should_record_tensor if self.state is not None else None
        )
        was_suppressed = self.suppressed
        was_recording = should_record.clone() if should_record is not None else None
        self.suppressed = True
        if should_record is not None:
            should_record.fill_(stats_active)
        try:
            yield
        finally:
            if should_record is not None and was_recording is not None:
                should_record.copy_(was_recording)
            self.suppressed = was_suppressed

    def prepare_load(self, expert_load_state: ExpertLoadState | None = None) -> None:
        if self.state is not None:
            self.state.stop_async_loop()
        self.state = None
        self.expert_load_state = expert_load_state
        self._has_registered_models = False
        if self.parallel_config.enable_eplb:
            trace_window_size = (
                self.stats_config.window_size
                if self.stats_config is not None
                and self.stats_config.enabled
                and self.stats_config.trace_output_dir
                else 0
            )
            policy_window_size = self.parallel_config.eplb_config.window_size
            if self.expert_load_state is None:
                self.expert_load_state = ExpertLoadState(
                    self.device,
                    policy_window_size + trace_window_size,
                    policy_window_size=policy_window_size,
                    trace_window_size=trace_window_size,
                )
            self.state = EplbState(
                self.parallel_config,
                self.device,
                trace_window_size,
                self.stats_enabled or self.legacy_policy_recording,
                self.expert_load_state,
            )

    def set_stats_owner(self, enabled: bool) -> None:
        self.stats_owner = enabled
        self.stats_recording = False
        if self.state is not None:
            self.refresh_recording_gate()

    def reset_legacy_stats_reporter(self) -> None:
        if self.legacy_stats_reporter is not None:
            self.legacy_stats_reporter.reset()

    @property
    def history_step(self) -> int | None:
        return self.state.expert_load_window_step if self.state is not None else None

    def set_stats_recording(self, enabled: bool) -> None:
        if self.legacy_policy_recording:
            enabled = False
        if not self.stats_owner or self.stats_recording == enabled:
            return
        self.stats_recording = enabled
        if self.state is not None:
            self.refresh_recording_gate()

    def refresh_recording_gate(self) -> None:
        if self.state is None:
            return
        if self.suppressed:
            should_record = self.state.should_record_tensor
            if should_record is not None:
                should_record.fill_(False)
                self.state._should_record_value = False
            return
        self.state._update_layer_should_record(
            log_stats=self.legacy_policy_recording,
            stats_record=self.stats_recording,
        )

    def set_suppressed(self, suppressed: bool) -> None:
        if suppressed and not self.suppressed:
            self._suppressed_clear_pending = True
        elif not suppressed and self._suppressed_clear_pending:
            if self.expert_load_state is not None:
                self.expert_load_state.clear_current()
            self._suppressed_clear_pending = False
        self.suppressed = suppressed
        self.refresh_recording_gate()

    def _should_record_policy_sample(
        self, *, skip_eplb: bool, skip_policy_recording: bool
    ) -> bool:
        return (
            self.state is not None
            and not skip_eplb
            and not skip_policy_recording
            and self.state._should_record_current_step(log_stats=False)
        )

    def _legacy_summary_due(self) -> bool:
        if not self.legacy_policy_recording or self.state is None:
            return False
        return self.state._should_log_stats_current_step()

    def prepare_load_step(
        self,
        *,
        is_dummy: bool,
        is_profile: bool,
        skip_eplb: bool,
        skip_policy_recording: bool = False,
        skip_counter_clear: bool = False,
        stats_scheduler_step: bool = False,
    ) -> int | None:
        self._load_step_prepared = False
        self._load_step_clear = False
        if self.suppressed:
            if (
                self._suppressed_clear_pending
                and not skip_counter_clear
                and self.expert_load_state is not None
            ):
                self.expert_load_state.clear_current()
                self._suppressed_clear_pending = False
            return None
        if (
            self.state is None
            or not self.parallel_config.enable_eplb
            or not self._has_registered_models
        ):
            if is_dummy and self.expert_load_state is not None:
                self.expert_load_state.clear_current()
            return None
        if is_profile:
            if is_dummy and self.expert_load_state is not None:
                self.expert_load_state.clear_current()
            return None
        if (
            self.expert_load_state is not None
            and self.expert_load_state.trace_window_size
            and (not is_dummy or stats_scheduler_step)
        ):
            self.expert_load_state.advance_step()
        if is_dummy:
            assert self.expert_load_state is not None
            if not skip_counter_clear:
                self.expert_load_state.clear_current()
            self._load_step_prepared = True
            self._load_step_clear = not skip_counter_clear
            return None

        policy_recording = self._should_record_policy_sample(
            skip_eplb=skip_eplb, skip_policy_recording=skip_policy_recording
        )
        legacy_summary_due = self._legacy_summary_due()
        stats_trace = (
            self.stats_recording
            and self.stats_config is not None
            and self.stats_config.enabled
            and bool(self.stats_config.trace_output_dir)
        )
        history_step = self.state.commit_load_step(
            policy_record=policy_recording, stats_trace=stats_trace
        )
        self._load_step_prepared = True
        self._load_step_clear = not skip_counter_clear and (
            skip_eplb
            or policy_recording
            or legacy_summary_due
            or stats_trace
            or self.stats_recording
        )
        return history_step

    def finish_load_step(self) -> None:
        if self._load_step_prepared and self._load_step_clear:
            assert self.expert_load_state is not None
            self.expert_load_state.clear_current()
        self._load_step_prepared = False
        self._load_step_clear = False

    def abort_load_step(self) -> None:
        if self.expert_load_state is not None:
            self.expert_load_state.clear_current()
        self._load_step_prepared = False
        self._load_step_clear = False

    def maybe_register_speculator(
        self,
        speculator: Any | None,
        speculative_config: Any | None,
        load_dummy_weights: bool,
    ) -> bool:
        # if speculator is a moe model, add it to eplb
        if (
            speculator is None
            or not hasattr(speculator, "model")
            or not self.parallel_config.enable_eplb
            or load_dummy_weights
        ):
            return False

        draft_model = speculator.model
        draft_moe_model = get_mixture_of_experts_model(draft_model)
        if not draft_model_supports_eplb(speculative_config, draft_moe_model):
            return False
        assert draft_moe_model is not None

        assert not self.parallel_config.enable_elastic_ep, (
            "Elastic EP is not supported with draft model."
        )
        assert speculative_config is not None
        draft_model_config = speculative_config.draft_model_config
        assert draft_model_config is not None
        logger.info_once(
            "EPLB is enabled for MoE part of drafter model %s.",
            draft_model_config.model,
        )
        assert self.state is not None
        self.state.add_model(
            draft_moe_model,
            draft_model_config,
            model_name=eplb_draft_model_name(draft_model_config),
        )
        speculator.set_eplb_state(self.state)
        self._has_registered_models = True
        return True

    def maybe_register_model(self, model: nn.Module, model_config: ModelConfig) -> bool:
        if not self.parallel_config.enable_eplb:
            return False

        moe_model = get_mixture_of_experts_model(model)
        if moe_model is None:
            return False

        logger.info_once(
            "EPLB is enabled for MoE part of model %s.", model_config.model
        )
        assert self.state is not None
        self.state.add_model(moe_model, model_config)
        self._has_registered_models = True
        return True

    def maybe_start_async_loop(
        self, eplb_models_added: bool, load_dummy_weights: bool = False
    ) -> None:
        # A scaling-up worker registers to join the communicator handshake, but
        # its groups are not live yet, so _perform_eplb_reshuffle() starts this.
        if load_dummy_weights:
            return
        if eplb_models_added and self.state is not None and self.state.is_async:
            self.state.start_async_loop()

    def step(self, is_dummy: bool = False, is_profile: bool = False) -> None:
        if self.suppressed:
            self.finish_load_step()
            return
        if (
            not self.parallel_config.enable_eplb
            or self.state is None
            or not self._has_registered_models
        ):
            return

        load_committed = self._load_step_prepared
        clear_load_state = self._load_step_clear
        self._load_step_prepared = False
        self._load_step_clear = False
        legacy_summary_due = self._legacy_summary_due()
        if (
            self.legacy_policy_recording
            and self.legacy_stats_reporter is not None
            and not is_profile
            and legacy_summary_due
        ):
            self.legacy_stats_reporter.report_eplb_step(
                self.state, self.state.expert_rearrangement_step
            )
        self.state.step(
            is_dummy,
            is_profile,
            log_stats=self.legacy_policy_recording,
            stats_record=self.stats_recording,
            stats_trace=(
                not is_dummy
                and self.stats_recording
                and self.stats_config is not None
                and self.stats_config.enabled
                and bool(self.stats_config.trace_output_dir)
            ),
            load_committed=load_committed,
            clear_load_state=clear_load_state,
        )

    def prepare_forward(
        self,
        model_config: ModelConfig,
        num_unpadded_tokens: int,
        ubatch_slices: list | None = None,
    ) -> None:
        if self.state is None or not self.parallel_config.enable_eplb:
            return
        self.state.prepare_forward(model_config, num_unpadded_tokens, ubatch_slices)

    def setup_from_mapping(
        self,
        model_config: ModelConfig,
        expanded_physical_to_logical: torch.Tensor,
    ) -> None:
        # Update in place: a fresh EplbState would build a second communicator
        # over a group the other ranks have already left.
        assert self.state is not None
        self.state.update_mapping(model_config, expanded_physical_to_logical)
