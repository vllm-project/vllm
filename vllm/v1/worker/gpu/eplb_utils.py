# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import wraps
from typing import Any

import torch
import torch.nn as nn

from vllm.config import ModelConfig
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import (
    MixtureOfExperts,
    get_mixture_of_experts_model,
)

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


def step_eplb_after(*, is_dummy: bool = False) -> Callable:
    """Step EPLB after a model runner method completes successfully."""

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(self: Any, *args, **kwargs) -> Any:
            if kwargs.get("skip_eplb", False):
                # The router kernel records load before step() is reached.
                with self.eplb.suppress():
                    return fn(self, *args, **kwargs)

            # Sampling consumes the batch. Idle receivers have no requests.
            num_reqs = 0
            if not is_dummy and self.execute_model_state is not None:
                num_reqs = self.execute_model_state.input_batch.num_reqs
            result = fn(self, *args, **kwargs)
            is_profile = is_dummy and kwargs.get("is_profile", False)
            # A live idle EP rank can receive tokens, unlike a probe.
            live_receiver = (
                is_dummy
                and not is_profile
                and kwargs.get("allow_skip_drafts", False)
                and self.eplb.state is not None
                and self.eplb.state.split_load is not None
            )
            self.eplb.step(
                is_dummy=is_dummy and not live_receiver,
                is_profile=is_profile,
                num_reqs=num_reqs,
            )
            return result

        return wrapper

    return decorator


class EPLBController:
    def __init__(self, parallel_config: Any, device: torch.device):
        self.parallel_config = parallel_config
        self.device = device
        self.state: EplbState | None = None
        self.suppressed = False
        self._has_registered_models = False

    @contextmanager
    def suppress(self) -> Generator[None]:
        """Keep warmup forwards from stepping EPLB or recording expert load."""
        should_record = (
            self.state.should_record_tensor if self.state is not None else None
        )
        was_suppressed = self.suppressed
        was_recording = should_record.clone() if should_record is not None else None
        # Native receive counters bypass the router's recording flag.
        load = self.state.split_load if self.state is not None else None
        saved = load.clone() if load is not None and not was_suppressed else None
        self.suppressed = True
        if should_record is not None:
            should_record.fill_(False)
        try:
            yield
        finally:
            if saved is not None and load is not None:
                load.copy_(saved)
            if should_record is not None and was_recording is not None:
                should_record.copy_(was_recording)
            self.suppressed = was_suppressed

    def prepare_load(self) -> None:
        if self.state is not None:
            self.state.stop_async_loop()
        self.state = None
        self._has_registered_models = False
        if self.parallel_config.enable_eplb:
            self.state = EplbState(self.parallel_config, self.device)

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
            is_draft=True,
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

    def step(
        self, is_dummy: bool = False, is_profile: bool = False, num_reqs: int = -1
    ) -> None:
        if (
            not self.parallel_config.enable_eplb
            or self.suppressed
            or self.state is None
            or not self._has_registered_models
        ):
            return

        log_stats = self.parallel_config.eplb_config.log_balancedness
        self.state.step(is_dummy, is_profile, log_stats=log_stats, num_reqs=num_reqs)

    def prepare_forward(
        self,
        model_config: ModelConfig,
        num_unpadded_tokens: int,
        ubatch_slices: list | None = None,
        has_prefill: bool = False,
    ) -> None:
        if self.state is None or not self.parallel_config.enable_eplb:
            return
        self.state.set_step_kind(has_prefill)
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
