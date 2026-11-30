# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.activation_monitor import (
    ActivationMonitor,
    load_activation_monitor,
)
from vllm.model_executor.models.interfaces import supports_eagle3
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)


class ActivationMonitorRunner:
    """The model runner's interface to an activation monitor.

    The runner reports request arrivals and removals, and after sampling hands
    over the aux hidden states of every scheduled token, the batch layout and
    the tokens sampled per request. The monitor chooses the rows it reads and
    returns one score row per logits row. This stateless monitor reads only
    the logits rows, on steps where a request opted in; a stateful one can
    read every scheduled row and commit accepted tokens through the same calls.
    """

    def __init__(self, monitor: ActivationMonitor) -> None:
        self.monitor = monitor
        self.scored_req_ids: set[str] = set()

    def add_request(self, req_id: str, sampling_params: SamplingParams | None) -> None:
        if sampling_params is not None and sampling_params.return_activation_scores:
            self.scored_req_ids.add(req_id)

    def remove_request(self, req_id: str) -> None:
        self.scored_req_ids.discard(req_id)

    def score(
        self,
        aux_hidden_states: list[torch.Tensor],
        input_batch: InputBatch,
        num_sampled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return `[num_logits, num_outputs]` scores and their `cu_num_logits`,
        or None when no request in the batch opted in."""
        if not self.scored_req_ids or not any(
            req_id in self.scored_req_ids for req_id in input_batch.req_ids
        ):
            return None
        scores = self.monitor(
            [h[input_batch.logits_indices] for h in aux_hidden_states]
        )
        # Adaptive verification compacts logits on device only, so copy the
        # device offsets rather than cu_num_logits_np (as logprobs do).
        return scores, input_batch.cu_num_logits.clone()


def init_activation_monitor(
    model: nn.Module, vllm_config: VllmConfig, device: torch.device
) -> ActivationMonitorRunner:
    """Validate the worker configuration and load the probe."""
    config = vllm_config.activation_monitor_config
    assert config is not None
    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        raise NotImplementedError(
            "Activation monitors do not support pipeline parallelism yet"
        )
    spec_config = vllm_config.speculative_config
    if spec_config is not None and spec_config.uses_aux_hidden_states:
        if not spec_config.use_dflash():
            raise NotImplementedError(
                "Activation monitors cannot share aux hidden states with "
                f"speculative method {spec_config.method!r}"
            )
        if (
            spec_config.enable_adaptive_verification
            or spec_config.uses_dynamic_speculative_decoding()
        ):
            raise NotImplementedError(
                "Activation monitors require fixed-width DFlash with "
                "adaptive verification disabled"
            )
    if not supports_eagle3(model):
        raise ValueError(
            f"{type(model).__name__} does not expose aux hidden states, which "
            "activation monitors need"
        )

    hf_config = vllm_config.model_config.hf_text_config
    monitor = load_activation_monitor(
        config,
        hidden_size=hf_config.hidden_size,
        num_hidden_layers=hf_config.num_hidden_layers,
        device=device,
    )
    logger.info(
        "Loaded activation monitor %s (%s, taps=%s, outputs=%s)",
        config.model,
        monitor.spec.architecture,
        list(monitor.spec.tap_ids),
        [output.name for output in monitor.spec.outputs],
    )
    return ActivationMonitorRunner(monitor)
