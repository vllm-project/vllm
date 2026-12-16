# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch
from torch import nn

from vllm.config import SpeculativeConfig, VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.activation_monitor import (
    ActivationMonitor,
    load_activation_monitor,
)
from vllm.model_executor.models.interfaces import SupportsEagle3, supports_eagle3
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    resolve_eagle3_aux_layers,
)

logger = init_logger(__name__)


class ActivationMonitorRunner:
    """The model runner's interface to an activation monitor.

    The runner reports request arrivals and removals and, after sampling,
    hands over the aux hidden states of every scheduled token. On steps where
    a request opted in, the monitor returns one score row per logits row.
    """

    def __init__(self, monitor: ActivationMonitor) -> None:
        self.monitor = monitor
        self.scored_req_ids: set[str] = set()
        # The layers the decoder returns aux hidden states for, and where the
        # probe's layers, and a drafter's, sit among them.
        self.aux_layers = monitor.aux_layers
        self.aux_indices = list(range(len(monitor.aux_layers)))
        self.drafter_aux_indices: list[int] | None = None

    def set_aux_layers(
        self, model: SupportsEagle3, spec_config: SpeculativeConfig | None
    ) -> None:
        """Sets the aux hidden state layers the decoder returns.

        These are the probe's layers and, for a drafter that reads aux hidden
        states, the drafter's, once each in layer order.

        Args:
            model: The target model.
            spec_config: The speculative decoding config, if any.

        """
        layers = self.monitor.aux_layers
        drafter: list[int] | None = None
        if spec_config is not None and spec_config.uses_aux_hidden_states:
            # The layers the drafter reads without a monitor, in the order the
            # decoder returns them.
            drafter = sorted(set(resolve_eagle3_aux_layers(model, spec_config)))
            layers = tuple(sorted(set(layers) | set(drafter)))
            logger.info(
                "Aux hidden state layers %s: %s for the activation monitor, %s "
                "for the drafter",
                list(layers),
                list(self.monitor.aux_layers),
                drafter,
            )
        self.aux_layers = layers
        self.aux_indices = [layers.index(i) for i in self.monitor.aux_layers]
        self.drafter_aux_indices = (
            None if drafter is None else [layers.index(i) for i in drafter]
        )
        # Monitors reject pipeline parallelism, so skip the PP aux slots and relay.
        model.set_aux_hidden_state_layers(layers)

    def add_request(self, req_id: str, sampling_params: SamplingParams | None) -> None:
        if sampling_params is not None and sampling_params.return_activation_scores:
            self.scored_req_ids.add(req_id)

    def remove_request(self, req_id: str) -> None:
        self.scored_req_ids.discard(req_id)

    def check_aux_hidden_states(
        self, aux_hidden_states: list[torch.Tensor] | None
    ) -> None:
        """Checks that the decoder returned one aux hidden state per layer.

        Runs on the dummy runs, so that a decoder that skips a requested layer
        fails before serving. The probe and a drafter index the returned list,
        so a short one would otherwise fail inside the engine or give the
        drafter the wrong layers without an error.

        Args:
            aux_hidden_states: The aux hidden states of a forward pass.

        Raises:
            ValueError: The decoder returned too few or too many.

        """
        layers = list(self.aux_layers)
        returned = 0 if aux_hidden_states is None else len(aux_hidden_states)
        if returned != len(layers):
            raise ValueError(
                f"Expected one aux hidden state per layer {layers}, but the "
                f"model returned {returned}"
            )

    def profile(
        self, aux_hidden_states: list[torch.Tensor], max_num_logits: int
    ) -> None:
        """Profiles a fully scored batch, including draft verification rows.

        Args:
            aux_hidden_states: The profile run's residual activations.
            max_num_logits: Maximum logits rows across all requests.

        """
        # The dummy sampler only needs one row per request.
        tap = aux_hidden_states[0]
        indices = torch.arange(min(max_num_logits, tap.shape[0]), device=tap.device)
        self._score_rows(aux_hidden_states, indices)

    def drafter_aux_hidden_states(
        self, aux_hidden_states: list[torch.Tensor] | None
    ) -> list[torch.Tensor] | None:
        """Returns the drafter's layers among the decoder's aux hidden states.

        Args:
            aux_hidden_states: The aux hidden states the decoder returned.

        Returns:
            The drafter's layers, as it reads them without a monitor, or None
            for a drafter that reads none.

        """
        if self.drafter_aux_indices is None or aux_hidden_states is None:
            return None
        return [aux_hidden_states[i] for i in self.drafter_aux_indices]

    def score(
        self, aux_hidden_states: list[torch.Tensor], input_batch: InputBatch
    ) -> tuple[torch.Tensor, np.ndarray] | None:
        """Scores the logits rows of a step.

        Args:
            aux_hidden_states: The aux hidden states of every scheduled token.
            input_batch: The step's batch.

        Returns:
            `[num_logits, num_outputs]` scores and their host `cu_num_logits`,
            or None when no request in the batch opted in.

        """
        if not self.scored_req_ids or not any(
            req_id in self.scored_req_ids for req_id in input_batch.req_ids
        ):
            return None
        scores = self._score_rows(aux_hidden_states, input_batch.logits_indices)
        return scores, input_batch.cu_num_logits_np

    def _score_rows(
        self, aux_hidden_states: list[torch.Tensor], logits_indices: torch.Tensor
    ) -> torch.Tensor:
        return self.monitor(
            [aux_hidden_states[i][logits_indices] for i in self.aux_indices]
        )


def init_activation_monitor(
    model: nn.Module, vllm_config: VllmConfig, device: torch.device
) -> ActivationMonitorRunner:
    """Loads the probe and makes the decoder return the residuals it reads.

    The decoder also returns the residuals that a drafter which reads aux
    hidden states needs.

    The residuals come back through the aux hidden state outputs that EAGLE-3
    uses, so CUDA graphs and torch.compile need no special handling.
    """
    config = vllm_config.activation_monitor_config
    assert config is not None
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
    runner = ActivationMonitorRunner(monitor)
    runner.set_aux_layers(model, vllm_config.speculative_config)
    logger.info(
        "Loaded activation monitor %s (%s, taps=%s, outputs=%s)",
        config.model,
        monitor.spec.architecture,
        list(monitor.spec.tap_ids),
        [output.name for output in monitor.spec.outputs],
    )
    return runner
