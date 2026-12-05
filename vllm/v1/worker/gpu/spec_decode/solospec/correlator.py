# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A LiLiCorr correlator as SoloSpec's draft head: it picks the draft tokens of
a block together, in place of the argmax or sample of each draft row."""

from collections.abc import Callable
from pathlib import Path

import torch
from safetensors.torch import load_file

from vllm.compilation.backends import set_model_tag
from vllm.compilation.wrapper import remove_bytecode_hooks
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.models.lilicorr import LiLiCorrHead
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.solospec.config import (
    CORRELATOR_WEIGHTS_FILE,
    load_correlator_config,
)


class CorrelatorHead:
    """A LiLiCorr correlator as the draft head of SoloSpec.

    For each draft row of a block, the head takes the top-k candidates of the
    draft logits. It scores the transitions between the candidates of
    neighboring rows from the candidates' token embeddings and log
    probabilities, the rows' hidden states and the anchor: the verifier's
    hidden state at the last accepted token, which predicted the block's
    pending token. A walk over the scores picks the draft tokens
    (`CandidateSampler`, as for LiLiCorr).

    The folder holds `config.json` with `CORRELATOR_CONFIG_KEYS` and
    `model.safetensors` with every tensor of `LiLiCorrHead` in the model
    dtype, under the module names of the head (a `lilicorr.` prefix is
    removed). `unmet_correlator_requirements` checks the folder.
    """

    def __init__(
        self,
        folder: Path,
        *,
        num_steps: int,
        max_num_reqs: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.folder = folder
        self.config = load_correlator_config(folder)
        self.num_steps = num_steps
        self.max_num_reqs = max_num_reqs
        self.top_k = self.config["lilicorr_candidate_topk"]
        self.dtype = dtype
        self.device = device
        # The draft graph reads these; prepare_anchor fills them before it runs.
        self.anchor_hidden = torch.zeros(
            max_num_reqs, hidden_size, dtype=dtype, device=device
        )
        self.anchor_valid = torch.zeros(max_num_reqs, dtype=torch.bool, device=device)
        self.head: LiLiCorrHead | None = None
        self.sampler: CandidateSampler | None = None

    def load(self, vllm_config: VllmConfig) -> None:
        """Builds the head, compiled under its own model tag when the config
        compiles, and loads its weights. Refuses missing or unknown tensors,
        and tensors of another shape or not in FP32, FP16 or BF16. Then makes
        the sampler's buffers, whose size the head has checked."""
        config = self.config
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(self.dtype),
            self.device,
            set_model_tag("solospec_correlator"),
        ):
            head = LiLiCorrHead(
                model_hidden_size=config["hidden_size"],
                block_size=config["block_size"],
                rms_norm_eps=config["rms_norm_eps"],
                config=config,
            )
        try:
            self._load_weights(head)
        except Exception:
            # The bytecode hook of a compiled head would keep its weights.
            remove_bytecode_hooks(head)
            raise
        self.head = head
        self.sampler = CandidateSampler(
            self.max_num_reqs, self.num_steps, self.top_k, self.device
        )

    def _load_weights(self, head: LiLiCorrHead) -> None:
        """Checks the weights against the head and loads them."""
        tensors = load_file(self.folder / CORRELATOR_WEIGHTS_FILE)
        weights = {name.removeprefix("lilicorr."): t for name, t in tensors.items()}
        if len(weights) < len(tensors):
            raise ValueError(
                f"The correlator in {self.folder} has a tensor under two names, "
                "with and without the prefix lilicorr."
            )
        # The loader would skip some unknown tensors, such as biases, cut a
        # tensor that is too large and cast integer codes.
        params = dict(head.named_parameters())
        if names := sorted(params.keys() ^ weights.keys()):
            raise ValueError(
                f"The correlator in {self.folder} lacks or does not know the "
                f"tensors {names}."
            )
        if wrong := sorted(
            name
            for name, tensor in weights.items()
            if tensor.shape != params[name].shape
            or tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        ):
            raise ValueError(
                f"The correlator in {self.folder} has the tensors {wrong} in "
                "another shape than its config gives, or not in FP32, FP16 or BF16."
            )
        AutoWeightsLoader(head).load_weights(weights.items())
        # From the loaded weights, before the linear layers take their
        # runtime format.
        head.materialize_inference_buffers(self.device, self.dtype)
        for module in head.modules():
            quant_method = getattr(module, "quant_method", None)
            if isinstance(quant_method, QuantizeMethodBase):
                quant_method.process_weights_after_loading(module)

    def prepare_anchor(
        self,
        # [num_tokens, hidden_size]
        last_hidden_states: torch.Tensor,
        # [num_reqs + 1]
        query_start_loc: torch.Tensor,
        # [num_reqs]
        num_rejected: torch.Tensor,
        num_reqs: int,
    ) -> None:
        """Each request's anchor: the verifier's hidden state at its last
        accepted token. It runs before the draft graph."""
        starts = query_start_loc[:num_reqs]
        ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
        valid = ends > starts
        rows = (ends - 1).clamp(min=0).long()
        # Padded requests of the graph get no anchor.
        self.anchor_valid.zero_()
        self.anchor_hidden[:num_reqs] = last_hidden_states[rows] * valid[:, None]
        self.anchor_valid[:num_reqs] = valid

    def candidates(
        self,
        # [num_reqs * num_steps, vocab_size], the mask token at -inf
        logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The top-k candidates of each draft row and their FP32 log
        probabilities. Apart from `draft`, so that the logits are freed before
        the head runs."""
        candidate_ids = logits.topk(self.top_k, dim=-1).indices
        return candidate_ids, compute_token_logprobs(logits, candidate_ids)

    def draft(
        self,
        # [num_reqs * num_steps, hidden_size]
        hidden_rows: torch.Tensor,
        # [num_reqs * num_steps, top_k], from `candidates`
        candidate_ids: torch.Tensor,
        log_probs: torch.Tensor,
        num_reqs: int,
        # The target's embedding entry point: a quantized embedding has no
        # usable weight.
        embed_tokens: Callable[[torch.Tensor], torch.Tensor],
        # The sampling buffers of the speculator, as for DFlash2.
        sample_pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
        use_fp64: bool,
    ) -> None:
        """Write each request's draft tokens to `draft_tokens`, and with
        probabilistic drafts their proposal distribution to `draft_logits`."""
        assert self.head is not None and self.sampler is not None
        shape = (num_reqs, self.num_steps, self.top_k)
        candidate_ids = candidate_ids.view(shape)
        scores = self.head(
            embed_tokens(candidate_ids),
            log_probs.view(shape),
            hidden_rows.view(num_reqs, self.num_steps, -1),
            self.anchor_hidden[:num_reqs],
            self.anchor_valid[:num_reqs],
        )
        self.sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            draft_logits,
            use_fp64,
        )
