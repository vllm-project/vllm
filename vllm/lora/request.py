# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from typing import Any

import msgspec


class LoRARequest(
    msgspec.Struct,
    omit_defaults=True,  # type: ignore[call-arg]
    array_like=True,
):  # type: ignore[call-arg]
    """Request for a LoRA adapter.

    lora_int_id must be globally unique for a given adapter.
    This is currently not enforced in vLLM.

    load_inplace: If True, forces reloading the adapter even if one
        with the same lora_int_id already exists in the cache. This replaces
        the existing adapter in-place. If False (default), only loads if the
        adapter is not already loaded.
    """

    lora_name: str
    lora_int_id: int
    lora_path: str = ""
    base_model_name: str | None = msgspec.field(default=None)
    load_inplace: bool = False
    is_3d_lora_weight: bool = False
    """Whether this adapter's MoE weights are stored in the 3D fused
    `gate_up_proj` / `down_proj` layout (one fused tensor per layer) or the
    2D per-expert split layout (separate `gate_proj` / `up_proj` / `down_proj`
    tensors per expert). Only consulted when the engine is started with
    `enable_mixed_moe_lora_format=True`; otherwise it is ignored and the
    on-disk format is inferred from the base model."""
    lora_cache_key: str | None = None
    """Identifies this adapter's weights in prefix-cache block hashes, in
    addition to the name and path. Set it to a value unique to the weights,
    such as a training step, when they change under the same name and path,
    so that requests do not reuse KV computed with earlier weights. Once
    `add_lora` is called with a key, the engine keys every request for that
    `lora_int_id` with it, whatever key the request carries, and the requests
    already running recompute their KV with the weights now loaded."""

    def __post_init__(self):
        if self.lora_int_id < 1:
            raise ValueError(f"id must be > 0, got {self.lora_int_id}")

        # Ensure lora_path is not empty
        assert self.lora_path, "lora_path cannot be empty"

    @property
    def adapter_id(self):
        return self.lora_int_id

    @property
    def name(self):
        return self.lora_name

    @property
    def path(self):
        return self.lora_path

    def __eq__(self, value: object) -> bool:
        """Compares lora_name and lora_int_id. A name loaded again at runtime
        gets a new lora_int_id while requests for the old one may still be
        running, and the engine needs both adapters active.
        """
        return (
            isinstance(value, self.__class__)
            and self.lora_name == value.lora_name
            and self.lora_int_id == value.lora_int_id
        )

    def __hash__(self) -> int:
        return hash((self.lora_name, self.lora_int_id))


class _TensorLoRARequest(LoRARequest):
    """Worker-local request for internal integrations such as verl.

    Construct this after the framework has received and retained the complete
    adapter tensors on the worker. Do not pass it through engine requests or
    the public add_lora RPC. The framework owns update synchronization.

    Warning:
        Prefix cache keys use the adapter name, path and `lora_cache_key`, not
        tensor contents. After replacing weights under the same name and path,
        call the engine's `add_lora` with a `LoRARequest` for the same adapter
        ID and a new `lora_cache_key`. Without it, requests can reuse stale KV
        cache and produce incorrect outputs, even if the adapter ID changes,
        unless the framework invalidates the old KV cache before resuming
        inference.

    """

    _lora_tensors: dict[str, Any] | None = None
    _peft_config: dict[str, Any] | None = None

    def __post_init__(self):
        super().__post_init__()
        if self._lora_tensors is None or self._peft_config is None:
            raise ValueError("_lora_tensors and _peft_config must be provided together")
        if not self._lora_tensors:
            raise ValueError("_lora_tensors cannot be empty")
