# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`InputProcessor` keys encoder outputs by LoRA adapter only when the adapter
can change them, i.e. with `enable_tower_connector_lora`."""

import pytest

from vllm import SamplingParams
from vllm.config.lora import LoRAConfig
from vllm.config.utils import hash_factors
from vllm.engine.arg_utils import EngineArgs
from vllm.inputs.engine import mm_input
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.engine.input_processor import InputProcessor

LORA_FACTORS = {"lora_name": "adapter", "lora_path": "/adapter"}


def _make_processor(enable_tower_connector_lora: bool | None) -> InputProcessor:
    processor = object.__new__(InputProcessor)
    processor.lora_config = (
        None
        if enable_tower_connector_lora is None
        else LoRAConfig(enable_tower_connector_lora=enable_tower_connector_lora)
    )
    return processor


class _DummyMMRequest:
    def __init__(self, request_id: str, identifier: str, mm_hash: str) -> None:
        self.request_id = request_id
        self.mm_features = [
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier=identifier,
                mm_position=PlaceholderRange(offset=0, length=4),
                mm_hash=mm_hash,
            )
        ]

    def get_num_encoder_embeds(self, input_id: int) -> int:
        return self.mm_features[input_id].mm_position.length


@pytest.mark.parametrize(
    ("enable_tower_connector_lora", "lora_version", "expected"),
    [
        (False, "1", "image-hash"),
        (True, None, f"lora:{hash_factors(LORA_FACTORS)}:image-hash"),
        (
            True,
            "1",
            f"lora:{hash_factors({**LORA_FACTORS, 'lora_version': '1'})}:image-hash",
        ),
    ],
)
def test_mm_identifier_includes_lora_version(
    enable_tower_connector_lora, lora_version, expected
):
    config = EngineArgs(
        model="llava-hf/llava-1.5-7b-hf",
        max_model_len=2048,
        enable_lora=True,
        enable_tower_connector_lora=enable_tower_connector_lora,
    ).create_engine_config()
    prompt = mm_input(
        prompt_token_ids=[0] * 600,
        mm_kwargs={"image": [None]},
        mm_hashes={"image": ["image-hash"]},
        mm_placeholders={"image": [PlaceholderRange(offset=0, length=576)]},
    )

    request = InputProcessor(config).process_inputs(
        "req",
        prompt,
        SamplingParams(),
        ("generate",),
        lora_request=LoRARequest("adapter", 1, "/adapter", lora_version=lora_version),
    )

    assert request.mm_features is not None
    (feature,) = request.mm_features
    assert feature.identifier == expected
    assert feature.mm_hash == "image-hash"


def test_mm_identifier_domain_separates_base_and_lora():
    lora = LoRARequest("adapter", 1, "/adapter")
    lora_v1 = LoRARequest("adapter", 1, "/adapter", lora_version="1")

    # Without tower/connector LoRA, base and LoRA share the untagged mm_hash.
    for setting in (None, False):
        processor = _make_processor(setting)
        assert processor._get_mm_identifier("image-hash", None) == "image-hash"
        assert processor._get_mm_identifier("image-hash", lora) == "image-hash"

    # With tower/connector LoRA enabled, base and LoRA are tagged into disjoint domains.
    processor = _make_processor(True)
    assert processor._get_mm_identifier("image-hash", None) == "base:image-hash"
    assert (
        processor._get_mm_identifier("image-hash", lora)
        == f"lora:{hash_factors(LORA_FACTORS)}:image-hash"
    )
    assert (
        processor._get_mm_identifier("image-hash", lora_v1)
        == f"lora:{hash_factors({**LORA_FACTORS, 'lora_version': '1'})}:image-hash"
    )


def test_mm_identifier_prevents_cross_tenant_uuid_forgery():
    processor = _make_processor(True)
    tenant_a = LoRARequest("tenant-a", 1, "/adapters/a")
    tenant_b = LoRARequest("tenant-b", 2, "/adapters/b")

    victim_lora_id = processor._get_mm_identifier("victim-uuid", tenant_a)
    # Base caller supplying the victim LoRA's exact identifier as its UUID
    # must not collide with the LoRA tenant's cache entry.
    forged_base_id = processor._get_mm_identifier(victim_lora_id, None)
    assert forged_base_id != victim_lora_id

    # LoRA caller supplying a base caller's identifier must not collide either.
    victim_base_id = processor._get_mm_identifier("base-uuid", None)
    forged_lora_id = processor._get_mm_identifier(victim_base_id, tenant_a)
    assert forged_lora_id != victim_base_id

    # Another LoRA tenant supplying tenant A's identifier must not collide.
    forged_other_lora_id = processor._get_mm_identifier(victim_lora_id, tenant_b)
    assert forged_other_lora_id != victim_lora_id

    # Verify EncoderCacheManager isolates the forged base request from the
    # cached LoRA entry while still serving legitimate same-tenant repeats.
    cache = EncoderCacheManager(cache_size=16)
    victim_req = _DummyMMRequest("victim", victim_lora_id, "victim-uuid")
    assert cache.can_allocate(victim_req, 0, int(1e9), 0)
    cache.allocate(victim_req, 0)

    forged_base_req = _DummyMMRequest("attacker", forged_base_id, victim_lora_id)
    assert not cache.check_and_update_cache(forged_base_req, 0)

    repeat_id = processor._get_mm_identifier("victim-uuid", tenant_a)
    repeat_req = _DummyMMRequest("victim-repeat", repeat_id, "victim-uuid")
    assert cache.check_and_update_cache(repeat_req, 0)
