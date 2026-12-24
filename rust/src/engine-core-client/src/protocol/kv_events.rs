// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! KV cache events published by the engine's `ZmqEventPublisher`.
//!
//! Original Python definitions:
//! <https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_events.py>

use std::fmt;

use serde::de::value::MapAccessDeserializer;
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_tuple::{Deserialize_tuple, Serialize_tuple};
use serde_with::{DeserializeAs as _, serde_as};
use thiserror_ext::AsReport as _;

use super::serde_utils::AllowTrailingFields;
use crate::error::{Error, Result};

/// One scheduler step's KV cache events (`KVEventBatch`).
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple)]
pub struct KvEventBatch {
    /// Engine wall-clock time, in seconds since the Unix epoch.
    pub ts: f64,
    pub events: Vec<KvCacheEvent>,
    #[serde(default)]
    pub data_parallel_rank: Option<u32>,
}

impl KvEventBatch {
    /// Decode a published payload, skipping fields appended by newer engines.
    pub fn decode(payload: &[u8]) -> Result<Self> {
        AllowTrailingFields::deserialize_as(&mut rmp_serde::Deserializer::new(payload)).map_err(
            |error: rmp_serde::decode::Error| Error::Decode {
                target_type: "KvEventBatch",
                message: error.to_report_string(),
            },
        )
    }
}

/// A KV cache event, tagged with its Python class name.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type")]
pub enum KvCacheEvent {
    BlockStored(BlockStored),
    BlockRemoved(BlockRemoved),
    AllBlocksCleared(AllBlocksCleared),
}

// msgspec writes "type" first; reading it before the variant avoids serde's Content buffer.
impl<'de> Deserialize<'de> for KvCacheEvent {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(rename_all = "lowercase")]
        enum TypeKey {
            Type,
        }

        #[derive(Deserialize)]
        enum EventTag {
            BlockStored,
            BlockRemoved,
            AllBlocksCleared,
        }

        struct EventVisitor;

        impl<'de> Visitor<'de> for EventVisitor {
            type Value = KvCacheEvent;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a KV cache event map starting with \"type\"")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                if map.next_key::<TypeKey>()?.is_none() {
                    return Err(de::Error::missing_field("type"));
                }
                match map.next_value::<EventTag>()? {
                    EventTag::BlockStored => {
                        BlockStored::deserialize(MapAccessDeserializer::new(map))
                            .map(KvCacheEvent::BlockStored)
                    }
                    EventTag::BlockRemoved => {
                        BlockRemoved::deserialize(MapAccessDeserializer::new(map))
                            .map(KvCacheEvent::BlockRemoved)
                    }
                    EventTag::AllBlocksCleared => {
                        AllBlocksCleared::deserialize(MapAccessDeserializer::new(map))
                            .map(KvCacheEvent::AllBlocksCleared)
                    }
                }
            }
        }

        deserializer.deserialize_map(EventVisitor)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BlockStored {
    pub block_hashes: Vec<ExternalBlockHash>,
    pub parent_block_hash: Option<ExternalBlockHash>,
    pub token_ids: Vec<u32>,
    pub block_size: u32,
    /// Deprecated in favor of `lora_name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_id: Option<i64>,
    pub medium: Option<String>,
    pub lora_name: Option<String>,
    /// Extra keys used in block hash computation, one entry per block in
    /// block_hashes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_keys: Option<Vec<Option<Vec<ExtraKeyValue>>>>,
    /// Store events carry cache-spec metadata so consumers can classify and
    /// filter groups as they are learned. Remove events only need group_idx+hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_idx: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_spec_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_spec_sliding_window: Option<u32>,
    /// LOCAL or REMOTE relative to the publisher; None means unspecified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locality: Option<String>,
    /// Secondary offloading tier identifier, if generated by one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ownership: Option<String>,
    /// Session that triggered this store or reuse report.
    ///
    /// This identifies the request context that emitted the event, not exclusive
    /// ownership of the underlying block, which may be shared across sessions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Tokens beyond each block used in its hash, one list per block_hashes entry.
    /// None when lookahead hashing is disabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lookahead_token_ids: Option<Vec<Vec<u32>>>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BlockRemoved {
    pub block_hashes: Vec<ExternalBlockHash>,
    pub medium: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_idx: Option<u32>,
    /// LOCAL or REMOTE relative to the publisher; None means unspecified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locality: Option<String>,
    /// Secondary offloading tier identifier, if generated by one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ownership: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllBlocksCleared {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub medium: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locality: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ownership: Option<String>,
}

/// A published block hash (`ExternalBlockHash`), in the form it was published:
/// the low 64 bits of the digest under `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES`
/// (the default), the digest otherwise. A connector that forwards its own
/// hashes may publish signed integers.
#[serde_as]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ExternalBlockHash {
    Unsigned(u64),
    Signed(i64),
    Digest(#[serde_as(as = "serde_with::Bytes")] Vec<u8>),
}

/// One untagged input to a block's hash other than its tokens, as Python's
/// `to_event_extra_keys` publishes it: a LoRA name or cache salt (text), a
/// prompt embedding digest (data), or an `(mm_identifier, offset)` tuple.
// Decoded from the MessagePack value: `untagged` would read a digest that is
// valid UTF-8 as text.
#[serde_as]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged, try_from = "rmpv::Value")]
pub enum ExtraKeyValue {
    Text(String),
    Data(#[serde_as(as = "serde_with::Bytes")] Vec<u8>),
    Integer(i64),
    Tuple(Vec<ExtraKeyValue>),
}

impl TryFrom<rmpv::Value> for ExtraKeyValue {
    type Error = &'static str;

    fn try_from(value: rmpv::Value) -> std::result::Result<Self, Self::Error> {
        use rmpv::Value;

        match value {
            Value::String(text) => text.into_str().map(Self::Text),
            Value::Binary(data) => Some(Self::Data(data)),
            Value::Integer(integer) => integer.as_i64().map(Self::Integer),
            Value::Array(items) => {
                let items = items.into_iter().map(Self::try_from);
                Some(Self::Tuple(items.collect::<std::result::Result<_, _>>()?))
            }
            _ => None,
        }
        .ok_or("expected text, bytes, a 64-bit integer, or a sequence of them")
    }
}

#[cfg(test)]
mod tests {
    use super::ExternalBlockHash::{Digest, Signed, Unsigned};
    use super::ExtraKeyValue::{Data, Integer, Text, Tuple};
    use super::*;

    /// Encoded `KVEventBatch` from the Python engine, kept current by
    /// `tests/v1/core/test_kv_cache_utils.py`.
    const ENGINE_BATCH_VECTOR: &str = include_str!("../tests/kv_event_batch_vector.json");

    #[derive(Deserialize)]
    struct BatchVector {
        msgpack_hex: String,
    }

    #[test]
    fn decodes_a_batch_as_the_engine_encodes_it() {
        let vector: BatchVector = serde_json::from_str(ENGINE_BATCH_VECTOR).unwrap();
        let image = Tuple(vec![Text("img".to_string()), Integer(3)]);
        let keys = vec![Text("salt".to_string()), Data(b"digest".to_vec()), image];
        let stored = BlockStored {
            block_hashes: vec![Unsigned(u64::MAX), Signed(-7), Digest(vec![0xab, 0xcd])],
            token_ids: vec![1, 70000],
            block_size: 1,
            medium: Some("GPU".to_string()),
            extra_keys: Some(vec![Some(keys), None, None]),
            ..Default::default()
        };
        let removed = BlockRemoved {
            block_hashes: vec![Unsigned(7)],
            medium: Some("GPU".to_string()),
            ..Default::default()
        };
        let events = vec![
            KvCacheEvent::BlockStored(stored),
            KvCacheEvent::BlockRemoved(removed),
            KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                medium: Some("GPU".to_string()),
                ..Default::default()
            }),
            KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                medium: Some("CPU".to_string()),
                locality: Some("LOCAL".to_string()),
                ownership: Some("kvcr".to_string()),
            }),
            KvCacheEvent::AllBlocksCleared(AllBlocksCleared::default()),
        ];
        let batch = KvEventBatch::decode(&hex::decode(&vector.msgpack_hex).unwrap()).unwrap();
        assert_eq!(
            (batch.ts, batch.events, batch.data_parallel_rank),
            (1.5, events, Some(0))
        );
    }

    #[test]
    fn event_decoder_skips_extra_clear_fields_and_rejects_bad_tags() {
        let cleared = rmp_serde::to_vec_named(&serde_json::json!({
            "type": "AllBlocksCleared",
            "medium": "CPU",
            "future": 1,
        }))
        .unwrap();
        assert_eq!(
            rmp_serde::from_slice::<KvCacheEvent>(&cleared).unwrap(),
            KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                medium: Some("CPU".to_string()),
                ..Default::default()
            })
        );

        let unscoped = rmp_serde::to_vec_named(&serde_json::json!({
            "type": "AllBlocksCleared",
            "future": 1,
        }))
        .unwrap();
        assert_eq!(
            rmp_serde::from_slice::<KvCacheEvent>(&unscoped).unwrap(),
            KvCacheEvent::AllBlocksCleared(AllBlocksCleared::default())
        );

        for invalid in [
            serde_json::json!({}),
            serde_json::json!({"type": "UnknownEvent"}),
        ] {
            let payload = rmp_serde::to_vec_named(&invalid).unwrap();
            assert!(rmp_serde::from_slice::<KvCacheEvent>(&payload).is_err());
        }
    }
}
