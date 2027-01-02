// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

use serde::Deserialize;

use crate::prompt_block_hasher::PromptBlockHasher;
use crate::prompt_block_hasher::tests::{SHA256_CBOR_NONE_HASH, SHA256_NONE_HASH};
use crate::protocol::handshake::PrefixHashConfig;
use crate::protocol::lora::LoraRequest;
use crate::protocol::request::{BlockHash, EngineCoreRequest};

fn hasher(hash_algo: &str, none_hash: &str, block_size: u64, lookahead: u64) -> PromptBlockHasher {
    PromptBlockHasher::new(&PrefixHashConfig {
        hash_algo: hash_algo.to_string(),
        hash_block_size: block_size,
        none_hash: BlockHash(hex::decode(none_hash).unwrap()),
        num_lookahead_tokens: lookahead,
    })
    .unwrap()
}

fn request(prompt_token_ids: Vec<u32>) -> EngineCoreRequest {
    EngineCoreRequest {
        prompt_token_ids: Some(prompt_token_ids.into()),
        ..EngineCoreRequest::default()
    }
}

fn lora_request(lora_name: &str, lora_path: &str) -> LoraRequest {
    LoraRequest {
        lora_name: lora_name.to_string(),
        lora_int_id: 1,
        lora_path: lora_path.to_string(),
        base_model_name: None,
        load_inplace: false,
        is_3d_lora_weight: false,
        lora_version: None,
    }
}

/// Prompt block hashes from the Python engine, kept current by
/// `tests/v1/core/test_prompt_block_hash_vectors.py` in the repo root, which
/// fails if the engine's hashing changes.
const PYTHON_VECTORS: &str = include_str!("prompt_block_hash_vectors.json");

#[derive(Deserialize)]
struct Vectors {
    none_hashes: HashMap<String, String>,
    cases: Vec<VectorCase>,
}

#[derive(Deserialize)]
struct VectorCase {
    name: String,
    hash_algo: String,
    block_size: u64,
    num_lookahead_tokens: u64,
    lora: Option<VectorLora>,
    cache_salt: Option<String>,
    prompt_token_ids: Vec<u32>,
    block_hashes: Vec<String>,
}

#[derive(Deserialize)]
struct VectorLora {
    name: String,
    path: String,
    version: Option<String>,
}

/// Plain, LoRA, cache-salt and lookahead requests at several block sizes,
/// against `Request.block_hashes` from the real `get_request_block_hasher`
/// with every `--prefix-caching-hash-algo`.
#[test]
fn prompt_block_hashes_match_python_engine() {
    let vectors: Vectors = serde_json::from_str(PYTHON_VECTORS).unwrap();
    // The vectors chain from the engine's default-seed `NONE_HASH`.
    assert_eq!(vectors.none_hashes["sha256"], SHA256_NONE_HASH);
    assert_eq!(vectors.none_hashes["sha256_cbor"], SHA256_CBOR_NONE_HASH);
    assert!(!vectors.cases.is_empty());
    for case in vectors.cases {
        let request = EngineCoreRequest {
            lora_request: case.lora.map(|lora| LoraRequest {
                lora_version: lora.version,
                ..lora_request(&lora.name, &lora.path)
            }),
            cache_salt: case.cache_salt,
            ..request(case.prompt_token_ids)
        };
        let hashes = hasher(
            &case.hash_algo,
            &vectors.none_hashes[&case.hash_algo],
            case.block_size,
            case.num_lookahead_tokens,
        )
        .hash(request.to_hash_request().unwrap())
        .unwrap_or_else(|| panic!("{} {}: not hashed", case.hash_algo, case.name));
        let hashes: Vec<_> = hashes.iter().map(|hash| hex::encode(&hash.0)).collect();
        assert_eq!(
            hashes, case.block_hashes,
            "{} {}",
            case.hash_algo, case.name
        );
    }
}

#[test]
fn empty_mm_features_do_not_prevent_hashing() {
    let mut req = request(vec![1, 2, 3, 4]);
    req.mm_features = Some(vec![]);
    assert!(
        hasher("sha256", SHA256_NONE_HASH, 2, 0)
            .hash(req.to_hash_request().unwrap())
            .is_some()
    );
}

#[test]
fn mixed_prompt_is_left_to_the_engine() {
    let mixed = EngineCoreRequest {
        prompt_is_token_ids: Some(vec![true; 4]),
        ..request(vec![1, 2, 3, 4])
    };
    assert_eq!(
        hasher("sha256", SHA256_NONE_HASH, 2, 0).hash(mixed.to_hash_request().unwrap()),
        None
    );
}
