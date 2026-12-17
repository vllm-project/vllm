// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

use serde::Deserialize;

use crate::prompt_block_hasher::{BlockHash, PrefixHashConfig, PromptBlockHasher};
use crate::protocol::lora::LoraRequest;
use crate::protocol::request::EngineCoreRequest;

const SHA256_NONE_HASH: &str = "066b1e8987e027138e98701c46128929378935f9b6cd1549105ae6b4f0d71198";
const SHA256_CBOR_NONE_HASH: &str =
    "9bd96a485ad84efdafb72ee48a1d7a69bcead0f8f0433173941b276b9581eef0";

fn lora_request(lora_name: &str, lora_path: &str) -> LoraRequest {
    LoraRequest {
        lora_name: lora_name.to_string(),
        lora_int_id: 1,
        lora_path: lora_path.to_string(),
        base_model_name: None,
        load_inplace: false,
        is_3d_lora_weight: false,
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
}

/// Plain, LoRA, cache-salt and lookahead requests at several block sizes,
/// against `Request.block_hashes` from the real `get_request_block_hasher`
/// with `sha256` and `sha256_cbor`.
#[test]
fn prompt_block_hashes_match_python_engine() {
    let vectors: Vectors = serde_json::from_str(PYTHON_VECTORS).unwrap();
    // The vectors chain from the engine's default-seed `NONE_HASH`.
    assert_eq!(vectors.none_hashes["sha256"], SHA256_NONE_HASH);
    assert_eq!(vectors.none_hashes["sha256_cbor"], SHA256_CBOR_NONE_HASH);
    assert!(!vectors.cases.is_empty());
    for case in vectors.cases {
        let lora = case.lora.map(|lora| lora_request(&lora.name, &lora.path));
        let hasher = PromptBlockHasher::new(&PrefixHashConfig {
            none_hash: BlockHash(hex::decode(&vectors.none_hashes[&case.hash_algo]).unwrap()),
            hash_algo: case.hash_algo.clone(),
            hash_block_size: case.block_size,
            num_lookahead_tokens: case.num_lookahead_tokens,
        })
        .unwrap();
        let request = EngineCoreRequest {
            prompt_token_ids: Some(case.prompt_token_ids.into()),
            cache_salt: case.cache_salt,
            lora_request: lora,
            ..EngineCoreRequest::default()
        };
        let hashes = hasher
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
fn mixed_prompt_is_left_to_the_engine() {
    let mixed = EngineCoreRequest {
        prompt_is_token_ids: Some(vec![true; 4]),
        prompt_token_ids: Some(vec![1, 2, 3, 4].into()),
        ..EngineCoreRequest::default()
    };
    assert!(mixed.to_hash_request().is_none());
}
