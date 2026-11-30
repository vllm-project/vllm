// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use super::SampleRequest;
use super::progress::RowDownloadReporter;
use crate::cli::SpeedBenchConfig;
use crate::error::{BenchError, Result};
use crate::tokenizer::TokenizerKind;

/// Marker text for masked entries that need external fetch.
const MASKED_PREFIX: &str = "FULL BENCHMARK DATA SHOULD BE FETCHED";

/// Cache directory for downloaded SPEED-Bench datasets.
fn cache_dir() -> std::path::PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("/tmp"))
        .join("vllm-bench")
        .join("datasets")
}

/// Download SPEED-Bench dataset from HuggingFace datasets-server API.
/// Results are cached as JSON locally for subsequent runs.
pub async fn download_speed_bench(config: SpeedBenchConfig) -> Result<String> {
    let config_name = config.as_str();

    let dir = cache_dir();
    std::fs::create_dir_all(&dir)?;
    let cache_path = dir.join(format!("speed-bench-{config_name}.json"));

    // Return cached file if it exists
    if cache_path.exists() {
        let path_str = cache_path.to_string_lossy().to_string();
        tracing::info!(config = config_name, path = %path_str, "using cached SPEED-Bench dataset");
        return Ok(path_str);
    }

    tracing::info!(config = config_name, "downloading SPEED-Bench dataset");

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|e| BenchError::Config(format!("Failed to build HTTP client: {e}")))?;

    let mut all_rows: Vec<serde_json::Value> = Vec::new();
    let mut offset = 0usize;
    let page_size = 100usize;
    let mut progress = RowDownloadReporter::new();

    loop {
        let url = format!(
            "https://datasets-server.huggingface.co/rows\
             ?dataset=nvidia/SPEED-Bench\
             &config={config_name}\
             &split=test\
             &offset={offset}\
             &length={page_size}"
        );

        // Retry on transient errors (502, 503, timeouts)
        let max_retries = 3;
        let mut data: Option<serde_json::Value> = None;
        for attempt in 0..=max_retries {
            let resp = match client.get(&url).send().await {
                Ok(r) => r,
                Err(e) => {
                    if attempt < max_retries {
                        tokio::time::sleep(std::time::Duration::from_secs(
                            2 * (attempt as u64 + 1),
                        ))
                        .await;
                        continue;
                    }
                    return Err(BenchError::Config(format!(
                        "SPEED-Bench download failed after {max_retries} retries: {e}"
                    )));
                }
            };

            if resp.status().is_server_error() && attempt < max_retries {
                tokio::time::sleep(std::time::Duration::from_secs(2 * (attempt as u64 + 1))).await;
                continue;
            }

            if !resp.status().is_success() {
                return Err(BenchError::Config(format!(
                    "SPEED-Bench API returned HTTP {}",
                    resp.status()
                )));
            }

            data = Some(resp.json().await.map_err(|e| {
                BenchError::Config(format!("Failed to parse SPEED-Bench API response: {e}"))
            })?);
            break;
        }

        let data = data.unwrap();

        let rows = data["rows"]
            .as_array()
            .ok_or_else(|| BenchError::Config("No 'rows' in API response".into()))?;

        if rows.is_empty() {
            break;
        }

        for row in rows {
            if let Some(row_data) = row.get("row") {
                all_rows.push(row_data.clone());
            }
        }

        let fetched = rows.len();
        offset += fetched;

        let total = data["num_rows_total"].as_u64().unwrap_or(0);
        progress.update(offset, total);

        if fetched < page_size {
            break;
        }
    }
    progress.finish();

    if all_rows.is_empty() {
        return Err(BenchError::Config(
            "SPEED-Bench download returned no rows".into(),
        ));
    }

    // Save to cache
    let json_str = serde_json::to_string(&all_rows)?;
    std::fs::write(&cache_path, &json_str)?;

    let path_str = cache_path.to_string_lossy().to_string();
    tracing::info!(
        config = config_name,
        rows = all_rows.len(),
        path = %path_str,
        "saved SPEED-Bench dataset"
    );
    Ok(path_str)
}

/// Load SPEED-Bench dataset and convert to SampleRequests.
///
/// Filters out masked entries and optionally filters by category.
/// Requires an output length override since SPEED-Bench has no reference outputs.
/// With `use_token_ids`, each request also carries the prompt's token IDs encoded
/// with special tokens (e.g. BOS) and truncated to `max_input_len`, so the
/// completions backend sends exactly the `prompt_len` tokens the server would
/// have produced from the text.
pub fn load_speed_bench_dataset(
    tokenizer: &TokenizerKind,
    dataset_path: &str,
    num_requests: usize,
    output_len: usize,
    seed: u64,
    request_id_prefix: &str,
    category_filter: Option<&str>,
    no_oversample: bool,
    disable_shuffle: bool,
    max_input_len: Option<usize>,
    use_token_ids: bool,
) -> Result<Vec<SampleRequest>> {
    let content = std::fs::read_to_string(dataset_path).map_err(|e| {
        BenchError::Config(format!(
            "Failed to read SPEED-Bench file '{dataset_path}': {e}"
        ))
    })?;

    let entries: Vec<serde_json::Value> = serde_json::from_str(&content)
        .map_err(|e| BenchError::Config(format!("Invalid JSON in SPEED-Bench file: {e}")))?;

    // Filter entries
    let mut filtered: Vec<&serde_json::Value> = entries
        .iter()
        .filter(|entry| {
            // Must have turns array with at least one non-empty entry
            let turns = match entry.get("turns").and_then(|t| t.as_array()) {
                Some(t) if !t.is_empty() => t,
                _ => return false,
            };

            // Skip masked entries
            let first_turn = turns[0].as_str().unwrap_or("");
            if first_turn.starts_with(MASKED_PREFIX) || first_turn.is_empty() {
                return false;
            }

            // Single-turn only: skip multi-turn entries
            let is_multiturn = entry.get("multiturn").and_then(|m| m.as_bool()).unwrap_or(false);
            if is_multiturn {
                return false;
            }

            // Category filter
            if let Some(cat) = category_filter {
                let entry_cat = entry.get("category").and_then(|c| c.as_str()).unwrap_or("");
                if entry_cat != cat {
                    return false;
                }
            }

            true
        })
        .collect();

    if filtered.is_empty() {
        let cat_msg = category_filter.map(|c| format!(" with category '{c}'")).unwrap_or_default();
        return Err(BenchError::Config(format!(
            "No valid single-turn entries in SPEED-Bench{cat_msg}. \
             Try a different --speed-bench-config or remove --speed-bench-category filter."
        )));
    }

    // Shuffle
    let mut rng = StdRng::seed_from_u64(seed);
    if !disable_shuffle {
        filtered.shuffle(&mut rng);
    }

    // Build SampleRequests
    let mut samples = Vec::new();
    let mut idx = 0;

    for entry in &filtered {
        if samples.len() >= num_requests {
            break;
        }

        let turns = entry["turns"].as_array().unwrap();
        let prompt = turns[0].as_str().unwrap_or("");

        // Tokenize to get prompt length
        let prompt_ids = tokenizer.encode(prompt, false)?;
        let prompt_len = prompt_ids.len();

        if prompt_len < 4 {
            continue;
        }

        // Truncate if max_input_len is set
        let (final_prompt, final_len) = match max_input_len {
            Some(max_len) if prompt_len > max_len => {
                let truncated_text = tokenizer.decode(&prompt_ids[..max_len], true)?;
                (Arc::from(truncated_text.as_str()), max_len)
            }
            _ => (Arc::from(prompt), prompt_len),
        };

        // Encode with special tokens, as vLLM's completions endpoint does for a
        // text prompt, so the flag changes only the transport, not the model input.
        let prompt_token_ids = if use_token_ids {
            let mut ids = tokenizer.encode(prompt, true)?;
            if let Some(max_len) = max_input_len {
                ids.truncate(max_len);
            }
            Some(Arc::<[u32]>::from(ids))
        } else {
            None
        };

        samples.push(SampleRequest {
            prompt: final_prompt,
            prompt_len: prompt_token_ids.as_ref().map_or(final_len, |ids| ids.len()),
            expected_output_len: output_len,
            request_id: Some(format!("{request_id_prefix}{idx}")),
            prompt_token_ids,
            ..Default::default()
        });
        idx += 1;
    }

    // Oversample if needed
    if samples.len() < num_requests {
        if no_oversample {
            tracing::info!(
                dataset = "speed-bench",
                samples = samples.len(),
                requested = num_requests,
                "skipping dataset oversampling"
            );
        } else if !samples.is_empty() {
            let original_len = samples.len();
            let needed = num_requests - original_len;
            for i in 0..needed {
                let mut req = samples[rng.random_range(0..original_len)].clone();
                req.request_id = Some(format!("{request_id_prefix}{}", original_len + i));
                samples.push(req);
            }
            tracing::info!(
                dataset = "speed-bench",
                original_samples = original_len,
                samples = samples.len(),
                "oversampled dataset"
            );
        }
    }

    if samples.is_empty() {
        return Err(BenchError::Config(
            "No valid samples after filtering SPEED-Bench dataset.".into(),
        ));
    }

    let mut cat_counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for entry in &filtered[..filtered.len().min(samples.len())] {
        let cat = entry.get("category").and_then(|c| c.as_str()).unwrap_or("unknown");
        *cat_counts.entry(cat).or_insert(0) += 1;
    }
    let mut cats: Vec<_> = cat_counts.into_iter().collect();
    cats.sort_by_key(|b| std::cmp::Reverse(b.1));
    let cat_str: Vec<String> = cats.iter().map(|(k, v)| format!("{k}:{v}")).collect();
    tracing::info!(categories = %cat_str.join(", "), "computed SPEED-Bench category distribution");

    Ok(samples)
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::super::test_support::{test_tokenizer, write_temp_jsonl};
    use super::*;

    const PROMPTS: [&str; 3] = [
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "Explain the difference between a process and a thread in operating systems.",
        "List five prime numbers greater than one hundred and explain how you checked them.",
    ];
    const BOS_ID: u32 = 0;

    /// Word-level HF tokenizer whose post-processor prepends BOS, like Llama's.
    fn bos_tokenizer() -> TokenizerKind {
        let mut vocab = serde_json::Map::new();
        for tok in ["<s>", "<unk>", "."]
            .into_iter()
            .chain(PROMPTS.iter().flat_map(|p| p.trim_end_matches('.').split(' ')))
        {
            let next_id = vocab.len();
            vocab.entry(tok).or_insert(next_id.into());
        }
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{
                "id": BOS_ID, "content": "<s>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }],
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 1}}
                ],
                "special_tokens": {"<s>": {"id": "<s>", "ids": [BOS_ID], "tokens": ["<s>"]}}
            },
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
        });
        let tok = tokenizers::Tokenizer::from_str(&json.to_string()).unwrap();
        TokenizerKind::Local(Box::new(tok))
    }

    fn fixture(name: &str) -> String {
        let rows: Vec<serde_json::Value> = PROMPTS
            .iter()
            .map(|p| serde_json::json!({"turns": [p], "category": "writing", "multiturn": false}))
            .collect();
        write_temp_jsonl(name, &serde_json::to_string(&rows).unwrap())
    }

    fn load(
        tokenizer: &TokenizerKind,
        path: &str,
        max_input_len: Option<usize>,
        use_token_ids: bool,
    ) -> Vec<SampleRequest> {
        load_speed_bench_dataset(
            tokenizer,
            path,
            PROMPTS.len(),
            64,
            0,
            "sb-",
            None,
            true, // no_oversample
            true, // disable_shuffle
            max_input_len,
            use_token_ids,
        )
        .unwrap()
    }

    /// Token IDs must be what the server's completions endpoint would produce from
    /// the text (add_special_tokens=True), so the flag changes only the transport.
    #[test]
    fn test_token_ids_match_server_encoding_with_special_tokens() {
        let path = fixture("speed-bench-token-ids");
        let tokenizer = bos_tokenizer();
        let reqs = load(&tokenizer, &path, None, true);
        assert_eq!(reqs.len(), PROMPTS.len());
        for (req, prompt) in reqs.iter().zip(PROMPTS) {
            let ids = req.prompt_token_ids.as_ref().expect("token IDs should be set");
            let expected = tokenizer.encode(prompt, true).unwrap();
            assert_eq!(ids.as_ref(), expected.as_slice());
            assert_eq!(ids[0], BOS_ID);
            assert!(
                !ids[1..].contains(&1),
                "fixture vocab should cover every word"
            );
            assert_eq!(req.prompt_len, ids.len());
            assert_eq!(
                req.prompt_len,
                tokenizer.encode(prompt, false).unwrap().len() + 1
            );
            // The text prompt stays populated for backends that only send text.
            assert_eq!(req.prompt.as_ref(), prompt);
        }
    }

    /// Tokenizers without BOS (tiktoken) get the plain encoding.
    #[test]
    fn test_token_ids_without_bos_tokenizer() {
        let path = fixture("speed-bench-token-ids-tiktoken");
        let tokenizer = test_tokenizer();
        for (req, prompt) in load(&tokenizer, &path, None, true).iter().zip(PROMPTS) {
            let ids = req.prompt_token_ids.as_ref().expect("token IDs should be set");
            assert_eq!(
                ids.as_ref(),
                tokenizer.encode(prompt, false).unwrap().as_slice()
            );
            assert_eq!(req.prompt_len, ids.len());
        }
    }

    #[test]
    fn test_text_mode_unchanged() {
        let path = fixture("speed-bench-no-token-ids");
        let tokenizer = bos_tokenizer();
        let with_ids = load(&tokenizer, &path, None, true);
        let text_only = load(&tokenizer, &path, None, false);
        assert_eq!(with_ids.len(), text_only.len());
        for ((a, b), prompt) in with_ids.iter().zip(&text_only).zip(PROMPTS) {
            assert!(b.prompt_token_ids.is_none());
            assert_eq!(a.prompt, b.prompt);
            assert_eq!(b.prompt_len, tokenizer.encode(prompt, false).unwrap().len());
        }
    }

    #[test]
    fn test_token_ids_truncated_to_max_input_len() {
        let path = fixture("speed-bench-token-ids-truncated");
        let tokenizer = bos_tokenizer();
        for (req, prompt) in load(&tokenizer, &path, Some(8), true).iter().zip(PROMPTS) {
            let ids = req.prompt_token_ids.as_ref().expect("token IDs should be set");
            assert_eq!(req.prompt_len, 8);
            assert_eq!(ids.as_ref(), &tokenizer.encode(prompt, true).unwrap()[..8]);
        }
    }
}
