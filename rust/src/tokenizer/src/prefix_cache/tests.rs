// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::{CutRules, PrefixCache};
use crate::HuggingFaceTokenizer;

/// Deterministic xorshift generator for test texts.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}

const WORDS: &[&str] = &[
    "le",
    "dragon",
    "s'envole",
    "au-dessus",
    "du",
    "château",
    "Riveton",
    "rêve",
    "d'un",
    "bateau",
    "était",
    "une",
    "fois",
    "où",
    "ça",
    "Noël",
    "élève",
    "forêt",
    "garçon",
    "cœur",
    "!",
    "?",
    ",",
    ".",
    "…",
    "«",
    "»",
    "42",
    "3,14",
    "😀",
    "🐉",
    "naïve",
    "Zorp",
    "player:",
    "agent:",
    "<character name=\"Riveton\"/>",
    "<listen/>",
    "<transition to=\"port\"/>",
    "</b>",
    "<b>",
    "a>",
    "->",
    "|>",
    "<|",
    "<|\"|>",
    "<channel|>",
    "<turn|>",
    "<|turn>",
    "<|channel>",
    "<bos>",
    "<eos>",
];

const SEPARATORS: &[&str] = &[
    " ", " ", " ", " ", "\n", "\n\n", "\n\n\n", " \n", "\n ", "  ", "\t", "\r\n", "", " - ",
];

/// French-like text with markup, added tokens and every newline and space
/// arrangement around them.
fn random_text(rng: &mut Rng, words: usize) -> String {
    let mut text = String::new();
    for _ in 0..words {
        text.push_str(rng.pick(WORDS));
        text.push_str(rng.pick(SEPARATORS));
    }
    text
}

/// A Gemma 4 chat prompt written out like its chat template does with
/// thinking off.
fn gemma_chat(system: &str, turns: &[(String, String)], user: &str) -> String {
    let mut prompt = format!("<bos><|turn>system\n{system}<turn|>\n");
    for (user, model) in turns {
        prompt.push_str(&format!(
            "<|turn>user\n{user}<turn|>\n<|turn>model\n{model}<turn|>\n"
        ));
    }
    prompt.push_str(&format!(
        "<|turn>user\n{user}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    ));
    prompt
}

/// The safety classifier's prompts: one per question, sharing everything up
/// to the question's name.
fn safety_prompts(system: &str, conversation: &str) -> Vec<String> {
    (0..12)
        .map(|question| {
            let lead = if question % 3 == 0 { " " } else { "" };
            format!(
                "<bos><|turn>system\n{system} <turn|>\n<|turn>user\n{conversation}<turn|>\n\
                 <|turn>model\n<|channel>thought\n<channel|>question_{question}:{lead}"
            )
        })
        .collect()
}

/// A tokenizer shaped like Gemma's: spaces replaced by `▁`, a `Split` on the
/// replaced space, byte-fallback BPE whose merges keep newlines apart, and
/// special added tokens.
fn gemma_like_tokenizer_json() -> Value {
    let mut vocab = serde_json::Map::new();
    let mut add = |token: String| {
        let id = vocab.len();
        vocab.entry(token).or_insert(json!(id));
    };
    for byte in 0..=255u8 {
        add(format!("<0x{byte:02X}>"));
    }
    for c in "abcdefghijklmnopqrstuvwxyz▁\n\t\r<>|/\"=-.,!?:'".chars() {
        add(c.to_string());
    }
    let merges = [
        ("\n", "\n"),
        ("\n\n", "\n"),
        ("▁", "▁"),
        ("e", "r"),
        ("▁", "l"),
        ("▁l", "e"),
        ("a", "n"),
        ("o", "n"),
        ("<", "|"),
        ("|", ">"),
        ("/", ">"),
        ("▁", "<"),
        ("t", "u"),
        ("tu", "r"),
        ("tur", "n"),
        ("r", "e"),
        ("re", "ve"),
        ("v", "e"),
    ];
    for (left, right) in merges {
        add(format!("{left}{right}"));
    }
    let added_tokens: Vec<_> = [
        "<bos>",
        "<eos>",
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|\"|>",
    ]
    .iter()
    .enumerate()
    .map(|(index, content)| {
        json!({
            "id": 1000 + index,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true,
        })
    })
    .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": false
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {}
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"}
            ]
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": true,
            "byte_fallback": true,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merges.iter().map(|(left, right)| json!([left, right])).collect::<Vec<_>>(),
        }
    })
}

fn write_tokenizer_json(dir: &Path, json: &Value) -> PathBuf {
    let path = dir.join("tokenizer.json");
    std::fs::write(
        &path,
        serde_json::to_vec(json).expect("serialize tokenizer"),
    )
    .expect("write tokenizer");
    path
}

/// A local Gemma 4 `tokenizer.json`, named by `GEMMA4_TOKENIZER_JSON`.
fn gemma_tokenizer_json() -> Option<PathBuf> {
    let path = std::env::var_os("GEMMA4_TOKENIZER_JSON").map(PathBuf::from);
    if path.is_none() {
        eprintln!("skipped: set GEMMA4_TOKENIZER_JSON to a Gemma 4 tokenizer.json");
    }
    path
}

fn rules(json: &Value) -> CutRules {
    CutRules::from_tokenizer_json(json).expect("cut rules")
}

/// Every cut of every text splits its tokens exactly.
fn assert_cuts_exact(tokenizer: &HuggingFaceTokenizer, rules: &CutRules, texts: &[String]) {
    for text in texts {
        let expected = tokenizer.encode_uncached(text, false).unwrap();
        let bytes = text.as_bytes();
        for end in rules.cuts_rev(bytes) {
            let mut token_ids = tokenizer.encode_uncached(&text[..end], false).unwrap();
            token_ids.extend(tokenizer.encode_uncached(&text[end..], false).unwrap());
            assert_eq!(token_ids, expected, "cut at {end} of {text:?}");
        }
    }
}

/// Grow chats turn by turn, prefilling and replying to each, and tokenize
/// every prompt with and without the cache.
fn assert_chat_growth_exact(tokenizer: &HuggingFaceTokenizer, cache: &PrefixCache, rng: &mut Rng) {
    let encode = |text: &str| tokenizer.encode_uncached(text, false);
    for _ in 0..4 {
        let system = random_text(rng, 400);
        let mut turns = Vec::new();
        for _ in 0..12 {
            let user = random_text(rng, 30);
            let prompt = gemma_chat(&system, &turns, &user);
            let expected = encode(&prompt).unwrap();
            // The prefill, then the reply to the same prompt.
            assert_eq!(cache.encode(&prompt, encode).unwrap(), expected);
            assert_eq!(cache.encode(&prompt, encode).unwrap(), expected);
            turns.push((user, random_text(rng, 40)));
        }
    }
}

#[test]
fn gemma_like_tokenizer_allows_added_token_and_newline_cuts() {
    let rules = rules(&gemma_like_tokenizer_json());
    assert!(rules.newline_cuts);
    let text = b"a\nb\n\nc<turn|>d\n";
    let cuts: Vec<_> = rules.cuts_rev(text).collect();
    // At the end, after `<turn|>`, after `\n\n`, and after `\n` before `b`.
    assert_eq!(cuts, [text.len(), 13, 5, 2]);
}

#[test]
fn unprovable_cuts_are_refused() {
    let base = gemma_like_tokenizer_json();

    let mut mixed_merge = base.clone();
    mixed_merge["model"]["merges"].as_array_mut().unwrap().push(json!(["\n", "a"]));
    assert!(!rules(&mixed_merge).newline_cuts);

    let mut nfc = base.clone();
    nfc["normalizer"] = json!({"type": "NFC"});
    assert!(!rules(&nfc).newline_cuts);

    let mut deleting = base.clone();
    deleting["normalizer"] = json!({"type": "Replace", "pattern": {"String": " "}, "content": ""});
    assert!(!rules(&deleting).newline_cuts);

    let mut splitting = base.clone();
    splitting["pre_tokenizer"]["pattern"] = json!({"String": "e"});
    assert!(!rules(&splitting).newline_cuts);

    let mut ignore_merges = base.clone();
    ignore_merges["model"]["ignore_merges"] = json!(true);
    assert!(!rules(&ignore_merges).newline_cuts);

    let mut lstrip = base.clone();
    lstrip["added_tokens"][0]["lstrip"] = json!(true);
    assert!(CutRules::from_tokenizer_json(&lstrip).is_none());

    let mut normalized = base.clone();
    normalized["added_tokens"][0].as_object_mut().unwrap().remove("normalized");
    assert!(CutRules::from_tokenizer_json(&normalized).is_none());

    // `<|turn>` ends with `n>`, which would start this token.
    let mut overlapping = base.clone();
    overlapping["added_tokens"].as_array_mut().unwrap().push(
        json!({"id": 2000, "content": "n>x", "lstrip": false, "rstrip": false,
                     "single_word": false, "normalized": false, "special": true}),
    );
    assert!(CutRules::from_tokenizer_json(&overlapping).is_none());

    let mut nested = base;
    nested["added_tokens"].as_array_mut().unwrap().push(
        json!({"id": 2000, "content": "<turn|>!", "lstrip": false, "rstrip": false,
                     "single_word": false, "normalized": false, "special": true}),
    );
    assert!(CutRules::from_tokenizer_json(&nested).is_none());
}

#[test]
fn gemma_like_cuts_and_cache_are_exact() {
    let dir = tempfile::tempdir().unwrap();
    let json = gemma_like_tokenizer_json();
    let path = write_tokenizer_json(dir.path(), &json);
    let rules = rules(&json);
    let mut rng = Rng(0x5eed);
    for tokenizer in [
        HuggingFaceTokenizer::new_fastokens(&path).unwrap(),
        HuggingFaceTokenizer::new_hf(&path).unwrap(),
    ] {
        let texts: Vec<_> = (0..200).map(|_| random_text(&mut rng, 40)).collect();
        assert_cuts_exact(&tokenizer, &rules, &texts);
        let cache = PrefixCache::with_limits(rules.clone(), 0, 1 << 20);
        assert_chat_growth_exact(&tokenizer, &cache, &mut rng);
    }
}

#[test]
fn cache_reuses_the_last_prompt_and_evicts_the_oldest() {
    let dir = tempfile::tempdir().unwrap();
    let json = gemma_like_tokenizer_json();
    let tokenizer =
        HuggingFaceTokenizer::new_fastokens(&write_tokenizer_json(dir.path(), &json)).unwrap();
    let encode = |text: &str| tokenizer.encode_uncached(text, false);
    let mut rng = Rng(7);
    let system = random_text(&mut rng, 200);
    let first = gemma_chat(&system, &[], "bonjour");
    let second = gemma_chat(&system, &[("bonjour".into(), "salut".into())], "encore");

    let cache = PrefixCache::with_limits(rules(&json), 0, 1 << 20);
    cache.encode(&first, encode).unwrap();
    // The reply turn replaces the generation prompt: `second` extends `first`
    // up to `<|turn>model\n`.
    let shared = first.rfind("<|turn>model\n").unwrap() + "<|turn>model\n".len();
    let hit = cache.lookup(second.as_bytes()).expect("cached prefix");
    assert_eq!(hit.len, shared);
    assert_eq!(
        &hit.token_ids[..hit.token_count],
        encode(&first[..shared]).unwrap()
    );

    // A cache that fits both records but one byte keeps the newest only.
    cache.encode(&second, encode).unwrap();
    let capacity = cache.state.lock().size - 1;
    let small = PrefixCache::with_limits(rules(&json), 0, capacity);
    small.encode(&first, encode).unwrap();
    small.encode(&second, encode).unwrap();
    let state = small.state.lock();
    assert_eq!(state.records.len(), 1);
    assert!(state.records.values().all(|record| *record.text == second));
}

#[test]
fn batch_tokenizes_the_shared_prefix_once_and_exactly() {
    let dir = tempfile::tempdir().unwrap();
    let json = gemma_like_tokenizer_json();
    let tokenizer =
        HuggingFaceTokenizer::new_fastokens(&write_tokenizer_json(dir.path(), &json)).unwrap();
    let encode = |text: &str| tokenizer.encode_uncached(text, false);
    let mut rng = Rng(11);
    let prompts = safety_prompts(&random_text(&mut rng, 300), &random_text(&mut rng, 300));
    let texts: Vec<_> = prompts.iter().map(String::as_str).collect();
    let cache = PrefixCache::with_limits(rules(&json), 0, 1 << 20);
    let expected: Vec<_> = texts.iter().map(|text| encode(text).unwrap()).collect();
    assert_eq!(cache.encode_batch(&texts, encode).unwrap(), expected);
    // The shared prefix, through `<channel|>`, is cached once.
    let state = cache.state.lock();
    assert_eq!(state.records.len(), 1);
    let record = state.records.values().next().unwrap();
    assert!(record.text.ends_with("<channel|>"));
}

#[test]
fn gemma4_cuts_and_cache_match_uncached_token_ids() {
    let Some(path) = gemma_tokenizer_json() else {
        return;
    };
    let json: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let rules = rules(&json);
    assert!(rules.newline_cuts, "Gemma 4 allows newline cuts");
    let tokenizer = HuggingFaceTokenizer::new_fastokens(&path).unwrap();
    let hf = HuggingFaceTokenizer::new_hf(&path).unwrap();
    let mut rng = Rng(0x6e6d4);

    let texts: Vec<_> = (0..300).map(|_| random_text(&mut rng, 60)).collect();
    assert_cuts_exact(&tokenizer, &rules, &texts);
    assert_cuts_exact(&hf, &rules, &texts[..50]);

    // Multi-turn chats through the tokenizer's own cached `encode`.
    let encode = |text: &str| tokenizer.encode_uncached(text, false);
    let cache = PrefixCache::with_limits(rules.clone(), 0, 64 << 20);
    assert_chat_growth_exact(&tokenizer, &cache, &mut rng);

    // Safety batches after their background prepare request.
    for _ in 0..8 {
        let prompts = safety_prompts(&random_text(&mut rng, 600), &random_text(&mut rng, 900));
        let prepare = &prompts[0][..prompts[0].rfind("\nplayer: ").unwrap_or(0) + 1];
        let expected_prepare = hf.encode_uncached(prepare, true).unwrap();
        assert_eq!(cache.encode(prepare, encode).unwrap(), expected_prepare);
        let texts: Vec<_> = prompts.iter().map(String::as_str).collect();
        let expected: Vec<_> =
            texts.iter().map(|text| hf.encode_uncached(text, true).unwrap()).collect();
        assert_eq!(cache.encode_batch(&texts, encode).unwrap(), expected);
    }
}

#[test]
fn gemma4_tokenizer_serves_add_special_tokens_from_the_cache() {
    use crate::Tokenizer as _;
    let Some(path) = gemma_tokenizer_json() else {
        return;
    };
    let tokenizer = HuggingFaceTokenizer::new(&path).unwrap();
    assert!(tokenizer.prefix_cache(true).is_some());
    let mut rng = Rng(3);
    let system = random_text(&mut rng, 3000);
    let prompt = gemma_chat(&system, &[], "bonjour");
    for add_special_tokens in [false, true] {
        assert_eq!(
            tokenizer.encode(&prompt, add_special_tokens).unwrap(),
            tokenizer.encode_uncached(&prompt, add_special_tokens).unwrap()
        );
    }
}
