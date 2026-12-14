// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead as _, BufReader, Write as _};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use expect_test::expect;
use serde_json::json;
use tempfile::tempdir;
use thiserror_ext::AsReport as _;
use vllm_tokenizer::{TiktokenOptions, TiktokenTokenizer, Tokenizer};

use super::{HfToken, ModelFileSources, ModelSource, ResolvedModelFiles, TokenizerSource};
use crate::backend::hf::load_model_config;

fn source(id: impl AsRef<std::ffi::OsStr>, revision: Option<&str>) -> ModelSource {
    ModelSource {
        id: id.as_ref().to_str().unwrap().to_string(),
        revision: revision.map(str::to_string),
    }
}

#[tokio::test]
async fn overrides_keep_configs_alive_across_clones_and_isolate_instances() {
    let source = tempdir().unwrap();
    let original = r#"{"vocab_size":10}"#;
    fs::write(source.path().join("config.json"), original).unwrap();
    fs::write(source.path().join("tokenizer.json"), "{}").unwrap();
    let mut first = ResolvedModelFiles::new(source.path().to_str().unwrap(), None).await.unwrap();
    let patch = serde_json::from_value(serde_json::json!({"vocab_size":20})).unwrap();
    first.apply_overrides(&patch).unwrap();
    let first_path = first.config_path.clone().unwrap();

    let mut second = first.clone();
    second.apply_overrides(&patch).unwrap();
    let second_path = second.config_path.clone().unwrap();
    assert_ne!(first_path, second_path);

    let retained = first.clone();
    drop(first);
    assert!(first_path.exists());
    drop(second);
    assert!(!second_path.exists());
    assert!(first_path.exists());
    drop(retained);
    assert!(!first_path.exists());
    assert_eq!(
        fs::read_to_string(source.path().join("config.json")).unwrap(),
        original
    );
}

#[tokio::test]
async fn resolved_model_files_prefers_absolute_local_model_dir() {
    let dir = tempdir().expect("create temp dir");
    fs::write(dir.path().join("tokenizer.json"), "{}").expect("write tokenizer");
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"tokenizer_class":"TokenizersBackend"}"#,
    )
    .expect("write tokenizer config");
    fs::write(dir.path().join("config.json"), "{}").expect("write config");

    let files = ResolvedModelFiles::new(dir.path().to_str().expect("utf8 path"), None)
        .await
        .expect("resolve local model files");

    match files.tokenizer.expect("tokenizer resolved") {
        TokenizerSource::HuggingFace(path) => {
            assert_eq!(path, dir.path().join("tokenizer.json"));
        }
        other => panic!("expected HuggingFace tokenizer, got {other:?}"),
    }
    assert_eq!(files.config_path, Some(dir.path().join("config.json")));
    assert_eq!(
        files.tokenizer_config_path,
        Some(dir.path().join("tokenizer_config.json"))
    );
}

#[tokio::test]
async fn resolved_model_files_prefer_tokenizer_json_over_tekken() {
    let both = tempdir().unwrap();
    let tekken_only = tempdir().unwrap();
    for dir in [&both, &tekken_only] {
        fs::write(dir.path().join("tekken.json"), "{}").unwrap();
        fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
    }
    fs::write(both.path().join("tokenizer.json"), "{}").unwrap();

    let resolve = |dir: &std::path::Path| {
        let dir = dir.to_str().unwrap().to_owned();
        async move { ResolvedModelFiles::new(&dir, None).await.unwrap().tokenizer }
    };
    match resolve(both.path()).await {
        Some(TokenizerSource::HuggingFace(path)) => {
            assert_eq!(path, both.path().join("tokenizer.json"));
        }
        other => panic!("expected HuggingFace tokenizer, got {other:?}"),
    }
    match resolve(tekken_only.path()).await {
        Some(TokenizerSource::Tekken(path)) => {
            assert_eq!(path, tekken_only.path().join("tekken.json"));
        }
        other => panic!("expected Tekken tokenizer, got {other:?}"),
    }
}

#[tokio::test]
async fn resolved_model_files_read_each_group_from_its_source() {
    let dirs = ["model", "tokenizer", "config"].map(|_| tempdir().unwrap());
    for dir in &dirs {
        for file in [
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
            "processor_config.json",
        ] {
            fs::write(dir.path().join(file), "{}").unwrap();
        }
    }
    let [model, tokenizer, config] = &dirs;

    let files = ResolvedModelFiles::from_sources(&ModelFileSources {
        model: source(model.path(), None),
        tokenizer: Some(source(tokenizer.path(), None)),
        hf_config: Some(source(config.path(), None)),
        skip_tokenizer_init: false,
        hf_token: None,
    })
    .await
    .unwrap();

    let origin = |path: Option<&std::path::Path>| {
        let dir = path.unwrap().parent().unwrap();
        ["model", "tokenizer", "config"][dirs.iter().position(|d| d.path() == dir).unwrap()]
    };
    let origins = [
        (
            "tokenizer",
            files.tokenizer.as_ref().map(TokenizerSource::path),
        ),
        ("tokenizer_config", files.tokenizer_config_path.as_deref()),
        ("chat_template", files.chat_template_path.as_deref()),
        ("config", files.config_path.as_deref()),
        ("generation_config", files.generation_config_path.as_deref()),
        (
            "preprocessor_config",
            files.preprocessor_config_path.as_deref(),
        ),
        (
            "video_preprocessor_config",
            files.video_preprocessor_config_path.as_deref(),
        ),
        ("processor_config", files.processor_config_path.as_deref()),
    ]
    .map(|(name, path)| format!("{name}: {}\n", origin(path)))
    .concat();
    expect_test::expect![[r#"
        tokenizer: tokenizer
        tokenizer_config: tokenizer
        chat_template: tokenizer
        config: config
        generation_config: config
        preprocessor_config: model
        video_preprocessor_config: model
        processor_config: model
    "#]]
    .assert_eq(&origins);
}

#[tokio::test]
async fn model_without_tokenizer_resolves_with_tokenizer_and_config_sources() {
    let model = tempdir().unwrap();
    fs::write(model.path().join("model.gguf"), "").unwrap();
    let tokenizer = tempdir().unwrap();
    fs::write(tokenizer.path().join("tokenizer.json"), "{}").unwrap();
    fs::write(tokenizer.path().join("config.json"), "{}").unwrap();

    let error = ResolvedModelFiles::new(model.path().to_str().unwrap(), None).await.unwrap_err();
    let message = thiserror_ext::AsReport::as_report(&error).to_string();
    assert!(
        message.contains("does not contain a supported tokenizer file"),
        "{message}"
    );

    let files = ResolvedModelFiles::from_sources(&ModelFileSources {
        model: source(model.path(), None),
        tokenizer: Some(source(tokenizer.path(), None)),
        hf_config: Some(source(tokenizer.path(), None)),
        skip_tokenizer_init: false,
        hf_token: None,
    })
    .await
    .unwrap();
    assert_eq!(
        files.tokenizer.unwrap().path(),
        tokenizer.path().join("tokenizer.json")
    );
    assert_eq!(
        files.config_path,
        Some(tokenizer.path().join("config.json"))
    );
}

#[tokio::test]
async fn only_explicit_config_source_requires_config_json() {
    let model = tempdir().unwrap();
    fs::write(model.path().join("tokenizer.json"), "{}").unwrap();
    let files = ResolvedModelFiles::new(model.path().to_str().unwrap(), None).await.unwrap();
    assert_eq!(files.config_path, None);

    let error = ResolvedModelFiles::from_sources(&ModelFileSources {
        model: source(model.path(), None),
        tokenizer: None,
        hf_config: Some(source(model.path(), Some("release"))),
        skip_tokenizer_init: false,
        hf_token: None,
    })
    .await
    .unwrap_err();
    let message = thiserror_ext::AsReport::as_report(&error).to_string();
    assert!(
        message.contains("at revision 'release' does not contain config.json"),
        "{message}"
    );
}

#[test]
fn cached_commit_respects_branch_tag_and_commit_revisions() {
    let dir = tempdir().unwrap();
    let cache = hf_hub::Cache::new(dir.path().to_path_buf());
    let model = "test/model";
    let main_sha = "a".repeat(40);
    let pinned_sha = "b".repeat(40);
    for (revision, sha) in [("main", &main_sha), ("release/v1", &pinned_sha)] {
        let repo =
            hf_hub::Repo::with_revision(model.into(), hf_hub::RepoType::Model, revision.into());
        cache.repo(repo.clone()).create_ref(sha).unwrap();
        let snapshot = dir.path().join(repo.folder_name()).join("snapshots").join(sha);
        fs::create_dir_all(&snapshot).unwrap();
    }
    for (revision, expected_sha) in [
        ("main", Some(&main_sha)),
        ("release/v1", Some(&pinned_sha)),
        (pinned_sha.as_str(), Some(&pinned_sha)),
        ("missing", None),
    ] {
        let repo =
            hf_hub::Repo::with_revision(model.into(), hf_hub::RepoType::Model, revision.into());
        assert_eq!(super::cached_commit(&cache, &repo).as_ref(), expected_sha);
    }
}

#[tokio::test]
async fn offline_resolution_uses_hub_cache_and_reports_cache_misses() {
    if is_child() {
        let files = ResolvedModelFiles::new("test/model", Some("release")).await.unwrap();
        let cache = PathBuf::from(std::env::var_os("HF_HUB_CACHE").unwrap());
        assert_eq!(
            files.tokenizer.as_ref().unwrap().path(),
            cache.join("models--test--model/snapshots/commit/tokenizer.json")
        );
        let error = ResolvedModelFiles::new("test/model", Some("missing")).await.unwrap_err();
        let message = thiserror_ext::AsReport::as_report(&error).to_string();
        assert!(message.contains("HF_HUB_OFFLINE is enabled"), "{message}");
        assert!(message.contains("revision 'missing'"), "{message}");

        // A weights-only snapshot serves the model once tokenizer and config come from elsewhere.
        let sources = ModelFileSources {
            model: source("test/weights", Some("release")),
            tokenizer: Some(source("test/model", Some("release"))),
            hf_config: Some(source("test/config", Some("release"))),
            skip_tokenizer_init: false,
            hf_token: None,
        };
        let files = ResolvedModelFiles::from_sources(&sources).await.unwrap();
        assert_eq!(
            files.tokenizer.as_ref().unwrap().path(),
            cache.join("models--test--model/snapshots/commit/tokenizer.json")
        );
        assert_eq!(
            files.config_path,
            Some(cache.join("models--test--config/snapshots/commit/config.json"))
        );
        let error = ResolvedModelFiles::from_sources(&ModelFileSources {
            hf_config: Some(source("test/model", Some("release"))),
            ..sources
        })
        .await
        .unwrap_err();
        let message = thiserror_ext::AsReport::as_report(&error).to_string();
        assert!(message.contains("has no config.json in cache"), "{message}");
        return;
    }

    let dir = tempdir().unwrap();
    let cache = dir.path().join("hub-cache");
    for (repo, file) in [
        ("models--test--model", "tokenizer.json"),
        ("models--test--weights", "model.gguf"),
        ("models--test--config", "config.json"),
    ] {
        let repo = cache.join(repo);
        fs::create_dir_all(repo.join("refs")).unwrap();
        fs::create_dir_all(repo.join("snapshots/commit")).unwrap();
        fs::write(repo.join("refs/release"), "commit").unwrap();
        fs::write(repo.join("snapshots/commit").join(file), "{}").unwrap();
    }
    for value in ["1", "ON", "yes", "True"] {
        run_child(
            "offline_resolution_uses_hub_cache_and_reports_cache_misses",
            dir.path(),
            "http://127.0.0.1:1",
            &[("HF_HUB_OFFLINE", value)],
        );
    }
}

/// The commit the mock Hub serves `test/model` at.
const COMMIT: &str = "cccccccccccccccccccccccccccccccccccccccc";
const CHILD: &str = "VLLM_TEST_HUB_CHILD";

/// Write a snapshot of `test/model` at [`COMMIT`] holding `files` to the HF cache
/// under `dir`, referenced by `refs/main`, and return the repo's cache directory.
fn hub_cache(dir: &Path, files: &[&str]) -> PathBuf {
    let repo_cache = dir.join("hub-cache/models--test--model");
    fs::create_dir_all(repo_cache.join("refs")).unwrap();
    fs::write(repo_cache.join("refs/main"), COMMIT).unwrap();
    for file in files {
        let path = repo_cache.join("snapshots").join(COMMIT).join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "{}").unwrap();
    }
    repo_cache
}

/// The `.no_exist` markers recorded for [`COMMIT`].
fn markers(repo_cache: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(repo_cache.join(".no_exist").join(COMMIT)) else {
        return Vec::new();
    };
    let mut markers = entries
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect::<Vec<_>>();
    markers.sort();
    markers
}

/// How the mock Hub fails requests for a listed file.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    /// Answer 503.
    Unavailable,
    /// Accept the request and never answer.
    Stall,
}

/// A Hub serving `test/model` at `main` and [`COMMIT`] that records each request.
struct MockHub {
    endpoint: String,
    requests: Arc<Mutex<BTreeMap<String, usize>>>,
    authorizations: Arc<Mutex<Vec<Option<String>>>>,
}

impl MockHub {
    /// Serve `siblings`, each holding `{}`, and fail requests for the files in `faults`.
    fn serve(siblings: &'static [&'static str], faults: &'static [(&'static str, Fault)]) -> Self {
        let siblings_json = siblings.iter().map(|name| json!({ "rfilename": name }));
        let listing =
            json!({ "sha": COMMIT, "siblings": siblings_json.collect::<Vec<_>>() }).to_string();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::<Mutex<BTreeMap<String, usize>>>::default();
        let authorizations = Arc::<Mutex<Vec<Option<String>>>>::default();
        std::thread::spawn({
            let requests = requests.clone();
            let authorizations = authorizations.clone();
            move || {
                let mut stalled = Vec::new();
                for stream in listener.incoming() {
                    let stream = stream.unwrap();
                    let mut reader = BufReader::new(&stream);
                    let mut request_line = String::new();
                    reader.read_line(&mut request_line).unwrap();
                    let mut authorization = None;
                    loop {
                        let mut line = String::new();
                        reader.read_line(&mut line).unwrap();
                        let line = line.trim_end();
                        if line.is_empty() {
                            break;
                        }
                        if let Some((name, value)) = line.split_once(':')
                            && name.eq_ignore_ascii_case("authorization")
                        {
                            authorization = Some(value.trim().to_string());
                        }
                    }
                    authorizations.lock().unwrap().push(authorization);
                    let path = request_line.split(' ').nth(1).unwrap().replace(COMMIT, "<commit>");
                    *requests.lock().unwrap().entry(path.clone()).or_default() += 1;
                    let revisions = ["main", "<commit>"];
                    let file = revisions
                        .iter()
                        .find_map(|revision| {
                            path.strip_prefix(&format!("/test/model/resolve/{revision}/"))
                        })
                        .filter(|file| siblings.contains(file));
                    let fault = file.and_then(|file| {
                        faults.iter().find(|(name, _)| *name == file).map(|(_, fault)| *fault)
                    });
                    if fault == Some(Fault::Stall) {
                        stalled.push(stream);
                        continue;
                    }
                    let (status, headers, body) = if revisions.iter().any(|revision| {
                        path == format!("/api/models/test/model/revision/{revision}")
                    }) {
                        ("200 OK", String::new(), listing.as_str())
                    } else {
                        match file {
                            Some(_) if fault == Some(Fault::Unavailable) => {
                                ("503 Service Unavailable", String::new(), "")
                            }
                            Some(file) => (
                                "200 OK",
                                format!(
                                    "etag: \"{}\"\r\nx-repo-commit: {COMMIT}\r\n\
                                     content-range: bytes 0-1/2\r\n",
                                    file.replace('/', "-")
                                ),
                                "{}",
                            ),
                            None => ("404 Not Found", String::new(), ""),
                        }
                    };
                    let response = format!(
                        "HTTP/1.1 {status}\r\n{headers}content-length: {}\r\n\
                         connection: close\r\n\r\n{body}",
                        body.len()
                    );
                    (&stream).write_all(response.as_bytes()).unwrap();
                }
            }
        });
        Self {
            endpoint,
            requests,
            authorizations,
        }
    }

    /// Take the requests counted so far, by path with the commit as `<commit>`.
    fn take_requests(&self) -> BTreeMap<String, usize> {
        std::mem::take(&mut self.requests.lock().unwrap())
    }
}

/// Whether this process is a child that [`run_child`] started.
fn is_child() -> bool {
    std::env::var_os(CHILD).is_some()
}

/// Run test `test` in a child process, with the HF cache under `dir`, the Hub at
/// `endpoint`, and `envs` set, and return the lines it printed after `resolved: `.
/// The test must hand a child to [`is_child`] or [`hub_child`] first.
fn run_child(test: &str, dir: &Path, endpoint: &str, envs: &[(&str, &str)]) -> String {
    // Isolate environment variables from other tests and Tokio worker threads.
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            &format!("backend::hf::model_files::tests::{test}"),
            "--nocapture",
        ])
        .env(CHILD, "1")
        .env("HF_HOME", dir.join("hf-home"))
        .env("HF_HUB_CACHE", dir.join("hub-cache"))
        .env("HF_ENDPOINT", endpoint)
        .env_remove("HF_TOKEN")
        .env_remove("HF_HUB_OFFLINE")
        // Reach the mock Hub directly under a proxy configured for the test run.
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost")
        .envs(envs.iter().copied())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    stdout
        .lines()
        .filter_map(|line| line.strip_prefix("resolved: "))
        .map(|line| format!("{line}\n"))
        .collect()
}

/// In a child process of [`run_child`], resolve `test/model` and print the files
/// found, relative to the snapshot at [`COMMIT`], or the error. Return whether this
/// is one.
async fn hub_child() -> bool {
    if !is_child() {
        return false;
    }
    // Fail rather than hang on a Hub that never answers.
    let files = tokio::time::timeout(
        Duration::from_secs(30),
        ResolvedModelFiles::new("test/model", None),
    )
    .await
    .unwrap();
    let files = match files {
        Ok(files) => files,
        Err(error) => {
            println!("resolved: error: {}", error.as_report());
            return true;
        }
    };
    let snapshot = PathBuf::from(std::env::var_os("HF_HUB_CACHE").unwrap())
        .join("models--test--model/snapshots")
        .join(COMMIT);
    let resolved = [
        (
            "tokenizer",
            files.tokenizer.as_ref().map(TokenizerSource::path),
        ),
        ("tokenizer_config", files.tokenizer_config_path.as_deref()),
        ("chat_template", files.chat_template_path.as_deref()),
        ("config", files.config_path.as_deref()),
        ("generation_config", files.generation_config_path.as_deref()),
        (
            "preprocessor_config",
            files.preprocessor_config_path.as_deref(),
        ),
        (
            "video_preprocessor_config",
            files.video_preprocessor_config_path.as_deref(),
        ),
        ("processor_config", files.processor_config_path.as_deref()),
    ]
    .into_iter()
    .filter_map(|(field, path)| Some((field, path?.strip_prefix(&snapshot).unwrap())));
    for (field, path) in resolved {
        println!("resolved: {field}: {}", path.display());
    }
    true
}

#[tokio::test]
async fn partial_hub_cache_fetches_missing_files_at_the_cached_commit() {
    if hub_child().await {
        return;
    }
    // A cache as Python's `AutoTokenizer` leaves it: the snapshot lacks
    // `tokenizer_config.json` and `generation_config.json`, with a `.no_exist`
    // marker for a file it probed.
    let dir = tempdir().unwrap();
    let repo_cache = hub_cache(dir.path(), &["tokenizer.json", "config.json"]);
    let no_exist = repo_cache.join(".no_exist").join(COMMIT);
    fs::create_dir_all(&no_exist).unwrap();
    fs::write(no_exist.join("chat_template.jinja"), "").unwrap();
    let hub = MockHub::serve(
        &[
            "audio_tokenizer/chat_template.jinja",
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
        &[],
    );
    let resolve = || {
        run_child(
            "partial_hub_cache_fetches_missing_files_at_the_cached_commit",
            dir.path(),
            &hub.endpoint,
            &[],
        )
    };

    // The first load lists the repo once, downloads each missing file from the
    // cached commit, and records the files the listing proves absent.
    let resolved = resolve();
    expect![[r#"
        tokenizer: tokenizer.json
        tokenizer_config: tokenizer_config.json
        chat_template: template.jinja
        config: config.json
        generation_config: generation_config.json
    "#]]
    .assert_eq(&resolved);
    expect![[r#"
        {
            "/api/models/test/model/revision/<commit>": 1,
            "/test/model/resolve/<commit>/generation_config.json": 2,
            "/test/model/resolve/<commit>/template.jinja": 2,
            "/test/model/resolve/<commit>/tokenizer_config.json": 2,
        }
    "#]]
    .assert_debug_eq(&hub.take_requests());
    expect![[r#"
        [
            "chat_template.jinja",
            "chat_template.json",
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
        ]
    "#]]
    .assert_debug_eq(&markers(&repo_cache));
    // The second load is answered by the cache alone.
    assert_eq!(resolve(), resolved);
    assert_eq!(hub.take_requests(), BTreeMap::new());
}

#[tokio::test]
async fn hub_name_patterns_select_root_files_from_the_listing_and_the_snapshot() {
    if hub_child().await {
        return;
    }
    // A tiktoken `tokenizer_class` loads a BPE file beside `tokenizer.json`, and a
    // chat template file sits at the root; the files in `aux/` are neither. All are
    // cached.
    let dir = tempdir().unwrap();
    let files = &[
        "aux/model.tiktoken",
        "aux/template.jinja",
        "config.json",
        "model.tiktoken",
        "template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
    ];
    let repo_cache = hub_cache(dir.path(), files);
    fs::write(
        repo_cache.join("snapshots").join(COMMIT).join("tokenizer_config.json"),
        r#"{"tokenizer_class": "TikTokenTokenizer"}"#,
    )
    .unwrap();
    let hub = MockHub::serve(files, &[]);
    let resolve = || {
        run_child(
            "hub_name_patterns_select_root_files_from_the_listing_and_the_snapshot",
            dir.path(),
            &hub.endpoint,
            &[],
        )
    };

    // The missing `tiktoken.model` makes the first load list the repo, and the
    // listing then selects the cached root files. No download precedes them, so
    // hf-hub has no `refs/<commit>` that would find them in the cache. The second
    // load, answered by the cache alone, scans the snapshot instead.
    let resolved = resolve();
    expect![[r#"
        tokenizer: model.tiktoken
        tokenizer_config: tokenizer_config.json
        chat_template: template.jinja
        config: config.json
    "#]]
    .assert_eq(&resolved);
    expect![[r#"
        {
            "/api/models/test/model/revision/<commit>": 1,
        }
    "#]]
    .assert_debug_eq(&hub.take_requests());
    assert_eq!(resolve(), resolved);
    assert_eq!(hub.take_requests(), BTreeMap::new());
}

#[tokio::test]
async fn partial_hub_cache_handles_files_the_hub_fails_to_serve() {
    if hub_child().await {
        return;
    }
    struct Case {
        name: &'static str,
        cached: &'static [&'static str],
        siblings: &'static [&'static str],
        faults: &'static [(&'static str, Fault)],
    }
    let cases = [
        // An optional file is treated as absent, without a `.no_exist` marker since
        // nothing proved it absent.
        Case {
            name: "optional file answers 503",
            cached: &["tokenizer.json", "config.json"],
            siblings: &["config.json", "generation_config.json", "tokenizer.json"],
            faults: &[("generation_config.json", Fault::Unavailable)],
        },
        Case {
            name: "optional file never answers",
            cached: &["tokenizer.json", "config.json"],
            siblings: &["config.json", "generation_config.json", "tokenizer.json"],
            faults: &[("generation_config.json", Fault::Stall)],
        },
        // Without the failure the load would select `tokenizer.json`, so it must not
        // fall back to the cached `tekken.json`.
        Case {
            name: "listed tokenizer answers 503",
            cached: &["tekken.json", "config.json"],
            siblings: &["config.json", "tekken.json", "tokenizer.json"],
            faults: &[("tokenizer.json", Fault::Unavailable)],
        },
    ];
    let mut report = String::new();
    for case in cases {
        let dir = tempdir().unwrap();
        let repo_cache = hub_cache(dir.path(), case.cached);
        let hub = MockHub::serve(case.siblings, case.faults);
        let resolved = run_child(
            "partial_hub_cache_handles_files_the_hub_fails_to_serve",
            dir.path(),
            &hub.endpoint,
            &[("HF_HUB_ETAG_TIMEOUT", "1")],
        );
        report += &format!("== {}\n", case.name);
        report += &resolved.replace(&hub.endpoint, "<hub>").replace(COMMIT, "<commit>");
        for (path, count) in hub.take_requests() {
            report += &format!("request {path}: {count}\n");
        }
        report += &format!("no_exist: {}\n", markers(&repo_cache).join(", "));
    }
    expect![[r#"
        == optional file answers 503
        tokenizer: tokenizer.json
        config: config.json
        request /api/models/test/model/revision/<commit>: 1
        request /test/model/resolve/<commit>/generation_config.json: 1
        no_exist: chat_template.jinja, chat_template.json, preprocessor_config.json, processor_config.json, tokenizer_config.json, video_preprocessor_config.json
        == optional file never answers
        tokenizer: tokenizer.json
        config: config.json
        request /api/models/test/model/revision/<commit>: 1
        request /test/model/resolve/<commit>/generation_config.json: 1
        no_exist: chat_template.jinja, chat_template.json, preprocessor_config.json, processor_config.json, tokenizer_config.json, video_preprocessor_config.json
        == listed tokenizer answers 503
        error: tokenizer error: failed to download 'tokenizer.json' for model 'test/model': request error: HTTP status server error (503 Service Unavailable) for url (<hub>/test/model/resolve/<commit>/tokenizer.json)
        request /api/models/test/model/revision/<commit>: 1
        request /test/model/resolve/<commit>/tokenizer.json: 1
        no_exist: tokenizer_config.json
    "#]].assert_eq(&report);
}

#[tokio::test]
async fn partial_hub_cache_with_an_unreachable_hub() {
    if hub_child().await {
        return;
    }
    // The cache holds the tokenizer in one case and only the config in the other.
    let full = tempdir().unwrap();
    let repo_cache = hub_cache(full.path(), &["tokenizer.json", "config.json"]);
    let config_only = tempdir().unwrap();
    hub_cache(config_only.path(), &["config.json"]);
    // A Hub that refuses connections, and one that accepts them (the kernel completes
    // the handshake) but never responds.
    let silent = TcpListener::bind("127.0.0.1:0").unwrap();
    for endpoint in [
        "http://127.0.0.1:1".to_string(),
        format!("http://{}", silent.local_addr().unwrap()),
    ] {
        let resolve = |dir: &Path| {
            run_child(
                "partial_hub_cache_with_an_unreachable_hub",
                dir,
                &endpoint,
                &[("HF_HUB_ETAG_TIMEOUT", "1")],
            )
        };
        // The cached snapshot stands in for the Hub.
        assert_eq!(
            resolve(full.path()),
            "tokenizer: tokenizer.json\nconfig: config.json\n"
        );
        // A missing tokenizer is blamed on the Hub, not on the repo.
        let resolved = resolve(config_only.path());
        assert!(
            resolved.starts_with(
                "error: tokenizer error: model 'test/model' does not expose a supported \
                 tokenizer file (tokenizer.json, tiktoken.model, or *.tiktoken) in its cached \
                 snapshot, and listing it on the Hub failed: "
            ),
            "{resolved}"
        );
    }
    // Nothing proved the files absent, so no `.no_exist` marker was written.
    assert!(!repo_cache.join(".no_exist").exists());
}

#[tokio::test]
async fn partial_hub_cache_waits_while_another_process_downloads_a_file() {
    if hub_child().await {
        return;
    }
    let dir = tempdir().unwrap();
    let repo_cache = hub_cache(dir.path(), &["tokenizer.json", "config.json"]);
    let hub = MockHub::serve(
        &["config.json", "generation_config.json", "tokenizer.json"],
        &[],
    );
    // Hold the lock hf-hub takes on the blob of `generation_config.json` (the mock Hub
    // uses the file name as its etag) for longer than hf-hub's 5 s of lock attempts, as
    // another process downloading it would.
    fs::create_dir_all(repo_cache.join("blobs")).unwrap();
    let lock = fs::File::create(repo_cache.join("blobs/generation_config.lock")).unwrap();
    lock.lock().unwrap();
    let holder = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(6));
        drop(lock);
    });

    expect![[r#"
        tokenizer: tokenizer.json
        config: config.json
        generation_config: generation_config.json
    "#]]
    .assert_eq(&run_child(
        "partial_hub_cache_waits_while_another_process_downloads_a_file",
        dir.path(),
        &hub.endpoint,
        &[],
    ));
    holder.join().unwrap();
}

#[tokio::test]
async fn hub_requests_send_hf_token_over_the_environment_token() {
    if is_child() {
        for hf_token in [Some(HfToken("flag-token".to_string())), None] {
            // The Hub lists no tokenizer, so resolution fails after the listing.
            let result = ResolvedModelFiles::from_sources(&ModelFileSources {
                model: source("test/model", None),
                tokenizer: None,
                hf_config: None,
                skip_tokenizer_init: false,
                hf_token,
            })
            .await;
            assert!(result.is_err());
        }
        return;
    }
    let dir = tempdir().unwrap();
    let hub = MockHub::serve(&[], &[]);
    run_child(
        "hub_requests_send_hf_token_over_the_environment_token",
        dir.path(),
        &hub.endpoint,
        &[("HF_TOKEN", "env-token")],
    );
    assert_eq!(
        *hub.authorizations.lock().unwrap(),
        [
            Some("Bearer flag-token".to_string()),
            Some("Bearer env-token".to_string())
        ]
    );
}

#[tokio::test]
#[ignore = "too slow for CI and requires network access to Hugging Face"]
async fn tiktoken_real_kimi_k25_tokenizer_files_load_and_handle_special_tokens() {
    let files = ResolvedModelFiles::new("moonshotai/Kimi-K2.5", None)
        .await
        .expect("resolve real Kimi K2.5 model files");

    let tokenizer_path = match &files.tokenizer {
        Some(TokenizerSource::Tiktoken(path)) => path.clone(),
        other => panic!("expected tiktoken tokenizer source, got {other:?}"),
    };

    let model_config = load_model_config(files.config_path.as_deref()).unwrap();
    let options = TiktokenOptions {
        model_type: model_config.model_type(),
        vocab_size: Some(model_config.vocab_size().unwrap()),
    };
    for backend in [
        TiktokenTokenizer::new_riptoken(&tokenizer_path, options).expect("load riptoken backend"),
        TiktokenTokenizer::new_tiktoken_rs(&tokenizer_path, options)
            .expect("load tiktoken-rs backend"),
    ] {
        let think_id = backend.token_to_id("<think>").expect("resolve <think>");
        let end_think_id = backend.token_to_id("</think>").expect("resolve </think>");
        let tool_section_id = backend
            .token_to_id("<|tool_calls_section_begin|>")
            .expect("resolve tool call section marker");
        let contraction_heavy_text =
            "I'm sure it's fine, but I can't say I'd trust that it's what we'd ship.";
        let contraction_heavy_ids = backend.encode(contraction_heavy_text, false).unwrap();

        assert_eq!(
            (think_id, end_think_id, tool_section_id),
            (163606, 163607, 163595)
        );
        assert_eq!(backend.decode(&[think_id], true).unwrap(), "<think>");
        assert_eq!(backend.decode(&[end_think_id], true).unwrap(), "</think>");
        assert_eq!(
            backend.decode(&[tool_section_id], true).unwrap(),
            "<|tool_calls_section_begin|>"
        );

        // This demonstrates that we're using Kimi's custom BPE pattern.
        // With CL100K this will be 23 tokens instead.
        assert_eq!(
            contraction_heavy_ids,
            vec![
                17172, 3287, 4643, 8201, 11, 996, 374, 8971, 3637, 20020, 8173, 473, 4643, 1573,
                56229, 13922, 13,
            ]
        );
        assert_eq!(contraction_heavy_ids.len(), 17);
        assert_eq!(
            backend.decode(&contraction_heavy_ids, false).unwrap(),
            contraction_heavy_text
        );

        // Special-looking text that is not actually registered should fail gracefully.
        assert_eq!(backend.token_to_id("◁think▷"), None);
        assert_eq!(backend.token_to_id("<|definitely_not_registered|>"), None);
    }
}

/// A worker that skips its tokenizer is compared with a renderer by the
/// digest alone, so it must hash the files of the `--tokenizer` both name.
#[tokio::test]
async fn fingerprint_files_follow_the_tokenizer_source_without_a_tokenizer() {
    let model = tempdir().unwrap();
    let tokenizer = tempdir().unwrap();
    fs::write(model.path().join("config.json"), "{}").unwrap();
    fs::write(model.path().join("tokenizer.json"), "model tokenizer").unwrap();
    fs::write(tokenizer.path().join("tokenizer.json"), "other tokenizer").unwrap();
    fs::write(tokenizer.path().join("tokenizer_config.json"), "{}").unwrap();
    let fingerprint_files = async |skip_tokenizer_init| {
        ResolvedModelFiles::from_sources(&ModelFileSources {
            model: source(model.path(), None),
            tokenizer: Some(source(tokenizer.path(), None)),
            hf_config: None,
            skip_tokenizer_init,
            hf_token: None,
        })
        .await
        .unwrap()
        .fingerprint_files()
        .await
        .unwrap()
    };

    let skipped = fingerprint_files(true).await;

    assert_eq!(
        skipped["tokenizer.json"],
        Some(tokenizer.path().join("tokenizer.json"))
    );
    assert_eq!(skipped, fingerprint_files(false).await);
}

/// The inventory holds the fixed names, present or not, and the files found
/// by name pattern, also when the snapshot links them to blobs.
#[tokio::test]
async fn fingerprint_files_cover_fixed_and_discovered_inputs() {
    let dir = tempdir().unwrap();
    let blobs = tempdir().unwrap();
    for file in ["tokenizer.json", "tokenizer_config.json", "config.json"] {
        fs::write(dir.path().join(file), "{}").unwrap();
    }
    for file in ["tokenizer.model.v3", "template.jinja"] {
        fs::write(blobs.path().join(file), file).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(blobs.path().join(file), dir.path().join(file)).unwrap();
        #[cfg(not(unix))]
        fs::copy(blobs.path().join(file), dir.path().join(file)).unwrap();
    }
    fs::create_dir(dir.path().join("additional_chat_templates")).unwrap();
    fs::write(
        dir.path().join("additional_chat_templates/tool_use.jinja"),
        "tool template",
    )
    .unwrap();
    fs::write(dir.path().join("notes.txt"), "not an input").unwrap();

    let files = ResolvedModelFiles::new(dir.path().to_str().unwrap(), None)
        .await
        .unwrap()
        .fingerprint_files()
        .await
        .unwrap();

    let present = (files.iter())
        .filter_map(|(name, path)| path.as_ref().map(|_| format!("{name}\n")))
        .collect::<String>();
    expect![[r#"
        additional_chat_templates/tool_use.jinja
        config.json
        template.jinja
        tokenizer.json
        tokenizer.model.v3
        tokenizer_config.json
    "#]]
    .assert_eq(&present);
    assert_eq!(files["merges.txt"], None);
    assert_eq!(files["params.json"], None);
    assert!(!files.contains_key("notes.txt"));
}

/// Like the loader, the fingerprint reads each group of files from its source.
#[tokio::test]
async fn fingerprint_files_read_each_group_from_its_source() {
    let dirs = ["model", "tokenizer", "config"].map(|_| tempdir().unwrap());
    for dir in &dirs {
        for file in [
            "tokenizer.json",
            "chat_template.jinja",
            "config.json",
            "preprocessor_config.json",
        ] {
            fs::write(dir.path().join(file), "{}").unwrap();
        }
    }
    let [model, tokenizer, config] = &dirs;

    let files = ResolvedModelFiles::from_sources(&ModelFileSources {
        model: source(model.path(), None),
        tokenizer: Some(source(tokenizer.path(), None)),
        hf_config: Some(source(config.path(), None)),
        skip_tokenizer_init: false,
        hf_token: None,
    })
    .await
    .unwrap()
    .fingerprint_files()
    .await
    .unwrap();

    for (file, dir) in [
        ("tokenizer.json", tokenizer),
        ("chat_template.jinja", tokenizer),
        ("config.json", config),
        ("preprocessor_config.json", model),
    ] {
        assert_eq!(files[file], Some(dir.path().join(file)), "{file}");
    }
}

/// A partial snapshot must give the fingerprint of a full one: the inputs it
/// lacks are fetched at the cached commit, and the Hub listing names the
/// files found by pattern.
#[tokio::test]
async fn fingerprint_files_of_a_partial_hub_cache_cover_the_listing() {
    if is_child() {
        let files = ResolvedModelFiles::new("test/model", None)
            .await
            .unwrap()
            .fingerprint_files()
            .await
            .unwrap();
        for (name, path) in files {
            if path.is_some() {
                println!("resolved: {name}");
            }
        }
        return;
    }
    let dir = tempdir().unwrap();
    hub_cache(dir.path(), &["config.json", "tokenizer.json"]);
    let hub = MockHub::serve(
        &[
            "additional_chat_templates/rag.jinja",
            "config.json",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer.model.v3",
        ],
        &[],
    );
    let fingerprint_files = |envs| {
        run_child(
            "fingerprint_files_of_a_partial_hub_cache_cover_the_listing",
            dir.path(),
            &hub.endpoint,
            envs,
        )
    };

    let online = fingerprint_files(&[]);

    expect![[r#"
        additional_chat_templates/rag.jinja
        config.json
        special_tokens_map.json
        tokenizer.json
        tokenizer.model.v3
    "#]]
    .assert_eq(&online);
    // The snapshot is now complete, so the cache alone gives the same files.
    assert_eq!(fingerprint_files(&[("HF_HUB_OFFLINE", "1")]), online);
}
