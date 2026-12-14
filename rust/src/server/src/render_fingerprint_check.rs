// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Check of the caller's render fingerprint on requests that carry prompt
//! token IDs: a worker must not run token IDs that a differently configured
//! renderer produced.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use tonic::metadata::{AsciiMetadataValue, MetadataMap};
use tonic::{Code, Status};
use tracing::warn;
use vllm_metrics::{METRICS, RenderFingerprintCheckLabels};
use vllm_proto::error_info::status_with_reason;

use crate::config::{RenderFingerprintCheck, RenderFingerprintCompare, RenderFingerprintMismatch};

/// gRPC metadata key of the caller's fingerprint on a request, and of the
/// server's own on its response.
pub(crate) const METADATA_KEY: &str = "x-render-fingerprint";

/// `ErrorInfo.reason` of a rejected mismatch.
pub(crate) const MISMATCH_REASON: &str = "RENDER_FINGERPRINT_MISMATCH";
const REQUIRED_REASON: &str = "RENDER_FINGERPRINT_REQUIRED";
const INVALID_REASON: &str = "RENDER_FINGERPRINT_INVALID";

const MAX_LENGTH: usize = 256;
const LOG_INTERVAL: Duration = Duration::from_secs(60);

/// The parts of `rf<n>:<sha256 hex>:<renderer tag>` that a comparison reads.
#[derive(Debug, PartialEq, Eq)]
struct Parts<'a> {
    layout: &'a str,
    digest: &'a str,
    renderer: Option<&'a str>,
}

/// Split a fingerprint, or `None` when it is not well formed.
fn parse(fingerprint: &str) -> Option<Parts<'_>> {
    if fingerprint.len() > MAX_LENGTH {
        return None;
    }
    let mut parts = fingerprint.splitn(3, ':');
    let (layout, digest, tag) = (parts.next()?, parts.next()?, parts.next()?);
    let version = layout.strip_prefix("rf")?;
    let version_ok = (1..=4).contains(&version.len())
        && !version.starts_with('0')
        && version.bytes().all(|byte| byte.is_ascii_digit());
    let digest_ok = digest.len() == 64
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte));
    // The tag is printable ASCII without a space or a colon.
    let tag_ok = !tag.is_empty() && tag.bytes().all(|byte| byte.is_ascii_graphic() && byte != b':');
    (version_ok && digest_ok && tag_ok).then(|| Parts {
        layout,
        digest,
        renderer: tag.split(';').find_map(|pair| pair.strip_prefix("renderer=")),
    })
}

/// Whether the caller's fingerprint is one this server accepts. A server with
/// `renderer=none` renders nothing, so only the layout and the digest are
/// compared with it.
fn matches(received: &str, expected: &str, compare: RenderFingerprintCompare) -> bool {
    let (Some(received_parts), Some(expected_parts)) = (parse(received), parse(expected)) else {
        return false;
    };
    if expected_parts.renderer == Some("none") {
        return (received_parts.layout, received_parts.digest)
            == (expected_parts.layout, expected_parts.digest);
    }
    match compare {
        RenderFingerprintCompare::Full => received == expected,
        RenderFingerprintCompare::Inputs => received_parts == expected_parts,
    }
}

fn count(result: &'static str) {
    METRICS
        .api_server
        .render_fingerprint_checks
        .get_or_create(&RenderFingerprintCheckLabels { result })
        .inc();
}

/// Whether `reason` is due a log line. Each caller can send a different
/// value, so the log is limited by time, not by value.
fn log_due(reason: &'static str) -> bool {
    static LAST_LOGGED: LazyLock<Mutex<HashMap<&'static str, Instant>>> =
        LazyLock::new(Default::default);
    let mut last_logged = LAST_LOGGED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let now = Instant::now();
    if (last_logged.get(reason)).is_some_and(|last| now.duration_since(*last) < LOG_INTERVAL) {
        return false;
    }
    last_logged.insert(reason, now);
    true
}

/// Compare the caller's `x-render-fingerprint` with this server's.
pub(crate) fn check(
    own: Option<&str>,
    metadata: &MetadataMap,
    options: RenderFingerprintCheck,
) -> Result<(), Status> {
    let received = metadata.get(METADATA_KEY);
    let Some(expected) = own else {
        if received.is_some() {
            count("unavailable");
            if log_due("unavailable") {
                warn!(
                    "a request carries {METADATA_KEY}, but this server has no render \
                     fingerprint to compare it with, so it is not checked"
                );
            }
        }
        return Ok(());
    };
    let expected_metadata = || [("expected".to_owned(), expected.to_owned())];
    let Some(received) = received else {
        count("absent");
        if !options.require {
            return Ok(());
        }
        return Err(status_with_reason(
            Code::InvalidArgument,
            format!(
                "this server requires the {METADATA_KEY} metadata on requests that carry \
                 prompt token IDs"
            ),
            REQUIRED_REASON,
            expected_metadata(),
        ));
    };
    // The value is client input: check it before it is compared, logged or
    // returned.
    let Some(received) = received.to_str().ok().filter(|value| parse(value).is_some()) else {
        count("invalid");
        return Err(status_with_reason(
            Code::InvalidArgument,
            format!(
                "the {METADATA_KEY} metadata must be `rf<n>:<sha256 hex>:<renderer tag>`, at \
                 most {MAX_LENGTH} characters"
            ),
            INVALID_REASON,
            expected_metadata(),
        ));
    };

    if matches(received, expected, options.compare) {
        count("match");
        if received != expected && log_due("of another build") {
            warn!(
                received,
                expected, "render fingerprint of another build accepted"
            );
        }
        return Ok(());
    }
    count("mismatch");
    if options.on_mismatch == RenderFingerprintMismatch::Warn {
        if log_due("mismatch") {
            warn!(received, expected, "render fingerprint mismatch accepted");
        }
        return Ok(());
    }
    Err(status_with_reason(
        Code::FailedPrecondition,
        "the caller's render fingerprint does not match this server's",
        MISMATCH_REASON,
        [
            ("received".to_owned(), received.to_owned()),
            ("expected".to_owned(), expected.to_owned()),
        ],
    ))
}

/// This server's fingerprint as a response metadata value.
pub(crate) fn response_metadata(own: Option<&str>) -> Option<AsciiMetadataValue> {
    own.and_then(|own| own.parse().ok())
}

#[cfg(test)]
mod tests {
    use vllm_proto::error_info::error_info;

    use super::*;

    const DIGEST: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn fingerprint(digest: &str, tag: &str) -> String {
        format!("rf1:{digest}:{tag}")
    }

    fn own() -> String {
        fingerprint(
            DIGEST,
            "vllm-rs/0.1.0;renderer=hf;tokenizer=fastokens/0.3.5",
        )
    }

    fn other_build() -> String {
        fingerprint(
            DIGEST,
            "vllm-py/1.0;renderer=hf;tokenizer=tokenizers/0.22.0",
        )
    }

    fn run(
        own: Option<&str>,
        received: Option<&str>,
        options: RenderFingerprintCheck,
    ) -> Result<(), Status> {
        let mut metadata = MetadataMap::new();
        if let Some(received) = received {
            metadata.insert(METADATA_KEY, received.parse().unwrap());
        }
        check(own, &metadata, options)
    }

    fn options(compare: RenderFingerprintCompare) -> RenderFingerprintCheck {
        RenderFingerprintCheck {
            compare,
            ..Default::default()
        }
    }

    #[test]
    fn a_mismatch_is_rejected_with_a_reason_and_both_sides() {
        let received = fingerprint(&DIGEST.replace('a', "b"), "vllm-rs/0.1.0;renderer=hf");
        let status = run(
            Some(&own()),
            Some(&received),
            RenderFingerprintCheck::default(),
        )
        .unwrap_err();

        assert_eq!(status.code(), Code::FailedPrecondition);
        let info = error_info(&status).expect("error info");
        assert_eq!(info.reason, MISMATCH_REASON);
        assert_eq!(info.metadata["received"], received);
        assert_eq!(info.metadata["expected"], own());
    }

    #[test]
    fn another_build_matches_only_by_its_inputs() {
        let received = other_build();

        assert!(
            run(
                Some(&own()),
                Some(&received),
                options(RenderFingerprintCompare::Inputs)
            )
            .is_ok()
        );
        assert!(
            run(
                Some(&own()),
                Some(&received),
                options(RenderFingerprintCompare::Full)
            )
            .is_err()
        );
        assert!(
            run(
                Some(&own()),
                Some(&own()),
                options(RenderFingerprintCompare::Full)
            )
            .is_ok()
        );
        let other_renderer = received.replace("renderer=hf", "renderer=mistral");
        assert!(
            run(
                Some(&own()),
                Some(&other_renderer),
                options(RenderFingerprintCompare::Inputs)
            )
            .is_err()
        );
    }

    /// A worker without a tokenizer has no renderer or tokenizer to compare,
    /// so a caller's tag must not make it mismatch; another digest still does.
    #[test]
    fn a_server_that_renders_nothing_compares_only_the_digest() {
        let own = fingerprint(DIGEST, "vllm-rs/0.1.0;renderer=none;tokenizer=none");
        for compare in [
            RenderFingerprintCompare::Full,
            RenderFingerprintCompare::Inputs,
        ] {
            assert!(run(Some(&own), Some(&other_build()), options(compare)).is_ok());
            let other_digest = fingerprint(&DIGEST.replace('a', "b"), "vllm-py/1.0;renderer=hf");
            assert!(run(Some(&own), Some(&other_digest), options(compare)).is_err());
        }
    }

    #[test]
    fn a_mismatch_is_accepted_under_warn() {
        let received = fingerprint(&DIGEST.replace('a', "b"), "vllm-rs/0.1.0;renderer=hf");
        let options = RenderFingerprintCheck {
            on_mismatch: RenderFingerprintMismatch::Warn,
            ..Default::default()
        };

        assert!(run(Some(&own()), Some(&received), options).is_ok());
    }

    #[test]
    fn a_missing_fingerprint_is_rejected_only_when_required() {
        assert!(run(Some(&own()), None, RenderFingerprintCheck::default()).is_ok());

        let required = RenderFingerprintCheck {
            require: true,
            ..Default::default()
        };
        let status = run(Some(&own()), None, required).unwrap_err();
        assert_eq!(status.code(), Code::InvalidArgument);
        assert_eq!(error_info(&status).unwrap().reason, REQUIRED_REASON);
    }

    /// The value is client input, so it is not echoed back.
    #[test]
    fn a_malformed_fingerprint_is_rejected_and_not_echoed() {
        let long = fingerprint(DIGEST, &"x".repeat(MAX_LENGTH));
        for received in [
            "nope",
            "rf1:abc:tag",
            "rf0:x:y",
            &fingerprint(DIGEST, "a b"),
            &long,
        ] {
            let status = run(
                Some(&own()),
                Some(received),
                RenderFingerprintCheck::default(),
            )
            .unwrap_err();

            assert_eq!(status.code(), Code::InvalidArgument, "{received}");
            let info = error_info(&status).unwrap();
            assert_eq!(info.reason, INVALID_REASON);
            assert!(!info.metadata.contains_key("received"));
        }
    }

    #[test]
    fn a_server_without_a_fingerprint_accepts_the_request() {
        assert!(run(None, Some(&own()), RenderFingerprintCheck::default()).is_ok());
        assert!(run(None, None, RenderFingerprintCheck::default()).is_ok());
    }
}
