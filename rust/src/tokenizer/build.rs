// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::PathBuf;

const UNKNOWN: &str = "unknown";

/// The `name` and `version` of one `[[package]]` section of a lock file.
fn name_and_version(section: &str) -> Option<(&str, &str)> {
    let field =
        |key: &str| section.lines().find_map(|line| line.strip_prefix(key)?.strip_suffix('"'));
    Some((field("name = \"")?, field("version = \"")?))
}

/// The version of `package` this crate links, or [`UNKNOWN`].
///
/// When the lock file holds several versions of `package`, it names the one
/// each dependent uses as `"<package> <version>"`.
fn package_version(lock: &str, package: &str) -> String {
    let sections = || lock.split("[[package]]");
    let versions = sections()
        .filter_map(name_and_version)
        .filter(|(name, _)| *name == package)
        .map(|(_, version)| version)
        .collect::<Vec<_>>();
    if let [version] = versions.as_slice() {
        return (*version).to_owned();
    }
    let this_crate = std::env::var("CARGO_PKG_NAME").unwrap();
    let prefix = format!(" \"{package} ");
    let linked = sections()
        .find(|section| name_and_version(section).is_some_and(|(name, _)| name == this_crate))
        .and_then(|section| section.lines().find_map(|line| line.strip_prefix(&prefix)))
        .and_then(|rest| rest.split(['"', ' ']).next());
    match linked {
        Some(version) => version.to_owned(),
        None => {
            println!("cargo:warning=cannot tell the version of {package} from Cargo.lock");
            UNKNOWN.to_owned()
        }
    }
}

fn main() {
    let lock_path = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("../..")
        .join("Cargo.lock");
    println!("cargo:rerun-if-changed={}", lock_path.display());
    // A packaged crate has no workspace lock file beside it.
    let lock = std::fs::read_to_string(&lock_path).unwrap_or_default();
    for (package, variable) in [
        ("fastokens", "VLLM_FASTOKENS_VERSION"),
        ("tokenizers", "VLLM_TOKENIZERS_VERSION"),
        ("riptoken", "VLLM_RIPTOKEN_VERSION"),
        ("tiktoken-rs", "VLLM_TIKTOKEN_RS_VERSION"),
        ("tekken", "VLLM_TEKKEN_VERSION"),
    ] {
        println!(
            "cargo:rustc-env={variable}={}",
            package_version(&lock, package)
        );
    }
}
