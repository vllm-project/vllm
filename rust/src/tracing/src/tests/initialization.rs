// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::super::*;

#[test]
fn scoped_tracing_allows_later_global_subscriber_initialization() {
    const CHILD_ENV: &str = "VLLM_TEST_SCOPED_TRACING_CHILD";
    if env::var_os(CHILD_ENV).is_some() {
        {
            let _guard = set_default_tracing("Test", LogLevel::Info);
            tracing::info!("temporary command-line logging");
        }
        tracing_subscriber::registry()
            .try_init()
            .expect("scoped tracing must not initialize the global log bridge");
        return;
    }

    let status = process::Command::new(env::current_exe().unwrap())
        .args([
            "--exact",
            "tests::initialization::scoped_tracing_allows_later_global_subscriber_initialization",
            "--nocapture",
        ])
        .env(CHILD_ENV, "1")
        .status()
        .unwrap();
    assert!(
        status.success(),
        "global subscriber initialization failed: {status}"
    );
}
