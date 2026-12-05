// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::process::Command;

#[test]
fn serve_validates_the_highest_priority_ready_timeout() {
    // --debug-cli parses the real command without starting a model. Use a
    // subprocess so environment changes cannot race other Clap tests.
    for (canonical, alias, flag, valid) in [
        (None, "invalid", None, false),
        (Some("1200"), "invalid", None, true),
        (Some("invalid"), "1800", None, false),
        (Some("invalid"), "invalid", Some("42"), true),
    ] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_vllm-rs"));
        cmd.args(["serve", "model", "--debug-cli"])
            .env_remove("VLLM_ENGINE_READY_TIMEOUT_S")
            .env("VLLM_ENGINE_READY_TIMEOUT_SECS", alias);
        if let Some(value) = canonical {
            cmd.env("VLLM_ENGINE_READY_TIMEOUT_S", value);
        }
        if let Some(value) = flag {
            cmd.args(["--engine-ready-timeout-secs", value]);
        }
        let output = cmd.output().unwrap();
        assert_eq!(output.status.success(), valid, "{output:?}");
        if !valid {
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("--engine-ready-timeout-secs")
            );
        }
    }
}
