// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::Path;
use std::process::Command;

#[test]
fn compares_shared_latency_percentiles_in_numeric_order() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let output = Command::new(env!("CARGO_BIN_EXE_vllm-bench"))
        .arg("--compare")
        .arg(fixtures.join("compare_baseline.json"))
        .arg(fixtures.join("compare_candidate.json"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).unwrap();
    let rows: Vec<_> = stdout
        .lines()
        .filter(|line| line.starts_with('P') && line.contains(" (ms)"))
        .map(|line| line.split_whitespace().take(5).collect::<Vec<_>>().join(" "))
        .collect();
    assert_eq!(
        rows,
        [
            "P9 TTFT (ms) 10 8",
            "P95 TTFT (ms) 20 18",
            "P99 TTFT (ms) 25 25",
            "P99.9 TTFT (ms) 40 44",
            "P95 TPOT (ms) 6 5",
        ],
    );
}
