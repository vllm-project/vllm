<!-- markdownlint-disable -->

### Motivation

<!-- Concisely state the problem and its cause (for features and refactors, the motivation; for performance, the bottleneck). For bug fixes, give the root-cause analysis here: what caused the problem and how it was identified. Link relevant issues and PRs but ensure that the explanation here is self-contained. If more than a few lines are required, include more detail in the "details" section and reference it from here. -->

### Modifications

<!-- Concisely describe the changes contained in the PR, referencing specific components/files as appropriate. Often, a clear bulleted list is best for this. Keep the description short. If needed, more detail can be included in the "details" section and referenced from here. --> 

### Result

<!-- State the accomplishments in a few concrete, verifiable bullets: speedups, feature support, bug fixes, etc. Show evidence that the original goal was met by including real end-to-end (E2E) validation commands, raw before/after output, OS, target hardware/accelerator (e.g. GPU model or CPU), Python version, and commit SHA. For added or modified tests, also paste the exact pytest summary (including test time). Mock-only tests and macOS/CPU-only runs do not validate GPU or serving changes. -->

---

### Details

<!-- Optional: Include additional details here, only if needed and relevant to the final state of the PR. -->

---

<details>
<summary> Pull Request Checklist </summary>

- [ ] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [ ] AI assistance was used during the creation of this PR.

- [ ] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [ ] **Testing and Validation:** Validates the change end-to-end on real target hardware (mock-only or macOS/CPU-only runs do not validate GPU/serving changes) and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [ ] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [ ] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>

**BEFORE SUBMITTING, PLEASE READ <https://docs.vllm.ai/en/latest/contributing>** (anything written below this line will be removed by GitHub Actions)
