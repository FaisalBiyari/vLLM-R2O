# Contributing to R2O

R2O is independently maintained. Discuss changes to the fork in its own
repository. For upstream-only changes, use the
[upstream vLLM contribution guide](https://docs.vllm.ai/en/latest/contributing).

Keep changes small and scoped, preserve upstream notices, disclose the
source and license of copied code, and include tests covering correctness,
fallback safety and affected architectures. Run the offline regression
profile described in docs/R2O_CI.md; do not claim GPU qualification from CPU
tests. Retain baseline/changed benchmark configurations and logs privately,
and report sanitized aggregate evidence. Never include API tokens, private
models, machine addresses or raw credentials.

The owner reviews contributions. Public issue/PR participation does not
grant write access or permission to trigger privileged workflows. Report
security issues privately using SECURITY.md. Maintainer direct commits
remain subject to the same test and release qualification gates.
