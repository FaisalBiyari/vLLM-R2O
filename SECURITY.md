# R2O security policy

R2O is an independent fork of vLLM. For vulnerabilities in R2O-specific
kernels, installer, launcher, integrations or release artifacts, use
the fork's [private security advisory reporting](https://github.com/FaisalBiyari/vLLM-R2O/security/advisories/new)
when enabled. The owner must enable private vulnerability reporting before
public release. If it is unavailable, arrange a private reporting channel
with the repository maintainer (@FaisalBiyari); do not post exploit details,
secrets, raw build logs or sensitive model/host data in public issues.

Include the exact source commit, affected version, build/ABI and hardware
profile, a minimized reproduction and impact. Share sensitive evidence
privately. Do not assume a CVE assignment, disclosure deadline or upstream
vLLM security team involvement for a fork-specific report.

For vulnerabilities reproducible in unmodified upstream vLLM, follow
[upstream's security policy](https://github.com/vllm-project/vllm/blob/main/SECURITY.md).
For ALU-specific vulnerabilities, contact its maintainer through that
repository's private reporting channel. We will coordinate with affected
upstream projects when appropriate.

The fork's installation, serving and CI security contracts are documented
in docs/R2O_INSTALLATION_SECURITY.md, docs/R2O_SERVING_SECURITY.md and
docs/R2O_CI.md. The upstream threat model remains relevant but does not
replace the fork-specific qualification gates.
