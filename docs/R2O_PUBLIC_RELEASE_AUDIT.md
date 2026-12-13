# Correction 13 — maintainer public-release audit and evidence handoff

This is a mandatory release gate, not a statement that the repository has
passed a full history scan or a binary distribution audit. Run on an
authorized isolated Linux host as an unprivileged operator, with trusted
GitHub access, sufficient disk, and independently approved versions/digests
of the scanning tools. No production services, GPUs or root access are
needed for the source/history audit. Keep the working directory and all
raw output private. Do not post findings to GitHub issues, CI artifacts or
public reports. Never install scanners from an unreviewed curl-to-shell
command, push changes, rewrite history, move tags or publish releases
without explicit owner authorization.

## Optional early hosted screening (Phase 18)

The main-only R2O preliminary source audit in GitHub Actions can run
without local GPUs or the operator's workstation. It checks the pinned
scanner archive digest, local Git integrity, reachable-history matches
and exact candidate-tree blob matches. The counts-only report is tied
to a specific commit/tree and local ref-inventory digest. Origin counts
compare candidate path/blob/mode to the pinned upstream base and historical
commit reachability to that base. They are triage priorities, not a waiver
or a credential-validity verdict. Private-repository runs additionally
provide commit/blob/rule/line locators for fork differences, not names,
matched text, credentials or hashes of matched strings. Use the locators
only for authorized private review; do not publish the locator artifact.
Public runs omit them. It is deliberately
not the final full-history gate or an SBOM. It does not establish coverage
of hidden/deleted/server-side refs, historical release assets, LFS payloads,
archives, binary data, scanner-rule exclusions or all infrastructure
identifiers. SPDX-header observation is not legal classification.
A TRIAGE_REQUIRED report needs authorized private reproduction and review;
a NO_MATCHES_OBSERVED report still requires all the steps below.
Do not copy raw scan findings into a public issue or CI artifact.

## Public-repository continuation policy (2026-12-13)

The repository remains public while qualification continues. Visibility is
not release approval. Current main is a qualification candidate; keep
unqualified release binaries unpublished and do not weaken installation,
signing, CI or hardware qualification gates to accommodate the schedule.

- Treat public-repository Actions logs, summaries, artifacts and attachments
  as potentially public, including retained artifacts from earlier private
  runs. Never publish private locator reports, catalogs, raw scanner output,
  package archives or local infrastructure information.
- Review retained historical artifacts and logs with the authorized owner
  account. Preserve necessary evidence in access-controlled storage, verify
  its digest, inspect it offline, and remove inappropriate hosted copies
  only after owner disposition and verified preservation. Do not delete
  source refs, releases or history as a substitute for this review. Revoke
  or rotate any exposed credentials promptly and assess prior exposure.
- Private-only research, independent evidence and historical-asset jobs
  remain fail-closed while the repository is public. Do not simply remove
  their visibility guards or publish their existing raw reports. Continue
  them in an isolated authorized CPU environment with private evidence
  storage. New public research workflows must validate inputs, avoid private
  artifact ingestion and export only explicitly allowlisted sanitized
  results. Public CPU regression and counts-only source checks can continue
  under their existing reviewed policies.
- Preserve full-history, provenance, exact binary, SBOM, governance and
  physical qualification gates. Review new commits and public outputs
  before sharing them; release approval remains a separate decision.

## 1. Pin the candidate and inventory all accessible refs

Obtain the reviewed source commit/tree from the maintainer, independently
of the clone. Scan a fresh authenticated full mirror of the
repository (not a shallow/partial/shared checkout). Use the existing
authorized CLI login without printing its token.

```bash
set -euo pipefail
umask 077
: "${REVIEWED_R2O_COMMIT:?Set the reviewed full source commit}"
: "${REVIEWED_R2O_TREE:?Set the reviewed full source tree}"
AUDIT=$(mktemp -d /tmp/r2o-release-audit.XXXXXXXX)
REPO=FaisalBiyari/vLLM-R2O
gh repo clone "$REPO" "$AUDIT/repository.git" -- --mirror
MIRROR="$AUDIT/repository.git"
test "$(git -C "$MIRROR" rev-parse --is-shallow-repository)" = false
test ! -e "$MIRROR/objects/info/alternates"
if git -C "$MIRROR" config --get-regexp '^(extensions\.partialclone|remote\..*\.promisor)$'; then
    echo 'Partial/promisor clone is not acceptable' >&2
    exit 1
fi
git -C "$MIRROR" fsck --full --no-reflogs >"$AUDIT/fsck.txt" 2>&1
test "$(git -C "$MIRROR" rev-parse "$REVIEWED_R2O_COMMIT^{commit}")" = "$REVIEWED_R2O_COMMIT"
test "$(git -C "$MIRROR" rev-parse "$REVIEWED_R2O_COMMIT^{tree}")" = "$REVIEWED_R2O_TREE"
git -C "$MIRROR" for-each-ref --format='%(refname) %(objectname) %(*objectname)' >"$AUDIT/refs.txt"
git -C "$MIRROR" rev-list --objects --all >"$AUDIT/reachable-objects.txt"
git -C "$MIRROR" rev-list --count --all >"$AUDIT/commit-count.txt"
git -C "$MIRROR" worktree add --detach "$AUDIT/source" "$REVIEWED_R2O_COMMIT"
```

Confirm the mirror covers every advertised branch and tag, including
annotated tag targets and stale automation branches. Review accessible PR
refs and GitHub-side records separately. A local mirror does not prove that
all server-side unreachable objects, deleted refs, forks, cached views,
attachments or retained workflow logs have been erased. Where an actual
credential is found, rotate/revoke it first and assess exposure before
coordinating any history remediation and GitHub support requirements.
Never force-push or delete a ref solely to obtain a passing scan.

## 2. Full-history secret and tracked-tree privacy scans

Use a reviewed, independently obtained Gitleaks binary and trusted ruleset.
Record the binary digest, version, configuration digest and invocation.
Review scanner help for the approved version; use the equivalent of the
following modern CLI. Do not use repository-controlled exclusions or
baselines that can hide findings. Keep the private reports and logs outside
the checkout; run from the private audit directory with explicit trusted
config and an empty independently controlled ignore file. Ignore inline
repository allow comments; review all exclusions in the trusted ruleset.
The default scanner limits may skip oversized or nested archive data;
record applicable scan limits and separately inspect those objects.

```bash
: "${TRUSTED_GITLEAKS_CONFIG:?Set a reviewed scanner configuration}"
cd "$AUDIT"
gitleaks version >"$AUDIT/gitleaks-version.txt"
gitleaks git --help >"$AUDIT/gitleaks-git-help.txt"
sha256sum "$TRUSTED_GITLEAKS_CONFIG" >"$AUDIT/gitleaks-config.sha256"
: >"$AUDIT/empty.ignore"
set +e
gitleaks git "$MIRROR" --log-opts='--all --full-history -m' \
  --config "$TRUSTED_GITLEAKS_CONFIG" --gitleaks-ignore-path "$AUDIT/empty.ignore" \
  --ignore-gitleaks-allow \
  --redact=100 --exit-code=10 --report-format=json \
  --report-path "$AUDIT/history-secrets.json" >"$AUDIT/history-scan.log" 2>&1
HISTORY_RC=$?
gitleaks dir "$AUDIT/source" \
  --config "$TRUSTED_GITLEAKS_CONFIG" --gitleaks-ignore-path "$AUDIT/empty.ignore" \
  --ignore-gitleaks-allow \
  --redact=100 --exit-code=10 --report-format=json \
  --report-path "$AUDIT/tree-secrets.json" >"$AUDIT/tree-scan.log" 2>&1
TREE_RC=$?
set -e
printf 'history=%s\ntracked_tree=%s\n' "$HISTORY_RC" "$TREE_RC" >"$AUDIT/scan-exits.txt"
```

Exit 0 means no findings under that invocation, 10 means findings, other
nonzero values mean a tool/error condition; verify this against the approved
tool version. Missing reports, unscanned refs, scanner errors and findings
without documented human disposition are NOT PASS. Do not suppress
nonzero exits or treat a regex check as proof of no secrets. Triage every
finding privately, including test placeholders, entropy false positives,
merge changes, former credentials and real keys. Include commit/path and
rule identifiers in the private evidence only; do not include secret values.

Separately inspect source and history for infrastructure/privacy details
that generic secret scanners miss: non-public IPs and URLs, actual host
names, users and personal paths, private model IDs, mounted storage
locations, prompts, tokens in URLs, SSH configs, certificates/key material,
logs, benchmark inputs, private deployment settings, screenshots and
metadata. Add lab-specific terms using a private pattern file (not committed
or shared publicly). Examples of supplemental current-tree triage:

```bash
set +e
git -C "$MIRROR" grep -I -n -E \
  -e '(^|[^0-9.])(10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3})([^0-9.]|$)' \
  -e '/(home|Users)/[^/[:space:]]+' -e 'BEGIN ([A-Z ]+ )?PRIVATE KEY' \
  "$REVIEWED_R2O_COMMIT" -- >"$AUDIT/privacy-triage.txt"
PRIVACY_RC=$?
set -e
test "$PRIVACY_RC" -le 1
```

The grep output contains raw lines; never paste it into a report or chat.
The regex intentionally matches fixtures and examples; assess each hit.
Extend the review to every reachable history revision (including archived
patches and all other refs) with approved history-aware privacy tooling and
private patterns. Inspect file names and binary contents/metadata separately.
Ignore rules only reduce accidental staging; they do not erase tracked data
or prevent forced staging. Remove verified sensitive current-tree content,
but understand that a new commit does not remove the old history.

## 3. Source licenses and exact dependency/binary SBOMs

Use the provenance table in [R2O_THIRD_PARTY.md](R2O_THIRD_PARTY.md).
For every added/modified source path, including historical patch files,
review origin, exact original revision or artifact hash, license expression,
copyright, modified-file notices and distribution requirements. Compare
against the pinned upstream tree and original external sources; trace the
RDNA GPTQ/ExLlamaV2/GPTQ-for-LLaMa and QuickReduce lineage where the precise
import origin remains unconfirmed. Review inherited third-party code,
model/example data, documentation, fonts/images and build inputs too.
Identify missing or incompatible notices and resolve them before publishing.

Produce separate machine-readable SBOMs for the reviewed source checkout,
the approved complete dependency wheelhouse, the exact built vLLM wheel,
the separate ALU wheel, the optional QuickReduce native module and any
actually distributed native dependencies. Generate an installed-runtime
SBOM from the isolated verified environment after Correction 14; include
build and runtime dependency lists with exact versions, package URLs (purls)
where supported, hashes, license expressions and dependency relationships.
Use reviewed Syft (CycloneDX JSON or SPDX JSON), a source license scanner
(e.g. ScanCode), package metadata/lock reconciliation and manual review.
Example (confirm CLI options against approved versions):

```bash
syft version >"$AUDIT/syft-version.txt"
syft scan "dir:$AUDIT/source" -o "cyclonedx-json=$AUDIT/source.cdx.json"
# Later, after approved lock and exact fresh build:
# syft scan "dir:$APPROVED_WHEELHOUSE" -o "cyclonedx-json=$AUDIT/wheelhouse.cdx.json"
# syft scan "dir:$QUALIFIED_VENV" -o "cyclonedx-json=$AUDIT/runtime.cdx.json"
```

A directory or wheel catalog alone is not a complete dependency graph.
Audit each wheel/sdist archive in an isolated directory without executing
it; reject unsafe archive paths or members. Reconcile every distribution
and digest with the approved dependency lock, METADATA/RECORD, build logs,
native binaries, and declared build/runtime inputs. Inspect ELF headers,
dynamic NEEDED entries, RPATH/RUNPATH and debug strings using trusted
read-only tools such as readelf; do not execute untrusted binaries or use
ldd on untrusted objects. Account for static libraries and generated code
from the actual linker/build manifests; identify license/redistribution
conditions and necessary license text/source offers. Verify notices inside
the actual wheel and sdist (or explicitly do not distribute an sdist).
Do not include private filesystem paths or repository URLs containing
credentials in a public SBOM. Review and hash the sanitized final SBOMs.

The approved dependency lock and fresh binary artifacts do not yet exist
at the source-level review. Mark their SBOM and redistribution checks
NOT RUN until Correction 14 supplies the exact artifacts. Do not invent
dependency versions, hashes, package licenses or a complete SBOM.

## 4. Historical releases, refs and hosted content

Review all release notes, attached assets, source archives, tags and
associated commits, not only main. At the source-level review, v0.12.0
is an unpublished draft with a historical ALU wheel, vLLM wheel and
SHA256SUMS.txt; v0.6.3 is a published release within the private repository
without attached assets. Neither qualifies the corrected candidate.

The historical tag inventory included legacy-v0.30-generation, r2o-v0.12.0,
v0.12.0 and v0.6.3. The two annotated 0.12.0 tags peel to different commits:
r2o-v0.12.0 to 6563ecee1a2644009a1a5e5324010bae92dae694, and v0.12.0 to
43a0dfc7858255116dc0988d7a2e531b0aab18ea. GitHub did not report either
annotated tag signature as verified. Record both historical identities and
review their separate trees; do not treat them as interchangeable release
sources or silently move either tag.

The historical draft describes obsolete default optimization and install
behavior. Keep it unpublished and unchanged; do not advertise its wheels.
Before changing repository visibility, obtain owner disposition for every
historical release and ref (retain only with verified safe contents and
clear historical status; otherwise archive privately/remediate with explicit
approval). A draft is not proof of safe bytes, and an older published
release may become publicly visible when repository visibility changes.

Download exact historical assets on the authorized host into the private
audit directory (e.g. gh release download with the exact tag). Verify
GitHub's reported SHA-256 and the independently reviewed historical
manifest against downloaded bytes. Inspect archive names, notices,
METADATA/RECORD, binary debug strings and embedded data without installing
or executing historical packages. Record verified digest, source tag,
asset ID and disposition. Inspect all historical refs, issue/PR text and
attachments, Actions logs/artifacts, wiki, pages, releases, deployment
metadata and external integrations that could become public. Delete or
remediate nothing without the owner's informed approval.

## 5. Administrative gates

Follow [R2O_REPOSITORY_GOVERNANCE.md](R2O_REPOSITORY_GOVERNANCE.md).
Record actual settings from the owner's authenticated session; do not
assume that CODEOWNERS, read-only workflow tokens or a disabled source
configuration enforce access control. Retain owner direct commits as
authorized while preventing unauthorized modification. Verify permissions,
apps, runners, secret policies, fork approvals, protected refs, private
vulnerability reporting, and the status of old automation branches.
Do not include credential values, key bodies or raw API responses in the
return report. Do not enable public access to test rulesets.

## 6. Return a private evidence report

Provide a sanitized Markdown report named
R2O_Correction_13_Public_Release_Audit.md with exact reviewed commit/tree,
base commit, ref/commit counts, scan tool versions/digests/configuration
and coverage, finding counts by category and reviewed dispositions,
source provenance/license inventory, SBOM and artifact SHA-256 inventory,
historical refs/releases disposition, administrative settings verdict,
remaining blockers, and PASS/FAIL/NOT RUN per gate. Keep underlying reports,
private pattern file, old asset copies and raw evidence securely offline.
Review again after every source/ref/asset change and run on the final
immutable candidate; passing a previous commit is not publication approval.
The repository remains public by owner decision. Do not publish new
qualified release artifacts or claim release readiness until the owner
has accepted all Correction 12–15 gates.

### Targeted preliminary review (Phase 18)

The private hosted scan of 5707a50917499559eda5357869bc8852fa752752
reported 55 current-tree and 121 history matches. Six findings in
modified/new current-tree paths were reviewed against exact upstream
lines; all six were noncredential Buildkite step identifiers. All 38
history findings outside the pinned base were in one imported root
snapshot; targeted review identified CI step identifiers, test fixtures,
code expressions and a documented local authentication example. No
R2O-specific credential was identified in that targeted review. These
observations are not a complete secret or privacy disposition: review
the inherited findings, complete mirror/ref and historical-asset scan,
private infrastructure details and actual candidate anew. No scanner
rules or findings were suppressed. Private locator-containing logs and
artifacts must be retained privately or removed from hosted history
before any public visibility change, subject to the owner's review.


### Hosted preliminary source catalog and privacy triage

The main-only R2O preliminary source catalog workflow downloads the fixed
Syft 1.57.2 Linux amd64 archive and verifies its pinned publisher SHA-256
before checkout. It materializes and verifies the exact candidate Git
blobs as inert data, compares path/mode/blob identities with the pinned
upstream tree, and catalogs the source with explicit no-enrichment and
no-unpinned-version-guess settings. Its counts-only summary records the
CycloneDX catalog digest, component count, observed versions/license fields,
candidate tree and textual privacy-indicator counts, not raw matches.
The binary-prefix-skipped count explicitly excludes those files from the
text scan. The source catalog is not a complete installed dependency graph,
binary SBOM, history privacy scan, independent supplier attestation or
license conclusion.

Only while GitHub reports the repository is private does the workflow
retain the actual preliminary CycloneDX source catalog and changed-path
review (paths, source identities, SPDX-marker observations and numeric
privacy locators; no matched text). Keep these artifacts private and
review/remove them before changing visibility. They are not public
release assets. Never treat SPDX marker absence or presence alone as a
license verdict. The final independent license/provenance, full-history,
historical asset and exact wheelhouse/runtime SBOM gates remain required.


#### First source catalog observation and targeted privacy disposition

Hosted run 48495574200 reviewed revision
7c3f190b1cb66cbf212ccd785c882cd5c79ebcf3 (tree
0b51e5db78a5b33e4bbb67996636c3951dcb0dac). Syft 1.57.2 produced a
CycloneDX 1.7 source catalog of 642 components (636 with observed
versions), 457 dependency records and no observed component license
fields. This is a source catalog, not a license-complete or installed
dependency SBOM.

The verified private catalog archive contained 9,301 tracked blobs and
303 modified/added paths. All 17 textual privacy category/line matches
in changed paths were individually inspected: six inherited CI test
lines and one inherited code expression matched the exact upstream
lines; the remaining ten matches were synthetic regression fixtures or
the scanner's own pattern definitions. No private lab infrastructure
or credential was identified in those 17 matches. Do not suppress those
rules, carry the disposition over to changed blobs, or infer that
unchanged upstream content, binary files, filenames, full history and
historical assets are clear. Ninety-four NUL-prefix files were excluded
from the textual scan and still require binary review.

Of the 174 modified/added paths without an observed SPDX marker, 48
are the exact reviewed 47-file Triton vendor inventory and its original
LICENSE. The source catalog now reconciles those blobs and modes against
the pinned, previously reviewed manifest and separately counts other
modified and added paths without markers. Do not add or change vendor
headers simply to reduce the count. Review the remaining sources,
configuration, documentation and patch archives by provenance and
applicable license obligations. No category is an automatic legal pass.


### Private historical asset and binary screening

The private-main-only historical artifact review workflow obtains only the
three observed v0.12.0 draft assets by fixed asset ID, with a read-only
GitHub token scoped to the download step. It verifies their exact API
digests and the historical SHA256SUMS manifest before inert inspection.
It does not install or execute any wheel, publish a release, or copy wheel
bytes into an Actions artifact. If draft asset access is denied, do not
grant a write token to bypass it: use the authorized owner download plan.

For current tracked binaries, inspect NUL-prefix and common binary/archive
extensions and large blobs, compare their Git identity to pinned upstream,
and record magic and supplemental raw printable-string indicator counts.
Historical wheels receive a current wheel-policy check and safe archive
inspection, notice inventory, ELF identity and readelf NEEDED/RPATH counts.
No raw strings or ELF dynamic table contents are printed; path/member
review data are retained privately for seven days. This is not complete
format-specific metadata, recursive archive, native dependency, license,
ABI or privacy qualification. Never publish the private review artifact.


Hosted run 48503703997 returned HTTP 403 during the read-only download
of draft assets. The workflow now records that condition as
HISTORICAL_ASSET_DOWNLOAD_BLOCKED while completing tracked binary triage.
A successful tracked-binary report is not a successful draft-asset audit.
The owner must obtain the exact approved archive copies with their own
authorized access, without expanding the Actions token or publishing the draft.
