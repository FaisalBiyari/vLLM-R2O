# Prequalification research — dependency conflict and performance comparison

Status: source-level investigation only. No release approval, installed
runtime, GPU measurement, supplier attestation or complete dependency lock.
The ordered execution plan remains R2O_FINAL_QUALIFICATION.md.

## 1. Observed artifacts

Hosted publisher inventory run 48489931408 and bounded archive inspection
run 48490605234 (commit ea851416cf31da166b552f0ce81f7a7943b56ed6)
examined the exact historical pin set on separate official AMD/TheRock,
AMD framework and PyPI indexes. The latter downloaded and validated ten
wheels' identity, WHEEL, metadata and RECORD, and inspected the ROCm
selector sdist without extraction to a live environment or code execution.
Retain the report, not an unreviewed lock: artifact 16373628952,
SHA-256 c8b913c0ace4162147a842767c0944a6ccfd81d2db553ea9097af1e9e5c38858.
This is historical publisher evidence, not final-candidate CI.

Actual Torch METADATA requires
`triton==3.8.0+git669b31ac.rocm10.1.0`, whereas the current installer pin
is `3.8.0+git669b31ac.rocm10.0.0`. The matching source revision does not
establish binary equivalence. Torch/Vision device-gfx1030 extras respectively
require amd-torch-device-gfx1030==2.13.0+rocm10.1.0 and
amd-torchvision-device-gfx1030==0.28.0+rocm10.1.0. Both also require
rocm-bootstrap without a version specifier. The selector source requires
the exact 10.1.0 SDK core, libraries, devel and selected target device.
Its observed sdist SHA-256 is
e6616e62ebd1324031681e6e59349d46ee4f143a8d8f4f901a91c35c993041fc.
The selector must be independently reviewed and built as described in
R2O_RELEASE_BUILD_HANDOFF.md; that digest is not a wheel hash.

The supplemental publisher probe observes only explicit candidates:
the two required gfx1030 extras; bootstrap 0.1.0/0.2.0/0.3.0; both
Triton builds; and TorchAudio 2.11.0.2+rocm10.1.0 as a comparator to the
historical 2.11.0+rocm10.1.0 pin. A candidate not found, over budget or
rejected is unresolved. Every report remains NOT_APPROVED. No alternative
is a silent substitute. If both Triton wheels pass RECORD inspection,
their Python and native member inventories provide a static comparison,
not an import, compiler or ABI test. Identical RECORD inventory hashes
only establish the selected member identities, not full-wheel equality.

## 2. Make the dependency decision before candidate freeze

1. Independently review publisher provenance and exact bytes. Build the
   selector in a disposable, network-restricted CPython 3.12 environment
   targeting gfx1030. Resolve all required extras and transitive wheels
   including the appropriate bootstrap. Retain all wheel hashes and
   license/build origin records. Do not execute unreviewed package code.
2. Prepare separate, isolated research environments A and B on identical
   physical W6800X hardware, with identical reviewed source and approved
   dependencies except the compiler under comparison. A retains historical
   Triton 10.0 with the precise Torch requirement exception only if the
   maintainer explicitly approves that research configuration. B uses
   Torch-required Triton 10.1. Do not edit installed METADATA, bypass pip
   checks or change the public installer policy to force either case.
   A separately reviewed research-only build/lock procedure may be needed
   for B because the current production lock validator intentionally
   rejects alternate pins. Repeat any TorchAudio comparison separately,
   not simultaneously with the compiler comparison.
3. Verify actual loaded package/native bytes, compiler and HIP versions,
   wheel origins and dependency metadata, import/ABI and independent
   numerical references. A real runtime failure or unsupported kernel
   blocks that configuration; do not waive it to collect speed numbers.
4. Run the gfx1030-core, gfx1030-triton, runtime-policy and architecture-model
   profiles against each exact research build using the same local model
   revision and masks. Use the same correctness tolerances as the final
   qualification plan. Cover all six scoped GDN tuning requests, dense
   and packed cases, eager/graph replay and safe fallback. Check kernel
   trace/dispatch rather than inferring performance from configuration.
5. Compare paired prefill and decode workloads, consistent with the
   final qualification benchmark rules, holding model, dtype,
   quantization, TP, context lengths, concurrency, GPU placement, clocks,
   thermals, warm-up, graph mode, sampler and output lengths constant.
   Capture TTFT, prefill tokens/s, decode tokens/s, aggregate throughput,
   P95 latency, peak memory, stability and correctness. Test TP1/2/4
   where physically available and supported; retain raw trials and
   report medians and variation. Do not enable optional graph GPTQ,
   QuickReduce or ALU merely to improve the score. Compare optional
   scopes separately after core qualification.
6. Prefer the metadata-compatible compiler only if the actual measured
   results, compatibility and correctness support the change. If the
   historical compiler is necessary, document and independently approve
   the exact narrow exception and supporting qualification. Resolve
   TorchAudio separately. Any changed pin or policy must be reviewed,
   committed with tests and a complete approved lock, then all final
   candidate-specific qualification rerun. Research results cannot be
   relabeled to satisfy final release gates.

## 3. Bound future optimization research

After a safe baseline, prioritize profile-guided investigation of wave32
skinny GEMM, GDN tuning, attention dispatch and collective overhead.
Collect per-kernel traces and rank agreement on real devices; separate
prefill from decode and communication from compute. Do not port RDNA2
kernels to gfx90a by architecture spoofing or infer speedup on MI250.
Keep stock upstream and corrected baseline comparisons on their
independently reviewed artifact identities. New performance changes
require their own differential correctness and regression evidence.

The owner retains control of scope, exact dependency approvals, signed
release inventory and publication. See R2O_PUBLIC_RELEASE_AUDIT.md for
the outstanding full privacy, provenance, licensing and SBOM reviews.


## 4. Hosted metadata-only dependency closure

The publisher inventory workflow now also attempts a bounded dependency
resolution against the exact candidate source requirements and inspected
vendor metadata, including the requested gfx1030 extras. PyPI discovery
uses the JSON Simple API and target-compatible non-yanked wheel filenames.
Stable versions are the default; pre-releases enter the candidate set only
when an active requirement explicitly admits them. The initial hosted
research run exposed an exact OpenTelemetry instrumentation beta constraint;
this is why the resolver must retain explicitly requestable beta artifacts.
It checks SHA-256 of file-specific metadata sidecars when
available; a bounded full archive/RECORD probe is the fallback. It does not
install, build, import or execute any candidate package. It uses the
resolver bundled with Ubuntu's signed pip package, not a package downloaded
from an unreviewed Python index.

There are three distinct outcomes: the strict historical conflict check;
the Torch-required compiler research graph; and the historical compiler
graph with an explicitly simulated, exact Torch requirement exception.
The simulated exception never changes an installer pin or package metadata
and cannot approve a production waiver. Bootstrap 0.3.0 is a deterministic
research choice among the three inspected candidates, not a production
selection. A resolved graph is then checked by the independent existing
dependency metadata checker. Vendor names cannot fall back to PyPI.
The source selector is represented by its inspected PKG-INFO; no selector
wheel has been built. A graph report records the target marker environment,
per-file origins and observed vs. index-only digests, selected extras,
source report digests and explicit blocking outcomes. Unavailable metadata,
missing candidates, incompatibilities, or exhausted search budgets do not
establish impossibility of a solution outside the bounded research catalog.

All results are NOT_APPROVED, even if a graph is complete. The report is
not in the installation lock schema and must never be renamed into a lock.
The complete actual wheelhouse, supplier approval, selector build,
target-host marker/tag validation, full dependency closure and A/B GPU
qualification remain mandatory.


## 5. Candidate graph comparison and advisory screening

The hosted workflow now emits r2o-dependency-screen.json. It validates the
research report identities and compares the two resolved inventories by
exact artifact, version, metadata and selected extras. Only if both
complete graphs differ solely at Triton is the graph-level A/B comparison
isolated to that package. Native runtime equivalence still requires
physical qualification. If either graph is blocked, the report explicitly
marks the comparison blocked.

The report also queries the OSV querybatch API for public publisher
package/version identities (including the fixed observed publisher subset
when either graph is unresolved). Local vendor versions are queried
exactly and with a separately identified public-version comparator.
Do not interpret the latter as a verdict on vendor-patched binaries.
Requests contain no repository IDs, paths, hashes or private packages;
the reviewed public publisher graph is the input. The scanner bounds
requests and response size, handles pagination, reports advisory IDs and
flags incomplete responses. Review advisories individually, including
aliases, withdrawn records, vendor applicability and remediation; no
match is not proof of safety. No automatic pin change, exception or
approval is produced. Complete approved-lock, native/OS and release
artifact vulnerability audits remain mandatory.


## 6. Static optimization review: candidate opportunities, not speed claims

The exact RDNA2 wide-prefill and segmented-decode launch tunings previously
had broader device predicates than intended: the prefill gate checked only
ROCm, and the decode gate used capability 103 on the default device.
The local predicates now use the exact effective gfx1030 architecture of
the query tensor's device. Existing launch values, the large-head ROCm
LDS safety clamp and native arithmetic are unchanged. Do not count this
scope correction as a performance improvement until physically measured.

Prioritized experiments after clean installation, baseline numerical
qualification and the paired Triton A/B comparison:

| Area | Source observation and experiment | Required safeguard |
| --- | --- | --- |
| GPTQ decode/prefill | rdna2_w4a16 dispatch uses fixed M/K/N cutovers (M=32/256, K=4096, N=3072); sweep rank-local shapes immediately around cutovers and group sizes, compare both native paths and ExLlama | Keep FP16 GPTQv1/ABI2 eligibility, compare FP32 references, no widening of graph support |
| Skinny GEMM / MTP | LLMM1 rereads weights for each stacked row; wvSplitK shares loads but larger batches can spill or require extra concatenation. Sweep M=1-25 and boundary shapes, record bandwidth, launch count, and occupancy | Measure actual rank-local weight layouts; preserve FP32 accumulation and existing enable gates; verify CU count is selected for the actual tensor device rather than assuming device zero |
| Unified attention | Sweep wide-prefill query blocks, head size, GQA and sequence lengths; segmented decode waves-per-EU=4 applies only to the existing narrow gfx1030 case | Verify selected kernel, causal/window/batch cases, no architecture override or weakening of LDS limits |
| Split-KV scratch | Optional intermediate buffers allow reuse, but default allocation is per call. FP32 intermediate storage alone is roughly 4*B*H*S*(D+1) bytes for batch B, query heads H, splits S, dimension D | Test per-runner and per-stream/capture ownership, concurrent requests, overlapping graph replay and lifetime; no global shared scratch |
| GDN/Triton | Measure first-compilation time versus warm dispatch, selector hit/eviction rate, packed versus dense cases, and actual launch configuration under both compilers | Keep bounded cache, exact compiler identity, first valid compile and no retry after a real launch |
| Collectives | Measure rank-local contiguous/alignment copies and out-of-place RCCL buffers separately from fabric latency; sweep message size and TP on physically verified topology | QR only in already-qualified scope, no gfx90a QR, no in-place mutation or unsafe collective re-enable; preserve deterministic ordering |

Use actual rank-local tensor shapes from model traces, not assumed global
model sizes. Record device ordinal/architecture, GPU clocks, thermal and
power state, graph/eager mode, kernel names, allocation counts, peak VRAM,
TTFT, ITL, throughput, and at least five paired repetitions. Separate
gfx1030 and gfx90a results; do not attribute MI250 speed to RDNA2 kernels.
Do not change tuning cutovers, scratch ownership or routing merely on the
basis of this static analysis. The earlier numerical/performance gate
and independent artifact identity requirements remain mandatory.


## 7. Observed closure and advisory results (10 December 2026)

Run 48502608521 resolved both research scenarios to 227 distributions
after excluding one historical shellingham wheel with an invalid
Requires-Python specifier (rather than accepting malformed metadata).
Run 48502898393 independently compared the graphs and screened their
public dependency identities. In that report, 226 selected artifact
identities are equal; only the Triton artifact differs. Per graph, 13
wheels had actual archive/RECORD inspection, 213 had hash-checked
publisher metadata sidecars, and one was the inspected ROCm selector
sdist, not a wheel. The strict historical graph remains incompatible
without the precisely simulated exception. The compatible research graph
does not authorize an installer pin change.

Preserve the original report artifact 16382421032, SHA-256
9a3692914aaba6693b023977dfa699a177fd2d22a97172a2cb4c8ddb71b2cb3e.
All 238 OSV queries completed in that run. One queried package version,
setuptools 79.0.1 (common to both graphs), matched three advisory IDs.
The reviewed records describe two distinct issues:

- GHSA-h35f-9h28-mq5c / CVE-2026-59890 / PYSEC-2026-3447: source archive
  exclusion matching on normalization-preserving file systems; upstream
  reports 83.0.0 as patched. See
  https://github.com/advisories/GHSA-h35f-9h28-mq5c .
- GHSA-xmj3-9gf7-h52w: Windows legacy wheel-to-egg installation path
  escape; upstream reports 84.1.0 as patched. See
  https://github.com/advisories/GHSA-xmj3-9gf7-h52w .

The current qualification is Linux-only with a wheel-only dependency
policy; these reported conditions do not describe the intended runtime
installation. Nevertheless both findings remain REVIEW_REQUIRED, not
waived. Never use the legacy egg installer, build/publish a source archive
from an unreviewed working directory, or assume a manifest exclusion
guarantees privacy. Review the ROCm selector build separately. A move to
a patched setuptools version is outside current upper bounds and needs
an explicit build-compatibility investigation, refreshed dependency
closure, advisory screen, clean wheelhouse verification and full
qualification. Do not simply loosen all upper bounds. Recheck any newer
candidate against current advisories before approving it.

The complete graphs are acquisition/research manifests, not approved
production locks; the 213 sidecar-only archives still require actual
byte verification, and source selector build, supplier/license review,
native/OS advisory coverage, and owner approval remain outstanding.


## 8. Frozen archive acquisition and verification

The private hosted archive workflow retrieves the exact previously observed
closure artifact 16382421032 by its recorded SHA-256. It never silently
re-resolves mutable publisher indexes. Its read-only Actions token is
scoped to retrieval before source checkout. The 213 sidecar-only wheels
(600868222 compressed bytes) are acquired with bounded concurrency from
their exact HTTPS publisher URLs, checked for size and SHA-256, compared
against their raw previously observed METADATA sidecar hashes, and
independently checked by the existing strict wheel/RECORD validator.
No package is installed, built, imported or executed. Any rejection
remains an explicit blocker, not an approved exception. Temporary archive
bytes are removed; only reports are uploaded.

Two acquisition manifests enumerate the same 226 common artifacts and
one distinct compiler artifact each, including the source-only ROCm
selector. They retain exact names, versions, URLs, sizes, hashes, extras
and prior/new evidence status. They are not installation locks and do
not permit historical compiler exceptions. Archive verification does not
establish supplier trust, license clearance, ABI or GPU qualification.
If the previous artifact expires, obtain the exact saved ZIP and use
the tool's --input option; do not substitute an unrelated later report.


## 9. Setuptools remediation research and rejected wheel diagnosis

The frozen graph has setuptools 79.0.1. Current ROCm roots contain three
separate upper bounds (<80, <80.0.0, <81.0.0); generic pyproject build
metadata has a further <81.0.0 bound. Both patched alternatives are
outside these restrictions. The research tool examines exact 83.0.0
and 84.1.0 publisher wheels, including SHA-256, METADATA sidecar and
RECORD, independently tests the strict closure and an explicitly
counterfactual replacement of just the three known ROCm setuptools
root constraints, and screens both alternatives via OSV. No transitive
constraint is replaced and no source requirements or installer
policy are edited. Even a counterfactual metadata pass does not prove
build or runtime compatibility. The setuptools >=82 removal of
pkg_resources warrants source and vendor wheel inspection; lexical
token presence/absence is preliminary triage, not execution evidence.
The tool inspects the exact Torch and both Triton wheel identities,
with bounded inert Python source scans; it does not import them.
Any selected alternative still needs an approved clean build, runtime
numerical tests, a new dependency closure and a refreshed advisory audit.

The rejected torch-c-dlpack-ext 0.1.5 wheel is diagnosed independently
against its exact recorded hash. The report distinguishes actual WHEEL
header values, compatibility tags and RECORD integrity from the strict
policy verdict. No silent repair or publisher metadata modification.


## 10. Native dispatch audit: device and layout identity

Skinny GEMM previously called num_compute_units() with its default
visible ordinal zero even when the owning activation was on another
GPU. Some local predicates also inspected the current device. The
dispatcher now resolves the activation's explicit ordinal for both
effective architecture and cached CU count, with the same architecture
sets and tuning cutovers; gfx950 workspace warmup uses its requested
device. RDNA2 native routes and LLMM1 also check the actual contiguous
view's pointer alignment and int32 element extent before vector loads.
Unsupported offset/layout cases use ordinary linear rather than a
native launch. No HSA override is introduced and no tuning threshold
changes. CPU tests exercise mixed-device metadata and offset layouts;
GPU execution/benchmark qualification remains outstanding.

The inherited MI300-class L3-cache heuristic still consults the first
AMD SMI handle, so its identity and memory-side-cache cap need separate
PCI/UUID mapping review before mixed-device performance claims.


## 2026-12-10: frozen archive verification and setuptools remediation

The original dependency closure artifact 16382421032 was verified by
SHA-256 before use. Hosted runs 48508581259 and 48509192089 downloaded all
213 previously sidecar-only archives (600868222 bytes) and matched every
archive and embedded METADATA hash. Strict verification accepted 212.
The remaining torch-c-dlpack-ext 0.1.5 archive has contradictory
Root-Is-Purelib headers ("true" and "False"), despite verified RECORD
and matching tags. Do not repair publisher bytes or relax the wheel
validator; investigate a compatible publisher-corrected distribution.
Tilelang 0.1.10 depends on this package for Python versions below 3.14.

Both acquisition manifests have 227 entries (226 wheels and one source
selector). Their artifact lists differ only at Triton. 225/226 wheels
in each graph now have strict archive evidence; selector wheel remains
unbuilt. The temporary archive cache was not persisted. Download the
exact reviewed artifact bundle 16384703439 (SHA-256
124f1da3689650e8149009398a84db5c9c6b0084b6efd937276790743f90faf8)
before expiry. Treat the JSON acquisition manifests as research inputs,
not install locks or authorization.

Exact candidate setuptools wheels 83.0.0 and 84.1.0 both passed archive
validation. Fresh OSV returned one advisory ID for 83.0.0 and none for
84.1.0. The currently selected 79.0.1 retains three advisory identifiers.
The three known active ROCm root constraints reject both alternatives.
Replacing precisely those constraints in a counterfactual closure check
leaves both graphs otherwise unchanged; four active transitive parents
accept both candidates. The separate generic pyproject build constraint
also needs review. Static scans found no pkg_resources token in non-vendored
vLLM runtime files, the 2372 Python files of the selected Torch wheel,
or the 140 Python files in each Triton wheel. This is not complete
transitive/runtime/build compatibility proof. Prefer 84.1.0 as a future
isolated research arm, without modifying existing production pins.

The 213-wheel results and setuptools evidence refer to the frozen
dependency graph, not to final source revision qualification. The
additional native source review and upstream candidate plan is in
[R2O_UPSTREAM_PERFORMANCE_REVIEW.md](R2O_UPSTREAM_PERFORMANCE_REVIEW.md).


## 11. Stage 1 continuation: dependency remediation (10 December 2026)

Research run 48541325160 (commit daecd70328323ed9bcba677d671c2bc9ec170065)
inspected exact PyPI archive identities of torch-c-dlpack-ext 0.1.0 through
0.1.5. All six passed RECORD checks, but none passed strict wheel policy.
Direct ELF DT_NEEDED entries in 0.1.2 through 0.1.5 include libc10_cuda.so
and libtorch_cuda.so. Neither entry was observed in 0.1.0 or 0.1.1;
this does not establish compatibility with ROCm or Torch 2.13.
TileLang 0.1.9 through 0.1.16 each still require the extension on the
target Python 3.12 Linux environment. These are counterfactual metadata
checks with the frozen rejected extension, not approval of those graphs.
The 14 alternative public package/version OSV queries returned no matches
at that time. Native/OS advisories remain outside that result.
Artifact 16404090967, SHA-256
2ee278b1dd82bb9cc9ed1ebc6356eae767509dd2a75a439fe8afe785bc24f80b,
contains the original successful research evidence.

### Extension source and FFI compatibility

Review the publisher's 0.1.5 sdist (SHA-256
d06f0357d575d22a168cc77acb9020fc4bae30968ceb6718a055dcbe92bacabe)
against publishing commit dcd07cfe27465287ee5b203b742e85dcfb99606a
in apache/tvm-ffi. The source AOT matrix targets Torch 2.4-2.9, not
our exact Torch 2.13 ROCm 10.1 build. Its extension loader selects a
CUDA filename if torch.cuda.is_available() is true, including on ROCm.
Its build backend can choose ROCm when hardware is visible, but may
select CPU or skip building when it sees a built-in Torch exchange API.
Do not treat an unchanged CPU-only sdist build as ROCm-qualified.
See https://github.com/apache/tvm-ffi/tree/dcd07cfe27465287ee5b203b742e85dcfb99606a/addons/torch_c_dlpack_ext .

The pinned FFI 0.1.11 upstream source has a ROCm JIT fallback, but
the cache filename includes only Torch major/minor and device family,
not the full Torch/ROCm/compiler/source ABI identity. Its disable flag
also disables a Torch stream protocol patch; do not use it as an
unqualified workaround. FFI 0.1.13 upstream adds full Torch version
and C++ ABI hashing; it is a research comparator only. Some newer
TileLang releases constrain FFI below 0.1.13. Verify exact wheel metadata
and compare the actual source before considering any pin changes.
See https://github.com/apache/tvm-ffi/blob/3c35034fd1026011736e19a4e0e1ed0f22058c42/python/tvm_ffi/_optional_torch_c_dlpack.py .
Do not remove TileLang blindly: vLLM's mHC paths use it.

Evaluate two legitimate research approaches: an explicitly ROCm-targeted
source-built extension with a reviewed loader, distinct artifact identity
and validated metadata, or a source-derived ROCm TileLang wheel with
an explicit reviewed dependency policy and qualified FFI fallback.
Neither permits --no-deps installation bypass, publisher wheel editing,
CUDA shim libraries, or relaxed strict wheel checks. Review licensing,
source, compiler, runtime ABI, cache isolation, numerical correctness and
actual performance before approving either.

### Setuptools 84.1.0 migration

Run 48542060140 successfully finished the archive step: 213/213 exact
hashes and metadata hashes, 212 strict passes, and 226/227 distinct wheel
identities completed the bounded lexical/AST scan. The rejected DLPack
wheel was deliberately excluded. Direct pkg_resources imports occur in
pytest 9.2.0, semantic-version 2.10.0, sentry-sdk 3.0.2, supervisor 4.3.0
(one file each), and setuptools 79.0.1 (20 files). No literal dynamic
imports were detected. These are source observations, not proof of
unconditional runtime usage; review guarded imports and exercise the
relevant paths before replacing setuptools. The later reporting step
failed on a duplicate status keyword introduced by the shared scanner.
Preserve this distinction: archive scan evidence is available in the job
log, but the full workflow failed and did not publish a completed report.
The reporting fix retains the scanner's own verdict and adds a regression.

### ROCm selector

Run 48541325160 examined the exact 10.1.0 selector sdist, SHA-256
e6616e62ebd1324031681e6e59349d46ee4f143a8d8f4f901a91c35c993041fc.
It contains 12 Python files, uses setuptools.build_meta without
backend-path, and requires setuptools>=70.2.0. The explicit
ROCM_SDK_TARGET_FAMILY selection is present. Source inspection also
identified subprocess/ctypes usage: do not execute unreviewed build code.
A CPU-only isolated build must use explicit gfx1030 target selection,
exact approved build dependencies and a restricted environment; verify
two independent outputs, WHEEL, RECORD and dependency metadata.
No selector wheel has yet been built or qualified.

The Stage 1 changes remain research-only. No production requirements,
installer checks or compiler pins were changed. No package installation,
source build, native execution or GPU test was performed. Stage 1 remains
open pending complete source/provenance results, migration path review,
approved builds, refreshed closure and native/OS advisory screening.


## 12. Stage 1: source provenance, isolated CPU comparison and selector gate

The final research run from the preceding session, 48542662418 on
cffd822d83e6c43b10e6b08043040f2ab68ac5e0, completed successfully.
Artifact 16405375602, SHA-256
cde06d6bcfa36d5978cedf00752bc3e04a3178f99f1f9f102c4b79084a79ba95,
corroborates exact 0.1.5 extension sdist source identities for the three
reviewed files. It also matched the pinned FFI 0.1.11 loader against
upstream. All six examined extension wheels have the contradictory
Root-Is-Purelib fields. No downgrade or metadata repair is approved.

Run 48553990462 verified both the actual FFI 0.1.11 loader and generator
against the pinned upstream source; 0.1.12 passed strict archive policy.
The pinned 0.1.11 generator uses C++17, whereas upstream 0.1.13 selects
C++20 for Torch 2.13 and includes the full Torch build and C++ ABI in
the cache identity. FFI 0.1.16 also includes the generator source hash.
Upstream source refs:
- https://github.com/apache/tvm-ffi/tree/ff7e3d4f6ece3ffcf48b7111932fd7b6bd77db5d
- https://github.com/apache/tvm-ffi/tree/e2179b2e82d39be91076da07d840720b6e706359

In run 48555003743, the publisher listed 24 FFI 0.1.13 wheels, one
target-compatible wheel and no non-yanked target-compatible wheel or
non-yanked hashed source archive. Exclude it. Investigate the later
post-releases and 0.1.16 against exact metadata, wheel/RECORD, ABI and
upstream provenance. Do not infer post-release source identity from a
nearby tag; post-release tags were not found in the upstream Git API.
The comparison tool now considers these additional research candidates.
TileLang 0.1.12 rejected FFI 0.1.12; TileLang 0.1.10 and 0.1.16 accepted
it in the fixed metadata graph. All still require the unresolved extension.

### CPU-only setuptools migration evidence

The 15-package transitive subset contains the exact frozen packaging,
test and compatibility dependencies, differing only in setuptools
79.0.1 versus 84.1.0. Every wheel was independently hash/metadata
checked. The namespace sandbox preflight failed on the hosted runner.
The fallback is a digest-pinned official Python 3.12.16 slim-trixie
linux/amd64 OCI image:
docker.io/library/python@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217.
This is a research execution fixture, not an approved deployment base;
its OS dependency vulnerabilities remain separately reviewable.
No mutable tag, host execution, GPU, repository/credential mount or
networked package installation is allowed. The guest runs non-root
with capabilities dropped, no-new-privileges and read-only root,
with explicit private input/output mounts and bounded resources.

Both arms passed offline installation, targeted pytest/semantic-version/
Sentry/Supervisor import/use, setuptools-scm/setuptools-rust/wheel
imports, and synthetic setuptools wheel building with strict output
validation. The patched arm additionally verified that pkg_resources
was absent and did not get loaded. Fixture wheel hashes:
- 79.0.1: ae6a07afd4fbbecce86397069173f69ca2877dee967048520d245757c8346611
- 84.1.0: 47f55e59ecc9c0f803dffc89a1f25dc7038a5cd655478394a9ff37c1d71d5afc

This is actual CPU execution evidence for the subset, not the full
vLLM build or native runtime. Do not relax the three ROCm root constraints
or generic pyproject cap before reviewing full build compatibility.

### ROCm selector source build gate

The exact 10.1.0 sdist setup.py SHA-256 matches the independently
reviewed TheRock template at commit
25e6298c067af7184526ae5ef5bf5d3abb1d73f6. Its setup imports generated
_dist_info.py, with explicit ROCM_SDK_TARGET_FAMILY selection. The
source-build probe requires the pinned archive and full inventory, exact
reviewed source templates, literal-only normalization of known generated
target fields, restricted generated setup configuration and an offline
isolated paired build. Run 48555449266 on
2773d430a28f00e0e82d4e9f727af21aa7a40188 passed the CPU subset but found
10 of 12 exact template blobs matched. It refused to execute selector
source. No selector wheel was built. The probe now reports the exact
unmatched public path/blob identities for independent review; never
weaken the comparison solely to produce a wheel.

Preserve research artifact 16410597054 (SHA-256
2d372fb8025dbb3d13a4700ad726910587af0ffc4dce9a4140bffa8149b261e5).
CPU run 48555449217 passed 413 regressions and exact source tree
reproduction on that revision. These are research observations, not
release qualification. The source-built ROCm DLPack extension, full
native build, selector source discrepancies, rebuilt dependency graph,
native/OS screening and physical qualification remain open.


## 13. Stage 1: FFI comparators, reproduced selector, native recipe and closure

On 10 December 2026, CPU run 48556102102 (414 regressions) and
research run 48556102269 on 0eba9283bc7a4753fa0aef45175a583d221e415e
completed. The four candidate FFI versions (0.1.13.post3, 0.1.14.post1,
0.1.15.post2, 0.1.16) all passed strict wheel verification, with no
reported OSV advisory IDs. Each accepted the fixed TileLang 0.1.10
graph and rejected the TileLang 0.1.12 and 0.1.16 alternatives.
Select 0.1.16 for research, not production: exact loader and generator
match e2179b2e82d39be91076da07d840720b6e706359, with full Torch/ABI and
generator cache identity and Torch 2.13 C++20 support.

### Selector source reconciliation and paired build

Both previous mismatched templates match TheRock revision
50dc7263a723e19ebc4a30f41fa9a845857c3869. All twelve static Python
template identities now match. The generated distribution-info file
preserves the exact upstream template and appends reviewed assignments
and target lists, including the meta-package identity assignments from
the pinned packaging generator. It is not an arbitrary editable
normalization. Source archive SHA-256:
e6616e62ebd1324031681e6e59349d46ee4f143a8d8f4f901a91c35c993041fc.
Generated trailer SHA-256:
c3d92bdc8d5063d71e1f9fd0caf7a433f46ec58173fcea9d1be7acf93183e6f4.

Research run 48655925125 on 39d5656b22ef75caa61b7c3ff225949850762492
produced two identical strict-verified wheels under the digest-pinned
offline OCI fixture, with setuptools 84.1.0 and explicit gfx1030 selection:
rocm-10.1.0-py3-none-any.whl, SHA-256
d4bd632c4d6f5fda3179dc684e660516de7ecc71eb6b15e986f20e05084ead38.
Both actual metadata closures passed. The generated wheel metadata differs
from static sdist PKG-INFO; actual active requirements select core,
libraries, devel and device-gfx1030 at 10.1.0. Preserve private report
artifact 16459893944, SHA-256
70950c706d1f0c5d7b86acd592f13374e888f21fc9fc7f7a74af2195e54c2fcb.
The report is not a wheelhouse. The selector bytes were temporary;
the research tool supports explicit private retention on a new run.

### DLPack derivative and provisional graphs

Run 48655384483 prepared the exact licensed source and reviewed
FFI 0.1.16 generator for 0.1.5+r2o.rocm101.torch213. This is a new
source-derived native distribution, not a repaired upstream wheel.
No native compilation or import was performed. The source recipe now
requires exact source-plan, build-input manifest, wheelhouse, installed
distribution set and compiler digest identities. The output verifier
checks real ELF identity, ROCm linkage, WHEEL/RECORD, declared Torch
dependency and source/license identities. Native runtime remains
unqualified. See R2O_STAGE1_NATIVE_BUILD.md.

Both remediated graphs have 227 distributions and 226 actual wheel
identities, with only the DLPack derivative unresolved. The matched
compiler graph passes the provisional metadata comparison; the
historical graph passes solely with the explicit simulated Torch/Triton
exception and fails strict comparison. Both differ only in Triton.
Fresh OSV screening completed all 234 queries, with no returned IDs.
This covers public package identities and version comparators, not
native binaries, operating system dependencies or the private derivative.

The first real vLLM metadata probe reported a ValueError before
successful metadata generation. The source snapshot validator previously
excluded directory ancestors of explicitly selected files; it now
permits only those necessary directory entries. The new probe also
limits installation to the genuine Torch-matched metadata backend
closure, rather than full native compiler/device extras. Controlled
diagnostics distinguish setup, dependency, archive and execution errors.
The synthetic CPU result is not a substitute for the actual setup.py
probe. The full C++/HIP/Rust build, runtime ABI, native/OS screening and
hardware gates remain open. No production requirement was relaxed.


## 14. Stage 1: real-build storage limits and newly disclosed JSON blocker

CPU run 48656961466 on 04cb5063925cc404e43dcf5f2a716b698c55b664
passed 435 tests and exact tree reproduction. Research run 48656961302
reproduced the selector again and independently derived all 35 full
build-input package identities. Both metadata arms installed their 21
package subsets but stopped at real Torch import. No successful actual
vLLM metadata generation was observed. Private report artifact
16462320972, SHA-256
9d6c217ca26bb451529654f273c33b5d3291c3bcb83ddb1a41871ce5d3690aeb.

CPU run 48673388945 on ff836d1e322b77f61ac30ae5cb6f0d9a8b5cd395
passed 440 tests and exact tree reconstruction. Research run
48673388734 strictly verified all 35 native build-input archives;
the unpacked size was 9743379210 bytes. The paired metadata probe's
combined wheel expansion was 5522413669 bytes. Both were blocked
by the previous conservative disk preflight; native compilation
and the corrected real metadata execution did not occur. Private
report artifact 16468828157, SHA-256
e3bf2e848461ae9457a9e6cdb82fc6b7f89904aa0596f805c36b6211bcb47c52.

The hosted tooling now measures one sequential installation arm plus
the largest single-wheel or nested SDK expansion and a reserve. The
full vLLM build manifest remains available, while a smaller exact
host-addon-only closure retains ROCm SDK development/core/libraries
and the explicit device target plus Torch/FFI and required compiler
metadata. No metadata waiver, GPU device exposure, unverified toolchain
or unsafe runner cleanup is permitted. A separately pinned official
Python 3.12.16-trixie amd64 OCI manifest provides the native compiler
fixture: sha256:631acd64e92a5dab57dd4e3bfcb2357b5483647f4eb54bd6a1472a49254214c4.
It is not an approved deployment image. The guest uses standard site
initialization before importing Torch. Any successful derivative must
be reproduced twice from fresh isolated environments; the host
verifies compiler/input/source identities and ELF metadata.

The same run returned four new OSV IDs for orjson 3.13.0:
PYSEC-2026-4403, PYSEC-2026-4404, PYSEC-2026-4405, PYSEC-2026-4406.
CERT/CC VU#691395 (2026-12-08) and the coordinated Trail of Bits/OpenAI
disclosure (2026-12-10) establish a serious unpatched upstream security
problem. There are five disclosed CVEs across the coordinated findings;
do not equate the number of observed OSV IDs with the number of CVEs.
No downgrade or import-hook workaround is approved. The existing
requirements/common.txt root orjson>=3.11.6 must be migrated together
with every active transitive requirement and runtime call site.
Research the standard library json or pydantic_core first; the
temporary meteorjson 3.13.0 fork is a compatibility comparator only,
with promised security maintenance through 2027-05-31. It does not
satisfy orjson distribution requirements by identity. The release
pre-signing consistency gate now rejects orjson and meteorjson-orjson.
No production pin changed. Require exact source/wheel provenance,
correctness/performance checks, transitive migration and fresh
advisory review before removing the gate.

Public references:
https://kb.cert.org/vuls/id/691395
https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/
https://github.com/trailofbits/meteorjson/releases/tag/v3.13.0

The new OS inventory queries exact Debian 13 source package versions
from the digest-pinned research image. The bounded host ELF inventory
maps DT_NEEDED and SONAME observations to exact wheel identities and
records uninspected nested archives or budget-limited native objects.
Neither establishes complete vendor native or target host OS CVE
coverage. Both report-only checks remain research evidence.


## 15. Stage 1: upstream JSON security migration and next native build

Research run 48674515705 on 18e9d984eb85287cb58a542a32813e334e59a40a
completed. Private artifact 16467294778, SHA-256
f2deddd5f1ad31c9cbdc3ab23686b26c8bfc72ad2d229ed78893c4324c4043ae.
The selector wheel reproduced again. Both real Torch 2.13 ROCm imports
passed in the full pinned image; actual metadata generation subsequently
failed in the setup backend, not at Torch import. The new diagnostic
captures only constrained error categories and known source frame
identities. The 21-package host addon closure was independently
verified (9532460370 expanded bytes, nested SDK 3089222884 bytes);
the runner had 8917479424 free bytes versus 13731204049 required.
No native compilation took place. The hosted workflow now chooses
a new private scratch directory on a distinct larger /mnt filesystem
when available, without deleting preinstalled toolchains or user data.
HIP compiler version and ROCm SDK marketing version are independently
recorded; they need not share a numeric prefix.

The same research run inspected 374/474 host ELF objects, observed
80 AMD GPU ELF objects and one unexpanded nested archive. No direct
CUDA DT_NEEDED was observed. The pinned Debian build image contained
469 binary packages, 200 unique source-version query identities,
66 source-version matches and 2182 distinct advisory IDs. These are
raw database matches, not a count of exploitable issues. This image
remains a restricted research fixture; target OS and native-component
advisory/ABI qualification remain separate.

Publisher run 48674515814 confirmed the original frozen metadata
closure and the four orjson advisories. No active incoming orjson
requirement was found in either original dependency graph; the
direct runtime root was orjson>=3.11.6. Upstream vLLM merged its
security migration on 2026-12-10:
https://github.com/vllm-project/vllm/commit/9681182045503daadfba9a0303097e16f40bb8ba
(PR #73410). Ported applicable upstream hunks to the three existing
R2O runtime files, four existing tests and common requirement. The
new upstream logprobs_render.py does not exist in this older R2O
base and was not imported. Removed explicit old test inputs and
replaced only the four generated test lock orjson blocks with
the corresponding upstream meteorjson 3.13.0 hash blocks; this is
not a full regeneration of the unrelated platform locks.

The actual public root now uses meteorjson>=3.13.0,<4. The frozen
comparison tools explicitly reconstruct the old root only for
historical research. The new closures remove orjson only after
checking that no active incoming edge remains and that the exact
candidate passes source/metadata/archive review. No compatibility
shim or private wheel relabeling. The installation and release lock
validators reject orjson and meteorjson-orjson. The target
MeteorJSON 3.13.0 wheel SHA-256 is
2cebda4463266ab9fa4cb7d6131412c4d3f3e99575a324b26e14648a8c7f196d;
its Python loader/stub are compared against exact source revision
bdfa9aea7d3fc5b83f776465f6f19f447631c641. A new isolated CPU
probe exercises JSON parsing, NumPy encoding, the actual API
response function, actual batch response method and full HF3FS
in-process HTTP response path without importing the GPU engine.
This does not establish full serving correctness, throughput,
native source/binary reproducibility or release qualification.
Monitor the MeteorJSON security maintenance deadline of 2027-05-31.
All other production requirements, tuned kernels and the absent
approved production lock remain unchanged.


## 16. Stage 1: actual setup and JSON CPU follow-up (2026-12-11)

Hosted run 48820714236 at c93cd218037d07b491f4c530766800c8db7f5f5b
passed 472 CPU regressions, exact tree reproduction and evidence export.
Research run 48820714192 at that same revision completed; all 213 frozen
archives were hash/sidecar verified, with 212 passing strict wheel policy.
The malformed publisher DLPack wheel remains rejected.

Both actual vLLM setup trials (setuptools 79.0.1 and 84.1.0) reached
METADATA_WRITTEN after the source-only environment policy fix. The host
reader rejected the output directory layout. The exact upstream
setuptools v79.0.1 and v84.1.0 build_meta.py implementations explicitly
invoke dist_info --keep-egg-info, then return the dist-info basename.
The next reader verifies that backend receipt, the exact vLLM research
identity, and at most the matching independently checked egg-info
sibling. Unexpected outputs, path traversal and symlinks remain rejected.
The earlier run did not complete the paired metadata comparison.

MeteorJSON's exact 19-distribution isolated installation passed and all
five behavioural checks passed, covering parsing, NumPy/numeric-key
encoding, actual API and batch response functions, and HF3FS HTTP.
The 28 Rust crate queries and exact yyjson upstream commit query completed
without observed matches. The vendored yyjson.c/h match the orjson
vendoring update 6a2d7a7d66dc3c5698625a7b334c40db459e46ae and orjson
3.13.0 bd00937c5c46ab20eb5d7fe1cfc034b906c4578f; the upstream revision
is 1ea2fb0710ceb2198c1044ab885483f228f76761 (not the 0.12.0 release
tag). The exact upstream-versus-vendored comparison observed 4 additions
and 199 removals in yyjson.c, and 72 removals in yyjson.h. The embedded
MIT notice is present. Native source/binary equivalence, downstream
patch security and the full serving stack remain unqualified.

Both remediated research graphs still contain 227 distributions with
226 wheel identities; DLPack is unresolved. All 234 PyPI identity and
public comparator queries completed without observed matches; the
research OS scan returned 2187 distinct IDs across 66/200 source versions
and is not a deployment security approval. The native attempt was
blocked by a 1170746321-byte disk shortfall. The hosted workflow now
permits fixed-path, guarded reclamation of the unused preinstalled
Android NDK directory, on the disposable runner before source checkout,
as described in R2O_STAGE1_NATIVE_BUILD.md. This is a deliberate narrow
exception to the previous no-preinstalled-toolchain-cleanup approach;
it never applies on a user or self-hosted system. Native capacity,
paired build and regenerated closures still require observed results.
No dependency pin, release lock or runtime qualification has been
approved by this follow-up.


## 17. Stage 1: paired native build and independent evidence (2026-12-11)

Research run 48826650849 at c3124fcfcb0c542491ee261dfa46c76403833245
completed. Private artifact 16546346827, SHA-256
f1ad1716cd7353cb2752924182344829efb7b97e5bf8e7bd71310cb878687d01.
The storage provisioner provided 23407452160 initial scratch bytes;
19528679424 bytes remained after acquiring verified native inputs,
against 13731204049 required. Both independently isolated native builds
succeeded using GCC 14.2.0, Torch 2.13.0+rocm10.1.0, HIP 7.16.26385,
C++11 ABI true, and the exact 21-package input manifest. The
111005-byte derivative wheel reproduced SHA-256
3f03d0b3a0a481c99d403dce3f92648d6c57a3ec4aef8649578279531f229c4e,
and its native library reproduced SHA-256
fcc39b5ef6a8a3b5621a1e8de4e92a901afb5d9fc7eeae983e9df3cda357b095.
Both builds had the same compiler and source-plan identities. The
independent inert inspection observed libtorch_hip and libc10_hip,
no direct CUDA DT_NEEDED, and verified the wheel RECORD and notices.
The malformed original publisher wheel remains rejected. No wheel
binary was exported as an Actions artifact; reports only were retained.

The actual paired vLLM setup metadata probes succeeded with identical
raw METADATA SHA-256
23dd44884c57de450984cbe35b5ae285ff5431b4688220679daeb7e2bf40e32b.
Both remediated graphs have 227/227 artifact identities with no unresolved
rows, only Triton differs; the historical arm still needs the exact
simulated Torch edge exception. 234/234 public package/advisory comparator
queries completed without observed matches. No native CVE coverage or
runtime equivalence is established by this result.

CPU run 48828490246 at 0cd4be86d4fd389b8d11acf31c1974558cff6403
passed 485 tests and exact tree reproduction. Independent evidence
run 48831607621 at d5ef0fbcca0c513beb03f83e8d8e0b482e41839a
validated the authenticated research and frozen input ZIPs against the
historical source revision. All eight gates were consistent. Private
consistency artifact 16546419084, SHA-256
1224799612709aea2fd5434236c232efef127b6420c8e9b4bd4c618b53e74f6f.
The actual default runtime metadata still rejects setuptools 84.1.0
via two existing upper caps and FFI 0.1.16 via the old 0.1.11 pin.
Build/installer pins also require coordinated candidate changes.
The independently verified evidence is not a release approval or an
install lock; the production source pins are unchanged.

The next run additionally performs an explicit isolated CPU runtime
probe of the reproduced derivative, including strict identity, C API
conversion, aliasing and lifetime checks with JIT fallback prohibited.
The result remains separate from paired compilation and GPU/ABI
qualification. See R2O_STAGE1_NATIVE_BUILD.md.


## 18. Stage 1: native CPU exchange path (2026-12-11)

CPU workflow 48832081592 at a3da06e15ebc7d693c5261290a000f00dd26ec5b
passed 491 regression tests and exact tree reproduction.
Research workflow 48832081518 at the same revision completed, with
private artifact 16551425323, SHA-256
e312c2b225dd84ad5361100f9bf90c7e16a367c5deb33a2b353a420e536de92c.
Both native builds again reproduced the earlier exact wheel and library
identities. All eight native CPU checks passed in the second exact
build venv, including the derivative's actual C exchange API, contiguous
FP32, transposed INT64, BF16, zero-copy mutation and lifetime. No JIT
fallback was permitted. No device, deployment ABI or independent full
installation was tested. Both 227-identity graphs remained complete;
234 public identity/comparator queries completed with no matches.
The independent reviewer now binds the CPU runtime receipt to the
native candidate digest and reruns against this exact artifact/revision.
Production dependency pins remain unchanged.
