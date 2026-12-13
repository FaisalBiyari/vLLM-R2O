# R2O Stage 1 native source build (private research only)

Do not use this as an installation or release approval. No GPU is needed
to compile a host-side DLPack addon, but loading, ABI, numerical and
physical qualification still require later testing.

1. Obtain the private frozen closure evidence and exact repository
   revision. Run the isolated Stage 1 research tool with its input,
   source, revision and output parameters, adding
   `--retain-selector-dir /absolute/private/new-selector-directory`.
   Require paired selector builds, source provenance, strict wheel
   verification and identical hashes. Compare the previous selector
   digest in R2O_PREQUALIFICATION_RESEARCH.md; investigate any change.
2. Review `stage1-followup.json`. Use only a complete
   `native_build_inputs` object with status
   NATIVE_BUILD_INPUT_IDENTITIES_RESEARCH_ONLY and no unresolved rows.
   Export that exact object as a private JSON file, record its SHA-256,
   acquire every exact wheel including the retained selector, and
   independently verify all sizes, hashes, metadata and RECORD. Keep
   only listed wheels in the wheelhouse. Do not substitute a candidate.
3. Acquire the exact extension sdist and FFI 0.1.16 wheel plus an
   independently fetched FFI source checkout at the commit pinned by
   tools/r2o_stage1_native.py. Prepare without executing source:

   ```bash
   python3 tools/r2o_stage1_native.py prepare \
       --sdist "$EXT_SDIST" --ffi-wheel "$FFI_WHEEL" \
       --ffi-source "$FFI_SOURCE" --output "$NEW_RECIPE"
   ```

   Review resulting files, licenses and notices. Independently record
   the source plan hash and preserve the exact recipe.
4. Create a disposable, non-root Linux x86_64 CPython 3.12 build guest.
   No network, GPU, credentials, host home, repository or daemon socket.
   Review and record OS/SDK/toolchain identities and compiler binary
   hash. Install only exact manifest wheels offline with
   `--no-index --only-binary=:all: --require-hashes --find-links` and a
   requirements file containing every manifest version, selected extras
   and SHA-256. No `--no-deps`, CUDA shim, HSA override, metadata repair,
   mutable toolchain or unreviewed extra packages. Installed environment
   must match manifest. Use an immutable read-only wheelhouse and
   private writable build/output paths. Builder identity checks
   supplement, not replace, sandbox isolation.
5. Inside the guest, run the generated build script. Variables must
   denote reviewed absolute paths or independently recorded SHA-256
   digests:

   ```bash
   python3 -I "$NEW_RECIPE/build_rocm.py" \
       --source-plan-sha256 "$SOURCE_PLAN_SHA" \
       --build-input-manifest "$INPUT_MANIFEST" \
       --build-input-manifest-sha256 "$INPUT_MANIFEST_SHA" \
       --wheelhouse "$WHEELHOUSE" \
       --compiler "$CXX_PATH" --compiler-sha256 "$CXX_SHA" \
       --rocm-home "$ROCM_HOME_PATH" --output "$NEW_OUTPUT_DIR"
   ```

   The builder uses the pinned ROCm generator, checks precise Torch
   ROCm identity, explicitly links the reviewed HIP Torch libraries and
   inspects resulting ELF. On error, stop and review.
6. Independently verify the built wheel without importing it:

   ```bash
   python3 tools/r2o_stage1_native.py verify \
       --wheel "$BUILT_WHEEL" \
       --plan "$NEW_RECIPE/r2o-source-plan.json" \
       --plan-sha256 "$SOURCE_PLAN_SHA" \
       --build-input-manifest-sha256 "$INPUT_MANIFEST_SHA" \
       --compiler-sha256 "$CXX_SHA"
   ```

   Privately retain verified wheel, manifests, source plan and complete
   toolchain identities. Rebuild from a fresh recipe and investigate
   differing outputs. This artifact remains research-only until both
   dependency graphs are rebuilt with actual metadata, advisory/ABI
   review is complete and physical tests pass. Do not publish this
   wheel or change production pins based on this procedure.


## Hosted CPU runner capacity (December 11, 2026)

Run 48820714192 verified the same 21 native input archives but reached only
12560457728 available bytes after acquisition, against the unchanged
13731204049-byte requirement. The measured deficit was 1170746321 bytes.
No native compiler ran. The earlier private scratch cleanup recovered
substantial space but cannot guarantee a sufficiently large runner.

The private main-only hosted workflow may now reclaim the preinstalled,
unused Android NDK directory before checkout, only on the disposable
GitHub-hosted ubuntu-24.04 image, when the runner's primary filesystem
has less than 24 GiB available. It checks the documented Android SDK
location, canonical path, filesystem identity and absence of mounts at
or below the exact NDK path. It does not delete unrelated preinstalled
tools, Docker images, repository files, or user data. This is not a
command for a user workstation or self-hosted runner. The earlier
private /mnt scratch selection remains available. The research process
must still satisfy the measured per-arm disk budget after downloading
the exact wheels and after provisioning the pinned OCI build image.
A 60-minute workflow ceiling allows the two bounded sequential native
trials without weakening individual subprocess timeouts. If capacity
is still insufficient, use an authorized disposable CPU build guest
with at least 24 GiB free before input acquisition and independently
verify the actual free space. Do not lower the fail-closed budget.


## Independent Stage 1 evidence review

After both research and CPU workflows complete, obtain the private research
artifact ZIP and its exact SHA-256 from the authenticated GitHub Actions
artifact metadata, along with the original frozen input ZIP and the
research workflow's exact source revision. From a clean checkout of that
source revision, run the independently versioned evidence reviewer:

```bash
python3 -I /absolute/reviewed/tools/r2o_stage1_evidence.py \
    --artifact "$RESEARCH_ZIP" --artifact-sha256 "$RESEARCH_SHA256" \
    --frozen-input "$FROZEN_ZIP" --source "$EXACT_SOURCE_CHECKOUT" \
    --revision "$RESEARCH_REVISION" --output "$NEW_PRIVATE_REPORT"
```

Use Linux x86_64 CPython 3.12 with the reviewed packaging/pip tooling.
The command rechecks the frozen evidence identity, both actual setuptools
metadata records, selector/native paired evidence, actual JSON source
digests, complete graph identities and dependency walks, and exact
advisory-query coverage. It treats an empty unresolved list plus a failed
metadata walk as blocked. A nonzero exit means one or more gates remain
blocked; the JSON report identifies the gates without exporting raw paths
or exception text. A passing verdict is only report consistency, not
independent wheel-byte verification, ABI or GPU qualification, native
vulnerability clearance, owner approval or permission to produce an
install lock. The historical Triton graph retains its simulated exception
and must not be selected as a production dependency graph by this tool.


## CPU-only native runtime probe

The next research run executes the independently verified derivative only
after the two source builds reproduce the same wheel and library hashes.
The second disposable build venv is reused, with its exact original inputs
plus the hash-pinned derivative; no independent deployment installation is
claimed. The probe disables optional FFI JIT, prohibits subprocess/network
fallback after Torch import, and verifies the installed distribution
inventory, exact ROCm Torch identity and library SHA-256. It imports the
derived loader and calls the exact shared object's exported exchange API.
A scoped class-attribute override in the isolated test interpreter exercises
the derivative's C API explicitly even if Torch has a built-in API, and
raises on fallback to the legacy producer protocol. The test checks
contiguous float32, transposed int64, BF16, zero-copy mutation and lifetime
after releasing the source. It restores the original attributes. No GPU
is exposed; no ROCm device stream, GPU allocator, full vLLM build, serving
or deployment ABI is qualified. A failure blocks runtime qualification
without changing the independently observed paired build result.


## Full isolated Torch-matched candidate installation

The private research workflow now tries the exact 227-distribution
Torch-matched graph after paired native reproduction, native CPU
runtime success, actual paired metadata and the public-identity advisory
checks. It retains the independently verified derived wheel only in
private temporary storage, not an Actions upload. It derives an exact
source archive overlay from the tracked revision (only common/ROCm
requirements and pyproject build pins); the real tracked tree remains
unchanged. The upstream pyproject Torch 2.14.0 build root is changed to
the exact ROCm Torch 2.13.0 candidate in that private archive only. This
is a ROCm-only research overlay, not a general upgrade of all vLLM
platforms. The report records exact before/after source digests,
candidate acquisition manifest, and the planned installer policy.
Production installer/lock policy migration is deliberately deferred.

The full trial reacquires the 225 publisher wheels and copies the two
verified source-built wheels, independently rechecks wheel bytes,
metadata and RECORD, measures expansion and checks storage before
installation and again after isolated OCI provisioning. It uses a new
non-root network-disabled venv, direct file URLs and exact hashes,
full pip dependency resolution (no --no-deps), distribution inventory
and installed origin hashes, pip check, and the actual setup metadata
backend against the derived snapshot. Exactly three active runtime
metadata specifiers may change; other requirements and optional extra
metadata must remain identical. A storage or resolver failure is
reported without relaxing the budget or dependency policy. No historical
Triton exception, approved lock, GPU test or full native vLLM build
is implied. Only reports are uploaded. The fresh guest's dependencies
are not retained for deployment.


## Public-repository continuation and full native source inputs

The repository remains public. The public baseline reconstruction has
matched both original compiler-arm graph fingerprints using public
publisher inputs, with the affected historical orjson metadata retained
solely for inert comparison. The separate public Stage 1 offline-candidate
workflow reconstructs this baseline again, reproduces the selector and
DLPack candidates, and invokes the existing restricted offline install
trial. Only an allowlisted unapproved summary is uploaded. Private
historical research and evidence workflows keep their visibility guards.
Neither a successful public baseline nor a consistent installation receipt
is release approval.

In parallel, prepare the CPU-hosted full native build without executing it:

```bash
REV=$(git rev-parse HEAD)
python3 -I -B tools/r2o_native_inputs.py --source "$PWD" \
    --revision "$REV" --output "$PRIVATE_AUDIT/native-source-inputs.json"
```

The planner reads the exact committed Cargo.lock and Triton tree. At the
reviewed revision the Rust workspace has 606 registry archive identities
with SHA-256 checksums, three exact Git-sourced package identities and
15 workspace packages. All 47 vendored Triton Python files and the
license match the reviewed path/blob/mode inventory. The Rust toolchain
channel 1.95 does not identify a patch release; an exact independently
reviewed toolchain and verified distribution bytes are required.

Before a full CPU-hosted native build:

1. Acquire every selected crate and Git source separately from execution.
   Verify archive checksums, exact Git commits and applicable submodule
   content; review licenses and advisories. Verify the Cargo vendor
   inventory and source-replacement configuration; do not infer acquired
   source from Cargo.lock alone. Preserve the full immutable lock.
2. Supply the exact Rust toolchain and local verified vendor input.
   Require Cargo locked/offline behavior and unchanged Cargo.lock; verify
   the source-built vllm-rs binary, with no upstream precompiled fallback.
3. Use the verified committed Triton source tree as TRITON_KERNELS_SRC_DIR
   in a fresh isolated source snapshot, not a mutable development checkout.
   For the ROCm configuration, disable FetchContent downloads and enforce
   the network-disabled sandbox. Audit CMake configure and build traces
   for unexpected external input, and retain the native target inventory.
4. Set an explicit gfx1030 HIP target and exact ROCm/Torch identities.
   Include csrc and generated-source inputs for full native compilation;
   the metadata-only source snapshot is deliberately insufficient.
5. Only proceed after the complete Stage 1 candidate install and metadata
   evidence pass. Independently review the full build input closure,
   toolchain, CPU resource/disk budget and output ELF/code objects.
   Qualify gfx90a separately; never infer device runtime or performance
   correctness from a CPU-hosted compilation.

No production dependency pins, toolchain versions or release approval
are changed by this source-input inventory.
