# Verified R2O installation — Correction 9

This is the source-level installation contract, not a statement that the
current wheels or hardware have been qualified. No approved complete dependency
lock is shipped yet. The historical 0.12.0 release assets are not substitutes.
Do not publish the repository as install-ready until the release lock and
clean-room build/install evidence exist.

## Trust model and one-command entry point

The trust roots are the selected Git commit, an independently trusted dependency
manifest (or one committed in that trusted source), the host OS/toolchain and
Python interpreter, and, if requested, a separately approved companion wheel.
A hash proves byte identity against a trusted expectation, not publisher
identity or absence of malicious code.

Use Linux x86_64, an existing trusted CPython 3.12 with venv/ensurepip support,
git, curl, GNU coreutils, binutils and a compatible system C/C++ toolchain.
An existing uv installation can locate an already installed managed interpreter
offline; the installer does not download or execute an uv bootstrap script.
Use an unprivileged account, a clean tracked Git checkout, a writable venv
parent and sufficient free disk space for both staged dependency wheels and a
fresh native build. The installer cannot reuse an existing venv.

After obtaining an approved manifest and its SHA-256 independently, run:

```bash
./install-r2o.sh --lock /trusted/r2o-install-lock.json \
  --lock-sha256 "$APPROVED_LOCK_SHA256" \
  --wheelhouse /trusted/wheels --skip-alu
```

The hash variable must contain the independently approved digest, not a digest
computed from an untrusted download at install time. A manifest may also list
exact HTTPS wheel URLs, so an offline wheelhouse is not required if all missing
wheels have approved URLs. Environment equivalents are R2O_INSTALL_LOCK,
R2O_INSTALL_LOCK_SHA256, R2O_WHEELHOUSE and R2O_PYTHON. VENV and MAX_JOBS
remain configurable. Default venv is r2o-venv in the checkout, regardless of
the caller's working directory. The build profile is deliberately fixed to
gfx1030; old version/index/architecture override variables no longer select
arbitrary dependencies.

Once a qualified manifest is committed as requirements/r2o-install-lock.json
in the trusted release, the ordinary one-command path becomes:

```bash
./install-r2o.sh
```

The default manifest is read from the exact Git commit rather than an untracked
local replacement. An external lock always requires an explicit SHA-256.
Without either approved lock, the installer stops; no insecure fallback.

## Dependency manifest preparation (maintainer, not installation)

The profile is linux-x86_64-cp312-gfx1030-rocm101, schema 1. Collect a full
CPython 3.12 Linux x86_64 wheel closure using independently authenticated AMD
and PyPI sources, including transitive dependencies and requested extras.
Select the AMD versions deliberately, not by searching two indexes with
the same priority. Review package origins, publisher evidence and hashes,
and retain those records with the release qualification. No sdist,
editable install, arbitrary requirement directive or unpinned package is
permitted in the installation phase.

TheRock's [Python packaging design](https://github.com/ROCm/TheRock/blob/main/docs/packaging/python_packaging.md)
describes the rocm selector as a source distribution whose target-dependent
metadata is generated during wheel creation. If the 10.1.0 selector is
published only as an sdist, this is a maintainer-side preparation step, not
an exception to the installer's wheel-only rule. Obtain the precise vendor
sdist, verify its independently approved digest and review its build code.
In a disposable network-restricted CPython 3.12 preparation environment
with already approved build dependencies, build the selector wheel:

```bash
ROCM_SDK_TARGET_FAMILY=gfx1030 PIP_CONFIG_FILE=/dev/null \
  python -I -m pip --isolated wheel --no-index --no-deps --no-build-isolation \
  --wheel-dir /trusted/wheels /trusted/sources/rocm-10.1.0.tar.gz
```

Use the actual verified source filename. Record the source digest, build
toolchain, target, generated wheel digest and its metadata. Verify that
the resulting wheel advertises the required libraries/devel/device extras
and resolves to the intended ROCm core, libraries, devel and gfx1030
device wheels. Do not assume the current TheRock main branch proves the
contents of a particular 10.1.0 sdist. A release may host the reviewed
selector wheel as a hash-pinned asset; it must not build the sdist live.

The fixed historical stack to qualify is:

| Distribution | Version |
| --- | --- |
| rocm | 10.1.0 |
| torch | 2.13.0+rocm10.1.0 |
| torchvision | 0.28.0+rocm10.1.0 |
| torchaudio | 2.11.0+rocm10.1.0 |
| triton | 3.8.0+git669b31ac.rocm10.0.0 |
| wheel | 0.48.0 |
| pybind11 | 3.0.4 |

Include pip, packaging, CMake, ninja, setuptools, setuptools-scm,
setuptools-rust, Jinja2, Cython, the ROCm SDK/device wheel closure and all
requirements in requirements/rocm.txt and its included common.txt. Build
tools must satisfy the constraints in tools/r2o_check_environment.py.
The upstream build-system torch pin is not used for this explicitly
no-build-isolation ROCm source build. Other target profiles are not qualified.

Inventory a reviewed wheel directory with:

```bash
python3.12 -I tools/r2o_install_lock.py create /trusted/wheels /trusted/r2o-install-lock.json
```

The command hashes existing wheels, inspects their metadata and writes a new
manifest without overwriting an existing one. It does not resolve dependencies,
authenticate packages or establish their trust. Verify the generated manifest
and wheel provenance separately; record the approved lock digest. A row
contains canonical name, exact version, wheel basename and lowercase
64-character SHA-256, optionally an exact HTTPS url with the same wheel
basename. One version and wheel per distribution. A URL may not contain
credentials, a query or a fragment. Local wheel availability takes precedence;
a corrupt local file is rejected, not replaced silently with a remote file.

For a downloadable release bundle, supply a reviewed JSON mapping from
wheel basenames to exact HTTPS wheel URLs using the optional --urls flag:

```bash
python3.12 -I tools/r2o_install_lock.py create /trusted/wheels \
  /trusted/r2o-install-lock.json --urls /trusted/wheel-urls.json
```

The URL map cannot introduce new packages, alter hashes, or name a different
wheel; it is checked against the reviewed local bytes and does not trigger
downloads. Before enabling the bare one-command release path, ensure every
wheel has an independently approved downloadable URL (including any
maintainer-built selector) or is distributed in the approved local bundle.
Review and commit the final manifest; verify all remote bytes with the
artifact-only preflight from an empty wheelhouse. A locally generated hash
or URL map alone is not publication approval.

The old installer edited torch's METADATA and RECORD to suppress the vendor's
Triton requirement. This is prohibited. If that exact vendor requirement is
incompatible with the chosen AMD fork, maintainers may include one explicitly
reviewed torch_triton_exception object in the lock, with the exact original
Requires-Dist string as requirement and a substantive reason citing
qualification evidence. The dependency checker admits only that exact
torch-to-Triton version conflict with the locked Triton present, and rejects
unused exceptions. No metadata rewrite or general dependency-error waiver.
Do not create the exception until that requirement and compatibility evidence
have actually been inspected; a release using it must disclose it.

## Optional ALU companion

Obtain a current companion wheel with independently verified provenance and
digest. To request full acceleration, add:

```bash
--alu-wheel /trusted/alu_attn-<version>-cp312-cp312-linux_x86_64.whl \
  --alu-sha256 "$APPROVED_ALU_SHA256"
```

Use actual filenames, not the placeholder. An exact HTTPS wheel URL is also
supported with the same mandatory digest. ALU_WHEEL and ALU_WHEEL_SHA256 are
equivalent environment settings. The file is staged privately, checked for
the alu-attn distribution identity, hash-verified and installed without
dependency resolution. The installer validates decode ABI 3, integration ABI
1, exported attention entry points and capability compatibility. This is an
interface gate, not numerical or hardware qualification. Without a companion
the installer builds core R2O only; --skip-alu is an explicit request for this
profile and conflicts with companion options.

## Preflight and failure semantics

Use the same installation command with --check-only to stage and validate
the exact manifest and all wheel bytes without installing or building.
Artifact preflight accepts trusted CPython 3.12 or newer; actual installation
still requires CPython 3.12. Artifact preflight verifies archive identity, CPython 3.12/Linux x86_64
profile tags, internal WHEEL declarations and every RECORD hash, but does
not verify target glibc compatibility, dependency closure or native ABI.
On an independently trusted target CPython 3.12 with packaging available,
run the metadata-only wheelhouse closure check documented in
[R2O_RELEASE_BUILD_HANDOFF.md](R2O_RELEASE_BUILD_HANDOFF.md) before installation.
A private temporary directory with restrictive permissions is created under
the venv parent. Files are copied before verification; download redirects
remain HTTPS and curl ignores user curl configuration. The installer does
not run as root (artifact-only preflight is permitted).

The actual installation reserves a new directory atomically, installs the
verified wheels using no-index, no-deps, only-binary and require-hashes, then
checks exact installed versions, Requires-Python and recursive dependency
metadata including requested extras. PEP 610 direct_url.json filename and
SHA-256 records must corroborate every approved wheel consumed by pip. No package-index resolution or torch METADATA editing occurs.
AMDSMI may be copied from the verified SDK's bare package; otherwise include a
compatible approved wheel. The build runs with a clean environment, fixed
gfx1030 settings, vendored Triton sources and CMake FetchContent downloads
disabled. Optional Rust compilation has Cargo offline mode; no precompiled
vLLM download is enabled. This does not create an OS-level network sandbox
around trusted build scripts; run qualification in a network-restricted
build environment after verified acquisition if a hard offline guarantee is
required. Host toolchain versions and CPython patch provenance require release
qualification as well.

Only the unique wheel from the fresh worktree build is installed. The
installed vLLM imports and registered operators, native graph-output ABI 2,
wvSplitK symbols, recognized Triton build and requested ALU interface are
checked. Dependency closure is rechecked after installation.

The venv's r2o-install directory retains the exact source commit and tree,
dependency lock and digest, Python version, installed-package inventory,
build log, native symbols, before/after dependency checks, generated wheel(s)
and SHA256SUMS.txt, build-toolchain.txt, wheel-audit.json, native-abi.json,
and the actual separately approved companion wheel/digest when requested.
The ABI report checks imported package/extension bytes against the audited
wheel(s). INSTALL_COMPLETE
is written only after all requested gates pass. It is not a hardware pass
or an attestation. A failed fresh venv is retained for diagnosis; retry with
a new path. Temporary staged wheels and the private build worktree are
cleaned up. Do not serve from an incomplete installation.

For manual verification, activate the new venv in a dedicated shell (activation
sets its SDK library environment) and use:

```bash
source r2o-venv/bin/activate
bash verify-r2o.sh --core-only   # omit --core-only for full ALU profile
```

The verification script still requires visible GPUs for its runtime checks.
The separate serving/security correction will address serving process lifecycle.

## Docker retirement

The 0.11.0-era docker-r2o recipe used incompatible versions, copied entire
working trees and had unverified downloads. It is retired, not migrated or
qualified. Both legacy build helpers fail explicitly and the Dockerfile
cannot build an image. The old implementation is available in Git history.
The entrypoint is retained for compatibility/security review only. A future
image must consume the same approved lock, digest-pin its base image, use
a clean tracked context, verify companion and native ABI, and pass the
same hardware qualification. Upstream vLLM Dockerfiles are not R2O release
recipes.

## Regression and release gates

```bash
python3.12 -I tests/standalone_tests/test_r2o_install_security.py -v
```

Tests use synthetic nonexecuted wheels for hash failures, manifest validation,
HTTPS restrictions, metadata mismatch, dependency closure/extras, narrowly
approved exceptions, CLI failures, actual check-only staging and retired Docker
behavior, WHEEL tags/RECORD, metadata-only closure and installed origins.
CPython 3.12 or newer with packaging and pip is sufficient for this offline
suite; the actual ROCm installer remains pinned to CPython 3.12.

The 24-test suite at commit 96e3a90814fbfbeb97ebb895fc824f279d57af6b
passed locally on CPython 3.13.5 / pip 25.1.1. All production helpers,
scripts and test inputs were copied from the committed source and checked
against their Git blob hashes. Tests included real check-only subprocesses
with committed and external synthetic manifests, dirty/untracked manifest
rejection, dangling venv symlinks, cleanup, and a real pip --target install
of a synthetic wheel followed by rejection of altered bytes. No actual
ROCm, vLLM or ALU wheel was installed or compiled. Correction 11 consolidates installer regressions into the [R2O CPU gate](R2O_CI.md).
Hosted CPU regression has since passed; actual installation and physical
profile qualification remain open.

Before publishing, create and review the real complete wheel lock, run the
installer from a clean checkout in a network-restricted Linux environment,
verify the output and failure handling, rebuild and qualify the compatible
ALU wheel, run source and wheel installation tests and record the actual
installed versions and native ABI results. The clean-room build and hardware
tests remain mandatory. Corrections 14–15 implement build provenance and exact asset validation;
actual owner-approved attestations and new release assets remain pending.

## Candidate wheel identity and integrity (Correction 14)

The verified build stamps a commit-specific version, not an inherited SCM
tag or the historical 0.12.0 wheel version. See [release integrity](R2O_RELEASE_INTEGRITY.md).
The wheel audit validates the actual clean checkout and lock bytes, exact
METADATA/WHEEL identity, target tags, distribution notices, native ELF64
x86_64 header and complete RECORD inventory. Pip uses the audited hash.
The subsequent native import gate checks the installed version, module bytes
and ABI and produces structured evidence. A successful artifact preflight
alone remains insufficient for any release claim. See the
[maintainer build handoff](R2O_RELEASE_BUILD_HANDOFF.md) for lock acquisition,
preflight, clean builds, independent artifact verification and owner signing.

### Explicit vendor closure admission

The lock now requires the exact 10.1.0 ROCm SDK core, libraries, devel
and gfx1030 device wheels, matching Torch and TorchVision gfx1030 device
extras, and a reviewed exact rocm-bootstrap wheel. The bootstrap version
is selected by independent dependency review, not silently resolved by
the installer. Packages for other GPU families are not admitted to this
gfx1030-only lock. These checks complement the actual recursive METADATA
closure and do not prove native code compatibility. The only eligible
Triton exception is the observed exact Torch requirement for
3.8.0+git669b31ac.rocm10.1.0 against the historical 10.0 pin; it still
needs independent approval, an exact raw requirement match and physical
qualification. Neither an exception nor any changed pin is approved here.
