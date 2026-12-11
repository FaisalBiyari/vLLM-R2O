# R2O third-party attribution and release hygiene — Correction 13

R2O is independently maintained, based on upstream vLLM at
62d4bc3c7e33b1b6c906e233e6af2d3506c482ca. Retain upstream LICENSE, notices,
copyright and SPDX headers, authorship and Git history. NOTICE identifies
the fork and the separately licensed vendored components; it is not a
claim to own upstream code.

## Vendored Triton kernels

The 47 Python source blobs under vllm/third_party/triton_kernels matched
every corresponding file in ROCm/triton's
python/triton_kernels/triton_kernels at
669b31acc1dd1b3fd93286afd5db67f65d9f7557, including the empty __init__.py.
The imported license is the exact upstream LICENSE blob
1d0238e86b1b43e123c9eb136eb0b2c0e1658d63.
See R2O_TRITON_VENDOR.json for the reviewed path/blob/mode inventory.
Update it only after independently reviewing source and license changes.
No Triton code was changed by the license import.

The inherited flash_linear_attention MIT license and NVIDIA NVML notice
remain intact. The ALU companion is a separate distribution and must carry
its own source notices and wheel license files. The wheel metadata retains
the upstream project name vllm for compatibility and identifies the
independent fork maintainer and homepage. Explicit license-files and
MANIFEST.in include the root LICENSE, NOTICE and both vendored licenses.
Verify their presence in the actual clean-room built wheel and sdist;
source metadata alone does not establish binary distribution compliance.

## Reviewed source-level provenance

Source comparison at the pinned vLLM base established that the root Apache-2.0
LICENSE (Git blob 261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64) and inherited
Flash Linear Attention MIT license (559c4d95cdff5c448233984c1a43417b77cd97d6)
remain byte-identical. The six modified FLA files under ops/ (chunk_delta_h,
chunk_o, chunk_scaled_dot_kkt, cumsum, solve_tril and wy_fast) retain their
original copyright and MIT-origin notices. The ROCm/triton source tree at the
pinned commit was compared directly against all 47 manifest entries and the
LICENSE; all source blobs and modes matched, with no unlisted tracked files.

The RDNA2 GPTQ dispatcher identifies an opengfx1030/vllm-rdna lineage.
The Gemma RMSNorm kernel identifies that project's layernorm.cu as its
adaptation source. The referenced revision resolves to
[c6d99ca30580f0ce6a97a168fa53bf9c6ee6b2af](https://github.com/opengfx1030/vllm-rdna/tree/c6d99ca30580f0ce6a97a168fa53bf9c6ee6b2af).
Its LICENSE is byte-identical to the upstream Apache-2.0 LICENSE. Reviewed
reference file identities (Git blob SHA-1):

| Source path in that revision | Blob |
| --- | --- |
| csrc/rocm/layernorm.cu | bbb194106aa5779d6cd5cc4cd223e2b6b88ab896 |
| csrc/rocm/q_gemm_rdna2.cu | 9bb0d56b00e6cdbc3d15f331654f8c63a8d33019 |
| csrc/rocm/q_gemm_rdna2_common.cuh | c560bd67a9db42cacb090b82d5c066ecf51113d9 |
| csrc/rocm/q_gemm_rdna2_prefill.cu | f4b5abc32387024e16f42f39f5d6d5630a471ae4 |
| csrc/rocm/qdq_4_rdna2.cuh | fa99935ae5596f4c17d84953886ac35f3e89df54 |
| vllm/model_executor/kernels/linear/mixed_precision/rdna2_w4a16.py | 7701ac35758fd8bf23cd72eabb52bf2b86d0f87 |

These are reviewed source references, not a claim that all adapted R2O
files are byte-identical imports, or that the exact original import
revision and all transitive origins are established. Preserve original
credits and explicit changed-file notices. The inherited vLLM GPTQ
implementation identifies ExLlamaV2 and GPTQ-for-LLaMa; inspect the exact
ancestral copies and their license/notice requirements, not merely the
current license of an external repository. QuickReduce's canonical headers
are present in the pinned upstream vLLM tree and the experimental R2O
wrappers include the canonical implementation. Trace upstream/earlier
third-party origins and retain their applicable notices; do not infer
independent ownership from an absent file-level SPDX header.

For separate ALU and QuickReduce binaries, identify the exact source,
license, commit, compiler inputs and statically/dynamically linked
components; validate the actual distributable bytes. A source-level
license declaration does not qualify their distribution.

## Outstanding public-release gate

Review all R2O-added and modified sources, inherited third-party/bundled
native dependencies, generated artifacts, model/example data and their
distribution terms. Record a complete license inventory/SBOM for the exact
release wheel and its dependencies, including any additional license files
required by native binaries. The upstream Apache-2.0 project license is
not a claim that all third-party components are Apache-2.0.

Run a full-history secret scan in an authorized full clone, including
all branches/tags intended for publication, and a separate tracked-tree
privacy review (private IPs, lab/user names, paths, logs and tokens).
Do not paste raw secret matches into issues, CI artifacts or public
reports. Rotate any real credential first, then coordinate history
remediation with the owner. Review the draft release and all assets
separately. Do not publish solely because the vendor hashes match.

See [R2O_PUBLIC_RELEASE_AUDIT.md](R2O_PUBLIC_RELEASE_AUDIT.md) for the required
history scan, privacy review, source and binary SBOM, and artifact acceptance
record. Source-level checks do not close those gates.


The preliminary hosted source catalog now checks the exact 48 tracked
Triton vendor paths (47 source files plus LICENSE) against the reviewed
inventory, including a pinned SHA-256 of R2O_TRITON_VENDOR.json:
1f12fa9c4244c3690e8775d05d5257cd0a1d3b1c0d990fcb4f428f412c65e81d.
A missing, changed, extra or mode-mismatched vendor path blocks the
catalog's reviewed-vendor reconciliation. This preserves the original
third-party bytes rather than adding unsupported SPDX headers. An
intentional vendor update requires independent review of the new source,
license and inventory and corresponding regression updates.


## December 10, 2026 attribution triage

The private source-review artifact for commit
5463ae8b5449cf699cc0ab64e4d7670de657b339 (tree
ed6f33e61ac1383f05b67c854870f0f256aff3ab) contained 174 changed or added
paths without observed SPDX markers. Forty-eight are the verified exact
Triton source/license inventory; the remaining 126 paths have been
partitioned and reviewed by origin/type:

| Group | Count | Disposition |
| --- | ---: | --- |
| Modified upstream native files under csrc/rocm | 10 | Original upstream path confirmed; preserve notices; explicit R2O modified-file notices added |
| Other modified upstream paths | 26 | Build/CI configuration and fork documentation; review actual modifications and original notices |
| Archived upstream workflows and funding | 17 | Preserve exact upstream copies and identify original paths; not active workflow policy |
| Historical patches and inventory | 24 | Legacy v0.31.0 reference; inspect patch origins separately; not a current port |
| Experimental QuickReduce directory | 6 | Canonical upstream implementation plus R2O wrappers/build; explicit source relationship; independent ancestry/binary audit still required |
| Fork documentation and NOTICE | 25 | Fork-related documentation/inventories; source references reviewed, not blanket license attribution |
| Fork build, shell and CI configuration | 18 | Active/retired configuration and launcher scripts; preserve original history and review any imported fragments |
| Total | 126 | Triage, not a legal clearance |

Direct comparisons of the ten native files with the pinned upstream
base found that observed existing notice/reference lines were retained.
The attention dispatch file retains its full upstream Apache header.
The MXFP4 W4A8 RDNA3 file retains the original reference to the ggml
MMVQ/q8_1 design and its MIT license. Its precise copied-versus-inspired
lineage still requires independent review. The QuickReduce headers and
other native sources without original per-file markers are not
automatically assigned new copyright ownership or a third-party license.
The added comments identify modifications only. Experimental QR wrappers
refer to the same canonical implementation under csrc/rocm/quickreduce;
separate the wrapper contribution from that underlying source ancestry.

The 16 archived upstream workflow blobs match the original upstream
workflow paths exactly at the pinned base. Do not edit the archive merely
to insert license markers. The archived funding file is an upstream
reference, not an active funding solicitation. Preserve the exact source
copies and their Git history. The 22 legacy patch files plus two inventory
documents identify the historical vLLM 0.31.0 source-distribution base;
they are not a substitute for the reviewed current source tree. Trace
the embedded code and older third-party origins independently.

No licensing approval follows from these groups, SPDX marker absence,
or repository-wide license text alone. Actual external source lineage,
redistribution rights for bundled/generated native code, historical
patches, binary artifacts, and all other inherited components must
be independently verified before publication. Repeat the review on
the immutable final candidate.


### December 2026 upstream JSON security migration

The vLLM security change from upstream commit
`9681182045503daadfba9a0303097e16f40bb8ba` (PR #73410) was ported
with upstream SPDX headers preserved. The selected MeteorJSON
research distribution 3.13.0 derives from the upstream orjson
fork maintained at https://github.com/trailofbits/meteorjson,
tag v3.13.0, commit `bdfa9aea7d3fc5b83f776465f6f19f447631c641`.
Declared license is MPL-2.0 AND (Apache-2.0 OR MIT); preserve all
applicable source/license notices and audit the embedded native
Rust/C dependency licenses before any redistribution. The exact
target wheel and its upstream Python loader/stub identities are
reviewed by Stage 1. The native source/build equivalence and
SBOM/license obligations remain release gates. No compatibility
shim is approved.
