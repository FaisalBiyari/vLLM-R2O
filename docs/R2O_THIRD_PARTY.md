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
