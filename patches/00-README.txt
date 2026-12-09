HISTORICAL ONLY — DO NOT APPLY TO CURRENT R2O
See ../docs/R2O_PORTING.md for the current full-tree port workflow.
The original instructions below are retained for historical reference.

R2O 0.11.0 patch set
====================
Base: vLLM 0.31.0 (PyPI sdist, sha256 dde46f1efbe846e5bd0c5c4ec6ec71842c42254c7ff3d9bebb2a57028715d380).

Apply the changed-file patches to a CLEAN vLLM 0.31.0 checkout (run from its root):
    for p in patches/1*.patch patches/2*.patch patches/3*.patch patches/9*.patch; do git apply "$p"; done
Each patch has relative a/ b/ paths, so git apply works with no --directory.
Added files (not in upstream) are listed in 00-added-files.txt and committed directly.
