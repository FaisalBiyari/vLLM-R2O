# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private pre-signing consistency gate; never signs, publishes or grants approval."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2o_qualification as qualification  # noqa: E402
import r2o_release as release  # noqa: E402


def require(condition, message):
    if not condition:
        raise ValueError(message)


def first_report(index, root, gate):
    return qualification.read_json(root / index["gates"][gate]["evidence"][0]["file"])


def identity(info, prefix=""):
    keys = ("wheel_sha256", "lock_sha256", "native_sha256")
    value = tuple(info[prefix + key] for key in keys)
    require(all(qualification.hexid(item, 64) for item in value),
            "missing exact artifact identities")
    return value


def check_binding(manifest, manifest_hash, abi, index, root, scopes):
    """Run only after the independent manifest and full evidence validators."""
    plan = qualification.matrix(scopes)
    wheel_hash = abi["wheel_sha256"]
    lock = manifest["lock_sha256"]
    native = abi["modules"]["rocm_extension"]["sha256"]
    core = identity({"wheel_sha256": wheel_hash, "lock_sha256": lock,
                     "native_sha256": native})
    assets = {row["name"]: row["sha256"] for row in manifest["assets"]}
    review = first_report(index, root, "candidate-asset-review")
    require(review.get("manifest_sha256") == manifest_hash
            and review.get("lock_sha256") == lock and review.get("wheel_sha256") == wheel_hash,
            "candidate asset review is not bound to the exact manifest/lock/wheel")
    require(first_report(index, root, "dependency-lock").get("lock_sha256") == lock,
            "dependency approval identifies a different lock")
    for gate in ("core-clean-install", "binary-abi-sbom"):
        require(identity(first_report(index, root, gate)) == core,
                "core install or binary audit identifies different artifacts")
    builds = {"gfx1030": core,
              "gfx90a": identity(first_report(index, root, "mi250-build-abi"))}
    for arch in ("gfx942", "gfx950"):
        if arch + "-qr" in scopes:
            builds[arch] = identity(first_report(index, root, arch + "-build-abi"))
    # CDNA builds must be distinct from the distributable RDNA build and one
    # another. Their own lock/ABI attestations are independently reviewed.
    require(len({value[0] for value in builds.values()}) == len(builds),
            "architecture-specific builds share a wheel identity")
    companion_hash = None
    if "alu" in scopes:
        companion_hash = first_report(index, root, "alu-build-abi-license")["companion_sha256"]
        require(qualification.hexid(companion_hash, 64), "missing reviewed ALU digest")
    companion = abi.get("companion")
    if companion is not None:
        require(companion_hash == companion["sha256"],
                "manifest ABI companion not within qualified scope")
    for name, digest in assets.items():
        if name.endswith(".whl"):
            from packaging.utils import parse_wheel_filename
            package, _, _, _ = parse_wheel_filename(name)
            if package == "alu-attn":
                require(companion_hash == digest, "unqualified ALU asset")
    qr_hash = None
    if "gfx1030-qr" in scopes:
        qr_hash = first_report(index, root, "gfx1030-qr-build-abi")["qr_sha256"]
        require(qualification.hexid(qr_hash, 64), "missing reviewed QR digest")
    if "qr_gfx1030_vllm031.so" in assets:
        require(qr_hash == assets["qr_gfx1030_vllm031.so"], "unqualified QR asset")
    for gate, row in plan.items():
        if "profile" in row:
            runtime = first_report(index, root, gate)["runtime"]
            require(identity(runtime) == builds[row["arch"]],
                    gate + ": different wheel/lock/native artifact")
            actual = runtime["companion_sha256"]
            require(actual == "none" or (row["arch"] == "gfx1030" and actual == companion_hash),
                    gate + ": unexpected companion")
            if row["profile"] == "gfx1030-alu":
                require(actual == companion_hash and companion_hash is not None,
                        gate + ": ALU artifact differs from reviewed companion")
            if row["profile"] == "gfx1030-qr":
                require(runtime.get("qr_sha256") == qr_hash,
                        gate + ": QR artifact differs from reviewed module")
        elif "benchmark_tps" in row:
            report = first_report(index, root, gate)
            require(identity(report, "candidate_") == builds[row["arch"]],
                    gate + ": performance measured on different artifacts")
    return builds


def committed_lock(source, revision, lock):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_NO_REPLACE_OBJECTS="1", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_LAZY_FETCH="1")
    data = subprocess.check_output(["git", "-C", str(source), "show",
                                    revision + ":requirements/r2o-install-lock.json"], env=env)
    require(hashlib.sha256(data).hexdigest() == lock,
            "approved dependency lock is not committed in the exact candidate")


def validate_private_layout(source, assets, manifest_path, index_path, evidence):
    require(evidence.is_dir() and not evidence.is_symlink(), "invalid private evidence directory")
    roots = [source.resolve(), assets.resolve(), evidence.resolve()]
    for i, first in enumerate(roots):
        for second in roots[i + 1:]:
            require(not first.is_relative_to(second) and not second.is_relative_to(first),
                    "source, distributable assets and private evidence must be separated")
    for path in (index_path, manifest_path):
        require(not any(path.resolve().is_relative_to(root) for root in roots),
                "index and manifest must be outside source, assets and evidence")
    require(index_path.resolve() != manifest_path.resolve(),
            "private index and public manifest must be distinct")


def require_reviewed_json_dependency(lock_data):
    """The December 2026 unpatched orjson disclosure is a release blocker.

    Fail closed for the entire distribution, not only a reported vulnerable
    version: no verified upstream patched release exists at this review.
    A later, separately reviewed remediation must update this explicit gate.
    """
    from packaging.utils import canonicalize_name
    require(not any(canonicalize_name(row["name"]) in ("orjson", "meteorjson-orjson")
                    for row in lock_data["wheels"]),
            "release blocked: unresolved orjson security migration; no import-shim waiver")


def preflight(source, assets, manifest_path, manifest_hash, index_path, index_hash,
              evidence, revision, tree, lock, scopes):
    validate_private_layout(source, assets, manifest_path, index_path, evidence)
    require(release.file_sha(index_path) == release.sha(index_hash, 64),
            "private qualification index digest mismatch")
    release.verify_inputs(source, revision, tree, assets / "r2o-install-lock.json", lock)
    committed_lock(source, revision, lock)
    require_reviewed_json_dependency(release.read_json(assets / "r2o-install-lock.json"))
    manifest = release.verify_bundle(assets, manifest_path, manifest_hash, revision, tree, lock)
    require(not any(row["sha256"] == index_hash for row in manifest["assets"]),
            "private qualification index must not be copied into distributable assets")
    index = qualification.read_json(index_path)
    count = qualification.check_bundle(index, evidence, revision, tree, scopes)
    abi = release.read_json(assets / "native-abi.json")
    builds = check_binding(manifest, manifest_hash, abi, index, evidence, scopes)
    return {"schema": 1, "revision": revision, "tree": tree,
            "lock_sha256": lock, "manifest_sha256": manifest_hash,
            "private_index_sha256": index_hash, "scope": sorted(scopes),
            "checked_gates": count, "build_artifact_identities": {
                arch: dict(zip(("wheel_sha256", "lock_sha256", "native_sha256"), value))
                for arch, value in sorted(builds.items())},
            "status": "RELEASE_PREFLIGHT_CONSISTENCY_PASS",
            "authorization": "OWNER_SIGNATURE_AND_PUBLICATION_NOT_GRANTED"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "assets", "manifest", "index", "evidence-dir", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("revision", "tree", "lock-sha256", "manifest-sha256", "index-sha256"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--scope", action="append", choices=qualification.SCOPES, default=[])
    args = parser.parse_args()
    os.umask(0o077)
    try:
        require(not any(args.output.resolve().is_relative_to(directory.resolve())
                        for directory in (args.source, args.assets, args.evidence_dir)),
                "preflight packet must be outside source, assets and evidence directories")
        result = preflight(args.source, args.assets, args.manifest, args.manifest_sha256,
                           args.index, args.index_sha256, args.evidence_dir,
                           args.revision, args.tree, args.lock_sha256, args.scope)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, sort_keys=True, indent=2)
            stream.write("\n")
        print(result["status"] + " (owner approval/signature still required)")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError,
            subprocess.SubprocessError) as exc:
        parser.exit(1, "Release preflight BLOCKED: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
