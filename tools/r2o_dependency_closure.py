# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve research-only dependency graphs from inert publisher metadata.

No installation, source build, package import, or release-lock creation.
PyPI choices are constrained to compatible, non-yanked wheels; PEP 658
metadata is hash-checked. A bounded wheel probe is the fallback when a
publisher supplies no hash-authenticated sidecar. A ROCm selector sdist
is represented only by its inspected PKG-INFO, never as a built wheel.
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import re
import sys
import tempfile
import time
import zipfile
from email.message import Message
from email.parser import BytesParser
from email.errors import MessageError
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from urllib.error import HTTPError
from urllib.parse import unquote
from urllib.request import ProxyHandler, Request, build_opener

from packaging.markers import InvalidMarker, UndefinedEnvironmentName, default_environment
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version
from pip._vendor.resolvelib import AbstractProvider, BaseReporter, Resolver
from pip._vendor.resolvelib import ResolutionImpossible, ResolutionTooDeep

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2o_check_environment as checker  # noqa: E402
import r2o_dependency_inventory as inventory  # noqa: E402
import r2o_install_lock as lock  # noqa: E402

NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
PYPI_HOST = {"pypi.org"}
FILE_HOST = {"files.pythonhosted.org"}
MAX_INDEX = 64 * 1024 * 1024
MAX_METADATA = 4 * 1024 * 1024
MAX_FALLBACK = 64 * 1024 * 1024
MAX_FALLBACK_TOTAL = 512 * 1024 * 1024
MAX_REQUESTS = 1600
MAX_VERSIONS = 120
MAX_ROUNDS = 2000
MAX_SECONDS = 540
RESEARCH_BOOTSTRAP = "0.3.0"
HISTORICAL = lock.PINS["triton"]
MATCHED = lock.TORCH_TRITON_REQUIRED
OBSERVED_EDGE = "triton==" + MATCHED


class ResearchBlocked(ValueError):
    def __init__(self, code, name=None, error_kind=None, version=None):
        self.code, self.name = code, name
        self.error_kind, self.version = error_kind, version
        super().__init__(code)

    def report(self):
        result = {"status": "RESEARCH_BLOCKED", "reason": self.code,
                  "package": self.name}
        if self.error_kind is not None:
            result["error_kind"] = self.error_kind
        if self.version is not None:
            result["version"] = self.version
        return result


# Diagnostics contain only controlled labels and validated public package
# identities. Never echo exception messages, raw publisher data or paths.
EXPECTED_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError,
                   zipfile.BadZipFile, MessageError)
ERROR_KINDS = (InvalidRequirement, InvalidSpecifier, InvalidVersion, InvalidMarker,
               UndefinedEnvironmentName, json.JSONDecodeError, zipfile.BadZipFile,
               MessageError, OSError, ValueError, TypeError, KeyError, RuntimeError)


@contextlib.contextmanager
def diagnose(code, name=None, version=None):
    try:
        yield
    except ResearchBlocked:
        raise
    except EXPECTED_ERRORS as exc:
        kind = next((cls.__name__ for cls in ERROR_KINDS if isinstance(exc, cls)),
                    "OTHER_EXPECTED_ERROR")
        safe_name = name if isinstance(name, str) and NAME.fullmatch(name) else None
        safe_version = None
        if isinstance(version, str) and len(version) <= 128:
            try:
                safe_version = str(Version(version))
            except InvalidVersion:
                pass
        raise ResearchBlocked(code, safe_name, kind, safe_version) from None


def require(condition, code, name=None):
    if not condition:
        raise ResearchBlocked(code, name)


def require_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def identifier(req):
    return canonicalize_name(req.name), tuple(sorted(canonicalize_name(x) for x in req.extras))


def as_requirement(row):
    name = row["name"]
    require(isinstance(name, str) and NAME.fullmatch(name), "INVALID_REQUIREMENT_NAME")
    extra = "[" + ",".join(row["extras"]) + "]" if row["extras"] else ""
    marker = "; " + row["marker"] if row["marker"] else ""
    req = Requirement(name + extra + row["specifier"] + marker)
    require(req.url is None, "DIRECT_URL_DEPENDENCY", name)
    return req


def active_requirements(rows, extras, env):
    for row in rows:
        req = as_requirement(row)
        if req.marker and not any(req.marker.evaluate({**env, "extra": extra})
                                  for extra in ("", *extras)):
            continue
        # Markers have been evaluated in the recorded target environment.
        req.marker = None
        yield req


def read_report(path, revision, kind):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 16 * 1024 * 1024,
            "INVALID_INPUT_REPORT")
    raw = path.read_bytes()
    data = json.loads(raw, object_pairs_hook=lock.unique_object)
    require(data.get("revision") == revision and data.get("schema") == 1
            and data.get("profile") == lock.PROFILE
            and data.get("inventory_kind") == kind
            and data.get("approval") == data.get("probe_approval") == "NOT_APPROVED",
            "REPORT_IDENTITY_MISMATCH")
    return data, hashlib.sha256(raw).hexdigest()


def fixed_artifacts(base, supplemental, compiler):
    required = {**lock.ALL_PINS, "rocm-bootstrap": RESEARCH_BOOTSTRAP,
                "triton": compiler}
    result = {}
    rows = [*base["packages"], *supplemental["packages"]]
    for name, version in sorted(required.items()):
        matches = [r for r in rows if r["name"] == name and r["version"] == version]
        require(bool(matches), "VENDOR_ARTIFACT_MISSING", name)
        accepted = []
        for row in matches:
            probe = row.get("probe", {})
            selector = name == "rocm"
            verdict = ("SELECTOR_INSPECTED_NOT_BUILT" if selector
                       else "WHEEL_RECORD_VERIFIED_NOT_APPROVED")
            if probe.get("status") != verdict or len(row.get("candidates", [])) != 1:
                continue
            candidate = row["candidates"][0]
            digest = probe.get("observed_sha256")
            require(require_sha(digest) and type(probe.get("size")) is int
                    and probe["size"] > 0
                    and isinstance(probe.get("requires_dist"), list)
                    and isinstance(probe.get("provides_extra"), list),
                    "VENDOR_METADATA_INCOMPLETE", name)
            url = candidate["url"]
            hosts = FILE_HOST | PYPI_HOST if name in ("wheel", "pybind11") else {
                "stable.repo.amd.com"}
            parts = inventory.validated_url(url, hosts)
            require(unquote(parts.path.rsplit("/", 1)[-1]) == candidate["file"],
                    "VENDOR_FILENAME_MISMATCH", name)
            if selector:
                require(candidate["kind"] == "selector-sdist"
                        and candidate["file"] == "rocm-" + version + ".tar.gz",
                        "VENDOR_SELECTOR_IDENTITY", name)
            else:
                package, ver, _, _ = parse_wheel_filename(candidate["file"])
                require(candidate["kind"] == "wheel" and package == name
                        and ver == Version(version), "VENDOR_WHEEL_IDENTITY", name)
            accepted.append({"name": name, "version": version, "file": candidate["file"],
                             "url": url, "size": probe["size"],
                             "artifact_sha256": digest,
                             "artifact_hash_basis": "observed_archive_bytes",
                             "metadata_basis": "selector_pkg_info_not_built" if selector
                             else "observed_wheel_record",
                             "metadata": {k: probe.get(k) for k in (
                                 "requires_dist", "provides_extra", "requires_python")}})
        require(bool(accepted), "VENDOR_ARTIFACT_NOT_INSPECTED", name)
        require(all(item == accepted[0] for item in accepted), "VENDOR_REPORT_DISAGREEMENT", name)
        result[name] = accepted[0]
    return result


class Candidate(NamedTuple):
    name: str
    version: Version
    file: str
    extras: tuple


def parse_pypi(name, data, tags, python, rejected=None):
    require(isinstance(data, dict) and isinstance(data.get("files"), list)
            and canonicalize_name(data.get("name", "")) == name,
            "PYPI_INDEX_IDENTITY", name)
    api = data.get("meta", {}).get("api-version", "1.0")
    require(isinstance(api, str) and re.fullmatch(r"1\.\d+", api),
            "UNSUPPORTED_SIMPLE_API", name)
    require(len(data["files"]) <= 100_000, "PYPI_INDEX_TOO_LARGE", name)
    rank = {tag: i for i, tag in enumerate(tags)}
    result = {}
    seen = set()
    for row in data["files"]:
        file = row.get("filename", "")
        if not file.endswith(".whl") or row.get("yanked") not in (False, None):
            continue
        try:
            package, version, _, wheel_tags = parse_wheel_filename(file)
        except ValueError:
            continue
        if package != name:
            continue
        require(file not in seen, "DUPLICATE_PUBLISHER_FILE", name)
        seen.add(file)
        priorities = [rank[tag] for tag in wheel_tags if tag in rank]
        if not priorities:
            continue
        python_req = row.get("requires-python")
        try:
            if python_req and not SpecifierSet(python_req).contains(python, prereleases=True):
                continue
        except (InvalidSpecifier, TypeError):
            # Old publisher files can have invalid Requires-Python. Reject
            # that exact file; never normalize the constraint or admit it.
            # Do not allow unrelated obsolete files to block valid candidates.
            if rejected is not None:
                rejected.append({"name": name, "version": str(version), "file": file,
                                 "reason": "INVALID_INDEX_REQUIRES_PYTHON"})
            continue
        digest = row.get("hashes", {}).get("sha256")
        if not require_sha(digest):
            continue
        url = row.get("url", "")
        parts = inventory.validated_url(url, FILE_HOST)
        require(not parts.fragment and unquote(parts.path.rsplit("/", 1)[-1]) == file,
                "PYPI_FILENAME_MISMATCH", name)
        sidecar = row.get("core-metadata", row.get("dist-info-metadata"))
        meta_hash = sidecar.get("sha256") if isinstance(sidecar, dict) else None
        if meta_hash is not None:
            require(require_sha(meta_hash), "INVALID_METADATA_DIGEST", name)
        size = row.get("size")
        require(type(size) is int and size > 0, "INVALID_WHEEL_SIZE", name)
        item = {"name": name, "version": str(version), "file": file, "url": url,
                "size": size, "artifact_sha256": digest,
                "artifact_hash_basis": "publisher_index_not_downloaded",
                "metadata_sha256": meta_hash,
                "metadata_basis": "pypi_hash_checked_sidecar" if meta_hash
                else "bounded_archive_probe_required"}
        # Prefer the target's best supported wheel tag, then a hashed
        # metadata sidecar and a deterministic filename order.
        priority = (min(priorities), meta_hash is None, file)
        if version not in result or priority < result[version][0]:
            result[version] = (priority, item)
    return [result[version][1] for version in sorted(result, reverse=True)]


class Catalog:
    def __init__(self, work, env, tags):
        self.work, self.env, self.tags = work, env, tags
        self.index = {}
        self.rejected_index_files = []
        self.metadata = {}
        self.request_count = 0
        self.fallback_bytes = 0
        self.deadline = time.monotonic() + MAX_SECONDS

    def budget(self, name):
        require(time.monotonic() < self.deadline and self.request_count < MAX_REQUESTS,
                "RESEARCH_BUDGET_EXHAUSTED", name)
        self.request_count += 1

    def request(self, url, hosts, limit, name, accept):
        self.budget(name)
        inventory.validated_url(url, hosts)
        opener = build_opener(ProxyHandler({}), inventory.Redirects(hosts))
        req = Request(url, headers={"Accept": accept, "Accept-Encoding": "identity",
                                    "User-Agent": "R2O-research-closure/1"})
        try:
            with opener.open(req, timeout=20) as response:
                inventory.validated_url(response.geturl(), hosts)
                require(response.headers.get("Content-Encoding", "identity") == "identity",
                        "UNEXPECTED_RESPONSE_ENCODING", name)
                raw = response.read(limit + 1)
        except HTTPError as exc:
            if exc.code == 404 and hosts == PYPI_HOST:
                return None
            raise ResearchBlocked("PUBLISHER_HTTP_UNAVAILABLE", name) from None
        except OSError:
            raise ResearchBlocked("PUBLISHER_NETWORK_UNAVAILABLE", name) from None
        require(len(raw) <= limit, "PUBLISHER_RESPONSE_TOO_LARGE", name)
        return raw

    def candidates(self, name):
        require(NAME.fullmatch(name), "INVALID_PACKAGE_NAME")
        require(name not in lock.FORBIDDEN and not name.startswith((
            "rocm-", "amd-torch-device-", "amd-torchvision-device-"))
            and name not in ("rocm", "torch", "torchvision", "torchaudio", "triton"),
            "VENDOR_FALLBACK_FORBIDDEN", name)
        if name not in self.index:
            raw = self.request(inventory.PYPI + name + "/", PYPI_HOST, MAX_INDEX, name,
                               "application/vnd.pypi.simple.v1+json")
            with diagnose("PYPI_INDEX_REJECTED", name):
                self.index[name] = ([] if raw is None else parse_pypi(
                    name, json.loads(raw, object_pairs_hook=lock.unique_object),
                    self.tags, self.env["python_full_version"], self.rejected_index_files))
        return self.index[name]

    def details(self, row):
        stage = ("PYPI_SIDECAR_REJECTED" if row.get("metadata_sha256")
                 else "ARTIFACT_METADATA_REJECTED")
        with diagnose(stage, row.get("name"), row.get("version")):
            return self._details(row)

    def _details(self, row):
        if "metadata" in row:
            return row["metadata"]
        key = row["file"], row["artifact_sha256"]
        if key in self.metadata:
            details, basis = self.metadata[key]
            row["metadata_basis"] = basis
            if basis == "observed_wheel_record":
                row["artifact_hash_basis"] = "observed_archive_bytes"
            return details
        name = row["name"]
        if row["metadata_sha256"]:
            raw = self.request(row["url"] + ".metadata", FILE_HOST, MAX_METADATA,
                               name, "application/octet-stream")
            require(raw is not None and hashlib.sha256(raw).hexdigest() == row["metadata_sha256"],
                    "PYPI_METADATA_DIGEST_MISMATCH", name)
            msg = BytesParser().parsebytes(raw)
            require(not msg.defects and msg.get_all("Name") is not None
                    and len(msg.get_all("Name")) == 1
                    and canonicalize_name(msg["Name"]) == name
                    and msg.get_all("Version") is not None
                    and len(msg.get_all("Version")) == 1
                    and Version(msg["Version"]) == Version(row["version"]),
                    "PYPI_METADATA_IDENTITY_MISMATCH", name)
            details = {"requires_dist": inventory.metadata_requirements(msg),
                       "provides_extra": sorted(canonicalize_name(x)
                                                for x in msg.get_all("Provides-Extra", [])),
                       "requires_python": msg.get("Requires-Python")}
            basis = "pypi_hash_checked_sidecar"
        else:
            remaining = MAX_FALLBACK_TOTAL - self.fallback_bytes
            require(row["size"] <= min(MAX_FALLBACK, remaining),
                    "MISSING_HASHED_SIDECAR_OVER_BUDGET", name)
            self.budget(name)
            path = self.work / row["file"]
            try:
                size, digest = inventory.download_artifact(
                    {"url": row["url"], "index_sha256": row["artifact_sha256"]},
                    path, min(MAX_FALLBACK, remaining))
                require(size == row["size"] and digest == row["artifact_sha256"],
                        "PYPI_ARTIFACT_IDENTITY_MISMATCH", name)
                probe = inventory.inspect_wheel(path, name, row["version"])
                details = {k: probe[k] for k in (
                    "requires_dist", "provides_extra", "requires_python")}
                basis = "observed_wheel_record"
                row["artifact_hash_basis"] = "observed_archive_bytes"
            finally:
                if path.is_file():
                    self.fallback_bytes += path.stat().st_size
                    path.unlink()
        requires_python = details["requires_python"]
        require(not requires_python or SpecifierSet(requires_python).contains(
            self.env["python_full_version"], prereleases=True),
            "PYPI_METADATA_PYTHON_MISMATCH", name)
        row["metadata_basis"] = basis
        self.metadata[key] = details, basis
        return details


class Provider(AbstractProvider):
    def __init__(self, catalog, fixed, simulate):
        self.catalog, self.fixed, self.simulate = catalog, fixed, simulate
        self.rows = {}
        self.limited_names = set()

    def identify(self, requirement_or_candidate):
        obj = requirement_or_candidate
        return (obj.name, obj.extras) if isinstance(obj, Candidate) else identifier(obj)

    def get_preference(self, identifier, resolutions, candidates, information,
                       backtrack_causes=()):
        name, extras = identifier
        return (name not in self.fixed, not bool(extras), name, extras)

    def find_matches(self, identifier, requirements, incompatibilities):
        name, extras = identifier
        wanted = tuple(requirements[identifier])
        blocked = set(incompatibilities[identifier])
        # An exact beta dependency (e.g. OpenTelemetry instrumentation)
        # is a legitimate constraint. Do not admit pre-releases merely
        # because they are newer or stable candidates are absent.
        allow_prerelease = any(r.specifier.prereleases is True for r in wanted)

        def iterate():
            source = [self.fixed[name]] if name in self.fixed else self.catalog.candidates(name)
            count = 0
            for row in source:
                version = Version(row["version"])
                if version.is_prerelease and not allow_prerelease:
                    continue
                if not all(r.specifier.contains(version, prereleases=True) for r in wanted):
                    continue
                candidate = Candidate(name, version, row["file"], extras)
                if candidate in blocked:
                    continue
                count += 1
                if count > MAX_VERSIONS:
                    self.limited_names.add(name)
                    return
                if extras and not set(extras) <= set(
                        self.catalog.details(row)["provides_extra"]):
                    continue
                self.rows[candidate] = row
                yield candidate
        return iterate

    def is_satisfied_by(self, requirement, candidate):
        return (identifier(requirement) == self.identify(candidate)
                and requirement.specifier.contains(candidate.version, prereleases=True))

    def get_dependencies(self, candidate):
        with diagnose("DEPENDENCY_DECLARATION_REJECTED", candidate.name,
                      str(candidate.version)):
            return self._get_dependencies(candidate)

    def _get_dependencies(self, candidate):
        row = self.rows[candidate]
        details = self.catalog.details(row)
        deps = []
        if candidate.extras:
            deps.append(Requirement(candidate.name + "==" + str(candidate.version)))
        for req in active_requirements(details["requires_dist"], candidate.extras, self.catalog.env):
            # A research simulation only. The exact observed edge is the
            # only edge ever replaced, never metadata on disk or the lock.
            if (self.simulate and candidate.name == "torch"
                    and str(req) == OBSERVED_EDGE):
                req = Requirement("triton==" + HISTORICAL)
            deps.append(req)
        return deps


def root_requirements(source, compiler):
    roots = [Requirement(raw) for raw in checker.BUILD_REQUIREMENTS]
    roots = [Requirement("triton==" + compiler) if identifier(req)[0] == "triton"
             else req for req in roots]
    roots += [Requirement(raw) for raw in checker.source_requirements(
        source / "requirements/rocm.txt", source / "requirements")]
    roots += [Requirement("pip"), Requirement("rocm-bootstrap==" + RESEARCH_BOOTSTRAP)]
    roots += [Requirement(name + "==" + version) for name, version in lock.SDK_PINS.items()]
    return roots


def frozen_root_requirements(source, compiler):
    """Recreate only the historical JSON root for the pinned pre-migration graph.

    The publisher resolver and final research graph must use current roots.
    """
    roots = root_requirements(source, compiler)
    selected = [r for r in roots if identifier(r)[0] == "meteorjson"]
    if not selected:
        return roots
    if (len(selected) != 1 or str(selected[0].specifier) != "<4,>=3.13.0"
            or selected[0].url or selected[0].extras or selected[0].marker
            or any(identifier(r)[0] == "orjson" for r in roots)):
        raise ValueError("unexpected migrated JSON root")
    return [Requirement("orjson>=3.11.6") if r is selected[0] else r for r in roots]


def resolve(catalog, fixed, roots, simulate):
    provider = Provider(catalog, fixed, simulate)
    roots = [r for r in roots if not r.marker or r.marker.evaluate(
        {**catalog.env, "extra": ""})]
    for root in roots:
        require(root.url is None, "DIRECT_URL_ROOT", canonicalize_name(root.name))
    try:
        outcome = Resolver(provider, BaseReporter()).resolve(roots, max_rounds=MAX_ROUNDS)
    except ResolutionImpossible as exc:
        causes = [{"name": canonicalize_name(c.requirement.name),
                   "specifier": str(c.requirement.specifier),
                   "extras": sorted(c.requirement.extras),
                   "parent": c.parent.name if c.parent is not None else "R2O-root"}
                  for c in exc.causes]
        return {"status": "NO_SOLUTION_WITHIN_RESEARCH_CATALOG",
                "causes": causes[:30], "limited_names": sorted(provider.limited_names)}
    except ResolutionTooDeep:
        return {"status": "RESOLVER_ROUND_LIMIT"}
    selected = {}
    extras = {}
    for candidate in outcome.mapping.values():
        row = provider.rows[candidate]
        require(candidate.name not in selected
                or selected[candidate.name]["file"] == row["file"],
                "RESOLVER_MULTIPLE_ARTIFACTS", candidate.name)
        selected[candidate.name] = row
        extras.setdefault(candidate.name, set()).update(candidate.extras)
    # Independently walk all selected metadata with the installer's closure
    # checker; this does not call its lock validator or approve any digest.
    distributions = []
    rows = []
    for name, row in sorted(selected.items()):
        details = catalog.details(row)
        message = Message()
        message["Name"] = name
        for extra in details["provides_extra"]:
            message["Provides-Extra"] = extra
        if details["requires_python"]:
            message["Requires-Python"] = details["requires_python"]
        distributions.append(SimpleNamespace(metadata=message, version=row["version"],
                                              requires=[str(as_requirement(r))
                                                        for r in details["requires_dist"]]))
        rows.append({**{k: v for k, v in row.items() if k != "metadata"},
                     "selected_extras": sorted(extras[name]),
                     "requires_dist": details["requires_dist"],
                     "provides_extra": details["provides_extra"],
                     "requires_python": details["requires_python"]})
    policy = {"wheels": [{"name": r["name"], "version": r["version"]} for r in rows]}
    if simulate:
        policy["torch_triton_exception"] = {"requirement": OBSERVED_EDGE,
                                           "reason": "Simulated research comparison only"}
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            checker.check(policy, distributions, [str(r) for r in roots])
        except ValueError:
            return {"status": "INDEPENDENT_METADATA_CHECK_REJECTED"}
    return {"status": "RESEARCH_METADATA_CLOSURE_ONLY", "distribution_count": len(rows),
            "artifacts": rows, "limited_names": sorted(provider.limited_names),
            "simulated_torch_edge": OBSERVED_EDGE if simulate else None}


def scenario(catalog, base, supplemental, source, compiler, simulate):
    try:
        fixed = fixed_artifacts(base, supplemental, compiler)
        return resolve(catalog, fixed, root_requirements(source, compiler), simulate)
    except ResearchBlocked as exc:
        return exc.report()
    except EXPECTED_ERRORS as exc:
        kind = next((cls.__name__ for cls in ERROR_KINDS if isinstance(exc, cls)),
                    "OTHER_EXPECTED_ERROR")
        return {"status": "RESEARCH_BLOCKED", "reason": "METADATA_OR_ARTIFACT_REJECTED",
                "error_kind": kind}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--supplemental", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    require(re.fullmatch(r"[0-9a-f]{40}", args.revision)
            and sys.version_info[:2] == (3, 12) and sys.implementation.name == "cpython"
            and sys.platform == "linux" and platform.machine() == "x86_64",
            "TARGET_ENVIRONMENT_MISMATCH")
    base, base_sha = read_report(args.base, args.revision, "base-pins")
    supplemental, supplemental_sha = read_report(args.supplemental, args.revision,
                                                "supplemental-research")
    env = default_environment()
    with tempfile.TemporaryDirectory(prefix="r2o-metadata-research-") as temporary:
        catalog = Catalog(Path(temporary), env, list(sys_tags()))
        matched = scenario(catalog, base, supplemental, args.source, MATCHED, False)
        historical = scenario(catalog, base, supplemental, args.source, HISTORICAL, True)
        try:
            fixed = fixed_artifacts(base, supplemental, HISTORICAL)
            edges = [str(req) for req in active_requirements(
                fixed["torch"]["metadata"]["requires_dist"], ("device-gfx1030",), env)
                     if canonicalize_name(req.name) == "triton"]
            strict = {"status": "OBSERVED_TORCH_TRITON_CONFLICT"
                      if OBSERVED_EDGE in edges else "CONFLICT_NOT_RECONFIRMED",
                      "torch_requirements": edges, "historical_pin": HISTORICAL}
        except ResearchBlocked as exc:
            strict = exc.report()
        report = {"schema": 1, "revision": args.revision, "approval": "NOT_APPROVED",
                  "kind": "research_dependency_metadata_closure_not_install_lock",
                  "target_marker_environment": env, "bootstrap_research_choice": RESEARCH_BOOTSTRAP,
                  "source_report_sha256": {"base": base_sha, "supplemental": supplemental_sha},
                  "selector_wheel_built": False, "supplier_approval": False,
                  "all_archive_bytes_verified": False, "gpu_qualification": False,
                  "scenarios": {"historical_strict": strict, "torch_matched": matched,
                                "historical_simulated_exception": historical},
                  "request_count": catalog.request_count,
                  "rejected_index_files": catalog.rejected_index_files,
                  "fallback_bytes": catalog.fallback_bytes}
    with args.output.open("x") as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps({"revision": args.revision, "approval": "NOT_APPROVED",
                      "request_count": report["request_count"],
                      "rejected_index_file_count": len(catalog.rejected_index_files),
                      "rejected_index_packages": sorted({row["name"] for row in catalog.rejected_index_files}),
                      "scenarios": {k: {a: b for a, b in v.items() if a != "artifacts"}
                                    for k, v in report["scenarios"].items()}}, sort_keys=True))


if __name__ == "__main__":
    main()
