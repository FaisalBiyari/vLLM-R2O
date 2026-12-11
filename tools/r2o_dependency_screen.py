# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare unapproved research graphs and screen public package identities via OSV.

No installation, private package queries, automatic exceptions or release
approval. An empty advisory response is not evidence of absence of defects.
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2o_dependency_closure import HISTORICAL, MATCHED, read_report  # noqa: E402
from r2o_dependency_inventory import validated_url  # noqa: E402
from r2o_install_lock import unique_object  # noqa: E402

OSV_URL = "https://api.osv.dev/v1/querybatch"
MAX_RESPONSE = 16 * 1024 * 1024
MAX_QUERIES = 2500
BATCH = 64
MAX_PAGES = 10
NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
SHA = re.compile(r"[0-9a-f]{64}")
ADVISORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
COMPLETE = "RESEARCH_METADATA_CLOSURE_ONLY"
SCENARIOS = ("torch_matched", "historical_simulated_exception")
SOURCE_HOSTS = {"files.pythonhosted.org", "pypi.org", "stable.repo.amd.com"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(row):
    name, version = row["name"], row["version"]
    require(isinstance(name, str) and NAME.fullmatch(name)
            and name not in ("vllm", "alu-attn") and isinstance(version, str)
            and len(version) <= 128 and str(Version(version)) == version,
            "invalid public package identity")
    return name, version


def graph_rows(report, scenario):
    data = report["scenarios"][scenario]
    if data["status"] != COMPLETE:
        require("artifacts" not in data, "partial graph masquerades as resolved")
        return {}
    rows = data["artifacts"]
    require(isinstance(rows, list) and 0 < len(rows) <= 1024
            and data["distribution_count"] == len(rows), "invalid graph inventory")
    result = {}
    for row in rows:
        name, version = identity(row)
        require(name not in result and SHA.fullmatch(row["artifact_sha256"]),
                "duplicate graph package or invalid digest")
        parts = validated_url(row["url"], SOURCE_HOSTS)
        from urllib.parse import unquote
        require(unquote(parts.path.rsplit("/", 1)[-1]) == row["file"],
                "invalid graph publisher identity")
        if name == "rocm":
            require(row["metadata_basis"] == "selector_pkg_info_not_built"
                    and row["file"] == "rocm-" + version + ".tar.gz",
                    "selector cannot be treated as a built wheel")
        else:
            package, ver, _, _ = parse_wheel_filename(row["file"])
            require(package == name and ver == Version(version), "invalid graph wheel identity")
        result[name] = row
    expected = MATCHED if scenario == "torch_matched" else HISTORICAL
    require(result["triton"]["version"] == expected, "incorrect compiler scenario")
    return result


def compare_graphs(a, b):
    if not a or not b:
        return {"status": "COMPARISON_BLOCKED", "both_graphs_resolved": False}
    added, removed = sorted(b.keys() - a.keys()), sorted(a.keys() - b.keys())
    different = []
    for name in sorted(a.keys() & b.keys()):
        keys = ("version", "file", "artifact_sha256", "selected_extras",
                "requires_dist", "provides_extra", "requires_python")
        fields = [key for key in keys if a[name].get(key) != b[name].get(key)]
        if fields:
            different.append({"name": name, "fields": fields})
    return {"status": "RESEARCH_COMPARISON_ONLY", "both_graphs_resolved": True,
            "matched_count": len(a), "historical_count": len(b),
            "only_historical": added, "only_matched": removed, "changed": different,
            "only_triton_differs": not added and not removed
            and [r["name"] for r in different] == ["triton"],
            "runtime_equivalence_established": False}


def inspected_rows(report):
    for row in report["packages"]:
        probe = row.get("probe", {})
        if probe.get("status") not in ("WHEEL_RECORD_VERIFIED_NOT_APPROVED",
                                       "SELECTOR_INSPECTED_NOT_BUILT"):
            continue
        require(SHA.fullmatch(probe["observed_sha256"]), "invalid observed digest")
        name, version = identity(row)
        require(len(row["candidates"]) == 1, "ambiguous publisher candidate")
        candidate = row["candidates"][0]
        validated_url(candidate["url"], SOURCE_HOSTS)
        yield name, version


def query_inventory(base, supplemental, graphs):
    """Send only public publisher name/version pairs, not hashes, paths or repo IDs."""
    selected = {}
    def add(name, version, scope):
        selected.setdefault((name, version), set()).add(scope)
    for kind, report in (("base_publisher_probe", base), ("supplemental_publisher_probe", supplemental)):
        for name, version in inspected_rows(report):
            add(name, version, kind)
    for scope, rows in graphs.items():
        for row in rows.values():
            add(*identity(row), scope)
    require(bool(selected) and len(selected) <= MAX_QUERIES, "empty or oversized query inventory")
    queries = {}
    for (name, version), scopes in sorted(selected.items()):
        ver = Version(version)
        # Query the exact identity first. For a local binary build, also
        # query the public upstream version, explicitly as an approximation.
        for basis, query_version in (("exact_reported_version", version),
                                      *([("public_version_comparator", ver.public)]
                                        if ver.local is not None else [])):
            key = name, query_version
            queries.setdefault(key, []).append({
                "observed_version": version, "basis": basis, "scopes": sorted(scopes)})
    require(len(queries) <= MAX_QUERIES, "query limit exceeded")
    return queries


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("OSV redirects are not accepted")


def post(queries):
    body = json.dumps({"queries": queries}, separators=(",", ":")).encode()
    req = Request(OSV_URL, data=body, method="POST",
                  headers={"Content-Type": "application/json", "Accept-Encoding": "identity",
                           "User-Agent": "R2O-prequalification-advisory-screen/1"})
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(req, timeout=45) as response:
        require(response.geturl() == OSV_URL
                and response.headers.get("Content-Encoding", "identity") == "identity",
                "unexpected advisory response origin")
        raw = response.read(MAX_RESPONSE + 1)
    require(len(raw) <= MAX_RESPONSE, "oversized advisory response")
    return json.loads(raw, object_pairs_hook=unique_object)


def screen(queries, request=post, ecosystem="PyPI"):
    require(ecosystem in ("PyPI", "Debian:13", "crates.io"), "unsupported advisory ecosystem")
    require(len(queries) <= MAX_QUERIES, "invalid advisory query count")
    if ecosystem == "Debian:13":
        require(all(re.fullmatch(r"[a-z0-9][a-z0-9+.-]{0,127}", name) and
                    re.fullmatch(r"[0-9][A-Za-z0-9.+:~\-]{0,127}", version)
                    for name, version in queries), "invalid Debian source identity")
    if ecosystem == "crates.io":
        require(all(re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name)
                    and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]{1,80})?", version)
                    for name, version in queries), "invalid Rust crate identity")
    reports = {}
    keys = sorted(queries)
    for start in range(0, len(keys), BATCH):
        pending = {key: None for key in keys[start:start+BATCH]}
        seen = {key: set() for key in pending}
        findings = {key: set() for key in pending}
        for _ in range(MAX_PAGES):
            if not pending:
                break
            order = list(pending)
            payload = [{"package": {"ecosystem": ecosystem, "name": name}, "version": version,
                        **({"page_token": pending[(name, version)]}
                           if pending[(name, version)] is not None else {})}
                       for name, version in order]
            try:
                data = request(payload)
                results = data["results"]
                require(isinstance(results, list) and len(results) == len(order),
                        "advisory response cardinality mismatch")
                next_page = {}
                for key, result in zip(order, results):
                    require(isinstance(result, dict) and set(result) <= {"vulns", "next_page_token"},
                            "unexpected advisory result schema")
                    vulns = result.get("vulns", [])
                    require(isinstance(vulns, list), "malformed advisory records")
                    for vuln in vulns:
                        ident = vuln["id"]
                        require(isinstance(ident, str) and ADVISORY.fullmatch(ident),
                                "invalid advisory ID")
                        findings[key].add(ident)
                    token = result.get("next_page_token")
                    if token is not None:
                        require(isinstance(token, str) and 0 < len(token) <= 8192
                                and token not in seen[key], "invalid or repeated page token")
                        seen[key].add(token)
                        next_page[key] = token
                pending = next_page
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                # Mark the entire batch incomplete; never treat failed
                # requests, truncation or malformed results as no matches.
                pending = {key: None for key in findings}
                break
        for key, ids in findings.items():
            reports[key] = {"status": "INCOMPLETE" if key in pending else "QUERIED",
                            "advisory_ids": sorted(ids)}
    return [{"name": name, "query_version": version,
             "observations": queries[(name, version)], **reports[(name, version)]}
            for name, version in keys]


def read_closure(path, revision, base_hash, supplemental_hash):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 16 * 1024 * 1024,
            "invalid closure report")
    raw = path.read_bytes()
    data = json.loads(raw, object_pairs_hook=unique_object)
    require(data.get("schema") == 1 and data.get("revision") == revision
            and data.get("approval") == "NOT_APPROVED"
            and data.get("kind") == "research_dependency_metadata_closure_not_install_lock"
            and data.get("source_report_sha256") == {"base": base_hash, "supplemental": supplemental_hash},
            "closure does not identify publisher reports")
    return data, hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "supplemental", "closure", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        require(re.fullmatch(r"[0-9a-f]{40}", args.revision), "invalid source revision")
        base, bsha = read_report(args.base, args.revision, "base-pins")
        extra, esha = read_report(args.supplemental, args.revision, "supplemental-research")
        closure, csha = read_closure(args.closure, args.revision, bsha, esha)
        graphs = {scope: graph_rows(closure, scope) for scope in SCENARIOS}
        compare = compare_graphs(*(graphs[s] for s in SCENARIOS))
        queries = query_inventory(base, extra, graphs)
        results = screen(queries)
        completed = sum(r["status"] == "QUERIED" for r in results)
        count = sum(bool(r["advisory_ids"]) for r in results)
        ids = sorted({v for row in results for v in row["advisory_ids"]})
        report = {"schema": 1, "revision": args.revision, "approval": "NOT_APPROVED",
                  "queried_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "source_report_sha256": {"base": bsha, "supplemental": esha, "closure": csha},
                  "comparison": compare, "service": OSV_URL,
                  "graph_coverage": {s: len(rows) for s, rows in graphs.items()},
                  "query_count": len(results), "completed_query_count": completed,
                  "queries_with_matches": count, "distinct_advisory_ids": ids,
                  "status": "SCREEN_COMPLETE_REVIEW_REQUIRED" if completed == len(results)
                  else "SCREEN_INCOMPLETE", "results": results,
                  "limitations": ["Public PyPI advisory identities only; vendor and local builds may differ.",
                                  "No-match is not a security verdict. Native, OS and binary audit separate.",
                                  "No automatic fix, exception or installation approval."]}
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(json.dumps({k: v for k, v in report.items() if k not in ("results", "limitations")},
                         sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        parser.exit(1, "Advisory screening blocked by invalid input or output.\n")


if __name__ == "__main__":
    main()
