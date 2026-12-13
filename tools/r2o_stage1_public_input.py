# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reconstruct the frozen research graphs using public publishers only.

The pin list contains public distribution identities/extras, not private reports.
Fingerprints cover every original graph field (including artifact and metadata
hashes, URLs, sizes and requirements). Changed publisher data is a blocker, not
permission to select a replacement. No candidate execution occurs here.
"""
import hashlib
import json
import re
from pathlib import Path

from packaging.version import Version

PINS_SHA = "803c11598f4f68d44a4a3b4af2f316534d5942b0986c0d7876269fad64450f9f"
GRAPH_SHA = {
    "torch_matched": "15109d06c4fd4aa562c1eb996c279c21e10ed1ed444ef390badbcdfcf770bd87",
    "historical_simulated_exception": "86b74e3a9d211055be53e414bbd5c1549cd915f126cb01a2c814a215edc84daa",
}
MATCHED = "3.8.0+git669b31ac.rocm10.1.0"
HISTORICAL = "3.8.0+git669b31ac.rocm10.0.0"
NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
FIELDS = ("requires_dist", "provides_extra", "requires_python")

# Disclosed affected orjson is an inert historical comparator only. Its exact
# public publisher metadata row is preserved from the hash-verified baseline;
# do not download its wheel, install it, or relax general yanked-wheel policy.
ORJSON_METADATA_SHA = "d806facfed9eb250aadc0004abbbd54aeec788237f93f3fb866764e75af38afa"
ORJSON_METADATA = {
    "artifact_hash_basis": "publisher_index_not_downloaded",
    "artifact_sha256": "bceadfd314bd238f584fc229a4bbaf0e573597e7a026dec5429fbf29fd66c641",
    "file": "orjson-3.13.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "metadata_basis": "pypi_hash_checked_sidecar",
    "metadata_sha256": "4b64a33cb3c47299ae9afe9919c67fb5159e89d086857a4fe74c727044c98612",
    "name": "orjson",
    "provides_extra": [],
    "requires_dist": [],
    "requires_python": ">=3.10",
    "selected_extras": [],
    "size": 130612,
    "url": "https://files.pythonhosted.org/packages/ea/8c/bb07c368abbf4021c4cd01c12edb526e00090f7f750ff1b88da6e6b6c7a6/orjson-3.13.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "version": "3.13.0"
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_pins(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 16384,
            "invalid public pin file")
    raw = path.read_bytes()
    require(sha(raw) == PINS_SHA, "public pin digest mismatch")
    pins = {}
    for line in raw.decode("ascii").splitlines():
        parts = line.split(" ")
        require(len(parts) in (2, 3), "invalid public pin row")
        name, version = parts[:2]
        extras = parts[2].split(",") if len(parts) == 3 else []
        require(NAME.fullmatch(name) and name not in pins and str(Version(version)) == version
                and extras == sorted(set(extras)) and all(NAME.fullmatch(x) for x in extras),
                "invalid public pin identity")
        pins[name] = (version, extras)
    require(len(pins) == 227 and list(pins) == sorted(pins)
            and pins["triton"] == (MATCHED, []), "incomplete public pin inventory")
    return pins


def graph_digest(graph):
    return sha((json.dumps(graph, sort_keys=True, separators=(",", ":")) + "\n").encode())


def historical_orjson(version, extras):
    require(version == "3.13.0" and extras == [] and
            graph_digest(ORJSON_METADATA) == ORJSON_METADATA_SHA,
            "historical orjson comparator differs")
    return json.loads(json.dumps(ORJSON_METADATA))


def graph_row(name, version, extras, row, details):
    require(row["name"] == name and row["version"] == version
            and set(extras) <= set(details["provides_extra"]), "public artifact identity mismatch")
    return {**{k: v for k, v in row.items() if k != "metadata"},
            "selected_extras": extras, **{k: details[k] for k in FIELDS}}


def verify_graphs(graphs, pins):
    require(set(graphs) == set(GRAPH_SHA), "unexpected public graph scopes")
    a, b = (graphs[k] for k in GRAPH_SHA)
    require(set(a) == set(b) == set(pins) and
            [n for n in sorted(a) if a[n] != b[n]] == ["triton"],
            "public graphs are not compiler-only comparators")
    require(all(graph_digest(graphs[k]) == v for k, v in GRAPH_SHA.items()),
            "public publisher graph differs from frozen fingerprint")
    return dict(GRAPH_SHA)


def reconstruct(pins, source, revision, work, progress):
    # Import only reviewed repository tools. Their network limits, URL
    # restrictions and wheel parsers remain in force.
    from packaging.tags import sys_tags
    import r2o_dependency_closure as closure
    import r2o_dependency_inventory as inventory
    import r2o_stage1_research as stage1

    env = closure.default_environment()
    require(env["python_full_version"] == "3.12.3" and env["sys_platform"] == "linux"
            and env["implementation_name"] == "cpython" and env["platform_machine"] == "x86_64"
            and closure.MATCHED == MATCHED and closure.HISTORICAL == HISTORICAL,
            "public baseline target environment mismatch")
    progress["phase"] = "PUBLIC_VENDOR_PROBE"
    probe_work = work / "publisher-probe"
    probe_work.mkdir(mode=0o700)
    base = inventory.probe(inventory.inventory(revision), probe_work)
    extra = inventory.probe(inventory.inventory(revision, supplemental=True), probe_work)
    fixed = closure.fixed_artifacts(base, extra, MATCHED)
    old = closure.fixed_artifacts(base, extra, HISTORICAL)
    require(set(fixed) == set(old) and set(fixed) <= set(pins)
            and [n for n in sorted(fixed) if fixed[n] != old[n]] == ["triton"],
            "public fixed artifact comparison differs")
    progress["phase"] = "PUBLIC_SIDECAR_RECONSTRUCTION"
    catalog = closure.Catalog(work, env, list(sys_tags()))
    matched = {}
    for name, (version, extras) in pins.items():
        if name == "orjson":
            matched[name] = historical_orjson(version, extras)
            progress["historical_orjson_metadata_only"] = True
            progress["reconstructed_count"] = len(matched)
            continue
        if name in fixed:
            row = fixed[name]
            details = row["metadata"]
        else:
            rows = [r for r in catalog.candidates(name) if r["version"] == version]
            require(len(rows) == 1 and rows[0]["metadata_basis"] == "pypi_hash_checked_sidecar",
                    "exact pinned public sidecar unavailable")
            row = rows[0]
            details = catalog.details(row)
        matched[name] = graph_row(name, version, extras, row, details)
        progress["reconstructed_count"] = len(matched)
    historical = {**matched, "triton": graph_row("triton", HISTORICAL, [], old["triton"],
                                                  old["triton"]["metadata"])}
    graphs = {"torch_matched": matched, "historical_simulated_exception": historical}
    progress["phase"] = "PUBLIC_GRAPH_FINGERPRINT_VERIFICATION"
    progress["observed_graph_sha256"] = {k: graph_digest(g) for k, g in graphs.items()}
    verify_graphs(graphs, pins)
    for scope, compiler in (("torch_matched", MATCHED), ("historical_simulated_exception", HISTORICAL)):
        require(stage1.graph_check(graphs[scope], closure.frozen_root_requirements(source, compiler), scope),
                "public baseline metadata graph rejected")
    progress["phase"] = "PUBLIC_BASELINE_RECONSTRUCTED"
    return graphs, env


def main():
    import argparse
    import os
    import subprocess
    import tempfile

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    require(os.getuid() != 0 and re.fullmatch(r"[0-9a-f]{40}", args.revision),
            "invalid public research invocation")
    summary = {"schema": 1, "revision": args.revision, "approval": "NOT_APPROVED",
               "status": "PUBLIC_BASELINE_REVIEW_REQUIRED", "phase": "PUBLIC_SOURCE_VERIFICATION",
               "reconstructed_count": 0, "pin_sha256": PINS_SHA,
               "private_artifact_ingested": False, "candidate_execution_performed": False,
               "historical_orjson_metadata_only": False,
               "production_lock_created": False, "native_abi_qualified": False,
               "gpu_qualified": False}
    try:
        require(subprocess.check_output(["git", "-C", str(args.source), "rev-parse", "HEAD"],
                                        text=True, timeout=30).strip() == args.revision,
                "public source revision mismatch")
        subprocess.run(["git", "-C", str(args.source), "diff", "--quiet", "HEAD", "--"],
                       check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pins = load_pins(args.source / "tools/r2o_stage1_public_pins.txt")
        with tempfile.TemporaryDirectory(prefix="r2o-public-baseline-") as tmp:
            reconstruct(pins, args.source, args.revision, Path(tmp), summary)
        summary["status"] = "PUBLIC_BASELINE_RECONSTRUCTED_NOT_APPROVED"
    except Exception:
        # Only controlled phases/counts/digests leave this process. Do not
        # print publisher responses, exception values, paths or raw reports.
        pass
    with args.output.open("x") as stream:
        json.dump(summary, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return 0 if summary["status"] == "PUBLIC_BASELINE_RECONSTRUCTED_NOT_APPROVED" else 1


if __name__ == "__main__":
    # Isolated Python (-I) excludes the script directory from sys.path.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
