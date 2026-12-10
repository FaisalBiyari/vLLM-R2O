# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Export only validated, allowlisted CPU qualification evidence."""

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2o_ci_policy import (  # noqa: E402
    OFFLINE, require, validate_junit, validate_subtest_audit,
)


def regular_report(path, limit):
    require(path.is_file() and not path.is_symlink()
            and path.stat().st_size <= limit, "missing or invalid evidence input")
    return path


def export_evidence(source, destination, revision, tree):
    require(all(re.fullmatch(r"[0-9a-f]{40}", value) for value in (revision, tree)),
            "expected full revision and tree hashes")
    require(source.is_dir() and not source.is_symlink(), "invalid evidence source")
    require(not destination.exists() and not destination.is_symlink(),
            "evidence destination must be new")
    require(not destination.resolve().is_relative_to(source.resolve()),
            "evidence destination must be separate from raw reports")
    raw = json.loads(regular_report(source / "summary.json", 1024 * 1024).read_text())
    require(isinstance(raw, dict) and raw.get("profile") == "offline"
            and raw.get("status") == "PASS" and raw.get("revision") == revision
            and raw.get("tree") == tree, "CPU summary is not a matching pass")
    suites = raw.get("suites")
    require(isinstance(suites, list) and len(suites) == len(OFFLINE),
            "incomplete CPU evidence")

    # Revalidate all raw reports before creating any publishable output.
    clean = []
    for (name, files, selection), recorded in zip(OFFLINE, suites, strict=True):
        require(isinstance(recorded, dict) and recorded.get("suite") == name
                and recorded.get("files") == list(files)
                and recorded.get("selection") == selection,
                "CPU suite identity or selection mismatch")
        xml = regular_report(source / (name + ".xml"), 32 * 1024 * 1024)
        audit = validate_subtest_audit(source / (name + ".subtests.json"))
        counts = validate_junit(xml, "offline", name, audit, files)
        require(counts["expected_skips"] == 0 and counts["passed"] == counts["selected"],
                "CPU evidence contains non-passing cases")
        require(all(type(recorded.get(key)) is int and recorded[key] == value
                    for key, value in counts.items()), "CPU summary counts mismatch")
        require(type(recorded.get("passed_subtests")) is int
                and recorded["passed_subtests"] == audit["passed_subtests"],
                "CPU summary subtest count mismatch")
        clean.append({"suite": name, **counts,
                      "passed_subtests": audit["passed_subtests"]})

    # Never copy raw XML, test identifiers/parameters, captured output,
    # traceback text, arbitrary metadata, host paths or environment values.
    # Numbered synthetic case IDs preserve the independently validated counts.
    destination.mkdir(mode=0o700)
    for record in clean:
        name, count = record["suite"], record["passed"]
        suite = ET.Element("testsuite", name=name, tests=str(count),
                           failures="0", errors="0", skipped="0")
        for index in range(1, count + 1):
            ET.SubElement(suite, "testcase", classname="r2o." + name,
                          name=f"case-{index:05d}")
        ET.ElementTree(suite).write(destination / (name + ".xml"),
                                    encoding="utf-8", xml_declaration=True)
    summary = {"schema": 1, "profile": "offline", "revision": revision,
               "tree": tree, "status": "PASS", "suites": clean,
               "total_passed": sum(record["passed"] for record in clean),
               "total_passed_subtests": sum(record["passed_subtests"] for record in clean)}
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tree", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        export_evidence(args.input, args.output, args.revision, args.tree)
    except (OSError, ValueError, ET.ParseError):
        # Do not echo attacker-controlled report strings in the export step.
        parser.exit(1, "R2O CPU evidence export rejected\n")


if __name__ == "__main__":
    main()
