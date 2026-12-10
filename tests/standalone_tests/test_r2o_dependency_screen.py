# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "r2o_dependency_screen", ROOT / "tools/r2o_dependency_screen.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_graph_comparison_identifies_noncompiler_drift():
    a = {"triton": {"version": "1", "artifact_sha256": "a"},
         "other": {"version": "1", "artifact_sha256": "b"}}
    b = {"triton": {"version": "2", "artifact_sha256": "c"},
         "other": a["other"]}
    assert mod.compare_graphs(a, b)["only_triton_differs"]
    b["other"] = {"version": "1", "artifact_sha256": "d"}
    assert not mod.compare_graphs(a, b)["only_triton_differs"]
    assert mod.compare_graphs(a, {})["status"] == "COMPARISON_BLOCKED"


def test_advisory_pagination_and_exact_public_identity_only():
    calls = []
    queries = {("fixture", "1.0"): [{"basis": "exact_reported_version"}],
               ("other", "2.0"): []}

    def request(payload):
        calls.append(payload)
        if len(calls) == 1:
            return {"results": [{"vulns": [{"id": "GHSA-fixture-1"}],
                                "next_page_token": "next"}, {}]}
        return {"results": [{"vulns": [{"id": "CVE-2026-1234"}]}]}

    result = mod.screen(queries, request)
    assert len(calls) == 2
    assert calls[1] == [{"package": {"ecosystem": "PyPI", "name": "fixture"},
                         "version": "1.0", "page_token": "next"}]
    assert result[0]["advisory_ids"] == ["CVE-2026-1234", "GHSA-fixture-1"]
    assert all(row["status"] == "QUERIED" for row in result)


@pytest.mark.parametrize("result", [{"results": []}, {"results": [{"error": "failed"}]},
                                   {"results": [{"next_page_token": "repeat"}]}])
def test_malformed_or_incomplete_advisory_response_never_passes(result):
    queries = {("fixture", "1.0"): []}
    rows = mod.screen(queries, lambda _: result)
    assert rows[0]["status"] == "INCOMPLETE"


def test_vendor_local_version_comparison_is_explicit_not_equivalence():
    fixture = {"packages": [{"name": "torch", "version": "2.13.0+rocm10.1.0",
                             "probe": {"status": "WHEEL_RECORD_VERIFIED_NOT_APPROVED",
                                       "observed_sha256": "a" * 64},
                             "candidates": [{"url": "https://stable.repo.amd.com/file.whl"}]}]}
    queries = mod.query_inventory(fixture, {"packages": []}, {})
    assert set(queries) == {("torch", "2.13.0+rocm10.1.0"), ("torch", "2.13.0")}
    assert queries[("torch", "2.13.0")][0]["basis"] == "public_version_comparator"
    fixture["packages"][0]["name"] = "vllm"
    with pytest.raises(ValueError, match="public package"):
        mod.query_inventory(fixture, {"packages": []}, {})
