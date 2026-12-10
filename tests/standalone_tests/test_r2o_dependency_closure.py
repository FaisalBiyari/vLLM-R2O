# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""No network, package installation or execution in closure fixtures."""

import importlib.util
from pathlib import Path

import pytest
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.tags import Tag

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_dependency_closure",
                                            ROOT / "tools/r2o_dependency_closure.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def req(name, specifier="", extras=(), marker=None):
    return {"name": name, "specifier": specifier, "extras": list(extras), "marker": marker}


def item(name, version, requires=(), extras=()):
    return {"name": name, "version": version, "file": name + "-" + version + ".whl",
            "metadata": {"requires_dist": list(requires), "provides_extra": list(extras),
                         "requires_python": None}}


class FakeCatalog:
    env = default_environment()

    def __init__(self, records):
        self.records = records

    def candidates(self, name):
        return self.records.get(name, [])

    def details(self, row):
        return row["metadata"]


def test_transitive_extras_and_backtracking_with_single_version():
    roots = [Requirement("alpha[image]"), Requirement("beta<2")]
    records = {
        "alpha": [item("alpha", "2", [req("beta", ">=2", marker='extra == "image"')], ["image"]),
                  item("alpha", "1", [req("beta", "<2", marker='extra == "image"'),
                                      req("gamma", "==1")], ["image"])],
        "beta": [item("beta", "2"), item("beta", "1")],
        "gamma": [item("gamma", "1")],
    }
    result = module.resolve(FakeCatalog(records), {}, roots, False)
    assert result["status"] == "RESEARCH_METADATA_CLOSURE_ONLY"
    assert {r["name"]: r["version"] for r in result["artifacts"]} == {
        "alpha": "1", "beta": "1", "gamma": "1"}
    assert result["artifacts"][0]["selected_extras"] == ["image"]


def test_historical_exact_exception_is_only_a_simulation():
    fixed = {"torch": item("torch", "2.13", [req("triton", "==" + module.MATCHED)]),
             "triton": item("triton", module.HISTORICAL)}
    roots = [Requirement("torch"), Requirement("triton==" + module.HISTORICAL)]
    strict = module.resolve(FakeCatalog({}), fixed, roots, False)
    assert strict["status"] == "NO_SOLUTION_WITHIN_RESEARCH_CATALOG"
    simulated = module.resolve(FakeCatalog({}), fixed, roots, True)
    assert simulated["status"] == "RESEARCH_METADATA_CLOSURE_ONLY"
    assert simulated["simulated_torch_edge"] == module.OBSERVED_EDGE
    assert fixed["torch"]["metadata"]["requires_dist"][0]["specifier"] == "==" + module.MATCHED
    fixed["other"] = item("other", "1", [req("triton", "==" + module.MATCHED)])
    failed = module.resolve(FakeCatalog({}), fixed, [*roots, Requirement("other")], True)
    assert failed["status"] == "NO_SOLUTION_WITHIN_RESEARCH_CATALOG"


def test_missing_extra_or_foreign_direct_url_is_not_a_pass():
    records = {"alpha": [item("alpha", "1")]}
    result = module.resolve(FakeCatalog(records), {}, [Requirement("alpha[image]")], False)
    assert result["status"] == "NO_SOLUTION_WITHIN_RESEARCH_CATALOG"
    with pytest.raises(module.ResearchBlocked, match="DIRECT_URL_ROOT"):
        module.resolve(FakeCatalog(records), {}, [
            Requirement("alpha @ https://example.invalid/alpha.whl")], False)


def test_pypi_wheel_candidates_are_exact_target_and_not_yanked():
    def file(version, tag, yanked=False, host="files.pythonhosted.org"):
        name = f"fixture-{version}-{tag}.whl"
        return {"filename": name, "url": "https://" + host + "/a/" + name,
                "hashes": {"sha256": "a" * 64}, "core-metadata": {"sha256": "b" * 64},
                "requires-python": ">=3.12", "yanked": yanked, "size": 10}
    rows = [file("4", "cp313-cp313-linux_x86_64"), file("3", "py3-none-any", True),
            file("2", "py3-none-any"), file("1", "py3-none-any")]
    data = {"name": "fixture", "files": rows}
    candidates = module.parse_pypi("fixture", data, [Tag("py3", "none", "any")], "3.12.0")
    assert [row["version"] for row in candidates] == ["2", "1"]
    assert candidates[0]["artifact_hash_basis"] == "publisher_index_not_downloaded"
    with pytest.raises(ValueError):
        module.parse_pypi("fixture", {"name": "fixture", "files": [
            file("2", "py3-none-any", host="example.invalid")]},
            [Tag("py3", "none", "any")], "3.12.0")


def test_pypi_never_supplies_missing_amd_vendor_wheels(tmp_path):
    catalog = module.Catalog(tmp_path, default_environment(), [])
    for name in ("torch", "triton", "rocm-bootstrap", "amd-torch-device-gfx1030",
                 "vllm", "alu-attn"):
        with pytest.raises(module.ResearchBlocked, match="VENDOR_FALLBACK_FORBIDDEN"):
            catalog.candidates(name)


def test_index_major_version_and_duplicate_file_rejected():
    tags = [Tag("py3", "none", "any")]
    row = {"filename": "fixture-1-py3-none-any.whl",
           "url": "https://files.pythonhosted.org/a/fixture-1-py3-none-any.whl",
           "hashes": {"sha256": "a" * 64}, "size": 10, "yanked": False}
    with pytest.raises(module.ResearchBlocked, match="UNSUPPORTED_SIMPLE_API"):
        module.parse_pypi("fixture", {"name": "fixture", "meta": {"api-version": "2.0"},
                                      "files": [row]}, tags, "3.12.0")
    with pytest.raises(module.ResearchBlocked, match="DUPLICATE_PUBLISHER_FILE"):
        module.parse_pypi("fixture", {"name": "fixture", "files": [row, row]},
                          tags, "3.12.0")


def test_explicit_transitive_prerelease_is_admitted_but_not_selected_implicitly():
    records = {
        "telemetry": [item("telemetry", "2.0", [req("instrument", "==0.66b1")])],
        "instrument": [item("instrument", "0.67b1"), item("instrument", "0.66b1"),
                       item("instrument", "0.65")],
    }
    result = module.resolve(FakeCatalog(records), {}, [Requirement("telemetry")], False)
    assert result["status"] == "RESEARCH_METADATA_CLOSURE_ONLY"
    assert next(r for r in result["artifacts"] if r["name"] == "instrument")["version"] == "0.66b1"
    result = module.resolve(FakeCatalog(records), {}, [Requirement("instrument")], False)
    assert result["status"] == "RESEARCH_METADATA_CLOSURE_ONLY"
    assert result["artifacts"][0]["version"] == "0.65"
    result = module.resolve(FakeCatalog(records), {}, [Requirement("instrument>0.65")], False)
    assert result["status"] == "NO_SOLUTION_WITHIN_RESEARCH_CATALOG"


def test_pypi_catalog_retains_explicitly_requestable_beta_wheels():
    filename = "fixture-0.66b1-py3-none-any.whl"
    row = {"filename": filename, "url": "https://files.pythonhosted.org/a/" + filename,
           "hashes": {"sha256": "a" * 64}, "size": 10, "yanked": False}
    candidates = module.parse_pypi("fixture", {"name": "fixture", "files": [row]},
                                   [Tag("py3", "none", "any")], "3.12.0")
    assert [r["version"] for r in candidates] == ["0.66b1"]


def test_bad_index_diagnostic_is_package_specific_and_redacted(tmp_path, monkeypatch):
    catalog = module.Catalog(tmp_path, default_environment(), [])
    monkeypatch.setattr(catalog, "request", lambda *a: b"not JSON secret-text")
    with pytest.raises(module.ResearchBlocked) as exc:
        catalog.candidates("fixture")
    assert exc.value.report() == {
        "status": "RESEARCH_BLOCKED", "reason": "PYPI_INDEX_REJECTED",
        "package": "fixture", "error_kind": "JSONDecodeError"}
    assert "secret-text" not in str(exc.value)


def test_bad_dependency_diagnostic_preserves_only_safe_identity():
    records = {"fixture": [item("fixture", "1", [req("other", "==invalid secret-text")])]}
    with pytest.raises(module.ResearchBlocked) as exc:
        module.resolve(FakeCatalog(records), {}, [Requirement("fixture")], False)
    assert exc.value.report() == {
        "status": "RESEARCH_BLOCKED", "reason": "DEPENDENCY_DECLARATION_REJECTED",
        "package": "fixture", "version": "1", "error_kind": "InvalidRequirement"}
    assert "secret-text" not in str(exc.value)


def test_diagnostic_keeps_existing_fail_closed_reason():
    with pytest.raises(module.ResearchBlocked) as exc:
        with module.diagnose("GENERIC", "fixture", "1"):
            module.require(False, "DIRECT_URL_DEPENDENCY", "other")
    assert exc.value.report()["reason"] == "DIRECT_URL_DEPENDENCY"
    assert exc.value.report()["package"] == "other"


def test_malformed_legacy_python_constraint_rejects_only_that_file():
    def row(ver, constraint):
        file = f"fixture-{ver}-py3-none-any.whl"
        return {"filename": file, "url": "https://files.pythonhosted.org/a/" + file,
                "hashes": {"sha256": "a" * 64}, "size": 10, "yanked": False,
                "requires-python": constraint}
    rejected = []
    data = {"name": "fixture", "files": [row("3", ">=3.6.*"), row("2", ">=3.12"),
                                         row("1", "<3.12")]}
    candidates = module.parse_pypi("fixture", data, [Tag("py3", "none", "any")],
                                   "3.12.0", rejected)
    assert [c["version"] for c in candidates] == ["2"]
    assert rejected == [{"name": "fixture", "version": "3",
                         "file": "fixture-3-py3-none-any.whl",
                         "reason": "INVALID_INDEX_REQUIRES_PYTHON"}]
    assert not module.parse_pypi("fixture", {"name": "fixture", "files": [row("3", ">=3.6.*")]},
                                 [Tag("py3", "none", "any")], "3.12.0")
