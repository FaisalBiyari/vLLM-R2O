# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.util
import zipfile
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_setuptools_research",
                                             ROOT / "tools/r2o_setuptools_research.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def fixture_graph():
    return {"setuptools": {"version": "84.1.0", "requires_python": ">=3.9",
                           "provides_extra": [], "requires_dist": [], "selected_extras": []}}


def test_only_known_root_constraints_may_be_simulated():
    roots = [Requirement("setuptools" + cap) for cap in sorted(mod.ROOT_CAPS)]
    env = mod.closure.default_environment()
    result = mod.validate_substitution(fixture_graph(), roots, "84.1.0", False, env)
    assert not result["strict_metadata_compatible"]
    assert result["counterfactual_only_three_roots_replaced"]
    assert not result["production_requirements_changed"]
    with pytest.raises(ValueError, match="unexpected setuptools root policy"):
        mod.validate_substitution(fixture_graph(), roots + [Requirement("setuptools<79")],
                                  "84.1.0", False, env)


def test_transitive_restriction_never_waived():
    graph = fixture_graph()
    graph["fixture"] = {"version": "1", "requires_python": None,
                        "provides_extra": [], "selected_extras": [],
                        "requires_dist": [{"name": "setuptools", "specifier": "<82",
                                           "extras": [], "marker": None}]}
    roots = [Requirement("setuptools" + cap) for cap in sorted(mod.ROOT_CAPS)]
    result = mod.validate_substitution(graph, roots, "84.1.0", False,
                                       mod.closure.default_environment())
    assert not result["counterfactual_only_three_roots_replaced"]
    assert result["active_transitive_edges"][0]["accepts"] is False


def test_legacy_module_and_token_are_separate_observations(tmp_path):
    path = tmp_path / "fixture.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("fixture/a.py", "import pkg_resources\n")
        archive.writestr("fixture/b.py", "print('hello')\n")
    report = mod.legacy_refs(path)
    assert report["python_files_with_token"] == 1
    assert not report["has_top_level_pkg_resources"]
    assert not report["skipped_files"]
