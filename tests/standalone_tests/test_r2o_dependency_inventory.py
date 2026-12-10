# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publisher inventory policy; no network calls in regression fixtures."""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest
from packaging.tags import Tag

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_dependency_inventory",
                                            ROOT / "tools/r2o_dependency_inventory.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
TAGS = {Tag("cp312", "cp312", "linux_x86_64"), Tag("py3", "none", "any")}
INDEX = module.AMD_FRAMEWORK
DIGEST = "a" * 64


def parse(html, name="torch", version="2.13.0+rocm10.1.0", index=INDEX):
    return module.discover(name, version, index, index + name + "/", html.encode(), TAGS)


def test_exact_wheel_only_and_digest_observation():
    name = "torch-2.13.0+rocm10.1.0-cp312-cp312-linux_x86_64.whl"
    links = f'<a href="../{name}#sha256={DIGEST}">wheel</a>'
    links += '<a href="../torch-2.13.0+rocm10.1.0-cp313-cp313-linux_x86_64.whl">other python</a>'
    links += '<a href="../torch-2.14.0+rocm10.1.0-cp312-cp312-linux_x86_64.whl">other version</a>'
    assert parse(links) == [{"file": name, "kind": "wheel", "url": INDEX + name,
                             "index_sha256": DIGEST, "requires_python": None}]


def test_yanked_and_requires_python_rejected():
    name = "torch-2.13.0+rocm10.1.0-cp312-cp312-linux_x86_64.whl"
    for attribute in ('data-yanked=""', 'data-requires-python="&gt;=99"'):
        assert not parse(f'<a {attribute} href="../{name}">wheel</a>')


@pytest.mark.parametrize("url", [
    "http://stable.repo.amd.com/a",
    "https://stable.repo.amd.com.evil.invalid/a",
    "https://user@stable.repo.amd.com/a",
    "https://stable.repo.amd.com:443/a",
    "https://stable.repo.amd.com/a?private=value",
])
def test_unapproved_urls_rejected(url):
    with pytest.raises(ValueError):
        module.validated_url(url, {"stable.repo.amd.com"})


def test_matching_external_artifact_and_duplicate_conflict_rejected():
    name = "torch-2.13.0+rocm10.1.0-cp312-cp312-linux_x86_64.whl"
    with pytest.raises(ValueError):
        parse(f'<a href="https://evil.invalid/{name}">wheel</a>')
    with pytest.raises(ValueError):
        parse(f'<a href="../{name}#sha256={DIGEST}">one</a>'
              f'<a href="../{name}#sha256={"b" * 64}">two</a>')


def test_selector_is_not_a_ready_wheel():
    rows = parse('<a href="../rocm-10.1.0.tar.gz">sdist</a>', "rocm", "10.1.0",
                 module.AMD_CORE)
    assert len(rows) == 1 and rows[0]["kind"] == "selector-sdist"
    assert rows[0]["index_sha256"] is None


def test_only_approved_pin_publishers_and_explicit_unavailable_status():
    with patch.object(module.sys, "version_info", (3, 12)), \
            patch.object(module.platform, "machine", return_value="x86_64"), \
            patch.object(module, "sys_tags", return_value=TAGS), \
            patch.object(module, "read_index", side_effect=OSError):
        report = module.inventory("a" * 40)
    assert report["approval"] == "NOT_APPROVED"
    assert not report["artifact_bytes_verified"] and not report["dependency_closure_verified"]
    assert set(r["name"] for r in report["packages"]) == set(module.PINS) | set(module.SDK_PACKAGES)
    assert all(r["status"] == "INDEX_UNAVAILABLE_OR_REJECTED" for r in report["packages"])


def test_metadata_requirements_rejects_direct_urls_and_records_normalized():
    from email.parser import BytesParser
    message = BytesParser().parsebytes(
        b"Requires-Dist: torch==2.13.0+rocm10.1.0\n"
        b"Requires-Dist: packaging>=24; python_version >= '3.12'\n\n")
    rows = module.metadata_requirements(message)
    assert [row["name"] for row in rows] == ["packaging", "torch"]
    assert rows[1]["specifier"] == "==2.13.0+rocm10.1.0"
    bad = BytesParser().parsebytes(b"Requires-Dist: pkg @ https://example.invalid/a.whl\n\n")
    with pytest.raises(ValueError, match="direct URL"):
        module.metadata_requirements(bad)


def test_selector_inspects_only_regular_members_and_never_builds(tmp_path):
    import io
    import tarfile
    path = tmp_path / "rocm-10.1.0.tar.gz"
    files = {"rocm-10.1.0/PKG-INFO": b"Metadata-Version: 2.4\nName: rocm\nVersion: 10.1.0\n\n",
             "rocm-10.1.0/setup.py": b"raise RuntimeError('must not execute')\n"}
    def write(extra=None):
        with tarfile.open(path, "w:gz") as archive:
            for name, data in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
            if extra is not None:
                archive.addfile(extra)
    write()
    result = module.selector_review(path)
    assert result["status"] == "SELECTOR_INSPECTED_NOT_BUILT"
    assert result["member_count"] == 2
    assert "setup.py" in result["build_file_sha256"]
    symlink = tarfile.TarInfo("rocm-10.1.0/link")
    symlink.type = tarfile.SYMTYPE
    symlink.linkname = "/outside"
    for extra in (symlink, tarfile.TarInfo("../outside"), tarfile.TarInfo("rocm-10.1.0/setup.py")):
        write(extra)
        with pytest.raises(ValueError):
            module.selector_review(path)


def test_probe_never_fabricates_approval_or_reuses_ambiguous_candidates(tmp_path):
    with patch.object(module.sys, "version_info", (3, 12)), \
            patch.object(module.platform, "machine", return_value="x86_64"), \
            patch.object(module, "sys_tags", return_value=TAGS), \
            patch.object(module, "read_index", side_effect=OSError):
        result = module.inventory("a" * 40)
    row = next(row for row in result["packages"] if row["name"] == "wheel")
    row["candidates"] = [{"file": "wheel-fixture.whl", "kind": "wheel"}]
    with patch.object(module, "download_artifact", side_effect=module.ProbeLimit) as download:
        module.probe(result, tmp_path)
    assert download.call_count == 1
    assert row["probe"]["status"] == "SIZE_LIMIT"
    assert result["probe_approval"] == "NOT_APPROVED"
    assert all(row["probe"]["status"] != "WHEEL_RECORD_VERIFIED_NOT_APPROVED"
               for row in result["packages"])


def test_supplemental_observations_do_not_replace_pins_or_collapse_versions():
    with patch.object(module.sys, "version_info", (3, 12)), \
            patch.object(module.platform, "machine", return_value="x86_64"), \
            patch.object(module, "sys_tags", return_value=TAGS), \
            patch.object(module, "read_index", side_effect=OSError):
        report = module.inventory("a" * 40, supplemental=True)
    assert report["inventory_kind"] == "supplemental-research"
    assert report["approval"] == "NOT_APPROVED"
    assert len(report["packages"]) == len(module.SUPPLEMENTAL)
    assert len([r for r in report["packages"] if r["name"] == "triton"]) == 2
    assert module.PINS["triton"] == "3.8.0+git669b31ac.rocm10.0.0"
    assert not report["dependency_closure_verified"]


def test_supplemental_probe_inspects_each_version_independently(tmp_path):
    rows = [{"name": "triton", "version": version, "role": "comparator",
             "candidates": [{"file": version + ".whl", "kind": "wheel"}]}
            for version in ("a", "b")]
    report = {"inventory_kind": "supplemental-research", "packages": rows}
    with patch.object(module, "download_artifact", side_effect=module.ProbeLimit) as download:
        module.probe(report, tmp_path)
    assert download.call_count == 2
    assert all(r["probe"]["status"] == "SIZE_LIMIT" for r in rows)
    assert report["probe_approval"] == "NOT_APPROVED"
