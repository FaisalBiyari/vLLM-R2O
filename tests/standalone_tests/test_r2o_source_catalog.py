# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("r2o_source_catalog",
                                            ROOT / "tools/r2o_source_catalog.py")
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)


def test_privacy_categories_match_only_valid_private_ipv4():
    assert catalog.categories(b"test 10.1.2.3 and 172.31.255.255") == {"rfc1918_ipv4"}
    assert catalog.categories(b"bad 10.999.1.1 and 172.32.1.1 and 192.167.1.1") == set()
    assert catalog.categories(b"/home/fixture/file /sync/models") == {
        "user_home_path", "mounted_storage_path"}
    assert catalog.categories(b"http://fixture.local/test") == {"local_dns_name"}


def test_private_review_only_changed_path_locators_and_no_matched_text(tmp_path):
    files = {"same.py": b"10.1.2.3\n", "new.py": b"/home/fixture-user/private.txt\n",
             "opaque": b"\0binary"}
    rows = []
    for i, (name, data) in enumerate(files.items(), 1):
        (tmp_path / name).write_bytes(data)
        rows.append({"path": name, "mode": "100644", "git_blob": str(i) * 40,
                     "size": len(data), "sha256": "a" * 64,
                     "spdx_header_observed": name == "same.py"})
    upstream = {"same.py": ("100644", "1" * 40), "old.py": ("100644", "4" * 40)}
    summary, detail = catalog.source_review(rows, upstream, tmp_path, True)
    assert summary["path_origins"] == {"unchanged": 1, "modified": 0, "added": 2, "removed": 1}
    assert summary["binary_prefix_skipped_count"] == 1
    assert summary["text_privacy_matching_lines_by_origin"]["unchanged"]["rfc1918_ipv4"] == 1
    assert detail["privacy_locators"] == [
        {"path": "new.py", "git_blob": "2" * 40, "line": 1, "category": "user_home_path"}]
    assert "fixture-user" not in json.dumps(detail)
    public, hidden = catalog.source_review(rows, upstream, tmp_path, False)
    assert public == summary and hidden is None
    assert "new.py" not in json.dumps(public)


def test_catalog_validation_and_nonconclusive_license_status(tmp_path):
    path = tmp_path / "source.cdx.json"
    data = {"bomFormat": "CycloneDX", "specVersion": "1.6",
            "components": [{"name": "fixture", "bom-ref": "x", "version": "1.0",
                            "licenses": [{"license": {"id": "Apache-2.0"}}]}]}
    path.write_text(json.dumps(data))
    summary = catalog.catalog_summary(path)
    assert summary["component_count"] == 1
    assert summary["license_verdict"] == "NOT_ESTABLISHED"
    assert summary["component_license_field_count"] == 1
    data["components"].append({"name": "second", "bom-ref": "x"})
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate"):
        catalog.catalog_summary(path)


def test_reviewed_vendor_inventory_is_exact_and_not_a_blanket_marker_waiver():
    import subprocess
    raw = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "-s", "-z", "--",
         catalog.VENDOR_MANIFEST, catalog.VENDOR_PREFIX])
    rows = []
    for entry in raw.decode().split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        mode, blob, stage = meta.split()
        assert stage == "0"
        rows.append({"path": path, "mode": mode, "git_blob": blob,
                     "sha256": catalog.file_sha(ROOT / path),
                     "spdx_header_observed": False})
    reviewed = catalog.reviewed_vendor_inventory(rows, ROOT)
    assert len(reviewed) == 48
    result = catalog.attribution_triage(rows, {}, reviewed)
    assert result["missing_marker_partition"] == {
        "reviewed_exact_vendor_paths_without_marker": 48,
        "other_modified_upstream_paths_without_marker": 0,
        "other_added_paths_without_marker": 1}
    assert result["license_verdict"] == "NOT_ESTABLISHED"
    with pytest.raises(ValueError, match="differ"):
        catalog.reviewed_vendor_inventory(
            [row for row in rows if row["path"] != catalog.VENDOR_PREFIX + "LICENSE"], ROOT)
    extra = {**rows[-1], "path": catalog.VENDOR_PREFIX + "unreviewed.py"}
    with pytest.raises(ValueError, match="differ"):
        catalog.reviewed_vendor_inventory([*rows, extra], ROOT)
