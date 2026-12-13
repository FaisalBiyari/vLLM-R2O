# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import r2o_stage1_public_input as mod


def test_pins_match_reviewed_public_inventory():
    pins = mod.load_pins(ROOT / "tools/r2o_stage1_public_pins.txt")
    assert len(pins) == 227
    assert pins["triton"] == (mod.MATCHED, [])
    assert pins["rocm"] == ("10.1.0", ["devel", "device-gfx1030", "libraries"])
    assert pins["orjson"][0] == "3.13.0"
    assert "meteorjson" not in pins


def test_modified_pins_rejected(tmp_path):
    path = tmp_path / "pins.txt"
    path.write_bytes((ROOT / "tools/r2o_stage1_public_pins.txt").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        mod.load_pins(path)


def test_symlink_pin_file_rejected(tmp_path):
    path = tmp_path / "pins.txt"
    path.symlink_to(ROOT / "tools/r2o_stage1_public_pins.txt")
    with pytest.raises(ValueError, match="invalid public pin file"):
        mod.load_pins(path)


def test_exact_row_and_extras():
    row = {"name": "fixture", "version": "1", "metadata": {}, "size": 42}
    details = {"requires_dist": [], "provides_extra": ["one"], "requires_python": ">=3.12"}
    assert mod.graph_row("fixture", "1", ["one"], row, details) == {
        "name": "fixture", "version": "1", "size": 42, "selected_extras": ["one"], **details}
    with pytest.raises(ValueError):
        mod.graph_row("fixture", "1", ["two"], row, details)
    with pytest.raises(ValueError):
        mod.graph_row("fixture", "2", [], row, details)


def test_graph_fingerprints_fail_closed(monkeypatch):
    a = {"triton": {"version": "1"}, "fixture": {"sha": "a"}}
    b = {**a, "triton": {"version": "2"}}
    graphs = {"torch_matched": a, "historical_simulated_exception": b}
    monkeypatch.setattr(mod, "GRAPH_SHA", {k: mod.graph_digest(v) for k, v in graphs.items()})
    assert mod.verify_graphs(graphs, a) == mod.GRAPH_SHA
    b["fixture"] = {"sha": "b"}
    with pytest.raises(ValueError, match="compiler-only"):
        mod.verify_graphs(graphs, a)
    b["fixture"] = {"sha": "a"}
    b["triton"]["version"] = "3"
    with pytest.raises(ValueError, match="fingerprint"):
        mod.verify_graphs(graphs, a)



def test_historical_orjson_is_exact_inert_metadata(monkeypatch):
    row = mod.historical_orjson("3.13.0", [])
    assert mod.graph_digest(row) == mod.ORJSON_METADATA_SHA
    row["size"] += 1
    assert mod.historical_orjson("3.13.0", [])["size"] != row["size"]
    with pytest.raises(ValueError):
        mod.historical_orjson("3.12.0", [])
    with pytest.raises(ValueError):
        mod.historical_orjson("3.13.0", ["extra"])
    monkeypatch.setitem(mod.ORJSON_METADATA, "size", row["size"])
    with pytest.raises(ValueError):
        mod.historical_orjson("3.13.0", [])
