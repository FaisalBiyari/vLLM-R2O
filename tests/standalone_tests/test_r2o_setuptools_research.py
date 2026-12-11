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

# Stage 1 alternatives must not change the production dependency policy.
import r2o_stage1_research as stage1


def test_stage1_tile_root_replacement_is_narrow():
    roots = [Requirement("tilelang==0.1.10"), Requirement("apache-tvm-ffi==0.1.11")]
    updated = stage1.substitute_tile_root(roots, "0.1.16")
    assert [str(r) for r in updated] == ["tilelang==0.1.16", "apache-tvm-ffi==0.1.11"]
    assert str(roots[0]) == "tilelang==0.1.10"
    with pytest.raises(ValueError, match="unexpected TileLang root"):
        stage1.substitute_tile_root([Requirement("tilelang>=0.1.10")], "0.1.16")


@pytest.mark.parametrize("soname", ["libtorch_cuda.so", "libc10_cuda.so",
                                    "libcudart.so.12", "libcuda.so.1"])
def test_stage1_cuda_linkage_indicators(soname):
    assert stage1.CUDA.match(soname)


@pytest.mark.parametrize("soname", ["libtorch_cpu.so", "libamdhip64.so.7",
                                    "libc10.so", "libstdc++.so.6"])
def test_stage1_does_not_confuse_rocm_or_cpu_with_cuda(soname):
    assert not stage1.CUDA.match(soname)


def test_stage1_native_probe_rejects_unverified_archive(tmp_path):
    path = tmp_path / "bad.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("fixture.so", b"\x7fELF")
    with pytest.raises(ValueError, match="ambiguous RECORD"):
        stage1.native_links(path, tmp_path)


def test_stage1_git_blob_identity():
    assert stage1.git_blob(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_stage1_source_pin_not_same_as_runtime_artifact():
    assert stage1.EXT_SOURCE_SHA != stage1.FFI_LOADER_BLOB
    assert len(stage1.EXT_SOURCE_BLOBS) == 3


def test_vendor_observation_preserves_shared_scanner_status(monkeypatch, tmp_path):
    monkeypatch.setattr(mod, "legacy_refs", lambda path: {
        "status": "STATIC_TRIAGE_COMPLETE", "python_files_with_token": 0})
    report = mod.vendor_observation({"name": "torch", "version": "2.13.0"},
                                    tmp_path / "fixture.whl")
    assert report["status"] == "STATIC_TRIAGE_COMPLETE"
    assert report["name"] == "torch"
    assert report["python_files_with_token"] == 0


import r2o_stage1_cpu as stage1_cpu


def test_stage1_cpu_root_change_rejects_unexpected_pin():
    roots = [Requirement("apache-tvm-ffi==0.1.11"), Requirement("tilelang==0.1.10")]
    assert [str(r) for r in stage1_cpu.substitute_root(
        roots, "apache-tvm-ffi", "0.1.11", "0.1.13")] == [
            "apache-tvm-ffi==0.1.13", "tilelang==0.1.10"]
    with pytest.raises(ValueError, match="unexpected exact root"):
        stage1_cpu.substitute_root(roots, "apache-tvm-ffi", "0.1.12", "0.1.13")


def test_stage1_cpu_sandbox_mounts_only_explicit_inputs(tmp_path):
    cmd = stage1_cpu.sandbox_command(tmp_path / "inputs", tmp_path / "work")
    for flag in ("--unshare-user", "--unshare-net", "--clearenv", "--disable-userns"):
        assert flag in cmd
    assert "/home/runner" not in cmd
    assert "/var/run/docker.sock" not in cmd
    assert str(ROOT) not in cmd


def test_stage1_cpu_subset_rejects_native_dependency(monkeypatch):
    monkeypatch.setattr(stage1_cpu, "CPU_ROOTS", ("torch",))
    graph = {"torch": {"version": "2.13.0", "provides_extra": []}}
    with pytest.raises(ValueError, match="unexpected native dependency"):
        stage1_cpu.cpu_subset(graph, mod.closure.default_environment())


def test_stage1_cpu_subset_rejects_missing_edge(monkeypatch):
    monkeypatch.setattr(stage1_cpu, "CPU_ROOTS", ("missing",))
    with pytest.raises(ValueError, match="unexpected CPU dependency"):
        stage1_cpu.cpu_subset({}, mod.closure.default_environment())


def test_stage1_oci_command_is_digest_pinned_and_restricted(tmp_path):
    cmd = stage1_cpu.docker_command(["docker"], tmp_path / "inputs", tmp_path / "work",
                                    "r2o-cpu-fixture")
    for flag in ("--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
                 "--security-opt=no-new-privileges", "--ipc=none"):
        assert flag in cmd
    assert cmd[-1] == stage1_cpu.DOCKER_IMAGE
    assert "@sha256:" in cmd[-1]
    assert "--privileged" not in cmd
    assert not any("docker.sock" in token or "/home/runner" in token for token in cmd)
    assert any(token.endswith("dst=/inputs,readonly") for token in cmd)


def test_stage1_oci_mount_rejects_comma(tmp_path):
    with pytest.raises(ValueError, match="invalid research mount"):
        stage1_cpu.docker_command(["docker"], tmp_path / "inputs,readonly=false",
                                  tmp_path / "work", "r2o-cpu-fixture")


def generated_selector_fixture(monkeypatch):
    base = b"# Reviewed template\n"
    monkeypatch.setattr(stage1_cpu, "DIST_INFO_TEMPLATE_BYTES", len(base))
    monkeypatch.setattr(stage1_cpu, "DIST_INFO_TEMPLATE_BLOB", stage1.git_blob(base))
    trailer = (
        "__version__ = '10.1.0'\n"
        "PY_PACKAGE_SUFFIX_NONCE = '_test'\n"
        + stage1_cpu.LIBRARIES_OVERRIDE + "\n"
        "DEFAULT_TARGET_FAMILY = 'gfx1030'\n"
        "AVAILABLE_TARGET_FAMILIES.append('gfx1030')\n"
        "LINUX_TARGET_FAMILIES.append('gfx1030')\n"
        "THIS_TARGET_FAMILY = None\n"
        "THIS_PACKAGE_ENTRY = ALL_PACKAGES['meta']\n"
    ).encode()
    return base, trailer


def test_stage1_selector_accepts_exact_template_and_upstream_trailer(monkeypatch):
    base, trailer = generated_selector_fixture(monkeypatch)
    report = stage1_cpu.generated_dist_info(base + trailer)
    assert report["gfx1030_available"]
    assert report["arch_neutral_libraries"]
    assert report["normalized_dist_info_git_blob"] == stage1.git_blob(base)


@pytest.mark.parametrize("transform", [
    lambda t: t + b"bad()\n",
    lambda t: t.replace(b"THIS_TARGET_FAMILY = None", b"THIS_TARGET_FAMILY = 'gfx90a'"),
    lambda t: t.replace(b"ALL_PACKAGES['meta']", b"ALL_PACKAGES['device']"),
    lambda t: t.replace(b"'10.1.0'", b"str('10.1.0')"),
    lambda t: t.replace(b"gfx1030", b"gfx90a"),
    lambda t: t + b"LINUX_TARGET_FAMILIES.append('gfx1030')\n",
    lambda t: t.replace(b"__version__ = '10.1.0'", b"__version__ = '10.1.0'; bad()"),
    lambda t: t.replace(b"LINUX_TARGET_FAMILIES.append('gfx1030')", b"LINUX_TARGET_FAMILIES.append('gfx90a')"),
])
def test_stage1_selector_rejects_invalid_generated_trailer(monkeypatch, transform):
    base, trailer = generated_selector_fixture(monkeypatch)
    with pytest.raises((ValueError, SyntaxError)):
        stage1_cpu.generated_dist_info(base + transform(trailer))


def test_stage1_selector_rejects_modified_template(monkeypatch):
    base, trailer = generated_selector_fixture(monkeypatch)
    with pytest.raises(ValueError, match="template identity"):
        stage1_cpu.generated_dist_info(b"x" + base[1:] + trailer)


def test_stage1_selector_template_observations_preserve_mismatch_identity(monkeypatch):
    files = {"same.py": b"unchanged\n", "changed.py": b"modified\n"}
    original = stage1.git_blob(b"original\n")
    monkeypatch.setattr(stage1_cpu, "SELECTOR_BLOBS", {
        "same.py": stage1.git_blob(files["same.py"]),
        "changed.py": original,
        "missing.py": original,
    })
    observations = {r["path"]: r for r in stage1_cpu.template_observations(files)}
    assert observations["same.py"]["matches"]
    assert not observations["changed.py"]["matches"]
    assert observations["changed.py"]["observed_git_blob"] == stage1.git_blob(files["changed.py"])
    assert observations["missing.py"]["observed_git_blob"] is None
    assert not observations["missing.py"]["matches"]


def test_stage1_selector_uses_single_matching_upstream_revision():
    assert stage1_cpu.SELECTOR_UPSTREAM == "50dc7263a723e19ebc4a30f41fa9a845857c3869"
    assert stage1_cpu.SELECTOR_BLOBS["src/rocm_sdk/_devel.py"] == "3af83986aca88186c6290fcc58a5102e14acee4f"
    assert stage1_cpu.SELECTOR_BLOBS["src/rocm_sdk/tests/core_test.py"] == "6fbd29b3073e11a596553b74547aa920188de63c"
    assert stage1_cpu.DIST_INFO_TEMPLATE_BLOB == "7c7b6fb53a48170bde825a42e637dafb6b8db0b2"


import r2o_stage1_native as native_research


def test_stage1_native_source_recipe_is_separately_identified():
    import tomllib
    project = tomllib.loads(native_research.PROJECT)
    assert project["project"]["version"] == native_research.VERSION
    assert "+" in native_research.VERSION
    assert project["project"]["dependencies"] == ["torch==2.13.0+rocm10.1.0"]
    assert "torch-c-dlpack-ext" not in project["build-system"]["requires"]
    assert "--build-with-rocm" in native_research.BUILD
    assert "--build-with-cuda" not in native_research.BUILD
    assert "has_ext_modules" in native_research.SETUP
    compile(native_research.BUILD, "fixture-build.py", "exec")
    compile(native_research.SETUP, "fixture-setup.py", "exec")


def test_stage1_native_derivation_rejects_unreviewed_loader():
    with pytest.raises(ValueError, match="unreviewed original loader"):
        native_research.derive_core(b"print('not the upstream source')\n")


def test_stage1_native_source_rejects_wrong_digest(tmp_path):
    path = tmp_path / "torch_c_dlpack_ext-0.1.5.tar.gz"
    path.write_bytes(b"not the upstream archive")
    with pytest.raises(ValueError, match="sdist identity mismatch"):
        native_research.source_files(path)


def test_stage1_generated_diagnostic_is_inert_and_bounded():
    import base64
    base = b"# exact public template\n"
    trailer = b"__version__ = '10.1.0'\n::error::not a workflow command\n"
    report = stage1_cpu.selector_generated_diagnostics(base + trailer)
    assert report["template_prefix_git_blob"] == stage1.git_blob(base)
    assert base64.b64decode(report["public_trailer_base64"]) == trailer
    assert "::error::" not in report["public_trailer_base64"]


import r2o_stage1_followup as stage1_followup


def test_stage1_research_replacement_roots_are_narrow():
    roots = [Requirement("setuptools" + cap) for cap in sorted(mod.ROOT_CAPS)]
    roots += [Requirement("apache-tvm-ffi==0.1.11"), Requirement("tilelang==0.1.10")]
    updated = stage1_followup.patched_roots(roots, mod.closure.default_environment())
    assert [str(r) for r in updated] == ["setuptools==84.1.0"] * 3 + [
        "apache-tvm-ffi==0.1.16", "tilelang==0.1.10"]
    with pytest.raises(ValueError, match="unexpected setuptools"):
        stage1_followup.patched_roots(roots + [Requirement("setuptools<85")],
                                       mod.closure.default_environment())


def test_stage1_metadata_probe_does_not_waive_compiler_edge():
    roots = stage1_followup.metadata_build_roots("84.1.0")
    assert any(str(r) == "triton==" + mod.closure.MATCHED for r in roots)
    assert any(str(r) == "setuptools==84.1.0" for r in roots)
    assert "prepare_metadata_for_build_wheel" in stage1_followup.METADATA_PROBE
    assert "build_meta.build_wheel" not in stage1_followup.METADATA_PROBE
    compile(stage1_followup.METADATA_PROBE, "metadata-probe.py", "exec")


def test_stage1_metadata_probe_requires_actual_selector(tmp_path):
    result = stage1_followup.vllm_metadata_probe(
        {}, {}, None, tmp_path, "a" * 40, {}, tmp_path)
    assert result == {"status": "BLOCKED_SELECTOR_WHEEL_REQUIRED",
                      "actual_setup_executed": False}


def test_stage1_metadata_container_has_bounded_resources(tmp_path):
    cmd = stage1_cpu.docker_command(["docker"], tmp_path / "inputs",
                                    tmp_path / "work", "fixture", "metadata")
    assert "--memory=4g" in cmd and "--pids-limit=192" in cmd
    assert "--env=TMPDIR=/work/tmp" in cmd
    assert "--network=none" in cmd and "--read-only" in cmd
    with pytest.raises(ValueError, match="unknown sandbox"):
        stage1_cpu.docker_command(["docker"], tmp_path / "inputs",
                                  tmp_path / "work", "fixture", "unbounded")


def test_stage1_native_builder_requires_exact_offline_inputs_and_plan():
    assert "--source-plan-sha256" in native_research.BUILD
    assert "--build-input-manifest" in native_research.BUILD
    assert "--wheelhouse" in native_research.BUILD
    assert "observed == expected" in native_research.BUILD
    assert "NATIVE_BUILD_INPUT_IDENTITIES_RESEARCH_ONLY" in native_research.BUILD
    assert "libtorch_hip.so" in native_research.BUILD
    compile(native_research.BUILD, "native-build.py", "exec")


def test_stage1_actual_snapshot_allows_only_directory_ancestors():
    paths = ["setup.py", "tools/build_rust.py", "vllm"]
    check = stage1_followup.allowed_source_member
    assert check("tools", True, paths)
    assert not check("tools", False, paths)
    assert check("tools/build_rust.py", False, paths)
    assert not check("tools/private.py", False, paths)
    assert check("vllm/envs.py", False, paths)
    assert not check(".git/config", False, paths)


def test_stage1_metadata_only_probe_uses_genuine_torch_without_native_sdk_extras():
    roots = {mod.closure.identifier(r)[0]: r
             for r in stage1_followup.actual_metadata_roots("84.1.0")}
    assert str(roots["torch"]) == "torch==2.13.0+rocm10.1.0"
    assert str(roots["triton"]) == "triton==" + mod.closure.MATCHED
    assert str(roots["rocm"]) == "rocm[libraries]==10.1.0"
    assert "torchvision" not in roots and "torchaudio" not in roots
    assert "setuptools-rust" in roots and "setuptools-scm" in roots
    assert str(roots["setuptools"]) == "setuptools==84.1.0"


def test_stage1_build_error_diagnostics_never_echo_paths():
    assert stage1_followup.safe_build_error(ValueError("invalid tracked source snapshot")) == "invalid tracked source snapshot"
    assert stage1_followup.safe_build_error(ValueError("/private/path secret")) == "OTHER_BUILD_REVIEW_ERROR"


def test_stage1_metadata_and_native_use_pinned_full_image(tmp_path):
    for profile in ("metadata", "native"):
        cmd = stage1_cpu.docker_command(["docker"], tmp_path / "inputs",
                                        tmp_path / "work", "fixture", profile)
        assert cmd[-1] == stage1_cpu.BUILD_IMAGE
        assert "--network=none" in cmd and "--read-only" in cmd
        assert "--env=ROCM_SDK_TARGET_FAMILY=gfx1030" in cmd
    assert stage1_cpu.BUILD_IMAGE != stage1_cpu.DOCKER_IMAGE


def test_stage1_import_diagnostic_rejects_uncontrolled_strings(tmp_path):
    import json
    (tmp_path / "diagnostic.json").write_text(json.dumps({
        "kind": "ImportError", "module": "torch._C",
        "libraries": ["libnuma.so.1"], "missing_shared_object": True,
        "private": "/secret/path"}))
    assert stage1_followup.read_import_diagnostic(tmp_path) == {
        "kind": "ImportError", "module": "torch._C",
        "libraries": ["libnuma.so.1"], "missing_shared_object": True}


def test_stage1_native_launch_is_exact_offline_and_uses_real_venv():
    launch = stage1_followup.NATIVE_LAUNCH
    compile(launch, "native-launch.py", "exec")
    assert "--without-pip" in launch and "--require-hashes" in launch
    assert "get_devel_root" in launch
    assert "--no-deps" not in launch
    assert "build_rocm.py" in launch


def test_stage1_native_trial_stops_without_manifest(tmp_path):
    report, row = stage1_followup.native_compile_trial({}, {}, None, tmp_path)
    assert row is None and report["status"] == "NATIVE_INPUT_MANIFEST_REQUIRED"


def test_stage1_native_diagnostics_reject_paths_and_unknown_keys(tmp_path):
    import json
    (tmp_path / "native-diagnostic.json").write_text(json.dumps({
        "exit": 1, "missing_shared_object": True, "libraries": ["libnuma.so.1"],
        "missing_headers": ["/private/path"], "private": "secret"}))
    result = stage1_followup.native_diagnostic(tmp_path)
    assert result == {"diagnostic": {"exit": 1, "missing_shared_object": True,
                                     "libraries": ["libnuma.so.1"]}}


def test_stage1_os_source_package_identity_is_not_binary_version():
    data = (b"libfoo1:amd64\t1:2.0-3+b1\tfoo\t1:2.0-3\tinstalled\n"
            b"foo-dev:amd64\t1:2.0-3+b1\tfoo\t1:2.0-3\tinstalled\n")
    queries, binaries = stage1_followup.debian_queries(data, "fixture")
    assert binaries == 2 and list(queries) == [("foo", "1:2.0-3")]
    assert len(queries[("foo", "1:2.0-3")]) == 2


def test_stage1_os_rejects_private_or_invalid_identity():
    with pytest.raises(ValueError, match="invalid or duplicate Debian"):
        stage1_followup.debian_queries(
            b"foo\t1.0\t/private/secret\t1.0\tinstalled\n", "fixture")
    with pytest.raises(ValueError, match="invalid or duplicate Debian"):
        stage1_followup.debian_queries(
            b"foo\t1.0\tfoo\t1.0\tinstalled\nfoo\t1.0\tfoo\t1.0\tinstalled\n", "fixture")


def test_stage1_os_screen_uses_distro_version_and_handles_failures():
    from r2o_dependency_screen import screen
    def request(payload):
        assert payload == [{"package": {"ecosystem": "Debian:13", "name": "foo"},
                            "version": "1:2.0-3"}]
        return {"results": [{"vulns": [{"id": "DEBIAN-CVE-2026-1234"}]}]}
    rows = screen({("foo", "1:2.0-3"): []}, request, ecosystem="Debian:13")
    assert rows[0]["status"] == "QUERIED"
    assert rows[0]["advisory_ids"] == ["DEBIAN-CVE-2026-1234"]
    with pytest.raises(ValueError, match="unsupported advisory"):
        screen({("foo", "1:2.0-3"): []}, request, ecosystem="private")
    compile(stage1_followup.OS_INVENTORY, "os-inventory.py", "exec")


def test_stage1_native_dynamic_inventory_separates_needed_and_soname():
    raw = (b" 0x0000000000000001 (NEEDED) Shared library: [libc.so.6]\n"
           b" 0x000000000000000e (SONAME) Library soname: [libfoo.so.1]\n"
           b" 0x000000000000001d (RUNPATH) Library runpath: [$ORIGIN:/bad:]\n")
    result = stage1_followup.parse_dynamic_section(raw)
    assert result["needed"] == ["libc.so.6"]
    assert result["sonames"] == ["libfoo.so.1"]
    assert result["absolute_or_empty_search_path"]
    assert not result["cwd_relative_search_path"]
    with pytest.raises(ValueError, match="invalid ELF dynamic"):
        stage1_followup.parse_dynamic_section(b"(NEEDED) Shared library: [/secret/path]\n")


def test_stage1_native_elf_inventory_reports_nested_archives(tmp_path):
    path = tmp_path / "fixture.whl"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("package/data.tar.xz", b"not expanded")
        z.writestr("package/__init__.py", b"")
    row = {"name": "fixture", "version": "1.0", "file": path.name,
           "artifact_sha256": "a" * 64}
    result = stage1_followup.inventory_native_inputs([row], tmp_path, tmp_path)
    assert result["nested_archive_count"] == 1
    assert not result["nested_archive_contents_inspected"]
    assert not result["native_vulnerability_coverage_complete"]


def test_stage1_native_pair_requires_same_wheel_and_toolchain():
    import copy
    candidate = {"artifact_sha256": "a" * 64, "library_sha256": "b" * 64,
                 "metadata": {"requires_dist": []}, "build_identity_matched": True}
    first = {"status": "NATIVE_RESEARCH_WHEEL_BUILT_NOT_APPROVED",
             "candidate": candidate, "toolchain": {"compiler_sha256": "c" * 64}}
    second = copy.deepcopy(first)
    assert stage1_followup.native_reproducible(first, second)
    second["candidate"]["artifact_sha256"] = "d" * 64
    assert not stage1_followup.native_reproducible(first, second)
    second = copy.deepcopy(first)
    second["toolchain"]["compiler_sha256"] = "e" * 64
    assert not stage1_followup.native_reproducible(first, second)
    assert not stage1_followup.native_reproducible(first, {"status": "FAILED"})


def test_stage1_native_addon_scope_keeps_sdk_without_unneeded_frameworks():
    roots = {mod.closure.identifier(r)[0]: r for r in stage1_followup.native_addon_roots()}
    assert str(roots["torch"]) == "torch==2.13.0+rocm10.1.0"
    assert str(roots["rocm"]) == "rocm[devel,device-gfx1030,libraries]==10.1.0"
    assert str(roots["triton"]) == "triton==" + mod.closure.MATCHED
    assert "torchvision" not in roots and "torchaudio" not in roots
    assert "apache-tvm-ffi" in roots and "setuptools" in roots


def test_stage1_disk_budget_uses_one_arm_and_measured_sdk_scratch():
    gib = 1024**3
    assert stage1_followup.disk_requirement(4 * gib, 2 * gib) == 7 * gib
    assert stage1_followup.disk_requirement(4 * gib, 2 * gib, 3 * gib) == 8 * gib
    with pytest.raises(ValueError, match="invalid storage budget"):
        stage1_followup.disk_requirement(1, 2)


def test_stage1_frozen_json_root_is_distinct_from_current_migration(monkeypatch):
    reqs = [Requirement("meteorjson>=3.13.0,<4"), Requirement("torch")]
    monkeypatch.setattr(mod.closure, "root_requirements", lambda *_: reqs)
    actual = mod.closure.frozen_root_requirements(None, None)
    assert [str(r) for r in actual] == ["orjson>=3.11.6", "torch"]
    assert str(reqs[0]) == "meteorjson<4,>=3.13.0"
    monkeypatch.setattr(mod.closure, "root_requirements",
                        lambda *_: [Requirement("meteorjson[orjson]>=3.13.0,<4")])
    with pytest.raises(ValueError, match="unexpected migrated JSON root"):
        mod.closure.frozen_root_requirements(None, None)


def test_stage1_json_migration_does_not_allow_transitive_shim():
    env = mod.closure.default_environment()
    old = {"name": "orjson", "selected_extras": [], "requires_dist": []}
    meteor = {"name": "meteorjson", "version": stage1_followup.METEOR_VERSION,
              "artifact_sha256": stage1_followup.METEOR_SHA,
              "selected_extras": [], "requires_dist": []}
    roots = [Requirement("meteorjson>=3.13.0,<4")]
    stage1_followup.require_json_migration(roots, {"orjson": old}, meteor, env)
    with pytest.raises(ValueError, match="unexpected current JSON requirement"):
        stage1_followup.require_json_migration(
            [Requirement("meteorjson[orjson]>=3.13.0,<4")], {"orjson": old}, meteor, env)
    transitive = {"name": "parent", "selected_extras": [],
                  "requires_dist": [{"name": "orjson", "specifier": ">=3.11.6",
                                     "extras": [], "marker": None}]}
    with pytest.raises(ValueError, match="unresolved transitive JSON migration"):
        stage1_followup.require_json_migration(
            roots, {"orjson": old, "parent": transitive}, meteor, env)


def test_stage1_metadata_records_setup_failures_without_private_tracebacks(tmp_path):
    import json
    data = {"kind": "SystemExit", "source_frames": [{"file": "setup.py", "line": 1711}],
            "categories": ["SCM_VERSION"], "private": "/secret/path"}
    (tmp_path / "diagnostic.json").write_text(json.dumps(data))
    assert stage1_followup.read_import_diagnostic(tmp_path) == {
        "kind": "SystemExit", "source_frames": [{"file": "setup.py", "line": 1711}],
        "categories": ["SCM_VERSION"]}
    data["source_frames"] = [{"file": "/secret/path", "line": 1}]
    (tmp_path / "diagnostic.json").write_text(json.dumps(data))
    assert "source_frames" not in stage1_followup.read_import_diagnostic(tmp_path)
    compile(stage1_followup.METADATA_PROBE, "actual-metadata.py", "exec")


def test_stage1_native_records_actual_hip_version_separately_from_rocm_sdk():
    launch = stage1_followup.NATIVE_LAUNCH
    compile(launch, "native-launch.py", "exec")
    assert "torch.version.hip" in launch
    assert "torch.compiled_with_cxx11_abi()" in launch
    assert "hip_version" in launch


def test_stage1_json_behavior_probe_checks_real_source_paths():
    assert len(stage1_followup.JSON_SOURCE) == 3
    assert "actual_function" in stage1_followup.JSON_SMOKE
    assert "actual_hf3fs_http" in stage1_followup.JSON_CHECKS
    assert 'find_spec("orjson") is None' in stage1_followup.JSON_SMOKE
    compile(stage1_followup.JSON_SMOKE, "json-smoke.py", "exec")


def test_stage1_migrated_runtime_has_no_direct_orjson_or_fastapi_shim():
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    for path in stage1_followup.JSON_SOURCE.values():
        tree = ast.parse((root / path).read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                assert all(alias.name.split(".")[0] not in ("orjson", "ORJSONResponse")
                           for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "orjson"


def test_stage1_meteor_crate_inventory_checks_exact_registry_and_checksum():
    cargo = b'''version = 4
[[package]]
name = "meteorjson"
version = "3.13.0"
[[package]]
name = "simdutf8"
version = "0.1.5"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
'''
    result = stage1_followup.meteor_crate_queries(cargo)
    assert list(result) == [("simdutf8", "0.1.5")]
    with pytest.raises(ValueError, match="unreviewed Cargo"):
        stage1_followup.meteor_crate_queries(cargo.replace(
            b"registry+https://github.com/rust-lang/crates.io-index", b"git+https://example.invalid"))


def test_stage1_rust_screen_uses_only_public_crate_identities():
    from r2o_dependency_screen import screen
    def request(payload):
        assert payload == [{"package": {"ecosystem": "crates.io", "name": "simdutf8"},
                            "version": "0.1.5"}]
        return {"results": [{}]}
    assert screen({("simdutf8", "0.1.5"): []}, request,
                  ecosystem="crates.io")[0]["status"] == "QUERIED"
    with pytest.raises(ValueError, match="invalid Rust crate identity"):
        screen({("/private/path", "0.1.5"): []}, request, ecosystem="crates.io")


def test_stage1_json_install_uses_private_disk_and_exact_offline_resolver():
    source = stage1_followup.JSON_INSTALL
    compile(source, "json-install.py", "exec")
    for token in ('"/work/tmp"', '"--no-index"', '"--require-hashes"',
                  '"--only-binary=:all:"', '"--ignore-installed"',
                  '"installed_identity_match"', 'observed == expected'):
        assert token in source
    assert "--no-deps" not in source
    namespace = {"__name__": "fixture"}
    exec(source, namespace)
    classify = namespace["classify_failure"]
    assert classify("OSError: [Errno 28] No space left on device /private/host") == ["DISK_SPACE"]
    assert classify("ERROR: Could not find a version that satisfies the requirement") == [
        "NO_MATCHING_DISTRIBUTION"]
    assert classify("unrecognized private path") == ["OTHER"]


def test_stage1_json_install_diagnostic_only_fixed_categories(tmp_path):
    import json
    path = tmp_path / "json-install.json"
    path.write_text(json.dumps({"exit": 1, "private_disk_tmp": True,
                                "python_version": "3.12.16",
                                "categories": ["DISK_SPACE"], "raw": "/private/path"}))
    assert stage1_followup.read_json_install_diagnostic(tmp_path) == {
        "exit": 1, "private_disk_tmp": True, "python_version": "3.12.16",
        "categories": ["DISK_SPACE"]}
    path.write_text(json.dumps({"categories": ["/private/path"],
                                "python_version": "/private/path"}))
    assert stage1_followup.read_json_install_diagnostic(tmp_path) == {}


def test_stage1_json_exact_expected_identity_parser():
    ns = {"__name__": "fixture"}
    exec(stage1_followup.JSON_INSTALL, ns)
    parse = ns["expected_identities"]
    suffix = " --hash=sha256:" + "a" * 64
    assert parse(["fixture[extra,other-extra]==1.2" + suffix,
                  "meteorjson==3.13.0" + suffix]) == {
        "fixture": "1.2", "meteorjson": "3.13.0"}
    with pytest.raises(AssertionError):
        parse(["fixture==1.2" + suffix, "fixture==2.0" + suffix])
    with pytest.raises(AssertionError):
        parse(["fixture==1.2"])


def test_stage1_yyjson_commit_screen_sends_only_pinned_public_commit():
    calls = []
    def request(payload):
        calls.append(payload)
        if len(calls) == 1:
            return {"results": [{"vulns": [{"id": "OSV-FIXTURE"}],
                                 "next_page_token": "page2"}]}
        return {"results": [{}]}
    report = stage1_followup.yyjson_commit_screen(request)
    sha = stage1_followup.YYJSON_UPSTREAM_COMMIT
    assert calls == [[{"commit": sha}], [{"commit": sha, "page_token": "page2"}]]
    assert report["status"] == "QUERIED" and report["advisory_ids"] == ["OSV-FIXTURE"]
    assert "not the patched vendor binary" in report["coverage"]


def test_stage1_yyjson_commit_screen_does_not_approve_incomplete_response():
    def request(_payload):
        return {"results": [{"vulns": [{"id": "/private/path"}]}]}
    report = stage1_followup.yyjson_commit_screen(request)
    assert report["status"] == "INCOMPLETE"
    assert not report["advisory_ids"]


def test_stage1_yyjson_patch_summary_keeps_only_counts_and_digests():
    before = b"line1\nold\nline3\n"
    after = b"line1\nnew\nline3\n"
    evidence = stage1_followup.yyjson_patch_summary(before, after)
    assert not evidence["identical"]
    assert evidence["added_lines"] == evidence["removed_lines"] == 1
    assert len(evidence["diff_sha256"]) == 64
    assert "new" not in evidence and "old" not in evidence


def test_stage1_completed_cpu_scratch_is_discarded(tmp_path, monkeypatch):
    seen = []
    def fixture(graph, catalog, env, work):
        seen.append(work)
        (work / "temporary-file").write_text("fixture")
        return [{"status": "fixture"}]
    monkeypatch.setattr(stage1_cpu, "_cpu_research", fixture)
    assert stage1_cpu.cpu_research({}, None, {}, tmp_path) == [{"status": "fixture"}]
    assert len(seen) == 1 and not seen[0].exists()
    assert tmp_path.is_dir()


def test_stage1_selector_private_build_cleanup_preserves_retained_candidate(tmp_path, monkeypatch):
    retained = tmp_path / "retained"
    seen = []
    def fixture(graphs, source, catalog, env, work, retain):
        seen.append(work)
        (work / "temporary-file").write_text("fixture")
        retain.mkdir()
        (retain / "fixture.whl").write_bytes(b"fixture")
        return {"status": "fixture"}
    monkeypatch.setattr(stage1_cpu, "_selector_research", fixture)
    assert stage1_cpu.selector_research({}, None, None, {}, tmp_path, retained) == {
        "status": "fixture"}
    assert not seen[0].exists()
    assert (retained / "fixture.whl").read_bytes() == b"fixture"


def test_stage1_native_disk_rechecked_after_guest_provisioning(tmp_path, monkeypatch):
    from types import SimpleNamespace
    def runner(*args, **kwargs):
        def run(*args):
            pytest.fail("native build must not launch without sufficient disk")
        return run, {}
    monkeypatch.setattr(stage1_followup.cpu, "isolated_runner", runner)
    monkeypatch.setattr(stage1_followup.shutil, "disk_usage",
                        lambda path: SimpleNamespace(free=10))
    report, row = stage1_followup.native_build_attempt(
        tmp_path, tmp_path, tmp_path, None, {}, {"required_free_bytes": 20})
    assert row is None
    assert report["status"] == "NATIVE_BUILD_DISK_BUDGET_BLOCKED"
    assert report["additional_free_bytes_required"] == 10


def stage1_metadata_fixture(tmp_path, egg_info=True):
    import json
    version = stage1_followup.METADATA_VERSION
    out = tmp_path / "out"
    out.mkdir()
    dist = out / ("vllm-" + version + ".dist-info")
    dist.mkdir()
    metadata = ("Metadata-Version: 2.1\nName: vllm\nVersion: " + version +
                "\nRequires-Python: >=3.12\nRequires-Dist: packaging>=24.2\n\n")
    (dist / "METADATA").write_text(metadata)
    (tmp_path / "backend-result.json").write_text(json.dumps({"dist_info": dist.name}))
    if egg_info:
        egg = out / "vllm.egg-info"
        egg.mkdir()
        (egg / "PKG-INFO").write_text(metadata)
    return out, dist


@pytest.mark.parametrize("egg_info", [True, False])
def test_stage1_metadata_accepts_backend_receipt_and_reviewed_egg_sibling(tmp_path, egg_info):
    stage1_metadata_fixture(tmp_path, egg_info)
    report = stage1_followup.read_metadata_output(tmp_path)
    assert report["backend_return_verified"]
    assert report["retained_egg_info_observed"] is egg_info
    assert report["name"] == "vllm" and report["version"] == stage1_followup.METADATA_VERSION
    assert report["requires_python"] == ">=3.12"


@pytest.mark.parametrize("unexpected", ["other.egg-info", "other-1.dist-info", "private"])
def test_stage1_metadata_rejects_unexpected_siblings(tmp_path, unexpected):
    out, _ = stage1_metadata_fixture(tmp_path, False)
    (out / unexpected).mkdir()
    with pytest.raises(ValueError, match="ambiguous metadata output"):
        stage1_followup.read_metadata_output(tmp_path)


def test_stage1_metadata_rejects_backend_path_traversal_and_symlink(tmp_path):
    import json
    out, dist = stage1_metadata_fixture(tmp_path, False)
    receipt = tmp_path / "backend-result.json"
    receipt.write_text(json.dumps({"dist_info": "../" + dist.name}))
    with pytest.raises(ValueError, match="invalid metadata backend receipt"):
        stage1_followup.read_metadata_output(tmp_path)
    receipt.write_text(json.dumps({"dist_info": dist.name}))
    (out / "vllm.egg-info").symlink_to(dist, target_is_directory=True)
    with pytest.raises(ValueError, match="ambiguous metadata output"):
        stage1_followup.read_metadata_output(tmp_path)


def test_stage1_metadata_rejects_mismatched_egg_info(tmp_path):
    out, _ = stage1_metadata_fixture(tmp_path)
    pkg = out / "vllm.egg-info" / "PKG-INFO"
    pkg.write_text(pkg.read_text().replace("Name: vllm", "Name: other"))
    with pytest.raises(ValueError, match="unexpected actual metadata identity"):
        stage1_followup.read_metadata_output(tmp_path)



def test_stage1_evidence_rejects_empty_unresolved_with_failed_metadata():
    import r2o_stage1_evidence as evidence
    row = {"status": "ARTIFACT_IDENTITY_GRAPH_RESEARCH_ONLY",
           "approval": "NOT_APPROVED", "unresolved": [], "known_security_blockers": [],
           "metadata_comparator_pass": False}
    with pytest.raises(ValueError, match="graph unresolved or metadata verification failed"):
        evidence.complete_rows(row, {}, "torch_matched")


def test_stage1_evidence_rejects_wrong_strict_compiler_verdict():
    import r2o_stage1_evidence as evidence
    row = {"status": "ARTIFACT_IDENTITY_GRAPH_RESEARCH_ONLY",
           "approval": "NOT_APPROVED", "unresolved": [], "known_security_blockers": [],
           "metadata_comparator_pass": True, "metadata_comparator_includes_unresolved_rows": False,
           "current_json_root_compared": True,
           "metadata_without_torch_triton_exception_pass": True,
           "simulated_torch_triton_exception": True}
    with pytest.raises(ValueError, match="graph unresolved or metadata verification failed"):
        evidence.complete_rows(row, {}, "historical_simulated_exception")


def test_stage1_evidence_checks_actual_metadata_not_just_report_boolean():
    import copy
    import r2o_stage1_evidence as evidence
    metadata = {"name": "vllm", "version": stage1_followup.METADATA_VERSION,
                "backend_return_verified": True, "raw_metadata_sha256": "a" * 64,
                "requires_dist": [], "provides_extra": [], "requires_python": ">=3.12"}
    rows = [{"setuptools_version": v,
             "status": "ACTUAL_VLLM_METADATA_PASS_NOT_NATIVE_BUILD",
             "network_isolated": True, "oci_image": stage1_cpu.BUILD_IMAGE,
             "metadata": copy.deepcopy(metadata)} for v in ("79.0.1", stage1_cpu.PATCHED)]
    report = {"status": "PAIRED_ACTUAL_METADATA_PASS_NOT_NATIVE_BUILD",
              "actual_metadata_equal": True, "native_build_performed": False,
              "source_snapshot_sha256": "b" * 64, "results": rows}
    evidence.check_metadata_pair(report)
    rows[1]["metadata"]["requires_python"] = ">=3.13"
    with pytest.raises(ValueError, match="actual metadata differs"):
        evidence.check_metadata_pair(report)


def test_stage1_evidence_requires_exact_advisory_coverage(monkeypatch):
    import r2o_stage1_evidence as evidence
    from unittest.mock import Mock
    query = {("public-fixture", "1.0"): [{"basis": "exact_reported_version"}]}
    monkeypatch.setattr(evidence.screen, "query_inventory", Mock(return_value=query))
    scopes = {s: {stage1_followup.stage1.EXT: {}} for s in evidence.SCOPES}
    record = {"name": "public-fixture", "query_version": "1.0",
              "observations": query[("public-fixture", "1.0")],
              "status": "QUERIED", "advisory_ids": []}
    report = {"advisories": [record], "advisory_summary": {"queries": 1,
              "completed": 1, "matches": []}}
    evidence.check_advisories(report, scopes, scopes)
    report["advisories"] = []
    with pytest.raises(ValueError, match="missing advisory identities"):
        evidence.check_advisories(report, scopes, scopes)
    report["advisories"] = [record]
    record["status"] = "INCOMPLETE"
    with pytest.raises(ValueError, match="advisory coverage"):
        evidence.check_advisories(report, scopes, scopes)


def test_stage1_evidence_artifact_digest_and_member_inventory(tmp_path):
    import json
    import r2o_stage1_evidence as evidence
    path = tmp_path / "artifact.zip"
    revision = "a" * 40
    report = {"schema": 1, "revision": revision, "approval": "NOT_APPROVED"}
    with zipfile.ZipFile(path, "w") as z:
        for name in sorted(evidence.MEMBERS):
            z.writestr(name, json.dumps(report))
    digest = evidence.archives.sha(path)
    assert set(evidence.read_reports(path, digest, revision)) == evidence.MEMBERS
    with pytest.raises(ValueError, match="digest or size mismatch"):
        evidence.read_reports(path, "b" * 64, revision)
    with pytest.raises(ValueError, match="revision mismatch"):
        evidence.read_reports(path, digest, "c" * 40)
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("unexpected.json", "{}")
    with pytest.raises(ValueError, match="unexpected research artifact inventory"):
        evidence.read_reports(path, evidence.archives.sha(path), revision)


def test_stage1_evidence_incomplete_reports_never_create_lock(tmp_path):
    import r2o_stage1_evidence as evidence
    reports = {"stage1-followup.json": {}, "stage1-cpu.json": {}}
    review = evidence.evaluate(reports, {}, "a" * 64, tmp_path, {})
    assert review["status"] == "STAGE1_REPORT_CONSISTENCY_BLOCKED"
    assert set(review["gates"].values()) == {"BLOCKED"}
    assert review["approval"] == "NOT_APPROVED"
    assert not review["production_lock_created"] and not review["wheel_bytes_reverified"]



def test_stage1_actual_metadata_edges_identify_only_reviewed_pin_changes():
    import r2o_stage1_evidence as evidence
    env = mod.closure.default_environment()
    rows = [
        {"name": "setuptools", "specifier": "<80.0.0,>=78.1.1", "extras": [], "marker": None},
        {"name": "setuptools", "specifier": "<81.0.0,>=78.1.1", "extras": [],
         "marker": 'python_version > "3.11"'},
        {"name": "apache-tvm-ffi", "specifier": "==0.1.11", "extras": [], "marker": None},
        {"name": "fixture", "specifier": ">=1", "extras": ["feature"], "marker": None},
        {"name": "optional-fixture", "specifier": "", "extras": [], "marker": 'extra == "audio"'},
    ]
    graph = {name: {"version": version, "selected_extras": extras, "provides_extra": extras}
             for name, version, extras in (("setuptools", stage1_cpu.PATCHED, []),
                                            ("apache-tvm-ffi", evidence.native.FFI, []),
                                            ("fixture", "1.0", ["feature"]))}
    result = evidence.check_actual_metadata_edges({"requires_dist": rows}, graph, env)
    assert result["status"] == "EXACT_RUNTIME_PIN_MIGRATIONS_REQUIRED"
    assert len(result["conflicts"]) == 3 and not result["current_metadata_compatible"]
    rows[3]["specifier"] = ">=2"
    with pytest.raises(ValueError, match="unexpected actual metadata conflict"):
        evidence.check_actual_metadata_edges({"requires_dist": rows}, graph, env)
    rows[3]["specifier"] = ">=1"
    graph["fixture"]["selected_extras"] = []
    with pytest.raises(ValueError, match="dependency or extra absent"):
        evidence.check_actual_metadata_edges({"requires_dist": rows}, graph, env)



def test_stage1_native_cpu_probe_uses_real_derivative_and_disables_fallback():
    source = stage1_followup.NATIVE_CPU_PROBE
    compile(source, "native-runtime-probe.py", "exec")
    for token in ('"--require-hashes"', '"--no-index"', '"--only-binary=:all:"',
                  'TVM_FFI_DISABLE_TORCH_C_DLPACK="1"', 'sys.addaudithook',
                  'TorchDLPackExchangeAPIPtr', 'tvm_ffi.from_dlpack(src)',
                  'back.data_ptr() == src.data_ptr()', 'no_legacy_fallback',
                  'torch.bfloat16', 'gc.collect()', 'not torch.cuda.is_initialized()'):
        assert token in source
    assert '"--no-deps"' not in source


def test_stage1_native_cpu_receipt_rejects_skipped_or_uncontrolled_checks(tmp_path):
    import json
    path = tmp_path / "native-cpu-checks.json"
    checks = stage1_followup.NATIVE_CPU_CHECKS
    path.write_text(json.dumps({"checks": checks[:2]}))
    assert stage1_followup.read_native_cpu_checks(tmp_path) == checks[:2]
    path.write_text(json.dumps({"checks": checks[1:]}))
    assert stage1_followup.read_native_cpu_checks(tmp_path) == []
    path.write_text(json.dumps({"checks": checks + ["/private/path"]}))
    assert stage1_followup.read_native_cpu_checks(tmp_path) == []


def test_stage1_native_cpu_probe_requires_verified_candidate(tmp_path):
    result = stage1_followup.native_cpu_probe(tmp_path, tmp_path, {
        "artifact_sha256": "a" * 64, "file": "fixture.whl",
        "source_plan_matched": False, "build_identity_matched": False}, {})
    assert result["status"] == "NATIVE_CPU_RUNTIME_REVIEW_REQUIRED"
    assert not result["native_abi_qualified"] and not result["gpu_qualified"]
    assert not result["checks_passed"]


def test_stage1_graph_complete_requires_both_metadata_checks_and_exact_counts():
    import copy
    a = {"status": "ARTIFACT_IDENTITY_GRAPH_RESEARCH_ONLY", "unresolved": [],
         "metadata_comparator_pass": True, "metadata_without_torch_triton_exception_pass": True,
         "wheel_identity_count": 227, "distribution_count": 227}
    b = {**a, "metadata_without_torch_triton_exception_pass": False}
    graphs = {"torch_matched": a, "historical_simulated_exception": b}
    assert stage1_followup.complete_research_graphs(graphs)
    for field, value in (("metadata_comparator_pass", False), ("wheel_identity_count", 226),
                         ("metadata_without_torch_triton_exception_pass", False),
                         ("unresolved", [{"name": "fixture"}])):
        candidate = copy.deepcopy(graphs)
        candidate["torch_matched"][field] = value
        assert not stage1_followup.complete_research_graphs(candidate)
    assert not stage1_followup.complete_research_graphs({"torch_matched": a})



def test_stage1_evidence_binds_native_cpu_runtime_to_verified_derivative():
    import r2o_stage1_evidence as evidence
    runtime = {"status": "NATIVE_CPU_RUNTIME_PASS_NOT_GPU_QUALIFICATION",
               "approval": "NOT_APPROVED", "checks_passed": stage1_followup.NATIVE_CPU_CHECKS,
               "candidate_sha256": "a" * 64, "network_isolated": True,
               "oci_image": stage1_cpu.BUILD_IMAGE, "exit": 0,
               "jit_fallback_permitted": False, "independent_runtime_environment": False,
               "native_abi_qualified": False, "gpu_qualified": False}
    report = {"native_compile": {"candidate": {"artifact_sha256": "a" * 64},
                                "cpu_runtime": runtime}}
    evidence.check_native_cpu(report)
    for key, invalid in (("candidate_sha256", "b" * 64), ("exit", 1),
                         ("checks_passed", []), ("jit_fallback_permitted", True)):
        original = runtime[key]
        runtime[key] = invalid
        with pytest.raises(ValueError, match="native CPU runtime evidence"):
            evidence.check_native_cpu(report)
        runtime[key] = original



def test_stage1_candidate_source_overlays_are_exact_and_do_not_touch_checkout():
    import r2o_stage1_candidate as candidate
    for name, edits in candidate.SOURCE_EDITS.items():
        raw = (ROOT / name).read_bytes()
        patched = candidate.overlay_file(name, raw)
        assert patched != raw and (ROOT / name).read_bytes() == raw
        for old, new in edits:
            assert old not in patched and patched.count(new) == 1
        with pytest.raises(ValueError, match="candidate source anchor changed"):
            candidate.overlay_file(name, raw + edits[0][0])
    with pytest.raises(ValueError, match="unreviewed candidate source path"):
        candidate.overlay_file("setup.py", b"fixture")


def test_stage1_candidate_expected_metadata_changes_only_three_edges():
    import r2o_stage1_candidate as candidate
    rows = [{"name": n, "specifier": spec, "extras": [], "marker": marker}
            for n, spec, marker in (
                ("setuptools", "<80.0.0,>=78.1.1", None),
                ("setuptools", "<81.0.0,>=78.1.1", 'python_version > "3.11"'),
                ("apache-tvm-ffi", "==0.1.11", None), ("fixture", ">=1", None))]
    baseline = {"requires_dist": rows, "provides_extra": ["audio"], "requires_python": ">=3.11"}
    result = candidate.expected_metadata(baseline)
    assert sum(r["specifier"] == "==84.1.0" for r in result["requires_dist"]) == 2
    assert any(r["name"] == "apache-tvm-ffi" and r["specifier"] == "==0.1.16"
               for r in result["requires_dist"])
    assert rows[-1] in result["requires_dist"] and rows[0]["specifier"].startswith("<80")
    with pytest.raises(ValueError, match="incomplete runtime pin migration"):
        candidate.expected_metadata({**baseline, "requires_dist": rows[1:]})


def test_stage1_candidate_offline_install_uses_hashes_origins_and_resolver():
    import r2o_stage1_candidate as candidate
    compile(candidate.INSTALL, "candidate-install.py", "exec")
    for token in ('"--require-hashes"', '"--no-index"', '"--only-binary=:all:"',
                  '"--without-pip"', 'archive["hashes"]["sha256"]', '"direct_url.json"',
                  '"check"', 'assert len(expected) == 227', 'TVM_FFI_DISABLE_TORCH_C_DLPACK="1"'):
        assert token in candidate.INSTALL
    assert '"--no-deps"' not in candidate.INSTALL
    row = {"name": "fixture", "file": "fixture-1.0+local-py3-none-any.whl",
           "version": "1.0+local", "artifact_sha256": "a" * 64, "size": 100,
           "selected_extras": ["feature"]}
    line = candidate.requirements_text([row])
    assert line == ("fixture[feature] @ file:///inputs/wheels/fixture-1.0%2Blocal-py3-none-any.whl"
                    " --hash=sha256:" + "a" * 64 + "\n")
    report = candidate.research_manifest([row])
    assert report["kind"] == "candidate_acquisition_manifest_not_install_lock"
    assert report["approval"] == "NOT_APPROVED"
    assert not report["torch_triton_exception_permitted"]


def test_stage1_candidate_requires_all_installed_identities_and_valid_receipt(tmp_path):
    import json
    import r2o_stage1_candidate as candidate
    path = tmp_path / "full-install-receipt.json"
    receipt = {"phase": "METADATA_WRITTEN", "installed_count": 227,
               "origin_count": 227, "pip_check": True}
    path.write_text(json.dumps(receipt))
    assert candidate.read_receipt(tmp_path) == receipt
    for key, invalid in (("phase", "/private/path"), ("installed_count", 228),
                         ("origin_count", True), ("pip_check", 1)):
        path.write_text(json.dumps({**receipt, key: invalid}))
        assert candidate.read_receipt(tmp_path) == {}
    with pytest.raises(ValueError, match="candidate graph is incomplete"):
        candidate.candidate_rows({})
