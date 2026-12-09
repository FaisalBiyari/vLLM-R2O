# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-free serving/security regressions. Run as an ordinary Linux user."""

import asyncio
import importlib.util
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "r2o_test_" + "a" * 40
ACTIVE = {"starting", "running", "stopping"}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


auth = load_module("r2o_auth", "vllm/entrypoints/serve/middleware/r2o_auth.py")
supervisor = load_module("r2o_supervisor", "tools/r2o_serve_supervisor.py")


class AuthenticationTests(unittest.TestCase):
    def invoke(self, path, headers=(), kind="http", method="POST"):
        events = []

        async def app(scope, receive, send):
            events.append("app")

        async def send(message):
            events.append(message)

        async def receive():
            raise AssertionError("unauthenticated request body must not be read")

        with patch.dict(os.environ, {"VLLM_API_KEY": TOKEN}):
            middleware = auth.R2OAuthenticationMiddleware(app)
            asyncio.run(middleware({"type": kind, "path": path, "method": method,
                                    "root_path": "/prefix", "headers": headers},
                                   receive, send))
        return events

    def test_every_route_and_http_method_is_guarded(self):
        for route in ("/v1/chat/completions", "/v2", "/invocations", "/health",
                      "/metrics", "/tokenize", "/load_lora_adapter", "/docs",
                      "/prefix/v1/models", "/unknown", "/"):
            for method in ("GET", "POST", "OPTIONS", "HEAD"):
                with self.subTest(route=route, method=method):
                    events = self.invoke(route, method=method)
                    self.assertEqual(events[0]["status"], 401)
                    self.assertNotIn("app", events)
                    self.assertNotIn(TOKEN.encode(), events[1]["body"])

    def test_bearer_and_duplicate_headers(self):
        valid = (b"authorization", b"Bearer " + TOKEN.encode())
        self.assertEqual(self.invoke("/invocations", [valid]), ["app"])
        self.assertEqual(self.invoke("/", [(b"Authorization", b"bearer " +
                                           TOKEN.encode())]), ["app"])
        for headers in ([(b"authorization", b"Basic " + TOKEN.encode())],
                        [(b"authorization", b"Bearer wrong")],
                        [(b"authorization", b"Bearer " + TOKEN.encode() + b" ")],
                        [valid, valid],
                        [valid, (b"Authorization", b"Bearer wrong")]):
            with self.subTest(headers=len(headers)):
                self.assertEqual(self.invoke("/", headers)[0]["status"], 401)

    def test_websocket_and_lifespan(self):
        self.assertEqual(self.invoke("/v1/realtime", kind="websocket"),
                         [{"type": "websocket.close", "code": 1008}])
        self.assertEqual(self.invoke("/v1/realtime",
                         [(b"authorization", b"Bearer " + TOKEN.encode())],
                         kind="websocket"), ["app"])
        self.assertEqual(self.invoke("/", kind="lifespan"), ["app"])

    def test_missing_or_invalid_secret_fails_closed(self):
        for token in (None, "", "short", "a" * 31, "a" * 257, "a" * 32 + "\n",
                      "a" * 32 + ":", "a" * 32 + "\u00e9"):
            with self.subTest(token_length=len(token or "")):
                with self.assertRaises(ValueError):
                    auth.validate_token(token)

    def test_strict_frontend_excludes_bypass_modes(self):
        baseline = dict(r2o_strict_auth=True, api_key=None, host="127.0.0.1",
                        ssl_certfile=None, ssl_keyfile=None)
        with patch.dict(os.environ, {"VLLM_API_KEY": TOKEN}):
            auth.validate_strict_frontend(SimpleNamespace(**baseline))
            for change in (dict(api_key=[TOKEN]), dict(grpc=True), dict(grpc_port=9),
                           dict(headless=True), dict(uds="/tmp/socket"),
                           dict(data_parallel_multi_port_external_lb=True),
                           dict(host="0.0.0.0"), dict(host="localhost")):
                with self.subTest(change=list(change)):
                    with self.assertRaises(ValueError):
                        auth.validate_strict_frontend(SimpleNamespace(**(baseline | change)))
            with self.assertRaises(ValueError):
                auth.validate_strict_frontend(SimpleNamespace(**baseline), rust_frontend=True)
            auth.validate_strict_frontend(SimpleNamespace(
                **(baseline | dict(host="0.0.0.0", ssl_certfile="/cert", ssl_keyfile="/key"))))
        auth.validate_strict_frontend(SimpleNamespace(r2o_strict_auth=False))


@unittest.skipUnless(sys.platform.startswith("linux") and os.getuid() != 0,
                     "real Linux lifecycle tests require an ordinary user")
class ServingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="r2o-t-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.venv = self.root / "venv"
        self.bin = self.venv / "bin"
        self.bin.mkdir(parents=True)
        (self.bin / "python").symlink_to(sys.executable)
        self.capture = self.root / "capture.json"
        self.worker = self.root / "worker.pid"
        self.worker_ready = self.root / "worker.ready"
        self.probe = self.bin / "vllm"
        self.probe.write_text("#!" + sys.executable + "\n" + """
import json, os, pathlib, signal, subprocess, sys, time
capture = pathlib.Path(os.environ["PROBE_CAPTURE"])
payload = {"argv": sys.argv[1:], "has_key": bool(os.getenv("VLLM_API_KEY")),
           "internal": [os.getenv(k) for k in ("VLLM_HOST_IP", "VLLM_DP_MASTER_IP",
                      "VLLM_NIXL_SIDE_CHANNEL_HOST", "VLLM_RPC_BASE_PATH",
                      "VLLM_SERVER_DEV_MODE", "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
                      "VLLM_USE_RUST_FRONTEND")]}
if os.environ.get("PROBE_MODE") == "tree":
    child = subprocess.Popen([sys.executable, "-c",
        "import os,pathlib,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "pathlib.Path(os.environ['PROBE_WORKER_READY']).touch(); time.sleep(20)"],
        start_new_session=True)
    pathlib.Path(os.environ["PROBE_WORKER"]).write_text(str(child.pid))
pending = capture.with_suffix(".tmp")
pending.write_text(json.dumps(payload))
pending.replace(capture)
print("probe started", flush=True)
mode = os.environ.get("PROBE_MODE")
if mode == "fail":
    sys.exit(7)
if mode == "exit":
    sys.exit(0)
time.sleep(20)
""")
        self.probe.chmod(0o700)
        self.env = {"HOME": str(self.root), "PATH": os.environ["PATH"],
                    "VENV": str(self.venv), "MODEL": "/model",
                    "R2O_STATE_DIR": str(self.root / "s"),
                    "R2O_STOP_GRACE": "1", "R2O_STOP_WAIT": "8",
                    "PROBE_CAPTURE": str(self.capture), "PROBE_WORKER": str(self.worker),
                    "PROBE_WORKER_READY": str(self.worker_ready)}
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.env["PORT"] = str(sock.getsockname()[1])
        self.directory = Path(self.env["R2O_STATE_DIR"]) / self.env["PORT"]
        self.addCleanup(self.stop_if_running)

    def command(self, *args, env=None, script=None):
        return subprocess.run(["bash", str(script or ROOT / "serve.sh"), *args],
                              env=self.env | (env or {}), capture_output=True,
                              text=True, timeout=15)

    def status(self):
        return json.loads((self.directory / "state.json").read_text())

    def wait_for(self, predicate, timeout=8):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        self.fail("condition did not become true")

    def stop_if_running(self):
        if (self.directory / "state.json").is_file():
            try:
                if self.status()["state"] in ACTIVE:
                    self.command("stop")
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass

    def start(self, **env):
        result = self.command("--detach", env=env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.wait_for(self.capture.exists)
        return json.loads(self.capture.read_text())

    def reject(self, message=None, **env):
        result = self.command("--detach", env=env)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        if message:
            self.assertIn(message, result.stdout + result.stderr)
        self.assertFalse(self.capture.exists())
        return result

    def test_local_defaults_and_private_state(self):
        payload = self.start(VLLM_SERVER_DEV_MODE="1", VLLM_HOST_IP="192.0.2.2",
                             VLLM_USE_RUST_FRONTEND="1", VLLM_ALLOW_RUNTIME_LORA_UPDATING="1")
        argv = payload["argv"]
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
        self.assertEqual(argv[argv.index("--port") + 1], self.env["PORT"])
        self.assertNotIn("--trust-remote-code", argv)
        self.assertNotIn("--r2o-strict-auth", argv)
        state = self.status()
        self.assertEqual(state["state"], "running")
        self.assertEqual(payload["internal"], ["127.0.0.1"] * 3 +
                         [state["rpc_dir"], "0", "0", "0"])
        for path, mode in ((self.directory, 0o700), (self.directory / "state.json", 0o600),
                           (self.directory / "instance.lock", 0o600),
                           (self.directory / "control.sock", 0o600),
                           (Path(state["rpc_dir"]), 0o700), (Path(state["log"]), 0o600)):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), mode, str(path))
        self.assertEqual(self.command("stop").returncode, 0)
        self.assertEqual(self.status()["state"], "finished")
        self.assertFalse(Path(state["rpc_dir"]).exists())
        self.assertIn("probe started", self.command("logs").stdout)

    def test_remote_and_invalid_network_requests_fail_before_spawn(self):
        self.reject("R2O_ALLOW_REMOTE", R2O_HOST="0.0.0.0")
        self.reject("API key", R2O_HOST="0.0.0.0", R2O_ALLOW_REMOTE="yes")
        self.reject("requires TLS", R2O_HOST="0.0.0.0", R2O_ALLOW_REMOTE="1",
                    VLLM_API_KEY=TOKEN)
        self.reject("IPv4 or IPv6", R2O_HOST="localhost")
        self.reject("R2O_ALLOW_REMOTE", R2O_ALLOW_REMOTE="maybe")
        self.reject("R2O_TRUST_REMOTE_CODE", R2O_TRUST_REMOTE_CODE="2")
        self.reject("PORT", PORT="65536")
        self.reject("PORT", PORT="0")
        self.reject("supplied together", R2O_TLS_CERT="/nonexistent")
        self.reject("MODEL", MODEL="--host")

    def test_secret_file_validation_and_no_secret_in_args_or_state(self):
        key = self.root / "key"
        key.write_text(TOKEN + "\n")
        key.chmod(0o644)
        self.reject("private", R2O_API_KEY_FILE=str(key))
        key.chmod(0o600)
        link = self.root / "link"
        link.symlink_to(key)
        self.reject(R2O_API_KEY_FILE=str(link))
        self.reject("not both", VLLM_API_KEY=TOKEN, R2O_API_KEY_FILE=str(key))
        result = self.reject("32-256", VLLM_API_KEY="too-short")
        self.assertNotIn("too-short", result.stdout + result.stderr)
        payload = self.start(R2O_API_KEY_FILE=str(key), R2O_TRUST_REMOTE_CODE=" yes ")
        self.assertTrue(payload["has_key"])
        self.assertIn("--r2o-strict-auth", payload["argv"])
        self.assertIn("--trust-remote-code", payload["argv"])
        state = self.status()
        self.assertNotIn(TOKEN, json.dumps(payload))
        self.assertNotIn(TOKEN, json.dumps(state))
        for pid in (state["supervisor_pid"], state["child_pid"]):
            self.assertNotIn(TOKEN.encode(), Path(f"/proc/{pid}/cmdline").read_bytes())
        self.assertNotIn(TOKEN, Path(state["log"]).read_text())

    @unittest.skipUnless(shutil.which("openssl"), "openssl required for TLS fixture")
    def test_explicit_remote_tls_and_key(self):
        cert = self.root / "cert.pem"
        key = self.root / "key.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048",
                        "-nodes", "-days", "1", "-subj", "/CN=localhost",
                        "-keyout", str(key), "-out", str(cert)],
                       check=True, capture_output=True, timeout=10)
        key.chmod(0o600)
        env = dict(R2O_HOST="0.0.0.0", R2O_ALLOW_REMOTE="1", VLLM_API_KEY=TOKEN,
                   R2O_TLS_CERT=str(cert), R2O_TLS_KEY=str(key))
        key.chmod(0o644)
        self.reject("private", **env)
        key.chmod(0o600)
        payload = self.start(**env)
        argv = payload["argv"]
        self.assertEqual(argv[argv.index("--host") + 1], "0.0.0.0")
        self.assertEqual(argv[argv.index("--ssl-certfile") + 1], str(cert))
        self.assertEqual(argv[argv.index("--ssl-keyfile") + 1], str(key))
        self.assertIn("--r2o-strict-auth", argv)
        self.assertNotIn(TOKEN, json.dumps(payload))

    def test_collision_and_log_refusal_do_not_touch_existing_files(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", int(self.env["PORT"])))
            occupied.listen()
            self.reject("cannot bind")
        original = self.root / "old.log"
        original.write_text("keep this")
        original.chmod(0o600)
        self.reject(LOG=str(original))
        symlink = self.root / "symlink.log"
        symlink.symlink_to(original)
        self.reject(LOG=str(symlink))
        self.assertEqual(original.read_text(), "keep this")
        self.start()
        state = self.status()
        second = self.command("--detach")
        self.assertNotEqual(second.returncode, 0)
        self.assertEqual(self.status()["run_id"], state["run_id"])

    def test_state_parent_and_symlink_refusals(self):
        shared = self.root / "shared"
        shared.mkdir(mode=0o777)
        shared.chmod(0o777)
        self.reject("unsafe shared", R2O_STATE_DIR=str(shared / "state"))
        self.assertFalse((shared / "state").exists())
        real = self.root / "real"
        real.mkdir(mode=0o700)
        alias = self.root / "alias"
        alias.symlink_to(real, target_is_directory=True)
        self.reject("symlink parent", R2O_STATE_DIR=str(alias / "state"))
        self.assertFalse((real / "state").exists())
        self.reject("private", R2O_STATE_DIR=str(shared))

    def test_stop_only_owned_tree_and_separate_session_worker(self):
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
        try:
            self.start(PROBE_MODE="tree")
            self.wait_for(self.worker.exists)
            self.wait_for(self.worker_ready.exists)
            worker_pid = int(self.worker.read_text())
            worker_fd = os.pidfd_open(worker_pid)
            try:
                # Historical cleanup name must use the same owned supervisor.
                before = time.monotonic()
                result = self.command(script=ROOT / "scripts/kill_vllm-python.sh")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertGreaterEqual(time.monotonic() - before, 1.0)
                self.assertIsNone(unrelated.poll())
                self.assertEqual(self.status()["state"], "finished")
                # pidfd remains tied to that exact worker, even if PID is reused.
                import select
                self.assertTrue(select.select([worker_fd], [], [], 2)[0])
            finally:
                os.close(worker_fd)
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=5)

    def test_uncertain_state_and_forged_pid_do_not_signal_unrelated_process(self):
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
        try:
            self.directory.mkdir(parents=True, mode=0o700)
            self.directory.parent.chmod(0o700)
            state = self.directory / "state.json"
            state.write_text(json.dumps({"state": "running", "run_id": "stale",
                                        "supervisor_pid": unrelated.pid,
                                        "child_pid": unrelated.pid}))
            state.chmod(0o600)
            self.assertNotEqual(self.command("stop").returncode, 0)
            self.reject("ownership uncertain")
            self.assertIsNone(unrelated.poll())
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=5)

    def test_natural_exit_failure_and_restart(self):
        result = self.command(env={"PROBE_MODE": "fail"})
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.status()["state"], "failed")
        self.assertEqual(self.status()["child_exit_code"], 7)
        prior = self.status()
        self.wait_for(lambda: not (self.directory / "control.sock").exists())
        self.capture.unlink()
        self.start(PROBE_MODE="exit")
        self.wait_for(lambda: self.status()["state"] == "finished")
        self.assertNotEqual(prior["run_id"], self.status()["run_id"])
        self.assertNotEqual(prior["log"], self.status()["log"])

    def test_two_ports_are_independent(self):
        self.start()
        first = self.status()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            second_port = str(probe.getsockname()[1])
        self.assertNotEqual(second_port, self.env["PORT"])
        second_capture = self.root / "second.json"
        second_env = dict(PORT=second_port, PROBE_CAPTURE=str(second_capture))
        second_dir = self.directory.parent / second_port
        try:
            result = self.command("--detach", env=second_env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.wait_for(second_capture.exists)
            second = json.loads((second_dir / "state.json").read_text())
            self.assertNotEqual(first["run_id"], second["run_id"])
            self.assertNotEqual(first["rpc_dir"], second["rpc_dir"])
            self.assertEqual(self.command("stop").returncode, 0)
            self.assertEqual(self.status()["state"], "finished")
            result = self.command("status", env=second_env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout)["state"], "running")
        finally:
            if (second_dir / "state.json").exists():
                self.command("stop", env=second_env)

    def test_ctrl_c_only_ends_the_log_follower(self):
        follower = subprocess.Popen(["bash", str(ROOT / "serve.sh")],
                                    env=self.env, start_new_session=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True)
        try:
            self.wait_for(self.capture.exists)
            self.wait_for(lambda: self.status()["state"] == "running")
            follower.send_signal(signal.SIGINT)
            stdout, stderr = follower.communicate(timeout=5)
            self.assertEqual(follower.returncode, 130, stdout + stderr)
            result = self.command("status")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout)["state"], "running")
            self.assertEqual(self.command("stop").returncode, 0)
        finally:
            if follower.poll() is None:
                follower.terminate()
                follower.communicate(timeout=5)

    def test_incomplete_verified_install_and_extra_cli_args_are_rejected(self):
        (self.venv / "r2o-install").mkdir()
        self.reject("incomplete verified installation")
        result = self.command("--detach", "--host", "0.0.0.0")
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
