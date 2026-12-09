# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Linux-only detached R2O supervisor; no process-name or GPU-device sweeps."""

import argparse
import ctypes
import errno
import fcntl
import json
import os
import select
import signal
import socket
import stat
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path

ACTIVE = {"starting", "running", "stopping"}
STOP_GRACE = 30
POLL = 0.1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def private_dir(path):
    path = Path(path).absolute()
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
            and not info.st_mode & 0o077, f"state directory must be owned and private: {path}")
    return path.resolve()


def private_file(path, flags, mode=0o600):
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK, mode)
    info = os.fstat(fd)
    if not (stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
            and not info.st_mode & 0o077 and info.st_nlink == 1):
        os.close(fd)
        raise ValueError(f"file must be regular, private, owned and not hard-linked: {path}")
    return fd


def state_dir(root, port):
    return private_dir(private_dir(root) / str(port))


def read_state(directory):
    try:
        fd = private_file(directory / "state.json", os.O_RDONLY)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "r") as stream:
        data = json.load(stream)
    require(isinstance(data, dict) and isinstance(data.get("run_id"), str)
            and data.get("state") in ACTIVE | {"finished", "failed"},
            "invalid supervisor state; refuse to act")
    return data


def write_state(directory, data):
    pending = directory / (".state-" + uuid.uuid4().hex)
    try:
        fd = private_file(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, directory / "state.json")
    finally:
        pending.unlink(missing_ok=True)


def socket_path(directory):
    path = directory / "control.sock"
    require(len(os.fsencode(path)) < 108, "state directory too long for Linux control socket")
    return path


def peer_uid(sock):
    return struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]


def control(directory, data, command):
    """Only the private, same-UID live supervisor can accept a stop request."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(2)
        conn.connect(str(socket_path(directory)))
        require(peer_uid(conn) == os.getuid(), "control peer is not the current user")
        conn.sendall((json.dumps({"run_id": data["run_id"], "command": command}) + "\n").encode())
        with conn.makefile("rb") as stream:
            response = json.loads(stream.readline(8192))
    require(response.get("run_id") == data["run_id"], "supervisor run changed")
    require(response.get("ok") is True, "supervisor rejected request")
    return response


def reserve_log(directory, requested):
    if requested:
        path = Path(requested).absolute()
        require(path.parent.is_dir(), "explicit LOG parent must already exist")
    else:
        path = directory / ("serve-" + time.strftime("%Y%m%d-%H%M%S") + "-"
                            + uuid.uuid4().hex[:12] + ".log")
    fd = private_file(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    return path, fd


def start(args, command):
    directory = state_dir(args.state_dir, args.port)
    sockpath = socket_path(directory)
    lockfd = private_file(directory / "instance.lock", os.O_RDWR | os.O_CREAT)
    logfd = ready_r = ready_w = None
    proc = None
    data = None
    try:
        try:
            fcntl.flock(lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("an R2O supervisor already owns this port/state directory") from None
        previous = read_state(directory)
        require(not previous or previous["state"] not in ACTIVE,
                "previous supervisor did not finish; ownership uncertain, refusing a new launch")
        if sockpath.exists() or sockpath.is_symlink():
            require(stat.S_ISSOCK(sockpath.lstat().st_mode)
                    and sockpath.lstat().st_uid == os.getuid(), "unexpected control socket path")
            sockpath.unlink()
        # Refuse rather than truncate even an old log, symlink or hard link.
        logpath, logfd = reserve_log(directory, args.log)
        data = {"run_id": uuid.uuid4().hex, "state": "starting", "port": args.port,
                "log": str(logpath), "created": time.time(), "supervisor_pid": None}
        write_state(directory, data)
        ready_r, ready_w = os.pipe2(os.O_CLOEXEC)
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", str(Path(__file__).resolve()), "_supervise",
             str(directory), str(lockfd), str(ready_w), str(args.grace), "--", *command],
            stdin=subprocess.DEVNULL, stdout=logfd, stderr=logfd,
            start_new_session=True, pass_fds=(lockfd, ready_w),
        )
        os.close(ready_w)
        ready_w = None
        # Keep no lock copy in the launcher/follower.
        os.close(lockfd)
        lockfd = None
        readable, _, _ = select.select([ready_r], [], [], 10)
        require(bool(readable), "supervisor startup unconfirmed; inspect status and log")
        with os.fdopen(ready_r, "rb") as stream:
            ready_r = None
            response = json.loads(stream.readline(8192))
        require(response.get("ok") is True, "supervisor failed to start; inspect the log")
        print(f"R2O supervisor started (not model-ready); port={args.port}", flush=True)
        print(f"Log: {logpath}", flush=True)
        print("Stop: bash serve.sh stop (use the same PORT and R2O_STATE_DIR)", flush=True)
        if not args.detach:
            print("Ctrl-C stops log following only; the server stays managed.", flush=True)
            return follow(directory, data)
        return 0
    except BaseException:
        if proc is None and data is not None:
            data.update(state="failed", exit_code=1)
            write_state(directory, data)
        raise
    finally:
        for fd in (lockfd, logfd, ready_r, ready_w):
            if fd is not None:
                os.close(fd)


def become_subreaper():
    libc = ctypes.CDLL(None, use_errno=True)
    # PR_SET_CHILD_SUBREAPER: adopt orphaned grandchildren even if they
    # create a new session. No unrelated process becomes our child.
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot become child subreaper")
    require(hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"),
            "Linux pidfd support is required")
    fd = os.pidfd_open(os.getpid())
    os.close(fd)


def direct_children():
    """Only direct children of this still-live supervisor are eligible.

    Reaping happens in the same thread, never between opening a child pidfd
    and sending a signal. Adopted descendants are dealt with in subsequent
    passes; process groups, numeric PID files and command names are not used.
    """
    parent = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            raw = (entry / "stat").read_text()
            fields = raw.rsplit(")", 1)[1].split()
            if int(fields[1]) == parent:
                yield int(entry.name)
        except (OSError, ValueError, IndexError):
            continue


def signal_children(sig, sent):
    for pid in direct_children():
        if pid in sent:
            continue
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            # A direct child cannot have its PID reused until we reap it.
            signal.pidfd_send_signal(fd, sig)
            sent.add(pid)
        except ProcessLookupError:
            pass
        finally:
            os.close(fd)


def supervise(directory, lockfd, ready, grace, command):
    os.umask(0o077)
    data = read_state(directory)
    require(data is not None and data["state"] == "starting", "invalid launch state")
    listener = None
    child = None
    deadline = None
    term_sent, kill_sent = set(), set()
    root_code = None
    requested = False
    ready_sent = False

    def stop_signal(*_):
        nonlocal requested
        requested = True

    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def begin_stop():
        nonlocal deadline
        if deadline is None:
            deadline = time.monotonic() + grace
            data.update(state="stopping")
            write_state(directory, data)
            signal_children(signal.SIGTERM, term_sent)

    try:
        become_subreaper()
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(socket_path(directory)))
        os.chmod(socket_path(directory), 0o600)
        listener.listen(8)
        listener.settimeout(POLL)
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, close_fds=True)
        data.update(state="running", supervisor_pid=os.getpid(), child_pid=child.pid)
        write_state(directory, data)
        os.write(ready, b'{"ok":true}\n')
        ready_sent = True
        os.close(ready)
        while True:
            # Reap every exited direct/adopted child. ChildProcessError is
            # the kernel's confirmation that no child (hence no descendant
            # under our subreaper) remains.
            while True:
                try:
                    pid, status = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    pid = -1
                    break
                if pid == 0:
                    break
                term_sent.discard(pid)
                kill_sent.discard(pid)
                if pid == child.pid:
                    root_code = os.waitstatus_to_exitcode(status)
                    child.returncode = root_code
            if pid == -1:
                break
            if requested or root_code is not None:
                begin_stop()
            if deadline is not None:
                signal_children(signal.SIGTERM, term_sent)
                if time.monotonic() >= deadline:
                    signal_children(signal.SIGKILL, kill_sent)
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            with conn:
                try:
                    conn.settimeout(0.5)
                    require(peer_uid(conn) == os.getuid(), "foreign control peer")
                    with conn.makefile("rb") as stream:
                        message = json.loads(stream.readline(4096))
                    require(message.get("run_id") == data["run_id"], "wrong run")
                    require(message.get("command") in ("status", "stop"), "unknown command")
                    if message["command"] == "stop":
                        requested = True
                    conn.sendall((json.dumps({"ok": True, "run_id": data["run_id"],
                                              "state": data["state"]}) + "\n").encode())
                except (OSError, ValueError, TypeError, AttributeError):
                    continue
        code = 0 if requested else (root_code if root_code is not None else 1)
        data.update(state="finished" if code == 0 else "failed", exit_code=code,
                    child_exit_code=root_code, ended=time.time())
        write_state(directory, data)
        return 0 if code == 0 else 1
    except BaseException:
        # If initialization failed before the child existed, mark the run
        # failed. Otherwise preserve active state if cleanup cannot be
        # confirmed; a new start must never assume orphaned workers are gone.
        if child is None:
            data.update(state="failed", exit_code=1, ended=time.time())
            write_state(directory, data)
        else:
            print("Supervisor failure: ownership remains uncertain; do not restart blindly.",
                  file=sys.stderr, flush=True)
            # Make a best effort to terminate only direct/adopted children,
            # holding the lock until the kernel confirms no child remains.
            end = time.monotonic() + grace
            while True:
                try:
                    pid, status = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    data.update(state="failed", exit_code=1, ended=time.time())
                    write_state(directory, data)
                    break
                if pid:
                    term_sent.discard(pid)
                    kill_sent.discard(pid)
                    if pid == child.pid:
                        child.returncode = os.waitstatus_to_exitcode(status)
                else:
                    signal_children(signal.SIGTERM, term_sent)
                    if time.monotonic() >= end:
                        signal_children(signal.SIGKILL, kill_sent)
                    time.sleep(POLL)
        if not ready_sent:
            try:
                os.write(ready, b'{"ok":false}\n')
            except OSError:
                pass
        raise
    finally:
        if not ready_sent:
            os.close(ready)
        if listener is not None:
            listener.close()
            socket_path(directory).unlink(missing_ok=True)
        os.close(lockfd)


def follow(directory, data):
    fd = private_file(data["log"], os.O_RDONLY)
    with os.fdopen(fd, "rb") as stream:
        while True:
            chunk = stream.read(65536)
            if chunk:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                continue
            current = read_state(directory)
            if not current or current["run_id"] != data["run_id"]:
                return 0
            if current["state"] not in ACTIVE:
                return 0 if current.get("exit_code") == 0 else 1
            # An unexpectedly dead supervisor is not an infinite log tail.
            try:
                control(directory, current, "status")
            except (OSError, ValueError):
                current = read_state(directory)
                if current and current["run_id"] == data["run_id"] and current["state"] in ACTIVE:
                    raise ValueError("supervisor unavailable; workload ownership uncertain") from None
                continue
            time.sleep(0.25)


def manage(args):
    directory = state_dir(args.state_dir, args.port)
    data = read_state(directory)
    if data is None:
        print("No managed R2O run for this port/state directory.")
        return 0 if args.action == "status" else 1
    if args.action == "logs":
        return follow(directory, data)
    if data["state"] not in ACTIVE:
        print(json.dumps(data, sort_keys=True))
        return 0
    try:
        control(directory, data, args.action)
    except (OSError, ValueError):
        raise ValueError("live supervisor unavailable; refusing PID-based cleanup; inspect state and log") from None
    if args.action == "status":
        print(json.dumps(read_state(directory), sort_keys=True))
        return 0
    print("Managed stop requested; waiting for all owned descendants.", flush=True)
    end = time.monotonic() + args.wait
    while time.monotonic() < end:
        current = read_state(directory)
        if current and (current["run_id"] != data["run_id"] or current["state"] not in ACTIVE):
            print("Managed run stopped.", flush=True)
            return 0
        time.sleep(0.2)
    raise ValueError("stop still in progress; consult status, do not kill unrelated processes")


def main():
    os.umask(0o077)
    # Private internal mode receives inherited descriptors only from start.
    if len(sys.argv) > 1 and sys.argv[1] == "_supervise":
        directory, lockfd, ready, grace = sys.argv[2:6]
        require(sys.argv[6] == "--" and len(sys.argv) > 7, "missing supervisor command")
        return supervise(Path(directory), int(lockfd), int(ready), int(grace), sys.argv[7:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "stop", "logs"))
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--log")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--grace", type=int, default=STOP_GRACE)
    parser.add_argument("--wait", type=int, default=STOP_GRACE + 15)
    before, separator, command = sys.argv[1:], "", []
    if "--" in before:
        index = before.index("--")
        before, separator, command = before[:index], "--", before[index + 1:]
    args = parser.parse_args(before)
    require(1 <= args.port <= 65535, "invalid port")
    require(1 <= args.grace <= 300 and 1 <= args.wait <= 600, "invalid shutdown timeout")
    if args.action == "start":
        require(separator and command, "missing server command")
        return start(args, command)
    require(not separator, "management commands do not accept a server command")
    return manage(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, TypeError, IndexError) as exc:
        print(f"R2O supervisor: {exc}", file=sys.stderr)
        sys.exit(1)
