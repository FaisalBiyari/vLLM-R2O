# Serving and process-management security — Correction 10

This policy applies to the current-source **single-host** R2O reference
launcher, not historical release wheels or arbitrary direct vLLM commands.
Use an ordinary, dedicated Linux account with Python 3.12 or later, Linux
pidfds and a kernel supporting PR_SET_CHILD_SUBREAPER. Install and qualify
the current wheel first; an installer-created venv with an incomplete
r2o-install record is rejected. A manually managed venv is not automatically
qualified. The launcher does not download or rebuild any packages.

## Launch and manage

```bash
MODEL=/path/to/trusted/model bash serve.sh
# Ctrl-C ends log following only (after managed startup).
# Or start without following logs:
MODEL=/path/to/trusted/model bash serve.sh --detach

PORT=8000 bash serve.sh status
PORT=8000 bash serve.sh logs
PORT=8000 bash serve.sh stop
```

Startup confirmation means that a supervisor created the server process;
it does not prove that vLLM loaded the model, allocated KV cache, or bound
the API socket. Check the log and health endpoint. The port preflight is
not a reservation: the actual vLLM bind is authoritative.

The default host is 127.0.0.1, and default port is 8000. An unauthenticated
loopback deployment is intended for a trusted single-user machine or a
secured local reverse proxy; local processes can still access it. Use a key
on shared hosts even with loopback. Without explicit key/TLS settings:

```bash
curl --fail http://127.0.0.1:8000/health
```

## Remote serving

Prefer an authenticated TLS reverse proxy on the designated LAN interface,
with a firewall limiting source hosts and a loopback backend. If binding
vLLM directly to a non-loopback address, **all** of the following are needed:

- R2O_HOST: explicit IPv4 or IPv6 address (prefer one designated interface).
- R2O_ALLOW_REMOTE=1: deliberate non-loopback opt-in. Wildcard addresses
  0.0.0.0 and :: expose every applicable interface and are not recommended.
- R2O_API_KEY_FILE or VLLM_API_KEY: one strong 32–256 character ASCII
  bearer token containing only letters, digits, underscores or hyphens.
  Never provide both. Prefer a private file, not a shell-history command
  or --api-key argument.
- R2O_TLS_CERT and R2O_TLS_KEY: a valid certificate chain and matching
  unencrypted private key. Certificate must be regular, owned by root or
  the operator and not group/world writable; key must be owned by the
  operator, private (0600 or stricter), regular, with one hard link.
  Use an appropriate hostname/IP SAN and trust chain. Do not disable
  certificate verification on clients.

Example (replace the documentation IP and TLS paths with your deployment):

```bash
umask 077
mkdir -p "$HOME/.config/vllm-r2o"
# Create once; avoid overwriting an existing token.
(set -o noclobber; python3 -c 'import secrets; print(secrets.token_urlsafe(48))' \
  > "$HOME/.config/vllm-r2o/api.key")

R2O_HOST=192.0.2.10 R2O_ALLOW_REMOTE=1 \
  R2O_API_KEY_FILE="$HOME/.config/vllm-r2o/api.key" \
  R2O_TLS_CERT=/path/to/server-chain.pem \
  R2O_TLS_KEY=/path/to/private-key.pem \
  MODEL=/path/to/trusted/model bash serve.sh --detach
```

Use the same token as the client's OpenAI-compatible API key and the
HTTPS endpoint as its base URL. The strict guard requires bearer
authentication on **every** HTTP method and path (including health,
metrics, invocations, unknown routes, and OPTIONS) and WebSocket
handshake. It does not authenticate via query parameters, cookies or
duplicate Authorization headers. Do not put secrets in URLs or use a
browser CORS bypass. To check an authenticated endpoint without putting
the secret in curl's argv, use a private curl config file or feed a header
through standard input:

```bash
{ printf 'Authorization: Bearer '; tr -d '\r\n' < "$HOME/.config/vllm-r2o/api.key"; printf '\n'; } \
  | curl --fail --header @- --cacert /path/to/trusted-ca.pem https://server.example:8000/health
```

A key supplied through the private file is loaded into the process
environment, never included in server/supervisor argv, state or launcher
messages. Root, the same UID, a debugger or trusted loaded model code may
access process environment or memory. Use a dedicated account, restrict
logs, rotate exposed keys, and restart the server after changing them.
Do not expose the service directly to the public Internet. TLS and a
shared token do not provide multi-tenant isolation, rate limiting, per-user
authorization or protection against inference resource exhaustion. Put
untrusted clients behind a properly configured gateway.

The opt-in --r2o-strict-auth CLI guard is specific to the Python HTTP
frontend. Ordinary direct upstream vLLM launches retain upstream behavior
and their prefix-limited --api-key contract. Do not assume a direct
vllm serve command receives this launcher's protections. The managed preset
selects one Python API server, disables Rust frontend/bench, dev routes,
runtime LoRA updating and response-body debugging, and supplies
loopback internal host/DP/NIXL addresses and a unique private IPC directory.
It is not a multi-node or gRPC launcher. Other application/plugin code and
non-HTTP transport settings require separate qualification.

## Trusted model code and preserved tuning

R2O_TRUST_REMOTE_CODE defaults off. Set it to 1 only after reviewing and
pinning the model's code and source. Model weights, tokenizer, templates,
custom libraries, and the Python environment remain trust inputs. Do not
serve as root. R2O_ALLOW_REMOTE and R2O_TRUST_REMOTE_CODE follow the
[Boolean grammar](R2O_ENVIRONMENT_POLICY.md). Arbitrary extra CLI args
are not accepted by serve.sh. This prevents last-wins bind, auth and
frontend overrides. The existing model, TP, GPU list, dtype, MTP, YaRN,
prefix-cache, Mamba, graph and compute optimization settings are retained.
Explicit architecture overrides remain supported; no hardware gate is
waived. See the environment policy for tuning knobs. The older profile
wrappers now delegate to this canonical preset; their legacy MTP_K knob
maps to MTP when MTP is unset, with historical default 2. The historical
per-host differences are retained in Git history, not separate qualified
current profiles.

## Ownership, logs and recovery

| Setting | Meaning |
| --- | --- |
| PORT | Decimal 1–65535, default 8000; instance selector |
| R2O_STATE_DIR | Private state root, default XDG_STATE_HOME/vllm-r2o or ~/.local/state/vllm-r2o |
| LOG | Optional new log filename in an existing trusted directory |
| R2O_STOP_GRACE | TERM grace period in seconds, default 30, range 1–300 |
| R2O_STOP_WAIT | Stop-client wait limit in seconds, default 45, range 1–600 |

Use the same account, state root and port for status, logs and stop. Each
port uses a private directory with an exclusive lock, atomic state.json,
a same-UID Unix control socket and a unique 0600 log. State directories
must be operator-owned and private; symlink or replaceable shared parent
directories are rejected. Choose a short state root if the Linux AF_UNIX
path limit is reached. LOG is created exclusively: an existing path,
symlink or hard link is refused instead of truncated. Store private logs
locally; they can contain prompt/model/application information.

The supervisor starts a separate session and acts as Linux child subreaper.
Stop contacts the live supervisor for the specific run ID, not the PID
shown in state.json. The supervisor signals only its direct or adopted
children via pidfds, waits and escalates after the grace period. It keeps
the instance lock while reaping descendants, including workers that enter
a separate session. It does not use pgrep, killall, fuser, a GPU device
sweep, or unverified process-group/PID signaling. Private IPC state is
removed after the workload exits. A stop wait timeout does not authorize
another cleanup method. Longer server shutdown may need a larger grace and
wait limit. A PID in the status output is diagnostic, not authority.

If the supervisor is killed uncatchably, the OS or filesystem fails, or
state/control becomes inaccessible, the script cannot prove that orphaned
GPU workers are gone. It refuses PID-based cleanup and a new launch for
the same active state. Do not delete active state, replace its lock or
change the state root to bypass this safeguard. An administrator must
independently establish that this workload and all its workers are gone
(e.g. after a verified reboot), then archive the uncertain per-port
directory while no supervisor is using it and start with a fresh directory.
Do not use a broad GPU cleanup sweep. This is cooperative single-user
ownership, not a sandbox for malicious same-UID software or a cgroup
service manager. For stronger containment use a correctly configured
systemd/cgroup unit with a dedicated account and the same network policy.

The historical scripts/kill_vllm-python.sh name now delegates to
serve.sh stop for the selected port/state root. It never kills all
Python, vLLM, or ROCm processes. Old unmanaged servers must be stopped
by their original service manager. The legacy Docker build and entrypoint
are retired; they fail explicitly. See [Docker status](../docker-r2o/README.md).

## Regression and hardware qualification

```bash
# Run as the ordinary Linux serving user, not root.
python3 -I tests/standalone_tests/test_r2o_serving_security.py -v
python3 -m pytest --noconftest -q tests/rocm/test_r2o_launch_environment.py
```

These tests use a synthetic executable, real local sockets, ASGI scopes,
test-only TLS material, process ownership and real Linux pidfds. They
exercise authentication, invalid inputs, lifecycle, unrelated process
preservation, filesystem permissions and reference arguments without
allocating a GPU or downloading a model. The [R2O CPU gate](R2O_CI.md) includes both standalone and launcher suites;
the installed-runtime profile also tests the actual CLI and application
middleware construction. These regressions are not evidence
of end-to-end TLS/frontend, native ROCm, ALU, performance, or distributed
qualification. Before release, use a clean current-main build on the
target hardware: verify authenticated and rejected HTTP/WebSocket
requests (including alternate routes), TLS verification, graceful worker
cleanup, API readiness, numerical correctness and tuned serving throughput.
