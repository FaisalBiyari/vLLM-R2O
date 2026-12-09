# QuickReduce and distributed communication — Correction 5

QuickReduce is an optional ROCm tensor-parallel collective. Current R2O uses
one in-tree routing and compatibility policy for the built-in ROCm platform
and the ALU platform. Native QuickReduce is enabled only after every rank
agrees on its configuration, binary, devices and peer capabilities. A normal
startup rejection retains RCCL on every rank. Collective agreement failures
and native execution failures require the worker group to stop.

## Defaults and supported profiles

The gfx1030 route remains an explicit opt-in. The canonical serving preset
defaults QR off and codec NONE, without a default external library path.
The legacy Docker recipe and entrypoint are retired. See [environment policy](R2O_ENVIRONMENT_POLICY.md).
Use the [CI qualification profiles](R2O_CI.md) for TP2/TP4 numerical
verification and the separate withheld legacy experiment. Set
`VLLM_ROCM_GFX1030_QUICK_REDUCE=1` and
`VLLM_ROCM_GFX1030_QUICK_REDUCE_SO` to the absolute path of a compatible,
source-built module, with `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=FP`.
These settings request qualification; they do not authorize a launch by
themselves. An old wheel or standalone ALU QuickReduce library is not an
R2O-compatible binary merely because its filename or exported methods match.

| Property | External gfx1030 profile | Built-in ROCm profile |
| --- | --- | --- |
| Runtime architecture | Exactly `gfx1030` | Exactly `gfx942` or `gfx950` |
| Tensor-parallel size | 2 or 4 | 2, 4 or 8 |
| Input precision | FP16 | Existing FP16/BF16 profile, subject to agreed settings |
| Codec | Uncompressed `FP` | Agreed supported codec; INT3 remains TP2-only |
| Payload | Positive, divisible by 16 bytes, at most 327680 bytes | Agreed size and codec thresholds within native capacity |
| Device group | Distinct GPUs on one host | Distinct GPUs on one host |
| Peer checks | Every directed peer edge must provide access and native atomics | Same directed peer checks |
| Topology | Fully connected one-hop XGMI group | TP4/TP8 require a fully connected one-hop XGMI group; TP2 may use qualified PCIe peers |
| Native contract | Exact R2O QuickReduce ABI 1 | Exact R2O QuickReduce ABI 1 |
| Graph capture | RCCL | RCCL |

The runtime architecture comes from the selected device, not device zero or
the distributed rank. `HSA_OVERRIDE_GFX_VERSION` remains available to the
operator: the code evaluates the architecture reported by ROCm with that
configuration in effect. A force setting does not waive the runtime report,
native ABI, tensor, topology or peer-atomic checks.

`ALU_DISABLE`, `ALU_PLATFORM_COMPAT_ONLY` and `ALU_DISABLE_QUICK_REDUCE`
exclude the ALU/gfx1030 QuickReduce route. Batch-invariant execution also
excludes QuickReduce. The resolved startup decision is shared by the whole
group; one disabled or incompatible rank cannot leave the others using QR.
`ALU_DISABLE_BACKEND` applies to attention, independently of QR.
`ALU_FORCE` and `ALU_FORCE_QUICK_REDUCE` do not replace the explicit R2O QR
enable setting or its compatible native module. Companion-specific PCIe and
serialized-graph opt-ins do not waive this R2O contract.

The ROCm serving communicator withholds legacy `CustomAllreduce` and AITER
custom IPC collectives, including on CDNA. Their independent initialization,
buffer and rank-selection protocols are not certified by QR's native ABI or
peer-atomic gate. The ROCm router uses group-qualified QR and group-agreed
RCCL, with the existing batch-invariant path retained when requested.
`VLLM_ROCM_GFX1030_CUSTOM_AR` and other custom-AR opt-ins cannot bypass this
policy. Standalone custom-AR numerical tests remain qualification tools, not
permission to enable that route in serving. CUDA's unrelated routes are unchanged.

The optional AITER FlyDSL QuickReduce route is also withheld: its separate,
unversioned collective interface does not satisfy the new R2O contract.
The built-in HIP quantized codecs remain eligible under their agreed settings.

Stateless ROCm groups use RCCL and do not initialize optional IPC collectives.
Their startup metadata uses the provided TCP-store group's object-gather API;
they do not call registered-group Gloo APIs on an unregistered process group.

## Native module contract

Both profiles must expose all of the following callable methods. The two
profile strings are deliberately different, even though the lifecycle ABI
number is shared.

| Method | Required result or role |
| --- | --- |
| `qr_abi_version()` | Exactly `1` |
| `qr_profile()` | `gfx1030-fp16-fp-v1` externally, `rocm-fp16-bf16-v1` in-tree |
| `qr_device_identity(device)` | Selected visible device's PCI BDF |
| `qr_peer_access(device, peer_bus_id)` | Directed peer access and native atomics |
| `qr_max_size()` | 327680 bytes externally; 2 GiB for the built-in profile |
| `init_custom_qr(rank, world_size, max_bytes)` | Allocate under the selected GPU context |
| `qr_get_handle(ptr)` | Export the local IPC allocation |
| `qr_open_handles(ptr, handles, peer_bus_ids)` | Validate and import agreed peers |
| `qr_all_reduce(ptr, input, output, codec, cast)` | Validate and submit one collective |
| `qr_quiesce(ptr)` | Synchronize the owning device for coordinated shutdown |
| `qr_close_peers(ptr)` | Close imported mappings before exporter release |
| `qr_destroy(ptr)` | Release a quiesced communicator after imports close |

Missing methods, noncallable attributes, a different version or profile, and
rank-disagreeing module hashes reject QR before IPC initialization. ALU's
`QR_LIFECYCLE_ABI` is a separate interface and is not accepted as an alias.

Build the external profile from the complete corrected checkout:

```bash
VENV=/absolute/path/to/rocm/venv bash experimental/gfx1030/quickreduce/build.sh
```

The experimental source files now include the shared implementation under
`csrc/rocm/quickreduce/`; copying the experimental subdirectory alone is
insufficient. The builder targets gfx1030, derives the extension suffix and
PyTorch C++ ABI from the selected interpreter, and checks the resulting module's
ABI/profile. The historical Docker QR builder is retired and refuses to build;
use only the reviewed native build path above. Successful compilation and import
are prerequisites for physical qualification, not its completion.

With the intended QR request environment set, `bash verify-r2o.sh` also checks
the requested native ABI/profile and required callable interface, and reports
its capacity. This import check does not exercise rank agreement, peer access,
native atomics or a GPU collective.

## Why peer access and topology are separate checks

A positive GPU peer-copy check is insufficient for a collective whose
synchronization uses peer atomics. Each rank resolves all group members to
its own visible GPU inventory and checks the outgoing links from its owning
device. Every rank must succeed, covering both directions of every pair.

The native gate queries HIP peer access and
`hipDeviceGetP2PAttribute(..., hipDevP2PAttrNativeAtomicSupported, source,
destination)`. An unavailable, failed or negative query rejects the group.
The host topology predicate is an additional condition. gfx1030 TP2 no longer
receives a PCIe exception. Built-in CDNA TP2 retains PCIe eligibility only when
both directed native-atomic/access checks succeed; it is not an exception to
those checks. CDNA TP4/TP8 require the full XGMI clique. An XGMI name or a presumed
hive is not a substitute for the directed native checks or successful IPC imports.

Native flag publication uses system-scope release stores, and peer flag waits
use system-scope acquire loads. Producers fence before publication. These
ordering changes still require compiler/ISA inspection and physical execution;
an atomic capability report alone does not prove the entire kernel protocol.

These gates are conservative eligibility checks. They do not prove physical
memory ordering or qualify a virtualized mapping, an ACS/IOMMU configuration,
an arbitrary PCIe fabric, or a particular GPU/driver combination. No code in
this correction changes host isolation settings or bypasses peer checks.
AMD documents the [peer attribute API](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.3/doxygen/html/group___driver.html)
and the separate [native-atomic attribute](https://rocm.docs.amd.com/projects/HIP/en/latest/doxygen/html/hip__runtime__api_8h_source.html).

## Rank agreement and native initialization

All ranks in an eligible CPU control group participate before optional GPU
resources are initialized. Local device detection, environment parsing,
module loading and capability failures become negative startup outcomes.
They do not permit a rank-local return while another rank enters a collective.

The group compares the selected native profile, exact ABI and callable
interface, module SHA-256, physical identities, architecture, capacities,
precision/codec settings and effective thresholds. The same path string is
not sufficient: two paths may name identical modules, and the same path on
different workers may contain different bytes. Device identities must be
distinct and all ranks must belong to the same host.

The serving communicator agrees on an available RCCL complement before
constructing the optional QR accelerator. QR initialization then proceeds
through coordinated phases:

1. Validate configuration, native compatibility, topology and directed peers.
2. Allocate the communicator on the explicit selected device and export its
   IPC handle; exchange the outcome from every rank.
3. Import peer handles using the agreed peer identities; exchange import
   outcomes before marking the communicator active.
4. Mark QR active only after every rank successfully imports its peers.

Incompatible configuration, a missing library, an old ABI, unsupported GPU,
duplicate device, missing peer atomics or a rejected topology leave QR off
on all ranks. Recoverable allocation/import failures require successful
coordinated cleanup before fallback is allowed. A failed control collective
does not establish that peers are safe; it raises a fatal group error.

Native entry points independently validate communicator identities, owning
device, handle storage and count, input/output precision and layout, payload
capacity, alignment and aliasing. Calling the native module directly does
not bypass its peer qualification or tensor validation.

## Dispatch and RCCL fallback

An active group's route is determined by shared tensor metadata: precision,
element count, byte count and the agreed profile. The ordinary distributed
contract still applies: ranks issue matching collectives in the same order
with matching tensor shape and dtype. The hot path does not exchange metadata
to repair callers that violate that contract.

Rank-local input strides or pointer alignment do not change the selected
transport. Eligible inputs are materialized as contiguous, aligned tensors
when needed; already compatible inputs avoid that copy. A bad output buffer
or wrong-device tensor raises an error rather than selecting another
collective on only one rank.

When QR does not accept a payload, the group uses its agreed RCCL complement.
If the selected PyNccl communicator disappears, becomes disabled or returns
no output after submission, the operation fails. It is never retried through
another collective. The same rule applies to a native launch error, asynchronous
GPU failure, or failed synchronization: restart and diagnose the worker group.

Without an eligible AITER communicator, the compiler does not register AITER
all-reduce/RMSNorm or its quantization fusions. An eager fused-helper fallback
uses the qualified collective followed by the current IR RMSNorm operation.
Gemma retains its FP32 `1 + weight` calculation before the output cast.

The ALU platform's exact communicator class is redirected to this in-tree
implementation before import. Other platform plugins retain their own class
selection. The ALU repository and its independently versioned native ABI are
not modified by this change.

## Graphs, streams and lifetime

QuickReduce graph capture is withheld for both profiles. Captured collectives
use RCCL, while eligible eager operations may use QR. The outer
`GroupCoordinator.graph_capture()` context also suppresses QR during uncaptured
warmup on the graph stream; checking only whether capture is already active
would miss those calls. Nested contexts retain the suppression until the last
context exits. Native QR entry points independently reject graph capture.
This avoids embedding unqualified IPC-buffer reuse in a graph that can be
replayed outside the host submission protocol.

A native communicator binds to its first submission stream. Later submissions
on a different stream are rejected rather than racing over shared IPC buffers.
Use one serialized submission sequence per communicator; a host lock alone
does not establish ordering between GPU streams.

This restriction can reduce performance relative to earlier QR graph serving.
Withholding legacy ROCm custom-AR/AITER paths may also change eager collective
latency and throughput, even when QR itself was previously disabled.
Historical throughput results do not qualify the changed collective route;
measure the current source before claiming equivalent latency or throughput.
Restoring native graph replay requires separate evidence for changing payloads,
stream ownership, simultaneous graphs, lifetime and actual hardware ordering.

Shutdown stops new submissions and graph replay before collectively closing
the communicator. The phases are:

1. Quiesce each owning device and confirm that all ranks succeeded.
2. Close all imported peer mappings and confirm that all ranks succeeded.
3. Release local exported allocations.

An exporter is not freed while an importer may still use it. Cleanup errors
propagate. The Python destructor neither initiates collectives nor frees
exported memory unilaterally. `CudaCommunicator.destroy()` closes QR before
the dependent CPU/device process groups are destroyed.

## Qualification commands and outstanding evidence

Rebuild the exact current source, including the matching QR native module.
Record the R2O commit, wheel/module hashes, ROCm/HIP/PyTorch versions, selected
visible ordinals, physical identities, group size and directed peer results.
Run in an isolated group with no active serving work.

The CPU policy and startup regression suites are:

```bash
.venv/bin/python -m pytest -q \
  tests/distributed/test_r2o_quickreduce_policy.py \
  tests/distributed/test_r2o_quickreduce_startup.py \
  tests/distributed/test_r2o_rocm_communicator.py \
  tests/distributed/test_aiter_rms_fallback.py
```

The dependency-light policy suite exercises eligibility, rank disagreement
and the exact ALU communicator remapping. Startup tests run the production
Python classes with fake native endpoints, including independent worker
processes, asymmetric failures, partial initialization, ordered cleanup,
PyNccl readiness agreement and nested graph suppression. The real Gloo case
requires a host that permits local sockets. CPU tests do not qualify native
compilation or GPU execution.

After physical peer and peer-atomic qualification, run the GPU tests with the
actual rebuilt external module path:

```bash
export VLLM_ROCM_GFX1030_QUICK_REDUCE_SO=/absolute/path/to/qualified_module.so
R2O_TEST_COLLECTIVES=1 R2O_TEST_TP=2 .venv/bin/python -m pytest -q \
  tests/rocm/test_r2o_collective_numerics.py
```

Repeat the gfx1030 QR numerical cases with TP4; TP8 is outside this profile.
The LLM missing-module regression uses TP2 to match its small test model's
head geometry. Qualify the built-in CDNA route separately on its supported
architectures and group sizes, including the graph-routing tests in
`tests/distributed/test_rocm_quick_reduce.py`.

Required evidence includes numerical agreement with RCCL and an independent
reference; zero mutation of input tensors; rank-local strided/unaligned views;
payload boundaries; missing or incompatible native modules on one rank;
configuration disagreement; IPC staging/import rollback; wrong-device and
malformed-buffer rejection; repeated initialization/collective teardown;
RCCL graph replay with changing rank-tagged payloads; and a real vLLM generation
comparison with QR disabled versus unavailable.

Inject lost-rank, transport and asynchronous native failures only in disposable
workers with external supervision. A bounded test controller does not guarantee
recovery of a GPU after a driver-level fault. Failure requires diagnosis and a
fresh worker group, not local fallback or repeated retries.

Native compilation, multi-GPU execution, model-quality equivalence and serving
performance remain release gates until measured on the exact corrected build.
See [numerical qualification](R2O_NUMERICAL_VALIDATION.md) for reference
tolerances and [ALU attention compatibility](R2O_ALU_COMPATIBILITY.md) for the
independent attention ABI.

## Verification of this correction

The local CPU checks use the production Python class source with fake native
and device endpoints in an isolated import scaffold. They exercise policy,
asymmetric startup failures, ordered cleanup, PyNccl readiness agreement,
capture suppression and the rule against retrying a failed native launch.
Independent worker cases use a two-process Pipe transport to exchange real
rank reports.

| Check | Local result |
| --- | --- |
| Targeted CPU collective regressions | 150 passed, 57 deselected: 71 policy/selector, 39 startup/lifecycle, 7 communicator, and 33 existing QR/AITER cases |
| Retained Correction 4 ALU policy regressions | 48 passed |
| Targeted Python lint and syntax checks | Passed |
| C++ syntax of canonical and external binding translation units | Both passed against CPU PyTorch headers; this is not a HIP kernel build |
| Shell syntax of both QR builders and the verification script | Passed |
| Real two-rank Gloo regression | Blocked before communicator construction: local socket creation returned `Operation not permitted` |
| Native HIP build, physical GPU collectives, model equivalence and performance | Not executed; qualification remains pending |

The real-Gloo regression remains executable on a host that permits sockets;
it is not marked as an expected failure or converted to a passing skip.
The targeted CPU run explicitly deselects it and excludes GPU/model cases.
The Pipe and fake-native cases do not replace that transport check or the
hardware qualification matrix above.
