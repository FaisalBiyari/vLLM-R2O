# Hardware detection and architecture isolation — Correction 6

Architecture selection follows the visible GPU that will execute the operation.
R2O no longer treats the first physical AMD SMI device, the first device used
by a native helper, or a compilation target as the architecture of every GPU.
The serving script does not supply an implicit HSA override. Correction 9
retires the historical Docker build recipe; Correction 10 retires its
entrypoint as well.

## Explicit overrides remain supported

`HSA_OVERRIDE_GFX_VERSION` remains an operator-controlled ROCm setting. R2O
preserves an inherited value verbatim, including an explicitly empty value.
An unset override stays unset. The canonical `serve.sh` does not inject
`10.3.0`. The retired Dockerfile and entrypoint cannot build or serve an image.

For an environment that intentionally requires the existing override, set it
before starting the process:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0 MODEL=/path/to/model bash serve.sh
```

For a future qualified Docker deployment, pass the setting explicitly with
`-e HSA_OVERRIDE_GFX_VERSION=10.3.0` if required. Removing the runtime override
never turns a gfx1030-only build into a multi-architecture build. See the
[retirement notice](../docker-r2o/README.md).

R2O uses the effective architecture reported by ROCm under that configuration.
It does not convert the override text into proof that a GPU is compatible.
The architecture report still does not establish attention/collective native
ABI compatibility, tensor layout, precision, topology, or peer atomics; those
component checks remain in force. Existing force and disable controls do not
waive them.

`PYTORCH_ROCM_ARCH` is a compilation target. It is no longer assigned by the
serving preset or baked into the runtime image, and it does not authorize a
runtime kernel. Build stages retain their explicit target configuration.

## Selected devices and visibility

`get_gcn_arch(device)` accepts a visible CUDA/HIP ordinal or `torch.device`.
An explicit ordinal refers to the runtime's visible device namespace.
With no device argument it uses the current GPU after HIP initialization;
before initialization, it describes visible device zero. Feature suffixes
such as `:sramecc-:xnack-` are removed before exact architecture comparisons.
Malformed names such as `gfx10300` do not enable the gfx1030 path.

Architecture discovery has two stages:

1. **Before HIP initialization**, AMD SMI can supply an architecture only
   when the requested HIP identity is established, or the inventory has the
   same architecture on every device. AMD SMI list order is not assumed to
   equal HIP device order on a mixed host. Override settings, ambiguous
   mappings and masks that need runtime interpretation use a bounded probe
   in a separate Python interpreter. That child initializes HIP before
   enumerating devices; the parent architecture query does not initialize it.
2. **After HIP initialization**, PyTorch's runtime device properties are
   authoritative. Worker device binding refreshes the per-device architecture
   inventory. Changing the current device selects that device's entry.
   The homogeneous inventory has a constant architecture fast path for graph
   compilation; mixed-device lookup remains specific to the selected device.

The pre-initialization cache includes `CUDA_VISIBLE_DEVICES`,
`HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, `GPU_DEVICE_ORDINAL`, and HSA
architecture override settings. A changed visibility or override setting
cannot reuse an earlier environment's architecture result. These variables
operate at different runtime layers; see AMD's
[GPU isolation documentation](https://rocm.docs.amd.com/en/develop/reference/system-optimization/gpu-isolation.html).

The canonical `serve.sh` preset continues to use `GU` as its GPU list and
passes it through `ROCR_VISIBLE_DEVICES`; it clears its older HIP/CUDA/ordinal
masks. For example, `GU=2,3 TP=2` selects that pair for the preset. Direct vLLM
launches retain their supplied visibility settings. The historical Docker
entrypoint is retired and cannot start a server.
This correction does not change the preset's other optimization defaults.

`RocmPlatform.get_device_capability(1)` now describes visible GPU 1, rather
than reusing GPU 0's capability. Its existing omitted-argument behavior still
describes visible GPU 0; `device_id=None` selects the current GPU. Attention
and MLA-prefill selection use the latter so capability validation and backend
priorities refer to the same device. Architecture-dependent paged-attention
and Triton-availability results are not cached across different GPUs.
Chunked decode passes the query tensor's device to those gates and to the
gfx1030 split-KV check, including runtime reports with feature suffixes.
FP8 cache interpretation in prefill and decode also follows the query device;
output quantization limits come from the actual output dtype. Triton launches
guard the query device and restore the caller's device afterward. Split-KV
occupancy uses the selected GPU's processor count.

## Native dispatch and other architectures

The affected skinny-GEMM, INT4, paged-attention, W4A8 and Octave paths now
use PyTorch's per-device properties instead of process-wide first-device
architecture or LDS caches. Dispatch that needs the current device first
guards the owning tensor's device. An unrelated current GPU cannot determine
the architecture used for that tensor's native launch.

The gfx1100 dense GPTQ, WMMA and MoE entry points independently reject another
runtime architecture. A binary containing multiple GPU targets can register
an operator once for the process even where that target has only an empty
device stub. Operator registration therefore does not prove that the current
GPU has an executable implementation. Architecture checks run before launch.
The gfx1030 and gfx1150–gfx1153 native checks also use exact tokens.
`gfx1250` retains its CDNA classification and is excluded from the custom
ROCm paged-attention kernel, whose compiled implementations do not support
it. Python selects the Triton alternative; a direct native call is rejected
before entering the unsupported device body.

The canonical managed launcher allows automatic attention selection rather
than forcing `ALU_ATTN`. A direct vLLM user may request an explicit backend
subject to validation, but does not inherit the managed launcher policy.
A non-gfx1030 device does not acquire
gfx1030 eligibility from the build target, another GPU's report, or a stale
process-wide architecture flag.

Mixed-device dispatch correctness is not a qualification of arbitrary
heterogeneous tensor-parallel serving. A deployment still needs matching
compiled targets, supported model/backends, numerical checks and the
[Correction 5 collective contract](R2O_QUICKREDUCE.md). In particular, the
collective architecture-agreement and peer requirements are unchanged.

## Regression and hardware qualification

The CPU regressions exercise the production architecture helper, platform
methods and launch scripts, with external GPU inventory/runtime services
substituted:

```bash
.venv/bin/python -m pytest -q \
  tests/rocm/test_r2o_architecture.py \
  tests/rocm/test_r2o_launch_environment.py
```

They cover selected/current devices, reversed AMD SMI/HIP ordering, changed
visibility, effective HSA reports, failed probes, exact architecture tokens,
attention routing after device switches and a full-graph `torch.compile`
case. A child-process regression executes the actual runtime probe and checks
that device counting follows HIP initialization.

Before the fix, requesting device 1 on a simulated `[gfx1030, gfx942]`
inventory returned capability `(10, 3)` and retained gfx1030 eligibility.
The corrected source returns `(9, 4)` and excludes the gfx1030 route for that
device. The launch regressions also reproduce the prior override overwrite
and forced attention backend.

Validation in the CPU-only review environment used an import scaffold for the
partial source checkout; the architecture, platform and launcher behavior
under test came from the production files. The combined run passed all 105
tests: 49 architecture regressions, 8 launcher regressions and 48 retained
ALU-policy regressions. The only warning came from an external pytest plugin.
The unmodified launchers failed 7 of the 8 launcher regressions.

The FP8 regression also reproduces a numerical failure: cache values
`[1, -2, 4]` decoded with the opposite GPU's valid format become either
`[0.5, -1, 2]` or `[2, -4, 8]`. Selecting the owning GPU's format preserves
the original values exactly in both directions.

The actual C++ architecture helper also passed a host build with
`-std=c++17 -Wall -Wextra -Werror -pthread` and a property-service fixture.
That check covers canonical names, selected/current devices, concurrent
reads and gfx1250 exclusion. It does not compile a HIP translation unit.

On physical ROCm hardware, rebuild the exact source with the targets needed
by the test group, then run:

```bash
.venv/bin/python -m pytest -q \
  tests/kernels/quantization/test_rocm_skinny_gemms.py \
  tests/kernels/quantization/test_mxfp4_w4a8_rdna3.py \
  tests/kernels/quantization/test_rdna3_compile_guards.py \
  tests/kernels/attention/test_attention.py \
  tests/kernels/attention/test_rocm_octave.py \
  tests/rocm/test_r2o_architecture_model.py
```

Record the source commit, native module hashes, compiled GPU targets,
ROCm/PyTorch versions, GPU identities, visible ordinals and effective runtime
architecture reports. Exercise both orders of a mixed-device pair with the
current device deliberately different from the tensor's device. Check valid
results on supported targets and rejection before launch on unsupported ones.
The chunked-attention cases cover both prefill and decode on an FN/FNUZ GPU
pair, with exact cache values and output saturation in the selected FP8 dtype.
Run the model regression on gfx1030 and a non-gfx1030 ROCm target; it compares
automatic attention selection against the explicit stock Triton backend
using the existing log-probability comparison criteria.

CPU tests and the host C++ helper check do not establish HIP compilation,
fat-binary execution, physical GPU numerical equivalence, Docker image
correctness or serving performance. Those remain pending until the exact
corrected build is exercised on the corresponding hardware.
