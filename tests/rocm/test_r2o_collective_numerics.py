# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit opt-in numerical qualification on a previously qualified XGMI group."""

import multiprocessing as mp
import os
import queue
import time
import traceback
from datetime import timedelta

import pytest
import torch


def _check_native_quickreduce_rejections(comm, device, rank, world):
    """Bypass the Python router to verify the installed native boundary."""
    assert comm._qr_ops.qr_max_size() == 327680
    with pytest.raises(RuntimeError, match="world size 2 or 4"):
        comm._qr_ops.init_custom_qr(rank, 8, 327680)
    with pytest.raises(RuntimeError, match="invalid byte capacity"):
        comm._qr_ops.init_custom_qr(rank, world, 327696)
    inp = torch.ones(8192, device=device, dtype=torch.float16)
    out = torch.empty_like(inp)
    overlap = torch.empty(8200, device=device, dtype=inp.dtype)
    invalid = [
        ("alias", inp, inp, 0, False),
        ("overlap", overlap[:8192], overlap[8:], 0, False),
        ("dtype", inp.float(), out.float(), 0, False),
        ("bf16", inp.bfloat16(), out.bfloat16(), 0, False),
        ("shape", inp, out.view(128, 64), 0, False),
        ("cpu", inp.cpu(), out.cpu(), 0, False),
        ("device", inp, out.to(f"cuda:{(rank + 1) % world}"), 0, False),
        ("empty", inp[:0], out[:0], 0, False),
        ("codec", inp, out, 99, False),
        ("cast", inp, out, 0, True),
        (
            "alignment",
            torch.empty(8193, device=device, dtype=inp.dtype)[1:],
            out,
            0,
            False,
        ),
        (
            "stride",
            torch.empty(16384, device=device, dtype=inp.dtype)[::2],
            out,
            0,
            False,
        ),
        (
            "capacity",
            torch.empty(163848, device=device, dtype=inp.dtype),
            torch.empty(163848, device=device, dtype=inp.dtype),
            0,
            False,
        ),
    ]
    messages = {
        "alias": "must not overlap",
        "overlap": "must not overlap",
        "dtype": "matching FP16/BF16 dtypes",
        "bf16": "gfx1030 requires FP16",
        "shape": "shapes must match",
        "cpu": "communicator device",
        "device": "communicator device",
        "empty": "positive and within capacity",
        "codec": "invalid codec",
        "cast": "gfx1030 requires FP16",
        "alignment": "aligned to 16",
        "stride": "contiguous strided tensors",
        "capacity": "positive and within capacity",
    }
    for case, source, destination, codec, cast in invalid:
        with pytest.raises(RuntimeError, match=messages[case]):
            comm._qr_ops.qr_all_reduce(comm._ptr, source, destination, codec, cast)
    # Validation failures must precede native collective entry, leaving all
    # ranks able to perform the next valid collective in the same order.
    result = comm.quick_all_reduce(inp)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(result, torch.full_like(inp, world), atol=0, rtol=0)


def _worker(rank, world, port, backend):
    # Keep this test independent of serving/model selection. Fail rather than
    # report RCCL fallback as successful native qualification.
    os.environ["VLLM_ROCM_GFX1030_QUICK_REDUCE"] = "1"
    os.environ["VLLM_ROCM_GFX1030_CUSTOM_AR"] = "1"
    os.environ["VLLM_ROCM_QUICK_REDUCE_QUANTIZATION"] = "FP"
    os.environ["VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16"] = "0"
    import torch.distributed as dist

    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from vllm.distributed.device_communicators.quick_all_reduce import QuickAllReduce
    from vllm.platforms import current_platform

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=90),
    )
    comm = None
    nccl = None
    try:
        ids = [
            current_platform.visible_device_id_to_physical_device_id(i)
            for i in range(world)
        ]
        assert current_platform.is_fully_connected(ids), "requires a full XGMI clique"
        assert all(
            torch.cuda.can_device_access_peer(rank, i)
            for i in range(world)
            if i != rank
        )
        nccl = dist.new_group(backend="nccl", timeout=timedelta(seconds=90))
        if backend == "quick":
            comm = QuickAllReduce(dist.group.WORLD, device)
            assert not comm.disabled and comm._gfx1030_experimental
            assert not comm.use_fp16_kernels
            assert not comm.should_quick_allreduce(
                torch.ones(8192, device=device, dtype=torch.bfloat16)
            )
            run = comm.quick_all_reduce
            eligible = comm.should_quick_allreduce
            dtypes = [torch.float16]
        else:
            comm = CustomAllreduce(dist.group.WORLD, device)
            assert not comm.disabled
            run = comm.custom_all_reduce
            eligible = comm.should_custom_ar
            dtypes = [torch.float16, torch.bfloat16]
        # Distinct, signed per-rank inputs, not identical ones. Exercise
        # irregular sizes, cancellation and the exact FP16 router boundary.
        for dtype in dtypes:
            for size in (8192, 32776, 163840):
                for pattern in ("random", "cancel", "rank_tag"):
                    contributions = []
                    for r in range(world):
                        gen = torch.Generator().manual_seed(701 + 17 * r + size)
                        if pattern == "random":
                            x = torch.randn(size, generator=gen)
                        elif pattern == "cancel":
                            x = torch.arange(size).remainder(17).float() / 16
                            x = x * (-1 if r % 2 else 1) + r / 32
                        else:
                            x = torch.full((size,), (r + 1) / 8)
                            x[r::world] *= -1
                        contributions.append(x.to(dtype))
                    reference = torch.stack(contributions).double().sum(0).to(dtype)
                    inp = contributions[rank].to(device)
                    assert eligible(inp), (
                        f"{backend} declined dtype={dtype} size={size}"
                    )
                    rccl = inp.clone()
                    dist.all_reduce(rccl, group=nccl)
                    for _ in range(3):
                        out = run(inp)
                        assert out is not None
                        torch.cuda.synchronize(device)
                        assert torch.isfinite(out).all()
                        tol = 0.032 if dtype == torch.bfloat16 else 0.005
                        torch.testing.assert_close(
                            out.cpu(), reference, atol=tol, rtol=tol
                        )
                        torch.testing.assert_close(
                            rccl.cpu(), reference, atol=tol, rtol=tol
                        )
                        torch.testing.assert_close(
                            out.cpu(), rccl.cpu(), atol=2 * tol, rtol=2 * tol
                        )
                        torch.testing.assert_close(
                            inp.cpu(), contributions[rank], atol=0, rtol=0
                        )
        if backend == "quick":
            _check_native_quickreduce_rejections(comm, device, rank, world)
        dist.barrier()
    finally:
        if comm is not None:
            comm.close()
        if nccl is not None:
            dist.destroy_process_group(nccl)
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["quick", "custom"])
def test_collectives_against_rccl_and_fp64(backend):
    if os.environ.get("R2O_TEST_COLLECTIVES") != "1":
        pytest.skip("requires explicit R2O_TEST_COLLECTIVES=1 after peer qualification")
    world = int(os.environ.get("R2O_TEST_TP", "2"))
    assert world in (2, 4, 8)
    assert torch.version.hip and torch.cuda.device_count() >= world
    assert all(
        torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] == "gfx1030"
        for i in range(world)
    )
    if backend == "quick":
        assert world in (2, 4), "gfx1030 QuickReduce is qualified for TP2/TP4 only"
        assert os.path.isfile(os.environ["VLLM_ROCM_GFX1030_QUICK_REDUCE_SO"])
    from vllm.utils.network_utils import get_open_port

    port = get_open_port()
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=_worker, args=(rank, world, port, backend))
        for rank in range(world)
    ]
    for proc in procs:
        proc.start()
    try:
        deadline = time.monotonic() + 180
        for proc in procs:
            proc.join(timeout=max(0, deadline - time.monotonic()))
        assert all(proc.exitcode == 0 for proc in procs), [
            (p.pid, p.exitcode) for p in procs
        ]
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
        for proc in procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)


def _missing_module_generation_worker(result_queue, world, missing_module):
    """A missing optional native library must leave serving usable."""
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory
    from vllm.envs import disable_envs_cache

    os.environ["VLLM_ROCM_GFX1030_CUSTOM_AR"] = "0"
    os.environ["VLLM_ROCM_GFX1030_QUICK_REDUCE_SO"] = missing_module
    os.environ["VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16"] = "0"
    os.environ["VLLM_BATCH_INVARIANT"] = "0"
    for name in ("ALU_DISABLE", "ALU_PLATFORM_COMPAT_ONLY", "ALU_DISABLE_QUICK_REDUCE"):
        os.environ.pop(name, None)
    prompts = ["The capital of France is", "Count the integers from one to five:"]
    generations = []
    try:
        for enabled in (False, True):
            os.environ["VLLM_ROCM_GFX1030_QUICK_REDUCE"] = "1" if enabled else "0"
            os.environ["VLLM_ROCM_QUICK_REDUCE_QUANTIZATION"] = (
                "FP" if enabled else "NONE"
            )
            disable_envs_cache()
            llm = None
            try:
                llm = LLM(
                    model=os.environ.get("R2O_TEST_MODEL_DIR", "Qwen/Qwen2.5-0.5B-Instruct"),
                    trust_remote_code=False,
                    tensor_parallel_size=world,
                    distributed_executor_backend="mp",
                    dtype="half",
                    attention_backend="TRITON_ATTN",
                    enforce_eager=True,
                    enable_prefix_caching=False,
                    max_model_len=128,
                    max_num_seqs=len(prompts),
                    gpu_memory_utilization=0.3,
                    seed=0,
                )
                outputs = llm.generate(
                    prompts,
                    SamplingParams(temperature=0, max_tokens=16),
                    use_tqdm=False,
                )
                generations.append(
                    [tuple(output.outputs[0].token_ids) for output in outputs]
                )
            finally:
                if llm is not None:
                    llm.llm_engine.engine_core.shutdown()
                    del llm
                cleanup_dist_env_and_memory()
        assert all(generations[0]), "baseline generation produced no tokens"
        assert generations[0] == generations[1], (
            "missing QuickReduce library changed RCCL generation"
        )
        result_queue.put(None)
    except BaseException:
        result_queue.put(traceback.format_exc())
        raise


def test_missing_quickreduce_module_preserves_llm_generation(tmp_path):
    if os.environ.get("R2O_TEST_COLLECTIVES") != "1":
        pytest.skip("requires explicit R2O_TEST_COLLECTIVES=1 after peer qualification")
    # This model's head geometry supports TP2; the native numerical matrix
    # above separately uses R2O_TEST_TP for the deployment's qualified group.
    world = 2
    assert torch.version.hip and torch.cuda.device_count() >= world
    assert all(
        torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] == "gfx1030"
        for i in range(world)
    )
    missing_module = str(tmp_path / "missing_r2o_quickreduce.so")
    assert not os.path.exists(missing_module)
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    proc = ctx.Process(
        target=_missing_module_generation_worker,
        args=(result_queue, world, missing_module),
    )
    proc.start()
    try:
        proc.join(timeout=600)
        assert not proc.is_alive(), "LLM QuickReduce fallback qualification timed out"
        try:
            error = result_queue.get(timeout=5)
        except queue.Empty:
            pytest.fail(f"LLM worker returned no result; exit code {proc.exitcode}")
        assert error is None, error
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
        result_queue.close()
