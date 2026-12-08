# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit opt-in numerical qualification on a previously qualified XGMI group."""

import multiprocessing as mp
import os
import time
from datetime import timedelta

import pytest
import torch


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
        backend="gloo", init_method=f"tcp://127.0.0.1:{port}",
        rank=rank, world_size=world, timeout=timedelta(seconds=90),
    )
    comm = None
    nccl = None
    try:
        ids = [current_platform.visible_device_id_to_physical_device_id(i)
               for i in range(world)]
        assert current_platform.is_fully_connected(ids), "requires a full XGMI clique"
        assert all(torch.cuda.can_device_access_peer(rank, i)
                   for i in range(world) if i != rank)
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
                    assert eligible(inp), f"{backend} declined dtype={dtype} size={size}"
                    rccl = inp.clone()
                    dist.all_reduce(rccl, group=nccl)
                    for _ in range(3):
                        out = run(inp)
                        assert out is not None
                        torch.cuda.synchronize(device)
                        assert torch.isfinite(out).all()
                        tol = 0.032 if dtype == torch.bfloat16 else 0.005
                        torch.testing.assert_close(out.cpu(), reference, atol=tol, rtol=tol)
                        torch.testing.assert_close(rccl.cpu(), reference, atol=tol, rtol=tol)
                        torch.testing.assert_close(out.cpu(), rccl.cpu(), atol=2*tol, rtol=2*tol)
                        torch.testing.assert_close(inp.cpu(), contributions[rank], atol=0, rtol=0)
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
    assert all(torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] == "gfx1030"
               for i in range(world))
    if backend == "quick":
        assert os.path.isfile(os.environ["VLLM_ROCM_GFX1030_QUICK_REDUCE_SO"])
    from vllm.utils.network_utils import get_open_port

    port = get_open_port()
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(rank, world, port, backend))
             for rank in range(world)]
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
