# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real LLM coverage for the architecture of the worker's selected ROCm GPU."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.version.hip, reason="requires a ROCm GPU")


def _worker_architecture(worker):
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.platforms.rocm import RocmPlatform
    from vllm.platforms.rocm_arch import get_gcn_arch

    properties = torch.cuda.get_device_properties(worker.device)
    backends = {
        layer.get_attn_backend().get_name()
        for layer in worker.model_runner.model.modules()
        if isinstance(layer, Attention)
    }
    return {
        "reported": properties.gcnArchName.split(":", 1)[0],
        "selected": get_gcn_arch(worker.device),
        "current": get_gcn_arch(),
        "capability": tuple(RocmPlatform.get_device_capability(worker.device.index)),
        "runtime_capability": (properties.major, properties.minor),
        "backends": sorted(backends),
        "hsa_override": os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
    }


def test_selected_architecture_preserves_llm_backend_and_generation(vllm_runner):
    from tests.models.utils import check_logprobs_close

    prompts = [
        "The capital of France is",
        "Write the next number in this sequence: 1, 2, 3,",
    ]
    outputs = []
    for backend in (None, "TRITON_ATTN"):
        options = {} if backend is None else {"attention_config": {"backend": backend}}
        with vllm_runner(
            os.environ.get("R2O_TEST_MODEL_DIR", "Qwen/Qwen2.5-0.5B-Instruct"),
            dtype="half",
            trust_remote_code=False,
            seed=0,
            enforce_eager=True,
            max_model_len=256,
            max_num_seqs=2,
            max_num_batched_tokens=256,
            enable_chunked_prefill=False,
            enable_prefix_caching=False,
            gpu_memory_utilization=0.3,
            **options,
        ) as model:
            reports = model.llm.collective_rpc(_worker_architecture)
            assert len(reports) == 1
            report = reports[0]
            assert report["selected"] == report["current"] == report["reported"]
            assert report["capability"] == report["runtime_capability"]
            assert report["hsa_override"] == os.environ.get("HSA_OVERRIDE_GFX_VERSION")
            assert report["backends"]
            if report["reported"] != "gfx1030":
                assert "ALU_ATTN" not in report["backends"]
            if backend is not None:
                assert report["backends"] == [backend]
            outputs.append(model.generate_greedy_logprobs(prompts, 8, 5))

    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="automatic selected-device backend",
        name_1="explicit stock Triton backend",
        always_check_logprobs=True,
    )
