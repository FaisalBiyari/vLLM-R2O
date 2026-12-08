# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Keep the ALU platform's collectives on R2O's shared compatibility policy."""

_ALU_COMMUNICATOR = "alu_attn.communicator.AluCommunicator"
_R2O_COMMUNICATOR = (
    "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator"
)


def r2o_device_communicator_cls(qualname: str, *, is_rocm: bool) -> str:
    """Resolve ALU's communicator without importing its independent router."""
    if is_rocm and qualname == _ALU_COMMUNICATOR:
        return _R2O_COMMUNICATOR
    return qualname
