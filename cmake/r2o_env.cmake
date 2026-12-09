# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Match the R2O-owned Boolean convention in vllm/r2o_env.py.
function(r2o_read_env_bool name default output)
  if(NOT DEFINED ENV{${name}})
    set(${output} "${default}" PARENT_SCOPE)
    return()
  endif()
  string(STRIP "$ENV{${name}}" value)
  string(TOLOWER "${value}" value)
  if(value MATCHES "^(1|true|yes|on)$")
    set(${output} ON PARENT_SCOPE)
  elseif(value MATCHES "^(0|false|no|off)?$")
    set(${output} OFF PARENT_SCOPE)
  else()
    message(FATAL_ERROR "${name}: expected 1/0, true/false, yes/no, or on/off")
  endif()
endfunction()
