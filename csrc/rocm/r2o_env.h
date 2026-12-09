// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace vllm::rocm {
// Startup-only host helper; use the same ASCII Boolean tokens as r2o_env.py.
inline bool read_env_bool(const char* name, bool default_value = false) {
  const char* raw = std::getenv(name);
  if (raw == nullptr) return default_value;
  std::string value(raw);
  constexpr const char* whitespace = " \t\n\r\v\f";
  auto first = value.find_first_not_of(whitespace);
  if (first == std::string::npos) return false;
  value = value.substr(first, value.find_last_not_of(whitespace) - first + 1);
  for (char& c : value) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  if (value == "1" || value == "true" || value == "yes" || value == "on")
    return true;
  if (value == "0" || value == "false" || value == "no" || value == "off")
    return false;
  throw std::invalid_argument(std::string(name) +
                              ": expected 1/0, true/false, yes/no, or on/off");
}
}  // namespace vllm::rocm
