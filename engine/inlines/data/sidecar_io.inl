#pragma once

#include "data/sidecar_io.h"

#include <algorithm>
#include <cstring>

namespace scribblez {

template <size_t N>
void copy_text(char (&dst)[N], const std::string& text) {
  std::memset(dst, 0, N);
  std::memcpy(dst, text.data(), std::min(text.size(), N));
}

template <size_t N>
std::string read_text(const char (&field)[N]) {
  return std::string(field, strnlen(field, N));
}

template <size_t N>
bool text_equals(const char (&field)[N], const std::string& text) {
  char expected[N];
  copy_text(expected, text);
  return std::memcmp(field, expected, N) == 0;
}

}  // namespace scribblez
