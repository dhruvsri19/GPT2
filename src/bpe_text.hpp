#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace gpt2::detail {

enum class TextKind : std::uint32_t { symbol, letter, number, whitespace };

struct UnicodeRange {
  std::uint32_t first;
  std::uint32_t last;
  TextKind kind;
};

// These views keep the original UTF-8 bytes, which BPE consumes directly.
std::vector<std::string_view>
split_text(std::string_view text, const std::vector<UnicodeRange> &ranges);

} // namespace gpt2::detail
