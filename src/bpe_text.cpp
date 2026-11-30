#include "bpe_text.hpp"

#include <algorithm>
#include <array>

namespace gpt2::detail {
namespace {

struct Codepoint {
  std::uint32_t value;
  std::size_t end;
};

Codepoint read_codepoint(std::string_view text, std::size_t start) {
  const auto first = static_cast<unsigned char>(text[start]);
  if (first < 0x80) {
    return {first, start + 1};
  }
  const Codepoint invalid{0xfffd, start + 1};
  if (first < 0xc2 || first > 0xf4) {
    return invalid;
  }

  const unsigned length = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
  if (text.size() - start < length) {
    return invalid;
  }
  std::uint32_t value = first & (0x7f >> length);
  for (unsigned i = 1; i < length; ++i) {
    const auto next = static_cast<unsigned char>(text[start + i]);
    if ((next & 0xc0) != 0x80) {
      return invalid;
    }
    value = (value << 6) | (next & 0x3f);
  }

  if ((length == 3 && value < 0x800) || (length == 4 && value < 0x10000) ||
      (value >= 0xd800 && value <= 0xdfff) || value > 0x10ffff) {
    return invalid;
  }
  return {value, start + length};
}

TextKind classify(std::uint32_t value, const std::vector<UnicodeRange> &ranges) {
  // Unicode White_Space used by the original regex's \s.
  if ((value >= 9 && value <= 13) || value == 32 || value == 0x85 ||
      value == 0xa0 || value == 0x1680 ||
      (value >= 0x2000 && value <= 0x200a) || value == 0x2028 ||
      value == 0x2029 || value == 0x202f || value == 0x205f ||
      value == 0x3000) {
    return TextKind::whitespace;
  }

  const auto range = std::lower_bound(
      ranges.begin(), ranges.end(), value,
      [](const UnicodeRange &entry, std::uint32_t cp) { return entry.last < cp; });
  return range != ranges.end() && range->first <= value ? range->kind
                                                        : TextKind::symbol;
}

std::size_t contraction(std::string_view remaining) {
  constexpr std::array<std::string_view, 7> endings{
      "'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
  if (remaining.front() == '\'') {
    for (const auto ending : endings) {
      if (remaining.substr(0, ending.size()) == ending) {
        return ending.size();
      }
    }
  }
  return 0;
}

} // namespace

std::vector<std::string_view>
split_text(std::string_view text, const std::vector<UnicodeRange> &ranges) {
  std::vector<std::string_view> pieces;
  for (std::size_t start = 0; start < text.size();) {
    const auto suffix = contraction(text.substr(start));
    if (suffix != 0) {
      pieces.push_back(text.substr(start, suffix));
      start += suffix;
      continue;
    }

    std::size_t end = start;
    auto current = read_codepoint(text, end);
    auto kind = classify(current.value, ranges);
    if (current.value == ' ' && current.end < text.size()) {
      const auto next = read_codepoint(text, current.end);
      const auto next_kind = classify(next.value, ranges);
      if (next_kind != TextKind::whitespace) {
        current = next;
        kind = next_kind;
      }
    }

    std::size_t last_start = start;
    end = current.end;
    while (end < text.size()) {
      const auto next = read_codepoint(text, end);
      if (classify(next.value, ranges) != kind) {
        break;
      }
      last_start = end;
      end = next.end;
    }
    // Before a non-space, the whitespace lookahead leaves one character
    // available for the next rule, which can attach a literal ASCII space.
    if (kind == TextKind::whitespace && end < text.size() && last_start > start) {
      end = last_start;
    }
    pieces.push_back(text.substr(start, end - start));
    start = end;
  }
  return pieces;
}

} // namespace gpt2::detail
