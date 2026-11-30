#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gpt2::detail {

class BinaryReader {
public:
  explicit BinaryReader(const std::string &path)
      : input_(path, std::ios::binary | std::ios::ate), path_(path) {
    const auto size = input_.tellg();
    if (size < 0) {
      fail("cannot open binary file");
    }
    remaining_ = static_cast<std::uint64_t>(size);
    input_.seekg(0);
  }

  std::uint64_t remaining() const { return remaining_; }

  void require(bool valid, const char *message) const {
    if (!valid) {
      fail(message);
    }
  }

  void expect_magic(std::string_view expected) {
    require(bytes(expected.size()) == expected, "unrecognized binary format");
  }

  std::string bytes(std::uint32_t size) {
    require(size <= remaining_, "truncated binary file");
    std::string value(size, '\0');
    read(value.data(), size);
    return value;
  }

  std::uint32_t u32() {
    unsigned char bytes[4];
    read(reinterpret_cast<char *>(bytes), sizeof(bytes));
    std::uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i) {
      value |= static_cast<std::uint32_t>(bytes[i]) << (8 * i);
    }
    return value;
  }

  int integer() {
    const auto value = u32();
    require(value <= static_cast<std::uint32_t>(std::numeric_limits<int>::max()),
            "integer out of range");
    return static_cast<int>(value);
  }

  void floats(std::vector<float> &values) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "The checkpoint format uses IEEE 754 float32");
    auto *bytes = reinterpret_cast<char *>(values.data());
    read(bytes, values.size() * sizeof(float));
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char *>(&one) != 1) {
      for (auto &value : values) {
        auto *first = reinterpret_cast<char *>(&value);
        std::reverse(first, first + sizeof(float));
      }
    }
  }

private:
  std::ifstream input_;
  std::string path_;
  std::uint64_t remaining_ = 0;

  void read(char *data, std::uint64_t size) {
    require(size <= remaining_ &&
                size <= static_cast<std::uint64_t>(
                            std::numeric_limits<std::streamsize>::max()),
            "truncated or oversized binary payload");
    if (size != 0 &&
        !input_.read(data, static_cast<std::streamsize>(size))) {
      fail("could not read binary payload");
    }
    remaining_ -= size;
  }

  [[noreturn]] void fail(const char *message) const {
    throw std::runtime_error(path_ + ": " + message);
  }
};

} // namespace gpt2::detail
