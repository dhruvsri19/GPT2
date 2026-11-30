#include "gpt2/tokenizer.hpp"
#include "binary_reader.hpp"
#include "bpe_text.hpp"

#include <array>
#include <cstdint>
#include <limits>

namespace gpt2 {
namespace {

constexpr std::string_view end_text = "<|endoftext|>";

std::uint64_t pair_key(int left, int right) {
  return (static_cast<std::uint64_t>(left) << 32) |
         static_cast<std::uint32_t>(right);
}

} // namespace

struct BytePairTokenizer::Data {
  struct Merge {
    int rank;
    int output;
  };

  std::vector<std::string> vocabulary;
  std::array<int, 256> byte_ids;
  std::unordered_map<std::uint64_t, Merge> merges;
  std::vector<detail::UnicodeRange> unicode;
  int end_id;

  explicit Data(const std::string &path) {
    detail::BinaryReader file(path);
    file.expect_magic("GPT2TOK1");
    const int vocabulary_count = file.integer();
    const int merge_count = file.integer();
    const int range_count = file.integer();
    end_id = file.integer();
    file.require(end_id < vocabulary_count &&
                     5ULL * vocabulary_count + 12ULL * merge_count +
                             12ULL * range_count <= file.remaining(),
                 "invalid tokenizer counts");

    byte_ids.fill(-1);
    vocabulary.reserve(vocabulary_count);
    for (int id = 0; id < vocabulary_count; ++id) {
      auto token = file.bytes(file.u32());
      file.require(!token.empty(), "empty token");
      if (token.size() == 1) {
        auto &byte_id = byte_ids[static_cast<unsigned char>(token.front())];
        file.require(byte_id == -1, "duplicate byte token");
        byte_id = id;
      }
      vocabulary.push_back(std::move(token));
    }
    file.require(vocabulary[end_id] == end_text &&
                     std::find(byte_ids.begin(), byte_ids.end(), -1) ==
                         byte_ids.end(),
                 "missing end token or single-byte token");

    for (int rank = 0; rank < merge_count; ++rank) {
      const int left = file.integer();
      const int right = file.integer();
      const int output = file.integer();
      file.require(left < vocabulary_count && right < vocabulary_count &&
                       output < vocabulary_count && left != end_id &&
                       right != end_id && output != end_id,
                   "merge refers to an invalid token");
      file.require(vocabulary[left] + vocabulary[right] == vocabulary[output] &&
                       merges.emplace(pair_key(left, right), Merge{rank, output})
                           .second,
                   "inconsistent or duplicate merge");
    }

    for (int i = 0; i < range_count; ++i) {
      const auto first = file.u32();
      const auto last = file.u32();
      const auto kind = static_cast<detail::TextKind>(file.u32());
      file.require(first <= last && last <= 0x10ffff &&
                       (unicode.empty() || first > unicode.back().last) &&
                       (kind == detail::TextKind::letter ||
                        kind == detail::TextKind::number),
                   "invalid Unicode range");
      unicode.push_back({first, last, kind});
    }
    file.require(file.remaining() == 0, "unexpected tokenizer data");
  }

  void encode_piece(std::string_view piece, std::vector<int> &result) const {
    std::vector<int> ids;
    ids.reserve(piece.size());
    for (unsigned char byte : piece) {
      ids.push_back(byte_ids[byte]);
    }

    while (ids.size() > 1) {
      int best_rank = std::numeric_limits<int>::max();
      std::size_t best_pair = 0;
      int output = 0;
      for (std::size_t i = 1; i < ids.size(); ++i) {
        const auto merge = merges.find(pair_key(ids[i - 1], ids[i]));
        if (merge != merges.end() && merge->second.rank < best_rank) {
          best_rank = merge->second.rank;
          best_pair = i - 1;
          output = merge->second.output;
        }
      }
      if (best_rank == std::numeric_limits<int>::max()) {
        break;
      }

      // Apply every non-overlapping instance of the best-ranked pair.
      const int left = ids[best_pair];
      const int right = ids[best_pair + 1];
      std::size_t write = 0;
      for (std::size_t read = 0; read < ids.size(); ++read) {
        if (ids[read] == left && read + 1 < ids.size() &&
            ids[read + 1] == right) {
          ids[write++] = output;
          ++read;
        } else {
          ids[write++] = ids[read];
        }
      }
      ids.resize(write);
    }
    result.insert(result.end(), ids.begin(), ids.end());
  }
};

BytePairTokenizer::BytePairTokenizer(const std::string &path)
    : data_(std::make_shared<Data>(path)) {}

std::vector<int> BytePairTokenizer::encode(std::string_view text) const {
  std::vector<int> ids;
  while (!text.empty()) {
    const auto special = text.find(end_text);
    for (const auto piece : detail::split_text(text.substr(0, special),
                                               data_->unicode)) {
      data_->encode_piece(piece, ids);
    }
    if (special == std::string_view::npos) {
      break;
    }
    ids.push_back(data_->end_id);
    text.remove_prefix(special + end_text.size());
  }
  return ids;
}

std::string BytePairTokenizer::decode(const std::vector<int> &ids) const {
  std::string text;
  for (int id : ids) {
    text += data_->vocabulary.at(id);
  }
  return text;
}

int BytePairTokenizer::vocabulary_size() const {
  return static_cast<int>(data_->vocabulary.size());
}

int BytePairTokenizer::end_token() const { return data_->end_id; }

} // namespace gpt2
