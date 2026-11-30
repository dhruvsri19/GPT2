#include <cstddef>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#pragma once

class tokenizer {
private:
  std::unordered_map<std::string, int> token_to_int;
  std::unordered_map<int, std::string> int_to_token;

public:
  int get_id(std::string word) {
    auto it = token_to_int.find(word);
    if (it == token_to_int.end()) {
      throw std::runtime_error("Word Not Found");
    }
    return it->second;
  }

  int add_token(std::string word) {
    auto it = token_to_int.find(word);
    if (it != token_to_int.end()) {
      return it->second;
    }
    int new_id = token_to_int.size();
    token_to_int[word] = new_id;
    int_to_token[new_id] = word;
    return new_id;
  }

  std::vector<int> encode(std::string text) {
    std::stringstream ss(text);
    std::vector<int> ids;
    std::string word;
    while (ss >> word) {
      ids.push_back(add_token(word));
    }
    return ids;
  }

  std::string decode(std::vector<int> ids) {
    std::string result;
    for (int id : ids) {
      auto it = int_to_token.find(id);
      if (it == int_to_token.end()) {
        throw std::runtime_error("Token Not Found");
      }
      result += it->second + " ";
    }
    return result;
  }

  size_t vocab_size() { return token_to_int.size(); }
};

#include <memory>
#include <string_view>

namespace gpt2 {

class BytePairTokenizer {
public:
  explicit BytePairTokenizer(const std::string &path);

  std::vector<int> encode(std::string_view text) const;
  std::string decode(const std::vector<int> &ids) const;
  int vocabulary_size() const;
  int end_token() const;

private:
  struct Data;
  std::shared_ptr<const Data> data_;
};

} // namespace gpt2
