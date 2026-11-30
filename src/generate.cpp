#include "gpt2/gpt2_model.hpp"
#include "gpt2/tokenizer.hpp"

#include <charconv>
#include <filesystem>
#include <iostream>
#include <string_view>

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4) {
    std::cerr << "Usage: gpt2_generate ASSET_DIRECTORY PROMPT [MAX_NEW_TOKENS]\n";
    return 2;
  }

  int max_new = 20;
  if (argc == 4) {
    const std::string_view argument(argv[3]);
    const auto end = argument.data() + argument.size();
    const auto parsed = std::from_chars(argument.data(), end, max_new);
    if (parsed.ec != std::errc{} || parsed.ptr != end || max_new < 0) {
      std::cerr << "MAX_NEW_TOKENS must be a non-negative integer\n";
      return 2;
    }
  }

  try {
    const std::filesystem::path assets(argv[1]);
    const gpt2::BytePairTokenizer tokenizer((assets / "tokenizer.bin").string());
    const gpt2::Model model = gpt2::Model::load((assets / "weights.bin").string());
    if (tokenizer.vocabulary_size() != model.config().vocabulary ||
        tokenizer.end_token() != model.config().end_token) {
      throw std::invalid_argument("Tokenizer and checkpoint configuration differ");
    }

    auto prompt = tokenizer.encode(argv[2]);
    if (prompt.empty()) {
      prompt.push_back(tokenizer.end_token());
    }
    std::cout << argv[2] << tokenizer.decode(model.generate(prompt, max_new))
              << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Generation failed: " << error.what() << '\n';
    return 1;
  }
}
