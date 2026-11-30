#include "gpt2/gpt2_model.hpp"
#include "gpt2/tokenizer.hpp"

#include <charconv>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace {

constexpr const char *usage =
    "Usage: gpt2_generate ASSET_DIRECTORY PROMPT [MAX_NEW_TOKENS]\n"
    "       [--temperature T] [--top-k K] [--top-p P] [--seed N]\n"
    "       [--timing] [--no-kv-cache]\n";

template <typename Integer>
Integer parse_integer(std::string_view argument) {
  Integer value{};
  const auto end = argument.data() + argument.size();
  const auto parsed = std::from_chars(argument.data(), end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end) {
    throw std::invalid_argument("Expected an integer: " + std::string(argument));
  }
  return value;
}

double parse_decimal(const std::string &argument) {
  std::size_t end = 0;
  const double value = std::stod(argument, &end);
  if (end != argument.size()) {
    throw std::invalid_argument("Expected a number: " + argument);
  }
  return value;
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << usage;
    return 0;
  }
  if (argc < 3) {
    std::cerr << usage;
    return 2;
  }

  int max_new = 20;
  bool timing = false;
  gpt2::GenerationOptions options;
  try {
    int i = 3;
    if (i < argc && std::string_view(argv[i]).substr(0, 2) != "--") {
      max_new = parse_integer<int>(argv[i++]);
    }
    while (i < argc) {
      const std::string_view flag(argv[i++]);
      if (flag == "--timing") {
        timing = true;
        continue;
      }
      if (flag == "--no-kv-cache") {
        options.use_cache = false;
        continue;
      }
      if (i == argc) {
        throw std::invalid_argument("Missing value for " + std::string(flag));
      }
      const char *value = argv[i++];
      if (flag == "--temperature") {
        options.temperature = parse_decimal(value);
      } else if (flag == "--top-k") {
        options.top_k = parse_integer<int>(value);
      } else if (flag == "--top-p") {
        options.top_p = parse_decimal(value);
      } else if (flag == "--seed") {
        options.seed = parse_integer<std::uint64_t>(value);
      } else {
        throw std::invalid_argument("Unknown option: " + std::string(flag));
      }
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n' << usage;
    return 2;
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
    const auto start = std::chrono::steady_clock::now();
    const auto generated = model.generate(prompt, max_new, options);
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - start;
    std::cout << argv[2] << tokenizer.decode(generated) << '\n';
    if (timing) {
      const double rate = elapsed.count() > 0.0 ? generated.size() / elapsed.count() : 0.0;
      std::cerr << std::fixed << std::setprecision(2) << generated.size()
                << " new tokens in " << elapsed.count() << " s ("
                << rate << " tokens/s)\n";
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Generation failed: " << error.what() << '\n';
    return 1;
  }
}
