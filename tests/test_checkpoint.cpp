#include "gpt2/gpt2_model.hpp"
#include "gpt2/tokenizer.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>

int main(int argc, char **argv) {
  if (argc != 2) {
    return 1;
  }
  const std::filesystem::path assets(argv[1]);
  const auto weights = assets / "weights.bin";
  const auto model = gpt2::Model::load(weights.string());
  const gpt2::BytePairTokenizer tokenizer((assets / "tokenizer.bin").string());
  if (tokenizer.encode("abcabc") != std::vector<int>{258, 258} ||
      tokenizer.encode("b<|endoftext|>a") != std::vector<int>{'b', 259, 'a'} ||
      tokenizer.decode(tokenizer.encode("a café\t👋")) != "a café\t👋") {
    return 1;
  }

  const auto logits = model.logits({'a', 'b'});
  if (logits.shape != std::vector<int>{2, 260} ||
      std::abs(logits.get(0, 'a') - 2.0f) > 1e-4f ||
      std::abs(logits.get(1, 'a') + 2.0f) > 1e-4f ||
      model.generate({'a'}, 2) != std::vector<int>{258, 258}) {
    return 1;
  }

  gpt2::GenerationOptions options;
  options.use_cache = false;
  if (model.generate({'a'}, 2, options) != model.generate({'a'}, 2)) {
    return 1;
  }

  options.temperature = 0.7;
  options.top_k = 1;
  options.seed = 42;
  if (model.generate({'a'}, 2, options) != std::vector<int>{258, 258}) {
    return 1;
  }
  options.use_cache = true;
  options.top_k = 0;
  options.top_p = 0.001;
  if (model.generate({'a'}, 2, options) != std::vector<int>{258, 258}) {
    return 1;
  }
  options.top_p = 0.9;
  if (model.generate({'a'}, 3, options) != model.generate({'a'}, 3, options)) {
    return 1;
  }
  options.temperature = 0.0;
  try {
    model.generate({'a'}, 1, options);
    return 1;
  } catch (const std::invalid_argument &) {
  }

  const auto truncated = assets / "truncated.bin";
  {
    std::ifstream original(weights, std::ios::binary);
    const auto size = std::filesystem::file_size(weights);
    std::vector<char> bytes(size - 1);
    original.read(bytes.data(), bytes.size());
    std::ofstream copy(truncated, std::ios::binary);
    copy.write(bytes.data(), bytes.size());
  }
  try {
    gpt2::Model::load(truncated.string());
  } catch (const std::runtime_error &) {
    return 0;
  }
  return 1;
}
