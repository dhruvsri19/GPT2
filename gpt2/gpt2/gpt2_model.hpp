#pragma once

#include "transformer_block.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace gpt2 {

struct Config {
  int vocabulary;
  int context;
  int width;
  int heads;
  int layers;
  int end_token;
};

struct GenerationOptions {
  // A temperature of zero selects greedy decoding.
  double temperature = 0.0;
  int top_k = 0;
  double top_p = 1.0;
  std::optional<std::uint64_t> seed;
  bool use_cache = true;
};

class Model {
public:
  explicit Model(Config config);
  static Model load(const std::string &path);

  const Config &config() const { return config_; }
  Tensor logits(const std::vector<int> &ids) const;
  int next_token(const std::vector<int> &ids) const;
  std::vector<int> generate(const std::vector<int> &prompt, int max_new,
                            const GenerationOptions &options = {}) const;

private:
  Config config_;
  Tensor token_embeddings_;
  Tensor position_embeddings_;
  std::vector<TransformerBlock> blocks_;
  LayerNorm final_norm_;

  static Config validate(Config config);
  Tensor hidden(const std::vector<int> &ids, int position = 0,
                std::vector<AttentionCache> *cache = nullptr) const;
  Tensor project(const Tensor &hidden, int first_row) const;
};

} // namespace gpt2
