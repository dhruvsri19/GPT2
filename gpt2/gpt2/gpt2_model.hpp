#pragma once

#include "transformer_block.hpp"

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

class Model {
public:
  explicit Model(Config config);
  static Model load(const std::string &path);

  const Config &config() const { return config_; }
  Tensor logits(const std::vector<int> &ids) const;
  int next_token(const std::vector<int> &ids) const;
  std::vector<int> generate(const std::vector<int> &prompt, int max_new) const;

private:
  Config config_;
  Tensor token_embeddings_;
  Tensor position_embeddings_;
  std::vector<TransformerBlock> blocks_;
  LayerNorm final_norm_;

  static Config validate(Config config);
  Tensor hidden(const std::vector<int> &ids) const;
  Tensor project(const Tensor &hidden, int first_row) const;
};

} // namespace gpt2
