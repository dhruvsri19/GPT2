#pragma once

#include "attention.hpp"

namespace gpt2 {

struct LayerNorm {
  Tensor scale;
  Tensor bias;

  explicit LayerNorm(int width);
  Tensor forward(const Tensor &input) const;
};

struct TransformerBlock {
  LayerNorm attention_norm;
  Attention attention;
  LayerNorm mlp_norm;
  Tensor expand_weight;
  Tensor expand_bias;
  Tensor contract_weight;
  Tensor contract_bias;

  explicit TransformerBlock(int width);
  Tensor forward(const Tensor &input, int heads,
                 AttentionCache *cache = nullptr) const;
};

} // namespace gpt2
