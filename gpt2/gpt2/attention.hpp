#pragma once

#include "tensor.hpp"

namespace gpt2 {

// Each row is one position. The cache is owned by a single generation call.
struct AttentionCache {
  std::vector<float> keys;
  std::vector<float> values;
};

// Input rows store all Q channels, then all K channels, then all V channels.
Tensor causal_attention(const Tensor &qkv, int heads,
                        AttentionCache *cache = nullptr);

struct Attention {
  Tensor qkv_weight;
  Tensor qkv_bias;
  Tensor output_weight;
  Tensor output_bias;

  explicit Attention(int width);
  Tensor forward(const Tensor &input, int heads,
                 AttentionCache *cache = nullptr) const;
};

} // namespace gpt2
