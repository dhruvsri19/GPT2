#include "gpt2/transformer_block.hpp"
#include "gpt2/ops.hpp"

#include <algorithm>

namespace gpt2 {

LayerNorm::LayerNorm(int width) : scale({1, width}), bias({1, width}) {
  std::fill(scale.data.begin(), scale.data.end(), 1.0f);
}

Tensor LayerNorm::forward(const Tensor &input) const {
  return layernorm(input, scale, bias);
}

TransformerBlock::TransformerBlock(int width)
    : attention_norm(width), attention(width), mlp_norm(width),
      expand_weight({width, 4 * width}), expand_bias({1, 4 * width}),
      contract_weight({4 * width, width}), contract_bias({1, width}) {}

Tensor TransformerBlock::forward(const Tensor &input, int heads) const {
  const Tensor attended = attention.forward(attention_norm.forward(input), heads);
  const Tensor residual = add(input, attended);

  const Tensor expanded = linear(mlp_norm.forward(residual), expand_weight,
                                 expand_bias);
  const Tensor transformed = linear(gelu(expanded), contract_weight, contract_bias);
  return add(residual, transformed);
}

} // namespace gpt2
