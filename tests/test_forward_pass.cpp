#include "gpt2/gpt2_model.hpp"

#include <cmath>

int main() {
  Tensor input({2, 2});
  input.data = {1, -1, -2, 2};
  gpt2::TransformerBlock block(2);
  if (block.forward(input, 1).data != input.data) {
    return 1;
  }

  // A bias in attention swaps the first row from positive to negative
  // in channel zero. The MLP must normalize and read the updated residual.
  block.attention.output_bias.data = {-2, 2};
  block.expand_weight.set(0, 0, 1.0f);
  block.contract_weight.set(0, 0, 1.0f);
  const Tensor output = block.forward(input, 1);
  if (std::abs(output.get(0, 0) - (-1.1588f)) > 1e-4f ||
      output.get(0, 1) != 1.0f) {
    return 1;
  }
  gpt2::Model model({3, 3, 2, 1, 2, 2});
  if (model.logits({1, 2}).shape != std::vector<int>{2, 3} ||
      model.generate({1, 2}, 5) != std::vector<int>{0}) {
    return 1;
  }
  gpt2::Model eos_model({3, 3, 2, 1, 1, 0});
  if (!eos_model.generate({1}, 5).empty()) {
    return 1;
  }
  return 0;
}
