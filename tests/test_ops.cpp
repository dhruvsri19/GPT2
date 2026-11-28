#include "gpt2/ops.hpp"

int main() {
  Tensor tokens({2, 2});
  tokens.data = {1, 2, 3, 4};
  Tensor positions({3, 2});
  positions.data = {10, 20, 30, 40, 50, 60};

  // The repeated token has the same lookup row and a different position.
  const Tensor input = sequence_embeddings(tokens, positions, {1, 0, 1});
  if (input.shape != std::vector<int>{3, 2} ||
      input.data != std::vector<float>{13, 24, 31, 42, 53, 64}) {
    return 1;
  }
  if (add(tokens, tokens).data != std::vector<float>{2, 4, 6, 8}) {
    return 1;
  }
  try {
    sequence_embeddings(tokens, positions, {0, 0, 0, 0});
  } catch (const std::invalid_argument &) {
    try {
      sequence_embeddings(tokens, positions, {-1});
    } catch (const std::out_of_range &) {
      return 0;
    }
  }
  return 1;
}
