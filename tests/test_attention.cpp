#include "gpt2/attention.hpp"

#include <cmath>
#include <limits>

int main() {
  Tensor qkv({2, 6});
  qkv.data = {0, 0, 0, 0, 2, 20, 0, 0, 0, 0, 8, 80};
  const Tensor result = gpt2::causal_attention(qkv, 2);
  if (result.data != std::vector<float>{2, 20, 5, 50}) {
    return 1;
  }

  // Two channels per head make the scale sqrt(2). The second query
  // assigns probabilities proportional to exp(0) and exp(1).
  qkv.data = {0, 0, 0, 0, 0, 0, std::sqrt(2.0f), 0, 1, 0, 1, 0};
  const Tensor scaled = gpt2::causal_attention(qkv, 1);
  if (std::abs(scaled.get(1, 0) - 1.0f / (1.0f + std::exp(-1.0f))) >
      1e-6f) {
    return 1;
  }
  try {
    gpt2::Attention invalid(std::numeric_limits<int>::max());
  } catch (const std::invalid_argument &) {
    return 0;
  }
  return 1;
}
