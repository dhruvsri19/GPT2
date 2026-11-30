#include "gpt2/attention.hpp"
#include "gpt2/ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace gpt2 {
namespace {

int packed_width(int width) {
  if (width <= 0 || width > std::numeric_limits<int>::max() / 3) {
    throw std::invalid_argument("Invalid attention width");
  }
  return 3 * width;
}

} // namespace

Tensor causal_attention(const Tensor &qkv, int heads) {
  if (qkv.shape.size() != 2 || qkv.shape[1] % 3 != 0 || heads <= 0) {
    throw std::invalid_argument("Invalid packed QKV or head count");
  }
  const int sequence = qkv.shape[0];
  const int packed_width = qkv.shape[1];
  const int width = packed_width / 3;
  if (width == 0 || width % heads != 0) {
    throw std::invalid_argument("Model width must divide into equal heads");
  }

  const int head_width = width / heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));
  Tensor output({sequence, width});
  std::vector<float> scores(sequence);

  for (int head = 0; head < heads; ++head) {
    const int channel = head * head_width;
    for (int query = 0; query < sequence; ++query) {
      const auto query_row = static_cast<std::size_t>(query) * packed_width;
      const float *q = qkv.data.data() + query_row + channel;
      float max_score = -std::numeric_limits<float>::infinity();

      // Omitting future keys implements the causal mask before softmax.
      for (int key = 0; key <= query; ++key) {
        const auto key_row = static_cast<std::size_t>(key) * packed_width;
        const float *k = qkv.data.data() + key_row + width + channel;
        float dot = 0.0f;
        for (int d = 0; d < head_width; ++d) {
          dot += q[d] * k[d];
        }
        scores[key] = dot * scale;
        max_score = std::max(max_score, scores[key]);
      }

      float total = 0.0f;
      for (int key = 0; key <= query; ++key) {
        scores[key] = std::exp(scores[key] - max_score);
        total += scores[key];
      }
      const auto output_row = static_cast<std::size_t>(query) * width;
      float *result = output.data.data() + output_row + channel;
      for (int key = 0; key <= query; ++key) {
        const auto key_row = static_cast<std::size_t>(key) * packed_width;
        const float *v = qkv.data.data() + key_row + 2 * width + channel;
        const float probability = scores[key] / total;
        for (int d = 0; d < head_width; ++d) {
          result[d] += probability * v[d];
        }
      }
    }
  }
  return output;
}

Attention::Attention(int width)
    : qkv_weight({width, packed_width(width)}), qkv_bias({1, qkv_weight.shape[1]}),
      output_weight({width, width}), output_bias({1, width}) {}

Tensor Attention::forward(const Tensor &input, int heads) const {
  const Tensor qkv = linear(input, qkv_weight, qkv_bias);
  const Tensor context = causal_attention(qkv, heads);
  return linear(context, output_weight, output_bias);
}

} // namespace gpt2
