#pragma once
#include "tensor.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#ifdef GPT2_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

inline Tensor matmul(const Tensor &a, const Tensor &b) {
  if (a.shape.size() != 2 || b.shape.size() != 2 ||
      a.shape[1] != b.shape[0]) {
    throw std::invalid_argument("matmul expects compatible matrices");
  }
  Tensor result({a.shape[0], b.shape[1]});
  const size_t inner = a.shape[1];
  if (result.data.empty() || inner == 0) {
    return result;
  }

#ifdef GPT2_USE_ACCELERATE
  if (a.shape[0] == 1) {
    cblas_sgemv(CblasRowMajor, CblasTrans, b.shape[0], b.shape[1], 1.0f,
                b.data.data(), b.shape[1], a.data.data(), 1, 0.0f,
                result.data.data(), 1);
  } else {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, a.shape[0],
                b.shape[1], a.shape[1], 1.0f, a.data.data(), a.shape[1],
                b.data.data(), b.shape[1], 0.0f, result.data.data(),
                b.shape[1]);
  }
#else
  // Reuse a slab of B across a small group of output rows.
  constexpr size_t row_tile = 8;
  constexpr size_t inner_tile = 32;
  const size_t rows = a.shape[0];
  const size_t columns = b.shape[1];
  for (size_t row = 0; row < rows; row += row_tile) {
    for (size_t depth = 0; depth < inner; depth += inner_tile) {
      for (size_t i = row; i < std::min(row + row_tile, rows); ++i) {
        for (size_t k = depth; k < std::min(depth + inner_tile, inner); ++k) {
          const float value = a.data[i * inner + k];
          const float *weights = b.data.data() + k * columns;
          float *output = result.data.data() + i * columns;
          for (size_t j = 0; j < columns; ++j) {
            output[j] += value * weights[j];
          }
        }
      }
    }
  }
#endif
  return result;
}

inline Tensor linear(const Tensor &input, const Tensor &weight,
                     const Tensor &bias) {
  if (weight.shape.size() != 2 ||
      bias.shape != std::vector<int>{1, weight.shape[1]}) {
    throw std::invalid_argument("Linear bias must match the output width");
  }
  Tensor result = matmul(input, weight);
  for (size_t i = 0; i < result.data.size(); ++i) {
    result.data[i] += bias.data[i % bias.data.size()];
  }
  return result;
}

inline Tensor softmax(const Tensor &a) {
  if (a.shape.size() != 2 || a.shape[1] == 0) {
    throw std::invalid_argument("softmax expects nonempty matrix rows");
  }
  Tensor res(a.shape);
  for (int i = 0; i < a.shape[0]; i++) {
    float max_ele = a.get(i, 0);
    for (int j = 1; j < a.shape[1]; j++) {
      if (a.get(i, j) > max_ele)
        max_ele = a.get(i, j);
    }
    float sum = 0.0f;
    for (int j = 0; j < a.shape[1]; j++) {
      sum += std::exp(a.get(i, j) - max_ele);
    }
    for (int j = 0; j < a.shape[1]; j++) {
      res.set(i, j, std::exp(a.get(i, j) - max_ele) / sum);
    }
  }
  return res;
}

inline Tensor layernorm(const Tensor &t, const Tensor &gamma,
                        const Tensor &beta) {
  if (t.shape.size() != 2 || t.shape[1] == 0 ||
      gamma.shape != std::vector<int>{1, t.shape[1]} ||
      beta.shape != gamma.shape) {
    throw std::invalid_argument("LayerNorm parameters must match the input width");
  }
  Tensor result = Tensor(t.shape);
  for (int i = 0; i < t.shape[0]; i++) {
    float mu = 0;
    float var = 0;
    float normalized = 0;
    float output = 0;
    float epsilon = 1e-5;
    for (int j = 0; j < t.shape[1]; j++) {
      mu += t.get(i, j);
    }
    mu /= t.shape[1];

    for (int j = 0; j < t.shape[1]; j++) {
      var += (t.get(i, j) - mu) * (t.get(i, j) - mu);
    }
    var /= t.shape[1];

    for (int j = 0; j < t.shape[1]; j++) {
      normalized = (t.get(i, j) - mu) / sqrt(var + epsilon);
      output = normalized * gamma.get(0, j) + beta.get(0, j);
      result.set(i, j, output);
    }
  }
  return result;
}

inline Tensor gelu(const Tensor &a) {
  Tensor result = Tensor(a.shape);
  constexpr float sqrt_two_over_pi = 0.7978845608028654f;
  for (size_t i = 0; i < a.data.size(); ++i) {
    const float x = a.data[i];
    result.data[i] = 0.5f * x * (1.0f + std::tanh(
        sqrt_two_over_pi * (x + 0.044715f * x * x * x)));
  }
  return result;
}

inline Tensor transpose(const Tensor &a) {
  if (a.shape.size() != 2) {
    throw std::invalid_argument("transpose expects a matrix");
  }
  Tensor result({a.shape[1], a.shape[0]});
  for (int i = 0; i < a.shape[0]; i++) {
    for (int j = 0; j < a.shape[1]; j++) {
      result.set(j, i, a.get(i, j));
    }
  }
  return result;
}

inline void reshape(Tensor &a, std::vector<int> new_shape) {
  if (Tensor::element_count(new_shape) != a.data.size()) {
    throw std::invalid_argument("Reshape must preserve the element count");
  }
  a.shape = std::move(new_shape);
}

inline void init_random(Tensor &a) {
  std::mt19937 gen(42);
  std::normal_distribution<float> dist(0.0f, 0.02f);
  for (size_t i = 0; i < a.data.size(); i++) {
    a.data[i] = dist(gen);
  }
}

inline Tensor embed_lookup(const Tensor &table, int token_id) {
  if (table.shape.size() != 2 || table.shape[1] == 0) {
    throw std::invalid_argument("Embedding lookup expects a matrix with rows");
  }
  Tensor result({1, table.shape[1]});
  for (int i = 0; i < result.shape[1]; i++) {
    result.set(0, i, table.get(token_id, i));
  }
  return result;
}

inline Tensor add(const Tensor &a, const Tensor &b) {
  if (a.shape != b.shape) {
    throw std::invalid_argument(
        "Shapes Mismatched, Must Match for elements addition");
  }
  Tensor result(a.shape);
  for (size_t i = 0; i < a.data.size(); i++) {
    result.data[i] = a.data[i] + b.data[i];
  }
  return result;
}

inline Tensor sequence_embeddings(const Tensor &tokens, const Tensor &positions,
                                  const std::vector<int> &ids, int offset = 0) {
  if (tokens.shape.size() != 2 || positions.shape.size() != 2 ||
      tokens.shape[1] != positions.shape[1] || tokens.shape[1] == 0) {
    throw std::invalid_argument("Embedding tables must have the same width");
  }
  if (offset < 0 || offset > positions.shape[0] ||
      ids.size() > static_cast<size_t>(positions.shape[0] - offset)) {
    throw std::invalid_argument("Input exceeds the position table");
  }

  Tensor result({static_cast<int>(ids.size()), tokens.shape[1]});
  for (int i = 0; i < result.shape[0]; ++i) {
    for (int j = 0; j < result.shape[1]; ++j) {
      result.set(i, j, tokens.get(ids[i], j) + positions.get(offset + i, j));
    }
  }
  return result;
}
