#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

class Tensor {
public:
  std::vector<float> data;
  std::vector<int> shape;

  explicit Tensor(std::vector<int> input_shape)
      : data(element_count(input_shape), 0.0f), shape(std::move(input_shape)) {}

  static std::size_t element_count(const std::vector<int> &dimensions) {
    std::size_t count = 1;
    for (int dimension : dimensions) {
      if (dimension < 0) {
        throw std::invalid_argument("Tensor dimensions cannot be negative");
      }
      if (dimension != 0 &&
          count > std::numeric_limits<std::size_t>::max() / dimension) {
        throw std::length_error("Tensor element count overflow");
      }
      count *= dimension;
    }
    return count;
  }

  float get(int row, int col) const { return data.at(offset(row, col)); }

  void set(int row, int col, float value) { data.at(offset(row, col)) = value; }

private:
  std::size_t offset(int row, int col) const {
    if (shape.size() != 2 || row < 0 || row >= shape[0] || col < 0 ||
        col >= shape[1]) {
      throw std::out_of_range("Tensor row or column out of range");
    }
    return static_cast<std::size_t>(row) * shape[1] + col;
  }
};
