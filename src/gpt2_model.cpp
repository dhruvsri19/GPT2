#include "gpt2/gpt2_model.hpp"
#include "gpt2/ops.hpp"

#include <algorithm>
#include <limits>

namespace gpt2 {
namespace {

Config validate(Config config) {
  if (config.vocabulary <= 0 || config.context <= 0 || config.width <= 0 ||
      config.width > std::numeric_limits<int>::max() / 4 ||
      config.heads <= 0 || config.width % config.heads != 0 ||
      config.layers <= 0 || config.end_token < 0 ||
      config.end_token >= config.vocabulary) {
    throw std::invalid_argument("Invalid GPT-2 model configuration");
  }
  return config;
}

} // namespace

Model::Model(Config config)
    : config_(validate(config)),
      token_embeddings_({config_.vocabulary, config_.width}),
      position_embeddings_({config_.context, config_.width}),
      final_norm_(config_.width) {
  blocks_.reserve(config_.layers);
  for (int i = 0; i < config_.layers; ++i) {
    blocks_.emplace_back(config_.width);
  }
}

Tensor Model::hidden(const std::vector<int> &ids) const {
  if (ids.empty()) {
    throw std::invalid_argument("GPT-2 requires at least one input token");
  }
  Tensor state = sequence_embeddings(token_embeddings_, position_embeddings_, ids);
  for (const auto &block : blocks_) {
    state = block.forward(state, config_.heads);
  }
  return final_norm_.forward(state);
}

Tensor Model::project(const Tensor &state, int first_row) const {
  Tensor scores({state.shape[0] - first_row, config_.vocabulary});
  const auto width = static_cast<std::size_t>(config_.width);
  for (int i = first_row; i < state.shape[0]; ++i) {
    const float *row = state.data.data() + static_cast<std::size_t>(i) * width;
    for (int id = 0; id < config_.vocabulary; ++id) {
      // Weight tying: each input embedding row is also one output weight.
      const float *embedding = token_embeddings_.data.data() + id * width;
      float score = 0.0f;
      for (std::size_t j = 0; j < width; ++j) {
        score += row[j] * embedding[j];
      }
      scores.set(i - first_row, id, score);
    }
  }
  return scores;
}

Tensor Model::logits(const std::vector<int> &ids) const {
  return project(hidden(ids), 0);
}

int Model::next_token(const std::vector<int> &ids) const {
  const Tensor state = hidden(ids);
  const Tensor scores = project(state, state.shape[0] - 1);
  return static_cast<int>(
      std::max_element(scores.data.begin(), scores.data.end()) -
      scores.data.begin());
}

std::vector<int> Model::generate(const std::vector<int> &prompt,
                                 int max_new) const {
  if (max_new < 0 || prompt.empty() ||
      prompt.size() > static_cast<std::size_t>(config_.context)) {
    throw std::invalid_argument("Invalid prompt length or generation count");
  }
  for (int id : prompt) {
    if (id < 0 || id >= config_.vocabulary) {
      throw std::out_of_range("Prompt token is outside the model vocabulary");
    }
  }
  std::vector<int> sequence = prompt;
  std::vector<int> generated;
  while (generated.size() < static_cast<std::size_t>(max_new) &&
         sequence.size() < static_cast<std::size_t>(config_.context)) {
    const int id = next_token(sequence);
    if (id == config_.end_token) {
      break;
    }
    generated.push_back(id);
    sequence.push_back(id);
  }
  return generated;
}

} // namespace gpt2
