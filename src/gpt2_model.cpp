#include "gpt2/gpt2_model.hpp"
#include "gpt2/ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>

namespace gpt2 {
namespace {

int argmax(const std::vector<float> &scores) {
  return static_cast<int>(std::max_element(scores.begin(), scores.end()) -
                          scores.begin());
}

int select_token(const std::vector<float> &scores,
                 const GenerationOptions &options, std::mt19937_64 &rng) {
  if (options.temperature == 0.0) {
    return argmax(scores);
  }

  std::vector<int> candidates(scores.size());
  std::iota(candidates.begin(), candidates.end(), 0);
  const auto by_score = [&scores](int a, int b) {
    return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
  };
  if (options.top_k > 0) {
    const auto keep = std::min(candidates.size(),
                               static_cast<std::size_t>(options.top_k));
    std::partial_sort(candidates.begin(), candidates.begin() + keep,
                      candidates.end(), by_score);
    candidates.resize(keep);
  } else if (options.top_p < 1.0) {
    std::sort(candidates.begin(), candidates.end(), by_score);
  }

  const double maximum = scores[argmax(scores)];
  std::vector<double> weights;
  weights.reserve(candidates.size());
  double total = 0.0;
  for (int id : candidates) {
    const double weight = std::exp((scores[id] - maximum) / options.temperature);
    weights.push_back(weight);
    total += weight;
  }
  if (options.top_p < 1.0) {
    // Keep the smallest ranked prefix that reaches the requested mass.
    double cumulative = 0.0;
    std::size_t keep = 0;
    do {
      cumulative += weights[keep++];
    } while (keep < weights.size() && cumulative < options.top_p * total);
    weights.resize(keep);
  }
  std::discrete_distribution<std::size_t> sample(weights.begin(), weights.end());
  return candidates[sample(rng)];
}

} // namespace

Config Model::validate(Config config) {
  if (config.vocabulary <= 0 || config.context <= 0 || config.width <= 0 ||
      config.width > std::numeric_limits<int>::max() / 4 ||
      config.heads <= 0 || config.width % config.heads != 0 ||
      config.layers <= 0 || config.end_token < 0 ||
      config.end_token >= config.vocabulary) {
    throw std::invalid_argument("Invalid GPT-2 model configuration");
  }
  return config;
}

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

Tensor Model::hidden(const std::vector<int> &ids, int position,
                     std::vector<AttentionCache> *cache) const {
  if (ids.empty()) {
    throw std::invalid_argument("GPT-2 requires at least one input token");
  }
  Tensor state = sequence_embeddings(token_embeddings_, position_embeddings_,
                                     ids, position);
  for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
    state = blocks_[layer].forward(state, config_.heads,
                                   cache ? &(*cache)[layer] : nullptr);
  }
  return final_norm_.forward(state);
}

Tensor Model::project(const Tensor &state, int first_row) const {
  Tensor scores({state.shape[0] - first_row, config_.vocabulary});
#ifdef GPT2_USE_ACCELERATE
  const float *input = state.data.data() +
                       static_cast<std::size_t>(first_row) * config_.width;
  if (scores.shape[0] == 1) {
    cblas_sgemv(CblasRowMajor, CblasNoTrans, config_.vocabulary, config_.width,
                1.0f, token_embeddings_.data.data(), config_.width, input, 1,
                0.0f, scores.data.data(), 1);
  } else {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, scores.shape[0],
                config_.vocabulary, config_.width, 1.0f, input, config_.width,
                token_embeddings_.data.data(), config_.width, 0.0f,
                scores.data.data(), config_.vocabulary);
  }
#else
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
#endif
  return scores;
}

Tensor Model::logits(const std::vector<int> &ids) const {
  return project(hidden(ids), 0);
}

int Model::next_token(const std::vector<int> &ids) const {
  const Tensor state = hidden(ids);
  const Tensor scores = project(state, state.shape[0] - 1);
  return argmax(scores.data);
}

std::vector<int> Model::generate(const std::vector<int> &prompt, int max_new,
                                 const GenerationOptions &options) const {
  if (!std::isfinite(options.temperature) || options.temperature < 0.0 ||
      options.top_k < 0 || !std::isfinite(options.top_p) ||
      options.top_p <= 0.0 || options.top_p > 1.0) {
    throw std::invalid_argument("Invalid sampling controls");
  }
  if (options.temperature == 0.0 &&
      (options.top_k > 0 || options.top_p < 1.0)) {
    throw std::invalid_argument("Top-k and top-p require a positive temperature");
  }
  if (max_new < 0 || prompt.empty() ||
      prompt.size() > static_cast<std::size_t>(config_.context)) {
    throw std::invalid_argument("Invalid prompt length or generation count");
  }
  for (int id : prompt) {
    if (id < 0 || id >= config_.vocabulary) {
      throw std::out_of_range("Prompt token is outside the model vocabulary");
    }
  }
  std::vector<int> generated;
  const std::size_t limit = std::min<std::size_t>(
      max_new, config_.context - prompt.size());
  if (limit == 0) {
    return generated;
  }

  std::mt19937_64 rng;
  if (options.temperature > 0.0) {
    rng.seed(options.seed ? *options.seed : std::random_device{}());
  }
  std::vector<AttentionCache> cache(options.use_cache ? blocks_.size() : 0);
  std::vector<int> input = prompt;
  int position = 0;
  while (generated.size() < limit) {
    const Tensor state = hidden(input, position, options.use_cache ? &cache : nullptr);
    const Tensor scores = project(state, state.shape[0] - 1);
    const int id = select_token(scores.data, options, rng);
    if (id == config_.end_token) {
      break;
    }
    generated.push_back(id);
    if (options.use_cache) {
      position += static_cast<int>(input.size());
      input.assign(1, id);
    } else {
      input.push_back(id);
    }
  }
  return generated;
}

} // namespace gpt2
