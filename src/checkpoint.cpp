#include "gpt2/gpt2_model.hpp"
#include "binary_reader.hpp"

namespace gpt2 {

Model Model::load(const std::string &path) {
  detail::BinaryReader file(path);
  file.expect_magic("GPT2WGT1");
  const Config config = validate({file.integer(), file.integer(), file.integer(),
                                  file.integer(), file.integer(), file.integer()});

  // Check the complete layout before a malformed header can cause allocation.
  const std::uint64_t width = config.width;
  const auto base = (2ULL + config.vocabulary + config.context) * width;
  const auto block_size = 12 * width * width + 13 * width;
  const auto floats = file.remaining() / sizeof(float);
  file.require(file.remaining() % sizeof(float) == 0 && base <= floats &&
                   block_size <= (floats - base) / config.layers &&
                   base + block_size * config.layers == floats,
               "checkpoint length does not match the model dimensions");

  Model model(config);
  file.floats(model.token_embeddings_.data);
  file.floats(model.position_embeddings_.data);
  for (auto &block : model.blocks_) {
    file.floats(block.attention_norm.scale.data);
    file.floats(block.attention_norm.bias.data);
    file.floats(block.attention.qkv_weight.data);
    file.floats(block.attention.qkv_bias.data);
    file.floats(block.attention.output_weight.data);
    file.floats(block.attention.output_bias.data);
    file.floats(block.mlp_norm.scale.data);
    file.floats(block.mlp_norm.bias.data);
    file.floats(block.expand_weight.data);
    file.floats(block.expand_bias.data);
    file.floats(block.contract_weight.data);
    file.floats(block.contract_bias.data);
  }
  file.floats(model.final_norm_.scale.data);
  file.floats(model.final_norm_.bias.data);
  file.require(file.remaining() == 0, "unexpected checkpoint data");
  return model;
}

} // namespace gpt2
