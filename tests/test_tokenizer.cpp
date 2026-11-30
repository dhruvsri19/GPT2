#include "../src/bpe_text.hpp"

int main() {
  using namespace gpt2::detail;
  const std::vector<UnicodeRange> ranges{
      {'0', '9', TextKind::number}, {'A', 'Z', TextKind::letter},
      {'a', 'z', TextKind::letter}, {0xe9, 0xe9, TextKind::letter},
      {0x4e00, 0x9fff, TextKind::letter}};
  const auto pieces = split_text("it's  café中 42!\t\tgo  ", ranges);
  return pieces == std::vector<std::string_view>{
                       "it", "'s", " ", " café中", " 42", "!", "\t", "\t",
                       "go", "  "}
             ? 0
             : 1;
}
