# GPT-2 inference from scratch in C++

Run OpenAI's pretrained GPT-2 small checkpoint on the CPU with a C++17 engine.
The engine implements its own tensor operations, byte-pair tokenizer,
attention, transformer blocks, a key/value cache, and token sampling. The
native engine uses standard C++ and enables Apple Accelerate on macOS.
A Python converter prepares the model files, and optional Python bindings
expose the same engine for experiments.

[![Offline C++ tests](https://github.com/dhruvsri19/GPT2/actions/workflows/ci.yml/badge.svg)](https://github.com/dhruvsri19/GPT2/actions/workflows/ci.yml)

## Build and run

Use CMake 3.18+, a C++17 compiler, and Python 3.9+ for asset conversion and
the offline integration test.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Download the four files from the [public GPT-2 small checkpoint](https://huggingface.co/openai-community/gpt2/tree/main).
The original safetensors file is about 550 MB. The converted checkpoint uses
another 500 MB on disk.

```sh
mkdir -p weights/snapshot
for file in config.json vocab.json merges.txt model.safetensors; do
  curl --fail --location --retry 2 \
    "https://huggingface.co/openai-community/gpt2/resolve/main/$file" \
    --output "weights/snapshot/$file" || break
done

python3 scripts/convert_weights.py weights/snapshot weights
./build/gpt2_generate weights "Once upon a time" 10
```

The third argument is the maximum number of new tokens and defaults to 20.
Greedy decoding picks the highest logit for each step. Generation ends at the
requested limit, the end-of-text token, or the model's context limit. The
original tensor and toy tokenizer demo is available as `./build/main`.

### Sample generation and throughput

```sh
./build/gpt2_generate weights "The old lighthouse keeper opened the door and" 24 \
  --temperature 0.8 --top-k 40 --top-p 0.95 --seed 42 --timing
```

```text
The old lighthouse keeper opened the door and came out to see his wife, who was standing in the doorway, sitting by herself.

"What are you
24 new tokens in 0.19 s (123.63 tokens/s)
```

GPT-2 small on an Apple M4 MacBook Air, CMake Release build. Median of
three runs per configuration with the same prompt, seed, and 24 generated
tokens. Timing starts after checkpoint loading and tokenization, includes
prompt prefill and decoding, and ends before text is printed.

| Matrix operations | Generation path | Tokens/s |
| --- | --- | ---: |
| Apple Accelerate | Key/value cache | 123.63 |
| Apple Accelerate | Full prefix per step | 49.79 |
| Portable C++ | Key/value cache | 41.98 |

Use `--no-kv-cache` to reproduce the full-prefix run. Configure with
`-DGPT2_USE_ACCELERATE=OFF` to use the portable C++ kernels. The native CLI
prints timing to stderr when `--timing` is set.

Temperature defaults to `0` for greedy decoding. Positive temperatures
enable sampling. Top-k keeps the highest-scoring K tokens, then top-p keeps
the smallest ranked prefix that reaches the requested probability mass.
A top-k of `0` or a top-p of `1` disables that filter. A seed reproduces
sampling on the same build.

### Run from Python

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pybind11 numpy
cmake -S . -B build/python -DCMAKE_BUILD_TYPE=Release \
  -DGPT2_BUILD_PYTHON=ON -DPython_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/python --parallel
PYTHONPATH=build/python python python/example_generate.py weights "Once upon a time"
```

## Follow one prompt through the engine

GPT-2 small uses 50,257 token IDs, a 1,024-position context, 12 transformer
blocks, a hidden width of 768, and 12 attention heads of width 64. For a
sequence of `T` tokens, keep track of the row count. In the forward pass
each row continues to represent one position in the prompt.

| Step | Shape or operation | Where to read |
| --- | --- | --- |
| Tokenize | UTF-8 text → `T` token IDs | [Text splitting](src/bpe_text.cpp), [BPE](src/tokenizer.cpp) |
| Embed | Add the token row and its position row to get `[T, 768]` | [Tensor operations](gpt2/gpt2/ops.hpp) |
| Project Q, K, V | Apply one affine transform to get `[T, 2304]` | [Attention](src/attention.cpp) |
| Attend | Score earlier keys per head, then average their value vectors | [Attention](src/attention.cpp) |
| Transform | Normalize, apply each sublayer, and add its residual | [Transformer block](src/transformer_block.cpp) |
| Score vocabulary | Normalize again and dot each hidden row with the token embeddings | [Model](src/gpt2_model.cpp) |
| Generate | Select from the last row, then decode the new token using cached K and V | [Model](src/gpt2_model.cpp), [CLI](src/generate.cpp) |

### 1. Tensor arithmetic and embeddings

A tensor owns a flat array. For a matrix with `C` columns, element
`(r, c)` lives at offset `r * C + c`. The model uses one row per
token position, and matrix multiplication projects the features in that row.
The bias in `linear` is shared across every row.

The embedding step adds two learned vectors for every position. One comes
from the table indexed by token ID, and the other comes from the table
indexed by position. A repeated token therefore starts with a shared token
vector and a position-specific contribution. Work through the numbers in
[test_ops.cpp](tests/test_ops.cpp) by hand and compare the result.

### 2. Causal multi-head attention

A packed row has three consecutive regions for Q, K, and V. Each region
contains 12 contiguous 64-channel heads. The code reads a head by its
offset into each region, so it can keep the existing two-dimensional tensor
storage.

For query position `i`, visit key positions `0..i`. Their dot products
with the query measure how strongly those positions match the query. Scale
each dot product by `1 / sqrt(head_width)`, subtract the largest visible
score, and exponentiate. Divide by the sum to get probabilities. Take the
weighted sum of the corresponding V vectors, then combine all head outputs
with another affine projection. In [test_attention.cpp](tests/test_attention.cpp),
the first query has only one visible key, so its output equals the first V
row for every head.

### 3. Transformer blocks, logits, and decoding

In each block, attention reads a normalized copy of the input. The block
adds the attention result to the original input. The MLP reads a normalized
copy of that updated residual, expands from 768 to 3,072 features, applies
the GPT-2 GELU approximation, and projects back to 768. Its output is added
to the updated residual. [test_forward_pass.cpp](tests/test_forward_pass.cpp)
uses a two-channel example to expose this order.

After the last block, another LayerNorm produces the rows used for scoring.
GPT-2 ties its output weights to its token embedding table. The dot product
of a hidden row with embedding row `j` gives the logit for token `j`.
The last input position predicts the next token. Taking the argmax of its
logits gives the same choice as taking the argmax after softmax. Sampling
applies temperature and optional top-k and top-p filters before drawing
a token.

Generation runs the full prompt once to fill each layer’s key/value cache.
Each subsequent step projects just the new token at its absolute position
and appends its K and V vectors. Its query still scores the complete
visible prefix. The cache is private to one generation call.

### 4. Byte-level BPE

The tokenizer first splits text using GPT-2's Unicode letter, number,
contraction, symbol, and whitespace rules. A leading space can become part
of the next piece, so `"hello"` and `" hello"` can encode differently.
Each piece starts as a sequence of individual UTF-8 bytes. The tokenizer
repeatedly chooses the available adjacent pair with the best saved rank
and merges its non-overlapping occurrences within the piece.

The vocabulary stores the bytes behind each token. Decoding concatenates those
bytes. Python exposes `decode_bytes` for exact byte sequences and `decode`
for display as UTF-8. The converter builds the Unicode category ranges from
the Unicode database bundled with Python.

### 5. Checkpoint conversion

[convert_weights.py](scripts/convert_weights.py) reads the safetensors
header for tensor names, shapes, and offsets. It streams the float32 weights
into the order in which [checkpoint.cpp](src/checkpoint.cpp) loads them.
GPT-2's affine weights already use the `[input, output]` layout expected
by `linear`. The C++ loader checks the header and exact payload length
before allocating the model.

The converter writes two little-endian files. `weights.bin` starts with
`GPT2WGT1`, followed by six 32-bit configuration values and the float32
parameters. `tokenizer.bin` starts with `GPT2TOK1`, followed by
vocabulary entries, ranked merges, and Unicode category ranges. For a small
example of conversion and loading together, run
`ctest --test-dir build -R '^checkpoint$' --output-on-failure`.

### 6. Entry points

In [generate.cpp](src/generate.cpp), follow the prompt from `encode` to
`generate` to `decode`. [pybind_module.cpp](bindings/pybind_module.cpp)
calls those same C++ objects from Python. `Model.logits(ids)` returns one
row per input position. `Model.next_token(ids)` projects and scores only
the final row, which is sufficient for greedy generation.

### 7. Reference verification

GitHub Actions runs the offline CTest suite on every push and pull request
on Linux and macOS. It uses a small synthetic checkpoint to cover conversion,
attention, generation, and sampling.

The manual pretrained comparison checks exact token IDs and byte round trips
on 72 cases, including emoji sequences, whitespace, contractions, and
multiple writing systems. It compares every logit on nine prompts and
checks cached and uncached five-token continuations on four prompts against
Hugging Face GPT-2. The largest absolute logit difference on the Apple M4
Release run was 0.000362.

```sh
python -m pip install 'transformers>=4.50,<5' torch
PYTHONPATH=build/python python tests/reference_parity.py weights/snapshot weights
```

To explain the project from memory, draw the shapes from one prompt to its
next-token logits. Then work through three questions. Why does the first
position have attention probability 1 on itself? Where does position enter
the model? Which matrix is reused when scoring the vocabulary? The attention,
embedding, and output-projection examples above show where to check your
answers.

## Scope and references

The engine runs float32 CPU inference. The portable matrix product reuses
blocks of weights across multiple input rows. On macOS, Accelerate uses
matrix-matrix products for prefill and matrix-vector products for single-token
decoding. Attention still scans the visible prefix for each new query. At the
1,024-token context limit, GPT-2 small holds 72 MiB of float32 keys and values
across its 12 layers, plus any spare buffer capacity.

The model and text pipeline follow OpenAI's [GPT-2 reference implementation](https://github.com/openai/gpt-2/tree/master/src).
The parity script uses the [Hugging Face GPT-2 implementation](https://huggingface.co/docs/transformers/model_doc/gpt2)
and the public checkpoint listed above.
