#!/usr/bin/env python3
"""Convert a float32 GPT-2 safetensors snapshot and its byte-level BPE files."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unicodedata


def u32(file, *values):
    file.write(struct.pack(f"<{len(values)}I", *values))


def model_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    fields = ("vocab_size", "n_positions", "n_embd", "n_head", "n_layer",
              "eos_token_id")
    values = tuple(config[key] for key in fields)
    if any(type(value) is not int or not 0 <= value <= 0x7fffffff
           for value in values):
        raise ValueError("Invalid GPT-2 model dimensions")
    vocab, context, width, heads, layers, eos = values
    if (min(vocab, context, width, heads, layers) <= 0 or width % heads or
            width > 0x7fffffff // 4 or eos >= vocab):
        raise ValueError("Invalid GPT-2 model dimensions")
    if (config.get("model_type") != "gpt2" or
            config.get("activation_function", "gelu_new") != "gelu_new" or
            config.get("layer_norm_epsilon", 1e-5) != 1e-5 or
            config.get("n_inner") not in (None, 4 * width) or
            not config.get("scale_attn_weights", True) or
            not config.get("tie_word_embeddings", True) or
            config.get("scale_attn_by_inverse_layer_idx", False) or
            config.get("add_cross_attention", False)):
        raise ValueError("Expected the original GPT-2 architecture")
    return values


def parameters(config):
    """Yield Hugging Face parameter names and on-disk shapes in C++ load order."""
    vocab, context, width, _, layers, _ = config
    yield "wte.weight", (vocab, width)
    yield "wpe.weight", (context, width)
    block = (
        ("ln_1.weight", (width,)),
        ("ln_1.bias", (width,)),
        ("attn.c_attn.weight", (width, 3 * width)),
        ("attn.c_attn.bias", (3 * width,)),
        ("attn.c_proj.weight", (width, width)),
        ("attn.c_proj.bias", (width,)),
        ("ln_2.weight", (width,)),
        ("ln_2.bias", (width,)),
        ("mlp.c_fc.weight", (width, 4 * width)),
        ("mlp.c_fc.bias", (4 * width,)),
        ("mlp.c_proj.weight", (4 * width, width)),
        ("mlp.c_proj.bias", (width,)),
    )
    for layer in range(layers):
        for name, shape in block:
            yield f"h.{layer}.{name}", shape
    yield "ln_f.weight", (width,)
    yield "ln_f.bias", (width,)


def write_weights(source, output, config):
    file_size = source.stat().st_size
    with source.open("rb") as checkpoint:
        raw_size = checkpoint.read(8)
        if len(raw_size) != 8:
            raise ValueError("Missing safetensors header")
        header_size, = struct.unpack("<Q", raw_size)
        if not 0 < header_size <= min(100_000_000, file_size - 8):
            raise ValueError("Invalid safetensors header length")
        header = json.loads(checkpoint.read(header_size))
        data_start = checkpoint.tell()
        output.write(b"GPT2WGT1")
        u32(output, *config)
        for name, shape in parameters(config):
            tensor = header.get(f"transformer.{name}", header.get(name))
            if tensor is None or tensor["dtype"] != "F32" or tuple(tensor["shape"]) != shape:
                raise ValueError(f"Expected float32 {name} with shape {shape}")
            start, end = tensor["data_offsets"]
            if not 0 <= start <= end <= file_size - data_start or end - start != 4 * math.prod(shape):
                raise ValueError(f"Invalid safetensors offsets for {name}")
            checkpoint.seek(data_start + start)
            remaining = end - start
            while remaining:
                chunk = checkpoint.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError(f"Truncated safetensors payload for {name}")
                output.write(chunk)
                remaining -= len(chunk)


def original_byte_map():
    """Invert the original GPT-2 byte-to-printable-Unicode alphabet."""
    literal = (list(range(33, 127)) + list(range(161, 173)) +
               list(range(174, 256)))
    mapping = {chr(byte): byte for byte in literal}
    synthetic = 256
    for byte in range(256):
        if byte not in literal:
            mapping[chr(synthetic)] = byte
            synthetic += 1
    return mapping


def unicode_ranges():
    """Collapse contiguous Unicode L and N categories into inclusive ranges."""
    previous_kind = 0
    first = 0
    ranges = []
    for point in range(0x110001):
        kind = 0
        if point < 0x110000:
            kind = {"L": 1, "N": 2}.get(unicodedata.category(chr(point))[0], 0)
        if kind != previous_kind:
            if previous_kind:
                ranges.append((first, point - 1, previous_kind))
            first = point
            previous_kind = kind
    return ranges


def write_tokenizer(vocab_path, merges_path, output, config):
    raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocab_size, _, _, _, _, eos = config
    end_marker = "<|endoftext|>"
    if (len(raw_vocab) != vocab_size or raw_vocab.get(end_marker) != eos or
            set(raw_vocab.values()) != set(range(vocab_size))):
        raise ValueError("Tokenizer vocabulary does not match model config")

    byte_map = original_byte_map()
    vocab = [b""] * vocab_size
    for token, token_id in raw_vocab.items():
        vocab[token_id] = bytes(byte_map[char] for char in token)

    merges = []
    for line in merges_path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#version:"):
            left, right = line.split()
            merges.append((raw_vocab[left], raw_vocab[right], raw_vocab[left + right]))
    ranges = unicode_ranges()

    output.write(b"GPT2TOK1")
    u32(output, vocab_size, len(merges), len(ranges), eos)
    for token in vocab:
        u32(output, len(token))
        output.write(token)
    for row in merges + ranges:
        u32(output, *row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path,
                        help="directory with config.json, model.safetensors, vocab.json, and merges.txt")
    parser.add_argument("output", type=Path, help="directory for weights.bin and tokenizer.bin")
    args = parser.parse_args()

    try:
        config = model_config(args.snapshot / "config.json")
        args.output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output) as temporary:
            tmp = Path(temporary)
            with ExitStack() as stack:
                tokenizer = stack.enter_context((tmp / "tokenizer.bin").open("wb"))
                weights = stack.enter_context((tmp / "weights.bin").open("wb"))
                write_tokenizer(args.snapshot / "vocab.json",
                                args.snapshot / "merges.txt", tokenizer, config)
                write_weights(args.snapshot / "model.safetensors", weights, config)
            for name in ("weights.bin", "tokenizer.bin"):
                (tmp / name).replace(args.output / name)
        print(f"Converted GPT-2 assets to {args.output}")
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        sys.exit(f"Conversion failed: {error}")


if __name__ == "__main__":
    main()
