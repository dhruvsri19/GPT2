"""Build a two-channel synthetic GPT-2 checkpoint for offline integration tests."""

import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from convert_weights import original_byte_map, parameters


def main():
    snapshot = Path(sys.argv[1])
    snapshot.mkdir(parents=True, exist_ok=True)
    vocabulary = original_byte_map() | {
        "ab": 256, "bc": 257, "abc": 258, "<|endoftext|>": 259,
    }
    (snapshot / "vocab.json").write_text(json.dumps(vocabulary), encoding="utf-8")
    (snapshot / "merges.txt").write_text(
        "#version: 0.2\nb c\na b\na bc\n", encoding="utf-8")
    config = (len(vocabulary), 4, 2, 1, 1, vocabulary["<|endoftext|>"])
    keys = ("vocab_size", "n_positions", "n_embd", "n_head", "n_layer", "eos_token_id")
    (snapshot / "config.json").write_text(
        json.dumps(dict(zip(keys, config), model_type="gpt2")), encoding="utf-8")

    data = bytearray()
    metadata = {}
    for name, shape in parameters(config):
        count = 1
        for size in shape:
            count *= size
        values = [0.0] * count
        if name == "wte.weight":
            values[2 * ord("a"):2 * ord("a") + 2] = [1.0, -1.0]
            values[2 * ord("b"):2 * ord("b") + 2] = [-1.0, 1.0]
            values[516:518] = [2.0, -2.0]
        elif name == "ln_f.weight":
            values = [1.0, 1.0]
        start = len(data)
        data.extend(struct.pack(f"<{count}f", *values))
        metadata[f"transformer.{name}"] = {
            "dtype": "F32", "shape": shape, "data_offsets": [start, len(data)],
        }
    header = json.dumps(metadata).encode("utf-8")
    header += b" " * (-len(header) % 8)
    (snapshot / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + data)


if __name__ == "__main__":
    main()
