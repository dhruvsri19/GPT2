#!/usr/bin/env python3
"""Generate text using the optional gpt2_cpp Python module."""

import argparse
from pathlib import Path

import gpt2_cpp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--max-new", type=int, default=20)
    args = parser.parse_args()

    tokenizer = gpt2_cpp.Tokenizer(str(args.assets / "tokenizer.bin"))
    model = gpt2_cpp.Model.load(str(args.assets / "weights.bin"))
    if (tokenizer.vocabulary_size != model.config.vocabulary or
            tokenizer.end_token != model.config.end_token):
        parser.error("Tokenizer and checkpoint configuration differ")

    prompt_ids = tokenizer.encode(args.prompt) or [tokenizer.end_token]
    print(args.prompt + tokenizer.decode(model.generate(prompt_ids, args.max_new)))


if __name__ == "__main__":
    main()
