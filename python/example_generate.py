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
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-kv-cache", action="store_true")
    args = parser.parse_args()

    tokenizer = gpt2_cpp.Tokenizer(str(args.assets / "tokenizer.bin"))
    model = gpt2_cpp.Model.load(str(args.assets / "weights.bin"))
    if (tokenizer.vocabulary_size != model.config.vocabulary or
            tokenizer.end_token != model.config.end_token):
        parser.error("Tokenizer and checkpoint configuration differ")

    prompt_ids = tokenizer.encode(args.prompt) or [tokenizer.end_token]
    options = gpt2_cpp.GenerationOptions()
    options.temperature = args.temperature
    options.top_k = args.top_k
    options.top_p = args.top_p
    options.seed = args.seed
    options.use_cache = not args.no_kv_cache
    print(args.prompt + tokenizer.decode(model.generate(prompt_ids, args.max_new, options)))


if __name__ == "__main__":
    main()
