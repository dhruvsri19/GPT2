#!/usr/bin/env python3
"""Compare the C++ engine with Hugging Face's GPT-2 on the same snapshot."""

import argparse
from itertools import product
from pathlib import Path

import gpt2_cpp
import numpy as np
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()

    reference_tokenizer = AutoTokenizer.from_pretrained(
        args.snapshot, local_files_only=True, use_fast=False)
    reference_model = GPT2LMHeadModel.from_pretrained(
        args.snapshot, local_files_only=True, attn_implementation="eager").eval()
    tokenizer = gpt2_cpp.Tokenizer(str(args.assets / "tokenizer.bin"))
    model = gpt2_cpp.Model.load(str(args.assets / "weights.bin"))

    tokenization_cases = (
        "", " ", "    ", "\t\n", "\r\n", "\n\n\n",
        "hello", " hello", "  hello", "hello  ", "hello   world",
        "a\tb\n c", "Line one.\r\nLine two.\n\nLine four.",
        "it's  café中 42!\t\tgo  ", "we'll I'M can't\r\n  ",
        "I'm sure they've said we're okay, and she won't.",
        "I've I'VE we'd WE'D wouldn't WOULDN'T",
        "rock ’n’ roll", "it's'll", "'m 're 've 'll 'd 's 't",
        "👋🏽 naïve café — Ⅷ and ²", "👩🏽‍💻 family 👨‍👩‍👧‍👦",
        "🏳️‍🌈 🇮🇳 🇯🇵 1️⃣", "Hi🙂there",
        "你好，世界！", "日本語の文章。", "안녕하세요 세계",
        "नमस्ते दुनिया", "مرحبا بالعالم ١٢٣", "Привет, мир!",
        "e\u0301 et é", "ไทย ๑๒๓", "Ελληνικά １２３",
        "\u00a0 a\u202f\u202fhello", "a\u2003b\u0085c",
        "hi<|endoftext|> there", "<|endoftext|><|endoftext|>",
        "e\u0301 日本語 ٠١٢", "null\0byte", "  !!!  ???  ",
    )
    separators = ("", " ", "  ", "\t", "\n", "\r\n", "\u00a0", "\u2003")
    mixed_cases = tuple(
        separator.join(pieces)
        for separator, pieces in product(
            separators, (("let's", "go", "👋"), ("世界", "123", "?"),
                         ("a", "é", "हिन्दी"), ("😀", "😀", "x"))
        )
    )
    for text in tokenization_cases + mixed_cases:
        ids = tokenizer.encode(text)
        expected_ids = reference_tokenizer.encode(text, add_special_tokens=False)
        assert ids == expected_ids, (text, ids, expected_ids)
        assert tokenizer.decode_bytes(ids) == text.encode("utf-8")

    print(f"Tokenizer IDs and byte round trips match on {len(tokenization_cases + mixed_cases)} cases.")

    prompts = (
        "Hello", "Once upon a time", "The capital of France is",
        "We’re testing spaces.  Here’s another.\nAnd a newline.",
        "I'm sure we can't be late.",
        "Hello 👩🏽‍💻 from the café",
        "日本語の文章。 みなさん、こんにちは！",
        "مرحبا بالعالم ١٢٣",
        "First line.\n\nSecond line with  two spaces.",
    )
    for text in prompts:
        ids = tokenizer.encode(text)
        with torch.inference_mode():
            expected = reference_model(torch.tensor([ids])).logits[0].numpy()
        actual = model.logits(ids)
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=3e-3)
        assert model.next_token(ids) == int(np.argmax(expected[-1]))
        print(f"{text!r}: max absolute logit error {np.max(np.abs(actual - expected)):.6f}")

    no_cache = gpt2_cpp.GenerationOptions()
    no_cache.use_cache = False
    for text in (prompts[1], prompts[5], prompts[6], prompts[8]):
        ids = tokenizer.encode(text)
        with torch.inference_mode():
            expected = reference_model.generate(
                torch.tensor([ids]), max_new_tokens=5, do_sample=False,
                attention_mask=torch.ones((1, len(ids)), dtype=torch.long),
                pad_token_id=tokenizer.end_token,
            )[0, len(ids):].tolist()
        if tokenizer.end_token in expected:
            expected = expected[:expected.index(tokenizer.end_token)]
        assert model.generate(ids, 5) == expected, text
        assert model.generate(ids, 5, no_cache) == expected, text
    print("Logits and cached/uncached greedy continuations agree with the reference.")



if __name__ == "__main__":
    main()
