#!/usr/bin/env python3
"""Compare the C++ engine with Hugging Face's GPT-2 on the same snapshot."""

import argparse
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
        "", "it's  café中 42!\t\tgo  ", "we'll I'M can't\r\n  ",
        "👋🏽 naïve café — Ⅷ and ²", "\u00a0 a\u202f\u202fhello",
        "hi<|endoftext|> there", "e\u0301 日本語 ٠١٢",
    )
    for text in tokenization_cases:
        ids = tokenizer.encode(text)
        expected_ids = reference_tokenizer.encode(text, add_special_tokens=False)
        assert ids == expected_ids, (text, ids, expected_ids)
        assert tokenizer.decode_bytes(ids) == text.encode("utf-8")

    for text in ("Hello", "Once upon a time", "The capital of France is"):
        ids = tokenizer.encode(text)
        with torch.inference_mode():
            expected = reference_model(torch.tensor([ids])).logits[0].numpy()
        actual = model.logits(ids)
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=3e-3)
        assert model.next_token(ids) == int(np.argmax(expected[-1]))
        print(f"{text!r}: max absolute logit error {np.max(np.abs(actual - expected)):.6f}")

    ids = tokenizer.encode("Once upon a time")
    with torch.inference_mode():
        expected = reference_model.generate(
            torch.tensor([ids]), max_new_tokens=5, do_sample=False,
            attention_mask=torch.ones((1, len(ids)), dtype=torch.long),
            pad_token_id=tokenizer.end_token,
        )[0, len(ids):].tolist()
    if tokenizer.end_token in expected:
        expected = expected[:expected.index(tokenizer.end_token)]
    assert model.generate(ids, 5) == expected
    print("Tokenizer IDs, byte round trips, logits, and greedy generation agree.")


if __name__ == "__main__":
    main()
