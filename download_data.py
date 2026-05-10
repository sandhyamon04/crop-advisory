# -*- coding: utf-8 -*-
"""
download_data.py
================
Downloads Tamil transcripts from the AI4Bharat IndicVoices dataset
(Hugging Face) and saves them as text files under tamil_audio/.

Usage:
    python src/download_data.py --token <HF_TOKEN> --samples 50

Requirements:
    pip install datasets huggingface_hub
"""

import argparse
import os
from huggingface_hub import login
from datasets import load_dataset

OUTPUT_DIR   = "tamil_audio"
DEFAULT_N    = 50


def download(hf_token: str, n_samples: int = DEFAULT_N):
    print(f"🔑 Logging in to Hugging Face…")
    login(token=hf_token)

    print("📥 Loading AI4Bharat IndicVoices (Tamil, streaming)…")
    dataset = load_dataset(
        "ai4bharat/IndicVoices",
        "tamil",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saved = 0

    print(f"💾 Saving up to {n_samples} transcripts to {OUTPUT_DIR}/…")
    for sample in dataset:
        if saved >= n_samples:
            break
        try:
            transcript = sample["text"]
            out_path   = os.path.join(OUTPUT_DIR, f"sample_{saved}.txt")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(transcript)
            if saved % 10 == 0:
                print(f"  {saved}/{n_samples} | {transcript[:60]}")
            saved += 1
        except Exception:
            continue   # silently skip corrupt samples

    print(f"\n✅ Done. Saved {saved} Tamil transcripts to {OUTPUT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download AI4Bharat IndicVoices Tamil transcripts")
    parser.add_argument("--token",   required=True, help="Hugging Face API token")
    parser.add_argument("--samples", type=int, default=DEFAULT_N, help="Number of samples to save")
    args = parser.parse_args()
    download(args.token, args.samples)
