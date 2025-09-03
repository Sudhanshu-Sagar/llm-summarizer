#!/usr/bin/env python3
"""
src/data_loader.py

Download a summarization dataset from Hugging Face 'datasets',
apply light cleaning, inspect, and write processed splits to data/processed/<dataset>/*.jsonl

Run example:
python src/data_loader.py --dataset cnn_dailymail --subset 2000
"""
import os
import json
import argparse
import re
from datasets import load_dataset

# ---- Cleaning utilities ----
def clean_text(text: str) -> str:
    """
    Minimal cleaning:
    - remove hyphenation at line breaks (e.g., "infor-\nmation" -> "information")
    - collapse multiple whitespace/newlines to a single space
    - strip leading/trailing whitespace
    """
    if not text:
        return ""
    # remove hyphenation at line breaks: "infor-\n mation" -> "information"
    text = re.sub(r"-\s*\n\s*", "", text)
    # replace newlines and excessive whitespace with a single space
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def write_jsonl(items, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

# ---- Main processing ----
def process_split(ds_split, text_key, summary_key, max_samples=None):
    processed = []
    total = len(ds_split)
    n = max_samples if max_samples and max_samples < total else total
    for i in range(n):
        row = ds_split[i]
        src = clean_text(row[text_key])
        tgt = clean_text(row[summary_key])
        # skip empty examples
        if not src or not tgt:
            continue
        processed.append({"id": f"{i}", "text": src, "summary": tgt})
    return processed

def main(args):
    print(f"Loading dataset {args.dataset} (this may download data)...")
    ds = load_dataset(args.dataset, args.config_name) if args.config_name else load_dataset(args.dataset)
    print("Loaded splits:", list(ds.keys()))
    # dataset keys vary: cnn_dailymail has 'article' and 'highlights'
    # We'll try to detect the most-likely fields
    # Provide overrides via CLI if needed
    text_key = args.text_key
    summary_key = args.summary_key
    if not text_key or not summary_key:
        # try common names
        sample = ds[list(ds.keys())[0]][0]
        keys = list(sample.keys())
        # heuristics
        if "article" in keys and "highlights" in keys:
            text_key, summary_key = "article", "highlights"
        elif "document" in keys and "summary" in keys:
            text_key, summary_key = "document", "summary"
        elif "text" in keys and "summary" in keys:
            text_key, summary_key = "text", "summary"
        else:
            # fallback to first two keys
            text_key, summary_key = keys[0], keys[1]
        print(f"Auto-detected fields -> text: '{text_key}', summary: '{summary_key}'")

    out_dir = os.path.join("data", "processed", args.dataset.replace("/", "_"))
    os.makedirs(out_dir, exist_ok=True)

    for split in ds:
        if args.split and split != args.split:
            continue
        print(f"Processing split '{split}' ...")
        max_samples = args.subset if split == "train" else args.dev_subset
        processed = process_split(ds[split], text_key, summary_key, max_samples)
        out_path = os.path.join(out_dir, f"{split}.jsonl")
        write_jsonl(processed, out_path)
        print(f"Saved {len(processed)} examples to {out_path}")

    # quick inspect: print first processed example from train if exists
    train_path = os.path.join(out_dir, "train.jsonl")
    if os.path.exists(train_path):
        with open(train_path, "r", encoding="utf-8") as f:
            first = json.loads(f.readline())
        print("Sample processed example (train):")
        print("TEXT (truncated):", first["text"][:300])
        print("SUMMARY:", first["summary"][:200])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="cnn_dailymail", help="Hugging Face dataset id")
    parser.add_argument("--config_name", type=str, default="3.0.0", help="dataset config (if needed)")
    parser.add_argument("--subset", type=int, default=2000, help="max train samples to process (for fast iteration)")
    parser.add_argument("--dev_subset", type=int, default=500, help="max validation/test samples to process")
    parser.add_argument("--split", type=str, default=None, help="process only one split e.g. 'train' or 'validation'")
    parser.add_argument("--text_key", type=str, default=None, help="override text field name")
    parser.add_argument("--summary_key", type=str, default=None, help="override summary field name")
    args = parser.parse_args()
    main(args)
