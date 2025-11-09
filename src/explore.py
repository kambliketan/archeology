"""Simple dataset exploration helpers."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Optional

from datasets import load_dataset

from .data import normalize_label_value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize label counts for a dataset split")
    parser.add_argument("--dataset-name", default="ArtifactClfDurham/BritishMuseum-white")
    parser.add_argument("--split", default="train", help="Split to analyze")
    parser.add_argument("--label-column", default="Culture", help="Column to group by")
    parser.add_argument("--cache-dir", default=None, help="Datasets cache directory")
    parser.add_argument("--top-k", type=int, default=20, help="How many of the most common labels to print")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to write full counts as JSON")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit the number of samples to scan")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_dataset(args.dataset_name, cache_dir=args.cache_dir)
    if args.split not in dataset:
        raise ValueError(f"Split '{args.split}' not found. Available: {list(dataset.keys())}")

    split = dataset[args.split]
    full_total = len(split)
    counter = Counter()
    total = 0
    for idx, example in enumerate(split):
        counter[normalize_label_value(example.get(args.label_column))] += 1
        total += 1
        if args.max_samples is not None and total >= args.max_samples:
            break

    unique = len(counter)
    if args.max_samples is not None:
        print(f"Total samples scanned in split '{args.split}': {total} / {full_total}")
    else:
        print(f"Total samples in split '{args.split}': {total}")
    print(f"Unique labels for column '{args.label_column}': {unique}")

    top_k = args.top_k if args.top_k > 0 else unique
    print("Most common labels:")
    for label, count in counter.most_common(top_k):
        pct = (count / total) * 100 if total else 0.0
        print(f"  {label}: {count} ({pct:.2f}%)")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as fp:
            json.dump(counter, fp, indent=2)
        print(f"Full distribution written to {args.output_json}")


if __name__ == "__main__":
    main()
