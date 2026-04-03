#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from datasets import Dataset, DatasetDict, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download OPUS-100 en-zh and export TSV files for train.py."
    )
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--config", type=str, default="en-zh", help="OPUS-100 language pair config.")
    parser.add_argument("--train_file", type=str, default="train.tsv")
    parser.add_argument("--valid_file", type=str, default="valid.tsv")
    parser.add_argument("--test_file", type=str, default="test.tsv")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Keep first N cleaned train pairs for quick experiments.",
    )
    parser.add_argument(
        "--max_valid_samples",
        type=int,
        default=None,
        help="Keep first N cleaned valid pairs.",
    )
    parser.add_argument(
        "--max_test_samples",
        type=int,
        default=None,
        help="Keep first N cleaned test pairs.",
    )
    parser.add_argument(
        "--valid_ratio_if_missing",
        type=float,
        default=0.02,
        help="If no validation split exists, split from train with this ratio.",
    )
    parser.add_argument(
        "--max_chars",
        type=int,
        default=256,
        help="Drop pairs where either side exceeds this char length.",
    )
    parser.add_argument(
        "--min_chars",
        type=int,
        default=1,
        help="Drop pairs where either side is shorter than this char length.",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Deduplicate identical (src, tgt) pairs.",
    )
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def clean_pairs(
    rows: Iterable[dict],
    src_key: str,
    tgt_key: str,
    min_chars: int,
    max_chars: int,
    dedupe: bool,
    max_samples: int | None,
) -> list[tuple[str, str]]:
    cleaned: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for row in rows:
        tr = row.get("translation")
        if not isinstance(tr, dict):
            continue

        src = normalize_text(str(tr.get(src_key, "")))
        tgt = normalize_text(str(tr.get(tgt_key, "")))

        if not src or not tgt:
            continue
        if len(src) < min_chars or len(tgt) < min_chars:
            continue
        if len(src) > max_chars or len(tgt) > max_chars:
            continue

        pair = (src, tgt)
        if dedupe:
            if pair in seen:
                continue
            seen.add(pair)
        cleaned.append(pair)
        if max_samples is not None and len(cleaned) >= max_samples:
            break

    return cleaned


def write_tsv(path: Path, pairs: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for src, tgt in pairs:
            f.write(f"{src}\t{tgt}\n")


def split_train_valid_if_needed(
    dataset: DatasetDict,
    valid_ratio: float,
    seed: int,
) -> tuple[Dataset, Dataset]:
    if "validation" in dataset:
        return dataset["train"], dataset["validation"]
    if "valid" in dataset:
        return dataset["train"], dataset["valid"]

    if not 0 < valid_ratio < 1:
        raise ValueError("valid_ratio_if_missing must be in (0, 1).")

    train_ds = dataset["train"]
    split = train_ds.train_test_split(test_size=valid_ratio, seed=seed)
    return split["train"], split["test"]


def infer_lang_keys(config: str) -> tuple[str, str]:
    if "-" not in config:
        raise ValueError(f"Invalid config: {config}. Expected format like 'en-zh'.")
    src_key, tgt_key = config.split("-", 1)
    return src_key, tgt_key


def main() -> None:
    args = parse_args()

    print(f"Loading dataset: Helsinki-NLP/opus-100 ({args.config}) ...")
    dataset = load_dataset("Helsinki-NLP/opus-100", args.config)
    src_key, tgt_key = infer_lang_keys(args.config)

    train_ds, valid_ds = split_train_valid_if_needed(
        dataset=dataset,
        valid_ratio=args.valid_ratio_if_missing,
        seed=args.seed,
    )
    test_ds = dataset["test"] if "test" in dataset else None

    print("Cleaning train split ...")
    train_pairs = clean_pairs(
        rows=train_ds,
        src_key=src_key,
        tgt_key=tgt_key,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        dedupe=args.dedupe,
        max_samples=args.max_train_samples,
    )
    print("Cleaning valid split ...")
    valid_pairs = clean_pairs(
        rows=valid_ds,
        src_key=src_key,
        tgt_key=tgt_key,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        dedupe=args.dedupe,
        max_samples=args.max_valid_samples,
    )

    test_pairs: list[tuple[str, str]] = []
    if test_ds is not None:
        print("Cleaning test split ...")
        test_pairs = clean_pairs(
            rows=test_ds,
            src_key=src_key,
            tgt_key=tgt_key,
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            dedupe=args.dedupe,
            max_samples=args.max_test_samples,
        )

    out_dir = Path(args.output_dir)
    train_path = out_dir / args.train_file
    valid_path = out_dir / args.valid_file
    test_path = out_dir / args.test_file

    write_tsv(train_path, train_pairs)
    write_tsv(valid_path, valid_pairs)
    if test_pairs:
        write_tsv(test_path, test_pairs)

    print(f"Saved train: {train_path} ({len(train_pairs)} pairs)")
    print(f"Saved valid: {valid_path} ({len(valid_pairs)} pairs)")
    if test_pairs:
        print(f"Saved test:  {test_path} ({len(test_pairs)} pairs)")
    else:
        print("No test split found in dataset config, skipped test.tsv")


if __name__ == "__main__":
    main()
