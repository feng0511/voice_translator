#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import random
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import sentencepiece as spm
except ImportError:  # pragma: no cover - handled at runtime when sentencepiece mode is selected
    spm = None  # type: ignore[assignment]

try:
    from .nmt import (
        Seq2SeqTransformer,
        TranslationExample,
        Vocabulary,
        build_parallel_sequences,
        collate_batch,
        set_seed,
        tokenize_chinese_chars,
        tokenize_english,
    )
except ImportError:
    from nmt import (  # type: ignore[no-redef]
        Seq2SeqTransformer,
        TranslationExample,
        Vocabulary,
        build_parallel_sequences,
        collate_batch,
        set_seed,
        tokenize_chinese_chars,
        tokenize_english,
    )


@dataclass
class EpochStats:
    loss: float
    perplexity: float
    token_acc: float
    skipped_batches: int = 0


@dataclass
class TokenizerBundle:
    mode: str
    src_vocab_size: int
    tgt_vocab_size: int
    src_pad_idx: int
    tgt_pad_idx: int
    src_bos_idx: int
    src_eos_idx: int
    tgt_bos_idx: int
    tgt_eos_idx: int
    src_vocab: Vocabulary | None = None
    tgt_vocab: Vocabulary | None = None
    src_sp: spm.SentencePieceProcessor | None = None
    tgt_sp: spm.SentencePieceProcessor | None = None


class IndexedParallelDataset(Dataset):
    def __init__(self, pairs: Sequence[tuple[list[int], list[int]]]) -> None:
        self.pairs = list(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.pairs[idx]


class NoamScheduler:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int,
        warmup_steps: int,
        factor: float = 1.0,
    ) -> None:
        if warmup_steps <= 0:
            raise ValueError("warmup_steps must be > 0")
        if factor <= 0:
            raise ValueError("factor must be > 0")

        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        self.step_num = 0

    def _compute_lr(self, step: int) -> float:
        step = max(step, 1)
        base = (self.d_model ** -0.5) * min(step ** -0.5, step * (self.warmup_steps ** -1.5))
        return self.factor * base

    def step(self) -> None:
        self.step_num += 1
        lr = self._compute_lr(self.step_num)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def state_dict(self) -> dict[str, int]:
        return {"step_num": self.step_num}

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.step_num = int(state_dict.get("step_num", 0))
        lr = 0.0 if self.step_num == 0 else self._compute_lr(self.step_num)
        for group in self.optimizer.param_groups:
            group["lr"] = lr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Transformer model for English-to-Chinese translation.")
    parser.add_argument("--train_path", type=str, required=True, help="Path to train TSV: <english>\t<chinese>")
    parser.add_argument("--valid_path", type=str, default=None, help="Optional validation TSV path.")
    parser.add_argument("--src_col", type=int, default=0, help="Source language column index (0-based).")
    parser.add_argument("--tgt_col", type=int, default=1, help="Target language column index (0-based).")
    parser.add_argument("--has_header", action="store_true", help="Whether TSV files include a header line.")
    parser.add_argument("--valid_ratio", type=float, default=0.1, help="Validation split ratio if valid_path is not set.")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Limit training examples for quick experiments.")

    parser.add_argument("--max_src_tokens", type=int, default=80, help="Max source sequence length including BOS/EOS.")
    parser.add_argument("--max_tgt_tokens", type=int, default=80, help="Max target sequence length including BOS/EOS.")
    parser.add_argument("--min_freq", type=int, default=2, help="Minimum token frequency to enter vocab.")
    parser.add_argument("--max_vocab_size", type=int, default=30000, help="Maximum vocabulary size (excluding specials).")
    parser.add_argument(
        "--tokenizer",
        choices=["char", "sentencepiece"],
        default="char",
        help="Tokenizer backend: char-level vocab or sentencepiece subword.",
    )
    parser.add_argument(
        "--sp_model_type",
        choices=["unigram", "bpe"],
        default="unigram",
        help="SentencePiece model type when --tokenizer sentencepiece.",
    )
    parser.add_argument("--sp_src_vocab_size", type=int, default=16000, help="SentencePiece source vocab size.")
    parser.add_argument("--sp_tgt_vocab_size", type=int, default=16000, help="SentencePiece target vocab size.")
    parser.add_argument("--sp_src_model_path", type=str, default=None, help="Path to source sentencepiece .model file.")
    parser.add_argument("--sp_tgt_model_path", type=str, default=None, help="Path to target sentencepiece .model file.")
    parser.add_argument("--sp_char_coverage_src", type=float, default=1.0, help="SentencePiece source character coverage.")
    parser.add_argument("--sp_char_coverage_tgt", type=float, default=0.9995, help="SentencePiece target character coverage.")
    parser.add_argument("--sp_input_sentence_size", type=int, default=0, help="SentencePiece sampled sentence size, 0 for all.")
    parser.add_argument("--sp_retrain", action="store_true", help="Retrain sentencepiece models even if files exist.")
    parser.add_argument("--tokenizer_dir", type=str, default="tokenizers", help="Directory for sentencepiece model files.")

    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num_encoder_layers", type=int, default=6)
    parser.add_argument("--num_decoder_layers", type=int, default=6)
    parser.add_argument("--dim_feedforward", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1.0, help="Learning rate (when scheduler=none) or Noam scale factor.")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--scheduler", choices=["noam", "none"], default="noam")
    parser.add_argument("--warmup_steps", type=int, default=4000)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--clip_grad_norm", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--amp", action="store_true", help="Use mixed precision on CUDA.")
    parser.add_argument("--amp_dtype", choices=["auto", "fp16", "bf16"], default="auto", help="Autocast dtype when --amp is enabled.")
    parser.add_argument("--adam_eps", type=float, default=1e-8, help="Adam epsilon for numerical stability.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--resume_from", type=str, default=None, help="Path to checkpoint to resume training from.")
    parser.add_argument(
        "--resume_weights_only",
        action="store_true",
        help="Resume only model weights and reset optimizer/scheduler state.",
    )

    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_tsv(path: str, src_col: int, tgt_col: int, has_header: bool = False) -> list[TranslationExample]:
    examples: list[TranslationExample] = []

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == 0 and has_header:
                continue

            line = line.rstrip("\n")
            if not line:
                continue

            cols = line.split("\t")
            max_col = max(src_col, tgt_col)
            if len(cols) <= max_col:
                continue

            src = cols[src_col].strip()
            tgt = cols[tgt_col].strip()
            if not src or not tgt:
                continue

            examples.append(TranslationExample(src=src, tgt=tgt))

    return examples


def split_train_valid(examples: Sequence[TranslationExample], valid_ratio: float, seed: int) -> tuple[list[TranslationExample], list[TranslationExample]]:
    if not 0.0 < valid_ratio < 1.0:
        raise ValueError("valid_ratio must be between 0 and 1.")

    items = list(examples)
    random.Random(seed).shuffle(items)

    valid_size = max(1, int(len(items) * valid_ratio))
    train_size = len(items) - valid_size
    if train_size <= 0:
        raise ValueError("Not enough examples after split. Provide more data or lower valid_ratio.")

    train_examples = items[:train_size]
    valid_examples = items[train_size:]
    return train_examples, valid_examples


def build_indexed_from_ids(token_ids: Sequence[int], bos_idx: int, eos_idx: int, max_tokens: int) -> list[int]:
    truncated = list(token_ids)[: max_tokens - 2]
    return [bos_idx, *truncated, eos_idx]


def ensure_sp_model_path(path_str: str | None, fallback: Path) -> Path:
    path = Path(path_str) if path_str else fallback
    if path.suffix != ".model":
        path = path.with_suffix(".model")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def train_sentencepiece_model(
    texts: Sequence[str],
    model_path: Path,
    vocab_size: int,
    model_type: str,
    char_coverage: float,
    input_sentence_size: int,
    retrain: bool,
) -> None:
    if spm is None:
        raise ImportError("sentencepiece is required for --tokenizer sentencepiece. Run: pip install sentencepiece")
    if model_path.exists() and not retrain:
        return

    corpus_path = model_path.with_suffix(".corpus.txt")
    with corpus_path.open("w", encoding="utf-8") as f:
        for line in texts:
            line = line.strip()
            if line:
                f.write(f"{line}\n")

    model_prefix = str(model_path.with_suffix(""))
    trainer_args = {
        "input": str(corpus_path),
        "model_prefix": model_prefix,
        "model_type": model_type,
        "vocab_size": vocab_size,
        "character_coverage": char_coverage,
        "unk_id": 0,
        "bos_id": 1,
        "eos_id": 2,
        "pad_id": 3,
        "hard_vocab_limit": False,
    }
    if input_sentence_size > 0:
        trainer_args["input_sentence_size"] = input_sentence_size
        trainer_args["shuffle_input_sentence"] = True
    spm.SentencePieceTrainer.train(**trainer_args)


def load_sp_processor(model_path: Path) -> spm.SentencePieceProcessor:
    if spm is None:
        raise ImportError("sentencepiece is required for --tokenizer sentencepiece. Run: pip install sentencepiece")
    processor = spm.SentencePieceProcessor()
    ok = processor.load(str(model_path))
    if not ok:
        raise RuntimeError(f"Failed to load sentencepiece model: {model_path}")
    if processor.pad_id() < 0 or processor.bos_id() < 0 or processor.eos_id() < 0:
        raise ValueError(f"SentencePiece model missing special ids (pad/bos/eos): {model_path}")
    return processor


def build_tokenizers(
    args: argparse.Namespace,
    train_examples: Sequence[TranslationExample],
    save_dir: Path,
) -> TokenizerBundle:
    if args.tokenizer == "char":
        src_vocab = Vocabulary.build(
            (tokenize_english(item.src) for item in train_examples),
            min_freq=args.min_freq,
            max_size=args.max_vocab_size,
        )
        tgt_vocab = Vocabulary.build(
            (tokenize_chinese_chars(item.tgt) for item in train_examples),
            min_freq=args.min_freq,
            max_size=args.max_vocab_size,
        )
        return TokenizerBundle(
            mode="char",
            src_vocab_size=len(src_vocab.itos),
            tgt_vocab_size=len(tgt_vocab.itos),
            src_pad_idx=src_vocab.pad_idx,
            tgt_pad_idx=tgt_vocab.pad_idx,
            src_bos_idx=src_vocab.bos_idx,
            src_eos_idx=src_vocab.eos_idx,
            tgt_bos_idx=tgt_vocab.bos_idx,
            tgt_eos_idx=tgt_vocab.eos_idx,
            src_vocab=src_vocab,
            tgt_vocab=tgt_vocab,
        )

    tokenizer_dir = Path(args.tokenizer_dir)
    if not tokenizer_dir.is_absolute():
        tokenizer_dir = save_dir / tokenizer_dir
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    src_model_path = ensure_sp_model_path(
        args.sp_src_model_path,
        tokenizer_dir / f"src_{args.sp_model_type}_{args.sp_src_vocab_size}.model",
    )
    tgt_model_path = ensure_sp_model_path(
        args.sp_tgt_model_path,
        tokenizer_dir / f"tgt_{args.sp_model_type}_{args.sp_tgt_vocab_size}.model",
    )

    train_sentencepiece_model(
        texts=[item.src for item in train_examples],
        model_path=src_model_path,
        vocab_size=args.sp_src_vocab_size,
        model_type=args.sp_model_type,
        char_coverage=args.sp_char_coverage_src,
        input_sentence_size=args.sp_input_sentence_size,
        retrain=args.sp_retrain,
    )
    train_sentencepiece_model(
        texts=[item.tgt for item in train_examples],
        model_path=tgt_model_path,
        vocab_size=args.sp_tgt_vocab_size,
        model_type=args.sp_model_type,
        char_coverage=args.sp_char_coverage_tgt,
        input_sentence_size=args.sp_input_sentence_size,
        retrain=args.sp_retrain,
    )

    src_sp = load_sp_processor(src_model_path)
    tgt_sp = load_sp_processor(tgt_model_path)

    return TokenizerBundle(
        mode="sentencepiece",
        src_vocab_size=src_sp.get_piece_size(),
        tgt_vocab_size=tgt_sp.get_piece_size(),
        src_pad_idx=int(src_sp.pad_id()),
        tgt_pad_idx=int(tgt_sp.pad_id()),
        src_bos_idx=int(src_sp.bos_id()),
        src_eos_idx=int(src_sp.eos_id()),
        tgt_bos_idx=int(tgt_sp.bos_id()),
        tgt_eos_idx=int(tgt_sp.eos_id()),
        src_sp=src_sp,
        tgt_sp=tgt_sp,
    )


def build_pairs(
    examples: Sequence[TranslationExample],
    tokenizer_bundle: TokenizerBundle,
    max_src_tokens: int,
    max_tgt_tokens: int,
) -> list[tuple[list[int], list[int]]]:
    if tokenizer_bundle.mode == "char":
        if tokenizer_bundle.src_vocab is None or tokenizer_bundle.tgt_vocab is None:
            raise RuntimeError("Char tokenizer mode requires vocabularies.")
        return build_parallel_sequences(
            examples,
            src_tokenizer=tokenize_english,
            tgt_tokenizer=tokenize_chinese_chars,
            src_vocab=tokenizer_bundle.src_vocab,
            tgt_vocab=tokenizer_bundle.tgt_vocab,
            max_src_tokens=max_src_tokens,
            max_tgt_tokens=max_tgt_tokens,
        )

    if tokenizer_bundle.src_sp is None or tokenizer_bundle.tgt_sp is None:
        raise RuntimeError("SentencePiece mode requires loaded processors.")

    pairs: list[tuple[list[int], list[int]]] = []
    for item in examples:
        src_ids = tokenizer_bundle.src_sp.encode(item.src, out_type=int)
        tgt_ids = tokenizer_bundle.tgt_sp.encode(item.tgt, out_type=int)

        src_indexed = build_indexed_from_ids(
            src_ids,
            bos_idx=tokenizer_bundle.src_bos_idx,
            eos_idx=tokenizer_bundle.src_eos_idx,
            max_tokens=max_src_tokens,
        )
        tgt_indexed = build_indexed_from_ids(
            tgt_ids,
            bos_idx=tokenizer_bundle.tgt_bos_idx,
            eos_idx=tokenizer_bundle.tgt_eos_idx,
            max_tokens=max_tgt_tokens,
        )
        pairs.append((src_indexed, tgt_indexed))
    return pairs


def build_tokenizer_state(tokenizer_bundle: TokenizerBundle) -> dict:
    if tokenizer_bundle.mode == "char":
        return {"type": "char"}

    if tokenizer_bundle.src_sp is None or tokenizer_bundle.tgt_sp is None:
        raise RuntimeError("SentencePiece mode requires loaded processors.")

    return {
        "type": "sentencepiece",
        "src_model_proto": tokenizer_bundle.src_sp.serialized_model_proto(),
        "tgt_model_proto": tokenizer_bundle.tgt_sp.serialized_model_proto(),
    }


def run_epoch(
    model: Seq2SeqTransformer,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: NoamScheduler | None,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
    grad_clip_norm: float,
    tgt_pad_idx: int,
    log_every: int,
    desc: str,
) -> EpochStats:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    skipped_batches = 0

    use_scaler = bool(use_amp and amp_dtype == torch.float16 and is_train)
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    iterator = tqdm(dataloader, desc=desc, leave=False)
    for step, batch in enumerate(iterator, start=1):
        src, tgt_input, tgt_output, src_key_padding_mask, tgt_key_padding_mask = batch

        src = src.to(device, non_blocking=True)
        tgt_input = tgt_input.to(device, non_blocking=True)
        tgt_output = tgt_output.to(device, non_blocking=True)
        src_key_padding_mask = src_key_padding_mask.to(device, non_blocking=True)
        tgt_key_padding_mask = tgt_key_padding_mask.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(
                src=src,
                tgt=tgt_input,
                src_key_padding_mask=src_key_padding_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
            )
            vocab_size = logits.size(-1)
            loss = criterion(logits.reshape(-1, vocab_size), tgt_output.reshape(-1))

        non_pad_mask = tgt_output.ne(tgt_pad_idx)
        token_count = int(non_pad_mask.sum().item())
        if token_count == 0:
            skipped_batches += 1
            continue

        if not bool(torch.isfinite(loss).item()):
            skipped_batches += 1
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            continue

        if is_train:
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = None
                if grad_clip_norm > 0:
                    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    if not bool(torch.isfinite(grad_norm).item()):
                        skipped_batches += 1
                        optimizer.zero_grad(set_to_none=True)
                        # Advance GradScaler state to avoid stale unscale/step stage.
                        scaler.update()
                        continue
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = None
                if grad_clip_norm > 0:
                    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    if not bool(torch.isfinite(grad_norm).item()):
                        skipped_batches += 1
                        optimizer.zero_grad(set_to_none=True)
                        continue
                optimizer.step()
            if scheduler is not None:
                scheduler.step()

        predictions = logits.argmax(dim=-1)
        total_correct += int((predictions.eq(tgt_output) & non_pad_mask).sum().item())
        total_tokens += token_count
        total_loss += float(loss.item()) * max(token_count, 1)

        if log_every > 0 and step % log_every == 0:
            running_loss = total_loss / max(total_tokens, 1)
            running_acc = total_correct / max(total_tokens, 1)
            iterator.set_postfix(loss=f"{running_loss:.4f}", token_acc=f"{running_acc:.4f}")

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20))
    token_acc = total_correct / max(total_tokens, 1)
    return EpochStats(loss=avg_loss, perplexity=ppl, token_acc=token_acc, skipped_batches=skipped_batches)


def save_checkpoint(
    path: Path,
    model: Seq2SeqTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: NoamScheduler | None,
    src_vocab: Vocabulary | None,
    tgt_vocab: Vocabulary | None,
    tokenizer_state: dict,
    args: argparse.Namespace,
    epoch: int,
    best_val_loss: float,
) -> None:
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "src_vocab": src_vocab.to_dict() if src_vocab is not None else None,
        "tgt_vocab": tgt_vocab.to_dict() if tgt_vocab is not None else None,
        "tokenizer_state": tokenizer_state,
        "config": vars(args),
        "best_val_loss": best_val_loss,
    }
    torch.save(payload, path)


def load_checkpoint_for_resume(
    checkpoint_path: str,
    model: Seq2SeqTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: NoamScheduler | None,
    device: torch.device,
    resume_weights_only: bool,
) -> tuple[int, float]:
    payload = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(payload["model_state_dict"])

    if (not resume_weights_only) and "optimizer_state_dict" in payload and payload["optimizer_state_dict"] is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if (not resume_weights_only) and scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    start_epoch = int(payload.get("epoch", 0)) + 1
    best_val_loss = float(payload.get("best_val_loss", float("inf")))
    return start_epoch, best_val_loss


def resolve_amp_dtype(device: torch.device, amp_enabled: bool, amp_dtype_arg: str) -> tuple[bool, torch.dtype | None]:
    if not amp_enabled or device.type != "cuda":
        return False, None

    if amp_dtype_arg == "fp16":
        return True, torch.float16
    if amp_dtype_arg == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise ValueError("amp_dtype=bf16 requested, but current CUDA device does not support bf16.")
        return True, torch.bfloat16

    # auto
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    print(f"Device: {device}")

    train_examples = load_tsv(args.train_path, src_col=args.src_col, tgt_col=args.tgt_col, has_header=args.has_header)
    if args.max_train_samples is not None:
        train_examples = train_examples[: args.max_train_samples]

    if not train_examples:
        raise ValueError("No training data loaded. Check --train_path and TSV format.")

    if args.valid_path:
        valid_examples = load_tsv(args.valid_path, src_col=args.src_col, tgt_col=args.tgt_col, has_header=args.has_header)
        if not valid_examples:
            raise ValueError("Validation data is empty. Check --valid_path and TSV format.")
    else:
        train_examples, valid_examples = split_train_valid(train_examples, args.valid_ratio, args.seed)

    print(f"Train examples: {len(train_examples)}")
    print(f"Valid examples: {len(valid_examples)}")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_bundle = build_tokenizers(args=args, train_examples=train_examples, save_dir=save_dir)
    tokenizer_state = build_tokenizer_state(tokenizer_bundle)
    print(f"Tokenizer mode: {tokenizer_bundle.mode}")
    print(f"Source vocab size: {tokenizer_bundle.src_vocab_size}")
    print(f"Target vocab size: {tokenizer_bundle.tgt_vocab_size}")

    train_pairs = build_pairs(
        examples=train_examples,
        tokenizer_bundle=tokenizer_bundle,
        max_src_tokens=args.max_src_tokens,
        max_tgt_tokens=args.max_tgt_tokens,
    )
    valid_pairs = build_pairs(
        examples=valid_examples,
        tokenizer_bundle=tokenizer_bundle,
        max_src_tokens=args.max_src_tokens,
        max_tgt_tokens=args.max_tgt_tokens,
    )

    collate_fn = partial(
        collate_batch,
        src_pad_idx=tokenizer_bundle.src_pad_idx,
        tgt_pad_idx=tokenizer_bundle.tgt_pad_idx,
    )

    train_loader = DataLoader(
        IndexedParallelDataset(train_pairs),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(
        IndexedParallelDataset(valid_pairs),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,
    )

    model = Seq2SeqTransformer(
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        emb_size=args.d_model,
        nhead=args.nhead,
        src_vocab_size=tokenizer_bundle.src_vocab_size,
        tgt_vocab_size=tokenizer_bundle.tgt_vocab_size,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        ignore_index=tokenizer_bundle.tgt_pad_idx,
        label_smoothing=args.label_smoothing,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0 if args.scheduler == "noam" else args.lr,
        betas=(0.9, 0.98),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )

    scheduler = (
        NoamScheduler(optimizer, d_model=args.d_model, warmup_steps=args.warmup_steps, factor=args.lr)
        if args.scheduler == "noam"
        else None
    )

    start_epoch = 1
    best_val_loss = float("inf")
    use_amp, amp_dtype = resolve_amp_dtype(device=device, amp_enabled=args.amp, amp_dtype_arg=args.amp_dtype)
    if use_amp and amp_dtype is not None:
        amp_name = "bf16" if amp_dtype == torch.bfloat16 else "fp16"
        print(f"AMP enabled with dtype={amp_name}")
    else:
        print("AMP disabled")

    if args.resume_from:
        start_epoch, best_val_loss = load_checkpoint_for_resume(
            checkpoint_path=args.resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            resume_weights_only=args.resume_weights_only,
        )
        print(
            f"Resumed from {args.resume_from} | "
            f"next_epoch={start_epoch} | best_val_loss={best_val_loss:.4f} | "
            f"weights_only={args.resume_weights_only}"
        )

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()
        train_stats = run_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            grad_clip_norm=args.clip_grad_norm,
            tgt_pad_idx=tokenizer_bundle.tgt_pad_idx,
            log_every=args.log_every,
            desc=f"Train {epoch}/{args.epochs}",
        )

        valid_stats = run_epoch(
            model=model,
            dataloader=valid_loader,
            criterion=criterion,
            optimizer=None,
            scheduler=None,
            device=device,
            use_amp=False,
            amp_dtype=None,
            grad_clip_norm=0.0,
            tgt_pad_idx=tokenizer_bundle.tgt_pad_idx,
            log_every=args.log_every,
            desc=f"Valid {epoch}/{args.epochs}",
        )

        elapsed = time.time() - start
        lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_stats.loss:.4f} train_ppl={train_stats.perplexity:.2f} train_acc={train_stats.token_acc:.4f} | "
            f"valid_loss={valid_stats.loss:.4f} valid_ppl={valid_stats.perplexity:.2f} valid_acc={valid_stats.token_acc:.4f} | "
            f"skipped(train/valid)={train_stats.skipped_batches}/{valid_stats.skipped_batches} | "
            f"lr={lr:.6f} | {elapsed:.1f}s"
        )

        last_path = save_dir / "last.pt"
        save_checkpoint(
            path=last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            src_vocab=tokenizer_bundle.src_vocab,
            tgt_vocab=tokenizer_bundle.tgt_vocab,
            tokenizer_state=tokenizer_state,
            args=args,
            epoch=epoch,
            best_val_loss=best_val_loss,
        )

        if valid_stats.loss < best_val_loss:
            best_val_loss = valid_stats.loss
            best_path = save_dir / "best.pt"
            save_checkpoint(
                path=best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                src_vocab=tokenizer_bundle.src_vocab,
                tgt_vocab=tokenizer_bundle.tgt_vocab,
                tokenizer_state=tokenizer_state,
                args=args,
                epoch=epoch,
                best_val_loss=best_val_loss,
            )
            print(f"Saved new best checkpoint to {best_path}")

    print(f"Training completed. Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved in: {os.path.abspath(save_dir)}")


if __name__ == "__main__":
    main()
