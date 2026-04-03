#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Production training entry for translation_engine Transformer (en->zh)."
    )
    parser.add_argument("--assets_dir", type=str, default=None, help="Assets root. Defaults to translation_engine/assets.")
    parser.add_argument("--train_path", type=str, default="data/train.tsv")
    parser.add_argument("--valid_path", type=str, default="data/valid.tsv")
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--amp", action="store_true", help="Enable AMP explicitly.")
    parser.add_argument("--amp_dtype", choices=["auto", "fp16", "bf16"], default="auto")
    parser.add_argument("--no_amp", action="store_true", help="Force disable AMP.")
    parser.add_argument("--force_retrain", action="store_true", help="Train even when best.pt already exists.")
    parser.add_argument("--no_resume", action="store_true", help="Do not resume from existing checkpoint.")
    parser.add_argument("--resume_from", type=str, default=None, help="Optional checkpoint path to resume from.")
    parser.add_argument("--resume_weights_only", action="store_true", help="Resume model weights only.")

    parser.add_argument(
        "--tokenizer",
        choices=["char", "sentencepiece"],
        default="char",
        help="Tokenizer backend.",
    )
    parser.add_argument(
        "--sp_model_type",
        choices=["unigram", "bpe"],
        default="unigram",
        help="SentencePiece model type when --tokenizer sentencepiece.",
    )
    parser.add_argument("--sp_src_vocab_size", type=int, default=16000)
    parser.add_argument("--sp_tgt_vocab_size", type=int, default=12000)
    parser.add_argument("--sp_char_coverage_src", type=float, default=1.0)
    parser.add_argument("--sp_char_coverage_tgt", type=float, default=0.9995)
    parser.add_argument("--sp_input_sentence_size", type=int, default=0)
    parser.add_argument("--sp_src_model_path", type=str, default=None)
    parser.add_argument("--sp_tgt_model_path", type=str, default=None)
    parser.add_argument("--sp_retrain", action="store_true")
    parser.add_argument("--tokenizer_dir", type=str, default="tokenizers")
    return parser.parse_args()


def should_enable_amp(args: argparse.Namespace) -> bool:
    if args.no_amp:
        return False
    if args.amp:
        return True
    if args.device == "cpu":
        return False
    return bool(torch.cuda.is_available())


def resolve_assets_dir(args: argparse.Namespace) -> Path:
    if args.assets_dir:
        return Path(args.assets_dir).resolve()
    assets_env = os.getenv("VOICE_TRANSLATION_ASSETS_DIR")
    if assets_env:
        return Path(assets_env).resolve()
    return (Path(__file__).resolve().parents[2] / "assets").resolve()


def resolve_optional_path(path_value: str, assets_dir: Path, save_dir: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()
    candidate_under_save = (save_dir / path).resolve()
    if candidate_under_save.exists():
        return candidate_under_save
    return (assets_dir / path).resolve()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    assets_dir = resolve_assets_dir(args)
    train_script = script_dir / "train.py"
    train_path = Path(args.train_path)
    valid_path = Path(args.valid_path)
    save_dir = Path(args.save_dir)

    if not train_path.is_absolute():
        train_path = assets_dir / train_path
    if not valid_path.is_absolute():
        valid_path = assets_dir / valid_path
    if not save_dir.is_absolute():
        save_dir = assets_dir / save_dir

    train_path = train_path.resolve()
    valid_path = valid_path.resolve()
    save_dir = save_dir.resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = save_dir / "best.pt"

    if best_ckpt.exists() and not args.force_retrain:
        ckpt = torch.load(str(best_ckpt), map_location="cpu")
        epoch = ckpt.get("epoch", "unknown")
        best_val_loss = ckpt.get("best_val_loss", "unknown")
        print(f"Checkpoint already exists, skip training: {best_ckpt}")
        print(f"Current checkpoint epoch={epoch}, best_val_loss={best_val_loss}")
        print("Use --force_retrain to train again.")
        return

    command = [
        sys.executable,
        str(train_script),
        "--train_path",
        str(train_path),
        "--valid_path",
        str(valid_path),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--epochs",
        str(args.epochs),
        "--d_model",
        "512",
        "--nhead",
        "8",
        "--num_encoder_layers",
        "6",
        "--num_decoder_layers",
        "6",
        "--dim_feedforward",
        "2048",
        "--dropout",
        "0.1",
        "--scheduler",
        "noam",
        "--warmup_steps",
        "4000",
        "--save_dir",
        str(save_dir),
        "--device",
        args.device,
        "--tokenizer",
        args.tokenizer,
    ]

    if should_enable_amp(args):
        command += ["--amp", "--amp_dtype", args.amp_dtype]

    if args.tokenizer == "sentencepiece":
        command += [
            "--sp_model_type",
            args.sp_model_type,
            "--sp_src_vocab_size",
            str(args.sp_src_vocab_size),
            "--sp_tgt_vocab_size",
            str(args.sp_tgt_vocab_size),
            "--sp_char_coverage_src",
            str(args.sp_char_coverage_src),
            "--sp_char_coverage_tgt",
            str(args.sp_char_coverage_tgt),
            "--sp_input_sentence_size",
            str(args.sp_input_sentence_size),
            "--tokenizer_dir",
            args.tokenizer_dir,
        ]
        if args.sp_src_model_path:
            command += ["--sp_src_model_path", str(resolve_optional_path(args.sp_src_model_path, assets_dir, save_dir))]
        if args.sp_tgt_model_path:
            command += ["--sp_tgt_model_path", str(resolve_optional_path(args.sp_tgt_model_path, assets_dir, save_dir))]
        if args.sp_retrain:
            command += ["--sp_retrain"]

    resume_ckpt = None
    if args.resume_from:
        resume_ckpt = resolve_optional_path(args.resume_from, assets_dir, save_dir)
        if not resume_ckpt.exists():
            raise FileNotFoundError(f"resume checkpoint does not exist: {resume_ckpt}")
    elif best_ckpt.exists():
        resume_ckpt = best_ckpt

    if (resume_ckpt is not None) and (not args.no_resume):
        command += ["--resume_from", str(resume_ckpt)]
        if args.resume_weights_only:
            command += ["--resume_weights_only"]

    print("Running training command:")
    print(" ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
