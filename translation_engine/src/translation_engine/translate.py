#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Sequence

import torch

try:
    from .nmt import (
        Seq2SeqTransformer,
        Vocabulary,
        detokenize_zh_chars,
        greedy_decode,
        tokenize_english,
    )
    from .nmt.core import build_indexed_sequence
except ImportError:
    from nmt import (  # type: ignore[no-redef]
        Seq2SeqTransformer,
        Vocabulary,
        detokenize_zh_chars,
        greedy_decode,
        tokenize_english,
    )
    from nmt.core import build_indexed_sequence  # type: ignore[no-redef]

try:
    import sentencepiece as spm
except ImportError:  # pragma: no cover - handled when loading sentencepiece checkpoints
    spm = None  # type: ignore[assignment]


@dataclass
class TokenizerRuntime:
    mode: str
    src_pad_idx: int
    tgt_pad_idx: int
    src_bos_idx: int
    src_eos_idx: int
    tgt_bos_idx: int
    tgt_eos_idx: int
    src_vocab_size: int
    tgt_vocab_size: int
    src_vocab: Vocabulary | None = None
    tgt_vocab: Vocabulary | None = None
    src_sp: spm.SentencePieceProcessor | None = None
    tgt_sp: spm.SentencePieceProcessor | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Translate English text into Chinese using a trained Transformer checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt or last.pt")
    parser.add_argument("--text", type=str, default=None, help="English sentence to translate.")
    parser.add_argument("--max_src_tokens", type=int, default=None)
    parser.add_argument("--max_tgt_tokens", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_indexed_from_ids(token_ids: Sequence[int], bos_idx: int, eos_idx: int, max_tokens: int) -> list[int]:
    truncated = list(token_ids)[: max_tokens - 2]
    return [bos_idx, *truncated, eos_idx]


def _load_sp_from_proto(model_proto: bytes) -> spm.SentencePieceProcessor:
    if spm is None:
        raise ImportError("sentencepiece is required to load this checkpoint. Run: pip install sentencepiece")
    processor = spm.SentencePieceProcessor()
    ok = processor.load_from_serialized_proto(model_proto)
    if not ok:
        raise RuntimeError("Failed to load sentencepiece model from checkpoint.")
    return processor


def _build_tokenizer_runtime(payload: dict) -> TokenizerRuntime:
    tokenizer_state = payload.get("tokenizer_state") or {"type": "char"}

    if tokenizer_state.get("type") == "sentencepiece":
        src_sp = _load_sp_from_proto(tokenizer_state["src_model_proto"])
        tgt_sp = _load_sp_from_proto(tokenizer_state["tgt_model_proto"])
        return TokenizerRuntime(
            mode="sentencepiece",
            src_pad_idx=int(src_sp.pad_id()),
            tgt_pad_idx=int(tgt_sp.pad_id()),
            src_bos_idx=int(src_sp.bos_id()),
            src_eos_idx=int(src_sp.eos_id()),
            tgt_bos_idx=int(tgt_sp.bos_id()),
            tgt_eos_idx=int(tgt_sp.eos_id()),
            src_vocab_size=int(src_sp.get_piece_size()),
            tgt_vocab_size=int(tgt_sp.get_piece_size()),
            src_sp=src_sp,
            tgt_sp=tgt_sp,
        )

    src_vocab_payload = payload.get("src_vocab")
    tgt_vocab_payload = payload.get("tgt_vocab")
    if src_vocab_payload is None or tgt_vocab_payload is None:
        raise ValueError("Checkpoint missing char vocab and sentencepiece tokenizer state.")

    src_vocab = Vocabulary.from_dict(src_vocab_payload)
    tgt_vocab = Vocabulary.from_dict(tgt_vocab_payload)
    return TokenizerRuntime(
        mode="char",
        src_pad_idx=src_vocab.pad_idx,
        tgt_pad_idx=tgt_vocab.pad_idx,
        src_bos_idx=src_vocab.bos_idx,
        src_eos_idx=src_vocab.eos_idx,
        tgt_bos_idx=tgt_vocab.bos_idx,
        tgt_eos_idx=tgt_vocab.eos_idx,
        src_vocab_size=len(src_vocab.itos),
        tgt_vocab_size=len(tgt_vocab.itos),
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
    )


def load_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> tuple[Seq2SeqTransformer, TokenizerRuntime, dict]:
    payload = torch.load(checkpoint_path, map_location=device)
    config = payload["config"]
    tokenizer_runtime = _build_tokenizer_runtime(payload)

    model = Seq2SeqTransformer(
        num_encoder_layers=config["num_encoder_layers"],
        num_decoder_layers=config["num_decoder_layers"],
        emb_size=config["d_model"],
        nhead=config["nhead"],
        src_vocab_size=tokenizer_runtime.src_vocab_size,
        tgt_vocab_size=tokenizer_runtime.tgt_vocab_size,
        dim_feedforward=config["dim_feedforward"],
        dropout=config["dropout"],
    ).to(device)

    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, tokenizer_runtime, config


def build_source_ids(runtime: TokenizerRuntime, text: str, max_src_tokens: int) -> list[int]:
    if runtime.mode == "sentencepiece":
        if runtime.src_sp is None:
            raise RuntimeError("SentencePiece source processor is not loaded.")
        src_ids = runtime.src_sp.encode(text, out_type=int)
        return build_indexed_from_ids(src_ids, runtime.src_bos_idx, runtime.src_eos_idx, max_src_tokens)

    if runtime.src_vocab is None:
        raise RuntimeError("Char source vocabulary is not loaded.")
    src_tokens = tokenize_english(text)
    return build_indexed_sequence(runtime.src_vocab, src_tokens, max_tokens=max_src_tokens)


def decode_target_ids(runtime: TokenizerRuntime, output_ids: Sequence[int]) -> str:
    if runtime.mode == "sentencepiece":
        if runtime.tgt_sp is None:
            raise RuntimeError("SentencePiece target processor is not loaded.")
        filtered = [
            int(i)
            for i in output_ids
            if i not in {runtime.tgt_pad_idx, runtime.tgt_bos_idx, runtime.tgt_eos_idx}
        ]
        return runtime.tgt_sp.decode(filtered)

    if runtime.tgt_vocab is None:
        raise RuntimeError("Char target vocabulary is not loaded.")
    zh_tokens = runtime.tgt_vocab.decode(output_ids, skip_specials=True)
    return detokenize_zh_chars(zh_tokens)


def translate(
    model: Seq2SeqTransformer,
    runtime: TokenizerRuntime,
    text: str,
    max_src_tokens: int,
    max_tgt_tokens: int,
    device: torch.device,
) -> str:
    src_ids = build_source_ids(runtime, text, max_src_tokens=max_src_tokens)

    output_ids = greedy_decode(
        model=model,
        src_ids=src_ids,
        src_pad_idx=runtime.src_pad_idx,
        tgt_pad_idx=runtime.tgt_pad_idx,
        tgt_bos_idx=runtime.tgt_bos_idx,
        tgt_eos_idx=runtime.tgt_eos_idx,
        max_len=max_tgt_tokens,
        device=device,
    )
    return decode_target_ids(runtime, output_ids)


def interactive_loop(
    model: Seq2SeqTransformer,
    runtime: TokenizerRuntime,
    max_src_tokens: int,
    max_tgt_tokens: int,
    device: torch.device,
) -> None:
    print("Interactive mode. Enter English text (empty line to quit).")
    while True:
        text = input("> ").strip()
        if not text:
            break
        output = translate(model, runtime, text, max_src_tokens, max_tgt_tokens, device)
        print(output)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    model, runtime, config = load_checkpoint(args.checkpoint, device)
    max_src_tokens = args.max_src_tokens if args.max_src_tokens is not None else int(config.get("max_src_tokens", 80))
    max_tgt_tokens = args.max_tgt_tokens if args.max_tgt_tokens is not None else int(config.get("max_tgt_tokens", 80))

    if args.text is not None:
        output = translate(
            model=model,
            runtime=runtime,
            text=args.text,
            max_src_tokens=max_src_tokens,
            max_tgt_tokens=max_tgt_tokens,
            device=device,
        )
        print(output)
    else:
        interactive_loop(
            model=model,
            runtime=runtime,
            max_src_tokens=max_src_tokens,
            max_tgt_tokens=max_tgt_tokens,
            device=device,
        )


if __name__ == "__main__":
    main()
