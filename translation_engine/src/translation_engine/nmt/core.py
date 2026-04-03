from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import torch
import torch.nn as nn
from torch import Tensor

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize_english(text: str) -> list[str]:
    text = text.strip().lower()
    # Keep words and punctuation as separate tokens.
    return re.findall(r"[a-z0-9]+|[^\s\w]", text)


def tokenize_chinese_chars(text: str) -> list[str]:
    return [ch for ch in text.strip() if not ch.isspace()]


@dataclass
class TranslationExample:
    src: str
    tgt: str


class Vocabulary:
    def __init__(self, stoi: dict[str, int], itos: list[str]) -> None:
        self.stoi = stoi
        self.itos = itos

        self.pad_idx = stoi[PAD_TOKEN]
        self.bos_idx = stoi[BOS_TOKEN]
        self.eos_idx = stoi[EOS_TOKEN]
        self.unk_idx = stoi[UNK_TOKEN]

    @classmethod
    def build(
        cls,
        token_sequences: Iterable[Sequence[str]],
        min_freq: int = 2,
        max_size: int | None = 30000,
    ) -> "Vocabulary":
        counter: Counter[str] = Counter()
        for seq in token_sequences:
            counter.update(seq)

        candidates: list[str] = []
        for token, freq in counter.most_common():
            if freq < min_freq:
                continue
            candidates.append(token)
            if max_size is not None and len(candidates) >= max_size:
                break

        itos = SPECIAL_TOKENS + candidates
        stoi = {token: idx for idx, token in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    def encode(self, tokens: Sequence[str]) -> list[int]:
        return [self.stoi.get(token, self.unk_idx) for token in tokens]

    def decode(self, ids: Sequence[int], skip_specials: bool = True) -> list[str]:
        tokens: list[str] = []
        for token_id in ids:
            if token_id < 0 or token_id >= len(self.itos):
                token = UNK_TOKEN
            else:
                token = self.itos[token_id]

            if skip_specials and token in set(SPECIAL_TOKENS):
                continue
            tokens.append(token)
        return tokens

    def to_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, payload: dict) -> "Vocabulary":
        itos = payload["itos"]
        stoi = {token: idx for idx, token in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float, max_len: int = 5000) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class Seq2SeqTransformer(nn.Module):
    def __init__(
        self,
        num_encoder_layers: int,
        num_decoder_layers: int,
        emb_size: int,
        nhead: int,
        src_vocab_size: int,
        tgt_vocab_size: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.emb_size = emb_size

        self.transformer = nn.Transformer(
            d_model=emb_size,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.generator = nn.Linear(emb_size, tgt_vocab_size)
        self.src_tok_emb = nn.Embedding(src_vocab_size, emb_size)
        self.tgt_tok_emb = nn.Embedding(tgt_vocab_size, emb_size)
        self.positional_encoding = PositionalEncoding(emb_size, dropout)

    def forward(
        self,
        src: Tensor,
        tgt: Tensor,
        src_key_padding_mask: Tensor,
        tgt_key_padding_mask: Tensor,
    ) -> Tensor:
        tgt_mask = generate_square_subsequent_mask(tgt.size(1), tgt.device)

        src_emb = self.positional_encoding(self.src_tok_emb(src) * math.sqrt(self.emb_size))
        tgt_emb = self.positional_encoding(self.tgt_tok_emb(tgt) * math.sqrt(self.emb_size))

        output = self.transformer(
            src=src_emb,
            tgt=tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.generator(output)

    def encode(self, src: Tensor, src_key_padding_mask: Tensor) -> Tensor:
        src_emb = self.positional_encoding(self.src_tok_emb(src) * math.sqrt(self.emb_size))
        return self.transformer.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

    def decode(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_key_padding_mask: Tensor,
        memory_key_padding_mask: Tensor,
    ) -> Tensor:
        tgt_mask = generate_square_subsequent_mask(tgt.size(1), tgt.device)
        tgt_emb = self.positional_encoding(self.tgt_tok_emb(tgt) * math.sqrt(self.emb_size))
        return self.transformer.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )


def generate_square_subsequent_mask(size: int, device: torch.device) -> Tensor:
    # Use bool mask to match key_padding_mask dtype and avoid mixed mask-type warnings.
    return torch.triu(torch.ones(size, size, device=device, dtype=torch.bool), diagonal=1)


def build_indexed_sequence(vocab: Vocabulary, tokens: Sequence[str], max_tokens: int) -> list[int]:
    truncated = list(tokens)[: max_tokens - 2]
    return [vocab.bos_idx, *vocab.encode(truncated), vocab.eos_idx]


def collate_batch(
    batch: Sequence[tuple[list[int], list[int]]],
    src_pad_idx: int,
    tgt_pad_idx: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    src_seqs = [torch.tensor(item[0], dtype=torch.long) for item in batch]
    tgt_seqs = [torch.tensor(item[1], dtype=torch.long) for item in batch]

    src_padded = nn.utils.rnn.pad_sequence(src_seqs, batch_first=True, padding_value=src_pad_idx)
    tgt_padded = nn.utils.rnn.pad_sequence(tgt_seqs, batch_first=True, padding_value=tgt_pad_idx)

    tgt_input = tgt_padded[:, :-1]
    tgt_output = tgt_padded[:, 1:]

    src_key_padding_mask = src_padded.eq(src_pad_idx)
    tgt_key_padding_mask = tgt_input.eq(tgt_pad_idx)

    return src_padded, tgt_input, tgt_output, src_key_padding_mask, tgt_key_padding_mask


def detokenize_zh_chars(tokens: Sequence[str]) -> str:
    return "".join(tokens)


def detokenize_en(tokens: Sequence[str]) -> str:
    text = " ".join(tokens)
    # Fix spaces before common punctuation for readability.
    return re.sub(r"\s+([,.!?;:])", r"\1", text)


def greedy_decode(
    model: Seq2SeqTransformer,
    src_ids: Sequence[int],
    src_pad_idx: int,
    tgt_pad_idx: int,
    tgt_bos_idx: int,
    tgt_eos_idx: int,
    max_len: int,
    device: torch.device,
) -> list[int]:
    model.eval()

    src = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)
    src_key_padding_mask = src.eq(src_pad_idx)

    with torch.no_grad():
        memory = model.encode(src=src, src_key_padding_mask=src_key_padding_mask)

        ys = torch.full((1, 1), fill_value=tgt_bos_idx, dtype=torch.long, device=device)
        for _ in range(max_len - 1):
            tgt_key_padding_mask = ys.eq(tgt_pad_idx)
            decoded = model.decode(
                tgt=ys,
                memory=memory,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=src_key_padding_mask,
            )
            logits = model.generator(decoded[:, -1, :])
            next_token = int(torch.argmax(logits, dim=-1).item())

            ys = torch.cat(
                [ys, torch.tensor([[next_token]], dtype=torch.long, device=device)],
                dim=1,
            )
            if next_token == tgt_eos_idx:
                break

    return ys.squeeze(0).tolist()


def build_parallel_sequences(
    examples: Sequence[TranslationExample],
    src_tokenizer: Callable[[str], list[str]],
    tgt_tokenizer: Callable[[str], list[str]],
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    max_src_tokens: int,
    max_tgt_tokens: int,
) -> list[tuple[list[int], list[int]]]:
    indexed: list[tuple[list[int], list[int]]] = []
    for ex in examples:
        src_ids = build_indexed_sequence(src_vocab, src_tokenizer(ex.src), max_src_tokens)
        tgt_ids = build_indexed_sequence(tgt_vocab, tgt_tokenizer(ex.tgt), max_tgt_tokens)
        indexed.append((src_ids, tgt_ids))
    return indexed
