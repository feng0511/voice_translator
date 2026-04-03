#!/usr/bin/env python3
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

try:
    import sentencepiece as spm
except ImportError:  # pragma: no cover - optional for char-level checkpoints
    spm = None  # type: ignore[assignment]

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


def _resolve_assets_dir() -> Path:
    assets_env = os.getenv("VOICE_TRANSLATION_ASSETS_DIR")
    if assets_env:
        return Path(assets_env).resolve()
    return (Path(__file__).resolve().parents[2] / "assets").resolve()


DEFAULT_ASSETS_DIR = _resolve_assets_dir()
_default_checkpoint_path = (DEFAULT_ASSETS_DIR / "checkpoints" / "best.pt").resolve()
_legacy_checkpoint_path = (
    Path(__file__).resolve().parents[3] / "translater" / "checkpoints" / "best.pt"
).resolve()
if _default_checkpoint_path.exists():
    _fallback_checkpoint = _default_checkpoint_path
elif _legacy_checkpoint_path.exists():
    _fallback_checkpoint = _legacy_checkpoint_path
else:
    _fallback_checkpoint = _default_checkpoint_path

DEFAULT_CHECKPOINT = os.getenv(
    "VOICE_TRANSFORMER_CHECKPOINT",
    str(_fallback_checkpoint),
)
DEFAULT_DEVICE = os.getenv("VOICE_TRANSFORMER_DEVICE", "auto")
DEFAULT_HOST = os.getenv("VOICE_TRANSFORMER_API_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.getenv("VOICE_TRANSFORMER_API_PORT", "9000"))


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
    src_vocab: Optional[Vocabulary] = None
    tgt_vocab: Optional[Vocabulary] = None
    src_sp: Optional[spm.SentencePieceProcessor] = None
    tgt_sp: Optional[spm.SentencePieceProcessor] = None


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source_lang: str = "english"
    target_lang: str = "chinese"
    max_src_tokens: Optional[int] = Field(default=None, ge=4, le=512)
    max_tgt_tokens: Optional[int] = Field(default=None, ge=4, le=512)


class TranslateResponse(BaseModel):
    translated_text: str
    elapsed_ms: float


class HealthResponse(BaseModel):
    ready: bool
    checkpoint: str
    device: str
    tokenizer: Optional[str]
    max_src_tokens: Optional[int]
    max_tgt_tokens: Optional[int]
    load_error: Optional[str] = None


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


class TransformerTranslationService:
    def __init__(self, checkpoint_path: str, device_arg: str = "auto") -> None:
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.device = resolve_device(device_arg)
        self.model: Optional[Seq2SeqTransformer] = None
        self.runtime: Optional[TokenizerRuntime] = None
        self.config: dict = {}
        self.load_error: Optional[str] = None
        self._lock = threading.Lock()
        self._load()

    @property
    def ready(self) -> bool:
        return self.model is not None and self.runtime is not None and self.load_error is None

    def _load(self) -> None:
        self.load_error = None
        self.model = None
        self.runtime = None
        self.config = {}

        try:
            checkpoint = Path(self.checkpoint_path)
            if not checkpoint.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

            payload = torch.load(str(checkpoint), map_location=self.device)
            self.config = payload.get("config") or {}
            self.runtime = _build_tokenizer_runtime(payload)

            self.model = Seq2SeqTransformer(
                num_encoder_layers=int(self.config["num_encoder_layers"]),
                num_decoder_layers=int(self.config["num_decoder_layers"]),
                emb_size=int(self.config["d_model"]),
                nhead=int(self.config["nhead"]),
                src_vocab_size=self.runtime.src_vocab_size,
                tgt_vocab_size=self.runtime.tgt_vocab_size,
                dim_feedforward=int(self.config["dim_feedforward"]),
                dropout=float(self.config["dropout"]),
            ).to(self.device)

            self.model.load_state_dict(payload["model_state_dict"])
            self.model.eval()
        except Exception as exc:
            self.load_error = str(exc)

    def health(self) -> HealthResponse:
        return HealthResponse(
            ready=self.ready,
            checkpoint=self.checkpoint_path,
            device=str(self.device),
            tokenizer=self.runtime.mode if self.runtime else None,
            max_src_tokens=int(self.config.get("max_src_tokens", 80)) if self.config else None,
            max_tgt_tokens=int(self.config.get("max_tgt_tokens", 80)) if self.config else None,
            load_error=self.load_error,
        )

    def _build_source_ids(self, text: str, max_src_tokens: int) -> list[int]:
        runtime = self.runtime
        if runtime is None:
            raise RuntimeError("Tokenizer runtime is not initialized.")

        if runtime.mode == "sentencepiece":
            if runtime.src_sp is None:
                raise RuntimeError("SentencePiece source processor is not loaded.")
            src_ids = runtime.src_sp.encode(text, out_type=int)
            return build_indexed_from_ids(src_ids, runtime.src_bos_idx, runtime.src_eos_idx, max_src_tokens)

        if runtime.src_vocab is None:
            raise RuntimeError("Char source vocabulary is not loaded.")
        src_tokens = tokenize_english(text)
        return build_indexed_sequence(runtime.src_vocab, src_tokens, max_tokens=max_src_tokens)

    def _decode_target_ids(self, output_ids: Sequence[int]) -> str:
        runtime = self.runtime
        if runtime is None:
            raise RuntimeError("Tokenizer runtime is not initialized.")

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
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        max_src_tokens: Optional[int] = None,
        max_tgt_tokens: Optional[int] = None,
    ) -> TranslateResponse:
        if not self.ready or self.model is None or self.runtime is None:
            error = self.load_error or "Model is not ready."
            raise RuntimeError(error)

        normalized = text.strip()
        if not normalized:
            raise ValueError("Input text is empty.")

        src_lang = source_lang.lower().strip()
        tgt_lang = target_lang.lower().strip()
        if src_lang not in {"english", "en"}:
            raise ValueError("Only English source is supported by this transformer model.")
        if tgt_lang not in {"chinese", "zh", "zh-cn", "zh_cn"}:
            raise ValueError("Only Chinese target is supported by this transformer model.")

        src_len = max_src_tokens if max_src_tokens is not None else int(self.config.get("max_src_tokens", 80))
        tgt_len = max_tgt_tokens if max_tgt_tokens is not None else int(self.config.get("max_tgt_tokens", 80))

        start = time.perf_counter()
        with self._lock:
            src_ids = self._build_source_ids(normalized, max_src_tokens=src_len)
            output_ids = greedy_decode(
                model=self.model,
                src_ids=src_ids,
                src_pad_idx=self.runtime.src_pad_idx,
                tgt_pad_idx=self.runtime.tgt_pad_idx,
                tgt_bos_idx=self.runtime.tgt_bos_idx,
                tgt_eos_idx=self.runtime.tgt_eos_idx,
                max_len=tgt_len,
                device=self.device,
            )
        translated = self._decode_target_ids(output_ids).strip()
        elapsed_ms = (time.perf_counter() - start) * 1000

        if not translated:
            raise RuntimeError("Transformer produced empty output.")

        return TranslateResponse(translated_text=translated, elapsed_ms=round(elapsed_ms, 2))


app = FastAPI(
    title="Transformer Translation API",
    version="1.0.0",
    description="English->Chinese translation API backed by translation_engine Transformer checkpoints.",
)

service: Optional[TransformerTranslationService] = None


@app.middleware("http")
async def ensure_utf8_json_middleware(request, call_next):
    response = await call_next(request)
    content_type = response.headers.get("content-type", "")
    if content_type.startswith("application/json") and "charset=" not in content_type.lower():
        response.headers["content-type"] = "application/json; charset=utf-8"
    return response


@app.on_event("startup")
def startup_event() -> None:
    global service
    service = TransformerTranslationService(
        checkpoint_path=DEFAULT_CHECKPOINT,
        device_arg=DEFAULT_DEVICE,
    )


def get_service() -> TransformerTranslationService:
    if service is None:
        raise HTTPException(status_code=503, detail="Service is still starting")
    return service


@app.get("/", tags=["system"])
def root() -> Dict[str, str]:
    return {
        "name": "Transformer Translation API",
        "docs": "/docs",
    }


@app.get("/v1/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    svc = get_service()
    return await run_in_threadpool(svc.health)


@app.post("/v1/translate", response_model=TranslateResponse, tags=["translate"])
async def translate(request: TranslateRequest) -> TranslateResponse:
    svc = get_service()
    try:
        return await run_in_threadpool(
            svc.translate,
            request.text,
            request.source_lang,
            request.target_lang,
            request.max_src_tokens,
            request.max_tgt_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def main() -> None:
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Missing dependency: uvicorn. Install with: pip install uvicorn[standard]") from exc

    uvicorn.run(app, host=DEFAULT_HOST, port=DEFAULT_PORT, reload=False)


if __name__ == "__main__":
    main()
