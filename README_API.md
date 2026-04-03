# Voice Translate API

## Install

```bash
pip install -r requirements.txt
```

`requirements.txt` already installs local package `translation_engine` in editable mode.

## New Layout

- Engine code: `translation_engine/src/translation_engine`
- Engine assets: `translation_engine/assets`
- Legacy wrappers: `translater/` (old commands still work)

## 1) Train Transformer (if needed)

```bash
python -m translation_engine.train_transformer
```

Compatible old command (still works):

```bash
python translater/train_transformer.py
```

If `translation_engine/assets/checkpoints/best.pt` already exists, training is skipped by default.

Train/continue SentencePiece-Unigram checkpoint:

```bash
python -m translation_engine.train_transformer \
  --tokenizer sentencepiece \
  --sp_model_type unigram \
  --sp_src_vocab_size 16000 \
  --sp_tgt_vocab_size 12000 \
  --save_dir checkpoints_spm_unigram
```

## 2) Run Transformer Translation API

```bash
python -m translation_engine.transformer_api
```

Or with uvicorn:

```bash
uvicorn translation_engine.transformer_api:app --host 0.0.0.0 --port 9000
```

Compatible old command:

```bash
python translater/transformer_api.py
```

## 3) Run Voice Translate API (ASR + Translation)

```bash
python api_server.py
```

## OpenAPI Docs

- Voice API Swagger UI: http://127.0.0.1:8000/docs
- Transformer API Swagger UI: http://127.0.0.1:9000/docs

## Voice API Endpoints

- `GET /v1/health`
- `POST /v1/translate`
- `POST /v1/transcribe` (WAV only)
- `POST /v1/transcribe-translate` (WAV only)

## Optional Environment Variables

- `VOICE_WHISPER_MODEL` (default: `tiny.en`)
- `VOICE_TRANSLATION_API_BASE_URL` (default: `http://127.0.0.1:9000`)
- `VOICE_TRANSLATION_ASSETS_DIR` (default: `translation_engine/assets`)
- `VOICE_TRANSFORMER_CHECKPOINT` (default: `translation_engine/assets/checkpoints/best.pt`)
- `VOICE_TRANSFORMER_DEVICE` (default: `auto`, used by transformer API)
- `VOICE_TRANSFORMER_API_HOST` (default: `0.0.0.0`)
- `VOICE_TRANSFORMER_API_PORT` (default: `9000`)
