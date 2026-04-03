import os
import tempfile
import threading
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from speech_recognizer import SpeechRecognizer
from translator import Translator

DEFAULT_WHISPER_MODEL = os.getenv("VOICE_WHISPER_MODEL", "tiny.en")
DEFAULT_TRANSLATION_API_BASE_URL = os.getenv("VOICE_TRANSLATION_API_BASE_URL", "http://127.0.0.1:9000")
DEFAULT_TRANSLATION_CHECKPOINT = os.getenv("VOICE_TRANSFORMER_CHECKPOINT", "translation_engine/assets/checkpoints/best.pt")
SUPPORTED_AUDIO_SUFFIX = {".wav"}


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source_lang: str = "english"
    target_lang: str = "chinese"


class TranslateResponse(BaseModel):
    translated_text: str


class TranscribeResponse(BaseModel):
    text: str


class TranscribeTranslateResponse(BaseModel):
    text: str
    translated_text: str


class HealthResponse(BaseModel):
    whisper_loaded: bool
    whisper_model: str
    translator_online: bool
    translator_api_base_url: str
    translator_checkpoint: str


class VoiceTranslateService:
    def __init__(self, whisper_model: str, translator_api_base_url: str, translator_checkpoint: str):
        self.recognizer = SpeechRecognizer(whisper_model)
        self.translator = Translator(base_url=translator_api_base_url, model=translator_checkpoint)
        self._asr_lock = threading.Lock()

    @property
    def whisper_loaded(self) -> bool:
        return bool(self.recognizer and getattr(self.recognizer, "model", None))

    def transcribe_file(self, file_path: str) -> Optional[str]:
        if not self.whisper_loaded:
            return None
        with self._asr_lock:
            return self.recognizer.recognize_from_file(file_path)

    def translate(self, text: str, source_lang: str, target_lang: str) -> Optional[str]:
        return self.translator.translate(
            text,
            source_lang=source_lang,
            target_lang=target_lang,
        )

    def health(self) -> HealthResponse:
        return HealthResponse(
            whisper_loaded=self.whisper_loaded,
            whisper_model=self.recognizer.model_size,
            translator_online=self.translator.check_translation_status(),
            translator_api_base_url=self.translator.base_url,
            translator_checkpoint=self.translator.model,
        )


app = FastAPI(
    title="Voice Translate API",
    version="1.0.0",
    description="ASR + translation API built from voice_translate project modules.",
)

service: Optional[VoiceTranslateService] = None


@app.on_event("startup")
def startup_event() -> None:
    global service
    service = VoiceTranslateService(
        whisper_model=DEFAULT_WHISPER_MODEL,
        translator_api_base_url=DEFAULT_TRANSLATION_API_BASE_URL,
        translator_checkpoint=DEFAULT_TRANSLATION_CHECKPOINT,
    )


def get_service() -> VoiceTranslateService:
    if service is None:
        raise HTTPException(status_code=503, detail="Service is still starting")
    return service


async def persist_upload_to_temp(upload: UploadFile) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix and suffix not in SUPPORTED_AUDIO_SUFFIX:
        allowed = ", ".join(sorted(SUPPORTED_AUDIO_SUFFIX))
        raise HTTPException(status_code=415, detail=f"Only {allowed} files are supported")

    if not suffix:
        suffix = ".wav"

    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(data)
        return temp_file.name


@app.get("/", tags=["system"])
def root() -> Dict[str, str]:
    return {
        "name": "Voice Translate API",
        "docs": "/docs",
    }


@app.get("/v1/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    svc = get_service()
    return await run_in_threadpool(svc.health)


@app.post("/v1/translate", response_model=TranslateResponse, tags=["translate"])
async def translate_text(request: TranslateRequest) -> TranslateResponse:
    svc = get_service()
    translated = await run_in_threadpool(
        svc.translate,
        request.text,
        request.source_lang,
        request.target_lang,
    )
    if not translated:
        raise HTTPException(status_code=502, detail="Translation failed")
    return TranslateResponse(translated_text=translated)


@app.post("/v1/transcribe", response_model=TranscribeResponse, tags=["asr"])
async def transcribe_audio(file: UploadFile = File(...)) -> TranscribeResponse:
    svc = get_service()
    if not svc.whisper_loaded:
        raise HTTPException(status_code=503, detail="Whisper model unavailable")

    temp_path = await persist_upload_to_temp(file)
    try:
        text = await run_in_threadpool(svc.transcribe_file, temp_path)
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

    if not text:
        raise HTTPException(status_code=422, detail="No speech recognized")
    return TranscribeResponse(text=text)


@app.post(
    "/v1/transcribe-translate",
    response_model=TranscribeTranslateResponse,
    tags=["pipeline"],
)
async def transcribe_then_translate(
    file: UploadFile = File(...),
    source_lang: str = "english",
    target_lang: str = "chinese",
) -> TranscribeTranslateResponse:
    svc = get_service()
    if not svc.whisper_loaded:
        raise HTTPException(status_code=503, detail="Whisper model unavailable")

    temp_path = await persist_upload_to_temp(file)
    try:
        text = await run_in_threadpool(svc.transcribe_file, temp_path)
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass

    if not text:
        raise HTTPException(status_code=422, detail="No speech recognized")

    translated = await run_in_threadpool(svc.translate, text, source_lang, target_lang)
    if not translated:
        raise HTTPException(status_code=502, detail="Translation failed")

    return TranscribeTranslateResponse(text=text, translated_text=translated)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=False)
