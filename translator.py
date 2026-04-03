import os
from typing import Generator, Optional

import requests


class Translator:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None):
        default_base_url = os.getenv("VOICE_TRANSLATION_API_BASE_URL", "http://127.0.0.1:9000")
        default_model = os.getenv("VOICE_TRANSFORMER_CHECKPOINT", "translation_engine/assets/checkpoints/best.pt")

        self.base_url = (base_url or default_base_url).rstrip("/")
        self.model = model or default_model
        self.timeout_sec = float(os.getenv("VOICE_TRANSLATION_API_TIMEOUT_SEC", "20"))
        self._session: Optional[requests.Session] = None

    def _get_session(self) -> requests.Session:
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update({"Content-Type": "application/json"})
        return self._session

    def _translate_non_stream(self, text: str, source_lang: str = "english", target_lang: str = "chinese") -> Optional[str]:
        session = self._get_session()
        response = session.post(
            f"{self.base_url}/v1/translate",
            json={
                "text": text,
                "source_lang": source_lang,
                "target_lang": target_lang,
            },
            timeout=self.timeout_sec,
        )
        if response.status_code != 200:
            return None
        translated = (response.json().get("translated_text") or "").strip()
        return translated or None

    def translate_stream(
        self,
        text: str,
        source_lang: str = "english",
        target_lang: str = "chinese",
    ) -> Generator[str, None, None]:
        if not text or not text.strip():
            return

        try:
            translated = self._translate_non_stream(text, source_lang=source_lang, target_lang=target_lang)
            if translated:
                yield translated
                return
            fallback = self._fallback_translate(text)
            if fallback:
                yield fallback
        except requests.exceptions.ConnectionError:
            print("Cannot connect to Transformer API.", flush=True)
            fallback = self._fallback_translate(text)
            if fallback:
                yield fallback
        except Exception as exc:
            print(f"Translation stream error: {exc}", flush=True)
            fallback = self._fallback_translate(text)
            if fallback:
                yield fallback

    def translate(self, text: str, source_lang: str = "english", target_lang: str = "chinese") -> Optional[str]:
        if not text or not text.strip():
            return None

        final_text = None
        for partial in self.translate_stream(text, source_lang=source_lang, target_lang=target_lang):
            final_text = partial
        return final_text.strip() if final_text else None

    def _fallback_translate(self, text: str) -> Optional[str]:
        try:
            from deep_translator import GoogleTranslator

            translator = GoogleTranslator(source="en", target="zh-CN")
            return translator.translate(text)
        except Exception as exc:
            print(f"Fallback translate failed: {exc}", flush=True)
            return None

    def check_translation_status(self) -> bool:
        try:
            session = self._get_session()
            response = session.get(f"{self.base_url}/v1/health", timeout=6)
            if response.status_code != 200:
                return False
            payload = response.json()
            ready = bool(payload.get("ready", False))
            if ready:
                checkpoint = payload.get("checkpoint")
                if checkpoint:
                    self.model = checkpoint
                print(
                    f"Transformer API connected, checkpoint={self.model}, device={payload.get('device', 'unknown')}",
                    flush=True,
                )
            return ready
        except Exception as exc:
            print(f"Transformer API connection failed: {exc}", flush=True)
            return False

    def check_ollama_status(self) -> bool:
        # Keep compatibility with existing callers.
        return self.check_translation_status()

    def translate_batch(self, texts):
        if not texts:
            return []
        return [self.translate(t) for t in texts]
