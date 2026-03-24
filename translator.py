import json

import requests


class Translator:
    def __init__(self, base_url="http://localhost:11434", model="llama3.2"):
        self.base_url = base_url
        self.model = model
        self.num_predict = 500
        self.temperature = 0.2
        self._session = None

    def _get_session(self):
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update({"Content-Type": "application/json"})
        return self._session

    def _build_prompt(self, text, source_lang="english", target_lang="chinese"):
        return (
            f"Translate the following {source_lang} text to {target_lang}.\n"
            "Only output the translated text, nothing else.\n\n"
            f"{source_lang}: {text}\n"
            f"{target_lang}:"
        )

    def _request_payload(self, prompt, stream):
        return {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
        }

    def _translate_non_stream(self, text, source_lang="english", target_lang="chinese"):
        prompt = self._build_prompt(text, source_lang=source_lang, target_lang=target_lang)
        session = self._get_session()
        response = session.post(
            f"{self.base_url}/api/generate",
            json=self._request_payload(prompt, stream=False),
            timeout=20,
        )
        if response.status_code != 200:
            return None
        return (response.json().get("response") or "").strip() or None

    def translate_stream(self, text, source_lang="english", target_lang="chinese"):
        if not text or not text.strip():
            return

        prompt = self._build_prompt(text, source_lang=source_lang, target_lang=target_lang)
        print(f"Translate(stream) model={self.model}, text='{text[:60]}...'", flush=True)

        try:
            session = self._get_session()
            response = session.post(
                f"{self.base_url}/api/generate",
                json=self._request_payload(prompt, stream=True),
                timeout=(8, 40),
                stream=True,
            )
            if response.status_code != 200:
                print(f"Ollama stream request failed: {response.status_code}", flush=True)
                fallback = self._fallback_translate(text)
                if fallback:
                    yield fallback
                return

            translated = ""
            chunk_count = 0
            for raw_line in response.iter_lines(decode_unicode=True):
                if raw_line is None:
                    continue
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    packet = json.loads(line)
                except json.JSONDecodeError:
                    continue

                chunk = packet.get("response", "")
                if chunk:
                    chunk_count += 1
                    translated += chunk
                    yield translated

                if packet.get("done", False):
                    break

            # If stream connection succeeds but no chunks arrive, fallback once.
            if chunk_count == 0:
                non_stream = self._translate_non_stream(text, source_lang=source_lang, target_lang=target_lang)
                if non_stream:
                    yield non_stream
        except requests.exceptions.ConnectionError:
            print("Cannot connect to Ollama.", flush=True)
            fallback = self._fallback_translate(text)
            if fallback:
                yield fallback
        except Exception as exc:
            print(f"Translation stream error: {exc}", flush=True)
            try:
                fallback = self._translate_non_stream(
                    text, source_lang=source_lang, target_lang=target_lang
                )
            except Exception:
                fallback = None
            if not fallback:
                fallback = self._fallback_translate(text)
            if fallback:
                yield fallback

    def translate(self, text, source_lang="english", target_lang="chinese"):
        if not text or not text.strip():
            return None

        final_text = None
        for partial in self.translate_stream(text, source_lang=source_lang, target_lang=target_lang):
            final_text = partial
        return final_text.strip() if final_text else None

    def _fallback_translate(self, text):
        try:
            from deep_translator import GoogleTranslator

            translator = GoogleTranslator(source="en", target="zh-CN")
            return translator.translate(text)
        except Exception as exc:
            print(f"Fallback translate failed: {exc}", flush=True)
            return None

    def check_ollama_status(self):
        try:
            session = self._get_session()
            response = session.get(f"{self.base_url}/api/tags", timeout=6)
            if response.status_code == 200:
                models = response.json().get("models", [])
                print(f"Ollama connected, models: {[m['name'] for m in models]}", flush=True)
                return True
        except Exception as exc:
            print(f"Ollama connection failed: {exc}", flush=True)
        return False

    def translate_batch(self, texts):
        if not texts:
            return []
        return [self.translate(t) for t in texts]
