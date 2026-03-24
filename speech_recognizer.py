import wave

import numpy as np


class SpeechRecognizer:
    def __init__(self, model_size="base"):
        self.model_size = model_size
        self.language = "en" if model_size.endswith(".en") else None
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            import whisper

            self.model = whisper.load_model(self.model_size)
            print(f"Whisper model loaded: {self.model_size}")
        except ImportError:
            print("Whisper is not installed.")
            self.model = None
        except Exception as exc:
            print(f"Failed to load Whisper model: {exc}")
            self.model = None

    def _resample(self, audio, orig_sr, target_sr):
        if len(audio) == 0 or orig_sr == target_sr:
            return audio.astype(np.float32, copy=False)

        duration = len(audio) / float(orig_sr)
        target_length = int(duration * target_sr)
        if target_length <= 0:
            return np.array([], dtype=np.float32)

        source_idx = np.arange(len(audio), dtype=np.float64)
        target_idx = np.linspace(0, len(audio) - 1, target_length, dtype=np.float64)
        return np.interp(target_idx, source_idx, audio).astype(np.float32)

    def _load_audio_file(self, file_path, target_sr=16000):
        try:
            with wave.open(file_path, "rb") as wf:
                channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()
                audio_data = wf.readframes(n_frames)

            dtype_map = {1: np.int8, 2: np.int16, 4: np.int32}
            dtype = dtype_map.get(sample_width, np.int16)
            audio = np.frombuffer(audio_data, dtype=dtype).astype(np.float32)

            if channels > 1:
                audio = audio.reshape(-1, channels).mean(axis=1)

            scale = float(np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer) else 1.0
            if scale > 0:
                audio /= scale

            audio = np.clip(audio, -1.0, 1.0)

            if framerate != target_sr:
                audio = self._resample(audio, framerate, target_sr)

            return audio.astype(np.float32, copy=False)
        except Exception as exc:
            print(f"Audio load error: {exc}")
            return None

    def recognize_from_file(self, audio_file):
        if self.model is None:
            return None

        try:
            import torch

            audio = self._load_audio_file(audio_file, target_sr=16000)
            if audio is None or len(audio) == 0:
                return None

            options = {
                "task": "transcribe",
                "temperature": 0.0,
                "fp16": torch.cuda.is_available(),
                "condition_on_previous_text": False,
            }
            if self.language:
                options["language"] = self.language
            result = self.model.transcribe(audio, **options)
            text = (result or {}).get("text", "")
            return text.strip() if text else None
        except Exception as exc:
            print(f"Whisper recognition error: {exc}")
            return None

    def recognize_from_audio(self, audio_data, sample_rate=16000):
        if self.model is None:
            return None
        if audio_data is None or len(audio_data) == 0:
            return None

        try:
            import torch

            audio = np.asarray(audio_data, dtype=np.float32)
            if sample_rate != 16000:
                audio = self._resample(audio, sample_rate, 16000)
            audio = np.clip(audio, -1.0, 1.0)

            options = {
                "task": "transcribe",
                "temperature": 0.0,
                "fp16": torch.cuda.is_available(),
                "condition_on_previous_text": False,
            }
            if self.language:
                options["language"] = self.language
            result = self.model.transcribe(audio, **options)
            text = (result or {}).get("text", "")
            return text.strip() if text else None
        except Exception as exc:
            print(f"Recognition error: {exc}")
            return None
