import logging
import os
import sys
import threading


class Config:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        self._init_logging()
        self._load_config()

    def _init_logging(self):
        self.logger = logging.getLogger("voice_translate")
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setLevel(logging.DEBUG)
            fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
            handler.setFormatter(fmt)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.DEBUG)

    def _load_config(self):
        self.audio = AudioConfig()
        self.asr = ASRConfig()
        self.translate = TranslateConfig()
        self.ui = UIConfig()


class AudioConfig:
    def __init__(self):
        self.sample_rate = 16000
        self.chunk_size = 4096
        self.native_sample_rate = 48000
        self.max_queue_size = 120


class ASRConfig:
    def __init__(self):
        self.model_size = "base"
        self.infer_interval_sec = 0.45
        self.translate_min_interval_sec = 1.4
        self.min_infer_audio_sec = 0.9
        self.max_buffer_sec = 6.0
        self.infer_window_sec = 3.8
        self.speech_rms_threshold = 0.002


class TranslateConfig:
    def __init__(self):
        self.base_url = "http://127.0.0.1:9000"
        self.model = "translation_engine/assets/checkpoints/best.pt"
        self.num_predict = 500
        self.temperature = 0.2
        self.stream_interval_sec = 0.10
        self.check_interval_sec = 30.0


class UIConfig:
    def __init__(self):
        self.window_width = 980
        self.window_height = 180
        self.font_size = 24
        self.bg_color = "rgba(0, 0, 0, 120)"
        self.text_color = "#FFFFFF"
        self.border_color = "rgba(255, 255, 255, 70)"
        self.border_radius = 16


def get_logger(name=None):
    cfg = Config()
    if name:
        return logging.getLogger(f"voice_translate.{name}")
    return cfg.logger


config = Config()
