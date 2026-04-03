import re
import sys
import time
from collections import deque
from difflib import SequenceMatcher

import numpy as np
from PyQt5.QtCore import QPoint, QThread, Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication, QFrame, QLabel, QMainWindow, QVBoxLayout, QWidget

from audio_capture import AudioCapture
from translator import Translator


class RecognitionThread(QThread):
    result_signal = pyqtSignal(str, str)
    error_signal = pyqtSignal(str)

    def __init__(self, audio_capture, translator, recognizer):
        super().__init__()
        self.audio_capture = audio_capture
        self.translator = translator
        self.recognizer = recognizer
        self.running = False

        self.target_sample_rate = 16000
        self.infer_interval_sec = 0.45
        self.translate_min_interval_sec = 1.4
        self.min_infer_audio_sec = 0.9
        self.max_buffer_sec = 6.0
        self.infer_window_sec = 3.8
        self.speech_rms_threshold = 0.002
        self.silence_commit_sec = 1.0
        self.silence_reset_sec = 2.6
        self.min_translate_chars = 12
        self.long_translate_chars = 36
        self.candidate_similarity_threshold = 0.88
        self.pending_similarity_threshold = 0.90

        self.audio_chunks = deque()
        self.total_samples = 0
        self.last_infer_ts = 0.0
        self.last_translate_ts = 0.0
        self.last_asr_norm = ""
        self.last_translated_norm = ""
        self.last_audio_ts = 0.0
        self.last_volume_log_ts = 0.0
        self.last_no_audio_warn_ts = 0.0
        self.last_speech_ts = 0.0
        self.last_silence_flush_ts = 0.0
        self.last_frame_rms = 0.0
        self.candidate_norm = ""
        self.candidate_hits = 0
        self.candidate_text = ""
        self.pending_text = ""
        self.pending_norm = ""
        self.pending_updated_ts = 0.0

    def run(self):
        self.running = True
        if not self.audio_capture.start_capture():
            self.error_signal.emit("Failed to start audio capture.")
            return

        self.last_infer_ts = time.time()
        self.last_speech_ts = self.last_infer_ts

        try:
            while self.running:
                now = time.time()
                audio_data = self.audio_capture.get_audio_data()
                if audio_data is not None and len(audio_data) > 0:
                    audio_data = audio_data.astype(np.float32, copy=False)
                    self._append_audio_chunk(audio_data)
                    self.last_audio_ts = now
                    self.last_frame_rms = float(np.sqrt(np.mean(np.square(audio_data))))
                    if self.last_frame_rms >= self.speech_rms_threshold * 0.6:
                        self.last_speech_ts = now

                    if now - self.last_volume_log_ts >= 1.0:
                        peak = float(np.max(np.abs(audio_data)))
                        print(
                            f"Volume: peak={peak:.4f}, rms={self.last_frame_rms:.4f}, samples={self.total_samples}",
                            flush=True,
                        )
                        self.last_volume_log_ts = now
                elif now - self.last_no_audio_warn_ts >= 3.0 and now - self.last_audio_ts >= 3.0:
                    warn_msg = "No audio frames received in the last 3s."
                    print(warn_msg, flush=True)
                    self.error_signal.emit(warn_msg)
                    self.last_no_audio_warn_ts = now

                if now - self.last_infer_ts >= self.infer_interval_sec:
                    self._run_live_inference(now)
                    self.last_infer_ts = now

                self._handle_silence(now)
                self.msleep(40)
        finally:
            self.audio_capture.stop_capture()

    def _append_audio_chunk(self, audio_data):
        self.audio_chunks.append(audio_data)
        self.total_samples += len(audio_data)

        max_samples = int(self.max_buffer_sec * self.audio_capture.native_sample_rate)
        while self.total_samples > max_samples and self.audio_chunks:
            old = self.audio_chunks.popleft()
            self.total_samples -= len(old)

    def _resample_audio(self, audio, src_rate, dst_rate):
        if len(audio) == 0:
            return np.array([], dtype=np.float32)
        if src_rate == dst_rate:
            return audio.astype(np.float32, copy=False)

        duration = len(audio) / float(src_rate)
        target_length = int(duration * dst_rate)
        if target_length <= 0:
            return np.array([], dtype=np.float32)

        source_idx = np.arange(len(audio), dtype=np.float64)
        target_idx = np.linspace(0, len(audio) - 1, target_length, dtype=np.float64)
        return np.interp(target_idx, source_idx, audio).astype(np.float32)

    def _normalize_text(self, text):
        normalized = re.sub(r"\s+", " ", text.lower()).strip()
        return normalized.strip(".,!?;:")

    def _text_similarity(self, text_a, text_b):
        if not text_a or not text_b:
            return 0.0
        return SequenceMatcher(None, text_a, text_b).ratio()

    def _is_sentence_boundary(self, text):
        if not text:
            return False
        return bool(re.search(r"[.!?。！？]$", text.strip()))

    def _is_redundant_translation(self, asr_norm):
        if not asr_norm:
            return True
        if asr_norm == self.last_translated_norm:
            return True
        if not self.last_translated_norm:
            return False
        if (
            len(asr_norm) >= self.min_translate_chars
            and asr_norm in self.last_translated_norm
        ):
            return True
        if (
            len(self.last_translated_norm) >= self.min_translate_chars
            and self.last_translated_norm in asr_norm
        ):
            return True
        return self._text_similarity(asr_norm, self.last_translated_norm) >= 0.93

    def _reset_pending(self):
        self.pending_text = ""
        self.pending_norm = ""
        self.pending_updated_ts = 0.0

    def _refresh_pending_candidate(self, asr_text, asr_norm, now_ts):
        if not self.pending_norm:
            self.pending_text = asr_text
            self.pending_norm = asr_norm
            self.pending_updated_ts = now_ts
            return

        overlap_like = (
            asr_norm.startswith(self.pending_norm)
            or self.pending_norm.startswith(asr_norm)
            or self._text_similarity(asr_norm, self.pending_norm) >= self.pending_similarity_threshold
        )

        if overlap_like:
            if len(asr_norm) >= len(self.pending_norm):
                self.pending_text = asr_text
                self.pending_norm = asr_norm
                self.pending_updated_ts = now_ts
            return

        if self._is_sentence_boundary(self.pending_text):
            self._translate_pending(now_ts, trigger="rollover")

        self.pending_text = asr_text
        self.pending_norm = asr_norm
        self.pending_updated_ts = now_ts

    def _should_translate_now(self, now_ts):
        if not self.pending_norm:
            return False
        if (now_ts - self.last_translate_ts) < self.translate_min_interval_sec:
            return False
        if self._is_redundant_translation(self.pending_norm):
            self._reset_pending()
            return False

        ends_with_punc = self._is_sentence_boundary(self.pending_text)
        stable_ok = self.candidate_hits >= 2
        long_ok = len(self.pending_norm) >= self.long_translate_chars and self.candidate_hits >= 1
        first_round = self.last_translated_norm == "" and len(self.pending_norm) >= self.min_translate_chars
        return ends_with_punc or stable_ok or long_ok or first_round

    def _translate_pending(self, now_ts, trigger):
        if not self.pending_norm or not self.pending_text:
            return False
        if (now_ts - self.last_translate_ts) < self.translate_min_interval_sec:
            return False
        if self._is_redundant_translation(self.pending_norm):
            self._reset_pending()
            return False
        if trigger == "silence" and len(self.pending_norm) < self.min_translate_chars:
            return False
        if trigger == "speech" and (not self._is_sentence_boundary(self.pending_text)) and len(self.pending_norm) < self.min_translate_chars:
            return False

        text_to_translate = self.pending_text.strip()
        if not text_to_translate:
            return False

        self.result_signal.emit("translated_live", "Translating...")
        translated = ""
        last_emit_ts = 0.0
        for partial in self.translator.translate_stream(text_to_translate):
            if not self.running:
                break
            if not partial:
                continue
            translated = partial.strip()
            emit_ts = time.time()
            if translated and (emit_ts - last_emit_ts >= 0.10):
                self.result_signal.emit("translated_live", translated)
                last_emit_ts = emit_ts

        if translated:
            print(f"ZH: {translated[:160]}", flush=True)
            self.result_signal.emit("translated_live", translated)
            self.last_translated_norm = self.pending_norm
            self.last_translate_ts = now_ts
            self.candidate_hits = 0
            self.candidate_norm = ""
            self.candidate_text = ""
            self._reset_pending()
            return True

        self.result_signal.emit("translated_live", "[No translation result]")
        return False

    def _handle_silence(self, now_ts):
        if self.last_speech_ts <= 0:
            return
        silence_sec = now_ts - self.last_speech_ts
        if (
            silence_sec >= self.silence_commit_sec
            and self.pending_norm
            and (now_ts - self.last_silence_flush_ts) >= self.translate_min_interval_sec
        ):
            self._translate_pending(now_ts, trigger="silence")
            self.last_silence_flush_ts = now_ts

        if silence_sec >= self.silence_reset_sec:
            self.candidate_norm = ""
            self.candidate_hits = 0
            self.candidate_text = ""
            if self.pending_norm and len(self.pending_norm) < self.min_translate_chars:
                self._reset_pending()

    def _run_live_inference(self, now_ts):
        if not self.audio_chunks or self.total_samples <= 0:
            return

        if not (self.recognizer and getattr(self.recognizer, "model", None)):
            self.error_signal.emit("Whisper model unavailable.")
            self.running = False
            return

        try:
            merged_audio = np.concatenate(list(self.audio_chunks))
            src_sr = int(getattr(self.audio_capture, "native_sample_rate", 48000))
            audio_16k = self._resample_audio(merged_audio, src_sr, self.target_sample_rate)

            if len(audio_16k) <= int(self.min_infer_audio_sec * self.target_sample_rate):
                return

            infer_samples = int(self.infer_window_sec * self.target_sample_rate)
            if len(audio_16k) > infer_samples:
                audio_16k = audio_16k[-infer_samples:]

            audio_16k = np.clip(audio_16k, -1.0, 1.0)
            rms = float(np.sqrt(np.mean(np.square(audio_16k))))
            if rms < self.speech_rms_threshold:
                return

            asr_text = self.recognizer.recognize_from_audio(audio_16k, sample_rate=self.target_sample_rate)
            if not asr_text:
                return

            asr_text = asr_text.strip()
            print(f"ASR: {asr_text[:160]}", flush=True)
            asr_norm = self._normalize_text(asr_text)
            if not asr_norm or asr_norm == self.last_asr_norm:
                return

            candidate_similar = (
                asr_norm == self.candidate_norm
                or asr_norm.startswith(self.candidate_norm)
                or self.candidate_norm.startswith(asr_norm)
                or self._text_similarity(asr_norm, self.candidate_norm) >= self.candidate_similarity_threshold
            )
            if self.candidate_norm and candidate_similar:
                self.candidate_hits += 1
                if len(asr_norm) >= len(self.candidate_norm):
                    self.candidate_norm = asr_norm
                    self.candidate_text = asr_text
            else:
                self.candidate_norm = asr_norm
                self.candidate_text = asr_text
                self.candidate_hits = 1

            self.last_asr_norm = asr_norm
            self.result_signal.emit("original_live", asr_text)
            self._refresh_pending_candidate(asr_text, asr_norm, now_ts)
            if self._should_translate_now(now_ts):
                self._translate_pending(now_ts, trigger="speech")
        except Exception as exc:
            self.error_signal.emit(f"Live recognition error: {exc}")

    def stop(self):
        self.running = False
        if not self.wait(1200):
            self.terminate()
            self.wait(500)


class SubtitleOverlay(QMainWindow):
    def __init__(self):
        super().__init__()

        self.audio_capture = AudioCapture()
        self.translator = Translator()
        self.recognizer = self._init_recognizer()
        self.recognition_thread = None
        self.translator_online = False

        self.current_original = "Listening..."
        self.current_translated = "Waiting for translation..."
        self._drag_offset = QPoint()
        self._dragging = False
        self._shutting_down = False

        self._init_ui()
        self._position_window()
        self._start_recognition()

    def _init_recognizer(self):
        try:
            from speech_recognizer import SpeechRecognizer

            for model_name in ("tiny.en", "base"):
                recognizer = SpeechRecognizer(model_name)
                if recognizer and recognizer.model:
                    print(f"Whisper model loaded: {model_name}")
                    return recognizer
            print("Whisper model failed to load.")
            return None
        except Exception as exc:
            print(f"Recognizer init failed: {exc}")
            return None

    def _init_ui(self):
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFixedSize(980, 180)
        self.setFocusPolicy(Qt.StrongFocus)

        root = QWidget(self)
        root.setStyleSheet("background: transparent;")
        self.setCentralWidget(root)

        outer_layout = QVBoxLayout(root)
        outer_layout.setContentsMargins(12, 12, 12, 12)
        outer_layout.setSpacing(0)

        self.subtitle_frame = QFrame()
        self.subtitle_frame.setStyleSheet(
            "QFrame {"
            "background-color: rgba(0, 0, 0, 120);"
            "border: 1px solid rgba(255, 255, 255, 70);"
            "border-radius: 16px;"
            "}"
        )

        frame_layout = QVBoxLayout(self.subtitle_frame)
        frame_layout.setContentsMargins(30, 16, 30, 16)
        frame_layout.setSpacing(6)

        self.en_label = QLabel("Listening...")
        self.en_label.setWordWrap(True)
        self.en_label.setAlignment(Qt.AlignCenter)
        self.en_label.setFont(QFont("Segoe UI", 24, QFont.Bold))
        self.en_label.setStyleSheet("color: #FFFFFF;")

        self.zh_label = QLabel("Waiting for translation...")
        self.zh_label.setWordWrap(True)
        self.zh_label.setAlignment(Qt.AlignCenter)
        self.zh_label.setFont(QFont("Microsoft YaHei", 24, QFont.Bold))
        self.zh_label.setStyleSheet("color: #FFFFFF;")

        frame_layout.addWidget(self.en_label)
        frame_layout.addWidget(self.zh_label)

        outer_layout.addWidget(self.subtitle_frame)

    def _position_window(self):
        screen = QApplication.primaryScreen()
        if not screen:
            return
        geo = screen.availableGeometry()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + int(geo.height() * 0.78)
        self.move(x, y)

    def _start_recognition(self):
        if not (self.recognizer and getattr(self.recognizer, "model", None)):
            self.en_label.setText("Whisper model unavailable")
            self.zh_label.setText("Whisper model unavailable")
            return

        self.translator_online = self.translator.check_translation_status()
        if not self.translator_online:
            self.zh_label.setText("Transformer API offline, English subtitle only")

        self.recognition_thread = RecognitionThread(
            self.audio_capture, self.translator, self.recognizer
        )
        self.recognition_thread.result_signal.connect(self._on_result)
        self.recognition_thread.error_signal.connect(self._on_error)
        self.recognition_thread.start()

    def showEvent(self, event):
        super().showEvent(event)
        self.activateWindow()
        self.raise_()
        self.setFocus(Qt.ActiveWindowFocusReason)

    def _on_result(self, label, text):
        if label == "original_live":
            self.current_original = text.strip()
            self.en_label.setText(self.current_original or " ")
        elif label == "translated_live":
            self.current_translated = text.strip()
            self.zh_label.setText(self.current_translated or " ")

    def _on_error(self, error):
        print(error, flush=True)
        self.en_label.setText("Error")
        self.zh_label.setText(error)

    def _shutdown(self):
        if self._shutting_down:
            return
        self._shutting_down = True

        if self.recognition_thread:
            self.recognition_thread.stop()
            self.recognition_thread = None
        self.audio_capture.stop_capture()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.activateWindow()
            self.setFocus(Qt.MouseFocusReason)
            self._dragging = True
            self._drag_offset = event.globalPos() - self.frameGeometry().topLeft()
            event.accept()
        elif event.button() == Qt.RightButton:
            self._shutdown()
            QApplication.instance().quit()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging and event.buttons() & Qt.LeftButton:
            self.move(event.globalPos() - self._drag_offset)
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dragging = False
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self._shutdown()
            QApplication.instance().quit()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self._shutdown()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SubtitleOverlay()
    window.show()
    sys.exit(app.exec_())
