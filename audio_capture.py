import queue
import threading
import time
import warnings

import numpy as np


class AudioCapture:
    def __init__(self, sample_rate=16000, chunk_size=4096):
        self.target_sample_rate = sample_rate
        self.native_sample_rate = 48000
        self.chunk_size = chunk_size
        self.recording = False
        self.audio_queue = queue.Queue()
        self.capture_thread = None
        self.backend = None

        self._sounddevice = None
        self._device_id = None
        self._device_name = ""

        self._speaker = None
        self._loopback_mic = None

    def start_capture(self):
        if self.recording:
            return False

        # Prefer system loopback backend first. This is the most reliable
        # way to capture "what you hear" on Windows.
        if self._start_soundcard_loopback():
            return True
        return self._start_sounddevice_input()

    def _start_soundcard_loopback(self):
        try:
            import soundcard as sc
            try:
                from soundcard.mediafoundation import SoundcardRuntimeWarning

                # Non-fatal warning that can spam the terminal on some drivers.
                warnings.filterwarnings("ignore", category=SoundcardRuntimeWarning)
            except Exception:
                pass

            speakers = sc.all_speakers()
            if not speakers:
                print("[soundcard] no speaker found.", flush=True)
                return False

            speaker = sc.default_speaker() if sc.default_speaker() else speakers[0]
            mic = sc.get_microphone(id=str(speaker.id), include_loopback=True)
            if mic is None:
                print("[soundcard] failed to create loopback microphone.", flush=True)
                return False

            # Probe first; if probe fails, backend is unusable on this machine.
            try:
                with mic.recorder(samplerate=48000, channels=1) as rec:
                    test = rec.record(numframes=512)
                    if test is None:
                        print("[soundcard] probe returned None.", flush=True)
                        return False
            except Exception as exc:
                print(f"[soundcard] loopback probe failed: {exc}", flush=True)
                return False

            self.backend = "soundcard"
            self._speaker = speaker
            self._loopback_mic = mic
            self.native_sample_rate = 48000
            self.recording = True

            print(
                f"[soundcard] selected loopback speaker: {speaker.name}, samplerate={self.native_sample_rate}Hz",
                flush=True,
            )

            self.capture_thread = threading.Thread(target=self._capture_loop_soundcard, daemon=True)
            self.capture_thread.start()
            return True
        except Exception as exc:
            print(f"[soundcard] init error: {exc}", flush=True)
            return False

    def _capture_loop_soundcard(self):
        try:
            with self._loopback_mic.recorder(
                samplerate=self.native_sample_rate,
                channels=1,
            ) as rec:
                print("[soundcard] loopback stream active.", flush=True)
                while self.recording:
                    data = rec.record(numframes=self.chunk_size)
                    if data is None or len(data) == 0:
                        time.sleep(0.01)
                        continue

                    if data.ndim > 1:
                        mono = np.mean(data, axis=1)
                    else:
                        mono = data
                    mono = mono.astype(np.float32, copy=False)
                    self._push_queue(mono)
        except Exception as exc:
            print(f"[soundcard] capture loop error: {exc}", flush=True)
            self.recording = False

    def _device_score(self, name, max_input_channels, default_sr):
        if max_input_channels <= 0:
            return -9999

        n = (name or "").lower()
        score = 0
        speaker_tokens = ["speaker", "speakers", "loopback", "stereo mix", "扬声器", "立体声混音"]
        mic_tokens = ["mic", "microphone", "array", "麦克风", "mic input"]

        for token in speaker_tokens:
            if token in n:
                score += 120
        for token in mic_tokens:
            if token in n:
                score -= 220
        if "realtek" in n:
            score += 40
        if abs(float(default_sr) - 48000.0) < 10:
            score += 20
        return score

    def _start_sounddevice_input(self):
        try:
            import sounddevice as sd

            self._sounddevice = sd
            print("[sounddevice] fallback mode. Enumerating devices...", flush=True)

            devices = sd.query_devices()
            if isinstance(devices, dict):
                devices = [devices]

            candidates = []
            for i, dev in enumerate(devices):
                name = dev.get("name", "Unknown")
                in_ch = int(dev.get("max_input_channels", 0))
                out_ch = int(dev.get("max_output_channels", 0))
                sr = float(dev.get("default_samplerate", 48000))
                score = self._device_score(name, in_ch, sr)
                print(f"[{i:02d}] {name} | in:{in_ch} out:{out_ch} sr:{int(sr)} score:{score}", flush=True)
                if in_ch > 0:
                    candidates.append((score, i, name, sr))

            if not candidates:
                print("[sounddevice] no input-capable device found.", flush=True)
                return False

            candidates.sort(key=lambda x: x[0], reverse=True)
            selected = None
            for score, idx, name, sr in candidates:
                for test_sr in [48000, int(sr), 44100]:
                    try:
                        sd.check_input_settings(device=idx, channels=1, samplerate=test_sr)
                        selected = (idx, name, test_sr, score)
                        break
                    except Exception:
                        continue
                if selected:
                    break

            if selected is None:
                print("[sounddevice] unable to open any candidate input device.", flush=True)
                return False

            self._device_id, self._device_name, self.native_sample_rate, score = selected
            self.backend = "sounddevice"
            self.recording = True
            print(
                f"[sounddevice] selected device [{self._device_id}] {self._device_name}, samplerate={self.native_sample_rate}Hz, score={score}",
                flush=True,
            )

            self.capture_thread = threading.Thread(target=self._capture_loop_sounddevice, daemon=True)
            self.capture_thread.start()
            return True
        except Exception as exc:
            print(f"[sounddevice] init error: {exc}", flush=True)
            return False

    def _capture_loop_sounddevice(self):
        sd = self._sounddevice

        def callback(indata, frames, time_info, status):
            if status:
                print(f"[sounddevice] InputStream status: {status}", flush=True)
            if indata is None or len(indata) == 0:
                return
            if indata.ndim > 1:
                data = np.mean(indata, axis=1)
            else:
                data = indata.flatten()
            data = data.astype(np.float32, copy=False)
            self._push_queue(data)

        try:
            print(
                f"[sounddevice] starting capture: {self._device_name}, samplerate={self.native_sample_rate}Hz",
                flush=True,
            )
            with sd.InputStream(
                device=self._device_id,
                channels=1,
                samplerate=self.native_sample_rate,
                blocksize=self.chunk_size,
                callback=callback,
                dtype="float32",
            ):
                print("[sounddevice] stream active.", flush=True)
                while self.recording:
                    time.sleep(0.1)
        except Exception as exc:
            print(f"[sounddevice] capture loop error: {exc}", flush=True)
            self.recording = False

    def _push_queue(self, mono_data):
        while self.audio_queue.qsize() > 120:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
        self.audio_queue.put(mono_data)

    def stop_capture(self):
        self.recording = False
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)

    def get_audio_data(self):
        audio_chunks = []
        while not self.audio_queue.empty():
            try:
                audio_chunks.append(self.audio_queue.get_nowait())
            except queue.Empty:
                break

        if audio_chunks:
            return np.concatenate(audio_chunks)
        return None

    def clear_queue(self):
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
