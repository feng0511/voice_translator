import numpy as np


def resample_audio(audio, src_rate, dst_rate):
    if audio is None or len(audio) == 0:
        return np.array([], dtype=np.float32)
    if src_rate == dst_rate:
        return np.asarray(audio, dtype=np.float32)

    duration = len(audio) / float(src_rate)
    target_length = int(duration * dst_rate)
    if target_length <= 0:
        return np.array([], dtype=np.float32)

    source_idx = np.arange(len(audio), dtype=np.float64)
    target_idx = np.linspace(0, len(audio) - 1, target_length, dtype=np.float64)
    return np.interp(target_idx, source_idx, audio).astype(np.float32)