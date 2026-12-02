import io
import wave

import noisereduce as nr
import numpy as np
import whisper

from src.config import Settings, setup_logger

logger = setup_logger(Settings.LOG_DIR / "helper.log", name="whisper.helpers.audio")


def decode_audio_bytes(audio_bytes: bytes, temp_wav_path: str) -> np.ndarray:
    if audio_bytes.startswith(b"RIFF") and b"WAVE" in audio_bytes[:16]:
        try:
            with io.BytesIO(audio_bytes) as bio:
                with wave.open(bio, "rb") as wf:
                    if wf.getnchannels() == 1 and wf.getframerate() == 16000 and wf.getsampwidth() == 2:
                        frames = wf.readframes(wf.getnframes())
                        return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception as e:
            logger.warning(f"Fast wave parsing skipped, falling back to whisper.load_audio: {e}")
    return whisper.load_audio(temp_wav_path)


def apply_noise_reduction(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    try:
        return nr.reduce_noise(
            y=audio,
            sr=sample_rate,
            stationary=True,
            prop_decrease=0.75,
        )
    except Exception as e:
        logger.error(f"Noise reduction failed: {e}")
        return audio


def save_pcm_wav(audio_data: np.ndarray, target_wav_path: str, sample_rate: int = 16000) -> None:
    int_data = np.clip(audio_data * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(target_wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int_data.tobytes())


def _find_silence_cut(segment: np.ndarray, min_offset: int, sample_rate: int) -> int | None:
    frame_len = max(1, int(0.05 * sample_rate))
    usable = (len(segment) // frame_len) * frame_len
    if usable < frame_len * 6:
        return None

    frames = segment[:usable].reshape(-1, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    speech_ref = float(np.percentile(rms, 75))
    silence_limit = max(speech_ref * 0.25, 0.005)

    start_frame = min_offset // frame_len
    search_rms = rms[start_frame:]
    smooth_len = 6
    if len(search_rms) < smooth_len:
        return None

    kernel = np.ones(smooth_len, dtype=np.float32) / smooth_len
    smoothed = np.convolve(search_rms, kernel, mode="valid")
    best_idx = int(np.argmin(smoothed))
    if float(smoothed[best_idx]) > silence_limit:
        return None

    center_frame = start_frame + best_idx + (smooth_len // 2)
    return center_frame * frame_len


def split_audio_on_silence(
    audio: np.ndarray,
    sample_rate: int = 16000,
    max_chunk_sec: float = 28.0,
    min_chunk_sec: float = 15.0,
    overlap_sec: float = 1.5,
) -> list[tuple[np.ndarray, bool]]:
    total_samples = len(audio)
    max_samples = max(1, int(max_chunk_sec * sample_rate))
    if total_samples <= max_samples:
        return [(audio, False)]

    min_samples = min(int(min_chunk_sec * sample_rate), max_samples - sample_rate)
    min_samples = max(sample_rate, min_samples)
    overlap_samples = min(int(overlap_sec * sample_rate), max_samples // 4)

    chunks: list[tuple[np.ndarray, bool]] = []
    start = 0
    overlapped_prev = False

    while start < total_samples:
        remaining = total_samples - start
        if remaining <= max_samples:
            chunks.append((audio[start:], overlapped_prev))
            break

        segment = audio[start : start + max_samples]
        cut_offset = _find_silence_cut(segment, min_samples, sample_rate)
        if cut_offset is not None and cut_offset > 0:
            cut_pos = start + cut_offset
            chunks.append((audio[start:cut_pos], overlapped_prev))
            start = cut_pos
            overlapped_prev = False
        else:
            cut_pos = start + max_samples
            chunks.append((audio[start:cut_pos], overlapped_prev))
            start = cut_pos - overlap_samples
            overlapped_prev = True

    return chunks


def merge_chunk_texts(parts: list[tuple[str, bool]], max_overlap_words: int = 8) -> str:
    merged: list[str] = []
    for raw_text, has_overlap in parts:
        words = raw_text.strip().split()
        if not words:
            continue
        if has_overlap and merged:
            limit = min(max_overlap_words, len(merged), len(words))
            matched = 0
            for k in range(limit, 0, -1):
                if merged[-k:] == words[:k]:
                    matched = k
                    break
            merged.extend(words[matched:])
        else:
            merged.extend(words)
    return " ".join(merged)
