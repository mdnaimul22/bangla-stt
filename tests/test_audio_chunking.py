import numpy as np

from src.helpers.audio import merge_chunk_texts, split_audio_on_silence


def _tone(seconds: float, sample_rate: int = 16000, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate
    return (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def _silence(seconds: float, sample_rate: int = 16000) -> np.ndarray:
    return np.zeros(int(seconds * sample_rate), dtype=np.float32)


def test_short_audio_not_split():
    audio = _tone(10.0)
    chunks = split_audio_on_silence(audio, sample_rate=16000, max_chunk_sec=28.0)
    assert len(chunks) == 1
    assert len(chunks[0][0]) == len(audio)
    assert chunks[0][1] is False


def test_long_audio_splits_at_silence_pauses():
    sr = 16000
    audio = np.concatenate([
        _tone(22.0, sr),
        _silence(0.6, sr),
        _tone(23.0, sr),
        _silence(0.6, sr),
        _tone(20.0, sr),
    ])
    chunks = split_audio_on_silence(audio, sample_rate=sr, max_chunk_sec=28.0, min_chunk_sec=15.0)
    assert len(chunks) == 3
    assert all(not overlapped for _, overlapped in chunks)
    assert sum(len(c) for c, _ in chunks) == len(audio)
    first_cut_sec = len(chunks[0][0]) / sr
    assert 22.0 <= first_cut_sec <= 22.6


def test_continuous_nonstop_speech_uses_overlap_fallback():
    sr = 16000
    audio = _tone(65.0, sr, amp=0.3)
    chunks = split_audio_on_silence(audio, sample_rate=sr, max_chunk_sec=28.0, overlap_sec=1.5)
    assert len(chunks) == 3
    assert chunks[0][1] is False
    assert chunks[1][1] is True
    assert chunks[2][1] is True
    assert all(len(c) <= int(28.0 * sr) for c, _ in chunks)


def test_merge_chunk_texts_deduplicates_bengali_overlap():
    parts = [
        ("আমি আজকে ঢাকা যাচ্ছি কাজের জন্য", False),
        ("কাজের জন্য অফিসে অনেক ব্যস্ততা আছে", True),
        ("বিকালে বাসায় ফিরে আসব", False),
    ]
    merged = merge_chunk_texts(parts)
    assert merged == "আমি আজকে ঢাকা যাচ্ছি কাজের জন্য অফিসে অনেক ব্যস্ততা আছে বিকালে বাসায় ফিরে আসব"


def test_merge_chunk_texts_skips_empty_chunks():
    parts = [
        ("হ্যালো বাংলাদেশ", False),
        ("   ", True),
        ("কেমন আছেন", False),
    ]
    assert merge_chunk_texts(parts) == "হ্যালো বাংলাদেশ কেমন আছেন"
