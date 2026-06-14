import os
import tempfile

import numpy as np
import scipy.io.wavfile as wav
import sounddevice as sd
from groq import Groq

from config import (
    GROQ_API_KEY,
    MIN_AUDIO_RMS,
    MIN_AUDIO_SECONDS,
    SAMPLE_RATE,
    SILENCE_DURATION,
    SILENCE_THRESHOLD,
    STT_INITIAL_PROMPT,
    STT_MODEL,
    STT_NOISE_PHRASES,
)

client = Groq(api_key=GROQ_API_KEY)


def audio_rms(audio: np.ndarray) -> float:
    if audio is None or len(audio) == 0:
        return 0.0
    return float(np.abs(audio.astype(np.int32)).mean())


def audio_duration(audio: np.ndarray) -> float:
    if audio is None or len(audio) == 0:
        return 0.0
    return len(audio) / SAMPLE_RATE


def clean_transcript(text: str) -> str:
    return " ".join(text.strip().lower().strip(".,!?;:").split())


def is_noise_transcript(text: str, audio: np.ndarray) -> bool:
    cleaned = clean_transcript(text)
    if not cleaned:
        return True
    if cleaned in STT_NOISE_PHRASES:
        return True
    if cleaned in {"thank you", "thanks"} and audio_duration(audio) < 1.2:
        return True
    return False


def record_audio(should_continue=None) -> np.ndarray:
    """Capture one utterance. If `should_continue` is given, it's polled
    each chunk; returning False aborts recording immediately (used by the
    mic-mute toggle so muting stops input mid-capture)."""
    chunk = 1024
    audio_chunks = []
    loud_chunks = 0
    silent_chunks = 0
    speaking_started = False
    pre_speech_chunks = 0
    max_silent = int(SILENCE_DURATION * SAMPLE_RATE / chunk)
    max_chunks = int(10 * SAMPLE_RATE / chunk)
    max_pre_speech = int(5 * SAMPLE_RATE / chunk)

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype=np.int16,
        blocksize=chunk,
    ) as stream:
        while len(audio_chunks) < max_chunks:
            if should_continue is not None and not should_continue():
                return np.array([], dtype=np.int16)   # muted mid-capture
            frame, _ = stream.read(chunk)
            volume = audio_rms(frame)

            if volume > SILENCE_THRESHOLD:
                speaking_started = True
                silent_chunks = 0
                loud_chunks += 1
                audio_chunks.append(frame)
            elif speaking_started:
                audio_chunks.append(frame)
                silent_chunks += 1
                if silent_chunks > max_silent:
                    break
            else:
                pre_speech_chunks += 1
                if pre_speech_chunks > max_pre_speech:
                    break

    if not audio_chunks or loud_chunks == 0:
        return np.array([], dtype=np.int16)

    audio = np.concatenate(audio_chunks, axis=0)
    if audio_duration(audio) < MIN_AUDIO_SECONDS or audio_rms(audio) < MIN_AUDIO_RMS:
        return np.array([], dtype=np.int16)

    return audio


def transcribe(audio: np.ndarray) -> str:
    if len(audio) == 0:
        return ""

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav.write(f.name, SAMPLE_RATE, audio)
            temp_path = f.name

        with open(temp_path, "rb") as audio_file:
            response = client.audio.transcriptions.create(
                model=STT_MODEL,
                file=("audio.wav", audio_file),
                language="en",
                response_format="text",
                prompt=STT_INITIAL_PROMPT,
            )

        text = response.strip() if isinstance(response, str) else response.text.strip()
        if is_noise_transcript(text, audio):
            print(f"[STT ignored: {text!r}]")
            return ""
        return text

    except Exception as exc:
        print(f"STT error: {exc}")
        return ""

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception:
                pass
