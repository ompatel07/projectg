import os
import tempfile
import threading
import time

import numpy as np
import pygame
import sounddevice as sd
from groq import Groq

from config import (
    GROQ_API_KEY,
    INTERRUPT_GRACE_SECONDS,
    INTERRUPT_MIN_SECONDS,
    INTERRUPT_THRESHOLD,
    POST_TTS_LISTEN_DELAY,
    TTS_MODEL,
    TTS_VOICE,
    TTS_VOLUME,
)

print("Initializing G voice...")
tts_client = Groq(api_key=GROQ_API_KEY)
pygame.mixer.init(frequency=24000, size=-16, channels=1, buffer=512)
# Cap playback volume at TTS_VOLUME (config.py). pygame's default is
# 1.0 (max) which was painfully loud over the speaker. Set once at
# init AND re-set on every play() below so anything that resets the
# mixer in between never lets max-volume slip through.
pygame.mixer.music.set_volume(TTS_VOLUME)
print(f"Voice ready! (volume={TTS_VOLUME})")

_speaking = False
_interrupted = False

# ── Lip-sync amplitude pump ──────────────────────────────────
# shell.py wires `_amplitude_listener` to a callback that emits
# bridge.tts_amplitude(float). voice.py never imports Qt — the
# listener stays None when nothing connects, the pump just skips.
# This module-level hook keeps voice.py framework-agnostic
# (still runnable from main.py --cli mode without Qt loaded).
_amplitude_listener = None
# Mic mute flag — pushed in by shell.py.set_mic_enabled when the user
# toggles the mic from the UI. The interrupt monitor below skips
# entirely when this is True: previously it opened its own InputStream
# regardless of the mute state and fired '[INTERRUPT] Loud!' from
# system audio bleed (the user's own headphones / desk speakers
# echoing back into the mic), interrupting G's speech even though
# the user was supposedly silenced. (Bug observed 2026-05-30 — user
# muted, G's voice played, the open input stream picked it up as
# "loud" and aborted playback.)
_mic_muted = False


def set_mic_muted(muted: bool) -> None:
    """Push mic mute state into the voice module so the interrupt
    monitor knows to skip / bail. Called from shell.py whenever the
    UI toggles the mic."""
    global _mic_muted
    _mic_muted = bool(muted)


def is_speaking() -> bool:
    return _speaking


def stop_speaking() -> None:
    """Immediately interrupt any in-progress TTS playback.
    speak() sees _interrupted and returns False (interrupted)."""
    global _interrupted
    if _speaking:
        _interrupted = True
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass
        print("G: speech stopped by user")


def _monitor_interruption():
    global _interrupted

    print(f"[INTERRUPT] Waiting grace period...")
    time.sleep(INTERRUPT_GRACE_SECONDS)

    # Don't even open the InputStream if the mic is muted. The user
    # explicitly silenced themselves; we have no right to listen for
    # interrupts during that — and the open stream catches G's own
    # voice playback echo as 'loud' and self-interrupts. Re-check
    # inside the loop too in case mute is toggled mid-speech.
    if _mic_muted:
        print("[INTERRUPT] mic muted — skipping interrupt monitor")
        return

    print("[INTERRUPT] Monitoring mic...")

    loud_start = None
    CHUNK = 512

    try:
        with sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype=np.int16,
            blocksize=CHUNK,
            device=None,  # default mic
        ) as stream:
            while _speaking:
                # Mid-speech mute → stop listening immediately.
                if _mic_muted:
                    print("[INTERRUPT] mic muted mid-speech — stopping monitor")
                    return
                frame, _ = stream.read(CHUNK)
                volume = float(np.abs(frame.astype(np.int32)).mean())

                if volume > INTERRUPT_THRESHOLD:
                    if loud_start is None:
                        loud_start = time.time()
                        print("[INTERRUPT] Loud! Starting timer...")
                    elif time.time() - loud_start >= INTERRUPT_MIN_SECONDS:
                        _interrupted = True
                        pygame.mixer.music.stop()
                        print("G: speech interrupted")
                        return
                else:
                    loud_start = None

    except Exception as e:
        print(f"[INTERRUPT] Stream error: {e}")


def _compute_envelope(wav_path: str, hop_ms: int = 40):
    """Pre-compute an RMS amplitude envelope for a WAV file.

    Returns a list of (timestamp_ms, amplitude_0_to_1) tuples. The
    pump below reads pygame.mixer.music.get_pos() during playback
    and looks up the envelope value at that timestamp, so the
    amplitude is always in sync with what's actually audible.

    hop_ms = 40 → ~25 Hz update rate. Enough samples for natural
    mouth motion without spending CPU on each frame.

    Returns [] on any read/decode failure — caller's pump skips
    rather than crashing the voice loop."""
    import wave as _wave, struct as _struct
    try:
        with _wave.open(wav_path, "rb") as wf:
            n_channels   = wf.getnchannels()
            sample_width = wf.getsampwidth()
            framerate    = wf.getframerate()
            n_frames     = wf.getnframes()
            raw          = wf.readframes(n_frames)
    except Exception as exc:
        print(f"[voice/lipsync] envelope read failed: {exc}")
        return []
    # Only 16-bit PCM supported here. Groq TTS returns 16-bit WAV.
    if sample_width != 2:
        print(f"[voice/lipsync] unexpected sample width {sample_width} "
              f"— lip-sync disabled this turn")
        return []
    n_samples = len(raw) // 2
    if n_samples == 0:
        return []
    samples = _struct.unpack(f"<{n_samples}h", raw)
    # Average stereo → mono (TTS is usually mono but be safe).
    if n_channels == 2:
        samples = tuple(
            (samples[i] + samples[i + 1]) >> 1
            for i in range(0, n_samples - 1, 2)
        )
        n_samples = len(samples)
    samples_per_hop = max(1, int(framerate * hop_ms / 1000))
    envelope = []
    for i in range(0, n_samples, samples_per_hop):
        chunk = samples[i:i + samples_per_hop]
        if not chunk:
            break
        # RMS energy, normalised so a TTS-typical loudness lands
        # near 1.0. 8000 is calibrated for Groq Orpheus output;
        # adjust if visemes feel under/over-driven.
        sq = 0
        for s in chunk:
            sq += s * s
        rms = (sq / len(chunk)) ** 0.5
        amp = rms / 8000.0
        if amp > 1.0:
            amp = 1.0
        envelope.append((int(i * 1000 / framerate), amp))
    return envelope


def _start_envelope_pump(envelope):
    """Background thread that follows pygame.mixer.music.get_pos()
    during playback and pushes the current envelope value through
    _amplitude_listener (which shell.py wires to
    bridge.tts_amplitude). Exits when playback ends OR the user
    interrupts. Fires a final 0.0 either way so the avatar's
    mouth closes cleanly."""
    if not envelope:
        return
    if _amplitude_listener is None:
        return  # nobody listening — skip the work

    def _push(amp):
        try:
            _amplitude_listener(amp)
        except Exception as exc:
            print(f"[voice/lipsync] listener raised: {exc}")

    def _pump():
        # Track index into the envelope so we don't linear-search
        # every poll (envelope is monotonic in timestamp).
        idx = 0
        n = len(envelope)
        while pygame.mixer.music.get_busy() and not _interrupted:
            pos_ms = pygame.mixer.music.get_pos()
            if pos_ms < 0:
                pos_ms = 0
            # Advance idx until envelope[idx+1].ts > pos_ms.
            while idx + 1 < n and envelope[idx + 1][0] <= pos_ms:
                idx += 1
            _push(envelope[idx][1])
            time.sleep(0.04)   # 25 Hz pump rate matches envelope hop
        _push(0.0)             # close mouth on end / interrupt

    threading.Thread(target=_pump, daemon=True).start()


def speak(text: str) -> bool:
    global _speaking, _interrupted

    temp_path = None
    try:
        print(f"\nG: {text}\n")
        _speaking = True
        _interrupted = False

        response = tts_client.audio.speech.create(
            model=TTS_MODEL,
            voice=TTS_VOICE,
            input=text,
            response_format="wav",
        )

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(response.read())
            temp_path = f.name

        monitor = threading.Thread(target=_monitor_interruption, daemon=True)
        monitor.start()

        pygame.mixer.music.load(temp_path)
        # Belt-and-suspenders: re-apply TTS_VOLUME each play in case
        # anything reset the mixer state between turns.
        pygame.mixer.music.set_volume(TTS_VOLUME)

        # Lip-sync amplitude envelope (Step 2 of the Talk avatar
        # plan). Computed from the WAV before playback starts so
        # the pump can do a cheap timestamp -> amplitude lookup
        # every 40ms instead of analysing audio live. Skipped if
        # no listener is wired (e.g. --cli mode).
        try:
            _envelope = _compute_envelope(temp_path)
        except Exception as _env_exc:
            print(f"[voice/lipsync] envelope failed: {_env_exc}")
            _envelope = []

        pygame.mixer.music.play()
        _start_envelope_pump(_envelope)

        while pygame.mixer.music.get_busy() and not _interrupted:
            time.sleep(0.04)

        pygame.mixer.music.stop()
        pygame.mixer.music.unload()

    except Exception as e:
        print(f"Voice error: {e}")
    finally:
        _speaking = False

        if temp_path:
            try:
                os.unlink(temp_path)
            except Exception:
                pass

        if not _interrupted:
            time.sleep(POST_TTS_LISTEN_DELAY)

    return not _interrupted   # True = finished normally, False = interrupted