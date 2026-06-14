import sounddevice as sd
import numpy as np

with sd.InputStream(samplerate=16000, channels=1, dtype=np.int16, blocksize=1024) as stream:
    print("Speak loudly now...")
    for _ in range(100):
        frame, _ = stream.read(1024)
        volume = float(np.abs(frame.astype(np.int32)).mean())
        print(f"Volume: {volume:.0f}")