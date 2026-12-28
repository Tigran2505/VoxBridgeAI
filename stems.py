"""Local CPU separator. Running this in a child keeps model memory out of Telegram."""
from pathlib import Path
import sys
import wave

import numpy as np

from eco_model import MODEL, installed

RATE = 44100


def read_pcm(path):
    with wave.open(str(path), "rb") as source:
        if (source.getnchannels(), source.getframerate(), source.getsampwidth()) != (2, RATE, 2):
            raise ValueError("Expected 44.1 kHz stereo")
        raw = source.readframes(source.getnframes())
    return np.frombuffer(raw, dtype="<i2").reshape(-1, 2).astype("float32") / 32768


def save_pcm(path, data):
    with wave.open(str(path), "wb") as writer:
        writer.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        writer.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())


def separate(wav):
    import sherpa_onnx as so
    if not installed():
        raise ValueError("Missing separator")
    config = so.OfflineSourceSeparationConfig(model=so.OfflineSourceSeparationModelConfig(
        uvr=so.OfflineSourceSeparationUvrModelConfig(model=str(MODEL)),
        num_threads=2, provider="cpu", debug=False))
    if not config.validate():
        raise ValueError("Invalid separator configuration")
    worker = so.OfflineSourceSeparation(config)
    samples = read_pcm(wav)
    # Pad very short clips and remove padding after inference.
    audio = np.pad(samples, ((0, max(0, RATE * 4 - len(samples))), (0, 0)))
    output = worker.process(sample_rate=RATE, samples=np.ascontiguousarray(audio.T))
    if output.sample_rate != RATE or len(output.stems) != 2:
        raise ValueError("Invalid separation")
    for stem, name in zip(output.stems, ("dialogue", "background")):
        part = np.asarray(stem.data).T[:len(samples)]
        if part.shape != samples.shape or not np.isfinite(part).all():
            raise ValueError("Invalid stem")
        save_pcm(wav.with_name(name + ".wav"), part)


if __name__ == "__main__":
    separate(Path(sys.argv[1]))
