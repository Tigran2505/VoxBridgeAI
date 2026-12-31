"""Local CPU separator. Running this in a child keeps model memory out of Telegram."""
from pathlib import Path
import os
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


def split_tracks(worker, samples, rate=44100):
    # One 256-frame MDX input per call. Overlap adjacent inferences at the edges.
    size = 256000
    overlap = rate // 2
    n = len(samples)
    vocals = np.empty_like(samples)
    start = 0
    while start < n:
        end = min(n, start+size)
        block = samples[start:end]
        if len(block) < 4*rate:
            block = np.pad(block, ((0,4*rate-len(block)),(0,0)))
        output = worker.process(sample_rate=rate, samples=np.ascontiguousarray(block.T))
        if output.sample_rate != rate or len(output.stems) != 2:
            raise ValueError("Invalid separation")
        part = np.asarray(output.stems[0].data).T[:end-start]
        if part.shape != samples[start:end].shape or not np.isfinite(part).all():
            raise ValueError("Invalid stem")
        if start:
            weights = np.linspace(0, 1, overlap, dtype=np.float32)[:, None]
            vocals[start:start+overlap] *= 1-weights
            vocals[start:start+overlap] += part[:overlap]*weights
            vocals[start+overlap:end] = part[overlap:]
        else:
            vocals[start:end] = part
        if end == n:
            break
        start = end-overlap
    return vocals, samples-vocals


def separate(wav):
    import sherpa_onnx as so
    if not installed():
        raise ValueError("Missing separator")
    config = so.OfflineSourceSeparationConfig(model=so.OfflineSourceSeparationModelConfig(
        uvr=so.OfflineSourceSeparationUvrModelConfig(model=str(MODEL)),
        num_threads=2 if os.getenv("VOX_SUPERVISED") == "1" else 1,
        provider="cpu", debug=False))
    if not config.validate():
        raise ValueError("Invalid separator configuration")
    worker = so.OfflineSourceSeparation(config)
    samples = read_pcm(wav)
    vocals, bed = split_tracks(worker, samples)
    save_pcm(wav.with_name("dialogue.wav"), vocals)
    save_pcm(wav.with_name("background.wav"), bed)


if __name__ == "__main__":
    separate(Path(sys.argv[1]))
