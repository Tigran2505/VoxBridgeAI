"""CPU-only voice transfer for a single private, consented Armenian scene."""
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np

from media import MediaError
from soundtrack import balance_take
from stems import RATE


MODELS = Path(__file__).resolve().with_name("models")
WEIGHTS = {
    "tone_encoder": "48792fdb95ee11599bdf4d3651373a049f2663ee53596027527ffcc6ba3e030f",
    "tone_converter": "8d03607f8657844f42fed754a2b1488313acf3a33af071ce2413c53f79bf5f6f",
}
BAD_TAKE = "Ձայնի որակի ստուգումը չանցավ։ Կիսատ տող չեմ տեղադրի։"


def verify():
    try:
        import onnxruntime  # noqa: F401
        for name, digest in WEIGHTS.items():
            with (MODELS / (name + ".onnx")).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError
    except (ImportError, ValueError, OSError) as exc:
        raise MediaError("Ստուգիր Cinema-ի տեղային մոդելներն ու onnxruntime-ը։") from exc


def resample(mono, rate, target):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error",
               "-threads", "1", "-filter_threads", "1", "-f", "f32le", "-ar", str(rate),
               "-ac", "1", "-i", "pipe:0", "-ar", str(target), "-f", "f32le", "pipe:1"]
    data = subprocess.check_output(command, input=mono.astype("<f4").tobytes(), timeout=30,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return np.frombuffer(data, "<f4").copy()


def spectrum(signal):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(signal, 384, mode="reflect"), 1024)[::256]
    bins = np.fft.rfft(frames * np.hanning(1025)[:-1], axis=1)
    return np.sqrt(np.abs(bins)**2 + 1e-6).astype("f")[None]


def protect_consonants(original, converted):
    """Keep the actor's timbre while restoring high Armenian consonants from the synthetic take."""
    n, hop = 1024, 256
    window = np.sqrt(np.hanning(n)).astype("f")

    def stft(mono):
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(mono, n), n)[::hop]
        return np.fft.rfft(frames * window)

    def smooth(values, width):
        kernel = np.hanning(width)
        return np.convolve(values, kernel / kernel.sum(), "same")

    source, clone = stft(original), stft(converted)
    before, after = [smooth((np.abs(x)**2).sum(axis=1), 17) for x in (source, clone)]
    ref = np.quantile(after, .79)
    if ref < 1e-7:
        raise MediaError(BAD_TAKE)
    ratio = ref / max(np.quantile(before, .79), 1e-5)
    source *= np.sqrt(ratio)
    before *= ratio
    gain = np.sqrt((before + ref*.0009) / (after + ref*.0009))
    clone *= np.clip(gain[:, None]**.52, .52, 1.78)
    floor = np.quantile(np.abs(clone), .14, axis=0)
    clone *= np.clip(1 - .98*(floor / (np.abs(clone)+1e-5))**1.6, .085, 1)
    hz = np.fft.rfftfreq(n, 1 / RATE)
    high = np.interp(hz, [0, 1750, 3300, 4800, 7500, 9000, 10600, 17000, 22050],
                     [0, 0, .07, .14, .27, .68, .92, .97, .98])
    blend = clone*np.sqrt(1 - high**2) + source*high*.81
    eq = np.interp(hz, [0, 43, 72, 118, 210, 430, 1100, 2100, 3800, 6300, 9600, 14500, 22050],
                   [-36, -12, -3, 0, .47, -.58, -.15, .4, .75, .12, -1.8, -3, -12])
    # Keep soft endings and whispers. The old gate removed another 26 dB
    # from consonants already 36 dB below the main vowel.
    gate = np.interp(10*np.log10(1e-9 + before/ref), [-72, -55, -44, -36, -30, -20, -11, 0],
                     [0, .04, .42, .79, .93, .98, 1, 1])
    blend *= 10**(eq/20) * smooth(gate, 11)[:, None]
    result = np.zeros(len(original) + 2*n, "f")
    for i, frame in enumerate(np.fft.irfft(blend)*window*.5):
        result[i*hop:i*hop+n] += frame
    return result[n:n+len(original)]


def audible_ranges(line, lines, speech):
    """Exclude competing actors and boundary spill, then remove dead air inside the cue."""
    start, end = line.bounds
    margin = round(RATE*.04)
    for a, b in sorted(other.bounds for other in lines if other.speaker != line.speaker):
        if b + margin <= start:
            continue
        if a - margin >= end:
            break
        if a - margin > start:
            yield from active_fragments(speech, start, a-margin)
        start = max(start, b+margin)
    yield from active_fragments(speech, start, end)


def active_fragments(speech, start, end):
    block = RATE//50
    if end-start < RATE*.17:
        return
    mono = speech[start:end].mean(axis=1)
    power = np.add.reduceat(mono**2, np.arange(0, len(mono), block))/block
    active = np.flatnonzero(power >= max(1e-6, np.percentile(power, 95)*.01))
    for run in np.split(active, np.flatnonzero(np.diff(active) > 8)+1):
        if len(run) >= 8:
            a, b = start+int(run[0])*block, min(end, start+int(run[-1]+1)*block)
            yield a, b, len(run)*block


def references(lines, speech, bed):
    """Use sustained, isolated speech. Never let silence qualify a short sample."""
    choices = defaultdict(list)
    for line in lines:
        for start, stop, heard in audible_ranges(line, lines, speech):
            voice = speech[start:stop].copy()
            energy = float(np.mean(voice**2))
            score = energy / (.0001 + float(np.mean(bed[start:stop]**2)))
            score *= min(1, heard/RATE) ** .5
            balance_take(voice, "neutral")
            fade = np.linspace(0, 1, RATE//100)[:, None]
            voice[:len(fade)] *= fade
            voice[-len(fade):] *= fade[::-1]
            choices[line.speaker].append((score, voice.mean(axis=1), heard))
    result = {}
    for speaker in sorted({line.speaker for line in lines}):
        best = sorted(choices[speaker], key=lambda pair: -pair[0])[:6]
        if sum(heard for _, _, heard in best) < .45*RATE:
            raise MediaError(f"Խոսող {speaker}․ ձայնի նմուշը կարճ է։ Ընտրիր ավելի երկար երկխոսություն։")
        result[speaker] = np.concatenate([part for _, part, _ in best])[:8*RATE]
    return result


def check_coverage(take, converted):
    """Detect a missing syllable or word even when global correlation is high."""
    if (not len(take) or len(take) != len(converted)
            or not np.isfinite(converted).all() or np.max(np.abs(converted)) < .0007):
        raise MediaError(BAD_TAKE)
    step = RATE//50

    def envelope(x):
        levels = np.sqrt(np.add.reduceat(x*x, np.arange(0, len(x), step))/step)
        return levels / max(.0001, float(np.percentile(levels, 90)))

    before, after = envelope(take), envelope(converted)
    nearby = np.max(np.lib.stride_tricks.sliding_window_view(np.pad(after, 1), 3), axis=1)
    missing = (before > .09) & (nearby < before*.055)
    if np.any(np.convolve(missing.astype(int), np.ones(7), "same") >= 5):
        raise MediaError(BAD_TAKE)


class Encoder:
    def __init__(self):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

        def load(name):
            return ort.InferenceSession(str(MODELS / (name + ".onnx")), sess_options=opts,
                                        providers=["CPUExecutionProvider"])

        self.encoder = load("tone_encoder")
        self.load = load

    def encode(self, mono):
        features = spectrum(resample(mono, RATE, 22050))
        return self.encoder.run(None, {"spec_t": features})[0]


class Converter(Encoder):
    def __init__(self):
        super().__init__()
        self.converter = self.load("tone_converter")

    def group(self, takes, target, strength):
        gap = np.zeros(round(.125*RATE), "f")
        pieces, spans = [gap], []
        cursor = len(gap)
        for take in takes:
            pieces.extend((take * min(5., .7/(1e-6+np.abs(take).max())), gap))
            spans.append((cursor, cursor+len(take)))
            cursor += len(take)+len(gap)
        features = spectrum(resample(np.concatenate(pieces), RATE, 22050))
        source = self.encoder.run(None, {"spec_t": features})[0]
        inputs = dict(spec=features.transpose(0, 2, 1).copy(),
                      lengths=np.array([features.shape[1]], dtype="int64"), source=source,
                      target=source+(target-source)*strength, tau=np.array([.17], dtype="f"))
        audio = resample(self.converter.run(None, inputs)[0].flatten(), 22050, RATE)
        if len(audio) < spans[-1][1] or not np.isfinite(audio).all():
            raise MediaError(BAD_TAKE)
        for take, (a, b) in zip(takes, spans):
            clone = audio[a:b]
            levels = [np.add.reduceat(np.abs(x), np.arange(0, len(x), RATE//50))
                      for x in (take, clone)]
            if (np.max(np.abs(clone)) < .003 or min(np.std(x) for x in levels) < 1e-6
                    or not np.corrcoef(*levels)[0, 1] > .35):
                raise MediaError(BAD_TAKE)
            output = protect_consonants(take, clone)
            check_coverage(take, output)
            yield output

    def transfer(self, lines, refs, takes, targets=None):
        if len(takes) != len(lines):
            raise MediaError(BAD_TAKE)
        result = [None] * len(lines)
        for actor, ref in refs.items():
            target = targets[actor] if targets and actor in targets else self.encode(ref)
            strength = .95 if len(ref) >= 2*RATE else .85
            pending = [i for i, line in enumerate(lines) if line.speaker == actor]
            while pending:
                batch, size = [], 0
                while pending and size < 10*RATE and len(batch) < 8:
                    i = pending.pop(0)
                    batch.append(i)
                    size += len(takes[i])
                try:
                    for idx, audio in zip(batch, self.group([takes[i] for i in batch], target, strength),
                                          strict=True):
                        result[idx] = audio
                except MediaError:
                    # Reuse the already synthesized Armenian takes. Retry locally
                    # in isolation, keeping completed lines and the same target.
                    for idx in batch:
                        if result[idx] is None:
                            result[idx], = self.group([takes[idx]], target, strength*.9)
        if any(x is None for x in result):
            raise MediaError(BAD_TAKE)
        return result
