"""CPU-only voice transfer for a single private, consented Armenian scene."""
from collections import defaultdict
from dataclasses import dataclass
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


def transfer_colour(take, converted):
    """Use the clone's broad spectral envelope but keep one clean pitch and articulation."""
    check_coverage(take, converted)
    n, hop = 2048, 512
    window = np.hanning(n).astype("f")

    def stft(audio):
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, n), n)[::hop]
        return np.fft.rfft(frames * window)

    def envelope(spectrum):
        # Smooth across nearby harmonics and frames. Following individual peaks
        # would impose a second pitch on the Armenian performance.
        power = np.abs(spectrum)**2
        for axis, radius in ((1, 8), (1, 7), (0, 4), (0, 3)):
            bands = np.moveaxis(power, axis, 0)
            padded = np.pad(bands, ((radius+1, radius), (0, 0)), mode="edge")
            sums = np.cumsum(padded, axis=0, dtype=np.float64)
            width = 2*radius+1
            power = np.moveaxis((sums[width:] - sums[:-width]) / width, 0, axis)
        return power / (1e-6 + power.sum(axis=1, keepdims=True))

    source = stft(take)
    ratio = (envelope(stft(converted))+1e-6) / (envelope(source)+1e-6)
    # Bound the change and leave sibilants, breaths and unvoiced endings intact.
    weight = np.interp(np.fft.rfftfreq(n, 1/RATE), [0, 80, 240, 3300, 5300, 8000],
                       [0, .35, .88, .76, .22, 0])
    source *= np.clip(ratio, .105, 8.)**(.5*weight)
    result = np.zeros(len(take)+2*n, "f")
    for i, frame in enumerate(np.fft.irfft(source)*window/1.5):
        result[i*hop:i*hop+n] += frame
    result = result[n:n+len(take)]
    check_coverage(take, result)
    return result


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
            # A shout often wins on raw energy. Prefer ordinary, sustained
            # speech for identity, keeping expressive turns for delivery.
            expressive = (line.tone in ("whisper", "angry", "excited", "urgent")
                          or line.delivery in ("raised", "whispered"))
            balance_take(voice, "neutral")
            fade = np.linspace(0, 1, RATE//100)[:, None]
            voice[:len(fade)] *= fade
            voice[-len(fade):] *= fade[::-1]
            choices[line.speaker].append((score, voice.mean(axis=1), heard, expressive))
    result = {}
    for speaker in sorted({line.speaker for line in lines}):
        candidates = sorted(choices[speaker], key=lambda pair: -pair[0])
        ordinary = [c for c in candidates if not c[3] and c[0] >= candidates[0][0]*.08][:6]
        best = ordinary if sum(c[2] for c in ordinary) >= 2*RATE else candidates[:6]
        if sum(c[2] for c in best) < .45*RATE:
            raise MediaError(f"Խոսող {speaker}․ ձայնի նմուշը կարճ է։ Ընտրիր ավելի երկար երկխոսություն։")
        result[speaker] = np.concatenate([c[1] for c in best])[:8*RATE]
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


@dataclass(frozen=True)
class Performance:
    hz: float = 0.
    relative_db: float = 0.


def weak_reference(mono):
    """Detect thin separator residue with almost no low speech harmonics."""
    if mono.ndim != 1 or len(mono) < int(.45*RATE) or not np.isfinite(mono).all():
        return True
    frames = mono[:len(mono)//2048*2048].reshape(-1, 2048)
    power = np.abs(np.fft.rfft(frames*np.hanning(2048)))**2
    low = power[:, :round(600*2048/RATE)].sum()
    return bool(low < .08*power.sum() or np.mean(mono**2) < 1e-6)


def pitch_hz(mono):
    """Median voiced pitch. Reject short, noisy or mostly unvoiced takes."""
    # Downsample sixfold with a boxcar filter. Look for the first strong
    # repeating period in each 50 ms frame, avoiding octave multiples.
    if len(mono) < RATE//4:
        return 0.
    x = mono[:len(mono)//6*6].reshape(-1, 6).mean(axis=1)
    hz = RATE//6
    size = hz//20
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hz//50]
    frames = frames - frames.mean(axis=1, keepdims=True)
    power = np.mean(frames**2, axis=1)
    frames = frames[power > max(1e-6, np.percentile(power, 90)*.018)]
    if len(frames) < 7:
        return 0.
    corr = np.fft.irfft(np.abs(np.fft.rfft(frames, n=1024))**2)[:, :hz//65+1]
    energy = np.pad(np.cumsum(frames**2, axis=1), ((0, 0), (1, 0)))
    lags = np.arange(corr.shape[1])
    norm = energy[:, size-lags] + energy[:, -1:] - energy[:, lags]
    score = 2*corr / np.maximum(norm, 1e-8)
    peaks = (score[:, 1:-1] > score[:, :-2]) & (score[:, 1:-1] >= score[:, 2:])
    peaks[:, :hz//420] = False
    scores = np.where(peaks, score[:, 1:-1], 0.)
    best = scores.max(axis=1)
    reliable = best > .64
    if reliable.sum() < max(6, .28*len(frames)):
        return 0.
    periods = 1 + np.argmax(scores >= best[:, None]*.89, axis=1)[reliable]
    return float(np.median(hz/periods))

def performances(lines, speech):
    """Keep the sound of a particular turn separate from the actor's identity."""
    result = []
    levels = defaultdict(list)
    for line in lines:
        a, b = line.bounds
        overlap = any(x.speaker != line.speaker and x.start < line.end and line.start < x.end
                      for x in lines)
        clip = speech[a:b].mean(axis=1)
        if overlap or len(clip) < RATE*.35:
            result.append((0., None))
            continue
        step = RATE//50
        power = np.add.reduceat(clip**2, np.arange(0, len(clip), step))/step
        active = power[power > max(1e-5, power.max()*.01)]
        if len(active) < 12 or len(active) < .3*len(power):
            result.append((0., None))
            continue
        level = float(10*np.log10(np.median(active)))
        levels[line.speaker].append(level)
        whispered = line.tone == "whisper" or line.delivery == "whispered"
        result.append((0. if whispered else pitch_hz(clip), level))
    baselines = {k: float(np.median(v)) for k, v in levels.items()}
    return tuple(Performance(hz, 0. if level is None else level-baselines[line.speaker])
                 for line, (hz, level) in zip(lines, result))


def tune_pitch(take, hz):
    """Nudge a clear mismatch, keeping formants, consonants and timing intact."""
    if not hz:
        return take
    actual = pitch_hz(take)
    if not actual:
        return take
    delta = 12*np.log2(hz/actual)
    # Never chase an octave error or flatten the performance to a single note.
    if not 1.2 <= abs(delta) <= 8:
        return take
    factor = 2**(np.clip(delta*.5, -1.5, 1.5)/12)
    pad = RATE//5
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error",
               "-threads", "1", "-filter_threads", "1", "-f", "f32le", "-ar", str(RATE),
               "-ac", "1", "-i", "pipe:0", "-af", f"rubberband=pitch={factor:.6f}:formant=preserved",
               "-f", "f32le", "pipe:1"]
    try:
        raw = subprocess.check_output(command, input=np.pad(take, pad).astype("<f4").tobytes(),
                                      stderr=subprocess.DEVNULL, timeout=30,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        tuned = np.frombuffer(raw, "<f4")[pad:pad+len(take)].copy()
        check_coverage(take, tuned)
        measured = pitch_hz(tuned)
        if measured and abs(np.log2(hz/measured)) < abs(delta/12):
            return tuned
    except (OSError, subprocess.SubprocessError, MediaError, ValueError):
        # Some FFmpeg distributions omit Rubber Band. Keep the validated take.
        pass
    return take


def apply_delivery(stereo, line, performance):
    """Restore modest differences between turns after per-take normalization."""
    level = np.clip(performance.relative_db*.35, -2., 2.)
    if line.delivery in ("soft", "whispered"):
        level = min(level, -1.5)
    elif line.delivery == "raised":
        level = max(level, 1.5)
    slope = {"building": 2., "fading": -2.}.get(line.delivery, 0.)
    if not slope and not level:
        return
    db = np.linspace(level-slope, level+slope, len(stereo), dtype="f")
    stereo *= np.power(10., db[:, None]/20)
    peak = np.max(np.abs(stereo))
    if peak > .93:
        stereo *= .93/peak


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
            yield transfer_colour(take, protect_consonants(take, clone))

    def transfer(self, lines, refs, takes, targets=None):
        if len(takes) != len(lines):
            raise MediaError(BAD_TAKE)
        result = [None] * len(lines)
        for actor, ref in refs.items():
            pending = [i for i, line in enumerate(lines) if line.speaker == actor]
            if targets and actor in targets:
                target = targets[actor]
            elif weak_reference(ref):
                # Keep the already approved base performance when the separator
                # only retained breath or music. Do not borrow another actor.
                for i in pending:
                    check_coverage(takes[i], takes[i])
                    result[i] = takes[i]
                continue
            else:
                target = self.encode(ref)
            # Short samples encode the room and breath as well as the voice.
            # Ease into the transfer instead of forcing those artifacts on every vowel.
            strength = float(np.interp(len(ref)/RATE, [.45, 1., 2., 4.], [.55, .68, .84, .92]))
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
