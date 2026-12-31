"""Suppress dialogue leakage without switching off the entire music and effects stem."""
import numpy as np
from stems import RATE

SIZE = 4096
HOP = SIZE // 4


def _smooth(x, width):
    padded = np.pad(x, ((0, 0), (width, width)), mode="edge")
    c = np.cumsum(np.pad(padded, ((0, 0), (1, 0))), axis=1, dtype=np.float64)
    return ((c[:, 2*width+1:] - c[:, :-2*width-1]) / (2*width+1)).astype(np.float32)


def _gate(count, intervals):
    marks = np.zeros(max(count, 7), dtype=np.float32)
    for start, stop in intervals:
        # Include breathy onsets and trailing consonants outside the ASR clock.
        marks[max(0, start//HOP-13):min(count, stop//HOP+15)] = 1
    return np.convolve(marks, np.ones(7, dtype=np.float32)/7, mode="same")[:count]


def _frames(x):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (SIZE, SIZE), mode="constant"), SIZE)[::HOP]


def clean_bed(bed, vocals, intervals):
    """Share a soft spectral mask between channels to preserve the stereo image."""
    if len(bed) != len(vocals):
        raise ValueError("Mismatched stems")
    if not len(bed):
        return bed.copy()
    win = np.sqrt(np.hanning(SIZE)).astype(np.float32)
    channel = [_frames(x) for x in bed.T]
    side = _frames(np.mean(vocals, axis=1))
    marks = _gate(len(side), intervals)
    hz = np.fft.rfftfreq(SIZE, 1/RATE).astype(np.float32)
    band = np.clip((hz-70)/110, 0, 1)*np.clip((12000-hz)/4500, 0, 1)
    # Estimate the sustained score in nearby frames. Dialogue is normally less
    # stationary. A percentile keeps individual syllables out of this estimate.
    persistent = []
    for i in range(0, len(side), 12):
        local = slice(max(i-18, 0), i+30, 2)
        mag = sum(np.abs(np.fft.rfft(c[local]*win)) for c in channel)*.5
        persistent.append(np.partition(mag, len(mag)//5, axis=0)[len(mag)//5])
    persistent = np.asarray(persistent)
    result = np.zeros((len(bed)+2*SIZE, 2), np.float32)
    for start in range(0, len(side), 64):
        stop = min(start+64, len(side))
        block = slice(start, stop)
        voice = np.abs(np.fft.rfft(side[block]*win))
        music = [np.fft.rfft(c[block]*win) for c in channel]
        level = (np.abs(music[0])+np.abs(music[1]))*.5
        ratio = _smooth(voice, 7) / (_smooth(level, 7)+.001)
        # Also remove nearby harmonics and reverberant tails of a detected voice.
        energy = np.max(voice[:, 9:420], axis=1, keepdims=True)
        active = np.clip(energy/3, 0, 1)
        gate = np.maximum(marks[block, None], active)
        idx = np.arange(start, stop)
        position = np.maximum((idx-6)/12, 0)
        left = position.astype(int)
        right = np.minimum(left+1, len(persistent)-1)
        fraction = (position-left).astype(np.float32)[:, None]
        floor = persistent[left]*(1-fraction) + persistent[right]*fraction
        cap = np.minimum(1, (floor*1.45/(level+.001))**1.35)
        # Keep sustained music even when consonants overlap it.
        mask = cap / (1+(ratio*9)**1.7)
        gain = ((1-band*(1-mask)*gate) * (.9-.17*active)).astype(np.float32)
        for ch, spectrum in enumerate(music):
            frames = np.fft.irfft(spectrum*gain)*win*.5
            for i, frame in enumerate(frames, start):
                result[i*HOP:i*HOP+SIZE, ch] += frame
    return result[SIZE:SIZE+len(bed)]


def trim_long_pauses(voice, excess):
    """Take time from the quiet middle of long TTS pauses, never from speech."""
    block = RATE // 100
    if excess <= 0 or len(voice) < 25 * block:
        return voice
    peaks = np.maximum.reduceat(np.max(np.abs(voice), axis=1), np.arange(0, len(voice), block))
    quiet = peaks < min(.003, peaks.max() * .012)
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
    # Keep at least 160 ms at each break and protect both phrase boundaries.
    gaps = [(int(a), int(b)) for a, b in edges if a and b < len(peaks) and b-a >= 20]
    capacity = sum((b-a-16)*block for a, b in gaps)
    if not capacity:
        return voice
    left, pieces = 0, []
    for a, b in gaps:
        room = (b-a-16)*block
        remove = min(room, round(excess*room/capacity))
        capacity -= room
        excess -= remove
        if remove <= 0:
            continue
        middle = (a+b)*block//2 - remove//2
        # Crossfade only inside near silence, well clear of consonants.
        fade = RATE//250
        blend = np.linspace(0, 1, fade, dtype=voice.dtype)[:, None]
        after = middle + remove
        pieces.extend((voice[left:middle], voice[middle:middle+fade]*(1-blend)
                       + voice[after:after+fade]*blend))
        left = after+fade
    return np.concatenate([*pieces, voice[left:]])


def balance_take(voice, tone):
    """Match active speech levels, leaving the dynamics inside each take intact."""
    block = RATE//25
    power = np.add.reduceat(np.mean(voice**2, axis=1), np.arange(0, len(voice), block))/block
    active = power[power > power.max()*.01]
    level = float(np.sqrt(active.mean())) if len(active) else 0.
    target = {"whisper": .082, "restrained": .099, "sad": .103,
              "angry": .124, "urgent": .124, "excited": .124}.get(tone, .115)
    voice *= min(8, target/max(.001, level), .86/max(.001, float(np.max(np.abs(voice)))))


def mix_dialogue(background, voice):
    """Subtle stereo reflections and a soft peak limit, without hard volume jumps."""
    layered = voice.copy()
    for channel, seconds in enumerate((.021, .028)):
        delay = round(seconds*RATE)
        layered[delay:,channel] += voice[:-delay,channel]*.057
    # Lower the score only near audible lines. Do not flatten quiet pauses.
    block = RATE//50
    level = np.maximum.reduceat(np.max(np.abs(voice),axis=1),np.arange(0,len(voice),block))
    envelope = np.pad(np.clip(level/.05, 0, 1), (16,16))
    envelope = np.max(np.lib.stride_tricks.sliding_window_view(envelope, 17),axis=1)
    envelope = np.convolve(envelope, np.hanning(17)/8, mode="valid")
    gain = np.repeat(.76-.38*envelope, block)[:len(voice)].astype(np.float32)
    layered += background*gain[:,None]
    return .92*np.tanh(layered/.92)
