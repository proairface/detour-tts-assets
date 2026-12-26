"""Measures and cleans one spoken clip. The limits come from listening: the owner of Detour judged 26 clips
with headphones, and these numbers separate the approved ones from the ones with an echo."""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, istft, sosfiltfilt, stft

ECHO_LIMIT_DB = -54  # What may be left in a pause, under the level of the speech.
NOISE_FLOOR = 10 ** (-26 / 20)  # Never silence a pause completely: that sounds like a dropped line.


def pauses(x, rate):
    """Per pause of 150 ms or more: how loud it stays (dB under the speech) and how long the voice takes to die (ms)."""
    band = sosfiltfilt(butter(4, [300, 6000], "bandpass", fs=rate, output="sos"), x)
    hop = int(rate * .005)
    level = np.sqrt(np.convolve(band ** 2, np.ones(3 * hop) / (3 * hop), "same"))[::hop]
    level = 20 * np.log10(level + 1e-9)
    level -= np.percentile(level, 90)
    found, i, quiet = [], 0, level < -22
    while i < len(quiet):
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < len(quiet) and quiet[j]:
            j += 1
        if j - i >= 30 and i > 20 and j < len(quiet) - 4:
            part = level[i:j]
            dead = int(np.argmax(part < -50)) if (part < -50).any() else len(part)
            found.append((float(np.median(part[10:40])), dead * 5))
        i = j
    return found


def clean(x, rate):
    """Takes away the constant noise, measured in the clip's own pauses (a Wiener filter). An echo stays: it is
    part of the voice, so a clip with an echo has to be made again instead."""
    x = sosfiltfilt(butter(4, 60, "highpass", fs=rate, output="sos"), np.asarray(x, float))
    n = int(rate * .032) // 2 * 2
    freqs, times, spec = stft(np.pad(x, n), rate, nperseg=n, noverlap=n * 3 // 4)
    power = np.abs(spec) ** 2
    level = 10 * np.log10(power[(freqs > 300) & (freqs < 6000)].sum(0) + 1e-15)
    inside = (times > n / rate + .02) & (times < (n + len(x)) / rate - .02)
    quiet = inside & (level < np.percentile(level[inside], 3) + 5) & (level < np.percentile(level[inside], 90) - 25)
    if quiet.sum() < 4:
        return x
    noise = uniform_filter1d(power[:, quiet].mean(1), 3)
    gain, before = np.zeros_like(power), np.zeros(len(freqs))
    for k in range(power.shape[1]):  # Decision-directed: without it the rest of the noise chirps.
        ratio = power[:, k] / (noise * 2 + 1e-20)
        wanted = .96 * before + .04 * np.maximum(ratio - 1, 0)
        gain[:, k] = wanted / (1 + wanted)
        before = gain[:, k] ** 2 * ratio
    # One frame of lead, so the start of a word keeps its edge.
    gain = np.maximum(uniform_filter1d(maximum_filter1d(gain, 3, axis=1), 3, axis=0), NOISE_FLOOR)
    return istft(spec * gain, rate, nperseg=n, noverlap=n * 3 // 4)[1][n:n + len(x)]


def same_loudness(x, rate, target=.1):
    hop = rate // 50
    level = np.sqrt(np.mean(x[:len(x) // hop * hop].reshape(-1, hop) ** 2, 1))
    speech = np.sqrt(np.mean(level[level > level.max() / 30] ** 2))
    return x * min(target / speech, .97 / np.abs(x).max())
