"""Mide cómo EMPUJA una voz, igual que se midió en 10 Shorts grandes (31-12-2026). python voces2/energia.py audio..."""
import sys, numpy as np, librosa
from scipy.signal import butter, sosfilt
GRANDES = {"sil": (4.5, 5.2), "mov": (19.4, 23.9), "alto": (3.9, 8.5), "pico_var": (3.0, 5.1), "brillo": (-14.5, -11.4)}      # del segundo más bajo al segundo más alto de los 10


def energia(y, sr=48000):
    if sr != 48000: y = librosa.resample(y, orig_sr=sr, target_sr=48000); sr = 48000
    lp = sosfilt(butter(2, [80, 900], "band", fs=sr, output="sos"), y); hb = sosfilt(butter(2, [300, 3000], "band", fs=sr, output="sos"), y); X, w = [], np.blackman(2048); fq = np.fft.rfftfreq(2048, 1 / sr)
    for p in range(2048, len(y), int(.0207 * sr)):
        E = np.sqrt((hb[p - 1024:p] ** 2).mean()); S = np.abs(np.fft.rfft(y[p - 2048:p] * w) / 2048) ** 2; br = 10 * np.log10((S[(fq >= 1500) & (fq < 5000)].sum() + 1e-12) / (S[(fq >= 100) & (fq < 1000)].sum() + 1e-12)); b = lp[p - 2048:p]; f = 0
        if (b ** 2).mean() >= 1e-5:
            l0, l1 = sr // 420, sr // 75; a = b[:1024:2]; A = (a * a).sum(); c = np.array([(a * b[l:l + 1024:2]).sum() / np.sqrt(A * (b[l:l + 1024:2] ** 2).sum() + 1e-12) for l in range(l0, l1 + 1)]); m = c.max()
            if m > .8:
                k = next((i for i in range(1, len(c) - 1) if c[i] > .92 * m and c[i] >= c[i - 1] and c[i] >= c[i + 1]), None); f = sr / (l0 + k) if k else 0
        X.append((p / sr, f, E, br))
    X = np.array(X); t, F, E, B = X.T; D = t[-1] - t[0]; r = np.percentile(E, 95); s = np.convolve(E, np.ones(3) / 3, "same"); n = 0; u = -9
    for i in range(3, len(s) - 3):
        if s[i] >= s[i - 1] and s[i] > s[i + 1] and s[i] > .18 * r and t[i] - u > .09 and s[max(0, i - 6):i].min() < .75 * s[i]: n += 1; u = t[i]
    v = (F > 0) & (E > .2 * r); st = 12 * np.log2(F[v] / 100); j = [abs(12 * np.log2(F[i] / F[i - 5])) for i in range(5, len(F)) if F[i] and F[i - 5]]; j = [10 * x for x in j if x < 9]
    q = [np.percentile(12 * np.log2(z / 100), 90) for a in np.arange(0, D, 1) if len(z := F[(t - t[0] >= a) & (t - t[0] < a + 1) & (F > 0)]) > 5]
    return {"sil": round(n / D, 2), "mov": round(float(np.median(j)), 1), "alto": round(float(np.percentile(st, 90) - np.median(st)), 1), "pico_var": round(float(np.std(q)), 1), "brillo": round(float(np.median(B[v])), 1), "hz": round(float(100 * 2 ** (np.median(st) / 12)))}


if __name__ == "__main__":
    for a in sys.argv[1:]: y, sr = librosa.load(a, sr=48000); print(a.split("/")[-2] + "/" + a.split("/")[-1], energia(y))
