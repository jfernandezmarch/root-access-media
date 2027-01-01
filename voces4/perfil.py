"""Perfil de entonación. TUYA = rango medido en 5 Shorts de Jordi (ritmo, golpes, cierre de frase). Es un patrón de interpretación, no el timbre de nadie."""
import sys, numpy as np, librosa
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "voces2")); from energia import energia
TUYA = {"sil": (3.56, 4.03), "mov": (23.6, 28.4), "alto": (8.5, 12.6), "pico_var": (5.3, 6.4), "brillo": (-14.9, -12.1), "hz": (135, 178), "caida": (1.0, 6.1), "recorrido": (12.8, 20.5), "callado": (10, 18)}
PESO = {"sil": 1.3, "mov": .6, "alto": 1.5, "pico_var": .8, "brillo": .6, "hz": 1, "caida": 1.4, "recorrido": 1.3, "callado": .8}


def perfil(y, sr):
    if sr != 48000: y = librosa.resample(y, orig_sr=sr, target_sr=48000); sr = 48000
    e = {k: float(v) for k, v in energia(y, sr).items()}; z = librosa.resample(y, orig_sr=sr, target_sr=16000); f0, v, _ = librosa.pyin(z, fmin=70, fmax=400, sr=16000, frame_length=1024, hop_length=160); st = 12 * np.log2(np.where(v, f0, np.nan) / 100)
    r = librosa.feature.rms(y=z, frame_length=400, hop_length=160)[0][:len(st)]; q = r < .04 * np.percentile(r, 98); T, i = [], 0
    while i < len(q):
        if q[i]: i += 1; continue
        j = i
        while j < len(q) and not q[j:j + 12].all(): j += 1
        s = st[i:j]; s = s[~np.isnan(s)]
        if j - i > 50 and len(s) > 25: T.append((np.median(s[:12]) - np.median(s[-12:]), np.percentile(s, 95) - np.percentile(s, 5)))
        i = j + 1
    T = np.array(T or [(0, 0)]); return {**e, "caida": round(float(np.median(T[:, 0])), 1), "recorrido": round(float(np.median(T[:, 1])), 1), "callado": round(float(100 * q.mean()))}


def lejos(p): return round(sum(PESO[k] * min(3, max(0, a - p[k], p[k] - b) / (b - a)) for k, (a, b) in TUYA.items()), 2)      # 0 = dentro del patrón en todo


if __name__ == "__main__":
    for f in sys.argv[1:]: y, sr = librosa.load(f, sr=48000); p = perfil(y, sr); print(f.split("/")[-1], "lejos", lejos(p), p)
