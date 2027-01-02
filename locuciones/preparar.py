"""Voz D → un archivo por escena. python locuciones/preparar.py <slug> <carpeta del proyecto> [--toma linea=archivo …]
Elige toma, iguala el tono (mediana 112 Hz) y el ritmo, da melodía, suaviza los finales de frase, corta por escenas en los silencios y deja pausas de 0,45 s (coma o punto) y 0,8 s (fin de párrafo)."""
import json, subprocess, sys, numpy as np, soundfile as sf
from pathlib import Path
D = Path(__file__).parent; sys.path[:0] = [str(D.parent / "voces6")]
from melodia import melodia
from medir import medir
slug, pro = sys.argv[1], Path(sys.argv[2]); fija = dict(a.split("=") for a in sys.argv[4:]) if len(sys.argv) > 4 else {}
T = [x["t"] for x in json.loads((D / slug / "texto.json").read_text())]; E = json.loads((pro / "escenas.json").read_text()); out = pro / "voz"; out.mkdir(exist_ok=True); HZ, RIT = 112, 166
grupos, k = [], 0
for t in T:
    g = []
    while " ".join(g) != t: g.append(E[k]); k += 1; assert t.startswith(" ".join(g)), (t, g)
    grupos.append(g)
def silencios(x, sr):
    h = sr // 100; m = len(x) // h; r = np.sqrt((x[:m * h].reshape(m, h) ** 2).mean(1)); q = r < .035 * np.percentile(np.abs(x), 99); S = []; i = 0
    while i < m:
        j = i
        while j < m and q[j] == q[i]: j += 1
        if q[i]: S.append((i / 100, j / 100))
        i = j
    return S, m / 100
orden, todo = [], []; _p = D / slug / 'tomas' / 'palabras.json'; PAL = json.loads(_p.read_text()) if _p.exists() else {}
for i, t in enumerate(T):
    F = json.loads((D / slug / "tomas" / f"{i}.json").read_text()); f = next(p for p in F if p["f"] == fija[str(i)]) if str(i) in fija else max((p for p in F if "estilo" in p["f"]), key=lambda p: p["nota"] - .25 * max(0, 9 - p["variacion_st"]) - .3 * max(0, p["variacion_st"] - 14))
    x, sr = sf.read(D / slug / "tomas" / f"{f['f']}.wav", dtype="float32"); kk = min(1.85, max(1.0, 13 / f["variacion_st"])); y = melodia(x, sr, kk, HZ / f["tono_hz"], lo=75, hi=300, final=.55); te = min(1.10, max(.86, RIT / f["ppm"]))
    sf.write("/tmp/_a.wav", y, sr); subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "/tmp/_a.wav", "-af", f"atempo={te:.3f}", "-ar", "44100", "/tmp/_b.wav"], check=True); y, sr = sf.read("/tmp/_b.wav", dtype="float32"); S, dur = silencios(y, sr)
    a0 = S[0][1] if S and S[0][0] == 0 else 0; z0 = S[-1][0] if S and abs(S[-1][1] - dur) < .05 else dur; In = [s for s in S if s[0] > a0 + .05 and s[1] < z0 - .05 and s[1] - s[0] >= .12]; g = grupos[i]; tot = sum(map(len, g)); cortes = []
    if len(g) > 1:                              # mejor reparto: cada escena a un ritmo parecido, cortando en silencios largos
        from itertools import combinations
        voz = lambda u, w: (w - u) - sum(max(0, min(w, q[1]) - max(u, q[0])) for q in S)            # segundos hablados
        cps = tot / max(.1, voz(a0, z0)); In = sorted(sorted(In, key=lambda s: s[0] - s[1])[:14])
        def coste(cs): b = [(a0, a0), *cs, (z0, z0)]; return sum((voz(b[j][1], b[j + 1][0]) * cps / len(g[j]) - 1) ** 2 for j in range(len(g))) * 3 - sum(min(.7, c[1] - c[0]) for c in cs)
        cortes = list(min(combinations(In, len(g) - 1), key=coste)); W = PAL.get(f["f"], [])
        if len(W) == len(t.split()):                     # tiempos reales de cada palabra (alinear.py)
            cortes, n0 = [], 0
            for e in g[:-1]: n0 += len(e.split()); u, w = W[n0 - 1][2] / te, W[n0][1] / te; c = (u + w) / 2; cortes.append(max((q for q in S if q[0] < w + .25 and q[1] > u - .25), key=lambda q: q[1] - q[0] - .3 * abs((q[0] + q[1]) / 2 - c), default=(c, c)))
        else: print("  sin alinear:", i)
    ini = [a0] + [c[1] for c in cortes]; fin = [c[0] for c in cortes] + [z0]
    for j, e in enumerate(g):
        b = y[int(max(0, ini[j] - .03) * sr):int((fin[j] + .09) * sr)].copy(); n = int(.012 * sr); b[:n] *= np.linspace(0, 1, n); m = int(.07 * sr); b[-m:] *= np.linspace(1, 0, m); b = b / (np.sqrt((b[np.abs(b) > .02] ** 2).mean()) + 1e-6) * .13; b = np.tanh(b * 1.15) / 1.15
        b = np.concatenate([b, np.zeros(int((.80 if j == len(g) - 1 else .40 if e[-1] in ".?!" else .12) * sr), np.float32)]); n_ = f"{len(orden):02d}.ogg"; sf.write("/tmp/_c.wav", b, sr); subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "/tmp/_c.wav", "-c:a", "libvorbis", "-q:a", "7", str(out / n_)], check=True); orden.append({"f": n_, "t": e, "s": round(len(b) / sr, 2), "cps": round(len(e) / (len(b) / sr), 1)}); todo.append(b)
    print(i, f["f"], "k", round(kk, 2), "ritmo", round(te, 2), [(o["s"], o["cps"]) for o in orden[-len(g):]])
(out / "orden.json").write_text(json.dumps(orden, ensure_ascii=False, indent=0)); y = np.concatenate(todo); sf.write("/tmp/voz_entera.wav", y, sr); import re; print("palabras/min", round(sum(len(re.findall(r"\w+", t)) for t in T) / (len(y) / sr / 60)), medir(y, sr))
