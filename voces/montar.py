"""Monta voces/escenas/<nombre>/ en un mp3. python voces/montar.py puerta salida.mp3"""
import json, subprocess as S, sys, tempfile
from pathlib import Path
d = Path(__file__).parent; n = sys.argv[1]; g = json.loads((d / "escenas" / f"{n}.json").read_text()); m = json.loads((d / "escenas" / n / "medidas.json").read_text())
TONO = {"nino": .86, "amigo": .91, "abuela": .95}      # <1 baja tono y timbre: menos infantil
META = {"chico": 222, "nino": 235, "vecina": 215, "madre": 205, "amigo": 200, "abuela": 200, "villano": 145, "nina": 225}
with tempfile.TemporaryDirectory() as t:
    L = []
    for i, q in enumerate(m):
        v = q["voz"]; k = TONO.get(v, 1); r = max(.85, min(1.22, META[v] / q["ppm"])); f = Path(t) / f"{i:02d}.wav"
        tel = "highpass=f=400,lowpass=f=3200," if q["t"].startswith("Cariño, salgo") else ""
        S.run(["ffmpeg", "-v", "error", "-y", "-i", d / "escenas" / n / f"{i:02d}_{v}.wav", "-af", f"aresample=48000,asetrate={int(48000*k)},aresample=48000,atempo={r/k:.4f},{tel}loudnorm=I=-16:TP=-1.5,aresample=48000,apad=pad_dur={g['hueco'] + (.25 if i in (3, 12) else 0)}", "-ac", "1", "-ar", "48000", f], check=True); L.append(f"file '{f}'")
    (Path(t) / "l.txt").write_text("\n".join(L)); S.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", Path(t) / "l.txt", "-b:a", "160k", sys.argv[2]], check=True)
