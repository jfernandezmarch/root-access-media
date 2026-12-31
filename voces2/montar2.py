"""Monta la escena con las tomas de voces2 (sin tocar el tono: nada de trucos que suenen a robot). python voces2/montar2.py salida.mp3"""
import json, subprocess as S, sys, tempfile
from pathlib import Path
D = Path(__file__).parent; g = json.loads((D.parent / "voces/escenas/puerta.json").read_text())["lineas"]; PPM = {"chico": 205, "vecina": 205, "villano": 150, "nino": 210, "madre": 195, "amigo": 200, "abuela": 180, "nina": 195}
SIN = {int(a) for a in sys.argv[2:]}      # líneas que se saltan
with tempfile.TemporaryDirectory() as t:
    L = []
    for i, (v, x) in enumerate(g):
        if not (D / v / f"{i:02d}.wav").exists() or i in SIN: continue
        q = next(z for z in json.loads((D / v / "ficha.json").read_text())["frases"] if z["i"] == i); r = max(.86, min(1.14, PPM[v] / q["ppm"])); f = Path(t) / f"{i:02d}.wav"
        tel = "highpass=f=350,lowpass=f=3400," if i == 12 else ""
        S.run(["ffmpeg", "-v", "error", "-y", "-i", D / v / f"{i:02d}.wav", "-af", f"atempo={r:.3f},highpass=f=70,{tel}acompressor=threshold=-20dB:ratio=2.2:attack=8:release=120,loudnorm=I=-16:TP=-1.5,aresample=48000,apad=pad_dur={.38 if i in (3, 11, 12) else .12}", "-ac", "1", "-ar", "48000", f], check=True); L.append(f"file '{f}'")
    (Path(t) / "l.txt").write_text("\n".join(L)); S.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", Path(t) / "l.txt", "-b:a", "192k", sys.argv[1]], check=True)
