"""Mezcla con empuje: sin huecos, voz pegada y pareja. python voces3/montar3.py <narrador> salida.mp3"""
import json, subprocess as S, sys, tempfile
from pathlib import Path
D = Path(__file__).parent; n, sal = sys.argv[1:3]; g = json.loads((D / "escena.json").read_text()); PPM = {"N": 238, "villano": 165, "madre": 185, "amigo": 215, "nino": 235, "vecina": 228}; C = {}
for v in {n, *(w for w, _ in g if w != "N")}: C[v] = {q["i"]: q for q in json.loads((D / v / "ficha.json").read_text())["frases"]}
with tempfile.TemporaryDirectory() as t:
    L = []
    for i, (w, x) in enumerate(g):
        v = n if w == "N" else w; r = max(.86, min(1.15, PPM[w] / max(1, C[v][i]["ppm"]))); r = 1 if len(x) < 25 else r; f = Path(t) / f"{i:02d}.wav"; br = C[v][i]["e"].get("brillo", -12)
        eq = f"equalizer=f=3000:t=o:w=1.6:g={-min(6, max(0, (br + 11) * .7)):.1f},equalizer=f=190:t=o:w=1.2:g={min(4, max(0, (br + 11) * .4)):.1f},"      # si sale fina, le da cuerpo
        tel = "highpass=f=350,lowpass=f=3400," if w == "madre" else ""
        S.run(["ffmpeg", "-v", "error", "-y", "-i", D / v / f"{i:02d}.wav", "-af", f"silenceremove=start_periods=1:start_threshold=-42dB,areverse,silenceremove=start_periods=1:start_threshold=-42dB,areverse,atempo={r:.3f},highpass=f=75,{eq}{tel}acompressor=threshold=-24dB:ratio=3.5:attack=4:release=70:makeup=3,loudnorm=I=-14:TP=-1.2,aresample=48000,apad=pad_dur={.22 if i in (9, 10) else .04}", "-ac", "1", "-ar", "48000", f], check=True); L.append(f"file '{f}'")
    (Path(t) / "l.txt").write_text("\n".join(L)); S.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", Path(t) / "l.txt", "-b:a", "192k", sal], check=True)
