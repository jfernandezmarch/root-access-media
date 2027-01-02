"""Tiempos de cada palabra en las tomas (faster-whisper). python locuciones/alinear.py <slug> → tomas/palabras.json"""
import json, sys
from pathlib import Path
import librosa
from faster_whisper import WhisperModel
d = Path(__file__).parent / sys.argv[1] / "tomas"; m = WhisperModel("medium", device="cpu", compute_type="int8"); R = {}
T = [x["t"] for x in json.loads((d.parent / "texto.json").read_text())]
for f in sorted(d.glob("*_estilo[01].wav")):
    s, _ = m.transcribe(librosa.load(str(f), sr=16000)[0], language="es", word_timestamps=True, initial_prompt=T[int(f.name.split("_")[0])]); R[f.stem] = [[w.word.strip(), round(w.start, 2), round(w.end, 2)] for x in s for w in x.words]; print(f.stem, " ".join(w[0] for w in R[f.stem]), flush=True)
(d / "palabras.json").write_text(json.dumps(R, ensure_ascii=False))
