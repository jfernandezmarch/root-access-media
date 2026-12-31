"""Un diálogo entero con las voces de la biblioteca. python voces/escena.py puerta  ->  voces/escenas/puerta/NN_voz.wav + medidas.json"""
import json, sys, numpy as np, soundfile as sf, torch, librosa
from pathlib import Path
import taller as T
from faster_whisper import WhisperModel
from qwen_tts import Qwen3TTSModel
d = Path(__file__).parent; g = json.loads((d / "escenas" / f"{sys.argv[1]}.json").read_text(encoding="utf-8")); out = d / "escenas" / sys.argv[1]; out.mkdir(exist_ok=True)
torch.set_num_threads(4); wh = WhisperModel("small", device="cpu", compute_type="int8"); m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32); pr, res = {}, []
for i, (v, t) in enumerate(g["lineas"]):
    if v not in pr:
        x, sr = sf.read(d / v / "ref.wav", dtype="float32"); pr[v] = m.create_voice_clone_prompt(ref_audio=(x, sr), ref_text=json.loads((d / v / "ficha.json").read_text())["ref_texto"])
    mejor = None
    for k in range(4):                     # se queda con la toma que se entiende y que tiene más vida
        torch.manual_seed(77 + i + 50 * k); w, sr = m.generate_voice_clone(text=t, language="Spanish", voice_clone_prompt=pr[v]); y = np.asarray(w[0], np.float32); y = T.aprieta(y / max(1e-5, np.abs(y).max()) * .9, sr, .11); q = T.mide(y, sr, t, wh); nota = 2 * q["fallos_pct"] - 1.5 * min(15, q["variacion_st"])
        if mejor is None or nota < mejor[0]: mejor = (nota, y, q)
    sf.write(out / f"{i:02d}_{v}.wav", mejor[1], sr); res.append({"voz": v, "t": t, **mejor[2]}); print(res[-1], flush=True)
(out / "medidas.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
