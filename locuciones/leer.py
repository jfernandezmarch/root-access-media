"""Voz D (narrador de largos, voz inventada): lee una línea de locuciones/<slug>/texto.json. python locuciones/leer.py <slug> <linea>"""
import json, sys, time, numpy as np, soundfile as sf, torch
from pathlib import Path
D = Path(__file__).parent; R = D.parent; sys.path[:0] = [str(R / "voces2"), str(R / "voces"), str(R / "voces6")]
import taller2 as T2
slug, i = sys.argv[1], int(sys.argv[2]); b = "villano"; Q = json.loads((D / slug / "texto.json").read_text())[i]; est, t = Q["est"], Q["t"]; ref = str(R / "voces2" / b / "ref.wav"); rt = json.loads((R / "voces2" / b / "ficha.json").read_text())["ref_texto"]
d = D / slug / "tomas"; d.mkdir(exist_ok=True); torch.set_num_threads(4)
from faster_whisper import WhisperModel
from voxcpm import VoxCPM
wh = WhisperModel("small", device="cpu", compute_type="int8"); m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False); sr = m.tts_model.sample_rate; L = []
for k in range(7):
    torch.manual_seed(900 + 37 * k + i); modo = "fiel" if k == 6 else "estilo"; a = time.time()
    kw = dict(text=f"(calm storyteller, unhurried, {est}){t}", reference_wav_path=ref) if k < 6 else dict(text=t, reference_wav_path=ref, prompt_wav_path=ref, prompt_text=rt)
    x = np.asarray(m.generate(cfg_value=2.0, inference_timesteps=12, max_len=900, retry_badcase_max_times=2, **kw), np.float32); x = T2.suave(x / max(1e-5, float(np.abs(x).max())) * .9, sr, .9)
    if len(x) < 2 * sr: continue
    q = T2.ficha(x, sr, t, wh); n = round(4 * min(3.8, q["natural"]) - 2 * max(0, q["fallos_pct"] - 4) - .2 * (100 - (q["zeta_pct"] or 0)) - max(0, 7 - q["variacion_st"]) - .05 * max(0, q["ppm"] - 185) - .15 * max(0, 115 - q["tono_hz"], q["tono_hz"] - 145), 1)
    L.append((n, modo, k, x, q)); print(b, i, k, modo, n, q, round(time.time() - a), flush=True)
F = []
for modo in ("fiel", "estilo"):
    for p, (n, mo, k, x, q) in enumerate(sorted([z for z in L if z[1] == modo], key=lambda z: -z[0])[:3]): sf.write(d / f"{i}_{modo}{p}.wav", x, sr); F.append({"f": f"{i}_{modo}{p}", "nota": n, "toma": k, **q})
(d / f"{i}.json").write_text(json.dumps(F, ensure_ascii=False, indent=1))
