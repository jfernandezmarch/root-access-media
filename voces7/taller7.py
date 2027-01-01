"""Narrador con zetas de España y vida. Parte de bases INVENTADAS con acento comprobado. python voces7/taller7.py <base> <linea>"""
import json, sys, time, numpy as np, soundfile as sf, torch
from pathlib import Path
D = Path(__file__).parent; R = D.parent; sys.path[:0] = [str(R / "voces2"), str(R / "voces"), str(R / "voces6")]
import taller2 as T2
TXT = [("intrigued, hooking the listener, a question and then a slow reveal", "¿Tú abrirías? Son las once de la noche, llueve a cántaros, y alguien acaba de dar tres golpes en la puerta. Despacio. Como si no tuviera ninguna prisa."),
 ("amused, playful, counting", "Dentro hay doce personas, una sola chimenea y nueve camas. Haz la cuenta. Esta noche, alguien va a dormir con un desconocido."),
 ("quiet suspense, then relief", "La dueña coge el candil y se acerca. ¿Quién va?, dice. Y fuera, nada. Solo la lluvia. Y entonces, una voz: gente de paz."),
 ("curious, tender", "Abre. Es un chico empapado, con una caja pequeña entre los brazos. No la suelta. Ni para cenar, ni para calentarse las manos."),
 ("intrigued, acting the two voices, smiling", "¿Qué llevas ahí?, le pregunta el arriero. Y el chico, que no ha dicho una palabra en toda la noche, sonríe por primera vez. Algo que pesa muy poco, contesta. Y que vale más que esta casa."),
 ("warm, smiling, reassuring", "Tranquilo. Lo vas a saber antes de que amanezca. Pero primero hay que cenar. Hace frío, la sopa está caliente, y queda una cama. Una. La tuya.")]
b, i = sys.argv[1], int(sys.argv[2]); est, t = TXT[i]; ref = str(R / "voces2" / b / "ref.wav"); rt = json.loads((R / "voces2" / b / "ficha.json").read_text())["ref_texto"]
d = D / b; d.mkdir(exist_ok=True); torch.set_num_threads(4)
from faster_whisper import WhisperModel
from voxcpm import VoxCPM
wh = WhisperModel("small", device="cpu", compute_type="int8"); m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False); sr = m.tts_model.sample_rate; L = []
for k in range(8):
    torch.manual_seed(700 + 37 * k + i); modo = "estilo" if k % 2 else "fiel"; a = time.time()
    kw = dict(text=f"(calm storyteller, unhurried, {est}){t}", reference_wav_path=ref) if k % 2 else dict(text=t, reference_wav_path=ref, prompt_wav_path=ref, prompt_text=rt)
    x = np.asarray(m.generate(cfg_value=2.0, inference_timesteps=12, max_len=900, retry_badcase_max_times=2, **kw), np.float32); x = T2.suave(x / max(1e-5, float(np.abs(x).max())) * .9, sr, .9)
    if len(x) < 2 * sr: continue
    q = T2.ficha(x, sr, t, wh); n = round(4 * min(3.8, q["natural"]) - 2 * max(0, q["fallos_pct"] - 4) - .2 * (100 - (q["zeta_pct"] or 0)) - max(0, 7 - q["variacion_st"]) - .05 * max(0, q["ppm"] - 190), 1)
    L.append((n, modo, k, x, q)); print(b, i, k, modo, n, q, round(time.time() - a), flush=True)
F = []
for modo in ("fiel", "estilo"):
    for p, (n, mo, k, x, q) in enumerate(sorted([z for z in L if z[1] == modo], key=lambda z: -z[0])[:2]): sf.write(d / f"{i}_{modo}{p}.wav", x, sr); F.append({"f": f"{i}_{modo}{p}", "nota": n, "toma": k, **q})
(d / f"{i}.json").write_text(json.dumps(F, ensure_ascii=False, indent=1))
