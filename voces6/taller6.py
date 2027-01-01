"""Voz de narrador para largos, hacia el patron de los canales ganadores (voces inventadas). python voces6/taller6.py <voz> <lote>: 6 bases, elige la mejor y lee el texto de prueba."""
import json, sys, time, numpy as np, soundfile as sf, torch
from pathlib import Path
D = Path(__file__).parent; R = D.parent; sys.path[:0] = [str(R / "voces2"), str(R / "voces")]
import taller2 as T2
S = ", native Castilian Spanish speaker from Spain, close to the microphone, very quiet room"
S = ", native Castilian Spanish speaker from Madrid, Spain, clear Spanish theta sound, close microphone, quiet room"
V = {"velada": ((75, 115), "A 50-year-old man with a deep, warm voice, telling a story by the fire at night, calm and intimate but with natural, varied melody, as if talking to one person"),
     "documental": ((85, 120), "A 42-year-old man with a low, clear, warm voice, narrating a true story, calm, curious and engaged, with natural varied melody and firm sentence endings")}
REF = "Cierra la puerta despacio, que hace frío. Así. Deja la capa junto al fuego y acércate. Hace una noche de perros, pero aquí dentro no pasa nada. Hay lumbre, hay cena, y nadie tiene prisa."
TXT = ["Llevas todo el día andando, y la lluvia empezó hace dos horas. Al principio era poca cosa. Ahora el camino es barro, y el barro pesa.",
       "Entonces ves una luz. Una sola, pequeña, al final de la cuesta. Es una venta. En mil seiscientos cinco hay una cada media jornada, y ninguna tiene fama de cómoda.",
       "Llamas dos veces. Dentro se oye una silla, unos pasos lentos, y la voz de una mujer que pregunta quién va. Tú dices lo que dice todo el mundo: gente de paz.",
       "La puerta se abre, y lo primero que llega es el olor. Leña de encina, sopa de ajo, y lana mojada que se seca junto al fuego. Queda una cama, te dice. Pero tendrás que compartirla.",
       "Nadie se extraña. En invierno, compartir cama con un desconocido no es mala suerte. Es calor. Así que dejas las botas en la ceniza, te sientas, y por primera vez en todo el día, no tienes que ir a ninguna parte."]


def nota(q, hz): return round(4 * min(3.8, q["natural"]) - 1.5 * max(0, q["fallos_pct"] - 5) - (0 if q["zeta_pct"] is None else .15 * (100 - q["zeta_pct"])) - .3 * max(0, hz[0] - q["tono_hz"], q["tono_hz"] - hz[1]) - 1.2 * max(0, 8 - q["variacion_st"], q["variacion_st"] - 13) - .08 * max(0, q["ppm"] - 160), 1)


v, lote = sys.argv[1], int(sys.argv[2]); hz, desc = V[v]; d = D / f"{v}{lote}"; d.mkdir(exist_ok=True); torch.set_num_threads(4); t0 = time.time()
from faster_whisper import WhisperModel
from voxcpm import VoxCPM
wh = WhisperModel("small", device="cpu", compute_type="int8"); m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False); sr = m.tts_model.sample_rate
def di(t, s, **k):
    torch.manual_seed(s); x = np.asarray(m.generate(text=t, cfg_value=2.0, inference_timesteps=10, max_len=900, retry_badcase_max_times=2, **k), np.float32); return T2.suave(x / max(1e-5, float(np.abs(x).max())) * .9, sr, .9)
L = []
for s in range(6):
    x = di(f"({desc}{S}){REF}", 1000 * lote + 21 + 19 * s)
    if len(x) > 4 * sr: q = T2.ficha(x, sr, REF, wh); L.append((nota(q, hz), x, q)); print(v, s, L[-1][0], q, round(time.time() - t0), flush=True)
n, x, q = max(L, key=lambda z: z[0]); sf.write(d / "ref.wav", x, sr); R_ = {"voz": v, "descripcion": desc, "base": q, "frases": []}; ta = tg = 0
for i, t in enumerate(TXT):
    op = []
    for k in range(3):
        a = time.time(); y = di(t, 300 + i + 17 * k, reference_wav_path=str(d / "ref.wav"), prompt_wav_path=str(d / "ref.wav"), prompt_text=REF); tg += time.time() - a; ta += len(y) / sr
        if len(y) > sr: p = T2.ficha(y, sr, t, wh); op.append((nota(p, hz), y, p)); print("  ", i, op[-1][0], p, flush=True)
    n, y, p = max(op, key=lambda z: z[0]); sf.write(d / f"{i}.wav", y, sr); R_["frases"].append({"nota": n, **p})
R_["segundos_de_calculo_por_segundo_de_voz"] = round(tg / max(1, ta), 1); (d / "ficha.json").write_text(json.dumps(R_, ensure_ascii=False, indent=1))
