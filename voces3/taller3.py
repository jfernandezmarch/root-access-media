"""Taller 3: narradores con EMPUJE de Short. Voces inventadas (VoxCPM2). Se elige la toma que más se parece en energía a 10 Shorts grandes (voces2/energia.py).
base <narrador> <grupo 0-2>  |  frases <voz>"""
import json, sys, time, glob, numpy as np, soundfile as sf, torch, librosa
from pathlib import Path
D = Path(__file__).parent; R = D.parent; sys.path[:0] = [str(R / "voces2"), str(R / "voces")]
import taller2 as T2; from energia import energia, GRANDES
E = ", native Castilian Spanish speaker from Spain, Madrid accent"
N = {"chico": ((140, 215), "A 24-year-old man, high-energy viral YouTube Shorts voice, urgent and excited, very fast, loud and close to the microphone, hits the key words hard, it is happening right now", "Hombre de 24 años, voz de Short viral, muchísima energía, urgente, muy rápido, pegado al micrófono, golpea las palabras clave, está pasando ahora mismo"),
     "pillo": ((120, 190), "A 30-year-old man, cheeky confident viral video voice, bright and projected, fast and punchy, teasing the listener as if he knows a crazy secret", "Hombre de 30 años, voz de vídeo viral, pícaro y seguro, brillante y proyectada, rápido y con golpes, provoca al que escucha como si supiera un secreto increíble"),
     "chica": ((200, 290), "A 23-year-old woman, high-energy viral YouTube Shorts voice, urgent and excited, very fast, close to the microphone, hits the key words hard, it is happening right now", "Mujer de 23 años, voz de Short viral, muchísima energía, urgente, muy rápida, pegada al micrófono, golpea las palabras clave, está pasando ahora mismo")}
N["lleno"] = ((125, 195), "A 26-year-old man, viral video voice, warm full chest voice, close to the microphone, tense and urgent without shouting, fast, forward momentum, hits the key words hard, hooked by what is happening", "Hombre de 26 años, voz de vídeo viral, llena y cálida, de pecho, pegada al micrófono, tensa y urgente sin gritar, rápido, siempre hacia delante, golpea las palabras clave")
N["llena"] = ((185, 260), "A 26-year-old woman, viral video voice, warm full chest voice, close to the microphone, tense and urgent without shouting, fast, forward momentum, hits the key words hard, hooked by what is happening", "Mujer de 26 años, voz de vídeo viral, llena y cálida, de pecho, pegada al micrófono, tensa y urgente sin gritar, rápida, siempre hacia delante, golpea las palabras clave")
REF2 = "En esta casa hay cinco puertas, y detrás de una hay algo que hace un ruido rarísimo. ¿Y qué hace mi amigo? Abrir la primera. Cierro de golpe, pero ya es tarde, porque lo que había dentro acaba de decir mi nombre. ¡Y yo no se lo había dicho a nadie!"
REF = "¡No, no, no, no abras! ¡Escúchame! En esta casa hay cinco puertas, y detrás de una hay algo que hace un ruido rarísimo. ¿Y qué hace mi amigo? ¡Abrir la primera! ¡Corre, cierra, cierra, que ya empieza!"


def nota(q, narr, hz=None):
    n = 3 * min(3.6, q["natural"]) - 1.3 * max(0, q["fallos_pct"] - 6) - (0 if q["zeta_pct"] is None else .22 * (100 - q["zeta_pct"]))
    if narr:
        for k, (a, b) in GRANDES.items():
            if k == "pico_var": continue
            a, b = (4.8, 6.2) if k == "sil" else (a, b); n -= 7 * min(3, max(0, a - q["e"][k], q["e"][k] - b) / (b - a))
    else: n += min(14, q["variacion_st"]) * .6
    if hz: n -= .3 * max(0, hz[0] - q["e"]["hz"], q["e"]["hz"] - hz[1])
    return round(n, 1)


if __name__ == "__main__":
    modo, v = sys.argv[1:3]; torch.set_num_threads(4); d = D / v; d.mkdir(exist_ok=True); t0 = time.time()
    from faster_whisper import WhisperModel
    from voxcpm import VoxCPM
    REF = REF2 if v in ("lleno", "llena") else REF; wh = WhisperModel("small", device="cpu", compute_type="int8"); m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False); sr = m.tts_model.sample_rate
    def di(t, s, **k):
        torch.manual_seed(s); x = np.asarray(m.generate(text=t, cfg_value=2.0, inference_timesteps=10, max_len=600, retry_badcase_max_times=2, **k), np.float32); return T2.suave(x / max(1e-5, float(np.abs(x).max())) * .9, sr, .12)
    def fi(x, t): return {**T2.ficha(x, sr, t, wh), "e": {k: float(z) for k, z in energia(x, sr).items()}}
    if modo == "base":
        hz, en, es = N[v]; g = int(sys.argv[3]); L = []
        for k in range(5):
            s = 900 + 100 * g + 13 * k; x = di((f"({es}, español de España, acento de Madrid)" if k % 2 else f"({en}{E})") + REF, s)
            if len(x) < 4 * sr: continue
            q = fi(x, REF); n = nota(q, True, hz); L.append((n, x, q, s)); print(v, s, n, q, round(time.time() - t0), flush=True)
        n, x, q, s = max(L, key=lambda z: z[0]); sf.write(d / f"cand_{g}.wav", x, sr); (d / f"cand_{g}.json").write_text(json.dumps({"nota": n, "semilla": s, "medidas": q}, ensure_ascii=False)); sys.exit()
    if v in N:
        c = max(glob.glob(str(d / "cand_*.json")), key=lambda f: json.load(open(f))["nota"]); ref, rt = c.replace(".json", ".wav"), REF; h = json.load(open(c))["medidas"]["e"]["hz"]; hz = (h * .9, h * 1.22)
    else: ref, rt, hz, c = str(R / "voces2" / v / "ref.wav"), json.loads((R / "voces2" / v / "ficha.json").read_text())["ref_texto"], None, "voces2"
    out = []
    for i, (w, t) in enumerate(json.loads((D / "escena.json").read_text())):
        if w != v and not (w == "N" and v in N): continue
        op = []
        for k in range(5):
            x = di(t, 40 + i + 31 * k, reference_wav_path=ref, prompt_wav_path=ref, prompt_text=rt)
            if len(x) < .2 * sr: continue
            q = fi(x, t) if len(x) > sr else {**T2.ficha(x, sr, t, wh), "e": {"hz": 0}}; n = nota(q, w == "N", hz if w == "N" else None); op.append((n, x, q)); print("  ", i, n, q, round(time.time() - t0), flush=True)
        n, x, q = max(op, key=lambda z: z[0]); sf.write(d / f"{i:02d}.wav", x, sr); out.append({"i": i, "t": t, "nota": n, **q})
    (d / "ficha.json").write_text(json.dumps({"id": v, "base": Path(c).name, "frases": out}, ensure_ascii=False, indent=1))
