"""base <estilo> <grupo> | frases <puesto 0-2>. Voz inventada (VoxCPM2), párrafos enteros de una vez para que la entonación sea seguida."""
import json, sys, time, glob, numpy as np, soundfile as sf, torch
from pathlib import Path
D = Path(__file__).parent; R = D.parent; sys.path[:0] = [str(D), str(R / "voces2"), str(R / "voces")]
import taller2 as T2; from perfil import perfil, lejos
S = ", native Castilian Spanish speaker from Spain, Madrid accent"
EST = {
 "colega": "A 27-year-old man sending a funny voice message to his best friend, casual everyday speech, not reading, not narrating, big pitch jumps on the funny words, sentences land firmly downward",
 "comico": "A 30-year-old stand-up comedian on stage, conversational, cheeky, exaggerated emphasis on punch words, short beats before the punchline, sentences end low and firm",
 "gamer": "A 25-year-old video creator talking to camera, spontaneous, expressive, amused and indignant, very marked emphasis, big contrast between high and low pitch, firm sentence endings",
 "cotilleo": "A 28-year-old man telling juicy gossip to friends at a bar, incredulous, lively, natural spontaneous speech, strong emphasis, pitch leaps up in surprise and drops firmly at the end"}
REF = "Mi vecino dice que su gato habla. Vale. Pues ayer llamo a su puerta, y me abre el gato. ¡El gato! Con zapatillas. Y me dice: a estas horas no, por favor. ¿Y qué hago yo? Pues pedirle perdón. Al gato. Que encima tenía razón."
TXT = ["En mi pueblo, si pides perdón y no lo sientes, el suelo te traga. Y a mi mejor amigo se lo está tragando por mi culpa. Mi vecino de arriba lo decía todas las noches: ¡perdón por el ruido! Ahora es mi vecino de abajo.",
       "El fontanero pidió perdón por el retraso, y no lo vemos desde marzo. Se hunden hasta los carteles de las obras. Pero si lo sientes de verdad, pasa lo contrario.",
       "Un día, mi abuela pisó sin querer al ladrón del barrio. ¡Ay, perdona, hijo! Y el ladrón salió disparado como un corcho. Por si acaso, yo no pedía perdón nunca. Ni cuando me cargué la maceta de la profe."]


def nota(q): return round(-10 * q["lejos"] + 2 * min(3.4, q["natural"]) - 1.5 * max(0, q["fallos_pct"] - 5) - (0 if q["zeta_pct"] is None else .25 * (100 - q["zeta_pct"])), 1)


if __name__ == "__main__":
    torch.set_num_threads(4); t0 = time.time()
    from faster_whisper import WhisperModel
    from voxcpm import VoxCPM
    wh = WhisperModel("small", device="cpu", compute_type="int8"); m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False); sr = m.tts_model.sample_rate
    def di(t, s, **k):
        torch.manual_seed(s); x = np.asarray(m.generate(text=t, cfg_value=2.0, inference_timesteps=10, max_len=900, retry_badcase_max_times=2, **k), np.float32); return T2.suave(x / max(1e-5, float(np.abs(x).max())) * .9, sr, .2)
    def fi(x, t): p = perfil(x, sr); return {**T2.ficha(x, sr, t, wh), "lejos": lejos(p), "p": p}
    if sys.argv[1] == "base":
        v, g = sys.argv[2], int(sys.argv[3]); L = []
        for k in range(6):
            s = 3000 + 100 * g + 17 * k; x = di(f"({EST[v]}{S}){REF}", s)
            if len(x) < 5 * sr: continue
            q = fi(x, REF); L.append((nota(q), x, q)); print(v, s, L[-1][0], q, round(time.time() - t0), flush=True)
        n, x, q = max(L, key=lambda z: z[0]); sf.write(D / f"base_{v}_{g}.wav", x, sr); (D / f"base_{v}_{g}.json").write_text(json.dumps({"nota": n, "estilo": v, **q}, ensure_ascii=False)); sys.exit()
    k = int(sys.argv[2]); mejor = {}
    for f in glob.glob(str(D / "base_*.json")):
        j = json.load(open(f)); j["f"] = f
        if j["estilo"] not in mejor or j["nota"] > mejor[j["estilo"]]["nota"]: mejor[j["estilo"]] = j
    b = sorted(mejor.values(), key=lambda j: -j["nota"])[k]; ref = b["f"].replace(".json", ".wav"); out = []
    for i, t in enumerate(TXT):
        op = []
        for a in range(7):
            x = di(t, 70 + i + 41 * a, reference_wav_path=ref, prompt_wav_path=ref, prompt_text=REF)
            if len(x) < 4 * sr: continue
            q = fi(x, t); op.append((nota(q), x, q)); print(i, op[-1][0], q, round(time.time() - t0), flush=True)
        n, x, q = max(op, key=lambda z: z[0]); sf.write(D / f"voz{k}_{i}.wav", x, sr); out.append({"nota": n, **q})
    (D / f"voz{k}.json").write_text(json.dumps({"base": Path(ref).name, "estilo": b["estilo"], "parrafos": out}, ensure_ascii=False, indent=1))
