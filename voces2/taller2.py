"""Taller 2: VoxCPM2 (Apache 2.0, 48 kHz). Voces INVENTADAS por descripción; no se clona a nadie.
Elige por acento de España (zetas), vida (recorrido del tono) y limpieza. UTMOS solo como suelo: castiga las voces actuadas (ElevenLabs saca 1,9-3,5). python voces2/taller2.py <personaje>|liston"""
import json, subprocess, sys, time, urllib.request, numpy as np, soundfile as sf, torch, librosa
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "voces")); import taller as T
D = Path(__file__).parent; SP = ", native speaker of Castilian Spanish from Spain, Madrid accent"
ACT = ", natural film acting, real spontaneous emotion, close studio microphone"
# id: (tono min, tono max, quién es, frase de base)
P = {
"chico": (105, 175, "A 25-year-old man with a natural medium-low voice, telling a friend something crazy that just happened, fast and lively", "En mi pueblo, para salir de casa tienes que esconderte de tu propia sombra. Si te toca, desapareces. Y hoy hace muchísimo sol. Corrí hasta la plaza sin mirar atrás, y entonces me acordé de una cosa: las llaves. Estaban dentro. Con la sombra."),
"amigo": (110, 190, "A 21-year-old man with a bright, slightly hoarse voice, playful, nervous", "Tío, escúchame, no te gires. Hay alguien detrás de ti. Vale, a la de tres corremos. Yo es que hoy no traía zapatillas para esto, te lo juro. ¿Qué hacemos? ¿Hacemos algo?"),
"nino": (150, 260, "A 15-year-old teenage boy whose voice has recently broken, slightly raspy, nervous", "Vale, no te enfades. Que he abierto la puerta. Solo un segundo. ¿Y cómo iba yo a saber que estaba detrás? Haz algo, que ya está en la cocina."),
"nina": (175, 265, "A 17-year-old girl with a dry, sarcastic, medium voice, confident", "Os lo dije. Tres veces. ¿Y qué hicisteis? Abrir la puerta. Genial. Ahora hacedme caso, porque no lo voy a decir otra vez. ¿Quién ha apagado la luz de la cocina?"),
"madre": (155, 235, "A 45-year-old woman with a warm, full, slightly husky voice, a mother with strong character about to lose her patience", "¿Dónde estabas? No, no me lo cuentes. Mírame a la cara. ¿Has abierto la puerta? Te lo dije cien veces, que no la abrieras. Coge las zapatillas y no hagas ruido, que ya empieza."),
"abuela": (130, 225, "A 75-year-old woman with a deep, cracked, authoritative voice, dry humour, afraid of nothing", "A las tres no se abre. ¿El cartero? ¿A las tres de la madrugada? Mira, hijo, yo he enterrado a cinco monstruos detrás del pozo, y ninguno hacía tanto ruido como tú. Cierra, y cena."),
"vecina": (155, 245, "A 58-year-old woman, gossipy neighbour, slightly hoarse voice, talking fast in confidence", "Yo no digo nada, ¿eh? Pero en esa casa entran cinco y salen tres. Todas las noches, a las doce. ¿Y sabes qué es lo peor? Que el cuarto me saluda desde la terraza y me dice: vecina, qué buena cena."),
"villano": (80, 140, "A 48-year-old man with a soft, deep, very polite voice, calm and smiling, quietly menacing", "Tranquilo, chaval. Nadie te va a hacer daño. Es solo que cerramos a las seis. Y son las seis y un minuto. Mañana abrimos a las nueve."),
"jefe": (90, 165, "A 50-year-old man with a powerful, dry baritone voice, a policeman giving orders", "Que nadie se mueva. Tú, el de la planta. ¿Desde cuándo las plantas llevan zapatillas? Contesta. Cerrad las puertas. De aquí no sale nadie hasta que aparezcan las doce cervezas."),
}
ES = {'chico': 'Hombre de 25 años, voz natural medio-grave, cuenta a un amigo algo increíble que le acaba de pasar, rápido y con vida', 'amigo': 'Chico de 21 años, voz alegre y algo ronca, bromista y nervioso', 'nino': 'Adolescente de 15 años con la voz recién cambiada, algo rasposa, nervioso', 'nina': 'Chica de 17 años, voz media, seca y sarcástica, muy segura', 'madre': 'Mujer de 45 años, voz cálida y con cuerpo, algo ronca, madre con carácter a punto de perder la paciencia', 'abuela': 'Mujer de 75 años, voz grave y rota, con autoridad y humor seco', 'vecina': 'Mujer de 58 años, vecina cotilla, voz algo ronca, habla deprisa y en confidencia', 'villano': 'Hombre de 48 años, voz grave, suave y muy educada, tranquilo, da miedo porque sonríe', 'jefe': 'Hombre de 50 años, voz de barítono, potente y seca, policía dando órdenes'}
EST = {0: "tense, fast, hooking the listener", 1: "panicking, defending himself", 2: "dry disbelief", 3: "out of breath, scared", 4: "polite, calm, smiling, unsettling", 5: "shouting in panic", 6: "breathless, very fast", 7: "gossiping in a low voice, enjoying it", 8: "terrified", 9: "sweetly, with pity", 10: "furious, shouting orders", 11: "quietly, building suspense", 12: "tired, tender, on the phone", 13: "whispering, horrified", 14: "cold, almost whispering"}
FON = None


def acento(y, texto):
    """% de zetas dichas como en España (θ) y no como s. Solo cuenta si el texto lleva z/ce/ci."""
    global FON
    import re
    n = len(re.findall(r"z|c[eiéí]", texto.lower()))
    if not n: return None
    if FON is None:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor
        from huggingface_hub import hf_hub_download
        r = "facebook/wav2vec2-lv-60-espeak-cv-ft"; FON = (Wav2Vec2FeatureExtractor.from_pretrained(r), Wav2Vec2ForCTC.from_pretrained(r).eval(), {v: k for k, v in json.load(open(hf_hub_download(r, "vocab.json"))).items()})
    fe, m, voc = FON
    with torch.no_grad(): ids = m(**fe(y, sampling_rate=16000, return_tensors="pt")).logits[0].argmax(-1).tolist()
    s = [voc[i] for k, i in enumerate(ids) if k == 0 or i != ids[k - 1]]; return min(100, round(100 * sum("θ" in x for x in s) / n))


def suave(x, sr, tope=.22):
    """Quita solo los silencios largos, con fundidos: respira y no suena cortado."""
    h = int(.01 * sr); m = len(x) // h; r = np.sqrt((x[:m * h].reshape(m, h) ** 2).mean(1)); q = r < .02 * np.percentile(np.abs(x), 99); s = np.flatnonzero(~q)
    if not len(s): return x
    a, b = max(0, s[0] - 3), min(m, s[-1] + 12); tr, i = [], a
    while i < b:                              # tramos [ini, fin) que se quedan
        j = i
        while j < b and not q[j]: j += 1
        k = j
        while k < b and q[k]: k += 1
        if (k - j) * .01 > tope and k < b: tr.append((i, j + int(tope * 50))); i = k - int(tope * 50)
        else:
            if k >= b: tr.append((i, b)); break
            j2 = k; tr.append((i, j2)); i = j2
    out = np.zeros(0, np.float32); f = int(.008 * sr); fin = None
    for u, v in tr:
        y = x[u * h:v * h].astype(np.float32).copy()
        if fin is not None and u != fin and len(out) > f and len(y) > f: w = np.linspace(0, 1, f, dtype=np.float32); out[-f:] = out[-f:] * (1 - w) + y[:f] * w; y = y[f:]
        out = np.concatenate([out, y]); fin = v
    f = int(.012 * sr); out[:f] *= np.linspace(0, 1, f); out[-f:] *= np.linspace(1, 0, f); return out


MOS = None
def natural(y):
    global MOS
    if MOS is None: MOS = torch.hub.load("/tmp/mos", "utmos22_strong", source="local")
    with torch.no_grad(): return round(float(MOS(torch.from_numpy(y).unsqueeze(0), 16000)), 2)


def ficha(x, sr, texto, wh):
    y = librosa.resample(x, orig_sr=sr, target_sr=16000).astype(np.float32); return {"natural": natural(y), "zeta_pct": acento(y, texto), **T.mide(x, sr, texto, wh)}


if __name__ == "__main__":
    quien = sys.argv[1]; torch.set_num_threads(4)
    from faster_whisper import WhisperModel
    wh = WhisperModel("small", device="cpu", compute_type="int8")
    if quien == "liston":                     # solo se MIDEN las muestras públicas de las voces que ya usan los canales
        L = {}
        for n, u in json.loads((D / "liston_urls.json").read_text()).items():
            try:
                urllib.request.urlretrieve(u, "/tmp/a.mp3"); y, _ = librosa.load("/tmp/a.mp3", sr=16000); y = y[:16000 * 15]; t = " ".join(s.text for s in wh.transcribe(y, language="es")[0]); L[n] = {"natural": natural(y), "zeta_pct": acento(y, t), **T.mide(y, 16000, t, wh)}
            except Exception as ex: L[n] = str(ex)[:120]
            print(n, L[n], flush=True)
        for v in ("chico", "nino", "madre", "abuela", "villano", "amigo"):      # las de esta mañana (Qwen)
            r = json.loads((D.parent / "voces" / v / "ficha.json").read_text())["ref_texto"]; y, _ = librosa.load(D.parent / "voces" / v / "ref.wav", sr=16000); L["qwen " + v] = {"natural": natural(y), "zeta_pct": acento(y, r)}; print(v, L["qwen " + v], flush=True)
        (D / "liston.json").write_text(json.dumps(L, ensure_ascii=False, indent=1)); sys.exit()
    from transformers import AutoFeatureExtractor, WavLMForXVector
    from voxcpm import VoxCPM
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv"); wl = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()
    def huella(x, sr):
        y = librosa.resample(x, orig_sr=sr, target_sr=16000); y = np.pad(y, (0, max(0, 16000 - len(y))))
        with torch.no_grad(): e = wl(**fe(y, sampling_rate=16000, return_tensors="pt")).embeddings[0]
        return (e / e.norm()).numpy()
    m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False); sr = m.tts_model.sample_rate; h0, h1, desc, ref = P[quien]; d = D / quien; d.mkdir(exist_ok=True); t0 = time.time()
    def di(texto, sem, **k):
        torch.manual_seed(sem); x = np.asarray(m.generate(text=texto, cfg_value=k.pop("cfg", 2.0), inference_timesteps=16, max_len=600, retry_badcase_max_times=2, **k), np.float32); return suave(x / max(1e-5, float(np.abs(x).max())) * .9, sr)
    def nota(q, con_tono=True):
        z = q["zeta_pct"]; return 4 * min(3.6, q["natural"]) - 1.2 * max(0, q["fallos_pct"] - 8) + 1.2 * min(16, q["variacion_st"]) - (0 if z is None else .25 * (100 - z)) - (.25 * max(0, h0 - q["tono_hz"], q["tono_hz"] - h1) if con_tono else 0)
    tomas = []
    for s in range(12):
        x = di((f"({desc}{SP}{ACT})" if s % 2 else f"({ES[quien]}, español de España, acento de Madrid, actuación natural de cine)") + ref, 11 + 37 * s, cfg=2.0); q = ficha(x, sr, ref, wh); tomas.append((nota(q), s, x, q)); print(quien, s, round(nota(q), 1), q, round(time.time() - t0), flush=True)
    tomas.sort(key=lambda z: -z[0]); _, s, x, q = tomas[0]; sf.write(d / "ref.wav", x, sr); base = huella(x, sr); R = {"id": quien, "descripcion": desc + SP + ACT, "ref_texto": ref, "semilla": 11 + 37 * s, "medidas": q, "frases": []}
    g = json.loads((D.parent / "voces" / "escenas" / "puerta.json").read_text())["lineas"]
    for i, (v, t) in enumerate(g):
        if v != quien: continue
        op = []
        for k in range(6):
            if k < 1: a = di(f"({EST[i]}){t}", 500 + i + 31 * k, reference_wav_path=str(d / "ref.wav"))
            else: a = di(t, 500 + i + 31 * k, reference_wav_path=str(d / "ref.wav"), prompt_wav_path=str(d / "ref.wav"), prompt_text=ref)
            if len(a) < .2 * sr: continue
            p = ficha(a, sr, t, wh); sim = round(float(np.dot(base, huella(a, sr))), 2); n = nota(p, False) - 60 * max(0, .82 - sim); op.append((n, a, {"i": i, "t": t, "modo": "actuada" if k < 1 else "fiel", "parecido": sim, **p})); print("  ", round(n, 1), op[-1][2], round(time.time() - t0), flush=True)
        op.sort(key=lambda z: -z[0]); sf.write(d / f"{i:02d}.wav", op[0][1], sr); R["frases"].append(op[0][2])
    (d / "ficha.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
