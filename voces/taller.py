"""Taller de voces propias (Qwen3-TTS, Apache 2.0). Voces INVENTADAS por descripción; no se clona a ninguna persona.
1) diseña 3 tomas de la voz, 2) las mide y elige, 3) fija esa voz como referencia y dice frases con distintas emociones, 4) mide que siga siendo la misma.
Uso: python taller.py <n.º de voz>   ->  voces/<id>/ref.wav, muestra.wav, ficha.json"""
import gc, json, re, sys, time, unicodedata, numpy as np, soundfile as sf, torch, librosa
from pathlib import Path
E = " Español de España, acento castellano, dicción clara."
V = [
 ("chico", "Narrador de Shorts de bloques, en primera persona", (105, 190), "Voz masculina de un hombre joven de 24 años, de tono medio-grave, nada infantil ni aguda. Narra con urgencia y emoción, como si le estuviera pasando ahora mismo, sin gritar. Habla rápido y seguido, con subidas y bajadas de tono.", "En mi pueblo, para salir de casa tienes que esconderte de tu propia sombra. Si te toca, desapareces. ¡Y hoy hace muchísimo sol! Corrí. No miré atrás. ¡Error!",
  ["¡Corre, corre, que viene!", "Y entonces me di cuenta de una cosa: la puerta llevaba abierta toda la noche.", "No se lo dije a nadie. Me daba vergüenza.", "¿Pero tú de qué parte estás?"]),
 ("listo", "Narrador de escondites, en segunda persona", (85, 150), "Hombre de unos 30 años, voz media, ágil y con retranca, de los que cuentan una locura como si fuera lo más normal. Habla seguido, encadenando frases sin parar, con tensión que crece.", "Tu suegra llama al timbre y te metes dentro del sofá, pero se te ve un pie, así que cortas el forro y te cuelas entre los muelles, pero ella se sienta encima. Y pesa.",
  ["Funciona. Durante cuatro segundos.", "Así que excavas un túnel hasta la cocina, pero la cocina ya está ocupada.", "Nadie sospecha de un sofá que respira.", "¿Y quién hay debajo de la cama? Tu suegro."]),
 ("misterio", "Narrador de largos: zombis y monstruos", (75, 130), "Hombre de unos 40 años, voz grave y cercana, de misterio, que atrapa. Ritmo ágil, casi en confidencia, y de golpe sube la intensidad.", "Fuera hay trescientos muertos dando vueltas a una rotonda. Tú estás dentro, en pijama, con dos latas de atún. Y esta noche, alguien ha llamado a la puerta.",
  ["Día cuarenta y siete. Te queda una lata.", "No hagas ruido. Está justo encima.", "¡La puerta! ¡Se ha dejado la puerta abierta!", "Y ese zombi llevaba tu chaqueta."]),
 ("mapa", "Presentador de Mapa Vivo", (90, 170), "Voz masculina de un hombre de 35 años, de tono medio-grave, presentador simpático y muy claro. Transmite sorpresa y curiosidad sin gritar. Ritmo rápido y seguido.", "¿Cuántas veces cabe España dentro de Brasil? Escribe tu número ahora, porque casi nadie acierta. ¿Lo tienes? Pues prepárate, que Francia también quiere entrar.",
  ["¡Dieciséis! ¡Y todavía sobra sitio!", "Argentina se queda fuera por solo doce kilómetros.", "Un momento. Falta Portugal.", "¿Y quién gana? Mira esto."]),
 ("nino", "Personaje: niño travieso", (210, 420), "Voz de personaje de animación: niño de unos 8 años, aguda, traviesa, gritona y muy expresiva. Habla rápido.", "¡Yo no he sido! Bueno, sí. ¡Pero ha sido sin querer! ¿Se lo vas a decir a mamá? ¡No se lo digas a mamá!",
  ["¡Haz algo!", "¡Que me caigo, que me caigo!", "Yo solo quería mi dibujo.", "¿Y si es el cartero?"]),
 ("nina", "Personaje: niña lista", (210, 420), "Voz de personaje de animación: niña de unos 7 años, aguda, dulce y mandona, muy segura de sí misma.", "Eso está mal hecho. Dame, que lo hago yo. ¿Ves? Si es que no escuchas. ¡Y ahora ponlo todo donde estaba!",
  ["¡Los colecciona!", "Me debes un monstruo.", "¡No toques eso!", "Se llama Toc Toc."]),
 ("madre", "Personaje: madre", (165, 280), "Mujer de unos 40 años, voz de madre con carácter, cariñosa pero a punto de perder la paciencia, muy expresiva.", "¿Has mirado bien? ¿Seguro? Como vaya yo y lo encuentre, te vas a enterar. ¡A la mesa! Uno, dos… ¡No me hagas llegar a tres!",
  ["¡Que se enfría!", "¿Y tú de dónde vienes con esos zapatos?", "Ven aquí, anda. Ya pasó.", "Lo sabía. Lo sabía."]),
 ("abuela", "Personaje: abuela", (150, 270), "Voz de personaje: abuela de unos 80 años, algo ronca y temblorosa, gruñona y muy graciosa.", "A las tres no se abre. ¿El cartero? ¿A las tres de la madrugada? Los peores son los educados. ¡Y ponte la chaqueta!",
  ["¿Y tú sin chaqueta?", "En mis tiempos, los monstruos llamaban antes.", "¡Fuera de mi cocina!", "Come algo, que estás en los huesos."]),
 ("villano", "Personaje: villano tranquilo", (70, 130), "Hombre de unos 50 años, voz grave, suave y muy educada, tranquila, que da miedo precisamente porque no se altera. Habla despacio.", "Tranquilo, muchacho. Nadie te va a hacer daño. Solo cerramos a las seis. Y son las seis y un minuto.",
  ["Mañana abrimos a las nueve.", "Firma aquí.", "Qué curioso. Este sofá… está caliente.", "Te estaba esperando."]),
 ("jefe", "Personaje: policía, profesor o jefe mandón", (90, 200), "Hombre de unos 45 años, voz fuerte, seca y autoritaria, de los que mandan a gritos, un poco ridículo.", "¡Que nadie se mueva! ¡Tú, el de la planta! ¿Desde cuándo las plantas llevan zapatillas? ¡Contesta!",
  ["¡Alto ahí!", "¡Registrad el armario!", "Aquí huele a pizza.", "Circulen, no hay nada que ver."]),
 ("vecina", "Personaje: vecina cotilla", (170, 300), "Mujer de unos 60 años, voz aguda, cotilla y teatral, que alarga las palabras y se escandaliza de todo.", "¡Ay, hija, lo que te tengo que contar! Que yo no digo nada, ¿eh? Pero esa casa respira. ¡Respira! Lo he visto yo con estos ojos.",
  ["¡Ay, qué susto!", "Yo no digo nada, pero lo digo.", "¿Está tu madre?", "¡Eso no lo hacía yo ni loca!"]),
 ("gigante", "Personaje: monstruo bueno", (55, 105), "Voz de personaje: gigante de piedra, voz muy grave, rasposa, lenta y bondadosa.", "¿Qué hora es? Entonces, aún llegamos. Una noche llamé a todas las puertas. Y a la mía, no llamó nadie.",
  ["No te pares.", "Nadie me abrió la puerta.", "Dormir. Que ya me toca.", "¡Atrás!"])]
norma = lambda t: re.sub(r"[^a-z0-9 ]", "", "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")).split()


def errores(a, b):                      # % de palabras mal (distancia de edición)
    a, b = norma(a), norma(b); d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return round(100 * d[-1] / max(1, len(a)))


def aprieta(x, sr, tope=.16):
    fr = int(.01 * sr); m = len(x) // fr; q = np.sqrt((x[:m * fr].reshape(m, fr) ** 2).mean(1)); q = q < .03 * np.percentile(np.abs(x), 99); s = np.flatnonzero(~q); x = x[max(0, s[0] - 3) * fr:(s[-1] + 8) * fr]; q = q[max(0, s[0] - 3):s[-1] + 8]; out, n = [], 0
    for j in range(len(q)):
        n = n + 1 if q[j] else 0
        if n * .01 <= tope: out.append(x[j * fr:(j + 1) * fr])
    return np.concatenate(out)


def mide(x, sr, texto, wh):
    y = librosa.resample(x, orig_sr=sr, target_sr=16000); f, v, _ = librosa.pyin(y, fmin=50, fmax=600, sr=16000, frame_length=1024); f = f[v & ~np.isnan(f)]; f = f if len(f) > 5 else np.array([1.0] * 6); med = float(np.median(f)); st = 12 * np.log2(f / med)
    fr = 160; m = len(y) // fr; r = np.sqrt((y[:m * fr].reshape(m, fr) ** 2).mean(1)); cal = r < .03 * np.percentile(np.abs(y), 99); dice = " ".join(s.text for s in wh.transcribe(y, language="es", beam_size=3)[0])
    return {"tono_hz": round(med), "variacion_st": round(float(np.percentile(st, 90) - np.percentile(st, 10)), 1), "ppm": round(len(texto.split()) / (len(y) / 16000) * 60), "silencio_pct": round(100 * float(cal.mean())), "fallos_pct": errores(texto, dice), "energia_var_db": round(float(20 * np.log10(np.percentile(r[~cal], 90) / max(1e-5, np.percentile(r[~cal], 20)))), 1)}


if __name__ == "__main__":
    from faster_whisper import WhisperModel
    from qwen_tts import Qwen3TTSModel
    from transformers import AutoFeatureExtractor, WavLMForXVector
    i = int(sys.argv[1]); idv, uso, (h0, h1), desc, ref, frases = V[i]; d = Path(__file__).parent / idv; d.mkdir(exist_ok=True); torch.set_num_threads(4); wh = WhisperModel("small", device="cpu", compute_type="int8"); fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv"); wl = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()
    def huella(y):
        with torch.no_grad(): e = wl(**fe(y, sampling_rate=16000, return_tensors="pt")).embeddings[0]
        return (e / e.norm()).numpy()
    carga = lambda n: Qwen3TTSModel.from_pretrained(f"Qwen/Qwen3-TTS-12Hz-1.7B-{n}", device_map="cpu", dtype=torch.float32)
    m = carga("VoiceDesign"); tomas = []
    for s in (3, 17, 42, 71, 88) if i in (0, 3) else (3, 17, 42):
        torch.manual_seed(s * 100 + i); w, sr = m.generate_voice_design(text=ref, language="Spanish", instruct=desc + E); x = np.asarray(w[0], np.float32); k = mide(aprieta(x, sr), sr, ref, wh)
        nota = 3 * k["fallos_pct"] + max(0, h0 - k["tono_hz"], k["tono_hz"] - h1) * .5 - 2.5 * min(k["variacion_st"], 14) - .08 * min(k["ppm"], 230); tomas.append((nota, s, x, k)); print(idv, s, k, round(nota, 1), flush=True)
    tomas.sort(key=lambda t: t[0]); _, sem, x, k = tomas[0]; del m; gc.collect(); x = x / max(1e-5, np.abs(x).max()) * .9; sf.write(d / "ref.wav", x, sr); base = huella(librosa.resample(x, orig_sr=sr, target_sr=16000))
    m = carga("Base"); pr = m.create_voice_clone_prompt(ref_audio=(x, sr), ref_text=ref); trozos, fichas = [aprieta(x, sr)], []
    for j, t in enumerate(frases):
        mejor = None
        for intento in range(4):                     # las frases muy cortas a veces salen mal: se repite hasta que se entienden y es la misma voz
            torch.manual_seed(900 + j + 50 * intento); w, sr2 = m.generate_voice_clone(text=t, language="Spanish", voice_clone_prompt=pr); y = np.asarray(w[0], np.float32); y = aprieta(y / max(1e-5, np.abs(y).max()) * .9, sr2); sim = float(np.dot(base, huella(librosa.resample(y, orig_sr=sr2, target_sr=16000)))); q = mide(y, sr2, t, wh); nota = q["fallos_pct"] + 100 * max(0, .88 - sim)
            if mejor is None or nota < mejor[0]: mejor = (nota, y, {"t": t, "parecido": round(sim, 2), "intentos": intento + 1, **q})
            if q["fallos_pct"] <= 10 and sim >= .85: break
        fichas.append(mejor[2]); print("  ", fichas[-1], flush=True); trozos += [np.zeros(int(.35 * sr2), np.float32), mejor[1]]
    sf.write(d / "muestra.wav", np.concatenate(trozos), sr); (d / "ficha.json").write_text(json.dumps({"id": idv, "uso": uso, "descripcion": desc + E, "ref_texto": ref, "semilla": sem * 100 + i, "medidas": k, "frases": fichas}, ensure_ascii=False, indent=1), encoding="utf-8")
