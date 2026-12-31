"""Taller de voces propias (Qwen3-TTS, Apache 2.0). Voces INVENTADAS por descripción; no se clona a ninguna persona.
1) diseña 3 tomas de la voz, 2) las mide y elige, 3) fija esa voz como referencia y dice frases con distintas emociones, 4) mide que siga siendo la misma.
Uso: python taller.py <n.º de voz>   ->  voces/<id>/ref.wav, muestra.wav, ficha.json"""
import gc, json, re, sys, time, unicodedata, numpy as np, soundfile as sf, torch, librosa
from pathlib import Path
E = " Español de España, acento castellano, dicción clara."
V = [
 ("chico", "Narrador de Shorts de bloques, en primera persona", (115, 185), "Hombre joven de 25 años, voz natural de chico, medio-grave. Actuación creíble, con emoción de verdad: cuenta lo que le está pasando ahora mismo, rápido y seguido, con muchísimas subidas y bajadas de tono, casi se ríe, casi se asusta. Nunca plano, nunca de locutor.", "En mi pueblo, para salir de casa tienes que esconderte de tu propia sombra. Si te toca, desapareces. ¡Y hoy hace muchísimo sol! Corrí. No miré atrás. ¡Error!",
  ["¡Corre, corre, que viene!", "Y entonces me di cuenta de una cosa: la puerta llevaba abierta toda la noche.", "No se lo dije a nadie. Me daba vergüenza.", "¿Pero tú de qué parte estás?"]),
 ("listo", "Narrador de escondites, en segunda persona", (85, 150), "Hombre de unos 30 años, voz media, ágil y con retranca, de los que cuentan una locura como si fuera lo más normal. Habla seguido, encadenando frases sin parar, con tensión que crece.", "Tu suegra llama al timbre y te metes dentro del sofá, pero se te ve un pie, así que cortas el forro y te cuelas entre los muelles, pero ella se sienta encima. Y pesa.",
  ["Funciona. Durante cuatro segundos.", "Así que excavas un túnel hasta la cocina, pero la cocina ya está ocupada.", "Nadie sospecha de un sofá que respira.", "¿Y quién hay debajo de la cama? Tu suegro."]),
 ("misterio", "Narrador de largos: zombis y monstruos", (75, 130), "Hombre de unos 40 años, voz grave y cercana, de misterio, que atrapa. Ritmo ágil, casi en confidencia, y de golpe sube la intensidad.", "Fuera hay trescientos muertos dando vueltas a una rotonda. Tú estás dentro, en pijama, con dos latas de atún. Y esta noche, alguien ha llamado a la puerta.",
  ["Día cuarenta y siete. Te queda una lata.", "No hagas ruido. Está justo encima.", "¡La puerta! ¡Se ha dejado la puerta abierta!", "Y ese zombi llevaba tu chaqueta."]),
 ("mapa", "Presentador de Mapa Vivo", (90, 170), "Voz masculina de un hombre de 35 años, de tono medio-grave, presentador simpático y muy claro. Transmite sorpresa y curiosidad sin gritar. Ritmo rápido y seguido.", "¿Cuántas veces cabe España dentro de Brasil? Escribe tu número ahora, porque casi nadie acierta. ¿Lo tienes? Pues prepárate, que Francia también quiere entrar.",
  ["¡Dieciséis! ¡Y todavía sobra sitio!", "Argentina se queda fuera por solo doce kilómetros.", "Un momento. Falta Portugal.", "¿Y quién gana? Mira esto."]),
 ("nino", "Personaje: hermano pequeño (13 años)", (175, 275), "Chico adolescente de 15 años con la voz ya cambiada, de tono medio-grave, algo ronca. Actuación natural y creíble de serie de televisión, con emoción de verdad; nada de dibujos animados ni voz infantil fingida. Nervioso, habla rápido y bajito, sin gritar ni chillar.", "Vale, no te enfades. Que he abierto la puerta. Solo un segundo. ¿Y cómo iba yo a saber que estaba detrás? Haz algo, por favor, que ya está en la escalera.", ["¡Que viene, que viene!", "Ahora nos abre, ¿verdad?", "Yo no he sido. Bueno, sí.", "¿Y si no es el cartero?"]),
 ("nina", "Personaje: hermana lista (16 años)", (185, 280), "Chica adolescente de 17 años, voz media, seca y sarcástica. Actuación natural y creíble de serie de televisión, con emoción de verdad; nada de dibujos animados ni voz infantil fingida. Muy segura de sí misma, harta de que nadie le haga caso, y de golpe se asusta.", "Os lo dije. Tres veces. ¿Y qué hicisteis? Abrir la puerta. Genial. Ahora escuchadme bien, porque no lo voy a repetir… Espera. ¿Quién ha apagado la luz?", ["¡No toques eso!", "Te lo dije.", "Un momento. Esa no es mamá.", "¿Y tú de qué lado estás?"]),
 ("madre", "Personaje: madre", (160, 250), "Mujer de 45 años, voz grave de contralto, con cuerpo y algo ronca. Actuación natural y creíble de serie de televisión, con emoción de verdad; nada de dibujos animados ni voz infantil fingida. Madre con carácter, firme, a punto de perder la paciencia, sin gritar.", "¿Dónde estabas? No, no me lo cuentes. Mírame a la cara. ¿Has abierto la puerta? Te dije que no la abrieras. Ven aquí. Coge a tu hermano y no mires atrás.", ["¡A la mesa!", "¿Y esos zapatos de quién son?", "Ven aquí, anda. Ya pasó.", "Lo sabía. Lo sabía."]),
 ("abuela", "Personaje: abuela", (140, 235), "Mujer de 72 años, voz grave, rota y con mucha autoridad. Actuación natural y creíble de serie de televisión, con emoción de verdad; nada de dibujos animados ni voz infantil fingida. Seca, irónica, no le tiene miedo a nada; dice barbaridades con toda la calma.", "A las tres no se abre. ¿El cartero? ¿A las tres de la madrugada? Mira, hijo, yo he enterrado a cuatro monstruos en ese jardín. ¡Y ponte la chaqueta!", ["¿Y tú sin chaqueta?", "Los peores son los educados.", "¡Fuera de mi cocina!", "Come algo, que hoy no se duerme."]),
 ("villano", "Personaje: villano tranquilo", (85, 150), "Hombre de 45 años, voz media-grave, suave, amable y muy educada. Actuación natural y creíble de serie de televisión, con emoción de verdad; nada de dibujos animados ni voz infantil fingida. Da miedo porque nunca se altera y parece que sonríe mientras habla.", "Tranquilo, chaval. Nadie te va a hacer daño. Es solo que cerramos a las seis. Y son las seis… y un minuto. Mañana abrimos a las nueve.", ["Mañana abrimos a las nueve.", "Firma aquí, por favor.", "Qué curioso. Este sofá está caliente.", "Te estaba esperando."]),
 ("jefe", "Personaje: policía, profesor o jefe mandón", (100, 190), "Hombre de 50 años, voz de barítono, muy grave, potente y seca. Actuación natural y creíble de serie de televisión, con emoción de verdad; nada de dibujos animados ni voz infantil fingida. Da órdenes con calma tensa, impone sin gritar y no admite réplica.", "Que nadie se mueva. Tú, el de la planta. ¿Desde cuándo las plantas llevan zapatillas? Contesta. Cerrad las puertas. De aquí no sale nadie.", ["¡Alto ahí!", "¡Registrad el armario!", "Aquí huele a pizza.", "Circulen, no hay nada que ver."]),
 ("vecina", "Personaje: vecina cotilla", (160, 255), "Mujer de 55 años, voz media, algo ronca. Actuación natural y creíble de serie de televisión, con emoción de verdad; nada de dibujos animados ni voz infantil fingida. Vecina cotilla que habla deprisa, en confidencia, y se escandaliza de verdad.", "Yo no digo nada, ¿eh? Pero en esa casa entran cuatro y salen tres. Todas las noches. ¿Y sabes qué es lo peor? Que el cuarto… me saluda.", ["¡Madre mía, qué susto!", "Yo no digo nada, pero lo digo.", "¿Está tu madre en casa?", "Eso no lo hago yo ni loca."]),
 ("gigante", "Personaje: monstruo bueno", (60, 105), "Hombre muy corpulento de 60 años, voz muy grave, rasposa y cansada. Actuación natural y creíble de serie de televisión, con emoción de verdad; nada de dibujos animados ni voz infantil fingida. Impone al principio, pero en realidad está triste y es buena persona.", "No te pares. Yo no soy el que tiene que darte miedo. Una noche llamé a todas las puertas de este pueblo. Y a la mía… no llamó nadie.", ["No te pares.", "Nadie me abrió la puerta.", "¡Detrás de mí! ¡Ya!", "Ahora duerme. Me toca a mí."]),
 ("amigo", "Personaje: mejor amigo (20 años)", (110, 195), "Chico de 20 años, voz masculina natural, cercana y con mucha chispa. Actuación natural y creíble de serie de televisión, con emoción de verdad; nada de dibujos animados ni voz infantil fingida. El mejor amigo que se mete en líos: se ríe, se asusta y chilla sin perder la voz de chico.", "Tío, tío, tío. Escúchame. No te gires. Hay uno detrás de ti. ¡Que no te gires! Vale, a la de tres corremos. Uno… ¡Corre, corre!", ["¡Tío, que esto va en serio!", "Te juro que yo la cerré.", "No me mires así.", "¿Y ahora qué hacemos?"]),
 ("chica", "Narradora joven, en primera persona, y protagonista", (185, 280), "Mujer joven de 26 años, voz media tirando a grave, cálida y con un punto ronco. Actuación natural y creíble de serie de televisión, con emoción de verdad; nada de dibujos animados ni voz infantil fingida. Cuenta lo que le está pasando ahora mismo, con urgencia, rápido y seguido, con muchas subidas y bajadas, sin chillar.", "En mi colegio hay una norma: si suena la campana y sigues en el pasillo, el pasillo se te queda. Y faltaban diez segundos. Corrí hacia la puerta. Cerrada. ¿Quién la había cerrado?", ["¡Ábrenos! ¡Aquí casi no hay aire!", "Le pegué a la puerta con los dos puños.", "Y entonces lo entendí todo.", "No estábamos solos."])]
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


def tracto(y):                          # F3 mediano en Hz: adulto grave ~2400-2700, mujer ~2700-3000, niño >3200
    import parselmouth
    fo = parselmouth.Sound(y.astype("float64"), 16000).to_formant_burg(time_step=.02, max_number_of_formants=5, maximum_formant=5500); v = [fo.get_value_at_time(3, t) for t in fo.ts()]; e = np.array([np.sqrt((y[max(0, int((t - .01) * 16000)):int((t + .01) * 16000)] ** 2).mean()) for t in fo.ts()]); v = np.array(v); ok = ~np.isnan(v) & (e > .15 * np.percentile(e, 95))
    return round(float(np.median(v[ok]))) if ok.sum() > 5 else 0


def mide(x, sr, texto, wh):
    y = librosa.resample(x, orig_sr=sr, target_sr=16000); f, v, _ = librosa.pyin(y, fmin=50, fmax=600, sr=16000, frame_length=1024); f = f[v & ~np.isnan(f)]; f = f if len(f) > 5 else np.array([1.0] * 6); med = float(np.median(f)); st = 12 * np.log2(f / med)
    fr = 160; m = len(y) // fr; r = np.sqrt((y[:m * fr].reshape(m, fr) ** 2).mean(1)); cal = r < .03 * np.percentile(np.abs(y), 99); dice = " ".join(s.text for s in wh.transcribe(y, language="es", beam_size=3)[0])
    return {"tono_hz": round(med), "f3_hz": tracto(y), "variacion_st": round(float(np.percentile(st, 90) - np.percentile(st, 10)), 1), "ppm": round(len(texto.split()) / (len(y) / 16000) * 60), "silencio_pct": round(100 * float(cal.mean())), "fallos_pct": errores(texto, dice), "energia_var_db": round(float(20 * np.log10(np.percentile(r[~cal], 90) / max(1e-5, np.percentile(r[~cal], 20)))), 1)}


if __name__ == "__main__":
    from faster_whisper import WhisperModel
    from qwen_tts import Qwen3TTSModel
    from transformers import AutoFeatureExtractor, WavLMForXVector
    i = int(sys.argv[1]); idv, uso, (h0, h1), desc, ref, frases = V[i]; d = Path(__file__).parent / idv; d.mkdir(exist_ok=True); torch.set_num_threads(4); wh = WhisperModel("small", device="cpu", compute_type="int8"); fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv"); wl = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()
    def huella(y):
        y = np.pad(y, (0, max(0, 16000 - len(y))))      # las tomas de menos de 1 s rompían el medidor
        with torch.no_grad(): e = wl(**fe(y, sampling_rate=16000, return_tensors="pt")).embeddings[0]
        return (e / e.norm()).numpy()
    carga = lambda n: Qwen3TTSModel.from_pretrained(f"Qwen/Qwen3-TTS-12Hz-1.7B-{n}", device_map="cpu", dtype=torch.float32)
    m = carga("VoiceDesign"); tomas = []
    for s in (3, 17, 42, 71, 88, 120, 151, 203):
        torch.manual_seed(s * 100 + i); w, sr = m.generate_voice_design(text=ref, language="Spanish", instruct=desc + E); x = np.asarray(w[0], np.float32); k = mide(aprieta(x, sr), sr, ref, wh)
        nota = 3 * k["fallos_pct"] + max(0, h0 - k["tono_hz"], k["tono_hz"] - h1) * .9 + max(0, k["f3_hz"] - (3000 if h1 > 200 else 2750)) * .04 - 2.5 * min(k["variacion_st"], 15) - .08 * min(k["ppm"], 230); tomas.append((nota, s, x, k)); print(idv, s, k, round(nota, 1), flush=True)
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
