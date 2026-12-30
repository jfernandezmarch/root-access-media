"""Prueba de voz libre (Qwen3-TTS, Apache 2.0) sin gráfica. Voces inventadas a partir de una descripción: no se clona a nadie."""
import json, time, sys, numpy as np, soundfile as sf, torch
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(4)
F = ["Todas las noches, a las tres, un monstruo llama a mi puerta. Tres golpes. Siempre tres.",
     "Nunca entra. Nunca rompe nada. Y en mi pueblo nadie sabe qué quiere.",
     "Así que hice una trampa… y lo cacé. Esa fue la primera noche sin golpes. Y la peor de mi vida."]
V = {"hombre": "Voz de hombre joven español, de Madrid, acento castellano de España con distinción clara entre ese y ce. Narrador de historias con misterio y humor, cercano, ritmo ágil, mucha intención, volumen estable.",
     "mujer": "Voz de mujer joven española, acento castellano de España. Narradora de historias de misterio, cercana y expresiva, ritmo ágil."}
t = time.time(); m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32); R = {"carga_s": round(time.time() - t)}
for n, d in V.items():
    torch.manual_seed(7); t = time.time(); w, sr = m.generate_voice_design(text=" ".join(F), language="Spanish", instruct=d); a = np.asarray(w[0], dtype=np.float32); sf.write(f"qwen_{n}.wav", a, sr)
    R[n] = {"audio_s": round(len(a) / sr, 1), "tarda_s": round(time.time() - t)}; print(n, R[n], flush=True)
json.dump(R, open("qwen.json", "w"))
