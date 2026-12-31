"""Casting de voces libres (Qwen3-TTS VoiceDesign, Apache 2.0). Voces inventadas por descripción: no imitan a nadie. Uso: python voz_casting.py 0/4"""
import sys, time, numpy as np, soundfile as sf, torch
from qwen_tts import Qwen3TTSModel
E = " Español de España, acento castellano peninsular con distinción entre ese y ce."
N = "Todas las noches, a las tres, un monstruo llama a mi puerta. Tres golpes. Siempre tres. Así que hice una trampa… y lo cacé."
V = [("uno", "Hombre de unos 25 años, voz clara y muy enérgica, narrador de vídeos virales. Habla rápido, con sorpresa y ganas, sin pausas largas." + E, N),
     ("dos", "Hombre de unos 40 años, voz grave, profunda y tranquila, narrador de misterio, cercano, casi en confidencia. Ritmo medio, sin pausas largas." + E, N),
     ("tres", "Hombre joven, voz divertida y burlona, narrador de comedia con ironía. Ritmo ágil." + E, N),
     ("cuatro", "Mujer de unos 25 años, voz alegre, viva y expresiva, narradora de historias para todos los públicos. Ritmo rápido." + E, N),
     ("cinco", "Mujer de unos 45 años, voz cálida, suave y elegante, narradora de cuentos de misterio. Ritmo medio." + E, N),
     ("seis", "Voz de personaje de dibujos animados: un chaval travieso, aguda, muy expresiva y con mucha emoción. Ritmo rápido." + E, "¡Que no abras! ¿Y si es el cartero? A las tres de la madrugada… ¡Solo quería mi dibujo!"),
     ("siete", "Voz de personaje: una abuela gruñona y graciosa de unos 80 años, algo ronca, mandona pero cariñosa." + E, "A las tres, no se abre. ¿El cartero? ¿A las tres de la madrugada? Los peores son los educados."),
     ("ocho", "Voz de personaje: un gigante de piedra, voz muy grave, lenta, rasposa y bondadosa." + E, "¿Qué hora es? Entonces, aún llegamos. Una noche llamé a todas las puertas. Y a la mía, no llamó nadie.")]
k, n = (int(x) for x in sys.argv[1].split("/")); torch.set_num_threads(4)
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32)
for i, (num, d, t) in enumerate(V):
    if i % n != k: continue
    torch.manual_seed(11 + i); a = time.time(); w, sr = m.generate_voice_design(text=f"Voz número {num}. {t}", language="Spanish", instruct=d); x = np.asarray(w[0], dtype=np.float32); sf.write(f"c{i + 1}.wav", x, sr); print(num, round(len(x) / sr, 1), "s en", round(time.time() - a), flush=True)
