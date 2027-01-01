"""Monta la lectura con las pausas y el ritmo de los ganadores + lluvia y fuego hechos por nosotros."""
import json, sys, subprocess, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt
sys.path.insert(0, "."); from medir import medir
V, out, frase, coma, tempo, amb = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
T = json.loads(sys.argv[7]) if len(sys.argv) > 7 else None
PAL = int(sys.argv[8]) if len(sys.argv) > 8 else 165
sr = 48000; P = []
def estira(x, sr):
    h = sr//100; m = len(x)//h; r = np.sqrt((x[:m*h].reshape(m,h)**2).mean(1)); q = r < .03*np.percentile(np.abs(x), 99); o = []; i = 0
    while i < m:
        j = i
        while j < m and q[j] == q[i]: j += 1
        b = x[i*h:j*h]; d = (j-i)/100
        if q[i] and 0 < i and j < m and d >= .2:
            t = frase if d >= .33 else max(d, coma); c = len(b)//2; b = np.concatenate([b[:c], np.zeros(max(0, int((t-d)*sr)), b.dtype), b[c:]])
        elif q[i]: b = b[:int(.08*sr)]
        o.append(b); i = j
    return np.concatenate(o)
import glob
for i in range(len(glob.glob(f"{V}/[0-9].wav"))):
    x, s = sf.read(f"{V}/{i}.wav", dtype="float32"); sf.write("t.wav", x, s)
    subprocess.run(["ffmpeg","-y","-loglevel","error","-i","t.wav","-af",f"atempo={T[i] if T else tempo}","-ar",str(sr),"t2.wav"], check=True)
    x, _ = sf.read("t2.wav", dtype="float32"); P += [estira(x, sr), np.zeros(int(frase*1.5*sr), np.float32)]
v = np.concatenate([np.zeros(int(1.5*sr), np.float32)] + P + [np.zeros(2*sr, np.float32)]); v /= np.abs(v).max(); v *= .8
n = len(v); R = np.random.default_rng(7); w = R.standard_normal((n, 2)).astype(np.float32)
ll = sosfilt(butter(2, [400, 5000], "band", fs=sr, output="sos"), w, axis=0); t = np.arange(n)/sr
ll *= (1 + .25*np.sin(2*np.pi*t/11) + .15*np.sin(2*np.pi*t/4.3+1))[:, None]; ll /= np.abs(ll).max()
fu = np.zeros(n, np.float32)
for a in np.cumsum(R.exponential(.28, int(n/sr/.28))):
    k = int(a*sr); L = int(R.uniform(.002, .012)*sr)
    if k+L < n: fu[k:k+L] += R.uniform(.1, 1)**2 * R.standard_normal(L)*np.exp(-np.linspace(0, 6, L))
fu = sosfilt(butter(2, [700, 6000], "band", fs=sr, output="sos"), fu); fu /= np.abs(fu).max()
m = v[:, None] + amb*(.5*ll + .45*fu[:, None]); f = int(1.5*sr); m[:f] *= np.linspace(0,1,f)[:,None]; m[-2*sr:] *= np.linspace(1,0,2*sr)[:,None]
sf.write("m.wav", m/np.abs(m).max()*.9, sr); subprocess.run(["ffmpeg","-y","-loglevel","error","-i","m.wav","-af","loudnorm=I=-18:TP=-2","-ar","44100","-b:a","160k",out], check=True)
print(out, "palabras/min", round(PAL/((n/sr-3.5)/60)), medir(v, sr))
