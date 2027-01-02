"""Da subidas y bajadas: agranda la curva de tono alrededor de su centro (Praat PSOLA), sin tocar el timbre."""
import sys, numpy as np, parselmouth, soundfile as sf
from parselmouth.praat import call
def melodia(x, sr, k=1.6, baja=1.0, lo=65, hi=260, tope=9, final=1.0):
    s = parselmouth.Sound(x.astype(np.float64), sr); M = call(s, "To Manipulation", 0.01, lo, hi); T = call(M, "Extract pitch tier")
    n = call(T, "Get number of points")
    if n < 5: return x
    t = np.array([call(T, "Get time from index", i+1) for i in range(n)]); f = np.array([call(T, "Get value at index", i+1) for i in range(n)])
    c = np.median(f); st = 12*np.log2(f/c); ok = np.abs(st) < 11; t, st = t[ok], st[ok]
    st = np.array([np.median(st[max(0,i-2):i+3]) for i in range(len(st))])
    g = np.clip(np.where(st > 0, st*k, st*(1+(k-1)*.45)), -tope*.65, tope)   # mas sitio arriba que abajo
    if final != 1.0:                           # final de frase: que baje menos (los ganadores acaban casi planos)
        ult = np.array([t[np.searchsorted(t, a)] if np.searchsorted(t, a) < len(t) else 1e9 for a in t + .011]); fines = t[(ult - t) > .18]
        for z in fines: w = np.clip(1 - (z - t) / .40, 0, 1) * (t <= z + .001); g = np.where(g < 0, g * (1 - (1 - final) * w), g)
    call(T, "Remove points between", 0, s.duration)
    for a, b in zip(t, g): call(T, "Add point", float(a), float(c*baja*2**(b/12)))
    call([T, M], "Replace pitch tier"); y = call(M, "Get resynthesis (overlap-add)").values[0]
    return (y/np.abs(y).max()*.9).astype(np.float32)
if __name__ == "__main__":
    a, b, k, ba = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); x, sr = sf.read(a, dtype="float32"); sf.write(b, melodia(x, sr, k, ba), sr)
