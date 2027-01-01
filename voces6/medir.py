"""La misma medida que en el navegador, para nuestros audios."""
import sys, numpy as np, soundfile as sf
from scipy.signal import resample_poly
def medir(x, sr):
    x = x if x.ndim == 1 else x.mean(1); x = resample_poly(x, 12000, sr); s = 12000; F = []
    lo, hi = s // 350, s // 65
    for a in range(0, len(x) - 512, 330):
        b = x[a:a+512]; e = (b*b).mean(); N = 512 - hi; e0 = (b[:N]**2).sum(); best = 0; bl = 1
        for l in range(lo, hi+1):
            c = b[l:l+N]; r = (b[:N]*c).sum() / np.sqrt(e0*(c*c).sum() + 1e-12)
            if r > best + .02: best, bl = r, l
        F.append((a/s, 10*np.log10(e+1e-9), best, s/bl))
    F = np.array(F); top = np.quantile(F[:,1], .95); V = F[(F[:,2] > .6) & (F[:,1] > top-22)]; hz = V[:,3]; med = np.median(hz)
    g = np.diff(V[:,0]); i = np.where(g > .35)[0]; p = g[i]; fin = [np.median(12*np.log2(V[(V[:,0] > V[k,0]-.3) & (V[:,0] <= V[k,0]), 3]/med)) for k in i]
    d = len(x)/s; q = lambda a, f: float(np.quantile(a, f)) if len(a) else 0
    return dict(seg=round(d,1), hz=round(med), p10=round(q(hz,.1)), p90=round(q(hz,.9)), st=round(12*np.log2(q(hz,.9)/q(hz,.1)),1), pausas_min=round(len(p)/d*60), pausa_med=round(q(p,.5),2), pausa_p90=round(q(p,.9),2), sil_pct=round(p.sum()/d*100), fin_st=round(q(fin,.5),1))
if __name__ == "__main__":
    for f in sys.argv[1:]: print(f, medir(*sf.read(f)))
