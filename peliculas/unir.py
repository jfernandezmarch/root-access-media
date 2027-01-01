"""Une trozos de largos ya hechos en una película. python peliculas/unir.py <slug> [--ensayo]
peliculas/<slug>.json: {"partes": [{"video": "yac_L3_rotonda", "desde": 0, "hasta": 540.5, "capitulo": "La gallina"}, ...]}
desde/hasta en segundos (sin «hasta» = hasta el final). Los vídeos salen de la release «largos». «capitulo» abre capítulo de YouTube; sin él, sigue el anterior."""
import json, subprocess as S, sys
from pathlib import Path
B = "https://github.com/jfernandezmarch/root-access-media/releases/download/largos/"; D = Path(__file__).parent


def dur(f): return float(S.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)]))


def reloj(t): t = int(t); return (f"{t // 3600}:{t % 3600 // 60:02d}" if t >= 3600 else f"{t // 60}") + f":{t % 60:02d}"


def unir(plan, out, carpeta=None, ensayo=False):
    out.mkdir(parents=True, exist_ok=True); L, caps, t = [], [], 0.0
    for i, p in enumerate(plan["partes"]):
        f = Path(carpeta or out) / f"{p['video']}.mp4"
        if not f.exists(): S.run(["curl", "-sSfL", "--retry", "3", "-o", f, B + f.name], check=True)
        tot = dur(f); a, b = float(p.get("desde", 0)), min(tot, float(p.get("hasta", tot))); b = min(b, a + 12) if ensayo else b; n = b - a
        if n < 1: raise SystemExit(f"Parte {i} ({p['video']}): de {a} a {b} no queda nada; dura {tot:.1f} s")
        q = out / f"_{i:02d}.mp4"; fu = .2      # fundido corto: que no se note el corte
        S.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a}", "-i", f, "-t", f"{n}", "-vf", f"scale=1920:1080,fps=30,setsar=1,fade=in:0:d={fu},fade=out:st={n - fu:.3f}:d={fu}", "-af", f"aresample=48000,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000,afade=in:st=0:d=0.05,afade=out:st={n - .1:.3f}:d=0.1", "-ac", "2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-video_track_timescale", "30000", q], check=True)
        if p.get("capitulo"): caps.append((t, p["capitulo"]))
        t += dur(q); L.append(f"file '{q.resolve()}'")
    (out / "l.txt").write_text("\n".join(L)); fin = out / f"{plan['slug']}.mp4"; S.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", out / "l.txt", "-c", "copy", "-movflags", "+faststart", fin], check=True); d = dur(fin)
    if abs(d - t) > 1.5: raise SystemExit(f"Dura {d:.1f} s y tenía que durar {t:.1f}")
    if caps and caps[0][0] > 0: caps.insert(0, (0, plan.get("arranque", "Empieza")))
    r = {"slug": plan["slug"], "segundos": round(d, 1), "min": reloj(d), "capitulos": "\n".join(f"{reloj(x)} {n}" for x, n in caps)}; (out / "resumen.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(r, ensure_ascii=False, indent=1)); return fin


if __name__ == "__main__":
    s = sys.argv[1]; unir({"slug": s, **json.loads((D / f"{s}.json").read_text(encoding="utf-8"))}, Path("out_pelicula"), ensayo="--ensayo" in sys.argv)
