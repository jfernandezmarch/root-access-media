import sys, json, soundfile as sf, re, os
sys.path.insert(0,'.'); from melodia import melodia; from medir import medir
base, out, k, baja, objetivo = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]); tomas = sys.argv[6].split(','); os.makedirs(out, exist_ok=True); T=[]
for i, t in enumerate(tomas):
    x, sr = sf.read(f'/home/claude/root-access-media/voces7/{base}/{t}.wav', dtype='float32')
    F = {p['f']: p for p in json.load(open(f'/home/claude/root-access-media/voces7/{base}/{t[0]}.json'))}[t]
    y = melodia(x, sr, k, baja, hi=300) if (k != 1 or baja != 1) else x; sf.write(f'{out}/{i}.wav', y, sr); T.append(round(max(.82, min(1.05, objetivo/F['ppm'])), 3)); print(t, medir(y, sr))
json.dump(T, open(out+'/t.json','w')); print(T)
