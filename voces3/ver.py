import json,glob
for f in sorted(glob.glob('voces3/*/cand_*.json')): d=json.load(open(f));q=d['medidas'];print(f[7:-5],d['nota'],q['natural'],q['zeta_pct'],q['fallos_pct'],q['ppm'],q['e'])
for f in sorted(glob.glob('voces3/*/ficha.json')):
    d=json.load(open(f));print(d['id'],d['base'])
    for q in d['frases']: print('  ',q['i'],q['nota'],q['natural'],q['zeta_pct'],q['fallos_pct'],q['ppm'],q['e'])
