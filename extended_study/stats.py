import json
import glob
import numpy as np
from scipy.stats import wilcoxon
R = [json.load(open(f'results/r{i}.json')) for i in range(20)]
H = []
for s in ('main', 'block'):
    for t in ('y1', 'y2'):
        for k in R[0][s][t]:
            if k in ('oracle', 'sd', 'mean', 'ridge:gmr'):
                continue
            d = np.array([r[s][t][k]-r[s][t]['ridge:gmr'] for r in R])
            H.append([wilcoxon(d).pvalue, s, t, k, d.mean(), (d > 0).sum()])
H.sort(key=lambda x: x[0])
m = len(H)
c = 0
for i, h in enumerate(H):
    c = max(c, min(1, h[0]*(m-i)))
    h.append(c)
print(m)
for h in sorted(H, key=lambda x: (x[1], x[2], x[3])): print(
    h[1], h[2], f'{h[3]:20s} d={h[4]:+.4f} wins={h[5]} p={h[0]:.4g} holm={h[6]:.4g}')
