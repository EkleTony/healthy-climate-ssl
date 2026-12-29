import os
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from geo import *
import sys
import json
import warnings
import numpy as np
warnings.filterwarnings('ignore')
def rm(a, b): return float(np.sqrt(np.mean((a-b)**2)))


def nw(Ct, yt, Cq, h):
    d = ((Cq[:, None]-Ct[None])**2).sum(-1)
    d = d-d.min(1, keepdims=True)
    w = np.exp(-d/(2*h*h))
    return w@yt/w.sum(1)


def idw(Ct, yt, Cq): w = 1/((Cq[:, None]-Ct[None])
                            ** 2).sum(-1).clip(1e-12); return w@yt/w.sum(1)


def tune(fs, va, te, yv):   # fs: list of predictors
    return min(fs, key=lambda f: rm(f(va), yv))(te)


def evaluate(D, Z, tr, va, te, heavy=True):
    out = {}
    C = D['C']
    cs = StandardScaler().fit(C[tr]).transform(C)
    raw = np.hstack(D['X']+[C])
    src, dst = edges(C)
    A = agg(src, dst, len(C))
    sm = np.hstack([raw, A@raw, A@(A@raw)])
    R = {'raw': raw, 'raw+smooth': sm, **Z}
    R = {k: StandardScaler().fit(v[tr]).transform(v) for k, v in R.items()}
    for t, y in D['y'].items():
        o = {}
        yt, yv, yq = y[tr], y[va], y[te]
        o['oracle'] = rm(D['e'][t][te], 0)
        o['mean'] = rm(yq, yt.mean())
        o['sd'] = float(yq.std())
        o['idw'] = rm(idw(cs[tr], yt, cs[te]), yq)
        ks = [k for k in (3, 5, 10, 20, 30, 50, 75, 100) if k <= len(tr)]
        o['knn'] = rm(tune([KNeighborsRegressor(k, weights='distance').fit(
            cs[tr], yt).predict for k in ks], cs[va], cs[te], yv), yq)
        o['nwkr'] = rm(tune([lambda q, h=h:nw(cs[tr], yt, q, h)
                       for h in (.05, .1, .2, .3, .5, .75, 1.)], cs[va], cs[te], yv), yq)
        mu = yt.mean()
        def kr(F): return rm(tune([(lambda m: lambda q: m.predict(q)+mu)(KernelRidge(alpha=a, gamma=g/F.shape[1],
                                                                                     kernel='rbf').fit(F[tr], yt-mu)) for a in (.1, 1., 10.) for g in (.03, .1, .3, 1.)], F[va], F[te], yv), yq)
        if heavy:
            o['krr_coords'] = kr(cs)
            o['krr_raw'] = kr(R['raw'])
            o['gbdt_raw'] = rm(tune([HistGradientBoostingRegressor(learning_rate=.05, max_iter=n, max_leaf_nodes=l, random_state=0).fit(
                R['raw'][tr], yt).predict for n in (50, 100, 200) for l in (4, 8, 16)], R['raw'][va], R['raw'][te], yv), yq)
        for k, F in R.items():
            o['ridge:'+k] = rm(tune([Ridge(a).fit(F[tr], yt).predict for a in (
                1e-2, 1e-1, 1., 10., 100., 1000.)], F[va], F[te], yv), yq)
        out[t] = o
    return out


def run(seed):
    D = generate(seed)
    Z = {'gmr': embed(D, seed), 'gmr-untrained': embed(D, seed, epochs=0), 'gmr-nograph': embed(D, seed,
                                                                                                graph=False), 'gmr-nosmooth': embed(D, seed, lam=0), 'gmr-nocoords': embed(D, seed, coords=False)}
    tr, va, te = split(D['st'], seed)
    r = {'seed': seed, 'main': evaluate(D, Z, tr, va, te)}
    Zs = {k: Z[k] for k in ('gmr', 'gmr-untrained')}
    for n in (25, 50, 100, 200, 400):
        a = int(n*.8)
        r[f'n{n}'] = evaluate(D, Zs, tr[:a], tr[a:n], te, True)
    rg = np.random.default_rng(seed+99)
    s = rg.permutation(10)
    q = np.isin(D['st'], s[:2])
    v = np.isin(D['st'], s[2:3])
    i = np.arange(2000)
    r['block'] = evaluate(D, Zs, i[~q & ~v], i[v], i[q])
    return r


os.makedirs('results', exist_ok=True)
for s in range(int(sys.argv[1]), 20, 2):
    if os.path.exists(f"results/r{s}.json"):
        continue
    r = run(s)
    open(f'results/r{s}.json', 'w').write(json.dumps(r))
    print(s, {k: round(v, 4) for k, v in r['main']['y1'].items()}, flush=True)
