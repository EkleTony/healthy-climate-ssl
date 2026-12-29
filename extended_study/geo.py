"""NumPy re-implementation of GeoModRank (same architecture, loss, optimiser and
hyper-parameters as github.com/EkleTony/healthy-climate-ssl) with extended controls."""
import numpy as np
import scipy.sparse as sp
from scipy.special import erf
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
def field(c, s): return s*(np.sin(.5*c[:, 0])+np.cos(.5*c[:, 1]))


def generate(seed, N=2000, K=10, dc=8, dp=6, ds=10, mc=.05, mp=.30, ms=.20):
    np.random.seed(seed)
    R = np.random
    cen = R.uniform(-5, 5, (K, 2))
    cid = R.choice(K, size=N)
    C = cen[cid]+R.normal(0, .8, (N, 2))
    st = KMeans(K, random_state=seed, n_init=10).fit_predict(C)
    g, l = field(C, 1.), field(C, .6)
    cl = np.stack([g+R.normal(0, .3, N) for _ in range(dc)], 1)
    po = np.stack([l+.5*g+R.normal(0, .4, N) for _ in range(dp)], 1)
    sh = R.normal(0, .6, K)
    so = np.stack([sh[st]+R.normal(0, .5, N) for _ in range(ds)], 1)
    M = [R.rand(N, dc) > mc, R.rand(N, dp) > mp, R.rand(N, ds) > ms]
    X = [a*m for a, m in zip((cl, po, so), M)]
    e1 = R.normal(0, .5, N)
    y1 = g+.3*X[0].mean(1)+.2*X[1].mean(1)+.15*sh[st]+e1
    e2 = R.normal(0, .5, N)
    y2 = l+.4*X[2].mean(1)+.1*X[0].mean(1)-.1*sh[st]+e2
    return dict(C=C, st=st, X=X, M=M, y={'y1': y1, 'y2': y2}, e={'y1': e1, 'y2': e2})


def split(st, seed):
    r = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for s in np.unique(st):
        p = r.permutation(np.where(st == s)[0])
        a = round(len(p)*.7)
        b = a+round(len(p)*.1)
        tr += [p[:a]]
        va += [p[a:b]]
        te += [p[b:]]
    return r.permutation(np.concatenate(tr)), np.concatenate(va), np.concatenate(te)


def knn(C, k=10): return NearestNeighbors(
    n_neighbors=k+1).fit(C).kneighbors(C)[1][:, 1:]


def edges(C, k=10):
    nb = knn(C, k)
    # src=i -> dst=neighbour, as in the repo
    return np.repeat(np.arange(len(C)), k), nb.ravel()


def agg(src, dst, N):
    A = sp.csr_matrix((np.ones(len(src)), (dst, src)), (N, N))
    d = np.asarray(A.sum(1)).ravel()
    return sp.diags(1/np.maximum(d, 1))@A


def gelu(x): return x*.5*(1+erf(x/np.sqrt(2)))
def dgelu(x): return .5*(1+erf(x/np.sqrt(2)))+x*np.exp(-x*x/2)/np.sqrt(2*np.pi)


class Net:
    def __init__(s, dims, rng, z=64, H=192, L=2, hid=128, p=.1, graph=True):
        s.r, s.z, s.L, s.p, s.graph = rng, z, L, p, graph
        s.P = {}

        def lin(n, i, o, b=True):
            q = 1/np.sqrt(i)
            s.P[n] = rng.uniform(-q, q, (i, o))
            if b:
                s.P[n+'b'] = rng.uniform(-q, q, o)
        for m, d in enumerate(dims):
            lin(f'e{m}1', d, hid)
            lin(f'e{m}2', hid, z)
            lin(f'd{m}1', z, hid)
            lin(f'd{m}2', hid, d)
        lin('pre', 3*z, H)
        lin('post', H, 3*z)
        for l in range(L):
            lin(f'c{l}n', H, H)
            lin(f'c{l}r', H, H, False)

    def drop(s, x, T):
        if not T:
            return x, None
        m = (s.r.random(x.shape) >= s.p)/(1-s.p)
        return x*m, m

    def enc(s, X, A, T=False):
        P = s.P
        c = {'X': X}
        h = []
        for m, x in enumerate(X):
            a = x@P[f'e{m}1']+P[f'e{m}1b']
            u, dm = s.drop(gelu(a), T)
            c[m] = (a, u, dm)
            h.append(u@P[f'e{m}2']+P[f'e{m}2b'])
        h = np.concatenate(h, 1)
        c['h'] = h
        a = h@P['pre']+P['preb']
        v, dm = s.drop(gelu(a), T)
        c['pre'] = (a, dm)
        c['v'] = [v]
        c['a'] = []
        for l in range(s.L):
            n = A@v if s.graph else np.zeros_like(v)
            a = n@P[f'c{l}n']+P[f'c{l}nb']+v@P[f'c{l}r']
            o, dm = s.drop(gelu(a), T)
            c['a'].append((a, n, dm))
            v = o
            c['v'].append(v)
        return v@P['post']+P['postb'], c

    def step(s, X, Xt, W, A, At, lap, lam):
        z, c = s.enc(X, A, True)
        P = s.P
        G = {}
        loss = 0
        gz = np.zeros_like(z)
        for m, (x, w) in enumerate(zip(Xt, W)):
            zz = z[:, m*s.z:(m+1)*s.z]
            a = zz@P[f'd{m}1']+P[f'd{m}1b']
            u, dm = s.drop(gelu(a), True)
            o = u@P[f'd{m}2']+P[f'd{m}2b']
            n = max(w.sum(), 1)
            r = (o-x)*w
            loss += (r*r).sum()/n
            g = 2*r/n
            G[f'd{m}2'] = u.T@g
            G[f'd{m}2b'] = g.sum(0)
            g = (g@P[f'd{m}2'].T)*dm*dgelu(a)
            G[f'd{m}1'] = zz.T@g
            G[f'd{m}1b'] = g.sum(0)
            gz[:, m*s.z:(m+1)*s.z] = g@P[f'd{m}1'].T
        if lam:
            gz += lam*2*(lap@z)
        v = c['v'][-1]
        G['post'] = v.T@gz
        G['postb'] = gz.sum(0)
        g = gz@P['post'].T
        for l in range(s.L)[::-1]:
            a, n, dm = c['a'][l]
            g = g*dm*dgelu(a)
            G[f'c{l}n'] = n.T@g
            G[f'c{l}nb'] = g.sum(0)
            G[f'c{l}r'] = c['v'][l].T@g
            g = (At@(g@P[f'c{l}n'].T) if s.graph else 0)+g@P[f'c{l}r'].T
        a, dm = c['pre']
        g = g*dm*dgelu(a)
        G['pre'] = c['h'].T@g
        G['preb'] = g.sum(0)
        g = g@P['pre'].T
        for m in range(3):
            q = g[:, m*s.z:(m+1)*s.z]
            a, u, dm = c[m]
            G[f'e{m}2'] = u.T@q
            G[f'e{m}2b'] = q.sum(0)
            q = (q@P[f'e{m}2'].T)*dm*dgelu(a)
            G[f'e{m}1'] = X[m].T@q
            G[f'e{m}1b'] = q.sum(0)
        return loss, G


def embed(D, seed, epochs=100, rho=.3, lam=1e-3, coords=True, graph=True, L=2, lr=1e-3, wd=1e-5, k=10, ret=False):
    r = np.random.default_rng(1000+seed)
    N = len(D['C'])
    src, dst = edges(D['C'], k)
    A = agg(src, dst, N).tocsr()
    At = A.T.tocsr()
    X = [x.copy() for x in D['X']]
    O = [m.copy() for m in D['M']]
    if coords:
        c = (D['C']-D['C'].mean(0))/D['C'].std(0)
        X = [np.hstack([x, c]) for x in X]
        O = [np.hstack([o, np.ones((N, 2), bool)]) for o in O]
    B = sp.csr_matrix((np.ones(len(src)), (src, dst)), (N, N))
    S = B+B.T
    lap = (sp.diags(np.asarray(S.sum(1)).ravel())-S)/len(src)
    net = Net([x.shape[1] for x in X], r, L=L, graph=graph)
    m1 = {k_: 0 for k_ in net.P}
    m2 = dict(m1)
    hist = []
    for t in range(1, epochs+1):
        W = [(r.random(o.shape) < rho) & o for o in O]
        ls, G = net.step([x*~w for x, w in zip(X, W)], X, W, A, At, lap, lam)
        hist.append(ls)
        for q in net.P:
            g = G[q]+wd*net.P[q]
            m1[q] = .9*m1[q]+.1*g
            m2[q] = .999*m2[q]+.001*g*g
            net.P[q] = net.P[q]-lr*(m1[q]/(1-.9**t)) / \
                (np.sqrt(m2[q]/(1-.999**t))+1e-8)
    z = net.enc(X, A)[0]
    return (z, hist, net, (X, A, At, lap)) if ret else z


if __name__ == '__main__':
    # finite-difference gradient check (dropout off)
    import time
    D = generate(7, N=120)
    z, h, net, (X, A, At, lap) = embed(D, 7, epochs=2, ret=True)
    net.p = 0.
    W = [np.random.default_rng(0).random(x.shape) < .3 for x in X]
    def f(): return net.step(X, X, W, A, At, lap, 0)

    def tot(): l, _ = f(); zz = net.enc(X, A)[
        0]; return l+.5*(zz*(lap@zz)).sum()*2
    _, G = net.step(X, X, W, A, At, lap, 1.0)
    for q in ('e01', 'e22', 'pre', 'c0n', 'c0r', 'c1nb', 'post', 'd11', 'd22'):
        P = net.P[q]
        i = np.unravel_index(3, P.shape)
        o = P[i]
        P[i] = o+1e-5
        a = tot()
        P[i] = o-1e-5
        b = tot()
        P[i] = o
        print(q, '%.6e %.6e' % ((a-b)/2e-5, G[q][i]))
    t = time.time()
    D = generate(7)
    z, h, *_ = embed(D, 7, ret=True)
    print('time', time.time()-t, h[0], h[-1], z.shape)
