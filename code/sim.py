import numpy as np, pandas as pd, math, time

STEP = 300.0
BW = 62.5                      # MB/s (half of 1 Gbit/s, as in CloudSim)
M = 16
CAP = np.array([4000. if j % 2 == 0 else 6000. for j in range(M)])
PIDLE = np.array([70. if j % 2 == 0 else 90. for j in range(M)])
PMAX = np.array([120. if j % 2 == 0 else 160. for j in range(M)])
ZONE = np.array([(j // 2) % 2 for j in range(M)])
CIREF = 400.
ESCALE = STEP * 160.
ALL_ON = np.ones(M, bool)


def load_data(path):
    d = pd.read_csv(path)
    d.columns = ['sim', 'vm', 't', 'freq', 'u']
    out = {}
    for s, g in d.groupby('sim'):
        vms = sorted(g.vm.unique())
        piv = g.pivot(index='vm', columns='t', values='u').loc[vms].values
        fr = g.groupby('vm').freq.first().loc[vms].values.astype(float)
        out[int(s)] = (fr, piv)
    return out


def ci_vec(scen, t):
    if scen == 'S1':
        return np.full(M, 400.)
    if scen == 'S2':
        h = t / 12.0
        return np.full(M, 400. - 150. * math.cos(2 * math.pi * (h - 2.0) / 24.0))
    if scen == 'S3':
        return np.where(ZONE == 0, 250., 550.)
    raise ValueError(scen)


def pw(load, on):
    u = np.minimum(load / CAP, 1.0)
    return np.where(on, PIDLE + (PMAX - PIDLE) * u, 0.0)


def pabfd(dem, ids, load, cnt, excl, thr):
    load = load.copy(); cnt = cnt.copy()
    res = -np.ones(len(ids), int)
    for k in np.argsort(-dem[ids]):
        d = dem[ids[k]]
        ok = (~excl) & ((load + d) / CAP <= thr)
        if not ok.any():
            continue
        dp = pw(load + d, ALL_ON) - pw(load, cnt > 0)
        h = int(np.argmin(np.where(ok, dp, np.inf)))
        res[k] = h; load[h] += d; cnt[h] += 1
    return res


# ---------------------------------------------------------------- agent
class QNet:
    def __init__(self, din, seed, lr=1e-3, hid=64):
        r = np.random.default_rng(seed)
        self.p = [r.normal(0, math.sqrt(2 / din), (din, hid)), np.zeros(hid),
                  r.normal(0, math.sqrt(2 / hid), (hid, hid)), np.zeros(hid),
                  r.normal(0, math.sqrt(1 / hid), (hid, 1)), np.zeros(1)]
        self.t = [x.copy() for x in self.p]
        self.m = [np.zeros_like(x) for x in self.p]
        self.v = [np.zeros_like(x) for x in self.p]
        self.lr = lr; self.k = 0

    @staticmethod
    def fwd(p, X, cache=False):
        z1 = X @ p[0] + p[1]; a1 = np.maximum(z1, 0)
        z2 = a1 @ p[2] + p[3]; a2 = np.maximum(z2, 0)
        q = (a2 @ p[4] + p[5])[:, 0]
        return (q, (X, z1, a1, z2, a2)) if cache else q

    def update(self, X, y):
        q, (X, z1, a1, z2, a2) = self.fwd(self.p, X, True)
        g = ((q - y) / len(y))[:, None]
        gW3 = a2.T @ g; gb3 = g.sum(0)
        d2 = (g @ self.p[4].T) * (z2 > 0)
        gW2 = a1.T @ d2; gb2 = d2.sum(0)
        d1 = (d2 @ self.p[2].T) * (z1 > 0)
        gW1 = X.T @ d1; gb1 = d1.sum(0)
        grads = [gW1, gb1, gW2, gb2, gW3, gb3]
        self.k += 1
        for i, g_ in enumerate(grads):
            g_ = np.clip(g_, -5, 5)
            self.m[i] = 0.9 * self.m[i] + 0.1 * g_
            self.v[i] = 0.999 * self.v[i] + 0.001 * g_ * g_
            mh = self.m[i] / (1 - 0.9 ** self.k); vh = self.v[i] / (1 - 0.999 ** self.k)
            self.p[i] = self.p[i] - self.lr * mh / (np.sqrt(vh) + 1e-8)
        return float(np.mean((q - y) ** 2))


class Agent:
    def __init__(self, din, seed, gamma=0.95, buf=20000, batch=32, tgt_every=200, lr=1e-3):
        self.net = QNet(din, seed, lr); self.din = din
        self.gamma = gamma; self.cap = buf; self.batch = batch; self.tgt_every = tgt_every
        self.buf = []; self.pos = 0; self.steps = 0
        self.rng = np.random.default_rng(seed + 12345)

    def q(self, s, descs):
        X = np.hstack([np.repeat(s[None, :], len(descs), 0), descs])
        return QNet.fwd(self.net.p, X)

    def push(self, s, d, r, ns, nd, done):
        item = (np.concatenate([s, d]), r, None if done else np.hstack([np.repeat(ns[None, :], len(nd), 0), nd]))
        if len(self.buf) < self.cap: self.buf.append(item)
        else: self.buf[self.pos] = item; self.pos = (self.pos + 1) % self.cap

    def learn(self):
        if len(self.buf) < 64: return
        idx = self.rng.integers(0, len(self.buf), self.batch)
        X = np.stack([self.buf[i][0] for i in idx]); r = np.array([self.buf[i][1] for i in idx])
        y = r.copy()
        sets = [(k, self.buf[i][2]) for k, i in enumerate(idx) if self.buf[i][2] is not None]
        if sets:
            Xn = np.vstack([s for _, s in sets]); lens = [len(s) for _, s in sets]
            qo = QNet.fwd(self.net.p, Xn); qt = QNet.fwd(self.net.t, Xn)
            o = 0
            for (k, _), L in zip(sets, lens):
                a = int(np.argmax(qo[o:o + L])); y[k] = r[k] + self.gamma * qt[o + a]; o += L
        self.net.update(X, y)
        self.steps += 1
        if self.steps % self.tgt_every == 0:
            self.net.t = [x.copy() for x in self.net.p]


# ---------------------------------------------------------------- simulation
def simulate(fr, U, method, scen, rng, agent=None, train=False, eps=0.0, cfg=None):
    cfg = cfg or {}
    w1, w2, w3, w4 = cfg.get('w', (0.35, 0.25, 0.30, 0.10))
    use_c = cfg.get('carbon', True)
    mask_on = cfg.get('mask', True)
    K = cfg.get('K', 4); NN = cfg.get('n', 10); TT = cfg.get('T', 15); PA = 0.25
    bonus = 0.05
    if use_c:
        wE, wC = w1, w2
    else:
        wE, wC = w1 + w2, 0.0
    n, T = U.shape
    dem = U * fr[:, None]
    ram = 0.5 * fr / 1000 * 1024
    mig_t = ram / BW
    CR = dem.sum(1) * STEP
    # initial placement
    cnt0 = np.zeros(M, int); load0 = np.zeros(M)
    h0 = pabfd(dem[:, 0], np.arange(n), load0, cnt0, np.zeros(M, bool), 0.8)
    host = h0.copy()
    for v in np.where(h0 < 0)[0]:
        ld = np.bincount(host[host >= 0], weights=dem[host >= 0, 0], minlength=M)
        host[v] = int(np.argmax(CAP - ld))
    Ekwh = 0.0; Ckg = 0.0; Ts = np.zeros(M); Ta = np.zeros(M); Cd = np.zeros(n)
    nmig = 0; uh = np.zeros((T, M))
    ser_on = np.zeros(T); ser_E = np.zeros(T)
    pending = []
    thr_sel = 0.8 if method == 'THR-MMT' else 1 / 1.2
    rl = method in ('CSRL-CSC', 'DQN-only')
    prev = None            # (s, desc, plan_r) awaiting realized SLA term
    held = []
    ep_reward = 0.0
    hist_over = []; hist_pdm = []
    xs = np.arange(10) - 4.5

    def state_vec(u, on, t, nvm, cih):
        act = u[on]
        return np.array([act.mean() if len(act) else 0.0,
                         float(np.mean(u[on] >= 0.9999)) if on.any() else 0.0,
                         np.mean(hist_over[-12:]) if hist_over else 0.0,
                         min(1.0, 10 * np.mean(hist_pdm[-12:])) if hist_pdm else 0.0,
                         (cih.mean() / CIREF) if use_c else 0.0,
                         min(nvm, 10) / 10.0,
                         math.sin(2 * math.pi * t / 288), math.cos(2 * math.pi * t / 288)])

    for t in range(T):
        d = dem[:, t]
        load = np.bincount(host, weights=d, minlength=M); cnt = np.bincount(host, minlength=M)
        on = (cnt > 0) if method != 'NPA' else ALL_ON.copy()
        u = load / CAP; uh[t] = u
        P = pw(load, on)
        Eh = P * STEP
        cd_step = 0.0
        for (v, s_, dd) in pending:
            md = min(mig_t[v], STEP)
            cd_step += 0.1 * d[v] * md; Cd[v] += 0.1 * d[v] * md
            for hh in (s_, dd):
                Eh[hh] += (PMAX[hh] - PIDLE[hh]) * 0.1 * d[v] / CAP[hh] * md
        pending = []
        cih = ci_vec(scen, t)
        Ekwh += Eh.sum() / 3.6e6; Ckg += (Eh * cih).sum() / 3.6e6 / 1000.0
        over = on & (load >= CAP * 0.9999)
        Ts += over * STEP; Ta += on * STEP
        ser_on[t] = on.sum(); ser_E[t] = Eh.sum()
        fo = over.sum() / max(1, on.sum())
        pdm_step = cd_step / max(1.0, d.sum() * STEP)
        hist_over.append(fo); hist_pdm.append(pdm_step)
        # finalize reward of previous decision
        if prev is not None:
            sla = 10 * fo + 50 * pdm_step
            prev['r'] -= w3 * sla
            ep_reward += prev['r']
            held.append(prev); prev = None
        if method in ('NPA',) or t == T - 1:
            continue
        # ---- detection
        if method == 'THR-MMT':
            flagged = on & (u > 0.8)
        else:
            if t >= 9:
                y = uh[t - 9:t + 1]
                ym = y.mean(0)
                slope = (xs[:, None] * (y - ym)).sum(0) / (xs ** 2).sum()
                pred = ym + slope * (10 - 4.5)
                flagged = on & (1.2 * pred >= 1.0)
            else:
                flagged = on & (1.2 * u >= 1.0)
        movers = []
        loadc = load.copy()
        for j in np.where(flagged)[0]:
            vms = np.where(host == j)[0]
            vms = vms[np.argsort(ram[vms])]
            for v in vms:
                if loadc[j] / CAP[j] <= thr_sel: break
                movers.append(v); loadc[j] -= d[v]
        movers = np.array(movers, int)
        # underload
        cand = on & (~flagged)
        under = np.array([], int); jmin = -1
        if cand.sum() > 1:
            jmin = int(np.argmin(np.where(cand, u, np.inf)))
            vu = np.where(host == jmin)[0]
            vu = np.array([v for v in vu if v not in set(movers)], int)
            if len(vu):
                excl2 = flagged.copy(); excl2[jmin] = True
                cntc = np.bincount(np.delete(host, movers), minlength=M) if len(movers) else cnt.copy()
                res = pabfd(dem[:, t], vu, loadc, cntc, excl2, thr_sel)
                if (res >= 0).all(): under = vu
        Vm = np.concatenate([movers, under]).astype(int)
        # held transitions with no more decisions: push later
        if len(Vm) == 0:
            continue
        excl = flagged.copy()
        if len(under): excl[jmin] = True
        src = host[Vm]
        if method in ('THR-MMT', 'LR-MMT'):
            thr_p = 0.8 if method == 'THR-MMT' else 1 / 1.2
            cntc = np.bincount(np.delete(host, Vm), minlength=M)
            ldc = load.copy()
            for v in Vm: ldc[host[v]] -= d[v]
            dest = pabfd(dem[:, t], Vm, ldc, cntc, excl, thr_p)
            for k, v in enumerate(Vm):
                if dest[k] >= 0 and dest[k] != host[v]:
                    pending.append((v, host[v], dest[k])); host[v] = dest[k]; nmig += 1
            continue
        # ----------------------------------------- hybrid / learning methods
        ldv = load.copy(); cntv = cnt.copy()
        for v in Vm:
            ldv[host[v]] -= d[v]; cntv[host[v]] -= 1
        s_vec = state_vec(u, on, t, len(Vm), cih)
        pold = pw(load, cnt > 0)

        if method == 'DQN-only':
            order = np.argsort(-d[Vm])
            cl = ldv.copy(); cc = cntv.copy()
            lim = 0.95 if mask_on else 1.0
            for oi, k in enumerate(order):
                v = Vm[k]; sh = src[k]
                feas = [h for h in range(M) if (not excl[h]) and h != sh and (cl[h] + d[v]) / CAP[h] <= lim]
                hs = feas + [sh]
                descs = np.zeros((len(hs), 7))
                for i, h in enumerate(hs):
                    dp = pw(cl[h] + d[v], ALL_ON)[h] - pw(cl, cc > 0)[h]
                    ua = (cl[h] + d[v]) / CAP[h]
                    mv = 0.0 if h == sh else 1.0
                    descs[i] = [dp * STEP / ESCALE, dp * STEP / ESCALE * cih[h] / CIREF if use_c else 0.0,
                                max(0.0, ua - 0.9) / 0.1 / 5, mv * mig_t[v] / STEP, mv, 1.0 - mv,
                                float(cc[h] == 0 and mv == 1.0)]
                if len(hs) == 1:
                    a = 0
                else:
                    qv = agent.q(s_vec, descs)
                    if train and rng.random() < eps: a = int(rng.integers(len(hs)))
                    else: a = int(np.argmax(qv))
                h = hs[a]
                ds = descs[a]
                r_plan = -(wE * ds[0] + wC * ds[1] + w3 * ds[2] + w4 * ds[3])
                # finalize previous transition of this step (needs next descs)
                if held and train:
                    pt = held.pop()
                    agent.push(pt['s'], pt['d'], pt['r'], s_vec, descs, False)
                    agent.learn()
                if train:
                    last = (oi == len(order) - 1)
                    item = {'s': s_vec, 'd': ds, 'r': r_plan}
                    if last: prev = item
                    else:
                        # next VM's descs are not yet known: hold until next iteration
                        held.append(item)
                cl[h] += d[v]; cc[h] += 1
                if h != sh:
                    pending.append((v, sh, h)); host[v] = h; nmig += 1
            continue

        # CS candidate generation
        Lh = []; stay_idx = []
        pool = []
        for k, v in enumerate(Vm):
            sh = src[k]
            ok = (~excl) & ((ldv + d[v]) / CAP <= 1.0); ok[sh] = False
            dp = pw(ldv + d[v], ALL_ON) - pw(ldv, cntv > 0)
            hs = np.where(ok)[0]
            hs = hs[np.argsort(dp[hs])]
            Lh.append(np.concatenate([hs, [sh]]).astype(int))
        sizes = np.array([len(l) for l in Lh])
        dv = d[Vm]
        ordv = np.argsort(-dv)
        idxs = np.arange(len(Vm))

        def decode(x):
            ld = ldv.copy(); ct = cntv.copy(); dest = np.empty(len(Vm), int)
            for k in ordv:
                lst = Lh[k]; i = int(x[k]); sh = src[k]
                while True:
                    h = lst[i]
                    if h == sh or (ld[h] + dv[k]) / CAP[h] <= 1.0: break
                    i += 1
                    if i >= len(lst): h = sh; i = len(lst) - 1; break
                x[k] = i; dest[k] = h; ld[h] += dv[k]; ct[h] += 1
            return dest, ld, ct

        def terms(dest, ld, ct):
            pn = pw(ld, ct > 0)
            dP = pn - pold
            E_ = dP.sum() * STEP / ESCALE
            C_ = (dP * cih / CIREF).sum() * STEP / ESCALE if use_c else 0.0
            risk = np.maximum(0.0, ld / CAP - 0.9).sum() / 0.1 / 5
            moved = dest != src
            mg = (mig_t[Vm][moved]).sum() / STEP
            emp = float(((cnt > 0) & (ct == 0)).sum())
            mxu = (ld[dest[moved]] / CAP[dest[moved]]).max() if moved.any() else 0.0
            return np.array([E_, C_, risk, mg, moved.mean(), float(not moved.any()), emp]), mxu

        def fitness(tv):
            return wE * tv[0] + wC * tv[1] + w3 * tv[2] + w4 * tv[3]

        # seed nest from PABFD
        thr_p = 1 / 1.2
        dseed = pabfd(dem[:, t], Vm, ldv, cntv, excl, thr_p)
        x0 = np.empty(len(Vm), int)
        for k in range(len(Vm)):
            lst = Lh[k]
            pos = np.where(lst == dseed[k])[0] if dseed[k] >= 0 else []
            x0[k] = pos[0] if len(pos) else len(lst) - 1
        nests = [x0]
        for _ in range(NN - 1):
            nests.append(np.minimum(rng.geometric(0.45, len(Vm)) - 1, sizes - 1).astype(int))
        fits = []; infos = []; dests = []
        for x in nests:
            dest, ld, ct = decode(x); tv, mx = terms(dest, ld, ct)
            fits.append(fitness(tv)); infos.append((tv, mx)); dests.append(dest)
        sig = (math.gamma(2.5) * math.sin(math.pi * 1.5 / 2) /
               (math.gamma(1.25) * 1.5 * 2 ** 0.25)) ** (1 / 1.5)
        for it in range(TT):
            i = int(rng.integers(NN)); x = nests[i].copy()
            mv = rng.random(len(Vm)) < 0.5
            uu = rng.normal(0, sig, len(Vm)); vv = rng.normal(0, 1, len(Vm))
            Ls = uu / np.abs(vv) ** (1 / 1.5)
            x = np.clip(x + np.where(mv, np.round(1.5 * Ls), 0).astype(int), 0, sizes - 1)
            dest, ld, ct = decode(x); tv, mx = terms(dest, ld, ct); f = fitness(tv)
            j = int(rng.integers(NN))
            if f < fits[j]:
                nests[j] = x; fits[j] = f; infos[j] = (tv, mx); dests[j] = dest
            kk = max(1, int(PA * NN))
            for j in np.argsort(fits)[-kk:]:
                if j == int(np.argmin(fits)): continue
                xr = np.minimum(rng.geometric(0.45, len(Vm)) - 1, sizes - 1).astype(int)
                dest, ld, ct = decode(xr); tv, mx = terms(dest, ld, ct)
                nests[j] = xr; fits[j] = fitness(tv); infos[j] = (tv, mx); dests[j] = dest
        order = np.argsort(fits)
        plans = []; seen = set()
        for j in order:
            key = tuple(dests[j])
            if key in seen: continue
            if (dests[j] == src).all(): continue
            seen.add(key); plans.append((dests[j], infos[j][0], infos[j][1]))
            if len(plans) >= K: break
        if method == 'CS-only':
            # best nest overall (may be the no-migration plan)
            jb = int(order[0]); dest = dests[jb]
        else:
            ld_n = ldv.copy(); ct_n = cntv.copy()
            for k in range(len(Vm)): ld_n[src[k]] += dv[k]; ct_n[src[k]] += 1
            tv0, _ = terms(src.copy(), ld_n, ct_n)
            acts = [(src.copy(), tv0, 0.0)] + plans
            descs = np.array([a[1] for a in acts])
            allowed = np.ones(len(acts), bool)
            if mask_on:
                for i in range(1, len(acts)):
                    if acts[i][2] > 0.95: allowed[i] = False
            qv = agent.q(s_vec, descs)
            ai = np.where(allowed)[0]
            if train and rng.random() < eps: a = int(rng.choice(ai))
            else: a = int(ai[np.argmax(qv[ai])])
            dest = acts[a][0]
            ds = descs[a]
            r_plan = -(wE * ds[0] + wC * ds[1] + w4 * ds[3]) + bonus * ds[6]
            if train:
                for pt in held:
                    agent.push(pt['s'], pt['d'], pt['r'], s_vec, descs, False); agent.learn()
                held = []
                prev = {'s': s_vec, 'd': ds, 'r': r_plan}
        for k, v in enumerate(Vm):
            if dest[k] != host[v]:
                pending.append((v, host[v], dest[k])); host[v] = dest[k]; nmig += 1

    # end of episode: push remaining transitions as terminal
    if train and agent is not None:
        if prev is not None:
            ep_reward += prev['r']; held.append(prev)
        for pt in held:
            agent.push(pt['s'], pt['d'], pt['r'], pt['s'], pt['d'][None, :], True); agent.learn()
    used = Ta > 0
    SLATAH = float((Ts[used] / Ta[used]).mean()) if used.any() else 0.0
    PDM = float((Cd / CR).mean())
    SLAV = SLATAH * PDM
    return dict(E=Ekwh, C=Ckg, SLATAH=SLATAH * 100, PDM=PDM * 100, SLAV=SLAV, N=nmig, ESV=Ekwh * SLAV,
                act=float(ser_on.mean()), ser_on=ser_on, ser_E=ser_E, ep_reward=ep_reward)
