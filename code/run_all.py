import pickle, time, sys, os, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent   # repository root
from sim import *
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data' / 'tpds-2012-workload.csv'
PKL = ROOT / 'results' / 'results.pkl'
PKL.parent.mkdir(exist_ok=True)
D = load_data(str(DATA))
TRAIN = list(range(0, 20)); TEST = list(range(60, 100))
RES = {}; LOGS = {}
if PKL.exists():
    _o = pickle.load(open(PKL,'rb')); RES = _o['res']; LOGS = _o['logs']
t00 = time.time()

def save():
    pickle.dump({'res': RES, 'logs': LOGS, 'train': TRAIN, 'test': TEST}, open(PKL, 'wb'))

def slim(r):
    return {k: v for k, v in r.items() if k not in ('ep_reward',)}

def heur(method, scen):
    if (method, scen) in RES: return
    out = []
    for s in TEST:
        fr, U = D[s]
        out.append(slim(simulate(fr, U, method, scen, np.random.default_rng(s))))
    RES[(method, scen)] = [out]
    print(method, scen, 'done', round(time.time() - t00), flush=True); save()

def learn(name, method, scen, cfg, nseeds):
    if (name, scen) in RES: return
    allseeds = []; logs = []
    for sd in range(nseeds):
        rng = np.random.default_rng(1000 + sd)
        ag = Agent(15, sd) if method in ('CSRL-CSC', 'DQN-only') else None
        lg = []
        if ag is not None:
            for ei, s in enumerate(TRAIN):
                eps = max(0.05, 1.0 - ei / (0.7 * len(TRAIN)))
                fr, U = D[s]
                r = simulate(fr, U, method, scen, rng, agent=ag, train=True, eps=eps, cfg=cfg)
                lg.append((r['ep_reward'], r['SLAV'], r['E'], r['N']))
        out = []
        for s in TEST:
            fr, U = D[s]
            out.append(slim(simulate(fr, U, method, scen, np.random.default_rng(5000 + 100 * sd + s), agent=ag, train=False, eps=0.0, cfg=cfg)))
        allseeds.append(out); logs.append(lg)
        print(name, scen, 'seed', sd, 'done', round(time.time() - t00), flush=True)
    RES[(name, scen)] = allseeds; LOGS[(name, scen)] = logs; save()

for scen in ['S1', 'S2', 'S3']:
    for m in ['NPA', 'THR-MMT', 'LR-MMT']:
        heur(m, scen)
for scen in ['S1', 'S2']:
    learn('CS-only', 'CS-only', scen, {}, 5)
    learn('DQN-only', 'DQN-only', scen, {}, 5)
    learn('CSRL-CSC', 'CSRL-CSC', scen, {}, 5)
learn('CSRL-CSC no-carbon', 'CSRL-CSC', 'S2', {'carbon': False}, 3)
learn('CSRL-CSC no-mask', 'CSRL-CSC', 'S2', {'mask': False}, 3)
learn('CSRL-CSC', 'CSRL-CSC', 'S3', {}, 3)
learn('CSRL-CSC no-carbon', 'CSRL-CSC', 'S3', {'carbon': False}, 3)
learn('CS-only', 'CS-only', 'S3', {}, 3)
learn('CSRL-CSC w2=0.10', 'CSRL-CSC', 'S2', {'w': (0.50, 0.10, 0.30, 0.10)}, 3)
learn('CSRL-CSC w2=0.40', 'CSRL-CSC', 'S2', {'w': (0.20, 0.40, 0.30, 0.10)}, 3)
print('ALL DONE', round(time.time() - t00), flush=True)
