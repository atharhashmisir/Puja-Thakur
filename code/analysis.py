import pickle, numpy as np, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent   # repository root
(ROOT / 'figures').mkdir(exist_ok=True)
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.grid': True, 'grid.alpha': .3})
R = pickle.load(open(ROOT / 'results' / 'results.pkl', 'rb')); res = R['res']; logs = R['logs']
KEYS = ['E', 'C', 'SLATAH', 'PDM', 'SLAV', 'N', 'ESV', 'act']

def per_sim(name, scen, key):
    runs = res[(name, scen)]                      # seeds x sims
    return np.mean([[r[key] for r in seed] for seed in runs], axis=0)   # per-sim, averaged over seeds

def seed_means(name, scen, key):
    runs = res[(name, scen)]
    return np.array([np.mean([r[key] for r in seed]) for seed in runs])

def ms(name, scen, key):
    v = per_sim(name, scen, key); return v.mean(), v.std()

def fmt(x, key):
    if key == 'SLAV': return f'{x*1e5:.2f}'
    if key == 'ESV': return f'{x*1e3:.2f}'
    if key in ('N', 'act'): return f'{x:.1f}'
    if key in ('SLATAH',): return f'{x:.2f}'
    if key == 'PDM': return f'{x:.3f}'
    return f'{x:.2f}'

def cell(name, scen, key):
    m, s = ms(name, scen, key); return f'{fmt(m,key)} ± {fmt(s,key)}'

def wil(a, b, key, scen):
    x = per_sim(a, scen, key); y = per_sim(b, scen, key)
    if np.allclose(x, y): return 1.0
    return wilcoxon(x, y).pvalue

out = {}
main = ['NPA', 'THR-MMT', 'LR-MMT', 'CS-only', 'DQN-only', 'CSRL-CSC']
have = lambda n, s: (n, s) in res
# --- Table 5
t5 = []
for m in main:
    row = [m]
    for scen, key in [('S1', 'E'), ('S1', 'C'), ('S2', 'E'), ('S2', 'C')]:
        row.append(cell(m, scen, key) if have(m, scen) else 'n/a')
    t5.append(row)
out['t5'] = t5
t6 = []
for m in main[1:]:
    t6.append([m] + [cell(m, 'S2', k) for k in ['SLATAH', 'PDM', 'SLAV', 'N', 'ESV', 'act']])
out['t6'] = t6
# relative changes of CSRL vs others
rel = {}
for scen in ['S1', 'S2']:
    for other in ['LR-MMT', 'THR-MMT', 'CS-only', 'DQN-only']:
        for key in ['E', 'C', 'SLAV', 'N', 'ESV']:
            a = per_sim('CSRL-CSC', scen, key).mean(); b = per_sim(other, scen, key).mean()
            rel[f'{scen}|{other}|{key}'] = (100 * (b - a) / b, wil('CSRL-CSC', other, key, scen))
out['rel'] = rel
# S3 + ablations
t7 = []
rows = [('LR-MMT', 'S3'), ('CS-only', 'S3'), ('CSRL-CSC no-carbon', 'S3'), ('CSRL-CSC', 'S3')]
for n, s in rows:
    if have(n, s): t7.append([n] + [cell(n, s, k) for k in ['E', 'C', 'SLAV', 'N', 'ESV']])
out['t7'] = t7
t8 = []
for n in ['CSRL-CSC', 'CSRL-CSC no-carbon', 'CSRL-CSC no-mask', 'DQN-only']:
    if have(n, 'S2'): t8.append([n] + [cell(n, 'S2', k) for k in ['E', 'C', 'SLATAH', 'SLAV', 'N', 'ESV']])
out['t8'] = t8
sweep = []
for n, w2 in [('CSRL-CSC no-carbon', 0.0), ('CSRL-CSC w2=0.10', 0.10), ('CSRL-CSC', 0.25), ('CSRL-CSC w2=0.40', 0.40)]:
    if have(n, 'S2'): sweep.append((w2, *[ms(n, 'S2', k)[0] for k in ['E', 'C', 'SLAV', 'N']]))
out['sweep'] = sweep
# paired tests for ablations
ab = {}
if have('CSRL-CSC no-carbon', 'S2'):
    for key in ['E', 'C', 'SLAV', 'N']:
        ab['noC|' + key] = (per_sim('CSRL-CSC', 'S2', key).mean(), per_sim('CSRL-CSC no-carbon', 'S2', key).mean(), wil('CSRL-CSC', 'CSRL-CSC no-carbon', key, 'S2'))
if have('CSRL-CSC no-mask', 'S2'):
    for key in ['E', 'C', 'SLAV', 'N', 'SLATAH']:
        ab['noM|' + key] = (per_sim('CSRL-CSC', 'S2', key).mean(), per_sim('CSRL-CSC no-mask', 'S2', key).mean(), wil('CSRL-CSC', 'CSRL-CSC no-mask', key, 'S2'))
for key in ['E', 'C', 'SLAV', 'N']:
    if have('CSRL-CSC', 'S3') and have('CSRL-CSC no-carbon', 'S3'):
        ab['S3|' + key] = (per_sim('CSRL-CSC', 'S3', key).mean(), per_sim('CSRL-CSC no-carbon', 'S3', key).mean(), wil('CSRL-CSC', 'CSRL-CSC no-carbon', key, 'S3'))
out['ab'] = ab
json.dump(out, open(ROOT / 'results' / 'tables.json', 'w'), indent=1, default=float)

# ---------------- figures
cols = {'NPA': '#999', 'THR-MMT': '#8da0cb', 'LR-MMT': '#66c2a5', 'CS-only': '#fc8d62', 'DQN-only': '#e78ac3', 'CSRL-CSC': '#222'}
def bars(ax, key, scen, scale=1, ylabel=''):
    ms_ = [m for m in main if have(m, scen)]
    mu = [per_sim(m, scen, key).mean() * scale for m in ms_]
    ci = [1.96 * per_sim(m, scen, key).std() / np.sqrt(len(TEST)) * scale for m in ms_]
    ax.bar(range(len(ms_)), mu, yerr=ci, color=[cols[m] for m in ms_], capsize=2)
    ax.set_xticks(range(len(ms_))); ax.set_xticklabels(ms_, rotation=30, ha='right'); ax.set_ylabel(ylabel)
TEST = R['test']
f, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
bars(ax[0], 'E', 'S1', 1, 'Energy (kWh per VM-day set)'); ax[0].set_title('Scenario 1')
bars(ax[1], 'E', 'S2', 1, 'Energy (kWh)'); ax[1].set_title('Scenario 2')
plt.tight_layout(); plt.savefig(ROOT / 'figures' / 'fig5.png', dpi=200); plt.close()
f, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
bars(ax[0], 'C', 'S1', 1, 'Carbon (kgCO2eq)'); ax[0].set_title('Scenario 1 (constant)')
bars(ax[1], 'C', 'S2', 1, 'Carbon (kgCO2eq)'); ax[1].set_title('Scenario 2 (time-varying)')
plt.tight_layout(); plt.savefig(ROOT / 'figures' / 'fig6.png', dpi=200); plt.close()
f, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
bars(ax[0], 'SLAV', 'S2', 1e5, 'SLAV (x 1e-5)'); ax[0].set_title('SLAV (Scenario 2)')
bars(ax[1], 'N', 'S2', 1, 'Migrations per simulation'); ax[1].set_title('VM migrations (Scenario 2)')
plt.tight_layout(); plt.savefig(ROOT / 'figures' / 'fig7.png', dpi=200); plt.close()
if sweep:
    f, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    w = [s[0] for s in sweep]
    for a, (i, lab) in zip(ax, [(1, 'Energy (kWh)'), (2, 'Carbon (kg)'), (3, 'SLAV (x 1e-5)')]):
        y = [s[i] * (1e5 if i == 3 else 1) for s in sweep]
        a.plot(w, y, 'o-', color='#222'); a.set_xlabel('carbon weight w2'); a.set_ylabel(lab)
    plt.tight_layout(); plt.savefig(ROOT / 'figures' / 'fig10.png', dpi=200); plt.close()
# training curves
f, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for name, c in [('DQN-only', cols['DQN-only']), ('CSRL-CSC', cols['CSRL-CSC'])]:
    if (name, 'S2') in logs:
        L = np.array(logs[(name, 'S2')])             # seeds x episodes x 4
        for i, (lab, a) in enumerate([('Episode reward', ax[0]), ('SLAV (x 1e-5)', ax[1])]):
            y = L[:, :, 0 if i == 0 else 1] * (1 if i == 0 else 1e5)
            a.plot(range(1, y.shape[1] + 1), y.mean(0), color=c, label=name)
            a.fill_between(range(1, y.shape[1] + 1), y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=c, alpha=.15)
            a.set_xlabel('Training episode'); a.set_ylabel(lab)
ax[0].legend(); plt.tight_layout(); plt.savefig(ROOT / 'figures' / 'fig9.png', dpi=200); plt.close()
# hourly profile figure: active hosts vs hour, S2
f, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
hrs = np.arange(288) / 12
ci = 400 - 150 * np.cos(2 * np.pi * (hrs - 2) / 24)
for m in ['LR-MMT', 'CS-only', 'CSRL-CSC']:
    if have(m, 'S2'):
        runs = res[(m, 'S2')]
        on = np.mean([[r['ser_on'] for r in seed] for seed in runs], axis=(0, 1))
        ax[0].plot(hrs, np.convolve(on, np.ones(12) / 12, 'same'), label=m, color=cols[m])
ax[0].set_xlabel('Hour of day'); ax[0].set_ylabel('Active hosts (1-h average)'); ax[0].legend(fontsize=7)
ax[1].plot(hrs, ci, color='#c44'); ax[1].set_xlabel('Hour of day'); ax[1].set_ylabel('Carbon intensity (gCO2eq/kWh)')
plt.tight_layout(); plt.savefig(ROOT / 'figures' / 'fig8.png', dpi=200); plt.close()
# fig4: scenarios
f, ax = plt.subplots(figsize=(4.2, 2.6))
ax.plot(hrs, np.full(288, 400), label='Scenario 1 (constant)')
ax.plot(hrs, ci, label='Scenario 2 (time-varying)')
ax.axhline(250, color='g', ls='--', lw=1, label='Scenario 3 zone A (250)')
ax.axhline(550, color='r', ls='--', lw=1, label='Scenario 3 zone B (550)')
ax.set_xlabel('Hour of day'); ax.set_ylabel('gCO2eq/kWh'); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(ROOT / 'figures' / 'fig4.png', dpi=200); plt.close()
print(json.dumps({k: out[k] for k in ['t5', 't6', 't7', 't8', 'sweep']}, indent=0, default=float)[:3000])
print({k: (round(v[0], 1), round(v[1], 4)) for k, v in rel.items() if k.startswith('S2|LR') or k.startswith('S2|CS')})
print(ab)
