import matplotlib; matplotlib.use('Agg')
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent   # repository root
(ROOT / 'figures').mkdir(exist_ok=True)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family': 'serif', 'font.size': 8})

def box(ax, x, y, w, h, text, fc='#f2f2f2', ec='#333', lw=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.05', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center')

def arrow(ax, x1, y1, x2, y2, text='', c='#333', dy=0.08):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9, color=c, lw=1))
    if text: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha='center', fontsize=7, color=c)

# Figure 1: framework
f, ax = plt.subplots(figsize=(7.2, 3.0)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis('off')
box(ax, 0.1, 2.9, 1.6, 0.9, 'Host and VM\nmonitor')
box(ax, 2.1, 2.9, 1.7, 0.9, 'LR overload /\nunderload detection')
box(ax, 4.2, 2.9, 1.5, 0.9, 'MMT VM\nselection (Vm)')
box(ax, 6.1, 2.9, 1.7, 0.9, 'Cuckoo Search:\nK candidate plans', fc='#fde9d9')
box(ax, 8.2, 2.9, 1.6, 0.9, 'Double DQN\nchooses plan', fc='#dbe9f6')
box(ax, 8.2, 0.9, 1.6, 0.9, 'Apply migrations\nswitch off hosts')
box(ax, 4.6, 0.9, 2.6, 0.9, 'Simulator: energy, carbon,\nSLATAH, PDM  ->  reward')
box(ax, 0.1, 0.9, 3.4, 0.9, 'Carbon intensity ci(t)\n(per zone)', fc='#e6f4e6')
for a, b in [(1.7, 2.1), (3.8, 4.2), (5.7, 6.1), (7.8, 8.2)]: arrow(ax, a, 3.35, b, 3.35)
arrow(ax, 9.0, 2.9, 9.0, 1.8); arrow(ax, 8.2, 1.35, 7.2, 1.35)
arrow(ax, 5.9, 1.8, 8.6, 2.9, 'reward', c='#1f5fa8', dy=0.05)
arrow(ax, 1.8, 1.8, 6.6, 2.9, 'fitness term', c='#2e8b2e', dy=0.05)
arrow(ax, 2.9, 1.8, 8.4, 2.95, 'state, reward', c='#2e8b2e', dy=-0.25)
plt.tight_layout(); plt.savefig(ROOT / 'figures' / 'fig1.png', dpi=200); plt.close()

# Figure 2: nest and Levy move
f, ax = plt.subplots(figsize=(7.2, 2.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.4); ax.axis('off')
ax.text(0.1, 3.1, 'Sorted host lists per VM (position 1 = lowest power increase, last = stay)', fontsize=8)
rows = [('VM 1', ['h5', 'h2', 'h9', 'h1', 'stay']), ('VM 2', ['h2', 'h7', 'h5', 'stay']), ('VM 3', ['h9', 'h5', 'h2', 'h7', 'stay'])]
for r, (nm, lst) in enumerate(rows):
    y = 2.3 - r * 0.7
    ax.text(0.1, y + 0.2, nm, fontsize=8)
    for i, h in enumerate(lst): box(ax, 0.9 + i * 0.85, y, 0.75, 0.45, h, fc='#fff')
ax.text(5.9, 2.9, 'Nest x', fontsize=8, fontweight='bold')
for i, v in enumerate([2, 1, 3]): box(ax, 5.9 + i * 0.7, 2.3, 0.6, 0.5, str(v), fc='#fde9d9')
ax.text(5.9, 1.95, 'Levy step  (+1, 0, +2)', fontsize=8)
for i, v in enumerate([3, 1, 5]): box(ax, 5.9 + i * 0.7, 1.35, 0.6, 0.5, str(v), fc='#dbe9f6')
ax.text(5.9, 1.0, 'New nest x\' (clipped to list length, then repaired)', fontsize=8)
arrow(ax, 6.2, 2.25, 6.2, 1.9)
plt.tight_layout(); plt.savefig(ROOT / 'figures' / 'fig2.png', dpi=200); plt.close()

# Figure 3: agent loop
f, ax = plt.subplots(figsize=(7.2, 2.7)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis('off')
box(ax, 0.1, 1.4, 1.8, 0.9, 'State s\n(8 features)')
box(ax, 2.5, 1.4, 2.0, 0.9, 'Candidate list\na0 (no move), a1..aK', fc='#fde9d9')
box(ax, 5.0, 1.4, 1.8, 0.9, 'Action mask\n(dest. util <= 0.95)', fc='#fff4cc')
box(ax, 7.2, 1.4, 2.6, 0.9, 'Q-network Q(s, a)\nepsilon-greedy choice', fc='#dbe9f6')
box(ax, 4.0, 0.1, 3.4, 0.7, 'Reward R, replay buffer,\nDouble DQN update', fc='#f2f2f2')
for a, b in [(1.9, 2.5), (4.5, 5.0), (6.8, 7.2)]: arrow(ax, a, 1.85, b, 1.85)
arrow(ax, 8.5, 1.4, 7.4, 0.8); arrow(ax, 4.0, 0.45, 1.0, 1.4)
plt.tight_layout(); plt.savefig(ROOT / 'figures' / 'fig3.png', dpi=200); plt.close()
print('ok')
