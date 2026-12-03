"""R5 copy of R4/figures/make_r4_figures.py; only change: the Fig. 2 severity tick labels read LOW, MEDIUM, HIGH (MEDIUM on a second line).
R4 figures for ARS manuscript v4, plotted from the A6 analysis files (primary arm p, val, nine-class clips).
Usage: python -B make_r4_figures.py <analysis_imp dir> <out dir>
Fig. 2: accuracy per cell with 95% BCa intervals, main classifier (LC_s1) and the same recipe without ARS copies (LC0_s1).
Fig. 3: ECE15 against accuracy for every cell, raw (open) to after T* (filled), arrows; clean and geometric control marked.
Fig. 4: reliability diagrams after T* with bin counts, clean and the five HIGH cells, main classifier.
Okabe-Ito colours; no threshold line (no ECE threshold is used in the paper)."""
import csv, sys, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

A, OUT = sys.argv[1], sys.argv[2]
P = os.path.join(A, 'primary_arm_p')
R = {(x['model'], x['cell'], x['stage'], x['metric']): x for x in csv.DictReader(open(os.path.join(P, 'rows.csv')))}
OI = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7', '#000000']
CONDS = ['fog', 'rain', 'low_light', 'motion_blur', 'camera_shake']
NAMES = {'fog': 'Fog', 'rain': 'Rain', 'low_light': 'Low light', 'motion_blur': 'Motion blur', 'camera_shake': 'Camera shake'}
LEV = ['LOW', 'MEDIUM', 'HIGH']
CID = {}
for i, c in enumerate(CONDS):
    for j, l in enumerate(LEV):
        CID[(c, l)] = f'v{3*i+j+1:02d}'
GEO = {'LOW': 'g05', 'MEDIUM': 'g10', 'HIGH': 'g15'}
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})


def v(m, c, s, k, f='point'):
    return float(R[(m, c, s, k)][f])


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300)
    plt.close(fig)


# Fig. 2
fig, ax = plt.subplots(figsize=(7.0, 3.0))
models = [('LC_s1', 'HVT, trained with ARS copies', OI[4], 'o'), ('LC0_s1', 'HVT, trained without ARS copies', OI[5], 's')]
x0 = 0
ticks, labels = [], []
for c in CONDS:
    for j, l in enumerate(LEV):
        xx = x0 + j
        ticks.append(xx); labels.append(l if l != 'MEDIUM' else '\n' + l)  # R5 (decision 8a): LOW, MEDIUM, HIGH as in the text; MEDIUM on a second line so that the labels do not overlap
        for k, (m, lab, col, mk) in enumerate(models):
            p = 100 * v(m, CID[(c, l)], 'raw', 'accuracy')
            lo, hi = 100 * v(m, CID[(c, l)], 'raw', 'accuracy', 'lo'), 100 * v(m, CID[(c, l)], 'raw', 'accuracy', 'hi')
            ax.errorbar(xx + (k - 0.5) * 0.3, p, yerr=[[p - lo], [hi - p]], fmt=mk, color=col, ms=4, capsize=2, lw=1,
                        label=lab if (c == 'fog' and l == 'LOW') else None)
    ax.text(x0 + 1, 103, NAMES[c], ha='center', va='bottom', fontsize=9)
    x0 += 4
for k, (m, lab, col, mk) in enumerate(models):
    ax.axhline(100 * v(m, 'v00', 'raw', 'accuracy'), color=col, ls='--', lw=0.8)
ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(0, 110); ax.set_ylabel('Accuracy (%)')
ax.legend(loc='lower right', fontsize=8, frameon=False)
fig.tight_layout()
save(fig, 'fig2_accuracy_per_cell')

# Fig. 3
fig, ax = plt.subplots(figsize=(7.0, 4.0))
for i, c in enumerate(CONDS):
    for j, l in enumerate(LEV):
        cid = CID[(c, l)]
        a = 100 * v('LC_s1', cid, 'raw', 'accuracy')
        e0, e1 = v('LC_s1', cid, 'raw', 'ece'), v('LC_s1', cid, 'tstar', 'ece')
        ax.annotate('', xy=(a, e1), xytext=(a, e0), arrowprops=dict(arrowstyle='->', color=OI[i], lw=0.8))
        mk = ['o', 's', '^'][j]
        ax.plot(a, e0, mk, mfc='white', mec=OI[i], ms=5)
        ax.plot(a, e1, mk, color=OI[i], ms=5, label=NAMES[c] if l == 'LOW' else None)
for l in LEV:
    cid = GEO[l]
    a = 100 * v('LC_s1', cid, 'raw', 'accuracy')
    e0, e1 = v('LC_s1', cid, 'raw', 'ece'), v('LC_s1', cid, 'tstar', 'ece')
    ax.annotate('', xy=(a, e1), xytext=(a, e0), arrowprops=dict(arrowstyle='->', color=OI[6], lw=0.8))
    ax.plot(a, e0, ['o', 's', '^'][LEV.index(l)], mfc='white', mec=OI[6], ms=5)
    ax.plot(a, e1, ['o', 's', '^'][LEV.index(l)], color=OI[6], ms=5, label='Geometric control' if l == 'LOW' else None)
a = 100 * v('LC_s1', 'v00', 'raw', 'accuracy')
e0, e1 = v('LC_s1', 'v00', 'raw', 'ece'), v('LC_s1', 'v00', 'tstar', 'ece')
ax.annotate('', xy=(a, e1), xytext=(a, e0), arrowprops=dict(arrowstyle='->', color=OI[7], lw=0.8))
ax.plot(a, e0, '*', mfc='white', mec=OI[7], ms=9)
ax.plot(a, e1, '*', color=OI[7], ms=9, label='Clean')
ax.set_xlabel('Accuracy (%)'); ax.set_ylabel('ECE15')
ax.set_ylim(0, None)
ax.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1.0), title='Open: raw; filled: after T*\ncircle/square/triangle:\nLOW/MEDIUM/HIGH', title_fontsize=7)
fig.tight_layout()
save(fig, 'fig3_ece_vs_accuracy')

# Fig. 4
B = [x for x in csv.DictReader(open(os.path.join(P, 'reliability.csv'))) if x['model'] == 'LC_s1' and x['stage'] == 'tstar']
cells = [('v00', 'Clean' + chr(10))] + [(CID[(c, 'HIGH')], NAMES[c] + chr(10) + 'HIGH') for c in CONDS]
fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.9), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
for k, (cid, title) in enumerate(cells):
    rows = [x for x in B if x['cell'] == cid and int(x['count']) > 0]
    xs = [float(x['mean_conf']) for x in rows]; ys = [float(x['accuracy']) for x in rows]
    ax = axes[0, k]
    ax.plot([0, 1], [0, 1], color='0.6', lw=0.7)
    ax.plot(xs, ys, 'o', color=OI[4], ms=3.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title(title, fontsize=8)
    if k == 0:
        ax.set_ylabel('Accuracy')
    else:
        ax.set_yticklabels([])
    axb = axes[1, k]
    allrows = [x for x in B if x['cell'] == cid]
    axb.bar([(int(x['bin']) + 0.5) / 15 for x in allrows], [int(x['count']) for x in allrows], width=1 / 15, color=OI[1], edgecolor='white', lw=0.3)
    axb.set_ylim(0, 110)
    if k == 0:
        axb.set_ylabel('Clips')
    else:
        axb.set_yticklabels([])
    axb.set_xlabel('Confidence', fontsize=8)
fig.tight_layout(w_pad=0.3, h_pad=0.2)
save(fig, 'fig4_reliability')
print('written')
