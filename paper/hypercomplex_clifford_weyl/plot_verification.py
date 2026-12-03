"""Plot exact ranks from the verification ledger (requires Matplotlib)."""
from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
data = json.loads((root / 'data' / 'exact_verification.json').read_text())
rows = [r for r in data['closure'] if len(set(r['spins'])) == 1]
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.labelsize': 10,
                     'axes.titlesize': 11, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, (a, b) = plt.subplots(1, 2, figsize=(8.1, 3.35), layout='constrained')
xs = [r['spins'][0] for r in rows]
a.semilogy(xs, [r['naive_dual_dim']['0'] for r in rows], 'o-', color='#ad5234', label='Naive dual kernel')
a.semilogy(xs, [r['full_real_carrier_dim'] for r in rows], 's--', color='#777777', mfc='white', label='Full carrier $N$')
a.semilogy(xs, [r['normalized_dual_dim']['0'] for r in rows], 'd-', color='#27578b', label='Normalized dual kernel')
a.set(title='(a) Nilpotent scalar defect', xlabel='equal spin $l$', ylabel='real dimension (log scale)', xticks=xs)
a.legend(frameon=False, fontsize=8, loc='upper left')
colors = ['#446a9e', '#2c827d', '#9d5f85', '#d08a39', '#ad5234']
for row, c in zip(rows, colors, strict=False):
    l = row['spins'][0]
    orders = row['geometry_jet_orders']
    order = [v['order'] for v in orders]
    lead = [v['leading_dim'] for v in orders]
    b.plot(order, lead, 'o-', color=c, label=f'$l={l}$')
    b.plot([order[-1], 6], [lead[-1], lead[-1]], ':', color=c)
b.set(title='(b) Genuine geometric jet lifting', xlabel='jet length $r$', ylabel='leading null dimension $a_r$', xticks=range(1, 7))
b.legend(frameon=False, fontsize=8, ncol=1, loc='upper right')
for ax in (a, b):
    ax.grid(alpha=.20)
(root / 'figures').mkdir(exist_ok=True)
fig.savefig(root / 'figures' / 'hypercomplex_closure.pdf', bbox_inches='tight')
fig.savefig(root / 'figures' / 'hypercomplex_closure.png', dpi=220, bbox_inches='tight')
plt.close(fig)
