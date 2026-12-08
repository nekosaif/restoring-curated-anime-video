"""Build the result tables and the chart of the README from the raw scoring logs in results/.

    python scripts/make_results.py        # writes results/summary.csv, results/tables.md, assets/metric_change.png

Each log is the printed table of evaluate.py. A row is a run folder (runs/<model>/<split>) with its columns.
Later logs add columns to earlier ones (the residual columns were added after the first round).
"""
import csv, glob, pathlib, re
ROOT = pathlib.Path(__file__).resolve().parent.parent
NAMES = {  # run name -> name used in the paper
    'fbcnn': 'FBCNN', 'realesr_animevideov3': 'Base', 'realesrgan_anime6b': 'Anime6B',
    'apisr_rrdb2x': 'APISR RRDB 2x', 'apisr_rrdb4x': 'APISR RRDB 4x',
    'realesr_animevideov3_ft': 'Fine-tuned', 'realesr_animevideov3_tft': 'Temporal loss',
    'realesr_animevideov3_hft': 'Hard degradation', 'apisr_rrdb2x_ft': 'APISR 2x fine-tuned',
    'realesr_animevideov3_mf': 'Three-frame input', 'realesr_animevideov3_tft03': 'Low temporal weight',
    'realesr_animevideov3_mft': 'Mild degradation', 'realesr_animevideov3_hft_p05': 'Hard, perc. 0.5',
    'realesr_animevideov3_hft_p10': 'Hard, perc. 1.0', 'realesr_animevideov3_vhft': 'Very hard degradation',
    'realesr_animevideov3_hft_p05_300': 'Hard 0.5, 241 clips', 'realesr_animevideov3_hft_p05_300_t1': 'Temporal second stage',
}
PRE, FT, POST = list(NAMES)[:5], list(NAMES)[5:12], list(NAMES)[12:]
SPLITS = {'subset50': 'held-out', 'train': 'full'}
COLS = ['niqe', 'maniqa', 'clipiqa', 'hyperiqa', 'flicker', 'flicker_norm', 'resid', 'psnr_in']

def parse():
    rows = {}
    files = sorted(glob.glob(str(ROOT / 'results/*eval*.txt'))) + sorted(glob.glob(str(ROOT / 'results/round1_flicker_cols*.txt')))
    for f in files:
        split_hint = 'full' if 'round2' in f else 'held-out'
        if '1fps' in f:
            continue                      # the 1 FPS rescoring is a separate protocol
        head = None
        for line in open(f, encoding='utf-8'):
            t = line.split()
            if len(t) > 3 and t[0] == 'format':
                head = [re.sub(r'[^a-z_]', '', c) for c in t[1:]]
            elif head and t and (t[0] == 'input' or t[0].startswith('runs/')) and len(t) >= len(head) + 2:
                if t[0] == 'input':
                    key = ('input', split_hint)
                else:
                    p = t[0].split('/')
                    key = (p[1], SPLITS.get(p[2], p[2]))
                for c, v in zip(head, t[2:]):
                    if v not in ('-', '--', 'nan'):
                        rows.setdefault(key, {})[c] = float(v)
    return rows

def fmt(r, c):
    if c not in r:
        return '–'
    return f'{r[c]:.3f}' if c in COLS[:4] else f'{r[c]:.2f}' if c != 'psnr_in' else f'{r[c]:.1f}'

def table(rows, models, split, title):
    out = [f'**{title}**', '', '| Model | NIQE ↓ | MANIQA ↑ | CLIP-IQA ↑ | HyperIQA ↑ | Flicker ↓ | Norm | Resid | PSNR-in |', '|---|---|---|---|---|---|---|---|---|']
    for m in ['input'] + models:
        r = rows.get((m, split))
        if r:
            out.append(f"| {NAMES.get(m, 'Input')} | " + ' | '.join(fmt(r, c) for c in COLS) + ' |')
    return '\n'.join(out) + '\n'

def chart(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    marks = dict(zip(PRE + FT[:5] + POST, 'hvDos^XP*<osD^v'))
    cols = ['#999999', '#000000', '#009E73', '#0072B2', '#56B4E9', '#D55E00', '#E69F00', '#CC79A7', '#F0E442', '#7A3E00',
            '#CC79A7', '#E69F00', '#009E73', '#0072B2', '#D55E00']
    models = [m for m in PRE + FT[:5] + POST if 'resid' in rows.get((m, 'held-out'), {})]
    inp = rows[('input', 'held-out')]
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.8))
    handles = []
    for ax, (c, lab, sg) in zip(axs, [('niqe', 'Δ NIQE (flipped)', -1), ('maniqa', 'Δ MANIQA', 1), ('clipiqa', 'Δ CLIP-IQA', 1), ('hyperiqa', 'Δ HyperIQA', 1)]):
        ax.axhline(0, color='#2A2E33', ls='--', lw=0.8)
        for m in models:
            r, col, hollow = rows[(m, 'held-out')], cols[(PRE + FT[:5] + POST).index(m)], m in POST
            kw = dict(marker=marks[m], ls='', ms=8, mfc='white' if hollow else col, mec=col if hollow else '#2A2E33', mew=1.6 if hollow else 0.6)
            ax.plot(r['resid'], sg * (r[c] - inp[c]), **kw)
            if ax is axs[0]:
                handles.append(Line2D([], [], label=NAMES[m], **kw))
        ax.set_xlabel('Residual magnitude'); ax.set_ylabel(lab); ax.grid(color='#E4E6E8', lw=0.6)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.97, bottom=0.36, wspace=0.38)
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=9)
    fig.savefig(ROOT / 'assets/metric_change.png', dpi=140, facecolor='white')

def main():
    rows = parse()
    with open(ROOT / 'results/summary.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['run', 'name', 'split'] + COLS)
        for (m, s), r in sorted(rows.items()):
            w.writerow([m, NAMES.get(m, 'Input'), s] + [r.get(c, '') for c in COLS])
    md = [table(rows, PRE, 'held-out', 'Pretrained candidates, held-out subset (50 clips)'),
          table(rows, FT, 'held-out', 'Fine-tuned variants, held-out subset'),
          table(rows, POST, 'held-out', 'Later variants (after the workshop submission), held-out subset'),
          table(rows, ['realesr_animevideov3', 'apisr_rrdb2x'] + FT[:5], 'full', 'Full training set (350 clips), in-distribution for the fine-tuned rows')]
    (ROOT / 'results/tables.md').write_text('\n'.join(md))
    chart(rows)
    print(len(rows), 'rows')

if __name__ == '__main__':
    main()
