"""Describe within-seed dispersion and repeatability from the downloaded sweep."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd


def describe(root):
    data = pd.read_csv(root / 'lid.csv')
    keys = ['neighborhood', 'layer']
    if data.duplicated(keys + ['seed', 'example']).any():
        raise ValueError('Duplicate review within a seed and layer')
    out = root / 'variation'
    out.mkdir(exist_ok=True)
    g = data.groupby(keys + ['seed']).lid
    stats = g.agg(['size', 'count', 'mean', 'std', 'median'])
    for p in [5, 25, 75, 95]:
        stats[f'p{p}'] = g.quantile(p / 100)
    stats['iqr'] = stats.p75 - stats.p25
    stats['cv'] = stats['std'] / stats['mean']
    stats.to_csv(out / 'within-seed.csv')
    repeats = data.groupby(keys + ['example']).lid.agg(['count', 'mean', 'std'])
    repeats = repeats[repeats['count'] >= 2].copy()
    repeats['cv'] = repeats['std'] / repeats['mean']
    repeats.to_csv(out / 'repeated-reviews.csv')
    summary = stats.groupby(level=keys)[['mean', 'std', 'iqr', 'cv']].median()
    summary['sd_seed_means'] = stats['mean'].groupby(level=keys).std()
    summary['repeated_reviews'] = repeats.groupby(level=keys).size()
    summary['median_repeat_sd'] = repeats['std'].groupby(level=keys).median()
    summary['median_repeat_cv'] = repeats.cv.groupby(level=keys).median()
    summary.to_csv(out / 'by-layer.csv')
    sizes = sorted(data.neighborhood.unique())
    colors = ['#3056a3', '#147d78', '#b44d36']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained', sharey=True)
    for i, size in enumerate(sizes):
        color = colors[i % len(colors)]
        table = stats.loc[size].cv.unstack() * 100
        axes[0].plot(table.index, table, color=color, alpha=.12, lw=.9)
        axes[0].plot(table.index, table.median(axis=1), color=color, lw=2.3, label=f'L = {size}')
        s = summary.loc[size].median_repeat_cv
        axes[1].plot(s.index, 100*s, color=color, lw=2.3)
    axes[0].legend(frameon=False, ncol=len(sizes), fontsize=9)
    axes[0].set_ylabel('Coefficient of variation (%)')
    axes[0].set_title('Across reviews within each seed\nThin lines show seeds, thick lines their median')
    axes[1].set_title('Same review across seeds\nMedian over reviews observed at least twice')
    for ax in axes:
        ax.set(xticks=sorted(data.layer.unique()), xlabel='Encoder layer', ylim=(0,None))
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.18)
    fig.savefig(out / 'variation.png', dpi=180)
    plt.close(fig)
    with PdfPages(out / 'distributions.pdf') as pdf:
        for seed in sorted(data.seed.unique()):
            fig, axes = plt.subplots(1,len(sizes),squeeze=False,sharey=True,
                                     figsize=(4*len(sizes),4),layout='constrained')
            for i,size in enumerate(sizes):
                ax = axes[0,i]
                t = stats.xs((size,seed),level=('neighborhood','seed'))
                color = colors[i % len(colors)]
                for lo,hi,a in [('p5','p95',.15),('p25','p75',.35)]:
                    ax.fill_between(t.index,t[lo].to_numpy(),t[hi].to_numpy(),color=color,alpha=a,lw=0)
                ax.plot(t.index,t['median'],color=color,marker='o',ms=3)
                ax.set(title=f'L = {size}',xlabel='Encoder layer',xticks=t.index)
                ax.spines[['top','right']].set_visible(False)
            axes[0,0].set_ylabel('Local intrinsic dimension')
            fig.suptitle(f'Seed {seed}    ·    Median across reviews    ·    Dark band 25–75%    ·    Light band 5–95%')
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=Path('results/imdb/lid-sweep'))
    describe(parser.parse_args().root)
