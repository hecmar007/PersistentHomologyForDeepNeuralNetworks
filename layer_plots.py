"""Layerwise means and sample standard deviations, with one observation per seed."""
from ast import literal_eval
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def mean_curve(ax, frame, column, title, color):
    stats = frame.groupby('layer', sort=True)[column].agg(['mean', 'std'])
    layers = stats.index.to_numpy()
    mean = stats['mean'].to_numpy(dtype=float)
    sd = stats['std'].to_numpy(dtype=float)
    ax.fill_between(layers, mean - sd, mean + sd, color=color, alpha=.2, linewidth=0)
    ax.plot(layers, mean, color=color, linewidth=2, marker='o', markersize=4)
    ax.set_xticks(layers)
    ax.set_title(title, fontsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)


def plot_ph(root, ph, projection='PCA'):
    groups = ph.groupby('dimension')
    order = sorted(groups.groups, key=lambda d: float('inf') if str(d) == 'full' else int(d))
    with PdfPages(root / 'ph-by-layer.pdf') as pdf:
        for dim in order:
            frame = groups.get_group(dim)
            # Sum paired measurements before estimating variation across seeds.
            data = frame.pivot(index=['seed', 'layer'], columns='degree', values='total')
            degrees = [0, 1, 2]
            data = data.reindex(columns=degrees)
            if data.isna().any().any():
                raise ValueError(f'Expected H0, H1 and H2 for each seed and layer at dimension {dim}')
            data['sum'] = data.sum(axis=1)
            data = data.reset_index()
            title = 'Full representation' if str(dim) == 'full' else f'{projection} · {dim} dimensions'
            fig, axes = plt.subplots(2, 2, figsize=(10, 6.3), layout='constrained')
            fig.suptitle(title, fontsize=15)
            panels = [(0, '$H_0$', '#3056a3'), (1, '$H_1$', '#147d78'),
                      (2, '$H_2$', '#b44d36'), ('sum', 'Sum over degrees 0–2', '#75439a')]
            for ax, (column, label, color) in zip(axes.flat, panels):
                mean_curve(ax, data, column, label, color)
            fig.supylabel('Total persistence')
            n = data.seed.nunique()
            note = f'Mean ± 1 SD across {n} seeds' if n > 1 else 'Single seed'
            fig.supxlabel(f'Encoder layer\n{note}', fontsize=11)
            pdf.savefig(fig)
            fig.savefig(root / f'ph-by-layer-{dim}.pdf')
            plt.close(fig)


def plot_layers(root: Path, ph, links, means, neighborhood, names=None, projection='PCA'):
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    mean_curve(ax, means, 'mean', f'Local TwoNN · L = {neighborhood} · mean ± 1 SD across seeds', '#147d78')
    ax.set(xlabel='Encoder layer', ylabel='Mean local dimension per seed')
    fig.savefig(root / 'lid-by-layer.pdf')
    plt.close(fig)

    plot_ph(root, ph, projection)

    metrics = [('sum_abs', 'Sum of absolute linking numbers'),
               ('max_abs', 'Maximum absolute linking number'),
               ('n_linked', 'Linked cycle pairs'),
               ('frac_linked', 'Fraction linked among available pairs'),
               ('n_pairs', 'Available cycle pairs')]
    with PdfPages(root / 'link-by-layer.pdf') as pdf:
        for pair, frame in links.groupby('pair'):
            title = ' vs '.join(names[i] for i in literal_eval(pair)) if names else pair
            fig, axes = plt.subplots(len(metrics), figsize=(9, 11.6), layout='constrained')
            fig.suptitle(f'3D linking · {title} · mean ± 1 SD across {frame.seed.nunique()} seeds')
            for ax, (column, label) in zip(axes, metrics):
                data = frame
                if column == 'frac_linked':
                    data = frame.assign(frac_linked=frame.frac_linked.where(frame.n_pairs > 0))
                mean_curve(ax, data, column, label, '#b44d36')
            fig.supxlabel('Encoder layer')
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == '__main__':
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description='Replot total persistence from the combined ph.csv.')
    parser.add_argument('root', type=Path)
    parser.add_argument('--projection', default='PCA')
    args = parser.parse_args()
    plot_ph(args.root, pd.read_csv(args.root / 'ph.csv'), args.projection)
