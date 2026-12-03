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


def plot_layers(root: Path, ph, links, means, neighborhood, names=None, projection='PCA'):
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    mean_curve(ax, means, 'mean', f'Local TwoNN · L = {neighborhood} · mean ± 1 SD across seeds', '#147d78')
    ax.set(xlabel='Encoder layer', ylabel='Mean local dimension per seed')
    fig.savefig(root / 'lid-by-layer.pdf')
    plt.close(fig)

    with PdfPages(root / 'ph-by-layer.pdf') as pdf:
        for degree, frame in ph.groupby('degree'):
            dimensions = list(frame.groupby('dimension', sort=False))
            fig, axes = plt.subplots(len(dimensions), figsize=(9, 2.2 * len(dimensions) + .6),
                                     squeeze=False, layout='constrained')
            fig.suptitle(f'Total persistence in $H_{degree}$ · mean ± 1 SD across {frame.seed.nunique()} seeds')
            for ax, (dim, group) in zip(axes[:, 0], dimensions):
                title = 'Full representation' if str(dim) == 'full' else f'{projection} · {dim} dimensions'
                mean_curve(ax, group, 'total', title, '#3056a3')
            fig.supxlabel('Encoder layer')
            pdf.savefig(fig)
            plt.close(fig)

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
