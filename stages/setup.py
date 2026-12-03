"""Shared imports, settings validation, projection helpers and per-run views."""

# Requirements: pip install torch transformers scikit-learn scipy numpy pandas matplotlib plotly ripser networkx
import inspect
import itertools
import time

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.colors as pcolors
import plotly.graph_objects as go
import ripser
import torch
import torch.nn as nn
from IPython.display import display
from plotly.subplots import make_subplots
from scipy import stats
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.manifold import MDS, TSNE
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import AutoTokenizer, BertModel, get_linear_schedule_with_warmup, BertTokenizer

# ── Fixed dataset properties ─────────────────────────────────────────────────
# Do not change these: the train/val/test split has to match the one used to train the checkpoints.
DATASET_INFO = {
    'imdb':    dict(display_name='IMDB Movie Reviews', max_samples=None,
                    class_names=['Negative', 'Positive']),
    'ag_news': dict(display_name='AG News', max_samples=20000,   # cap on ~127k rows for local training
                    class_names=['World', 'Sports', 'Business', 'Sci/Tech']),
}
SPLIT_SEED = 42    # seed of the dataset sub-sampling and train/val/test split
MAX_LENGTH = 256   # max tokens per text

# ── Parameter checks ────────────────────────────────────────────────────────
def _check(name, value, allowed):
    if value not in allowed:
        raise ValueError(f"{name} = {value!r} is not valid; choose one of {list(allowed)}")

_check('DATASET', DATASET, DATASET_INFO)
_check('MODEL', MODEL, MODEL_DIRS)
_check('POOLING', POOLING, ['cls', 'mean'])
_check('PROJECTION_METHOD', PROJECTION_METHOD, ['pca', 'mds'])
_check('FILTRATION_MODE', FILTRATION_MODE, ['vr', 'knn'])
_check('VIZ_COMPONENTS', VIZ_COMPONENTS, [2, 3])
for _m in VIZ_METHODS:
    _check('VIZ_METHODS entry', _m, ['pca', 'mds', 'tsne'])
if N_RUNS < 1 or N_SAMPLES < 10:
    raise ValueError('N_RUNS must be ≥ 1 and N_SAMPLES ≥ 10')

# ── Derived settings ────────────────────────────────────────────────────────
CLASS_NAMES     = DATASET_INFO[DATASET]['class_names']
NUM_LABELS      = len(CLASS_NAMES)
MODEL_PATH      = MODEL_DIRS[MODEL]
CHECKPOINT_PATH = CHECKPOINTS[(MODEL, DATASET)]
_check('PH_CLASS_SUBSET', PH_CLASS_SUBSET, ['all'] + CLASS_NAMES)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Plot styling ────────────────────────────────────────────────────────────
CLASS_COLORS  = ['#1f77b4', '#ffa500', '#d62728', '#2ca02c'][:NUM_LABELS]
CLASS_SYMBOLS = ['x', 'diamond', 'circle', 'square'][:NUM_LABELS]   # colour-blind friendly
SERIES_COLORS = pcolors.qualitative.Plotly                           # hex colours for multi-run plots
HOM_COLORS    = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']

print(f"Dataset: {DATASET_INFO[DATASET]['display_name']} | classes: {CLASS_NAMES}")
print(f"Model:   {MODEL_PATH} | checkpoint: {CHECKPOINT_PATH} | device: {device}")
print(f"Runs:    {N_RUNS} × {N_SAMPLES} test samples (seeds {SEED}…{SEED + N_RUNS - 1}) | "
      f"projection: {PROJECTION_METHOD.upper()}")


# ── Shared helpers: dimensionality reduction ────────────────────────────────

def make_mds(n_components, seed, n_init=4, max_iter=300):
    """Metric MDS with the classic random SMACOF initialisation, across scikit-learn versions."""
    kwargs = dict(n_components=n_components, random_state=seed, n_init=n_init,
                  max_iter=max_iter, n_jobs=-1)
    if 'init' in inspect.signature(MDS).parameters:   # scikit-learn ≥ 1.8
        kwargs['init'] = 'random'
    return MDS(**kwargs)


def project(X, method, n_components, seed=42):
    """Reduce X (n_samples, n_features) to n_components with 'pca', 'mds' or 'tsne'."""
    if method == 'pca':
        return PCA(n_components=n_components, random_state=seed).fit_transform(X)
    if method == 'mds':
        return make_mds(n_components, seed).fit_transform(X)
    if method == 'tsne':
        perplexity = min(30, max(5, (len(X) - 1) // 3))
        return TSNE(n_components=n_components, random_state=seed,
                    perplexity=perplexity, init='pca').fit_transform(X)
    raise ValueError(method)


# ── Shared helpers: statistics over runs ────────────────────────────────────
# All multi-run results use the layout  data[series][panel] = array of shape (n_runs, n_layers).

def describe_runs(V):
    """Per-layer statistics across runs for an array V of shape (n_runs, n_layers)."""
    V = np.asarray(V, dtype=float)
    n = V.shape[0]
    mean = V.mean(axis=0)
    std  = V.std(axis=0, ddof=1) if n > 1 else np.zeros_like(mean)
    sem  = std / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * sem if n > 1 else np.full_like(mean, np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        cv = np.where(mean != 0, std / np.abs(mean), np.nan)
    return dict(mean=mean, std=std, sem=sem, ci95_low=mean - half, ci95_high=mean + half,
                median=np.median(V, axis=0), min=V.min(axis=0), max=V.max(axis=0), cv=cv)


def _rgba(hex_color, alpha):
    r, g, b = pcolors.hex_to_rgb(hex_color)
    return f'rgba({r},{g},{b},{alpha})'


def plot_multirun(data, layers, title, y_titles=None):
    """Mean across runs (line) ± 1 std (band), with the individual runs as faint lines."""
    series = list(data)
    panels = list(data[series[0]])
    x = list(layers)
    fig = make_subplots(rows=1, cols=len(panels), subplot_titles=panels, horizontal_spacing=0.06)

    for si, name in enumerate(series):
        color = SERIES_COLORS[si % len(SERIES_COLORS)]
        for pi, panel in enumerate(panels, start=1):
            V = np.asarray(data[name][panel], dtype=float)
            s = describe_runs(V)
            if V.shape[0] > 1:
                if SHOW_INDIVIDUAL_RUNS:
                    for run_values in V:
                        fig.add_trace(go.Scatter(
                            x=x, y=run_values, mode='lines', line=dict(color=color, width=0.8),
                            opacity=0.3, hoverinfo='skip', showlegend=False, legendgroup=name),
                            row=1, col=pi)
                fig.add_trace(go.Scatter(
                    x=x + x[::-1], y=np.r_[s['mean'] + s['std'], (s['mean'] - s['std'])[::-1]],
                    mode='lines', fill='toself', fillcolor=_rgba(color, 0.2), line=dict(width=0),
                    hoverinfo='skip', showlegend=False, legendgroup=name),
                    row=1, col=pi)
            fig.add_trace(go.Scatter(
                x=x, y=s['mean'], mode='lines+markers', name=name, legendgroup=name,
                showlegend=(pi == 1), line=dict(color=color, width=2.5), marker=dict(size=7),
                customdata=np.c_[s['std'], s['min'], s['max']],
                hovertemplate=('Layer %{x}<br>mean %{y:.4g} ± %{customdata[0]:.3g}'
                               '<br>min %{customdata[1]:.4g} · max %{customdata[2]:.4g}'
                               f'<extra>{name}</extra>')),
                row=1, col=pi)
            if y_titles:
                fig.update_yaxes(title_text=y_titles[pi - 1], row=1, col=pi)

    n_runs = np.asarray(data[series[0]][panels[0]]).shape[0]
    band = ' — line: mean, band: ±1 std' + (', faint: individual runs' if SHOW_INDIVIDUAL_RUNS else '')
    fig.update_xaxes(title_text='Layer', tickmode='array', tickvals=x)
    fig.update_layout(
        title=dict(text=f'{title}<br><sup>{n_runs} run(s){band if n_runs > 1 else ""}</sup>',
                   x=0.5, xanchor='center'),
        height=450, width=max(700, 330 * len(panels) + 200), margin=dict(t=110),
        plot_bgcolor='#f7f7f7', legend=dict(x=1.01, y=1, xanchor='left'))
    fig.show()
    return fig


def boxplot_multirun(data, layers, title):
    """Per-layer distribution across runs (box = IQR, dashed line = mean, diamond = ±1 std)."""
    series = list(data)
    panels = list(data[series[0]])
    n_cols = min(2, len(panels))
    n_rows = -(-len(panels) // n_cols)
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=panels,
                        horizontal_spacing=0.08, vertical_spacing=0.25 / n_rows)
    for si, name in enumerate(series):
        color = SERIES_COLORS[si % len(SERIES_COLORS)]
        for pi, panel in enumerate(panels):
            V = np.asarray(data[name][panel], dtype=float)
            fig.add_trace(go.Box(
                x=np.tile(list(layers), V.shape[0]), y=V.ravel(), name=name, legendgroup=name,
                offsetgroup=name, showlegend=(pi == 0), marker_color=color, boxmean='sd',
                boxpoints='all', jitter=0.3, pointpos=0, marker_size=3),
                row=pi // n_cols + 1, col=pi % n_cols + 1)
    fig.update_xaxes(title_text='Layer', tickmode='array', tickvals=list(layers))
    fig.update_layout(title=dict(text=f'{title} — distribution across runs', x=0.5, xanchor='center'),
                      boxmode='group', height=420 * n_rows + 80, width=750 * n_cols + 150,
                      plot_bgcolor='#f7f7f7', legend=dict(x=1.01, y=1, xanchor='left'))
    fig.show()
    return fig


def summary_table(data, layers):
    """Long table: one row per (series, metric, layer) with all statistics across runs."""
    rows = []
    for name, panels in data.items():
        for panel, V in panels.items():
            s = describe_runs(V)
            for j, layer in enumerate(layers):
                rows.append({'series': name, 'metric': panel, 'layer': layer,
                             'n_runs': np.asarray(V).shape[0], **{k: v[j] for k, v in s.items()}})
    return pd.DataFrame(rows).set_index(['series', 'metric', 'layer'])


def trend_table(data, layers):
    """Spearman correlation between layer index and metric, computed per run, summarised over runs."""
    rows = []
    for name, panels in data.items():
        for panel, V in panels.items():
            rhos = []
            for run_values in np.asarray(V, dtype=float):
                if len(layers) >= 3 and np.ptp(run_values) > 0:
                    rhos.append(stats.spearmanr(layers, run_values).statistic)
            rhos = np.array(rhos)
            rows.append({'series': name, 'metric': panel,
                         'mean ρ': rhos.mean() if len(rhos) else np.nan,
                         'std ρ': rhos.std(ddof=1) if len(rhos) > 1 else np.nan,
                         '% runs ρ > 0': 100 * (rhos > 0).mean() if len(rhos) else np.nan,
                         'valid runs': len(rhos)})
    return pd.DataFrame(rows).set_index(['series', 'metric'])


def report_multirun(data, layers, title, y_titles=None):
    """Plot + optional box plots + compact 'mean ± std' table + trend table. Returns the full table."""
    plot_multirun(data, layers, title, y_titles)
    n_runs = np.asarray(next(iter(next(iter(data.values())).values()))).shape[0]
    if SHOW_BOXPLOTS and n_runs >= 3:
        boxplot_multirun(data, layers, title)
    table = summary_table(data, layers)
    compact = (table['mean'].map('{:.4g}'.format) + ' ± ' + table['std'].map('{:.3g}'.format))
    print('Mean ± std across runs:')
    display(compact.unstack(['series', 'metric']))
    if n_runs > 1:
        print('Trend with depth (Spearman ρ between layer index and metric, per run):')
        display(trend_table(data, layers).round(3))
    return table


def run_activations(r, layer):
    return pool_acts[layer][runs[r]['pos']]


def class_mask(r, c=None):
    """Boolean mask over run r: class c (None = every class), correct-only if CORRECT_ONLY."""
    mask = runs[r]['correct'].copy() if CORRECT_ONLY else np.ones(len(runs[r]['labels']), bool)
    if c is not None:
        mask &= runs[r]['labels'] == c
    return mask


_PROJ_CACHE = {}

def get_projection(r, layer, method, n_components):
    """Projection of the activations of run r at `layer`, fitted on all samples of the run (cached).
    n_components=None returns the raw activations."""
    if n_components is None:
        return run_activations(r, layer)
    key = (r, layer, method, n_components)
    if key not in _PROJ_CACHE:
        _PROJ_CACHE[key] = project(run_activations(r, layer), method, n_components, seed=runs[r]['seed'])
    return _PROJ_CACHE[key]
