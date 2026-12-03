"""Batch entry points for the shared notebook stages. Launch from the data directory."""
import argparse
import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.distance import pdist, squareform


def stage(name, state):
    path = Path(__file__).resolve().parent / 'stages' / f'{name}.py'
    exec(compile(path.read_text(), str(path), 'exec'), state)


def local_twonn(x, size):
    """Local Pareto MLE on each anchor's L nearest other examples."""
    if not 3 <= size < len(x):
        raise ValueError(f'Need 3 <= neighborhood size < {len(x)} retained points')
    distances = squareform(pdist(x))
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1, kind='stable')[:, :size]
    values = np.full(len(x), np.nan)
    for i, group in enumerate(neighbors):
        local = distances[np.ix_(group, group)]
        first, second = np.partition(local, 1, axis=1)[:, :2].T
        if np.all(first > 0):
            denominator = np.log(second / first).sum()
            if denominator > 0:
                values[i] = size / denominator
    return values


def settings_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(root, count, first, dims, size, extend):
    """Reserve a contiguous batch. Recover parameters from pre-grid-metadata pilots."""
    import csv

    manifest = root / 'config.json'
    settings = Path(__file__).resolve().parent / 'stages/settings.py'
    digest = settings_digest(settings)
    if extend:
        if manifest.exists():
            config = json.loads(manifest.read_text())
        else:
            old = json.loads((root / 'pool/config.json').read_text())
            saved = root / 'code/stages/settings.py'
            if saved.exists() and settings_digest(saved) != digest:
                raise ValueError('Restore the pilot settings before extending it.')
            seed = root / f"seed-{old['first']}"
            with (seed / 'ph.csv').open() as f:
                old_dims = list(dict.fromkeys(row['dimension'] for row in csv.DictReader(f)))
            with (seed / 'lid.csv').open() as f:
                old_size = int(next(csv.DictReader(f))['neighborhood'])
            config = dict(first=old['first'], runs=old['runs'], dims=old_dims,
                          neighbors=old_size, settings=digest)
        if config['settings'] != digest:
            raise ValueError('Settings changed. Restore the original settings or use a new directory.')
        for key, value in [('first', first), ('dims', dims), ('neighbors', size)]:
            if value is not None and config[key] != value:
                raise ValueError(f'Conflicting {key}. Omit the override to reuse the original value.')
        start = config['first'] + config['runs']
        for seed in range(config['first'], start):
            if not (root / f'seed-{seed}/lid.csv').exists():
                raise ValueError(f'Finish seed {seed} before extending.')
        if count <= config['runs']:
            raise ValueError('N_RUNS must exceed the previous total when extending.')
        batch = f'pool-{start}'
    else:
        start = 20 if first is None else first
        config = dict(first=start, dims=dims or ['3', '5', '10', '20', 'full'],
                      neighbors=64 if size is None else size, settings=digest)
        batch = 'pool'
    config['runs'] = count
    added = config['first'] + count - start
    config.setdefault('batches', {})[batch] = dict(first=start, runs=added)
    temporary = root / 'config.json.tmp'
    temporary.write_text(json.dumps(config, indent=2) + '\n')
    temporary.replace(manifest)
    print(batch, start, added)


def train():
    """Use the notebook training loop and publish only a complete checkpoint."""
    state = {}
    stage('settings', state)
    state.update(TRAIN_MODEL=True, SAVE_CHECKPOINT=True)
    stage('setup', state)
    target = Path(state['CHECKPOINT_PATH']).resolve()
    if target.exists():
        raise FileExistsError(f'Checkpoint already exists: {target}')
    if state['device'].type != 'cuda':
        raise RuntimeError('Training requires a visible GPU. Check the Slurm allocation and PyTorch build.')
    print('GPU:', state['torch'].cuda.get_device_name(0))
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        pending = Path(tmp) / target.name
        state['CHECKPOINT_PATH'] = str(pending)
        stage('model', state)
        target.hardlink_to(pending)
    print(f'Fine-tuning complete. Grid checkpoint: {target}')


def prepare(root, count, first, batch='pool'):
    state = {}
    stage('settings', state)
    state.update(N_RUNS=count, SEED=first, TRAIN_MODEL=False)
    with TemporaryDirectory(dir=root) as tmp:
        pool = Path(tmp) / 'pool'
        pool.mkdir()
        for name in ('setup', 'model', 'activations'):
            stage(name, state)
        if batch == 'pool':
            stage('diagnostics', state)
            for i, method in enumerate(state['VIZ_METHODS']):
                figure = state['plot_layer_projections'](method, state['VIZ_COMPONENTS'])
                figure.write_html(pool / f'visualize-{i}.html')
            variance, dimensions = state['variance_diagnostics']()
            variance.write_html(pool / 'variance-0.html')
            dimensions.to_csv(pool / 'pca_dims.csv')
            stress, scores = state['stress_diagnostics']()
            stress.write_html(pool / 'stress-0.html')
            scores.to_csv(pool / 'stress_df.csv')
        for layer, x in state['pool_acts'].items():
            np.save(pool / f'layer-{layer}.npy', x)
        np.savez(pool / 'samples.npz', indices=state['pool_idx'], labels=state['pool_labels'],
                 preds=state['pool_preds'], samples=state['run_indices'])
        (pool / 'config.json').write_text(json.dumps(dict(first=first, runs=count,
                                                         classes=state['CLASS_NAMES'], projection=state['PROJECTION_METHOD'].upper(),
                                                         layers=state['ANALYSIS_LAYERS'])))
        pool.rename(root / batch)


def analyze(root, index, dims, size, batch):
    import pandas as pd

    pool = root / batch
    config = json.loads((pool / 'config.json').read_text())
    if not 0 <= index < config['runs']:
        raise ValueError('Invalid run index')
    seed = config['first'] + index
    state = {}
    stage('settings', state)
    state.update(SEED=seed, N_RUNS=1)
    for name in ('setup', 'topology'):
        stage(name, state)
    with np.load(pool / 'samples.npz') as data:
        sample = data['samples'][index]
        pos = np.searchsorted(data['indices'], sample)
        labels, preds = data['labels'][pos], data['preds'][pos]
    state['runs'] = [dict(seed=seed, pos=pos, labels=labels, preds=preds, correct=labels == preds)]
    target = root / f'seed-{seed}'
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / 'results'
        out.mkdir()
        ph, links, lids = [], [], []
        for layer in config['layers']:
            state['pool_acts'] = {layer: np.load(pool / f'layer-{layer}.npy', mmap_mode='r')}
            state['_PROJ_CACHE'].clear()
            state['_PH_CACHE'].clear()
            mask = state['class_mask'](0)
            values = local_twonn(state['run_activations'](0, layer)[mask], size)
            lids.append(pd.DataFrame(dict(seed=seed, layer=layer, example=sample[mask],
                                          neighborhood=size, lid=values)))
            for pair, result in state['linking_for_run'](0, layer).items():
                links.append(dict(seed=seed, layer=layer, pair=str(pair), **result))
            for dim in dims:
                state['N_PH_DIMS'] = None if dim == 'full' else int(dim)
                result = state['ph_for_run'](0, layer)
                diagrams = result['dgms']
                np.savez_compressed(out / f'ph-{layer}-{dim}.npz', *diagrams)
                for degree, diagram in enumerate(diagrams):
                    ph.append(dict(seed=seed, layer=layer, dimension=dim, degree=degree,
                                   points=result['n_points'], median_distance=result['median_dist'],
                                   total=state['total_persistence'](diagram)))
        pd.concat(lids).to_csv(out / 'lid.csv', index=False)
        pd.DataFrame(ph).to_csv(out / 'ph.csv', index=False)
        pd.DataFrame(links).to_csv(out / 'link.csv', index=False)
        out.rename(target)


def summarize(root):
    import pandas as pd
    from layer_plots import plot_layers

    pool = json.loads((root / 'pool/config.json').read_text())
    manifest = root / 'config.json'
    cfg = json.loads(manifest.read_text()) if manifest.exists() else pool
    seeds = range(cfg['first'], cfg['first'] + cfg['runs'])
    tables = {}
    for metric in ('ph', 'link', 'lid'):
        frames = []
        for seed in seeds:
            frame = pd.read_csv(root / f'seed-{seed}/{metric}.csv')
            if set(frame.seed) != {seed} or set(frame.layer) != set(pool['layers']):
                raise ValueError(f'Unexpected seed or layers in seed-{seed}/{metric}.csv')
            frames.append(frame)
        tables[metric] = pd.concat(frames, ignore_index=True)
    lid = tables['lid']
    if lid.neighborhood.nunique() != 1:
        raise ValueError('Cannot combine different TwoNN neighborhood sizes.')
    for metric, frame in tables.items():
        frame.to_csv(root / f'{metric}.csv', index=False)
    means = lid.groupby(['layer', 'seed']).lid.agg(['mean', 'count', 'size']).reset_index()
    means.to_csv(root / 'lid-seed-means.csv', index=False)
    plot_layers(root, tables['ph'], tables['link'], means, lid.neighborhood.iloc[0],
                pool.get('classes'), pool.get('projection', 'projection'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['train', 'plan', 'prepare', 'analyze', 'summarize'])
    parser.add_argument('root', type=Path, nargs='?')
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--first', type=int)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--dims', nargs='+')
    parser.add_argument('--neighbors', type=int)
    parser.add_argument('--batch', default='pool')
    parser.add_argument('--extend', action='store_true')
    args = parser.parse_args()
    if args.action == 'train':
        train()
        raise SystemExit(0)
    if args.root is None:
        parser.error('An experiment directory is required for this action.')
    args.root.mkdir(exist_ok=True, parents=True)
    if args.action == 'plan':
        plan(args.root, args.runs, args.first, args.dims, args.neighbors, args.extend)
    elif args.action == 'summarize':
        summarize(args.root)
    else:
        manifest = args.root / 'config.json'
        config = json.loads(manifest.read_text()) if manifest.exists() else {}
        if config and settings_digest(Path(__file__).resolve().parent / 'stages/settings.py') != config['settings']:
            raise ValueError('Restore the experiment settings before running this worker.')
        if args.action == 'prepare':
            prepare(args.root, args.runs, 20 if args.first is None else args.first, args.batch)
        else:
            analyze(args.root, args.index, args.dims or config.get('dims', ['3','5','10','20','full']),
                    args.neighbors or config.get('neighbors', 128), args.batch)
