"""Compare local TwoNN neighborhoods on the original reviews in a completed grid."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from grid import local_twonn
from layer_plots import mean_curve


def sweep(root, sizes):
    pools = {}
    for path in root.glob('pool*/config.json'):
        cfg = json.loads(path.read_text())
        with np.load(path.parent / 'samples.npz') as data:
            indices = data['indices']
        for seed in range(cfg['first'], cfg['first'] + cfg['runs']):
            if seed in pools:
                raise ValueError(f'Ambiguous activation pool for seed {seed}')
            pools[seed] = path.parent, indices

    base = pd.read_csv(root / 'lid.csv')
    if base.neighborhood.nunique() != 1 or base.duplicated(['seed', 'layer', 'example']).any():
        raise ValueError('Expected one original neighborhood and unique review IDs per seed and layer')
    extra = sorted(set(sizes) - set(base.neighborhood))
    frames = [base]
    for seed, rows in base.groupby('seed'):
        print(f'Processing seed {seed}', flush=True)
        if seed not in pools:
            raise ValueError(f'Missing cached activation pool for seed {seed}')
        pool, indices = pools[seed]
        for layer, frame in rows.groupby('layer'):
            # The original rows already encode the sampling and classification mask.
            ids = frame.example.to_numpy()
            pos = np.searchsorted(indices, ids)
            if np.any(pos >= len(indices)) or not np.array_equal(indices[pos], ids):
                raise ValueError(f'Review IDs missing in {pool} for seed {seed}')
            x = np.load(pool / f'layer-{layer}.npy', mmap_mode='r')[pos]
            for size in extra:
                frames.append(frame.assign(neighborhood=size, lid=local_twonn(x, size)))

    out = root / 'lid-sweep'
    out.mkdir(exist_ok=True)
    values = pd.concat(frames, ignore_index=True)
    means = values.groupby(['neighborhood', 'layer', 'seed']).lid.agg(
        ['mean', 'count', 'size']).reset_index()
    values.to_csv(out / 'lid.csv', index=False)
    means.to_csv(out / 'lid-seed-means.csv', index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    for i, (size, frame) in enumerate(means.groupby('neighborhood')):
        mean_curve(ax, frame, 'mean', 'Local TwoNN', f'C{i % 10}')
        ax.lines[-1].set_label(f'L = {size}')
    ax.legend(frameon=False)
    ax.set(xlabel='Encoder layer', ylabel='Mean local intrinsic dimension')
    fig.supxlabel(f'Mean ± 1 SD across {base.seed.nunique()} subsampling seeds', fontsize=10)
    fig.savefig(out / 'lid-by-layer.pdf')
    plt.close(fig)
    print(f'Saved results in {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--sizes', nargs='+', type=int, default=[32, 128])
    args = parser.parse_args()
    sweep(args.root, args.sizes)
