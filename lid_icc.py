"""Crossed random intercepts for IMDB local dimension, with optional text analysis."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt


def fit(d, features=()):
    """Profile REML over review and seed variance ratios. Eliminate reviews first."""
    r = pd.factorize(d.example)[0]
    s = pd.factorize(d.seed)[0]
    k = s.max()+1
    z = np.column_stack([np.eye(k)[s], np.ones(len(d)), d[list(features)], d.lid-d.lid.mean()])
    sums = np.zeros((r.max()+1, z.shape[1]))
    np.add.at(sums, r, z)
    counts = np.bincount(r)
    gram = np.einsum('ij,ik->jk',z,z)
    freq = np.unique(counts)
    blocks = np.array([np.einsum("ij,ik->jk",sums[counts==v],sums[counts==v]) for v in freq])
    df = len(d)-len(features)-1

    def evaluate(v, output=False):
        a,b = v
        # V / residual_variance = I + a RR' + b SS'.
        g = gram - np.einsum('ijk,i->jk',blocks,a/(1+a*freq))
        h = np.eye(k)+b*g[:k,:k]
        t = g[k:,k:] - b*g[k:,:k] @ np.linalg.solve(h,g[:k,k:])
        x = t[:-1,:-1]
        beta = np.linalg.solve(x,t[:-1,-1])
        noise = (t[-1,-1]-t[-1,:-1]@beta)/df
        if output:
            beta[0] += d.lid.mean()
            return dict(review_var=a*noise,seed_var=b*noise,residual_var=noise,
                        icc=a/(1+a+b),conditional_icc=a/(1+a),
                        **dict(zip(['intercept',*features],beta)))
        return (np.log1p(a*counts).sum()+np.linalg.slogdet(h)[1]+
                np.linalg.slogdet(x)[1]+df*np.log(noise))/df

    opt = minimize(evaluate,[.2,.1],method='Powell',bounds=[(0,None)]*2,options={'xtol':1e-8,'ftol':1e-11})
    if not opt.success:
        # Zero variance is a legitimate optimum. A projected gradient method
        # can reach this boundary directly when Powell exhausts its budget.
        starts = [np.zeros(2), np.array([.2, .1])]
        if np.isfinite(opt.x).all():
            starts.append(opt.x)
        retries = [minimize(evaluate, start, method='L-BFGS-B',
                            bounds=[(0, None)] * 2,
                            options={'ftol': 1e-14, 'gtol': 1e-8, 'maxls': 50})
                   for start in starts]
        converged = [result for result in retries if result.success and np.isfinite(result.fun)]
        if not converged:
            raise RuntimeError(f'ICC optimisation failed: {opt.message}; '
                               f'retries: {[result.message for result in retries]}')
        opt = min(converged, key=lambda result: result.fun)
    return evaluate(opt.x,True)


def analyze(root, meta=None):
    out = root/'lid-sweep'/'icc'
    out.mkdir(exist_ok=True)
    d = pd.read_csv(root/'lid-sweep/lid.csv').dropna(subset=['lid'])
    keys = ['neighborhood','layer']
    if d.duplicated(keys+['seed','example']).any():
        raise ValueError('Duplicate review in seed')
    if meta is not None:
        from lid_reviews import compare
        compare(d,meta,out)
        return
    rows = []
    for (n,l),f in d.groupby(keys):
        wide = f.pivot(index='example',columns='seed',values='lid')
        corr = wide.corr(min_periods=10).to_numpy()
        pairs = corr[np.triu_indices(len(corr),1)]
        rows.append(dict(neighborhood=n,layer=l,median_pair_r=np.nanmedian(pairs),reviews=f.example.nunique(),observations=len(f),
                         mean_lid=f.groupby('seed').lid.mean().mean(),**fit(f)))
    t = pd.DataFrame(rows)
    t.to_csv(out/'icc.csv',index=False)
    ph = pd.read_csv(root/'ph.csv').query("dimension == 'full'")
    p = ph.pivot(index=['seed','layer'],columns='degree',values='total')
    m = p.groupby('layer').mean()
    corr = []
    for n,f in t.groupby('neighborhood'):
        for metric in ['icc','conditional_icc','mean_lid','review_var']:
            x = f.set_index('layer')[metric]
            for degree in m:
                corr.append(dict(neighborhood=n,metric=metric,degree=degree,
                                 level=x.corr(m[degree],method='spearman'),
                                 change=x.diff().corr(m[degree].diff(),method='spearman')))
    pd.DataFrame(corr).to_csv(out/'ph-correlations.csv',index=False)
    fig,axes = plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for ax,col,title in zip(axes.flat,['mean_lid','icc','conditional_icc'],
                            ['Mean local dimension','Review ICC','Review ICC after removing seed shifts']):
        for (n,f),c in zip(t.groupby('neighborhood'),['#3056a3','#147d78','#b44d36']):
            ax.plot(f.layer,f[col],'.-',color=c,label=f'L = {n}')
        ax.set_title(title)
    axes[0,0].legend(frameon=False,ncol=3,fontsize=9)
    ax = axes[1,1]
    for j in m:
        ax.plot(m.index,m[j]/m[j].max(),'.-',label=f'$H_{j}$')
    ax.set_title('Full-space total persistence / peak by degree')
    ax.legend(frameon=False,ncol=3,fontsize=9)
    for ax in axes.flat:
        ax.set_xticks(m.index)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.18)
    for ax in [axes[0,1],axes[1,0],axes[1,1]]:
        ax.set_ylim(bottom=0)
    fig.supxlabel('Encoder layer')
    fig.savefig(out/'icc.png',dpi=180)
    fig.savefig(out/'icc.pdf')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,nargs='?',default=Path('results/imdb'))
    parser.add_argument('--metadata',type=Path)
    args = parser.parse_args()
    analyze(args.root,args.metadata)
