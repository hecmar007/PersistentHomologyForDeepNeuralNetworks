"""Full IMDB TwoNN and repeatability on fixed held-out anchors."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from grid import stage

SIZES = (16, 32, 64, 128, 256)
COUNTS = (750, 1500, 3000, 4750, 7500)
REPEATS = 20
LAYERS = range(1, 13)


def extract(root):
    s = {}
    stage('settings', s)
    s.update(TRAIN_MODEL=False, N_RUNS=1, N_SAMPLES=10000)
    if (s['DATASET'], s['MODEL'], s['POOLING']) != ('imdb','uncased','cls'):
        raise ValueError('Expected IMDB BERT-base CLS settings')
    for name in ('setup','model','activations'):
        stage(name,s)
    if not np.array_equal(s['pool_idx'],np.arange(10000)) or list(s['pool_acts']) != list(LAYERS):
        raise ValueError('Expected the full 10000 reviews and all 12 layers')
    with TemporaryDirectory(dir=root) as tmp:
        pool = Path(tmp)/'pool'
        pool.mkdir()
        for layer,x in s['pool_acts'].items():
            np.save(pool/f'{layer}.npy',x)
        np.savez(pool/'labels.npz',label=s['pool_labels'],pred=s['pool_preds'])
        pool.rename(root/'pool')


def design(y, per_class=250):
    rng = np.random.default_rng(42)
    anchors = np.sort(np.concatenate([rng.choice(np.flatnonzero(y==c),per_class,replace=False)
                                      for c in (0,1)]))
    rest = np.setdiff1d(np.arange(len(y)),anchors)
    return anchors,np.stack([rng.permutation(rest) for _ in range(REPEATS)])


def measure(d, anchors, refs, **metadata):
    # Infinite diagonal excludes self both at selection and within neighbourhoods.
    refs = np.sort(refs)
    rows = []
    for start in range(0,len(anchors),64):
        a = anchors[start:start+64]
        order = np.argsort(d[np.ix_(a,refs)],axis=1,kind='stable')[:,:max(SIZES)]
        g = refs[order]
        local = d[g[:,:,None],g[:,None,:]]
        for k in SIZES:
            pair = np.partition(local[:,:k,:k],1,axis=2)
            first,second = pair[:,:,0],pair[:,:,1]
            with np.errstate(divide='ignore',invalid='ignore'):
                denom = np.log(second/first).sum(axis=1)
                lid = np.where((denom>0)&np.isfinite(denom),k/denom,np.nan)
            rows.append(pd.DataFrame(dict(example=a,neighborhood=k,lid=lid,
                                          radius=d[a,g[:,k-1]],**metadata)))
    return pd.concat(rows,ignore_index=True)


def save(frame,path):
    tmp = path.with_name('tmp-'+path.name)
    frame.to_csv(tmp,index=False)
    tmp.replace(path)


def analyze(root,layer):
    pool = root/'pool'
    out = root/'layers'/str(layer)
    out.mkdir(parents=True,exist_ok=True)
    with np.load(pool/'labels.npz') as z:
        y,p = z['label'],z['pred']
    anchors,draws = design(y)
    d = squareform(pdist(np.load(pool/f'{layer}.npy')))
    np.fill_diagonal(d,np.inf)
    if not (out/'A.csv.gz').exists():
        frames = []
        for cloud,idx in [('all',np.arange(len(y))),('correct',np.flatnonzero(y==p))]:
            print('A',layer,cloud,len(idx))
            f = measure(d,idx,idx,cloud=cloud,layer=layer)
            f['label'],f['prediction'] = y[f.example],p[f.example]
            frames.append(f)
        save(pd.concat(frames),out/'A.csv.gz')
    for n in COUNTS:
        path = out/f'C-{n}.csv.gz'
        if path.exists():
            continue
        print('C',layer,n)
        frames = []
        for seed,draw in enumerate(draws):
            for arm in range(2 if 2*n<=len(draw) else 1):
                refs = draw[arm*n:(arm+1)*n]
                frames.append(measure(d,anchors,refs,layer=layer,n=n,seed=seed,arm=arm))
        save(pd.concat(frames),path)


def summarize(root):
    from lid_icc import fit
    out = root/'summary'
    out.mkdir(exist_ok=True)
    paths = [root/'layers'/str(l) for l in LAYERS]
    a = pd.concat([pd.read_csv(p/'A.csv.gz') for p in paths],ignore_index=True)
    save(a,out/'reviews.csv.gz')
    groups = {'all':a[a.cloud=='all'],'correct cloud':a[a.cloud=='correct']}
    b = groups['all']
    groups.update(positive=b[b.label==1],negative=b[b.label==0],
                  correct=b[b.label==b.prediction],incorrect=b[b.label!=b.prediction])
    stats = []
    for name,f in groups.items():
        g = f.groupby(['layer','neighborhood'])
        t = g.agg(mean=('lid','mean'),sd=('lid','std'),valid=('lid','count'),
                  total=('lid','size'),radius=('radius','median'))
        for q in (25,50,75):
            t[f'q{q}'] = g.lid.quantile(q/100)
        t['iqr'] = t.q75-t.q25
        stats.append(t.reset_index().assign(group=name))
    stats = pd.concat(stats)
    save(stats,out/'A.csv')
    rows = []
    for path in paths:
        for n in COUNTS:
            f = pd.read_csv(path/f'C-{n}.csv.gz')
            for k,g in f.groupby('neighborhood'):
                x = g[g.arm==0]
                valid = x.dropna(subset=['lid'])
                # Fit using one arm per independent permutation. Compare disjoint
                # arms separately, matching the same anchors within each draw.
                pairs = g.pivot(index=['seed','example'],columns='arm',values='lid')
                rs = ([v[0].corr(v[1],method='spearman') for _,v in pairs.groupby(level=0)]
                      if 1 in pairs else [])
                rows.append(dict(layer=int(path.name),n=n,neighborhood=k,
                                 valid=len(valid),total=len(x),radius=x.radius.median(),
                                 disjoint_rho=np.nanmedian(rs) if rs else np.nan,
                                 **(fit(valid) if len(valid)>valid.example.nunique() else {})))
    c = pd.DataFrame(rows)
    save(c,out/'C.csv')
    with np.load(root/'pool'/'labels.npz') as z:
        anchors,draws = design(z['label'])
    np.savez_compressed(out/'design.npz',anchors=anchors,draws=draws)
    plot(stats,c,out)


def plot(a,c,out):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(out/'results.pdf') as pdf:
        for k in SIZES:
            fig,axes = plt.subplots(4,3,figsize=(12,12),layout='constrained',sharex=True)
            fig.suptitle(f'IMDB   /   {k} neighbours')
            for ax,(title,names) in zip(axes[0],[
                ('Cloud comparison',['all','correct cloud']),('Sentiment',['positive','negative']),
                ('Prediction',['correct','incorrect'])]):
                for name in names:
                    t = a[(a.neighborhood==k)&(a.group==name)]
                    ax.plot(t.layer,t['mean'],label=name)
                    ax.fill_between(t.layer.to_numpy(),t.q25.to_numpy(),t.q75.to_numpy(),alpha=.15)
                ax.set_title(title+' · mean and quartiles')
                ax.legend()
            for ax,col in zip(axes[1],['sd','iqr','radius']):
                for name in ['all','correct cloud']:
                    t = a[(a.neighborhood==k)&(a.group==name)]
                    ax.plot(t.layer,t[col],label=name)
                ax.set_title('Full test · '+col)
                ax.legend()
            for ax,col in zip(axes[2:].flat,['icc','disjoint_rho','radius','review_var','seed_var','residual_var']):
                for n in COUNTS:
                    t = c[(c.neighborhood==k)&(c.n==n)]
                    if col in t and t[col].notna().any():
                        ax.plot(t.layer,t[col],label=str(n))
                ax.set_title('Fixed anchors · '+col)
                if col in ('icc','disjoint_rho'):
                    ax.legend(fontsize=8,ncol=2)
            for ax in axes.flat:
                ax.set_xticks(list(LAYERS))
                ax.spines[['top','right']].set_visible(False)
            fig.supxlabel('Transformer layer')
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == '__main__':
    task,root,*args = sys.argv[1:]
    root = Path(root)
    if task=='layer':
        analyze(root,int(args[0]))
    elif task=='extract':
        extract(root)
    elif task=='summary':
        summarize(root)
    else:
        raise ValueError(task)
