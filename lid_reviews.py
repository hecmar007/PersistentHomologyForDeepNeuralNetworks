"""Run on the cluster to export verified IMDB metadata. No model inference."""
from pathlib import Path
import argparse
import re
import numpy as np
import pandas as pd


def export(root, source, model):
    from sklearn.model_selection import train_test_split
    from transformers import BertTokenizer
    raw = pd.read_csv(source)
    labels = raw.sentiment.map({'negative':0,'positive':1})
    _,test = train_test_split(raw,test_size=.2,random_state=42,stratify=labels)
    test = test.reset_index().rename(columns={'index':'source_row'})
    test['positive'] = test.sentiment.map({'negative':0,'positive':1})
    seen = set()
    for path in root.glob('pool*/samples.npz'):
        with np.load(path) as pool:
            ids = pool['indices']
            if not np.array_equal(test.positive.to_numpy()[ids],pool['labels']):
                raise ValueError(f'Test split does not match {path}')
            seen.update(ids.tolist())
    ids = set(pd.read_csv(root/'lid.csv',usecols=['example']).example)
    if not ids.issubset(seen):
        raise ValueError('Missing cached labels for some review IDs')
    tok = BertTokenizer.from_pretrained(str(model),local_files_only=True)
    rows = []
    for i in sorted(ids):
        row = test.loc[i]
        tokens = tok.tokenize(row.review)
        visible = tok.convert_tokens_to_string(tokens[:254])
        words = re.findall(r"[a-z]+",visible.lower())
        rows.append(dict(example=i,source_row=row.source_row,positive=row.positive,
                         tokens=len(tokens),truncated=int(len(tokens)>254),
                         diversity=len(set(words))/max(1,len(words)),
                         negations=sum(w in {'no','not','never','neither','nor','nothing'} for w in words),
                         exclamations=visible.count('!'),questions=visible.count('?'),
                         excerpt=visible[:400]))
    pd.DataFrame(rows).to_csv(root/'lid-sweep/reviews.csv',index=False)


def compare(d,meta,out):
    import matplotlib.pyplot as plt
    from lid_icc import fit
    m = pd.read_csv(meta)
    m['length'] = np.log1p(m.tokens.clip(upper=254))
    features = ['length','truncated','diversity','negations','exclamations','questions']
    for col in features:
        m[col] = (m[col]-m[col].mean())/m[col].std()
    d = d.merge(m,on='example',how='left',validate='many_to_one')
    if d[['positive',*features]].isna().any().any():
        raise ValueError('Incomplete or constant review features')
    rows, examples, gaps = [],[],[]
    for (n,l),f in d.groupby(['neighborhood','layer']):
        simple = fit(f,['positive'])
        adjusted = fit(f,['positive',*features])
        means = f.groupby(['seed','positive']).lid.mean().unstack()
        gap = means[1]-means[0]
        gaps.append(means.assign(gap=gap,layer=l,neighborhood=n).reset_index())
        rows.append(dict(neighborhood=n,layer=l,negative_mean=means[0].mean(),
                         positive_mean=means[1].mean(),positive_gap_seeds=(gap>0).sum(),
                         seeds=len(gap),raw_gap=simple['positive'],adjusted_gap=adjusted['positive'],
                         sentiment_review_var=simple['review_var'],adjusted_review_var=adjusted['review_var'],
                         **{k:adjusted[k] for k in features}))
        # Compare reviews within sentiment after removing seed-wide shifts.
        v = f.assign(centered=f.lid-f.groupby('seed').lid.transform('mean'))
        score = v.groupby('example').centered.agg(['mean','count','std']).query('count >= 3')
        for label,g in score.join(m.set_index('example')).groupby('positive'):
            for side,h in [('low',g.nsmallest(5,'mean')),('high',g.nlargest(5,'mean'))]:
                examples.append(h.reset_index()[['example','source_row','positive','mean','count','std','tokens','excerpt']].assign(
                    neighborhood=n,layer=l,side=side))
    t = pd.DataFrame(rows)
    t.to_csv(out/'sentiment.csv',index=False)
    pd.concat(gaps).to_csv(out/'seed-gaps.csv',index=False)
    pd.concat(examples).to_csv(out/'examples.csv',index=False)
    fig,axes = plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
    for ax,col,title in zip(axes,['raw_gap','adjusted_gap'],['Sentiment alone','Adjusted for text features']):
        for n,f in t.groupby('neighborhood'):
            ax.plot(f.layer,f[col],'.-',label=f'L = {n}')
        ax.axhline(0,color='gray',ls=':')
        ax.set(title=title,xlabel='Encoder layer',xticks=sorted(t.layer.unique()))
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Positive minus negative LID')
    axes[1].legend(frameon=False)
    fig.savefig(out/'sentiment.pdf')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results/imdb'))
    p.add_argument('--source',default='movie_reviews.csv')
    p.add_argument('--model',default='bert-base-uncased')
    a = p.parse_args()
    export(a.root,a.source,a.model)
