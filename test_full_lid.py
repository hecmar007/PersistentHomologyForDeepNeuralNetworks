import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import full_lid as f
from grid import local_twonn


def test_full_lid():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(80,6))
    x[2] = x[1]
    idx = np.arange(len(x))
    d = f.squareform(f.pdist(x))
    np.fill_diagonal(d,np.inf)
    with patch.multiple(f,SIZES=(6,12),COUNTS=(25,45),REPEATS=5,LAYERS=[1]):
        estimates = f.measure(d,idx,idx)
        for k in f.SIZES:
            np.testing.assert_allclose(estimates[estimates.neighborhood==k].lid,local_twonn(x,k))
        original = f.design
        with tempfile.TemporaryDirectory() as tmp, patch.object(f,'design',lambda y:original(y,10)):
            root = Path(tmp)
            (root/'pool').mkdir()
            np.save(root/'pool/1.npy',x)
            np.savez(root/'pool/labels.npz',label=idx%2,pred=idx%3==0)
            f.analyze(root,1)
            f.summarize(root)
            c = pd.read_csv(root/'summary/C.csv')
            assert c.disjoint_rho.notna().equals(c.n==25)
            assert c.icc.between(0,1).all()
            assert (root/'summary/results.pdf').stat().st_size>0


if __name__=='__main__':
    test_full_lid()
