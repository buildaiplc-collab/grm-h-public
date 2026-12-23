import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from prh_lib import linear_cka, rsa_spearman, nearest_neighbor_overlap, fit_procrustes, apply_procrustes, alignment_metrics

def test_cka_self():
    rng=np.random.default_rng(0)
    X=rng.standard_normal((100,32))
    assert abs(linear_cka(X,X)-1.0) < 1e-6

def test_rsa_self():
    rng=np.random.default_rng(0)
    X=rng.standard_normal((60,16))
    assert rsa_spearman(X,X) > 0.99

def test_nn_self():
    rng=np.random.default_rng(0)
    X=rng.standard_normal((50,16))
    assert nearest_neighbor_overlap(X,X,k=5) == 1.0

def test_procrustes_recovers_rotation():
    rng=np.random.default_rng(0)
    X=rng.standard_normal((120,16)).astype(np.float32)
    Q,_=np.linalg.qr(rng.standard_normal((16,16)))
    Y=(X@Q.astype(np.float32))
    model=fit_procrustes(X[:80],Y[:80])
    m=alignment_metrics(X[80:],Y[80:],model,k=5)
    assert m['aligned_cosine'] > 0.99
    assert m['nn_overlap_at5'] > 0.95

def test_alignment_worse_on_shuffled():
    rng=np.random.default_rng(0)
    X=rng.standard_normal((120,16)).astype(np.float32)
    Q,_=np.linalg.qr(rng.standard_normal((16,16)))
    Y=(X@Q.astype(np.float32))
    model=fit_procrustes(X[:80],Y[:80])
    good=alignment_metrics(X[80:],Y[80:],model,k=5)['aligned_cosine']
    shuf=fit_procrustes(X[:80],Y[np.random.default_rng(1).permutation(80)],)
    bad=alignment_metrics(X[80:],Y[80:],shuf,k=5)['aligned_cosine']
    assert good > bad

if __name__=='__main__':
    tests=[test_cka_self,test_rsa_self,test_nn_self,test_procrustes_recovers_rotation,test_alignment_worse_on_shuffled]
    for t in tests:
        t(); print('ok',t.__name__)
    print('all passed')
