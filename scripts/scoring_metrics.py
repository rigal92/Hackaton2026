"""Tie-aware choice metrics. Rows are decisions, larger scores are preferred."""
import numpy as np
from scipy.special import logsumexp


def rank_metrics(scores, y):
    """Arrays may include trailing dimensions for parallel rules."""
    s = np.asarray(scores, float)
    y = np.asarray(y)
    n, k = s.shape[:2]
    if not np.isfinite(s).all() or y.shape != (n,) or np.any((y<0)|(y>=k)) or k<2:
        raise ValueError('Invalid choice scores or labels')
    chosen = s[np.arange(n), y][:, None]
    above = (s > chosen).sum(1)
    tied = (s == chosen).sum(1)
    harmonic = np.r_[0., np.cumsum(1/np.arange(1,k+1))]
    return {**{f'top_{j}': np.clip((j-above)/tied, 0, 1) for j in (1,2,3,5)},
            'rank': above+(tied+1)/2,
            'mrr': (harmonic[above+tied]-harmonic[above])/tied,
            'pairwise': 1-(above+(tied-1)/2)/(k-1)}


def summarize(scores, y, probabilistic=False):
    m = rank_metrics(scores,y)
    ranks = m.pop('rank')
    result = {key:a.mean(0) for key,a in m.items()}
    result.update(mean_rank=ranks.mean(0), median_rank=np.median(ranks,axis=0))
    if probabilistic:
        s = np.asarray(scores)
        result['log_loss'] = (logsumexp(s,axis=1)-s[np.arange(len(y)),y]).mean(0)
    return result


def validate_metrics():
    y = np.array([0])
    s = np.arange(20.)[None,:]
    best, worst = summarize(-s,y), summarize(s,y)
    assert best['top_1']==best['pairwise']==best['mrr']==1
    assert worst['mean_rank']==20 and worst['pairwise']==0
    equal = summarize(s*0,y,True)
    np.testing.assert_allclose(list(equal.values()),
        [.05,.1,.15,.25,np.sum(1/np.arange(1,21))/20,.5,10.5,10.5,np.log(20)])
    partial = summarize([[2,3,2,2,1]],y)
    np.testing.assert_allclose([partial[k] for k in ('top_2','top_3','mean_rank','mrr','pairwise')],
                               [1/3,2/3,3,(1/2+1/3+1/4)/3,.5])
    random = summarize(np.random.default_rng(42).normal(size=(50000,20)), np.zeros(50000,int))
    for k in ('top_1','top_2','top_3','top_5','pairwise','mrr'):
        assert abs(random[k]-equal[k])<.01
    return dict(perfect=best,reversed=worst,equal=equal,random=random,partial=partial)
