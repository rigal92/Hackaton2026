"""Decision-level preference learning. Run from the project root."""
from dataclasses import dataclass
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

import features
from master_extraction import patch_uid
from .scoring_metrics import rank_metrics, summarize, validate_metrics

GRID = (1e-4,1e-3,.01,.1,1.,10.,100.)
LINEAR = ('global','within','rank')
RULES = ('max','min','max_abs_z','min_abs_z')


@dataclass
class Trace:
    X: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame
    names: list
    raw: np.ndarray
    groups: np.ndarray
    out: Path
    feature_provider: object = None


def load_trace(kind='gpt', number=0, root=Path('results'), *, columns=None, source=None, output=None):
    names = list(columns) if columns is not None else pd.read_csv('feature_definitions.csv').id.tolist()
    df = pd.read_parquet(source or root/'master_candidate_features.parquet',
                         filters=[('trace_type','=',kind),('trace_id','=',number)])
    df = df.sort_values(['step','candidate_index']).reset_index(drop=True)
    by = df.groupby('step')
    assert names and len(names)==len(set(names)) and by.ngroups==100
    assert not set(names).intersection({'selected','score','position','step','candidate_index',
        'trace_type','trace_id','patch_uid','candidate_set_uid','unordered_candidate_set_uid'})
    assert by.size().eq(20).all() and by.selected.sum().eq(1).all()
    assert df.candidate_index.eq(by.cumcount()).all()
    assert by.unordered_candidate_set_uid.nunique().eq(1).all()
    y = df.selected.to_numpy().reshape(-1,20).argmax(1)
    X = df[names].to_numpy(float).reshape(-1,20,len(names))
    meta = df[['trace_type','trace_id','step','candidate_index','selected','patch_uid',
               'candidate_set_uid','unordered_candidate_set_uid']].copy()
    with open(f'data/{kind}_decision_trace_{number}.pkl','rb') as f:
        records = pickle.load(f)
    raw = np.stack([records[s]['patches'] for s in by.groups])
    assert [patch_uid(a) for a in raw.reshape(-1,20,20)]==df.patch_uid.tolist()
    assert np.array_equal(y,[records[s]['selected_candidate'] for s in by.groups])
    out = output or root/'scoring'/f'{kind}_{number}'
    out.mkdir(parents=True,exist_ok=True)
    return Trace(X,y,meta,names,raw,by.unordered_candidate_set_uid.first().to_numpy(),out)


def quality(t):
    x = pd.DataFrame(t.X.reshape(-1,len(t.names)),columns=t.names)
    n = x.groupby(t.meta.step).nunique()
    return pd.DataFrame(dict(missing_pct=100*x.isna().mean(), constant=x.nunique()==1,
        varying_sets=(n>1).sum(),constant_sets=(n==1).sum(),undefined_sets=(n==0).sum(),
        mean_unique_per_set=n.mean()))


def split(indices, groups, k, seed):
    """Shuffle whole unordered-set groups, balancing by number of decisions."""
    ids, counts = np.unique(groups[indices],return_counts=True)
    rng = np.random.default_rng(seed)
    bins = [[] for _ in range(k)]
    sizes = np.zeros(k,int)
    for i in sorted(rng.permutation(len(ids)), key=lambda i:-counts[i]):
        j = sizes.argmin()
        bins[j].append(ids[i])
        sizes[j] += counts[i]
    for b in bins:
        mask = np.isin(groups[indices],b)
        assert mask.any() and not mask.all()
        yield indices[~mask],indices[mask]


def split_features(t, train, active):
    """Use frozen global-mask helpers only. The other 81 outputs are threshold independent."""
    cfg = features.DEFAULT
    thresholds = features.fit_thresholds(t.raw[train].reshape(-1,20,20))
    x = t.X.copy()
    if thresholds != cfg.thresholds:
        center = np.zeros((20,20),bool)
        center[5:15,5:15] = True
        keys = t.meta.patch_uid.to_numpy().reshape(t.y.size,-1)
        for offset, threshold in enumerate(thresholds):
            fields = [f'E{i+offset:02}_global' for i in (1,3,5,7,9,13,15)]
            available = [f for f in fields if f in t.names]
            if not available:
                continue
            columns = [t.names.index(f) for f in available]
            positions = [fields.index(f) for f in available]
            cache = {}
            for d in active:
                for j, a in enumerate(t.raw[d]):
                    uid = keys[d,j]
                    if uid not in cache:
                        mask = a.astype(float)<=threshold if offset==0 else a.astype(float)>=threshold
                        labels = features._components(mask,cfg.min_area)
                        cache[uid] = features._region_values(mask,labels,center)
                    x[d,j,columns] = [cache[uid][pos] for pos in positions]
    return x, thresholds


def standardize(x):
    means = np.nanmean(x,axis=1,keepdims=True)
    sd = np.nanstd(x,axis=1,keepdims=True)
    constant = np.nanmax(x,axis=1,keepdims=True)==np.nanmin(x,axis=1,keepdims=True)
    return np.where(constant & np.isfinite(x),0,(x-means)/np.where(sd>0,sd,1))


def rules(x):
    """Abstain on incomplete sets. Fully tied scores give uniform expected performance."""
    complete = np.isfinite(x).all(axis=1)
    a = np.where(complete[:,None,:],x,0.)
    z = abs(standardize(a))
    return np.stack((a,-a,z,-z),axis=-1).reshape(*x.shape[:2],-1),complete


def describe(t):
    scores,valid = rules(t.X)
    result = pd.DataFrame(summarize(scores,t.y))
    result['feature'] = np.repeat(t.names,4)
    result['rule'] = np.tile(RULES,len(t.names))
    result['family'] = result.feature.str[0]
    result['complete_decisions'] = np.repeat(valid.sum(0),4)
    result['valid_candidates'] = np.repeat(np.isfinite(t.X).sum((0,1)),4)
    result['valid_selected'] = np.repeat(np.isfinite(t.X[np.arange(len(t.y)),t.y]).sum(0),4)
    for key in ('pairwise','top_1'):
        v = result.complete_decisions
        result['complete_only_'+key] = (result[key]*len(t.y)-(len(t.y)-v)*(.5 if key=='pairwise' else .05))/v.replace(0,np.nan)
    result['scope'] = 'descriptive_full_trace'
    result.to_csv(t.out/'single_feature_scores.csv',index=False)
    return result


def absence(x,names):
    """One indicator per shared structural cause. Unexpected NaN or infinity is an error."""
    if np.isinf(x).any():
        raise ValueError('Infinite descriptor')
    expected = np.zeros_like(x,dtype=bool)
    indicators = {}
    for count,fields,label in [('E03_global',['E07_global','E09_global','E15_global'],'dark'),
                               ('E04_global',['E08_global','E10_global','E16_global'],'bright'),
                               ('F21',['F19','F20'],'peak')]:
        fields = [f for f in fields if f in names]
        if not fields:
            continue
        absent = (x[:,:,names.index(count)]==0 if count in names
                  else np.isnan(x[:,:,names.index(fields[0])]))
        indicators['absent_'+label] = absent
        for f in fields:
            expected[:,:,names.index(f)] = absent
    if not np.array_equal(expected,np.isnan(x)):
        raise ValueError('Unexpected missingness. Inspect numerical or structural cause.')
    return indicators


def transform(x, mode):
    if mode=='rank':
        r = rankdata(x,axis=1,method='average',nan_policy='omit')
        n = np.isfinite(x).sum(1,keepdims=True)
        return (2*r-n-1)/np.maximum(n-1,1)
    return standardize(x) if mode=='within' else x.copy()


def prepare(x,names,mode,train,params=None):
    if mode=='index':
        return np.broadcast_to(np.eye(x.shape[1]),(*x.shape[:2],x.shape[1])), [f'index_{i}' for i in range(x.shape[1])],{}
    flags = absence(x,names)
    z = transform(x,mode)
    if params is None:
        fit = z[train]
        med = np.nanmedian(fit,axis=(0,1))
        if not np.isfinite(med).all():
            raise ValueError('Entire training column undefined')
        filled = np.where(np.isnan(fit),med,fit)
        mean,sd = np.zeros_like(med),np.ones_like(med)
        if mode=='global':
            mean,sd = filled.mean((0,1)),filled.std((0,1))
            sd[sd==0] = 1
        params = dict(median=med.tolist(),mean=mean.tolist(),scale=sd.tolist())
    z = (np.where(np.isnan(z),params['median'],z)-params['mean'])/params['scale']
    if flags:
        z = np.concatenate([z,np.stack(list(flags.values()),axis=-1)],axis=-1)
    return z, names+list(flags),params


def score_saved(x, names, model):
    """Score whole decisions with the saved preprocessing. Supply features at model thresholds."""
    if list(names) != model['feature_ids']:
        raise ValueError('Descriptor order differs from fitted model')
    z, columns, _ = prepare(x, list(names), model['model'], None, model['preprocessing'])
    if columns != model['columns']:
        raise ValueError('Transformed column mismatch')
    s = z @ np.asarray(model['weights'])
    return s, np.exp(s-logsumexp(s,axis=1,keepdims=True))


def objective(w,x,y,lam):
    s = x@w
    normal = logsumexp(s,axis=1)
    rows = np.arange(len(y))
    loss = (normal-s[rows,y]).mean()+.5*lam*(w@w)
    p = np.exp(s-normal[:,None])
    p[rows,y] -= 1
    return loss, np.einsum('ij,ijk->k',p,x)/len(y)+lam*w


def fit(x,y,lam):
    result = minimize(objective,np.zeros(x.shape[-1]),args=(x,y,lam),jac=True,
                      method='L-BFGS-B',options=dict(maxiter=1500,ftol=1e-11,gtol=1e-7))
    if not result.success:
        raise RuntimeError(result.message)
    return result.x

def fold_data(t,train,test,outer,inner,audit):
    active = np.r_[train,test]
    assert not set(t.groups[train]) & set(t.groups[test])
    keys = t.meta.patch_uid.to_numpy().reshape(len(t.y),-1)
    shared = np.intersect1d(keys[train],keys[test])
    x,thresholds = (t.feature_provider or split_features)(t,train,active)
    audit.append(dict(outer=outer,inner=inner,training=len(train),validation=len(test),
        shared_patches=len(shared),repeated_test_rows=np.isin(keys[test],shared).sum(),
        dark=thresholds[0],bright=thresholds[1],test_steps=' '.join(map(str,test))))
    return x,thresholds


def tune(t,train,outer,audit,records,modes):
    rows = []
    for i,(tr,va) in enumerate(split(train,t.groups,4,91+outer),1):
        x,_ = fold_data(t,tr,va,outer,i,audit)
        for mode in modes:
            z,_,_ = prepare(x,t.names,mode,tr)
            for lam in GRID:
                w = fit(z[tr],t.y[tr],lam)
                scores = summarize(z[va]@w,t.y[va],True)
                rows.append(dict(outer=outer,inner=i,model=mode,lam=lam,n=len(va),**scores))
    records.extend(rows)
    df = pd.DataFrame(rows)
    g = df.groupby(['model','lam'])
    losses = (df.log_loss*df.n).groupby([df.model,df.lam]).sum()/g.n.sum()
    return losses.unstack().idxmin(axis=1).to_dict(),losses


def evaluate(t, outer_splits=None):
    validate_metrics()
    describe(t)
    quality(t).to_csv(t.out/'feature_variation.csv')
    audit,records,weights,folds = [],[],[],[]
    modes = ('index',*LINEAR)
    models = ('uniform','single',*modes)
    all_idx = np.arange(len(t.y))
    predictions = {name:np.full(t.X.shape[:2],np.nan) for name in models}
    assignment = np.zeros(len(t.y),int)
    partitions = split(all_idx,t.groups,5,42) if outer_splits is None else outer_splits
    for k,(train,test) in enumerate(partitions,1):
        print('Outer fold',k,flush=True)
        assignment[test] = k
        x,_ = fold_data(t,train,test,k,0,audit)
        rule_scores,_ = rules(x)
        train_stats = summarize(rule_scores[train],t.y[train])
        # Primary training criterion pairwise, then expected top-1, then library order.
        best = np.lexsort((np.arange(rule_scores.shape[-1]),-train_stats['top_1'],
                            -train_stats['pairwise']))[0]
        rule = t.names[best//4]+' '+RULES[best%4]
        chosen,_ = tune(t,train,k,audit,records,modes)
        for mode in models:
            if mode=='uniform':
                s = np.zeros(t.X.shape[:2])
            elif mode=='single':
                s = rule_scores[:,:,best]
            else:
                z,cols,_ = prepare(x,t.names,mode,train)
                w = fit(z[train],t.y[train],chosen[mode])
                s = z@w
                weights.extend(dict(fold=k,model=mode,lam=chosen[mode],feature=f,weight=b)
                               for f,b in zip(cols,w))
            predictions[mode][test] = s[test]
            for part,idx in [('train',train),('validation',test)]:
                folds.append(dict(fold=k,model=mode,part=part,lam=chosen.get(mode),
                    rule=rule if mode=='single' else None,**summarize(s[idx],t.y[idx],mode!='single')))
    assert assignment.min()>0
    out = t.meta.copy()
    out['fold'] = assignment.repeat(t.X.shape[1])
    comparison = []
    for mode,s in predictions.items():
        comparison.append(dict(model=mode,scope='out_of_fold',**summarize(s,t.y,mode!='single')))
        out[mode+'_score'] = s.ravel()
        out[mode+'_rank'] = rankdata(-s,axis=1).ravel()
        if mode!='single':
            out[mode+'_probability'] = np.exp(s-logsumexp(s,axis=1,keepdims=True)).ravel()
    for file,rows in [('model_comparison',comparison),('fold_coefficients',weights),
                      ('fold_performance',folds),('out_of_fold_predictions',out)]:
        pd.DataFrame(rows).to_csv(t.out/(file+'.csv'),index=False)
    print('Full-data tuning',flush=True)
    chosen,losses = tune(t,all_idx,0,audit,records,LINEAR)
    mode,lam = losses.idxmin()
    pd.DataFrame(audit).to_csv(t.out/'fold_overlap.csv',index=False)
    pd.DataFrame(records).to_csv(t.out/'regularisation_results.csv',index=False)
    x,thresholds = (t.feature_provider or split_features)(t,all_idx,all_idx)
    z,cols,params = prepare(x,t.names,mode,all_idx)
    w = fit(z,t.y,lam)
    equation = 'score(i,j) =\n'+'\n'.join(f'{b:+.17g} * {f}' for f,b in zip(cols,w))
    obj = dict(model=mode,lam=float(lam),feature_ids=t.names,columns=cols,weights=w.tolist(),
        thresholds=thresholds,preprocessing=params,library='1.0',equation=equation,
        transform='Transform valid values by model, fill transformed NaNs with median, subtract mean, divide by scale. Append binary indicators for E03_global, E04_global, F21 equal to zero.',
        representation='global: raw, within: population Z per set, rank: (2*average_rank-n-1)/max(1,n-1) per valid set',
        training_metrics=summarize(z@w,t.y,True))
    (t.out/'final_model.json').write_text(json.dumps(obj,indent=2,allow_nan=False))
    (t.out/'scoring_equation.txt').write_text(equation)
    pd.DataFrame(dict(feature=cols,weight=w)).to_csv(t.out/'final_coefficients.csv',index=False)
    print(pd.DataFrame(comparison).to_string(index=False),mode,lam)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        evaluate(load_trace())
