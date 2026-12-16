"""Audit the candidate reconstruction, feature distributions and trace overlap."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from master_extraction import OUT, DECISION, patch_uid, set_uid


def reconstruct(unique, obs, coords):
    master = obs.merge(unique, on='patch_uid', how='left', validate='many_to_one',
                       indicator=True, sort=False)
    assert master.pop('_merge').eq('both').all()
    pd.testing.assert_frame_equal(master[obs.columns],obs)
    grouped = master.groupby(DECISION,sort=False)
    assert grouped.ngroups==1000 and grouped.size().eq(20).all()
    assert grouped.selected.sum().eq(1).all()
    assert master.candidate_index.eq(grouped.cumcount()).all()
    features = unique.set_index('patch_uid')
    np.testing.assert_array_equal(features.loc[master.patch_uid].values,master[features.columns].values)

    # Recheck source order and labels independently of the lookup tables.
    raw_keys, raw_sets, raw_unordered = set(), set(), set()
    for (kind,number), block in master.groupby(DECISION[:2]):
        path = Path('data')/f'{kind}_decision_trace_{number}.pkl'
        trace = pickle.loads(path.read_bytes())
        for step, group in block.groupby('step'):
            record = trace[step]
            raw = record['patches']
            keys = tuple(a.tobytes(order='C') for a in raw)
            raw_keys.update(keys)
            raw_sets.add(keys)
            raw_unordered.add(tuple(sorted(keys)))
            ids = [patch_uid(a) for a in raw]
            assert ids==group.patch_uid.tolist()
            assert group.candidate_set_uid.eq(set_uid(ids)).all()
            assert group.unordered_candidate_set_uid.eq(set_uid(sorted(ids))).all()
            assert group.loc[group.selected,'candidate_index'].tolist()==[record['selected_candidate']]
    assert len(raw_keys)==len(unique) and len(raw_sets)==master.candidate_set_uid.nunique()
    assert len(raw_unordered)==master.unordered_candidate_set_uid.nunique()
    assert master.loc[master.selected,'candidate_index'].tolist()==coords.selected_candidate.tolist()
    return master


def quality(unique, master):
    ids = list(unique.columns[1:])
    x = master[ids].to_numpy().reshape(-1,20,len(ids))
    valid = np.isfinite(x)
    counts = valid.sum(axis=1)
    lo = np.where(valid,x,np.inf).min(axis=1)
    hi = np.where(valid,x,-np.inf).max(axis=1)
    decisions = pd.DataFrame({
        'no_variation_pct':100*((counts>0)&(lo==hi)).mean(axis=0),
        'all_undefined_decisions':(counts==0).sum(axis=0),
        'selected_undefined_pct':100*(~np.isfinite(master.loc[master.selected,ids])).mean()
    }, index=ids)
    def report(frame):
        a = frame[ids]
        finite = a.where(np.isfinite(a))
        q = finite.quantile([.01,.25,.75,.99])
        stats = pd.DataFrame(dict(valid_count=finite.count(),nan_count=a.isna().sum(),
            undefined_pct=100*finite.isna().mean(),infinite_count=np.isinf(a).sum(),
            distinct_count=finite.nunique(),minimum=finite.min(),maximum=finite.max(),
            mean=finite.mean(),median=finite.median(),std=finite.std(ddof=0),
            iqr=q.loc[.75]-q.loc[.25],p01=q.loc[.01],p99=q.loc[.99],
            zero_pct=100*a.eq(0).mean())).join(decisions)
        stats['flag_zero_variance'] = stats.distinct_count.eq(1)
        stats['flag_missing'] = stats.undefined_pct>20
        stats['flag_zeros'] = stats.zero_pct>50
        stats['flag_all_undefined_decision'] = stats.all_undefined_decisions>0
        stats['flag_low_variation'] = stats.no_variation_pct>=90
        return stats.rename_axis('feature')
    return report(unique),report(master)


def overlaps(master):
    groups = {f'{kind}_{i}':g for (kind,i),g in master.groupby(DECISION[:2])}
    def shared(column):
        sets = {k:set(v[column]) for k,v in groups.items()}
        return pd.DataFrame({i:{j:len(a&b) for j,b in sets.items()} for i,a in sets.items()})
    result = {name:shared(col) for name,col in [
        ('patch_overlap','patch_uid'),('candidate_set_overlap','candidate_set_uid'),
        ('unordered_candidate_set_overlap','unordered_candidate_set_uid')]}
    choices = {}
    for key,g in groups.items():
        chosen = g[g.selected].copy()
        # Pair repeated occurrences in step order, never a Cartesian product.
        chosen['occurrence'] = chosen.groupby('candidate_set_uid').cumcount()
        choices[key] = chosen.set_index(['candidate_set_uid','occurrence']).candidate_index
    aligned = pd.DataFrame(choices)
    valid = aligned.notna().astype(int)
    denom = valid.T @ valid
    agree = pd.DataFrame({k:aligned.eq(v,axis=0).sum() for k,v in choices.items()})
    assert agree.le(denom).all().all() and agree.equals(agree.T)
    result.update(selection_agreement=agree,selection_denominators=denom,
                  selection_rates=agree/denom.where(denom>0))
    return result


def save(unique,master,coords,q_unique,q_all,matrices,meta):
    for name,frame in [('unique_patch_features',unique),('master_candidate_features',master)]:
        path = OUT/name
        frame.to_csv(path.with_suffix('.csv'),index=False)
        frame.to_parquet(path.with_suffix('.parquet'),index=False)
        pd.testing.assert_frame_equal(frame,pd.read_parquet(path.with_suffix('.parquet')),check_exact=True)
        pd.testing.assert_frame_equal(frame,pd.read_csv(path.with_suffix('.csv'),
                                      float_precision='round_trip'),check_exact=True)
    coords.to_csv(OUT/'selected_coordinates.csv',index=False)
    for name,frame in dict(feature_quality_unique=q_unique,feature_quality_all=q_all,**matrices).items():
        frame.to_csv(OUT/f'{name}.csv')
    meta.update(counts=dict(observations=len(master),decisions=len(coords),patches=len(unique),
                ordered_sets=master.candidate_set_uid.nunique(),
                unordered_sets=master.unordered_candidate_set_uid.nunique()),
                quality='Finite summaries, population SD. Zero and undefined percentages use all rows. '
                'Decision metrics use all 1000 decisions in both reports. One distinct finite value '
                'means no variation. No finite values counted separately. Low variation threshold 90%.',
                agreement='Matched by ordered UID then occurrence in step order. Rates are fractions. '
                'No match yields undefined rate. Coordinates preserve original tuple order.',
                timing='Sum of completed unique feature batch wall times in seconds, excluding checkpoint I/O.')
    (OUT/'feature_config.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
