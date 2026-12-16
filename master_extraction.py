"""Reproducible, resumable extraction from trusted AFM trace pickles."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from importlib.metadata import version
import json
import pickle
import platform
import time

import numpy as np
import pandas as pd
from patch_policy import features

OUT = Path('results')
DECISION = ['trace_type', 'trace_id', 'step']
FROZEN = {
    'patch_policy/features.py': '37502565de90ad69b874dd6d64ceefe6db6f091f79cc3f2d8dd8c7d0fe522baa',
    'feature_definitions.csv': '78a9032023e1f8d8de6e0afa8accb9d12799d338a3d90e60c379b316f98376f2',
}


def patch_uid(a):
    header = json.dumps([a.dtype.str, a.shape], separators=(',', ':')).encode('ascii')
    return sha256(header + b'\0' + a.tobytes(order='C')).hexdigest()


def set_uid(ids):
    return sha256(b''.join(bytes.fromhex(i) for i in ids)).hexdigest()


def identify():
    OUT.mkdir(exist_ok=True)
    for name, digest in FROZEN.items():
        if sha256(Path(name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != digest:
            raise ValueError(f'{name} differs from frozen library v1.0')
    rows, positions, matrices, files = [], [], {}, {}
    paths = sorted(Path('data').glob('*_decision_trace_*.pkl'))
    assert [p.stem for p in paths] == [f'{t}_decision_trace_{i}'
            for t,n in [('gpt',3),('simulated',7)] for i in range(n)]
    for path in paths:
        kind, _, _, number = path.stem.split('_')
        raw = path.read_bytes()
        files[path.name] = sha256(raw).hexdigest()
        trace = pickle.loads(raw)
        assert sorted(trace) == list(range(100))
        for step, rec in sorted(trace.items()):
            key = (kind, int(number), step)
            patches = rec['patches']
            choice = rec['selected_candidate']
            assert len(patches)==20 and 0 <= choice < 20
            assert np.array_equal(rec['selected_patch'], patches[choice])
            ids = []
            for a in patches:
                assert a.shape==(20,20) and a.dtype==np.float32 and np.isfinite(a).all()
                uid = patch_uid(a)
                assert matrices.setdefault(uid,a).tobytes()==a.tobytes()
                ids.append(uid)
            ordered, unordered = set_uid(ids), set_uid(sorted(ids))
            rows.extend((*key,i,i==choice,u,ordered,unordered) for i,u in enumerate(ids))
            positions.append((*key,choice,*rec['position']))
    obs = pd.DataFrame(rows,columns=DECISION+['candidate_index','selected','patch_uid',
                                             'candidate_set_uid','unordered_candidate_set_uid'])
    coords = pd.DataFrame(positions,columns=DECISION+['selected_candidate','position_0','position_1'])
    assert len(coords)==1000 and len(obs)==20000 and len(matrices)==3865
    assert obs.candidate_set_uid.nunique()==200
    assert obs.iloc[:2000].patch_uid.tolist()==obs.iloc[2000:4000].patch_uid.tolist()
    return matrices, obs, coords, files


def extract(matrices, obs, files, batch=50):
    ids = pd.read_csv('feature_definitions.csv').id.tolist()
    assert len(set(ids))==len(ids)==95
    training = obs[(obs.trace_type=='gpt') & obs.trace_id.isin([0,1])].patch_uid.unique()
    assert features.fit_thresholds(matrices[u] for u in training)==features.DEFAULT.thresholds
    meta = dict(library_version='1.0', sha256_lf=FROZEN, input_sha256=files,
                parameters=asdict(features.DEFAULT), feature_ids=ids,
                threshold_provenance=dict(training='GPT 0 and 1, all candidates, exact deduplication',
                    unique_patches=len(training), pooled_percentiles=[20,80], method='linear',
                    fold_refit_ids=[i for i in ids if i.endswith('_global')]),
                patch_uid='SHA256(compact ASCII JSON [dtype.str,shape] + NUL + C-order raw bytes)',
                set_uid='SHA256(concatenated 32-byte patch digests, sorted with multiplicity for unordered)',
                software={'python':platform.python_version(), **{p:version(p) for p in
                    ('numpy','pandas','scipy','scikit-image','matplotlib','pyarrow','nbformat')}})
    token = sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    checkpoint = OUT/'.checkpoints'/token
    checkpoint.mkdir(parents=True,exist_ok=True)
    values, seconds = {}, 0.
    for path in sorted(checkpoint.glob('*.json')):
        saved = json.loads(path.read_text())
        assert not values.keys() & saved['rows'].keys()
        values.update(saved['rows'])
        seconds += saved['seconds']
    pending = sorted(matrices.keys()-values.keys())
    print('Cached',len(values),'remaining',len(pending),flush=True)
    for start in range(0,len(pending),batch):
        t = time.perf_counter()
        block = {}
        for uid in pending[start:start+batch]:
            row = features.extract_features(matrices[uid],features.DEFAULT)
            assert row.keys()==set(ids)
            block[uid] = [None if np.isnan(row[i]) else float(row[i]) for i in ids]
        elapsed = time.perf_counter()-t
        path = checkpoint/f'{len(values):05d}.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(seconds=elapsed,rows=block),allow_nan=False))
        tmp.replace(path)
        seconds += elapsed
        values.update(block)
        if len(values)%500==0:
            print(len(values),flush=True)
    assert values.keys()==matrices.keys()
    meta.update(extraction_seconds=seconds, checkpoint_id=token)
    table = pd.DataFrame.from_dict(values,orient='index',columns=ids,dtype=float)
    return table.sort_index().rename_axis('patch_uid').reset_index(), meta


if __name__=='__main__':
    matrices, obs, coords, files = identify()
    print(extract(matrices,obs,files)[1]['extraction_seconds'])
