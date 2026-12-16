"""Independent trace experiments. Run python -m scripts.batch_scoring from repository root."""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import scoring as sc
from .scoring_metrics import summarize

BASE = Path('results/scoring')
ORIGINAL = BASE/'gpt_0'
TRACES = [f'{kind}_{i}' for kind,n in [('gpt',3),('simulated',7)] for i in range(n)]
MODELS = ['uniform','single','index',*sc.LINEAR,'nested']
METRICS = ['top_1','top_2','top_3','top_5','mrr','pairwise','mean_rank','median_rank','log_loss']


def read(folder,name):
    return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')


def cached_features(t,train,active):
    # No labels, scores or model fits enter the cache. Use all matrices for transformation only.
    digest = hashlib.sha256(t.raw.tobytes())
    digest.update(np.sort(train).tobytes())
    digest.update(repr(sc.features.DEFAULT).encode())
    digest.update(Path('features.py').read_bytes())
    folder = t.out.parent/'.morphology'
    folder.mkdir(exist_ok=True)
    file = folder/(digest.hexdigest()+'.npz')
    fields = [f'E{i:02}_global' for i in (*range(1,11),13,14,15,16)]
    if not set(fields).issubset(t.names):
        return sc.split_features(t,train,active)
    cols = [t.names.index(f) for f in fields]
    if file.exists():
        with np.load(file) as data:
            x = t.X.copy()
            x[:,:,cols] = data['values']
            return x,tuple(data['thresholds'].tolist())
    x,th = sc.split_features(t,train,np.arange(len(t.y)))
    tmp = file.with_suffix(f'.{os.getpid()}.npz')
    np.savez(tmp,values=x[:,:,cols],thresholds=th)
    tmp.replace(file)
    return x,th


def partitions(t, saved=None):
    idx = np.arange(len(t.y))
    frame = t.meta.iloc[::20][['trace_type','trace_id','step','candidate_set_uid',
                               'unordered_candidate_set_uid']].reset_index(drop=True)
    if saved is not None:
        source = pd.read_csv(saved)
        mapping = source.groupby('unordered_candidate_set_uid').fold
        assert mapping.nunique().eq(1).all()
        frame['fold'] = frame.unordered_candidate_set_uid.map(mapping.first())
    else:
        frame['fold'] = 0
        for k,(_,test) in enumerate(sc.split(idx,t.groups,5,42),1):
            frame.loc[test,'fold'] = k
    assert set(frame.fold)==set(range(1,6))
    original = read(ORIGINAL,'out_of_fold_predictions').groupby('unordered_candidate_set_uid').fold.first()
    known = frame.unordered_candidate_set_uid.map(original)
    assert (known.isna() | known.eq(frame.fold)).all()
    splits = []
    for k in range(1,6):
        train,test = idx[frame.fold!=k],idx[frame.fold==k]
        splits.append((train,test))
        for j,(_,va) in enumerate(sc.split(train,t.groups,4,91+k),1):
            frame.loc[va,f'inner_outer_{k}'] = j
    for j,(_,va) in enumerate(sc.split(idx,t.groups,4,91),1):
        frame.loc[va,'inner_final'] = j
    if saved is not None:
        subset = source[(source.trace_type==frame.trace_type[0]) & (source.trace_id==frame.trace_id[0])]
        for col in frame.filter(regex='^inner'):
            np.testing.assert_equal(subset.sort_values('step')[col].to_numpy(),frame[col].to_numpy())
    frame.to_csv(t.out/'fold_assignments.csv',index=False)
    return splits


def experiment(trace, dataset='amplitude2', columns=None, source=None, saved=None):
    kind,num = trace.split('_')
    out = BASE/dataset/trace
    t = sc.load_trace(kind,int(num),columns=columns,source=source,output=out)
    if dataset=='amplitude2':
        assert t.X.shape==(100,20,95)
    t.feature_provider = cached_features
    parts = partitions(t,saved)
    with threadpool_limits(limits=1):
        sc.evaluate(t,parts)
    (out/'fixed_complete.json').write_text(json.dumps(t.names))
    return t

def inner_losses(tuning, outer):
    block = tuning[(tuning.outer==outer) & tuning.model.isin(sc.LINEAR)]
    assert len(block)==4*len(sc.LINEAR)*len(sc.GRID)
    keys = [block.model,block.lam]
    return (block.log_loss*block.n).groupby(keys).sum()/block.n.groupby(keys).sum()


def complete(t):
    """Select from the already trained fixed models using only inner validation losses."""
    out = t.out
    tuning = read(out,'regularisation_results')
    oof = read(out,'out_of_fold_predictions')
    perf = read(out,'fold_performance').query("model!='nested'").copy()
    coef = read(out,'fold_coefficients').query("model!='nested'").copy()
    comparison = read(out,'model_comparison').query("model!='nested'").copy()
    assert oof.patch_uid.tolist()==t.meta.patch_uid.tolist()
    assert np.array_equal(oof.selected,t.meta.selected)
    if out.name=='gpt_0' and out.parent.name=='amplitude2':
        original = read(ORIGINAL,'model_comparison').set_index('model')
        np.testing.assert_allclose(comparison.set_index('model').loc[original.index,METRICS],
                                   original[METRICS],atol=1e-8,rtol=1e-7)
        assert np.array_equal(oof.fold,read(ORIGINAL,'out_of_fold_predictions').fold)
    fits, coefs = [perf], [coef]
    for k in range(1,6):
        mode,lam = inner_losses(tuning,k).idxmin()
        mask = oof.fold==k
        oof.loc[mask,'nested_representation'] = mode
        for suffix in ('score','probability','rank'):
            oof.loc[mask,'nested_'+suffix] = oof.loc[mask,mode+'_'+suffix]
        for table,dest in [(perf,fits),(coef,coefs)]:
            picked = table[(table.fold==k)&(table.model==mode)].copy()
            assert len(picked)>0 and np.allclose(picked.lam,lam)
            dest.append(picked.assign(model='nested',representation=mode))
    scores = oof.nested_score.to_numpy().reshape(t.y.size,-1)
    comparison.loc[len(comparison)] = dict(model='nested',scope='out_of_fold',
                                            **summarize(scores,t.y,True))
    for model in MODELS:
        s = oof[model+'_score'].to_numpy().reshape(t.y.size,-1)
        for key,v in summarize(s,t.y,model!='single').items():
            np.testing.assert_allclose(comparison.set_index('model').loc[model,key],v)
    for name,table in [('model_comparison',comparison),('fold_performance',pd.concat(fits)),
                       ('fold_coefficients',pd.concat(coefs)),('out_of_fold_predictions',oof)]:
        table.to_csv(out/(name+'.csv'),index=False)
    losses = inner_losses(tuning,0)
    selected,lam = losses.idxmin()
    auto = json.loads((out/'final_model.json').read_text())
    assert auto['model']==selected and auto['lam']==lam
    idx = np.arange(len(t.y))
    x,th = t.feature_provider(t,idx,idx)
    assert np.allclose(th,auto['thresholds'])
    final,training = [],[]
    for mode in sc.LINEAR:
        strength = float(losses.loc[mode].idxmin())
        z,names,params = sc.prepare(x,t.names,mode,idx)
        w = sc.fit(z,t.y,strength)
        obj = dict(auto,model=mode,lam=strength,columns=names,preprocessing=params,
                   weights=w.tolist(),training_metrics=summarize(z@w,t.y,True),
                   equation='score(i,j) =\n'+'\n'.join(f'{b:+.17g} * {f}' for f,b in zip(names,w)))
        if mode==selected:
            np.testing.assert_allclose(w,auto['weights'],atol=1e-8)
            obj = auto
        (out/f'final_{mode}_model.json').write_text(json.dumps(obj,indent=2,allow_nan=False))
        for label in ([mode,'nested'] if mode==selected else [mode]):
            training.append(dict(model=label,representation=mode,scope='full_data_training',
                                 lam=strength,**obj['training_metrics']))
            final.extend(dict(model=label,representation=mode,feature=f,weight=b,lam=strength)
                         for f,b in zip(names,obj['weights']))
    (out/'final_equation.txt').write_text(auto['equation'])
    pd.DataFrame(final).to_csv(out/'all_final_coefficients.csv',index=False)
    pd.DataFrame(training).to_csv(out/'training_performance.csv',index=False)
    (out/'completed.json').write_text(json.dumps(dict(columns=t.names,models=MODELS)))


def run_trace(trace,dataset='amplitude2',columns=None,source=None,saved=None):
    out = BASE/dataset/trace
    kind,num = trace.split('_')
    done = out/'fixed_complete.json'
    if done.exists():
        t = sc.load_trace(kind,int(num),columns=columns,source=source,output=out)
        if json.loads(done.read_text())!=t.names:
            raise ValueError('Different feature columns require a distinct dataset label')
        t.feature_provider = cached_features
        if saved is not None:
            previous = read(out,'fold_assignments')
            check = pd.read_csv(saved)
            check = check[(check.trace_type==kind)&(check.trace_id==int(num))].sort_values('step')
            pd.testing.assert_frame_equal(previous,check[previous.columns].reset_index(drop=True),check_dtype=False)
        if (out/'completed.json').exists():
            return
    else:
        t = experiment(trace,dataset,columns,source,saved)
    with threadpool_limits(limits=1):
        complete(t)

def collect(dataset='amplitude2'):
    root = BASE/dataset
    dest = root/'summary'
    dest.mkdir(exist_ok=True)
    def combine(name,output=None):
        blocks = []
        for trace in TRACES:
            df = read(root/trace,name)
            kind,num = trace.split('_')
            blocks.append(df.assign(trace=trace,trace_type=kind,trace_id=int(num)))
        joined = pd.concat(blocks,ignore_index=True)
        joined.to_csv(dest/((output or 'all_'+name)+'.csv'),index=False)
        return joined
    results = combine('model_comparison','all_trace_model_comparison')
    full = combine('training_performance')
    combine('fold_coefficients')
    combine('all_final_coefficients','all_final_coefficients')
    singles = combine('single_feature_scores')
    predictions = combine('out_of_fold_predictions')
    assignments = combine('fold_assignments')
    combine('fold_overlap')
    combine('fold_performance')
    assert assignments.groupby('unordered_candidate_set_uid').fold.nunique().max()==1
    assert len(assignments)==1000 and len(predictions)==20000 and len(results)==70
    assert predictions.groupby(['trace','step']).selected.sum().eq(1).all()
    for metric in METRICS:
        table = results.pivot(index='trace',columns='model',values=metric).loc[TRACES,MODELS]
        table.to_csv(dest/(metric.replace('top_','top')+'_comparison.csv'))
    rows = []
    for trace in TRACES:
        a = results[results.trace==trace].set_index('model')
        top = a.top_1.idxmax()
        final = full[(full.trace==trace)&(full.model=='nested')].iloc[0]
        rule = singles[singles.trace==trace].sort_values(['pairwise','top_1'],ascending=False).iloc[0]
        rows.append(dict(trace=trace,trace_type=final.trace_type,trace_id=final.trace_id,
            scope='descriptive_post_hoc_top1_winner',top1_model=top,
            pairwise_model=a.pairwise.idxmax(),log_loss_model=a.log_loss.idxmin(),
            highest_pairwise=a.pairwise.max(),lowest_log_loss=a.log_loss.min(),
            **a.loc[top,METRICS].to_dict(),final_representation=final.representation,
            final_regularisation=final.lam,best_feature=rule.feature,direction=rule.rule,
            **{'nested_'+m:a.loc['nested',m] for m in METRICS}))
    pd.DataFrame(rows).to_csv(dest/'best_models.csv',index=False)
    results[results.model=='nested'].to_csv(dest/'nested_primary.csv',index=False)
    return dest

def figures(dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    labels = [s.replace('simulated_','Sim ').replace('gpt_','GPT ') for s in TRACES]
    models = ['Uniform','Single','Position','Global','Within','Rank','Nested']
    def save(fig,name):
        fig.savefig(dest/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    def table(name):
        return read(dest,name+'_comparison').set_index('trace').loc[TRACES,MODELS]
    for num,(name,title) in enumerate([('top1','Top-1 accuracy'),('top3','Top-3 accuracy'),
            ('pairwise','Pairwise accuracy'),('mean_rank','Mean rank of recorded choice')],1):
        a = table(name).values
        rank = name=='mean_rank'
        fig,ax = plt.subplots(figsize=(9,6),layout='constrained')
        im = ax.imshow(a,aspect='auto',cmap='viridis_r' if rank else 'viridis',
                       vmin=1 if rank else 0,vmax=max(11,a.max()) if rank else 1)
        ax.set_xticks(range(len(models)),models)
        ax.set_yticks(range(10),labels)
        ax.get_xticklabels()[-1].set_fontweight('bold')
        ax.tick_params(length=0,pad=8)
        ax.set_title(title+'  ·  out of fold',loc='left',pad=16,weight='bold')
        for (i,j),v in np.ndenumerate(a):
            color = im.cmap(im.norm(v))
            ink = '#11172a' if np.dot(color[:3],[.21,.72,.07])>.55 else 'white'
            ax.text(j,i,format(v,'.2f' if rank else '.1%'),ha='center',va='center',color=ink)
        ax.axvline(5.5,color='white',linewidth=2)
        save(fig,f'fig{num}_{name}')

    fig,ax = plt.subplots(figsize=(12,5),layout='constrained')
    xs = np.arange(10)
    for offset,k,color in [(-.25,1,'#21395f'),(0,3,'#127d81'),(.25,5,'#d78436')]:
        ax.bar(xs+offset,table('top'+str(k)).nested,width=.24,color=color,label=f'Top {k}')
        ax.axhline(k/20,color=color,ls='--',lw=1.2)
    ax.set_xticks(xs,labels)
    ax.set_ylim(0,1.15)
    ax.set_yticks(np.arange(0,1.01,.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title('Nested linear accuracy  ·  dashed lines show uniform choice',loc='left',weight='bold')
    ax.legend(ncol=3,loc='upper left',frameon=False)
    save(fig,'fig5_nested_accuracy')

    chosen = read(dest,'all_out_of_fold_predictions').query('selected')
    fig,axes = plt.subplots(2,5,figsize=(14,6),sharex=True,sharey=True,layout='constrained')
    for ax,trace,label in zip(axes.flat,TRACES,labels):
        ax.hist(chosen[chosen.trace==trace].nested_rank,bins=np.arange(.5,21),color='#197d82')
        ax.axhline(5,color='#b14519',ls='--')
        ax.set_xticks([1,5,10,15,20])
        ax.set_title(label)
    fig.supxlabel('Rank of recorded candidate')
    fig.supylabel('Decisions')
    fig.suptitle('Nested linear choices  ·  dashed line at five decisions per rank',weight='bold')
    save(fig,'fig6_ranks')

    train = read(dest,'all_training_performance').query("model=='nested'").set_index('trace')
    fig,axes = plt.subplots(1,2,figsize=(12,6),layout='constrained',sharey=True)
    for ax,k in zip(axes,[1,3]):
        u = train.loc[TRACES,'top_'+str(k)]
        v = table('top'+str(k)).nested
        ax.hlines(xs,u,v,color='#a3afbf',lw=3)
        ax.scatter(u,xs,c='#c96a21',label='Full-data training',s=55)
        ax.scatter(v,xs,c='#15598a',label='Out of fold',s=45,marker='D')
        ax.set_yticks(xs,labels)
        ax.set_xlim(0,1.02)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(f'Top-{k} accuracy')
        ax.grid(axis='x',alpha=.2)
    axes[0].invert_yaxis()
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.06),ncol=2)
    fig.suptitle('Nested linear performance by trace',weight='bold')
    save(fig,'fig7_training_oof')

    coef = read(dest,'all_final_coefficients').query("model=='rank'")
    grid = coef.pivot(index='feature',columns='trace',values='weight').loc[coef.feature.unique(),TRACES]
    lim = abs(grid.values).max()
    fig,ax = plt.subplots(figsize=(9,21),layout='constrained')
    im = ax.imshow(grid,cmap='RdBu',aspect='auto',vmin=-lim,vmax=lim)
    ax.set_yticks(range(len(grid)),grid.index,fontsize=8)
    ax.set_xticks(xs,labels,rotation=35,ha='left')
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for i in range(1,len(grid)):
        if grid.index[i][0]!=grid.index[i-1][0]:
            ax.axhline(i-.5,color='#182638',lw=1)
    ax.set_title('Signed-rank coefficients  ·  full-data fits',loc='left',weight='bold',pad=15)
    fig.colorbar(im,ax=ax,shrink=.4,aspect=35,label='Regularised coefficient')
    save(fig,'fig8_rank_weights')


def run_batch(dataset='amplitude2',columns=None,source=None,saved=None):
    """Use a new label per input dataset. Pass all_fold_assignments.csv to replay splits."""
    if Path(dataset).name!=dataset or dataset in ('','.','..') or dataset in TRACES:
        raise ValueError('Provide a separate dataset directory name')
    for trace in TRACES:
        run_trace(trace,dataset,columns,source,saved)
    dest = collect(dataset)
    figures(dest)
    return dest


if __name__=='__main__':
    run_batch()
