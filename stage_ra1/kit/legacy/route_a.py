"""Offline evidence-set audit. Python 3.10+, standard library only.

All masks refer to RETAINED subsets, with bit 0/1/2 for target A/B/C.
A removal D is itself a bit mask, so its surviving subset is E ^ D.
Only explicitly logged interventions are evaluated.
"""
from pathlib import Path
import argparse
import csv
from collections import Counter
import hashlib
import random
import itertools
import json
from functools import lru_cache
from statistics import mean

ORDER = ('block','pair_12','pair_02','single_2','pair_01','single_1','single_0','full')
MODELS = ('unijev9b','omnijev4b')

def records(f):
    with f.open(encoding='utf8') as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)

def extract(source):
    keys = {x['qid']:x for x in records(source/'audit_only_keys.jsonl')}
    rows = []
    for r in records(source/'results_flat.jsonl'):
        m,q,b,f,s,pat,o = r['job_id'].split('.')
        if b not in ('A','B','C') or r['status']!='ok':
            continue
        assert o=='0' and r['opt_perm']==keys[q]['opt_perm']
        assert [r['perm'][j] for j in r['aux']]==[8,9,10]
        rows.append(dict(job=r['job_id'],y=keys[q]['answer_idx'],
                         p=[r['p'][k] for k in ORDER]))
    assert len({r['job'] for r in rows})==len(rows)==1824
    rr={r['job_id']:r for r in records(source/'results_flat.jsonl') if r['status']=='ok'}
    for k,x in rr.items():
        m,q,b,f,s,pat,o=k.split('.')
        if b!='C':
            continue
        other=rr[f'{m}.{q}.A.E.{s}.AAA.0']
        assert all(x[t]==other[t] for t in ('perm','opt_perm','aux'))
        assert x['p']['block']==other['p']['block']
    assert len({keys[q]['videoID'] for q in keys})==len(keys)
    return sorted(rows,key=lambda r:r['job'])

def subsets(mask):
    a=mask
    while True:
        yield a
        if not a:
            break
        a=(a-1)&mask

def size(pair):
    return tuple(a.bit_count() for a in pair)

@lru_cache(maxsize=None)
def candidates(n,same=False):
    # smallest displayed set, then fewest deletions, then deterministic mask ID
    pairs=((r,d) for d in range(1,1<<n) for r in subsets(d)
           if r and (not same or r==d))
    return sorted(pairs,key=lambda pair:(*size(pair),*pair))

def search(n, query, *, same=False, budget=None):
    """Stable paired or same-set certificate. Query(E) is already known as 1.
    The oracle exposes one binary response per call. No monotonicity assumed.
    A tie-break makes the solver reproducible, not indicative of uniqueness.
    """
    e=(1<<n)-1
    obs={e:1}
    todo=candidates(n,same)
    while todo:
        r,d=todo[0]
        need=[t for t in range(e+1) if t not in obs and (t&r==r or t&d==0)]
        if not need:
            return 'optimal',(r,d),len(obs)-1
        if budget is not None and len(obs)-1>=budget:
            return 'unknown',None,len(obs)-1
        # Check the empty mask early. Otherwise prefer checks shared by many
        # pairs. The heuristic affects cost only. It never skips verification.
        def priority(t):
            if t==0:
                return (2,0,0)
            pos=sum(t&a==a for a,b in todo)
            neg=sum(t&b==0 for a,b in todo)
            return (1,min(pos,neg),pos+neg)
        t=max(need,key=priority)
        z=query(t)
        assert z in (0,1)
        obs[t]=z
        if z:
            todo=[(a,b) for a,b in todo if t&b]
        else:
            todo=[(a,b) for a,b in todo if t&a!=a]
    return 'infeasible',None,len(obs)-1

def brute(w,stable=True,same=False):
    e=len(w)-1
    def valid(r,d):
        if stable:
            return all(w[r|x] for x in subsets(e^r)) and not any(w[x] for x in subsets(e^d))
        return w[r] and not w[e^d]
    return [p for p in candidates(e.bit_length(),same) if valid(*p)]

def test_solver():
    for bits in itertools.product((0,1),repeat=7):
        w=bits+(1,)
        for same in (False,True):
            solutions=brute(w,same=same)
            gold=solutions[0] if solutions else None
            state,pair,used=search(3,w.__getitem__,same=same)
            assert pair==gold and (state=='infeasible')==bool(w[0]) and used<=7
            for b in range(8):
                state,pair,k=search(3,w.__getitem__,same=same,budget=b)
                assert k<=b and (state=='unknown' if b<used else pair==gold)
    print('Passed all 128 binary top-1 response tables, both solver modes, budgets 0-7.')

def top(p):
    assert len(p)==4 and min(p)>=0 and abs(sum(p)-1)<1e-6
    assert p.count(max(p))==1
    return p.index(max(p))

def maskstr(i):
    return ''.join(c for j,c in enumerate('ABC') if (1<<j)&i)

def analyse(x,common,tol):
    m,q,b,f,s,pat,o=x['job'].split('.')
    p=x['p']
    y=x['y']
    c=top(p[7])
    v=[top(t) for t in p]
    w=[int(t==c and (tol is None or p[7][c]-p[k][c]<tol)) for k,t in enumerate(v)]
    stable=brute(w)
    state,pair,calls=search(3,w.__getitem__)
    assert pair==(stable[0] if stable else None)
    same=brute(w,same=True)
    orig=brute(w,stable=False,same=True)
    same_k=same[0][0].bit_count() if same else 0
    legacy=orig[0][0].bit_count() if orig else 0
    assert bool(pair)==bool(same)==(not w[0])
    r,d=pair or (0,0)
    equiv=['%s/%s'%(maskstr(a),maskstr(z)) for a,z in stable if size((a,z))==size((r,d))]
    # Baseline: use the whole target block as D and select a random single R.
    valid_single=sum((i,7) in stable for i in (1,2,4))
    xtrap=not w[0] and all(w[t] for t in (3,5,6))
    n1=sum(w[t] for t in (1,2,4))
    nm=any(w[i] and not w[j] for i in range(8) for j in range(8) if i&j==i)
    return dict(job=x['job'],model=m,qid=q,batch=b,family=f,side=s,
                ls_common=int(b=='A' and q in common and f in ('L','S')),
                rule='top1' if tol is None else 'top1_and_drop_lt_10pp',
                bits=''.join(map(str,w)),choice_ids=''.join(map(str,v)),state=state,
                pattern=('any_one' if n1==3 else 'any_two' if not n1 else 'mixed_singletons') if xtrap else 'other',
                all_preserved=int(all(w)),nonmonotone=int(nm),
                rep=maskstr(r),delete=maskstr(d),opt_pairs=' '.join(equiv),
                display=r.bit_count() or '',removal=d.bit_count() or '',
                min_same=same_k or '',min_same_endpoint=legacy or '',
                single_random_block=valid_single/3,queries=calls,
                queries_block_first=1 if w[0] else 7,
                full_gold=p[7][y],block_gold=p[0][y],
                block_gold_delta=p[0][y]-p[7][y],
                chosen_D_gold_delta=p[7^d][y]-p[7][y] if d else '',
                full_correct=int(c==y),block_correct=int(v[0]==y))

def dump(path,rows):
    with path.open('w',newline='',encoding='utf8') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def summary(name,r):
    solved=[x for x in r if x['state']=='optimal']
    return dict(model=r[0]['model'],rule=r[0]['rule'],subset=name,
          videos=len({x['qid'] for x in r}),inputs=len(r),
          feasible=len(solved),infeasible=len(r)-len(solved),
          invariant=sum(x['all_preserved'] for x in r),
          nonmonotone=sum(x['nonmonotone'] for x in r),
          any_one=sum(x['pattern']=='any_one' for x in r),
          any_two=sum(x['pattern']=='any_two' for x in r),
          mixed_singletons=sum(x['pattern']=='mixed_singletons' for x in r),
          single_same_endpoint=sum(x['min_same_endpoint']==1 for x in r),
          single_same_stable=sum(x['min_same']==1 for x in r),
          single_rep_stable=sum(x['display']==1 for x in r),
          shorter_display=sum(x['display']<x['min_same'] for x in solved),
          smaller_deletion_than_block=sum(x['removal']<3 for x in solved),
          random_rep_with_block_expected_count=round(sum(x['single_random_block'] for x in r),3),
          queries_adaptive=round(mean(x['queries'] for x in r),4),
          queries_block_first=round(mean(x['queries_block_first'] for x in r),4),
          queries_adaptive_feasible=round(mean(x['queries'] for x in solved),4) if solved else '')

def matched_contrast(ms):
    e={(x['qid'],x['side']):x for x in ms if x['batch']=='A' and x['family']=='E'}
    c={(x['qid'],x['side']):x for x in ms if x['batch']=='C'}
    qs=sorted({q for q,s in c})
    assert len(qs)==28 and len(c)==56
    assert all(c[k]['block_gold']==e[k]['block_gold'] for k in c)
    def nm(x):
        return x['nonmonotone']
    def short(x):
        return int(x['min_same_endpoint']==1)
    def stable(x):
        return int(x['min_same']==1)
    def lost(x):
        return int(short(x) and not stable(x))
    for name,func in [('nonmonotone',nm),('one_endpoint',short),('one_stable',stable),
                      ('one_endpoint_but_no_stable_single',lost)]:
        delta=[mean(func(c[q,s])-func(e[q,s]) for s in 'FT') for q in qs]
        rand=random.Random(101)
        boot=sorted(sum(rand.choices(delta,k=len(qs)))/len(qs) for _ in range(10000))
        same=[k for k in c if e[k]['choice_ids'][-1]==c[k]['choice_ids'][-1]]
        yield dict(model=ms[0]['model'],rule=ms[0]['rule'],metric=name,nvid=len(qs),pairs=len(c),
                   exact=sum(func(e[k]) for k in c),contrast=sum(func(c[k]) for k in c),
                   diff=round(mean(delta),6),lo=round(boot[249],6),hi=round(boot[9749],6),
                   full_top1_same_n=len(same),same_exact=sum(func(e[k]) for k in same),
                   same_contrast=sum(func(c[k]) for k in same))

def run(rows,out):
    out.mkdir(exist_ok=True,parents=True)
    idx={tuple(x['job'].split('.')[:5]):x for x in rows if x['job'].split('.')[2]=='A'}
    common={q for _,q,*_ in idx if all((m,q,'A',f,s) in idx for m in MODELS for f in 'LS' for s in 'FT')}
    assert len(common)==49 and len(idx)==1232
    details=[analyse(x,common,t) for t in (None,.10) for x in rows]
    dump(out/'per_input.csv',details)
    stats=[]
    paired=[]
    contrasts=[]
    for m in MODELS:
        for rule in ['top1','top1_and_drop_lt_10pp']:
            ms=[x for x in details if x['model']==m and x['rule']==rule]
            contrasts.extend(matched_contrast(ms))
            ls=[x for x in ms if x['ls_common']]
            assert len(ls)==196
            stat=summary('A_LS_common',ls)
            print(stat)
            stats.append(stat)
            for f in 'ELSP':
                stats.append(summary('A_'+f,[x for x in ms if x['batch']=='A' and x['family']==f]))
            for b in ('B','C'):
                stats.append(summary(b,[x for x in ms if x['batch']==b]))
            pairs={(x['qid'],x['family'],x['side']):x for x in ls}
            for q,f in itertools.product(sorted(common),'LS'):
                F,T=(pairs[q,f,s] for s in 'FT')
                assert F['block_gold']==T['block_gold']
                both=F['pattern']==T['pattern']=='any_one'
                a,b=F['block_gold_delta'],T['block_gold_delta']
                paired.append(dict(model=m,rule=rule,qid=q,family=f,
                    both_any_one=int(both),delta_F=a,delta_T=b,
                    opposite=int(a>0>b),opposite_gt_5pp=int(a>.05 and b<-.05)))
    dump(out/'summary.csv',stats)
    dump(out/'paired.csv',paired)
    dump(out/'matched_conflict.csv',contrasts)
    for m in MODELS:
        rpt=[x for x in paired if x['model']==m and x['rule']=='top1' and x['both_any_one']]
        print(m, 'both strict / opposite / opposite >5 pp:',
              len(rpt),sum(x['opposite'] for x in rpt),sum(x['opposite_gt_5pp'] for x in rpt))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--nd',type=Path,help='Original ND-1 folder, for independent extraction and comparison')
    ap.add_argument('--out',type=Path,default=Path('rerun'))
    args=ap.parse_args()
    src=Path(__file__).resolve().parent/'subset_predictions.jsonl'
    test_solver()
    if args.nd:
        rows=extract(args.nd)
        if src.exists():
            assert rows==list(records(src))
            print('Original ND-1 inputs match compact copy.')
        else:
            with src.open('x',encoding='utf8') as fp:
                for x in rows:
                    print(json.dumps(x,separators=(',',':')),file=fp)
    else:
        rows=list(records(src))
    print('Input SHA256',hashlib.sha256(src.read_bytes()).hexdigest())
    run(rows,args.out)
