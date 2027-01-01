"""Reconstruct the exact oracle and replay candidate-pair search. No GPU or labels."""
import sys,random,csv,itertools,statistics,json,math
from functools import lru_cache
from pathlib import Path
from schedule import validate,MODELS,POOLS,T,sha,check
from legacy.route_a import candidates,brute,search

@lru_cache(None)
def index(n):
    pairs=candidates(n)
    pos=[];neg=[]
    for t in range(1<<n):
        pos.append(sum(1<<j for j,(r,d) in enumerate(pairs) if t&r==r))
        neg.append(sum(1<<j for j,(r,d) in enumerate(pairs) if not t&d))
    return pairs,pos,neg

def solve(n,ask,rule='adaptive',budget=None):
    # Only access an oracle one mask at a time. No labels or pool metadata.
    pairs,pos,neg=index(n)
    live=(1<<len(pairs))-1
    todo=set(range((1<<n)-1))
    trace=[]
    while live:
        j=(live&-live).bit_length()-1
        a,b=pairs[j]
        need=[t for t in sorted(todo) if t&a==a or not t&b]
        if not need:return 'optimal',pairs[j],trace
        if budget is not None and len(trace)>=budget:return 'unknown',None,trace
        def priority(t):
            s=(live&pos[t]).bit_count()
            u=(live&neg[t]).bit_count()
            return min(s,u),s+u
        if 0 in todo:t=0
        elif rule=='ordered':t=need[0]
        elif rule=='adaptive':t=max(need,key=priority)
        elif rule=='endpoints':
            e=(1<<n)-1
            t=next((x for x in [a,e^b] if x in todo),need[0])
        else:raise ValueError(rule)
        z=ask(t)
        trace.append(t);todo.remove(t)
        live &= ~(neg[t] if z else pos[t])
    return 'infeasible',None,trace

def truth(w):
    # Compute universal predicates by subset/superset DP, independent of solve.
    e=len(w)-1;n=e.bit_length()
    rs=list(w);ds=[not w[e^j] for j in range(e+1)]
    for j in range(n):
        b=1<<j
        for i in range(e+1):
            if not (i&b):
                rs[i] &= rs[i|b]
                ds[i] &= ds[i|b]
    valid=[(a,b) for a,b in candidates(n) if rs[a] and ds[b]]
    return valid,rs,ds

def prove(n,w):
    valid,rs,ds=truth(w)
    pair=valid[0] if valid else None
    assert bool(pair)==(not w[0])
    traces={}
    for rule in ['adaptive','ordered','endpoints']:
        state,ans,tr=solve(n,w.__getitem__,rule)
        check(ans==pair and state==('optimal' if valid else 'infeasible'),'Incorrect certificate')
        traces[rule]=tr
    return pair,rs,ds,traces
def test():
    rng=random.Random(42)
    for n in [3,4,5,6,8]:
        e=(1<<n)-1
        inputs=itertools.product([0,1],repeat=7) if n==3 else [[rng.randrange(2) for _ in range(e)] for i in range(40)]
        for pre in inputs:
            w=list(pre)+[1]
            pair,_,_,tr=prove(n,w)
            assert (brute(w) or [None])[0]==pair
            if n==3:
                assert search(n,w.__getitem__)[2]==len(tr['adaptive'])
                for rule in tr:
                    for b in range(8):
                        state,p,tt=solve(n,w.__getitem__,rule,b)
                        assert len(tt)<=b and (state=='unknown' if b<len(tr[rule]) else p==pair)
    print('All 128 n=3 tables plus 160 random n=4,5,6,8 tables passed.')
def top(p):
    return p.index(max(p))

def evaluate(meta,table,tol):
    n=(len(table)-1).bit_length();e=(1<<n)-1
    check(sorted(table)==list(range(e+1)),'Incomplete cube')
    p=[table[k]['p'] for k in range(e+1)]
    c=top(p[e])
    w=[int(top(a)==c and (tol is None or p[e][c]-a[c]<tol)) for a in p]
    pair,rs,ds,tr=prove(n,w)
    one=[1<<i for i in range(n)]
    display,delete=pair or (0,0)
    same=min((i.bit_count() for i in range(1,e+1) if rs[i] and ds[i]),default=None)
    nonmono=any(w[i] and not w[i|k] for k in one for i in range(e+1) if not i&k)
    result=dict(meta,rule='top1' if tol is None else 'top1_drop10',full_choice=c,
        order_bits=''.join(map(str,w)),feasible=int(bool(pair)),nonmonotone=int(nonmono),
        endpoint1=int(any(w[i] and not w[e^i] for i in one)),stable1=int(same==1),
        any_one=int(not w[0] and all(w[1:])),rep1=int(bool(pair) and display.bit_count()==1),
        R=display if pair else '',D=delete if pair else '',size_R=display.bit_count() if pair else '',
        size_D=delete.bit_count() if pair else '',same=same,one_set_extra=(same-display.bit_count()) if pair else '',
        random_block=sum(rs[i] for i in one)/n if not w[0] else 0,
        oracle=e,empty_first=e if not w[0] else 1,**{k:len(v) for k,v in tr.items()})
    if meta['view']=='M6':
        a,b=bool(rs[7]),bool(rs[56]) # 3 text slots, 3 visual slots
        result['mix_state']='background' if w[0] else ('substitute' if a and b else
            'text_only' if a else 'visual_only' if b else 'mixed_required')
    else:result['mix_state']=''
    return result,dict(meta,rule=result['rule'],**tr)

def main(jobs,results,folder):
    rows,probs=validate(jobs,results)
    out=Path(folder);out.mkdir(parents=True,exist_ok=False)
    cubes={};repeats=[];lookup={}
    for r in rows:
        x=probs[r['job_id']]
        for view,k in r['refs']:
            ident=(r['model'],r['videoID'],r['qid'],r['seed'],view)
            if r['rep']:
                repeats.append((r,x,ident,k));continue
            tab=cubes.setdefault(ident,{})
            check(k not in tab,'Double counted subset')
            tab[k]=x
    checks=[]
    for r,x,ident,k in repeats:
        orig=cubes[ident][k]
        checks.append(dict(job_id=r['job_id'],model=r['model'],videoID=r['videoID'],
            top1_same=int(top(orig['p'])==top(x['p'])),l1=sum(abs(a-b) for a,b in zip(orig['p'],x['p']))))
    def write(name,data):
        if not data:return
        with (out/name).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write('repeat.csv',checks)
    details=[]
    with (out/'traces.jsonl').open('w') as fp:
        for (m,v,q,s,f),tab in cubes.items():
            expected=1<<(len(POOLS[f]) if f in POOLS else 3)
            check(len(tab)==expected,'Wrong cube size')
            for tol in [None,.10]:
                d,tr=evaluate(dict(model=m,videoID=v,qid=q,seed=s,view=f),tab,tol)
                details.append(d);print(json.dumps(tr),file=fp)
    write('per_pool.csv',details)
    print('Replayed',len(cubes),'cubes, two rules. Repeat disagreements',sum(1-r['top1_same'] for r in checks))
    primary=[]
    for model in MODELS:
        subset=[d for d in details if d['model']==model and d['view']=='M6' and d['rule']=='top1' and d['seed']==101]
        assert len(subset)==len(set(d['videoID'] for d in subset))>0
        diffs=[d['endpoints']-d['adaptive'] for d in sorted(subset,key=lambda x:x['videoID'])]
        n=len(diffs);mu=sum(diffs)/n
        rng=random.Random(270101)
        means=sorted(sum(rng.choices(diffs,k=n))/n for _ in range(10000))
        p=(1+sum(abs(b-mu)+1e-12>=abs(mu) for b in means))/10001 if len(set(diffs))>1 else 1.
        primary.append(dict(model=model,nvid=n,feasible=sum(x['feasible'] for x in subset),
            q_saved=mu,lo=means[249],hi=means[9749],p_raw=p))
    p1,p2=sorted(primary,key=lambda x:x['p_raw'])
    p1['p_holm']=min(1.,2*p1['p_raw'])
    p2['p_holm']=max(p1['p_holm'],p2['p_raw'])
    write('primary.csv',primary)
    print(primary)
if __name__=='__main__':
    if sys.argv[1:]==['test']:test()
    elif len(sys.argv)==4:main(*sys.argv[1:])
    else:raise SystemExit('python replay.py test  OR  python replay.py jobs.jsonl predictions.jsonl output_dir')
