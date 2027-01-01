"""RA1. Python 3.10+. No network, weights, inference, or secrets."""
from pathlib import Path
import csv,json,hashlib,itertools,math,sys
from collections import Counter

ROOT=Path(__file__).resolve().parent
MODELS=('unijev9b','omnijev4b')
V=['v0','v1','i0','i1','i2']
T=[f't{k}' for k in range(6)]
SLOTS=V+T
POOLS={'T6':T,'M6':T[:3]+['i0','i2','v1'],'X8':T[:5]+['i0','i2','v1']}
def sha(a):
    return hashlib.sha256(a.encode()).hexdigest()
def readcsv(p):
    with open(p,encoding='utf-8-sig',newline='') as fp:
        return list(csv.DictReader(fp))
def read(p):
    with open(p,encoding='utf8') as fp:
        for row in fp:
            if row.strip():yield json.loads(row)
def line(a):
    return json.dumps(a,ensure_ascii=False,separators=(',',':'),sort_keys=True)
def check(ok,msg):
    if not ok:raise ValueError(msg)
def selected(path):
    template=readcsv(ROOT/'inputs/screen.csv')
    rows=readcsv(path)
    prev={r['videoID'] for r in readcsv(ROOT/'inputs/previous.csv')}
    sig=lambda r:(r['rank'],r['videoID'])
    check(list(map(sig,rows))==list(map(sig,template)) and len(rows)==62,'Rank/ID list changed')
    ids=[r['videoID'] for r in rows]
    check(len(set(ids))==62 and not prev.intersection(ids),'Historical overlap or duplicate')
    check(ids==sorted(ids,key=lambda v:sha('RA1/video/'+v)),'Candidate ordering changed')
    valid=[]
    for row in rows:
        flags=[row[k] for k in ('prior_clear','media_ok','srt6_ok','fits_both')]
        check(all(a in ('0','1') for a in flags),'Set 0/1 screening fields for '+row['videoID'])
        if all(a=='1' for a in flags):
            check(row['qid'].strip() and row['qid']==row['qid'].strip(),'Missing qid')
            valid.append(row)
        else:check(row['reason'].strip(),'Missing reason at '+row['videoID'])
    check(valid and len({x['qid'] for x in valid})==len(valid),'Empty or duplicate qid')
    return valid[:60]
def kept(E,mask):
    return [v for i,v in enumerate(E) if mask>>i&1]
def survivors(E,mask):
    return (set(SLOTS)-set(E))|set(kept(E,mask))
def canonical(order,slots):
    return [s for s in order if s in slots]
def produce(selected):
    # The first stream is a manifest of physical calls. References map study masks onto calls.
    for model in MODELS:
        for j,r in enumerate(selected):
            v,q=r['videoID'],r['qid']
            opt=sorted(range(4),key=lambda i:sha(f'RA1/opt/{q}/{i}'))
            for seed in ([101,202] if j<12 else [101]):
                order=sorted(SLOTS,key=lambda s:sha(f'RA1/seg/{v}/{seed}/{s}'))
                views=['T6','M6']+(['X8'] if seed==101 and j<12 else [])
                unique={}
                for view in views:
                    E=POOLS[view]
                    for k in range(1<<len(E)):
                        ss=canonical(order,survivors(E,k))
                        key=tuple(ss)
                        unique.setdefault(key,[]).append([view,k])
                for ss,refs in unique.items():
                    yield dict(model=model,videoID=v,qid=q,seed=seed,opt_perm=opt,
                               items=list(ss),refs=refs,stage='natural',rep=0)
                if j<6 and seed==101:
                    for rep in (1,2):
                        for view,k in [('M6',63),('T6',0),('M6',0),('M6',33)]:
                            yield dict(model=model,videoID=v,qid=q,seed=seed,opt_perm=opt,
                                       items=canonical(order,survivors(POOLS[view],k)),refs=[[view,k]],
                                       stage='repeat',rep=rep)
        for item in read(ROOT/'inputs/control28.jsonl'):
            v,q=item['videoID'],item['qid']
            E=['a','b','c']
            order=sorted(V+T[:3]+E,key=lambda s:sha(f'RA1/seg/{v}/101/{s}'))
            unique={}
            for txt,img in itertools.product('TFN',repeat=2):
                for k in range(8):
                    ss=canonical(order,set(V+T[:3]+kept(E,k)))
                    vals=[s+txt if s in 'ab' else s+img if s=='c' else s for s in ss]
                    unique.setdefault(tuple(vals),[]).append(['C'+txt+img,k])
            check(len(unique)==40,'Control key collision')
            for ss,refs in unique.items():
                yield dict(model=model,videoID=v,qid=q,seed=101,opt_perm=item['opt_perm'],
                           items=list(ss),refs=refs,stage='control',rep=0)
def jobs(sel):
    seen=set()
    for r in produce(sel):
        # Include the stage, replicate, order and option IDs. Preserve in meta.json on disk.
        jid=sha('RA1/'+line(r))[:24]
        check(jid not in seen,'Duplicate job')
        seen.add(jid)
        yield dict(job_id=jid,**r)
def counts(n):
    return dict(natural=n*240+min(n,12)*576,control=2240,repeat=min(n,6)*16)
def plan(a,b):
    sel=selected(a)
    c=Counter()
    with open(b,'x',encoding='utf8') as out:
        for r in jobs(sel):
            c[r['stage']]+=1
            print(line(r),file=out)
    check(c==counts(len(sel)),str(c))
    print('Eligible selected',len(sel),'predictions',sum(c.values()),dict(c))
    print('jobs SHA256',hashlib.sha256(Path(b).read_bytes()).hexdigest())
def validate(a,b,allow_bad=False):
    manifest=list(read(a))
    d={x['job_id']:x for x in manifest}
    check(len(d)==len(manifest) and len(d)>0,'Bad manifest, empty or duplicate')
    out={};bad=[]; flat=[];ties=0; tc=Counter()
    for x in read(b):
        k=x['job_id']
        check(k in d and k not in out,'Unknown or duplicate job '+k)
        r=d[k]
        check(all(x[t]==r[t] for t in ('model','videoID','qid','seed','opt_perm','items','rep')),'Misalignment '+k)
        out[k]=x
        if x['status']!='ok':
            check(x['status'] in ('failed','ineligible') and x.get('reason'),'Missing reason '+k)
            bad.append(k);continue
        p=x['p']
        check(isinstance(p,list) and len(p)==4 and all(type(z) in (int,float) and math.isfinite(z) and 0<=z<=1 for z in p)
              and abs(sum(p)-1)<1e-5,'Bad p '+k)
        check(type(x['ms']) in (int,float) and math.isfinite(x['ms']) and x['ms']>0,'Bad latency '+k)
        check(isinstance(x['input_sha256'],str) and len(x['input_sha256'])==64 and
              set(x['input_sha256'])<=set('0123456789abcdef'),'Invalid input signature '+k)
        check(x['truncated'] is False and x['fallback'] is False,'Truncated or fallback '+k)
        if max(p)-min(p)<1e-9:flat.append(k)
        ties+=p.count(max(p))>1
        tc[r['stage']]+=1
    missing=set(d)-set(out)
    print('Scheduled',len(d),'ok by stage',dict(tc),'missing',len(missing),'bad',len(bad),'uniform',len(flat),'top ties',ties)
    if flat:print('Inspect raw logits for uniform outputs:',flat[:5])
    check(not missing and (allow_bad or not bad),'Unresolved jobs e.g. '+str((sorted(missing)+bad)[:5]))
    seen={}
    for r in manifest:
        z=out[r['job_id']]
        if z['status']!='ok':continue
        key=(r['model'],r['videoID'],r['seed'],tuple(r['items']),tuple(r['opt_perm']))
        sig=z['input_sha256']
        check(seen.setdefault(key,sig)==sig,'Inconsistent repeat fingerprint')
    return manifest,out
if __name__=='__main__':
    if len(sys.argv)!=4 or sys.argv[1] not in ('plan','check'):
        sys.exit('python schedule.py plan screened.csv jobs.jsonl  OR  python schedule.py check jobs.jsonl predictions.jsonl')
    (plan if sys.argv[1]=='plan' else validate)(*sys.argv[2:])
