"""Check plans, optionally screen rewrites or check an inference export. No model calls."""
import sys,math,re,unicodedata
from prepare import root,rows,Counter
jobs=rows(root/'jobs.jsonl')
lookup={x['job_id']:x for x in jobs}
keys={r['qid']:r for r in rows(root/'audit_only_keys.jsonl')}
forms=rows(root/'rewrite_template.jsonl')
def norm(x):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',x).casefold()))
def plan():
    assert len(lookup)==len(jobs)==4080 and len(keys)==120 and len(forms)==240
    assert len({r['videoID'] for r in keys.values()})==120
    assert {x['text_id'] for x in forms}=={v[s] for v in keys.values() for s in 'TF'}
    assert Counter(r['batch'] for r in jobs)==dict(A=1920,B=720,C=120,D=960,N=240,R=120)
    for r in jobs:
        assert sorted(r['perm'])==list(range(12)) and r['opt_perm']==keys[r['qid']]['opt_perm']
        assert r['batch'] in 'AN' or keys[r['qid']]['sub30']
    print('Plan OK: 4080 unique inputs, 120 videos, 240 text records.')
def texts(file):
    rs=rows(file);out={r['text_id']:r for r in rs}
    assert len(rs)==len(out)==240
    for f in forms:
        x=out[f['text_id']]
        assert all(x[k]==f[k] for k in ('text_id','qid','option_under_original_order'))
        for k in 'ALSP':
            for field in ([k] if k=='A' else [k+'1',k+'2']):
                assert isinstance(x[field],str)
        for k in 'LSP':
            v=[norm(x[t]) for t in ['A',k+'1',k+'2']]
            if x['qc'][k]=='pass':assert all(v) and len(set(v))==3,(x['text_id'],k)
            else:assert x['qc'][k] and x['qc'][k]!='pending'
        assert x['qc']['A'] and x['qc']['A']!='pending'
        if x['qc']['A']=='pass':assert norm(x['A'])
    print('Surface checks only. QC flags:',Counter((f,q) for x in rs for f,q in x['qc'].items()))
def validate(file):
    rs=rows(file);ids=[r['job_id'] for r in rs];assert len(ids)==len(set(ids)) and set(ids)==set(lookup)
    for r in rs:
        j=lookup[r['job_id']]
        if r['status']!='ok':
            assert r['status'] in ('ineligible','failed') and r['reason'].strip();continue
        p=r['p'];c=r['clusters'];a=r['aux'];d=r['drop']
        assert r['perm']==j['perm'] and r['opt_perm']==j['opt_perm']
        assert len(c)==12 and sorted(set(d))==sorted(d) and set(d)<=set(range(12))
        assert all((i in d)==(k in d) for i in range(12) for k in range(i) if c[i]==c[k])
        g=len(set(c))
        assert len({c[i] for i in d})<=min(max(1,math.floor(.6*g)),max(0,g-2))
        if j['batch']!='N':
            assert a==[j['perm'].index(i) for i in [8,9,10]]
        else:assert a==[]
        required={'full','v4','ko','dm'}
        if j['batch'] in 'ABC':
            required.update(['single_0','single_1','single_2','block','exact_ko','drop_text','pair_01','pair_02','pair_12'])
        if j['batch']=='A':required.update(['static','ii_df','ig_df','random_g','keep_one_target','drop_base_text','replace_neutral'])
        assert required<=set(p),(r['job_id'],required-set(p))
        for name,v in p.items():
            assert len(v)==4 and all(math.isfinite(q) and 0<=q<=1 for q in v) and abs(1-sum(v))<1e-5,(r['job_id'],name)
        if not d:assert max(abs(x-y) for x,y in zip(p['full'],p['v4']))<1e-6
    print('Result rows:',Counter(r['status'] for r in rs))
    return {r['job_id']:r for r in rs}
if __name__=='__main__':
    plan()
    if len(sys.argv)>1:
        if sys.argv[1]=='texts':texts(sys.argv[2])
        elif sys.argv[1]=='results':validate(sys.argv[2])
        else:raise ValueError('use texts or results')
