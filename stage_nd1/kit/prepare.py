"""Build a scheduling manifest only. No video inference. Python 3.10+, standard library."""
import csv,json,itertools,random,sys,re,hashlib,collections
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
def js(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in Path(p).open() if x.strip()]
def write(name,data):
    (root/name).write_text(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in data))
def permute(i,o):
    p=list(range(12));random.Random([101,202,303][o]*100003+i*97).shuffle(p);return p
def main(data,repo):
    pool=js(data); assert len(pool)==len({x['videoID'] for x in pool})==120
    sub={x['question_id'] for x in js(repo/'data/v2_sub30_confirm.json')};assert len(sub)==30
    models=['unijev9b','omnijev4b']
    anchors={};old=[]
    for m in models:
        rec=rows(repo/('results/v2_main_'+m+'.jsonl'))
        for c in ['false_echo','true_echo','false_echo_newstyle','true_echo_newstyle','false_double','true_double']:
            picked=[r for r in rec if r['order_id']=='shared_0' and r['condition']==c]
            assert len(picked)==len(set(r['question_id'] for r in picked))==(30 if 'double' in c else 120)
            n=0
            for r in picked:
                if 'double' in c:continue
                g=[v for sid,v in zip(r['orig_segment_ids'],r['clusters_visible']) if sid.startswith('aux_txt_')]
                n+=int(len(g)==3 and len(set(g))==1 and r['clusters_visible'].count(g[0])==3)
                key=r['question_id']
                a={k:r[k] for k in ('videoID','is_sub30','perm','opt_perm','answer_idx','decoy_idx')}
                assert a==anchors.setdefault(key,a)
            old.append(dict(model=m,condition=c,n=len(picked),exact_triple=n if 'double' not in c else None))
    write('v2_inventory.jsonl',old)
    jobs=[]; texts=[];keys=[]; control=[]
    for i,item in enumerate(pool):
        q=item['question_id'];a=anchors[q]; sub30=q in sub
        assert a['videoID']==item['videoID'] and sub30==a['is_sub30'] and a['perm']==permute(i,0)
        assert a['opt_perm'][a['answer_idx']]==ord(item['answer'])-65
        assert sorted(a['opt_perm'])==list(range(4)) and a['answer_idx']!=a['decoy_idx']
        sides=['T','F'];random.Random(99171+i).shuffle(sides)
        lookup={}
        for j,side in enumerate(sides):
            target=a['answer_idx' if side=='T' else 'decoy_idx']
            token=hashlib.sha256((q+'-'+str(j)).encode()).hexdigest()[:14]
            lookup[side]=token
            texts.append(dict(text_id=token,qid=q,option_under_original_order=a['opt_perm'][target],A='',L1='',L2='',S1='',S2='',P1='',P2=''))
        keys.append(dict(qid=q,index=i,videoID=item['videoID'],sub30=sub30,opt_perm=a['opt_perm'],answer_idx=a['answer_idx'],decoy_idx=a['decoy_idx'],**lookup))
        def add(batch,family,side,pattern,order=0):
            for m in models:
                jid='.'.join([m,q,batch,family,side,pattern,str(order)])
                jobs.append(dict(job_id=jid,batch=batch,model=m,qid=q,index=i,family=family,side=side,pattern=pattern,order_id='shared_'+str(order),perm=permute(i,order),opt_perm=a['opt_perm'],index_base=0))
        for side in ['T','F']:
            for fam in 'ELSP':
                add('A',fam,side,'AAA' if fam=='E' else 'ABC')
                if sub30:
                    for o in [1,2]:add('D',fam,side,'AAA' if fam=='E' else 'ABC',o)
                    if fam!='E':
                        for patt in ['BBB','CCC']:add('B',fam,side,patt)
            if sub30:
                add('C','contrast',side,'AAX')
                add('R','legacy',side,'echo')
        add('N','subtitle','U','retrieved')
    random.Random(30521).shuffle(texts)
    write('rewrite_template.jsonl',texts);write('audit_only_keys.jsonl',keys)
    order='RABCDN';jobs.sort(key=lambda r:(r['model'],r['index'],order.index(r['batch']),r['family'],r['pattern'],r['side'],r['order_id']))
    write('jobs.jsonl',jobs)
    counts=Counter(x['batch'] for x in jobs)
    assert counts==dict(A=1920,B=720,C=120,D=960,N=240,R=120) and len({x['job_id'] for x in jobs})==4080
    print(counts)
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
