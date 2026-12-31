"""Four planned paired tests. Consumes validated flat result exports, not old v2 records."""
from check_batch import jobs,keys,validate
import numpy as np,sys,json,math
def js(p,q):
    p,q=np.array(p),np.array(q)
    def kl(a,b):
        mask=a>0
        return (a[mask]*np.log2(a[mask]/b[mask])).sum()
    return float((kl(p,(p+q)/2)+kl(q,(p+q)/2))/2)
def measures(row,y):
    p=row['p'];f=p['full']
    gap=js(f,p['block'])-max(js(f,p['single_'+str(i)]) for i in range(3))
    def logp(k):return math.log(max(1e-12,p[k][y]))
    return [gap,logp('v4')-logp('ko')]
def estimate(rs):
    data={}
    for j in jobs:
        if j['batch']!='A' or j['family'] not in 'LS':continue
        row=rs[j['job_id']]
        if row['status']=='ok':
            data[(j['model'],j['qid'],j['family'],j['side'])]=measures(row,keys[j['qid']]['answer_idx'])
    models=['unijev9b','omnijev4b']
    required=[(m,u,v) for m in models for u in 'LS' for v in 'TF']
    qids=sorted(q for q in keys if all((m,q,u,v) in data for m,u,v in required))
    out={'n_complete':len(qids),'missing_ids':sorted(set(keys)-set(qids)),'tests':[]}
    if len(qids)<2:return out
    rng=np.random.default_rng(20270103)
    ix=rng.integers(0,len(qids),size=(10000,len(qids)))
    for m in models:
        a=np.array([[data[m,q,u,v] for u in 'LS' for v in 'TF'] for q in qids])
        for i,label in enumerate(['joint_minus_max_single_JS','log_v4_minus_log_KO']):
            z=a[:,:,i].mean(axis=1);b=z[ix].mean(axis=1);mu=z.mean()
            pv=(1+np.count_nonzero(abs(b-mu)>=abs(mu)-1e-14))/10001
            if np.ptp(z)<1e-14:pv=1.
            out['tests'].append(dict(model=m,metric=label,mean=float(mu),marginal_ci95=np.quantile(b,[.025,.975]).tolist(),
                 descriptive_by_cell=dict(zip(['LT','LF','ST','SF'],map(float,a[:,:,i].mean(axis=0)))),p=float(pv)))
    prev=0.
    for k,d in enumerate(sorted(out['tests'],key=lambda d:d['p'])):
        prev=max(prev,min(1.,d['p']*(4-k)));d['holm']=prev
        d['positive_eligible']=bool(len(qids)>=96 and d['mean']>0 and d['marginal_ci95'][0]>0 and prev<.05)
    return out
if __name__=='__main__':
    r=validate(sys.argv[1]);o=estimate(r)
    with open(sys.argv[2],'w') as f:json.dump(o,f,indent=2)
    print(o['n_complete'],'complete videos')
