import warnings;warnings.filterwarnings('ignore')
from core import *
import json
from multiprocessing import Pool
def one(a):
    sc,seed=a;rs=np.random.RandomState(seed);n,K,WK=300,10,70;act=rs.lognormal(-.3,1.0,n);I=rs.dirichlet(np.ones(K)*.25,n)
    beta=0 if sc=='activity' else 1.3;delta={'activity':0,'interest':0,'effect':1.0}[sc]
    msgs=[];ties={};TE=[];topics=[];tid=0;last=np.full((n,n),-99)
    sim=I@I.T;sim/=sim.mean();base=act[:,None]*act[None];
    for w in range(WK):
        topics=[t for t in topics if rs.rand()<t[3]]
        for _ in range(35):topics.append((tid,rs.randint(K),rs.lognormal(0,.8),rs.choice([.3,.9],p=[.8,.2])));tid+=1
        L=np.array([t[1] for t in topics]);pop=np.array([t[2] for t in topics]);X=np.zeros((n,len(topics)),bool)
        for u in np.where(rs.rand(n)<1-np.exp(-act))[0]:
            p=pop*(I[u,L]+.01);p/=p.sum();k=min(1+rs.poisson(act[u]),len(topics))
            for q in rs.choice(len(topics),k,replace=False,p=p):
                X[u,q]=1;t0=w*W+345600+rs.randint(W)
                msgs.append((u,0,topics[q][0],t0));
                if rs.rand()<.5:msgs.append((u,0,topics[q][0],min(t0+rs.randint(86400),(w+1)*W+345599)))
        on=X.any(1)
        # tie hazard among pairs both active this week; shared-topic exposure in the previous 4 weeks multiplies it by 1+delta
        ex=(w-last<=4)&(last>=0);h=.004*base*np.exp(beta*np.log(sim+.05))*(1+delta*ex);h=np.minimum(h,.5)*on[:,None]*on[None]
        for i,j in zip(*np.where(np.triu(rs.rand(n,n)<h,1))):
            if (i,j) not in ties:ties[i,j]=w;TE.append((i,j,w*W+345600+W//2,-1,0,0))
        co=(X.astype(int)@X.T.astype(int))>0;last[co]=w
    M=pd.DataFrame(msgs,columns='u s t ts'.split());T=pd.DataFrame(TE,columns='a b ts t s k'.split());M['len']=1
    for q in(M,T):q['w']=((q.ts-345600)//W).astype(int)
    R,N=rows(M,T);y=R.y.values.astype(float);e=(R.co>0).values.astype(float);r=[crude(y,e),mh(y,e,strata(R))]
    # same-topic contrast
    ft={k:v for k,v in ties.items()};P=[];ut={u:np.sort(g.ts.values) for u,g in M.groupby('u')};D=86400;end=M.ts.max()-28*D
    for t,g in M.sort_values('ts').groupby('t'):
        la={}
        for u,ts in zip(g.u.values,g.ts.values):
            if u not in la and ts<end:
                for i,l in la.items():
                    a,b=min(i,u),max(i,u);f=ft.get((a,b),10**6)*W+345600+W//2
                    if f<=ts:continue
                    q=ut[i];z=np.searchsorted(q,ts);
                    if z-np.searchsorted(q,ts-7*D)==0:continue
                    v=ut[u];P.append((ts-l<=7*D,f<=ts+28*D,z-np.searchsorted(q,ts-28*D),np.searchsorted(v,ts)-np.searchsorted(v,ts-28*D),len(la)))
            la[u]=ts
    P=np.array(P,float);s=pd.factorize((np.digitize(P[:,2],[2,4,8,16])*5+np.digitize(P[:,3],[1,3,6,12]))*4+np.digitize(P[:,4],[2,5,10]))[0]
    return sc,r+[mh(P[:,1],P[:,0],s),len(TE),len(P),1-P[:,0].mean()]
if __name__=='__main__':
    with Pool(4) as p:o=p.map(one,[(s,i) for s in('activity','interest','effect') for i in range(20)],2)
    out={}
    for s in('activity','interest','effect'):
        v=np.array([r for q,r in o if q==s]);out[s]=v.tolist();print(s,np.round(v.mean(0),2),np.round(np.percentile(v[:,:3],[2.5,97.5],0),2).tolist())
    json.dump(out,open('sim.json','w'))
