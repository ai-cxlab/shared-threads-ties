import warnings;warnings.filterwarnings('ignore')
from core import *
import json,statsmodels.api as sm
DAY=86400;c=sys.argv[1];M,T,D=load(c);n=int(M.u.max())+1;H=28*DAY;end=M.ts.max()
T=T.assign(d=np.minimum(T.a,T.b).astype(np.int64)*n+np.maximum(T.a,T.b)).sort_values('ts');F=T.drop_duplicates('d').set_index('d')
t0=M.groupby('u').ts.min().values if M.u.nunique()==n else M.groupby('u').ts.min().reindex(range(n)).values
ut={u:g.values for u,g in M.sort_values('ts').groupby('u').ts}
us={k:g.values for k,g in M.sort_values('ts').groupby(['u','s']).ts}
O={u:g.values for u,g in T.groupby('a').ts}
rows=[]
for t,g in M.sort_values('ts').groupby('t'):
    if g.u.nunique()<2:continue
    s=g.s.iloc[0];fi=g.drop_duplicates('u');last={};seen=set()
    for u,ts in zip(g.u.values,g.ts.values):
        if u not in seen:
            k=len(seen)
            for i in seen:
                rows.append((i,u,ts,ts-last[i],t,s,k))
            seen.add(u)
        last[u]=ts
P=pd.DataFrame(rows,columns='i j ts gap t s k'.split());P=P[P.ts+H<end]
P['d']=np.minimum(P.i,P.j).astype(np.int64)*n+np.maximum(P.i,P.j)
f=F.reindex(P.d);P['f']=f.ts.values;P['ft']=f.t.values;P['fa']=f.a.values
P=P[~(P.f<=P.ts)].copy()
def cnt(D_,ks,ts,lo,hi):
    o=np.zeros(len(ts),int)
    for q,(k,x) in enumerate(zip(ks,ts)):
        a=D_.get(k)
        if a is not None:o[q]=np.searchsorted(a,x+hi)-np.searchsorted(a,x+lo)
    return o
# i must have posted in the same channel within 7 days before j arrives (excludes people who left)
P['ia']=cnt(us,list(zip(P.i,P.s)),P.ts.values,-7*DAY,0);P=P[P.ia>0].copy()
P['mi']=cnt(ut,P.i,P.ts.values,-28*DAY,0);P['mj']=cnt(ut,P.j,P.ts.values,-28*DAY,0)
P['oi']=cnt(O,P.i,P.ts.values,-10**10,0);P['oj']=cnt(O,P.j,P.ts.values,-10**10,0)
P['y']=((P.f<=P.ts+H)&(P.ft!=P.t)).astype(int)
P['g']=pd.cut(P.gap/3600,[-1,1,24,168,720,1e9],labels=False)
P.to_pickle(f'P_{c}.pkl')
q=[5,20,80,300];st=pd.factorize(((((P.s*50000+(P.ts//(91*DAY)).astype(int))*5+np.digitize(P.mi,q))*5+np.digitize(P.mj,q))*4+np.digitize(P.ia,[2,5,15]))*4+np.digitize(P.k,[2,5,10]))[0]
print(c,'pairs',len(P),'events',P.y.sum());out={}
y=P.y.values.astype(float)
for g in range(5):
    k=(P.g==g).values;print('  gap',g,k.sum(),'risk %.4f'%y[k].mean(),end=' ')
    if g<4:
        z=k|(P.g==4).values;R=P[z];s2=pd.factorize(st[z])[0];yy=y[z];e=k[z].astype(float);est=mh(yy,e,s2);ci=boot(lambda w:mh(yy,e,s2,w),R,n,100);out[g]=[int(k.sum()),float(est),*map(float,ci)];print('vs >30d MH %.2f'%est,ci.round(2))
    else:out[g]=[int(k.sum()),1,1,1];print()
# E5 direction
Q=P[P.y==1].sort_values('ts').drop_duplicates('d',keep='last').copy();later=(Q.fa==Q.j).values.astype(int);l=np.log1p
ten=lambda u:l((Q.ts.values-t0[u])/DAY)
X=np.c_[np.ones(len(Q)),l(Q.mj)-l(Q.mi),l(Q.oj)-l(Q.oi),ten(Q.j.values)-ten(Q.i.values)]
E5={}
for nm,k in(('all',Q.gap>=0),('<1d',Q.gap<DAY),('>7d',Q.gap>7*DAY)):
    k=k.values;m=sm.Logit(later[k],X[k]).fit(disp=0);rs=np.random.RandomState(1);bb=[]
    iv,jv=Q.i.values[k],Q.j.values[k]
    for _ in range(200):
        r=rs.poisson(1,n);w=r[iv]*r[jv]
        try:bb.append(sm.GLM(later[k],X[k],family=sm.families.Binomial(),freq_weights=w).fit().params[0])
        except Exception:pass
    ci=np.exp(np.percentile(bb,[2.5,97.5]));E5[nm]=[int(k.sum()),float(later[k].mean()),float(np.exp(m.params[0])),*map(float,ci)];print('  dir',nm,E5[nm])
json.dump(dict(gap=out,dir=E5,n=len(P),ev=int(P.y.sum())),open(f'e4_{c}.json','w'))
