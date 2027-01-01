import warnings;warnings.filterwarnings('ignore')
from core import *
import json
from sklearn.ensemble import HistGradientBoostingClassifier as HG
from sklearn.metrics import roc_auc_score as auc,average_precision_score as ap
F={};
for c in('rust','lean','bca'):
    M,T,D=load(c);R=pd.read_pickle(f'R_{c}.pkl');n=int(M.u.max())+1;last=int(M.w.max());R=R[R.w<=last-4]
    mm=np.zeros((n,last+2),np.float32);np.add.at(mm,(M.u.values,M.w.values+1),1);mm=mm.cumsum(1)
    oo=np.zeros((n,last+2),np.float32);np.add.at(oo,(T.a.values,T.w.values+1),1);ii=np.zeros((n,last+2),np.float32);np.add.at(ii,(T.b.values,T.w.values+1),1);oo,ii=oo.cumsum(1),ii.cumsum(1)
    T1=T.assign(d=np.minimum(T.a,T.b).astype(np.int64)*n+np.maximum(T.a,T.b)).sort_values('ts').drop_duplicates('d')
    A=np.zeros((n,n),np.float32);cn=np.zeros(len(R),np.float32);R=R.sort_values('w').reset_index(drop=True);by={w:(g.a.values,g.b.values) for w,g in T1.groupby('w')}
    prev=-1
    for w,g in R.groupby('w'):
        for q in range(prev+1,w+1):
            if q in by:a,b=by[q];A[a,b]=1;A[b,a]=1
        prev=w;u=np.unique(np.r_[g.i,g.j]);S=A[u]@A[u].T;pos=np.zeros(n,int);pos[u]=np.arange(len(u));cn[g.index]=S[pos[g.i],pos[g.j]]
    # past shared topic-weeks
    R=R.sort_values(['d','w']);cs=R.groupby('d').co.cumsum()-R.co;R['pc']=cs;R=R.sort_index();R['cn']=cn
    w=R.w.values;f=lambda Z,x,k:Z[x,w+1]-(Z[x,np.maximum(w+1-k,0)] if k else 0)
    B={}
    for nm,Z,k in(('m1',mm,1),('m4',mm,4),('mall',mm,0),('out',oo,0),('in',ii,0)):
        a,b=f(Z,R.i.values,k),f(Z,R.j.values,k);B[nm+'lo']=np.minimum(a,b);B[nm+'hi']=np.maximum(a,b)
    B['ns']=R.groupby(['s','w']).i.transform('size').values;X=pd.DataFrame(B)
    X['cn']=R.cn.values;X['co']=R.co.values;X['inv']=R.inv.values;X['pc']=R.pc.values;F[c]=(X,R.y.values,w,R.i.values,R.j.values,n)
act=[k for k in F['rust'][0] if k not in('cn','co','inv','pc')];sets={'activity':act,'activity + shared topics':act+['co','inv','pc'],'activity + common partners':act+['cn'],'all':act+['cn','co','inv','pc'],'shared topics only':['co','inv','pc']}
out={}
def fit(X,y):return HG(max_iter=150,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=200 if len(y)>5e4 else 60,l2_regularization=1,random_state=0,early_stopping=False).fit(X,y)
for c,(X,y,w,i,j,n) in F.items():
    cut=np.quantile(w,.7);tr=w<=cut-4;te=w>cut;S={}
    for k,v in sets.items():S[k]=fit(X[v][tr],y[tr]).predict_proba(X[v][te])[:,1]
    rs=np.random.RandomState(1);bb={k:[] for k in S};it,jt,yt=i[te],j[te],y[te]
    for _ in range(100):
        q=rs.poisson(1,n);ww=q[it]*q[jt];z=ww>0
        for k in S:bb[k].append(auc(yt[z],S[k][z],sample_weight=ww[z]))
    r={k:[float(auc(yt,S[k])),*np.percentile(bb[k],[2.5,97.5]).tolist(),float(ap(yt,S[k]))] for k in S}
    for a,b in(('activity','activity + shared topics'),('activity + common partners','all')):r['d:'+b]=[float(auc(yt,S[b])-auc(yt,S[a])),*np.percentile(np.array(bb[b])-np.array(bb[a]),[2.5,97.5]).tolist()]
    r['n']=[int(tr.sum()),int(te.sum()),int(yt.sum()),float(yt.mean())];out[c]=r;print(c,{k:np.round(v,3).tolist() for k,v in r.items()})
tf={}
for a in F:
    X,y,*_=F[a];m=fit(X,y)
    for b in F:
        if a!=b:tf[a+'>'+b]=float(auc(F[b][1],m.predict_proba(F[b][0])[:,1]))
out['transfer']=tf;print(tf);json.dump(out,open('pred.json','w'))
