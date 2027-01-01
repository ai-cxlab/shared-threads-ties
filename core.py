import pickle,numpy as np,pandas as pd,sys
W=604800
def load(c):
    D=pickle.load(open(f'{c}.pkl','rb'));M,T=D['M'],D['T']
    for X in(M,T):X['w']=((X.ts-345600)//W).astype(int)
    w0=M.w.min();M['w']-=w0;T['w']-=w0
    return M,T,D
def rows(M,T,H=4,excl_shared=True,maxw=None):
    """dyad-stream-week risk rows"""
    n=int(M.u.max())+1;last=int(M.w.max())
    lo=np.minimum(T.a,T.b).values.astype(np.int64);hi=np.maximum(T.a,T.b).values;T=T.assign(d=lo*n+hi).sort_values('ts')
    first=T.drop_duplicates('d');fw=dict(zip(first.d,first.w));ft=dict(zip(first.d,first.t));fa=dict(zip(first.d,first.a))
    allT={k:list(zip(g.w,g.t)) for k,g in T.groupby('d')}
    A=M.groupby(['s','w','t','u']).size().reset_index(name='m')
    out=[];cum={}
    for (s,w),g in A.sort_values('w').groupby(['s','w'],sort=False):
        if w+H>last:continue
        us,ui=np.unique(g.u.values,return_inverse=True)
        if len(us)<2:continue
        ts_,ti=np.unique(g.t.values,return_inverse=True);X=np.zeros((len(us),len(ts_)),np.float32);X[ui,ti]=1
        sz=X.sum(0);co=X@X.T;mn=np.full(co.shape,np.inf)
        inv=(X/np.maximum(sz-1,1))@X.T
        i,j=np.triu_indices(len(us),1)
        for r in np.unique(sz)[::-1]:
            if r<2:continue
            c=X[:,sz==r];mn[(c@c.T)>0]=r
        k=X.sum(1);msg=np.bincount(ui,weights=g.m.values)
        d=us[i].astype(np.int64)*n+us[j]
        out.append(np.c_[d,np.full(len(d),s),np.full(len(d),w),co[i,j],mn[i,j],k[i],k[j],msg[i],msg[j],inv[i,j]])
    R=pd.DataFrame(np.vstack(out),columns='d s w co mn ki kj mi mj inv'.split());R[['d','s','w','co']]=R[['d','s','w','co']].astype(np.int64)
    f=R.d.map(fw);R['fw']=f.fillna(10**6).astype(int);R=R[R.fw>R.w].copy()
    R['ft']=R.d.map(ft).fillna(-1).astype(int)
    R['i']=R.d//n;R['j']=R.d%n
    y=(R.fw<=R.w+H).values
    if excl_shared:
        P=M[['u','w','t']].drop_duplicates();key=set(zip(P.u,P.w,P.t))
        ix=np.where(y)[0];ii,jj,ww,tt=R.i.values[ix],R.j.values[ix],R.w.values[ix],R.ft.values[ix]
        bad=np.array([(a,w,t) in key and (b,w,t) in key for a,b,w,t in zip(ii,jj,ww,tt)],bool);y2=y.copy();y2[ix[bad]]=False;R['y_any']=y;y=y2
    R['y']=y.astype(np.int8);return R.reset_index(drop=True),n
bn=lambda x:np.digitize(x,[2,3,5,9])
def strata(R):
    a,b=bn(R.ki),bn(R.kj);lo,hi=np.minimum(a,b),np.maximum(a,b);p,q=np.digitize(R.mi,[3,10,30]),np.digitize(R.mj,[3,10,30]);l2,h2=np.minimum(p,q),np.maximum(p,q)
    return pd.factorize(((R.s*2000+R.w)*25+lo*5+hi)*16+l2*4+h2)[0]
def mh(y,e,st,w=None):
    w=np.ones(len(y)) if w is None else w;K=st.max()+1;b=lambda q:np.bincount(st,weights=q*w,minlength=K)
    a,n1,c,n0=b(y*e),b(e*1.),b(y*(1-e)),b(1.-e);N=n1+n0;ok=N>0
    return (a*n0/np.where(ok,N,1)).sum()/(c*n1/np.where(ok,N,1)).sum()
def crude(y,e,w=None):
    w=np.ones(len(y)) if w is None else w;return ((y*e*w).sum()/(e*w).sum())/((y*(1-e)*w).sum()/((1-e)*w).sum())
def boot(f,R,n,B=200,seed=1):
    rs=np.random.RandomState(seed);v=[]
    i,j=R.i.values,R.j.values
    for _ in range(B):
        q=rs.poisson(1,n).astype(np.float64);v.append(f(q[i]*q[j]))
    return np.nanpercentile(v,[2.5,97.5])
