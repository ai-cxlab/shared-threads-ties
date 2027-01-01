import pandas as pd,numpy as np,re,pickle,collections
d=pd.read_pickle('raw.pkl')
B=re.compile(r'\bbot\b|\bBot\b|:bot:|[Nn]otifications|^GitHub|triagebot|^mr_rustbot$|^NBot$|^bors$|^Zulip|\bRSS\b|Travis CI|webhook')
for c,g in d.groupby('c'):
    names=set(g.u);bots={n for n in names if B.search(n)}
    id2=collections.defaultdict(collections.Counter)
    for col in('men','quo'):
        for L in g[col]:
            for i,n in L:id2[i][n]+=1
    m={}
    for i,cn in id2.items():
        k=[n for n,_ in cn.most_common() if n in names]
        if k:m[i]=k[0]
    tot=sum(sum(x.values()) for x in id2.values());hit=sum(sum(x.values()) for i,x in id2.items() if i in m)
    h=g[~g.u.isin(bots)].sort_values(['ts','id']);U={n:k for k,n in enumerate(sorted(set(h.u)))}
    S={n:k for k,n in enumerate(sorted(set(h.s)))};tk=pd.factorize(h.s+'/'+h.t)[0]
    M=pd.DataFrame(dict(u=h.u.map(U).values,s=h.s.map(S).values,t=tk,ts=h.ts.values,len=h.len.values)).reset_index(drop=True)
    T=[]
    for r,(men,quo,u,t,s,ts) in enumerate(zip(h.men,h.quo,M.u,M.t,M.s,M.ts)):
        for kind,L in((0,men),(1,quo)):
            for i,_ in L:
                n=m.get(i)
                if n in U and U[n]!=u:T.append((u,U[n],ts,t,s,kind))
    T=pd.DataFrame(T,columns='a b ts t s k'.split())
    pickle.dump(dict(M=M,T=T,streams=S,nbot=len(bots),hit=hit/tot),open(c+'.pkl','wb'))
    p=set(map(tuple,np.sort(T[['a','b']].values,1)))
    print(c,'msgs',len(M),'users',len(U),'topics',M.t.nunique(),'streams',len(S),'tie events',len(T),'dyads tied',len(p),'match',round(hit/tot,3))
