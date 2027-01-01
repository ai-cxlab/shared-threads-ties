# fixed-margin permutation: within each stream-week, shuffle user x topic keeping users' topic counts and thread sizes
from core import *
import json
from multiprocessing import Pool
def curve(L,rs,steps):
    n=len(L)
    for _ in range(steps):
        a,b=rs.randint(n),rs.randint(n)
        if a==b:continue
        x,y=L[a]-L[b],L[b]-L[a]
        if not x or not y:continue
        p=list(x|y);rs.shuffle(p);k=len(x);s=L[a]&L[b];L[a]=s|set(p[:k]);L[b]=s|set(p[k:])
    return L
def job(a):
    seed,items,B=a;rs=np.random.RandomState(seed);num=np.zeros(B);den=np.zeros(B)
    for L0,us,pairs in items:
        L=[set(x) for x in L0]
        curve(L,rs,8*len(L))
        for b in range(B):
            curve(L,rs,3*len(L))
            for i,j,y in pairs:
                if not L[i].isdisjoint(L[j]):den[b]+=1;num[b]+=y
    return num,den
if __name__=='__main__':
    c=sys.argv[1];B=int(sys.argv[2]);M,T,D=load(c);R=pd.read_pickle(f'R_{c}.pkl')
    A=M[['s','w','t','u']].drop_duplicates();G={k:g for k,g in A.groupby(['s','w'])};items=[]
    ev=R.groupby(['s','w']).y.sum()
    for k,r in R.groupby(['s','w']):
        g=G[k];us=np.unique(g.u);ix={u:q for q,u in enumerate(us)};L=[set() for _ in us]
        for u,t in zip(g.u,g.t):L[ix[u]].add(t)
        items.append((L,us,[(ix[a],ix[b],int(y)) for a,b,y in zip(r.i,r.j,r.y)]))
    items.sort(key=lambda z:-len(z[2]));parts=[(q,items[q::16],B) for q in range(16)]
    with Pool(4) as p:o=p.map(job,parts,1)
    num=sum(a for a,_ in o);den=sum(b for _,b in o);e=R.co>0;ob=R.y[e].mean();r=num/den
    res=dict(obs=float(ob),perm=float(r.mean()),lo=float(np.percentile(r,2.5)),hi=float(np.percentile(r,97.5)),ratio=float(ob/r.mean()),p=float((1+(r>=ob).sum())/(1+B)),nexp=int(e.sum()),nexp_perm=float(den.mean()),events=int(R.y[e].sum()),events_perm=float(num.mean()),draws=r.tolist())
    json.dump(res,open(f'e3_{c}.json','w'));print(c,{k:round(v,4) for k,v in res.items() if k!='draws'})
