import warnings;warnings.filterwarnings('ignore')
from core import *
import json
c=sys.argv[1];M,T,D=load(c);O={}
def est(R,y,B=100,sel=None):
    e=(R.co>0).values.astype(float);st=strata(R)
    if sel is not None:R,y,e=R[sel],y[sel],e[sel];st=pd.factorize(st[sel])[0]
    a,b=crude(y,e),mh(y,e,st)
    r=[float(a),float(b)]
    if B:
        q=[ (crude(y,e,w),mh(y,e,st,w)) for w in wts(R,B)];q=np.nanpercentile(q,[2.5,97.5],0);r+=q[:,0].tolist()+q[:,1].tolist()
    return r+[int(e.sum()),int(y.sum())]
def wts(R,B):
    rs=np.random.RandomState(1);n=N;i,j=R.i.values,R.j.values
    for _ in range(B):
        q=rs.poisson(1,n).astype(float);yield q[i]*q[j]
# grid
G=[]
for tie,k in(('mention or quote',None),('mention',0),('quote',1)):
    TT=T if k is None else T[T.k==k]
    for H in(1,4,12):
        R,N=rows(M,TT,H=H);y=R.y.values.astype(float);ya=R.y_any.values.astype(float);cen=~(ya>y)
        for nm,yy,sel in(('new topic, in-topic ties count as none',y,None),('new topic, in-topic ties excluded',y,cen),('any topic',ya,None)):
            G.append([tie,H,nm]+est(R,yy,40 if c=='lean' else 60,sel))
        if k is None and H==4:R0=R
O['grid']=G
R=R0;N=int(M.u.max())+1;y=R.y.values.astype(float);e=(R.co>0).values.astype(float);st=strata(R)
O['main']=est(R,y,200);O['risk']=[float(y[e==1].mean()),float(y[e==0].mean())];O['nrow']=len(R);O['ndy']=int(R.d.nunique());O['nu']=int(len(np.unique(np.r_[R.i,R.j])))
def sub(mask,B=100):
    k=mask;s2=pd.factorize(st[k])[0];yy,ee,RR=y[k],e[k],R[k];q=[mh(yy,ee,s2,w) for w in wts(RR,B)];return [int(ee.sum()),int((yy*ee).sum()),float(mh(yy,ee,s2)),*map(float,np.nanpercentile(q,[2.5,97.5]))]
mn=R.mn.replace(np.inf,0).values
O['size']={f'{a}-{b}':sub((e==0)|((mn>=a)&(mn<=b))) for a,b in((2,2),(3,4),(5,8),(9,16),(17,999))}
O['dose']={str(a):sub((e==0)|((R.co>=a)&(R.co<=b)).values) for a,b in((1,1),(2,2),(3,99))}
top=set(M.groupby('u').size().nlargest(max(1,int(.01*N))).index);O['nohub']=sub(~(R.i.isin(top)|R.j.isin(top)).values)
yr=pd.to_datetime((R.w+int((M.ts.min()-345600)//W))*W+345600,unit='s').dt.year.values;O['year']={int(v):sub(yr==v,60) for v in np.unique(yr) if (y[yr==v]*e[yr==v]).sum()>=30}
sz=R.groupby(['s','w']).i.transform('size').values;O['chan']={nm:sub(k) for nm,k in(('small',sz<=45),('mid',(sz>45)&(sz<=435)),('large',sz>435)) if (e[k].sum()>50)}
json.dump(O,open(f'e5_{c}.json','w'));print(c,json.dumps({k:v for k,v in O.items() if k!='grid'}));[print(g[:3],np.round(g[3:9],2)) for g in G]
# E4 sensitivity: where the first tie lands
P=pd.read_pickle(f'P_{c}.pkl');q=[5,20,80,300];s4=pd.factorize((((P.s*20+(P.ts//(365*86400)).astype(int)-48)*5+np.digitize(P.mi,q))*5+np.digitize(P.mj,q))*4+np.digitize(P.k,[2,5,10]))[0]
ya=(P.f<=P.ts+28*86400).values.astype(float);yn=P.y.values.astype(float);near=(P.gap<=7*86400).values.astype(float);o={}
for nm,yy,k in(('none',yn,np.ones(len(P),bool)),('excluded',yn,ya==yn),('any',ya,np.ones(len(P),bool)),('in-topic only',ya-yn,np.ones(len(P),bool))):
    s2=pd.factorize(s4[k])[0];RR=P[k];q_=[mh(yy[k],near[k],s2,w) for w in wts(RR,200)];o[nm]=[float(yy[k][near[k]==1].mean()),float(yy[k][near[k]==0].mean()),float(mh(yy[k],near[k],s2)),*map(float,np.nanpercentile(q_,[2.5,97.5]))]
print('E4s',c,{k:np.round(v,3).tolist() for k,v in o.items()});json.dump(o,open(f'e4s_{c}.json','w'))
