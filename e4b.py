# deviation from protocol, decided on Rust: coarser strata and >7 d as the reference (finer strata left too few comparable pairs)
import warnings;warnings.filterwarnings('ignore')
from core import *
import json,statsmodels.api as sm
D7=7*86400
for c in sys.argv[1:]:
    P=pd.read_pickle(f'P_{c}.pkl');n=int(max(P.i.max(),P.j.max()))+1;q=[5,20,80,300]
    st=pd.factorize((((P.s*20+(P.ts//(365*86400)).astype(int)-48)*5+np.digitize(P.mi,q))*5+np.digitize(P.mj,q))*4+np.digitize(P.k,[2,5,10]))[0]
    y=P.y.values.astype(float);far=(P.gap>D7).values;o={}
    for nm,k in(('<1h',P.gap<3600),('1-24h',(P.gap>=3600)&(P.gap<86400)),('1-7d',(P.gap>=86400)&(P.gap<=D7)),('<=7d',P.gap<=D7)):
        k=k.values;z=k|far;R=P[z];s2=pd.factorize(st[z])[0];f=lambda w:mh(y[z],k[z].astype(float),s2,w)
        ci=boot(f,R,n,100);o[nm]=[int(k.sum()),float(y[k].mean()),float(f(None)),float(ci[0]),float(ci[1])]
    o['far']=[int(far.sum()),float(y[far].mean())];print(c,len(P),int(y.sum()),{k:np.round(v,3).tolist() for k,v in o.items()})
    json.dump(o,open(f'e4b_{c}.json','w'))
