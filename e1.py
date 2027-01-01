from core import *
for c in sys.argv[1:]:
    M,T,D=load(c);R,n=rows(M,T);R.to_pickle(f'R_{c}.pkl');y=R.y.values.astype(float);e=(R.co>0).values.astype(float);st=strata(R)
    print(c,'rows',len(R),'dyads',R.d.nunique(),'users',len(np.unique(np.r_[R.i,R.j])),'exposed',e.mean().round(3),'events',int(y.sum()),'exposed ev',int((y*e).sum()))
    print('  risk exp/unexp %.4f %.4f'%(y[e==1].mean(),y[e==0].mean()),' any-topic %.4f'%R.y_any[e==1].mean())
    print('  crude %.2f'%crude(y,e),boot(lambda w:crude(y,e,w),R,n,100).round(2),' MH %.2f'%mh(y,e,st),boot(lambda w:mh(y,e,st,w),R,n,100).round(2))
    x=R.mn.replace(np.inf,0).values
    for lo,hi in((2,2),(3,4),(5,8),(9,16),(17,999)):
        k=(e==0)|((x>=lo)&(x<=hi));s2=pd.factorize(st[k])[0];print('   size',lo,hi,int((e*k).sum()),'MH %.2f'%mh(y[k],e[k],s2))
