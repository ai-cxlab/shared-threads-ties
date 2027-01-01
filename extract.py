import json,glob,os,re,sys,pickle,collections
from multiprocessing import Pool
S=re.compile(r'<span class="user-mention( silent)?" data-user-id="(\d+)">@?([^<]*)</span>( <a [^>]*>said</a>)?')
BQ=re.compile(r'<blockquote>.*?</blockquote>',re.S)
def one(a):
    k,f=a;out=[]
    try:J=json.load(open(f))
    except Exception:return out
    st,tp=f.split('/')[-2:]
    for m in J:
        c=m['content'];q=[];n=[]
        c0=BQ.sub('',c) # mentions inside a quoted block are not acts of the quoting user
        for s,i,nm,said in S.findall(c0):
            (q if said else n if not s else []).append((int(i),nm))
        out.append((k,st,tp[:-5],m['id'],m['timestamp'],m['sender_full_name'],n,q,len(re.sub('<[^>]+>','',c0))))
    return out
if __name__=='__main__':
    ROOT=sys.argv[1] if len(sys.argv)>1 else '.'
    R={'rust':'rust','lean':'lean','bca':'bca'}
    fs=[(k,f) for k,d in R.items() for f in glob.glob(os.path.join(ROOT,d)+'/zulip_json/*/*.json')]
    with Pool(4) as p:X=[r for o in p.imap_unordered(one,fs,200) for r in o]
    import pandas as pd
    d=pd.DataFrame(X,columns='c s t id ts u men quo len'.split()).drop_duplicates(['c','id']);d.to_pickle('raw.pkl')
    for k,g in d.groupby('c'):
        print(k,len(g),g.s.nunique(),g.groupby(['s','t']).ngroups,g.u.nunique(),pd.to_datetime(g.ts.min(),unit='s'),pd.to_datetime(g.ts.max(),unit='s'),g.men.map(bool).mean().round(3),g.quo.map(bool).mean().round(3))
