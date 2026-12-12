"""Follow-up spatial generalization test with equal-sized training sets."""
from study import np, freq, train, test, net, Library, save, accuracy, make_pipeline, StandardScaler, LogisticRegression
from scipy.spatial import cKDTree
import pandas as pd

def spatial(levels,offsets,n,reps,seed,p,sigma=500):
    ref=freq(probe=p,n=n)
    rng=np.random.default_rng(seed)
    X,y,dist=[],[],[]
    for z in range(10):
        for o in offsets:
            if 0<=z*n//10+o<=n-n//10:
                for d in levels:
                    a=1e6*(1-freq(z,d,p,n=n,offset=o)/ref)
                    X.extend(a+sigma*rng.normal(size=(reps,6)))
                    y.extend([z]*reps)
                    dist.extend([abs(o)*1000/n]*reps)
    return np.array(X),np.array(y),np.array(dist)

if __name__=='__main__':
    df=pd.read_csv('results/sweep.csv')
    p=df.loc[df.validation_pct.idxmax(),'position']
    xx,yy,dist=spatial(test,range(-3,4),80,32,77,p)
    rows=[['training','model','seed','offset_mm','accuracy','mae_mm','confidence','wrong_high']]
    for name,steps,reps in [('fixed',[0],28),('varied',[-1,0,1],10)]:
        X,y,_=spatial(train,steps,40,reps,66,p)
        assert len(X)==4480
        A,B,_=spatial(train,steps,40,1,66,p,sigma=0)

        tree=cKDTree(A)
        for model,seed in [('library',0),('linear',0)]+[('mlp',i) for i in range(5)]:
            if model=='library':
                pred=B[tree.query(xx)[1]]
                prob=np.full(len(xx),np.nan)
            else:
                clf=net(seed) if model=='mlp' else make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500))
                clf.fit(X,y)
                pred=clf.predict(xx)
                prob=clf.predict_proba(xx).max(axis=1)
            for d in np.unique(dist):
                m=dist==d
                rows.append([name,model,seed,d,accuracy(pred[m],yy[m]),100*abs(pred[m]-yy[m]).mean(),
                             prob[m].mean(),100*np.mean((prob[m]>=.9)&(pred[m]!=yy[m])) if model!='library' else np.nan])
    save('spatial',rows)
    print(pd.DataFrame(rows[1:],columns=rows[0]).groupby(['training','model','offset_mm']).mean().round(3).to_string())
