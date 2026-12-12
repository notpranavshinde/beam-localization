"""Frozen Python training, cross-solver test, location-cluster bootstrap."""
from study import np, freq, train, net, make_pipeline, StandardScaler, LogisticRegression, out
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist
from scipy.special import softmax
import pandas as pd

def spectrum(x,d,n=160):
    start=(x-50)*n/1000
    assert abs(start-round(start))<1e-8
    return freq(0,d,.1,n=n,offset=round(start))

def read_modal(tag):
    frame=pd.read_csv(out/(tag+'.csv'))
    f=frame.iloc[:,2:].values
    return frame.iloc[1:,:2].values,f[0],1e6*(1-f[1:]/f[0])

def posterior(grid,X):
    # One midpoint per mm, 60 severity midpoints, equal joint prior.
    # Aggregate every likelihood by zone, retaining multimodality.
    results=[]
    for batch in np.array_split(X,54):
        p=softmax(-cdist(batch,grid,'sqeuclidean')/(2*500**2),axis=1)
        px=p.reshape(len(batch),900,60).sum(axis=2)
        results.append(np.add.reduceat(px,[0]+list(range(50,900,100)),axis=1))
    return np.vstack(results)

def run():
    dense=np.arange(56.25,950,12.5)
    ref=spectrum(50,0)
    fitted={}
    for name,locations,reps in [('fixed',np.arange(50,951,100),36),('dense',dense,5)]:
        a=np.array([[1e6*(1-spectrum(x,d)/ref) for d in train] for x in locations])
        X=np.repeat(a.reshape(-1,6),reps,axis=0)
        X+=np.random.default_rng(123).normal(0,500,X.shape)
        y=np.repeat((locations//100).astype(int),len(train)*reps)
        assert X.shape==(5760,6)
        fitted[name]=[net(i).fit(X,y) for i in range(5)]
        if name=='dense':
            fitted['linear']=[make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500)).fit(X,y)]
    curves=CubicSpline(dense,a)(np.arange(50.5,950))
    grid=CubicSpline(train,curves,axis=1)(np.arange(60)*.005+.1025).reshape(-1,6)
    cases,healthy,shifts=read_modal('mapdl')
    check,h2,finer=read_modal('refined')
    assert np.allclose(cases[::10],check)
    assert not set(cases[:,0])&set(dense) and not set(cases[:,1])&set(train)
    assert len(cases)==108 and len(set(cases[:,0]))==36
    pyref=spectrum(50,0,200)
    paired=np.array([1e6*(1-spectrum(x,d,200)/pyref) for x,d in cases])
    print('max refinement ppm',abs(finer-shifts[::10]).max(),'healthy',abs(h2/healthy-1).max()*1e6)
    print('shift rms/max ppm',np.sqrt(np.mean((shifts-paired)**2)),abs(shifts-paired).max())
    print('healthy diff percent',100*(healthy/pyref-1))
    np.savetxt(out/'shift_difference_ppm.csv',shifts-paired,delimiter=',')
    xx=np.repeat(cases[:,0],32)
    yy=(xx//100).astype(int)
    noise=np.random.default_rng(456).normal(0,500,(len(xx),6))
    boot=np.random.default_rng(789).integers(36,size=(10000,36))
    records=[]
    for source,values in [('Python',paired),('ANSYS',shifts)]:
        X=np.repeat(values,32,axis=0)+noise
        methods={key:np.mean([model.predict_proba(X) for model in group],axis=0)
                 for key,group in fitted.items()}
        methods['posterior']=posterior(grid,X)
        for name,p in methods.items():
            assert np.allclose(p.sum(axis=1),1)
            correct=p.argmax(1)==yy
            score=correct.reshape(36,-1).mean(axis=1)
            if name=='fixed': baseline=score
            lo,hi=np.percentile(score[boot].mean(axis=1)*100,[2.5,97.5])
            delta=np.percentile((score-baseline)[boot].mean(axis=1)*100,[2.5,97.5])
            brier=np.sum((p-np.eye(10)[yy])**2,axis=1).mean()
            conf=p.max(axis=1)
            keep=conf>=.9
            print(source,name,'accuracy, CI, delta CI, Brier, coverage, accepted acc, near/far',
                  np.round([100*correct.mean(),lo,hi,*delta,brier,100*keep.mean(),100*correct[keep].mean(),
                            *[100*correct[abs(xx%100-50)==o].mean() for o in (10,35)]],4))
            df=pd.DataFrame(p,columns=['p'+str(i+1) for i in range(10)])
            df['source'],df['method'],df['x_mm'],df['loss']=source,name,xx,np.repeat(cases[:,1],32)
            df['correct'],df['confidence']=correct,conf
            records.append(df)
    pd.concat(records).to_csv(out/'transfer.csv',index=False)

if __name__=='__main__': run()
