"""Run with python study.py. All locations use zero-based indices internally."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from beam import freq, np
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix
from scipy.spatial import cKDTree
from pathlib import Path
import csv, time
out=Path('results')
out.mkdir(exist_ok=True)
train=np.arange(10,41,2)/100
val=np.arange(11,40,4)/100
test=np.arange(13,40,4)/100

def bank(p,levels,ratio=.1,n=40,offset=0):
    ref=freq(probe=p,ratio=ratio,n=n)
    x=np.array([[1e6*(1-freq(z,d,p,ratio,n,offset)/ref) for d in levels] for z in range(10)])
    if p in (0,.5) and offset==0:
        assert abs(x-x[::-1]).max()<.1
        x=(x+x[::-1])/2
    return x

def sample(x,sigma=500,reps=32,seed=1):
    # Pair noise across mirror zones to isolate information from random tie breaking.
    noise=np.random.default_rng(seed).normal(size=(5,x.shape[1],reps,x.shape[2]))
    a=x[:,:,None,:]+sigma*np.concatenate([noise,noise[::-1]])
    return a.reshape(-1,x.shape[2]),np.repeat(np.arange(10),x.shape[1]*reps)

def accuracy(pred,y):
    return 100*np.mean(pred==y)

class Library:
    def __init__(self,x):
        self.tree=cKDTree(x.reshape(-1,x.shape[-1]))
        self.size=x.shape[1]
    def predict(self,X):
        return self.tree.query(X)[1]//self.size

def net(seed):
    return make_pipeline(StandardScaler(),MLPClassifier((64,64),batch_size=128,
        learning_rate_init=.003,max_iter=300,tol=.0001,n_iter_no_change=15,random_state=seed))

def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerows(rows)

def run():
    sweep=[['mass_fraction','position','validation_pct']]
    for r in [.025,.05,.10]:
        for p in np.arange(1,11)/20:
            lib=Library(bank(p,train,r))
            X,y=sample(bank(p,val,r),seed=2)
            sweep.append([r,p,accuracy(lib.predict(X),y)])
    save('sweep',sweep)
    r,p,score=max(sweep[1:],key=lambda row:row[-1])
    print('selected',r,p,score,flush=True)
    rows=[['setup','model','seed','condition','accuracy','folded','mae_mm','fit_seconds','epochs']]
    detail=[['setup','zone','loss','rep','truth','prediction','confidence']]
    for name,pos in [('bare',0),('center',.5),('probe',p),('double',-1),('both',-2)]:
        def data(levels,**kw):
            if pos>=0: return bank(pos,levels,r,**kw)
            return np.concatenate([bank(0,levels,r,**kw),bank(0 if pos==-1 else p,levels,r,**kw)],axis=2)
        a=data(train)
        b=data(test)
        X,y=sample(a)
        cases={str(s):sample(b,s,64,3) for s in [0,250,500,1000,2000,5000]}
        cases['fine']=sample(data(test,n=80),500,64,3)
        cases['mild']=sample(data(np.array([.03,.05,.07])),500,64,4)
        for off in [-1,1]:

            def shift(q):
                ref=freq(probe=q,ratio=r)
                return np.array([[1e6*(1-freq(z,d,q,r,offset=off)/ref) for d in test]
                    if 0<=4*z+off<=36 else [np.zeros(6)]*len(test) for z in range(10)])
            g=shift(pos) if pos>=0 else np.concatenate([shift(0),shift(0 if pos==-1 else p)],axis=2)
            xx,yy=sample(g,500,64,5+off)
            keep=(yy!=0 if off<0 else yy!=9)
            cases['shift'+str(off)]=(xx[keep],yy[keep])
        cases['shift']=tuple(np.concatenate([cases['shift-1'][i],cases['shift1'][i]]) for i in range(2))
        del cases['shift-1'],cases['shift1']
        for model,seed in [('library',0),('linear',0)]+[('mlp',i) for i in range(5)]:
            t=time.perf_counter()
            if model=='library': clf=Library(a)
            elif model=='linear': clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500)).fit(X,y)
            else: clf=net(seed).fit(X,y)
            fit=time.perf_counter()-t
            for cond,(xx,yy) in cases.items():
                pred=clf.predict(xx)
                rows.append([name,model,seed,cond,accuracy(pred,yy),accuracy(np.minimum(pred,9-pred),np.minimum(yy,9-yy)),100*np.mean(abs(pred-yy)),fit,clf[-1].n_iter_ if model=='mlp' else 0])
                if cond=='500' and model=='mlp' and seed==0:
                    prob=clf.predict_proba(xx).max(axis=1)
                    np.savetxt(out/(name+'.csv'),confusion_matrix(yy,pred),fmt='%d',delimiter=',')
                    for i,z in enumerate(yy):
                        detail.append([name,z+1,test[i//64%7],i%64,z,pred[i],prob[i]])
            if model=='mlp' and seed==0:
                np.savetxt(out/(name+'_loss.csv'),clf[-1].loss_curve_)
        print(name,rows[-7],flush=True)
        save('scores',rows)
    save('predictions',detail)
    modes=[['modes','model','accuracy']]
    for k in range(1,7):
        a=bank(p,train,r)[:,:,:k]
        X,y=sample(a)
        xx,yy=sample(bank(p,test,r)[:,:,:k],500,64,3)
        for label,clf in [('library',Library(a)),('mlp',net(0).fit(X,y))]:
            modes.append([k,label,accuracy(clf.predict(xx),yy)])
    save('modes',modes)

if __name__=='__main__': run()
