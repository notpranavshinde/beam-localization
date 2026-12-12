"""Same-case classical comparisons. No test-case tuning or training on solids."""
from physics import np, pd, torch, forward, grid, zones, out, groups
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

def wolves(loss,seed):
    """Discrete GWO adaptation. Archive best three distinct grid points per observation."""
    rng=np.random.default_rng(seed)
    rows=np.arange(len(loss))[:,None]
    positions=rng.random((len(loss),24,2))
    scale=np.array([71,7])
    archive=np.full(loss.shape,np.inf)
    for a in np.linspace(2,0,30):
        ix=np.rint(positions*scale).astype(int)
        ids=ix[:,:,0]*8+ix[:,:,1]
        archive[rows,ids]=loss[rows,ids]
        elite=np.argpartition(archive,2,axis=1)[:,:3]
        leaders=np.stack((elite//8,elite%8),axis=2)/scale
        nxt=np.zeros_like(positions)
        for leader in leaders.transpose(1,0,2):
            l=leader[:,None,:]
            A=a*(2*rng.random(positions.shape)-1)
            C=2*rng.random(positions.shape)
            nxt+=l-A*abs(C*l-positions)
        positions=np.clip(nxt/3,0,1)
    return archive.argmin(1)

def run():
    ref=forward(50,0)
    bank=np.array([1e6*(1-forward(x,d)/ref) for x,d in grid])
    samples=[]
    for seed in range(3):
        torch.manual_seed(seed)
        X=torch.tensor(bank,dtype=torch.float32).repeat_interleave(8,dim=0)+500*torch.randn(len(bank)*8,6)
        samples.append(X.numpy())
    y=zones.repeat(8)
    models={'RBF SVM': [make_pipeline(StandardScaler(),SVC(C=10)).fit(X,y) for X in samples],
            'Random forest':[RandomForestClassifier(n_estimators=200,random_state=i,n_jobs=2).fit(X,y) for i,X in enumerate(samples)]}
    data=pd.read_csv(out/'solid.csv').values
    cases=data[1:,:2]
    clean=1e6*(1-data[1:,2:]/data[0,2:])
    noise=np.random.default_rng(991).normal(size=(len(cases)*128,6))
    truth=(cases[:,0]//100).astype(int)
    rows=[]
    for sigma in (0,500,2000):
        reps=128 if sigma else 1
        xx=clean.repeat(reps,axis=0)+sigma*noise[:len(clean)*reps]
        loss=cdist(xx,bank,'sqeuclidean')
        best=loss.argmin(1)
        def vote(v): return np.eye(10)[np.asarray(v)].sum(0).argmax(1)
        pred={name:vote([m.predict(xx) for m in ensemble]) for name,ensemble in models.items()}
        pred['Template']=zones[best]
        pred['Bayesian']=(softmax(-loss/(2*500**2),axis=1)@groups).argmax(1)
        w=[wolves(loss,k) for k in range(3)]
        pred['Grey wolf']=vote([zones[v] for v in w])
        print('GWO exact optimum fraction',sigma,np.mean(np.array(w)==best))
        for method,labels in pred.items():
            scores=(labels.reshape(-1,reps)==truth[:,None]).mean(1)
            rows.extend([[method,sigma,x,d,s] for (x,d),s in zip(cases,scores)])
    new=pd.DataFrame(rows,columns=['model','ppm','x_mm','depth_mm','accuracy'])
    neural=pd.read_csv(out/'solid_scores.csv').query("mesh=='solid'")
    df=pd.concat([new,neural[new.columns]],ignore_index=True)
    df.to_csv(out/'comparison.csv',index=False)
    print(df.pivot_table(index='model',columns='ppm',values='accuracy').mul(100).round(3))
    per=df[df.ppm==500].pivot_table(index='x_mm',columns='model',values='accuracy')
    draws=np.random.default_rng(42).integers(10,size=(10000,10))
    dif=(per.physics.values[:,None]-per.values)[draws].mean(1)*100
    ci=pd.DataFrame(np.percentile(dif,[2.5,97.5],axis=0).T,index=per.columns,columns=['low','high'])
    ci['gain']=dif.mean(0)*0+(per.physics.mean()-per.mean())*100
    print(ci.round(3))
    ci.to_csv(out/'comparison_ci.csv')
if __name__=='__main__': run()
