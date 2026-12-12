"""Physics-informed discrete inversion. No 3D cases enter training."""
from study import np, out
from beam import matrices,mass
from scipy.linalg import eigh
import json, torch, pandas as pd
from torch import nn
torch.set_num_threads(2)
locations=np.arange(56.25,950,12.5)
depths=np.arange(.625,2.5,.25)
grid=np.array([(x,d) for x in locations for d in depths])
zones=(grid[:,0]//100).astype(int)
groups=np.eye(10)[zones]

def forward(x,d,remove_mass=True,n=160):
    K,M,k,free=matrices(n)
    K,M=K.copy(),M.copy()
    start=round((x-50)*n/1000)
    assert abs(start-(x-50)*n/1000)<1e-7
    # The first two DOFs belong only to the first element.
    # Use the complete local consistent mass from a single-element model.
    m=matrices(1)[1]
    scale=np.diag([1,1/n,1,1/n])
    local=scale@m@scale/n
    r=1-d/10
    for i in range(start,start+n//10):
        s=slice(2*i,2*i+4)
        K[s,s]-=(1-r**3)*k
        if remove_mass: M[s,s]-=(1-r)*local
    M[n//5,n//5]+=.1*mass
    return np.sqrt(eigh(K[free],M[free],eigvals_only=True,subset_by_index=[0,5]))/(2*np.pi)

def fit(bank,weight,seed):
    torch.manual_seed(seed)
    sig=torch.tensor(bank,dtype=torch.float32)
    y=torch.arange(len(sig)).repeat_interleave(8)
    X=sig[y]+torch.randn(len(y),6)*500
    mu,std=X.mean(0),X.std(0)
    X=(X-mu)/std
    net=nn.Sequential(nn.Linear(6,96),nn.ReLU(),nn.Linear(96,96),nn.ReLU(),nn.Linear(96,len(sig)))
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    # Squared modal mismatch for each candidate, scaled by 1% of reference.
    residual=torch.cdist(X*std+mu,sig).square()/(6*10000**2)
    for epoch in range(60):
        for i in torch.randperm(len(y)).split(256):
            logits=net(X[i])
            loss=nn.functional.cross_entropy(logits,y[i])+weight*(logits.softmax(1)*residual[i]).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(),mu,std

def predict(models,X):
    with torch.no_grad():
        t=torch.tensor(X,dtype=torch.float32)
        p=torch.stack([net((t-mu)/std).softmax(1) for net,mu,std in models]).mean(0).numpy()
    return p@groups

def export(models):
    return [dict(mu=mu.tolist(),sd=sd.tolist(),layers=[dict(w=l.weight.detach().tolist(),b=l.bias.detach().tolist())
            for l in net if isinstance(l,nn.Linear)]) for net,mu,sd in models]

def train_all():
    ref=forward(50,0)
    models={}
    for key,remove in [('stiffness',False),('geometry',True)]:
        bank=np.array([1e6*(1-forward(x,d,remove)/ref) for x,d in grid])
        for label,weight in [(key,0)]+([('physics',1)] if remove else []):
            models[label]=[fit(bank,weight,i) for i in range(3)]
            print('trained',label,flush=True)
    return models

def run(models):
    data={'shapes':np.load(out/'solid_shapes.npy')[1:].tolist(),'zones':zones.tolist(),'models':{k:export(m) for k,m in models.items()}}
    records=[]
    for tag in ('solid','solid_fine'):
        frame=pd.read_csv(out/(tag+'.csv'))
        meta=frame.values[1:,:2]
        assert set(meta[:,0]).isdisjoint(locations) and set(meta[:,1]).isdisjoint(depths)
        f=frame.values[:,2:]
        shifts=1e6*(1-f[1:]/f[0])
        if tag=='solid':
            data.update(ref=f[0].tolist(),cases=frame.values[1:].tolist())
            coarse={tuple(k):v for k,v in zip(meta,shifts)}
            py=np.array([1e6*(1-forward(x,d,n=100)/forward(50,0,n=100)) for x,d in meta])
            print('3D vs beam RMS ppm',np.sqrt(np.mean((shifts-py)**2)))
        else:
            delta=shifts-np.array([coarse[tuple(k)] for k in meta])
            print('refinement RMS and peak ppm',np.sqrt(np.mean(delta**2)),abs(delta).max())
        noise=np.random.default_rng(991).normal(size=(len(meta)*128,6))
        y=np.repeat(meta[:,0]//100,128).astype(int)
        for sigma in (0,500,2000):
            X=np.repeat(shifts,128,axis=0)+sigma*noise
            for name,ensemble in models.items():
                p=predict(ensemble,X)
                truth=np.eye(10)[y]
                correct=(p.argmax(1)==y).reshape(-1,128).mean(1)
                brier=((p-truth)**2).sum(1).reshape(-1,128).mean(1)
                print(tag,sigma,name,round(100*correct.mean(),3),round(brier.mean(),4))
                for (x,d),acc,b in zip(meta,correct,brier):
                    records.append([tag,sigma,name,x,d,acc,b])
                if tag=='solid' and sigma==0:
                    data.setdefault('checks',{})[name]=p[::128].tolist()
    pd.DataFrame(records,columns=['mesh','ppm','model','x_mm','depth_mm','accuracy','brier']).to_csv(out/'solid_scores.csv',index=False)
    Path('demo.html').write_text(Path('demo_template.html').read_text(encoding='utf8').replace('MODEL_DATA',json.dumps(data,separators=(',',':'))),encoding='utf8')

from pathlib import Path
def restore(data):
    models={}
    for name,ensemble in data['models'].items():
        models[name]=[]
        for member in ensemble:
            layers=[]
            for idx,l in enumerate(member['layers']):
                if idx: layers.append(nn.ReLU())
                layer=nn.Linear(len(l['w'][0]),len(l['b']))
                layer.load_state_dict({'weight':torch.tensor(l['w']),'bias':torch.tensor(l['b'])})
                layers.append(layer)
            models[name].append((nn.Sequential(*layers),torch.tensor(member['mu']),torch.tensor(member['sd'])))
    return models

if __name__=='__main__':
    import sys
    if '--replay' in sys.argv:
        raw=Path('demo.html').read_text(encoding='utf8').split('id="weights">')[1].split('</script>')[0]
        run(restore(json.loads(raw)))
    else:
        run(train_all())
