"""Check physical invariants, split integrity and saved headline results."""
from study import np, freq, train, val, test, out
from beam import EI,mass
import pandas as pd

assert len(np.unique(np.r_[train,val,test])) == 31
exact=np.arange(1,7)**2*np.pi/2*np.sqrt(EI/mass)
assert max(abs(freq()/exact-1))<3.5e-5
for p in [0,.5,.1]:
    for z in range(5):
        np.testing.assert_allclose(freq(z,.2,p),freq(9-z,.2,1-p),rtol=1e-7)
assert abs(freq(2,.2,.1)[4]-freq(7,.2,.1)[4])>3
s=pd.read_csv(out/'scores.csv')
assert len(s)==315
g=s[(s.model=='mlp') & (s.condition=='500')]
assert (g.folded==100).all()
assert (g[g.setup=='bare'].accuracy==50).all()
assert np.isclose(g[g.setup=='probe'].accuracy.mean(),100*22399/22400)
t=pd.read_csv(out/'spatial.csv')
a=t[t.model=='mlp'].groupby(['training','offset_mm']).accuracy.mean()
np.testing.assert_allclose(a,[100,87.912,47.455,23.899,98.375,97.996,98.998,57.619],atol=.001)
print('Physics, split and score checks passed.')
