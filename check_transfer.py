"""Plot location-specific accuracy and verify paired results from stored probabilities."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
root=Path('results')
df=pd.read_csv(root/'transfer.csv')
p=df[['p'+str(i+1) for i in range(10)]].values
assert np.allclose(p.sum(axis=1),1)
assert np.array_equal(p.argmax(1)==df.x_mm.values//100,df.correct)
a=df[df.source=='ANSYS']
b=a.groupby(['method','x_mm']).correct.mean().unstack()*100
assert b.shape==(4,36)
bootstrap=np.random.default_rng(789).integers(36,size=(10000,36))
for left,right in [('dense','fixed'),('posterior','dense')]:
    dif=(b.loc[left]-b.loc[right]).values
    print(left,right,dif.mean(),np.percentile(dif[bootstrap].mean(axis=1),[2.5,97.5]))
assert np.isclose(b.loc['dense'].mean(),98.35069444)
print(a[a.confidence>=.9].groupby('method').correct.agg(['count','sum']))
fig,ax=plt.subplots(figsize=(8.3,2.35))
m=b.loc[['fixed','linear','dense','posterior']].values
im=ax.imshow(m,aspect='auto',vmin=0,vmax=100,cmap='viridis',interpolation='none')
ax.set_yticks(range(4),['Fixed MLP','Dense linear','Dense MLP','Bayesian'])
ax.set_xticks(range(0,36,3),[int(x) for x in b.columns[::3]])
ax.set_xlabel('Damage midpoint from left support (mm)')
for i in range(2,36,4):
    ax.axvline(i-.5,lw=.7,color='white')
fig.colorbar(im,ax=ax,label='Accuracy (%)',ticks=[0,25,50,75,100],pad=.025)
fig.tight_layout()
fig.savefig('figures/transfer.pdf',bbox_inches='tight')
