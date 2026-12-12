"""Verify the 3D benchmark and render its paper figure."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('results')
df=pd.read_csv(out/'solid_scores.csv')
a=df[(df.mesh=='solid')&(df.ppm==500)].pivot(index=['x_mm','depth_mm'],columns='model',values='accuracy')
delta=(a.physics-a.geometry).values.reshape(10,2).mean(1)
print('paired interval',np.percentile(delta[np.random.default_rng(42).integers(10,size=(10000,10))].mean(1)*100,[2.5,97.5]))
print(a.loc[[(470,2),(530,2)]])
assert np.isclose(a.physics.mean(),2326/2560)
for tag,n in [('solid',21),('solid_fine',5)]:
    s=np.load(out/(tag+'_shapes.npy'))
    assert s.shape==(n,6,51) and np.all(np.isfinite(s))
    assert np.all((s[:,:,1:-2]*s[:,:,2:-1]<0).sum(2)==np.arange(6))
    assert abs(s[:,:,[0,-1]]).max()<1e-7
s=np.load(out/'solid_shapes.npy')
fig,axs=plt.subplots(1,2,figsize=(8,2.55),gridspec_kw={'width_ratios':[1,1.4]})
for i,c in [(10,'#bf512f'),(12,'#04766a')]:
    y=s[i,2]
    x=[470,530][i==12]
    axs[0].plot(np.arange(51)*20,y*np.sign(y[3]),color=c,label=str(x)+' mm',ls='--' if i==12 else '-')
axs[0].legend(ncol=2,fontsize=8,frameon=False,loc='lower center')
axs[0].set(xlabel='Span (mm)',ylabel='Mode 3, normalized',ylim=(-1.6,1.1))
for key,c,label in [('stiffness','#6e7a91','Stiffness'),('geometry','#bf512f','Geometry'),('physics','#04766a','Physics')]:
    b=a.xs(2,level=1)[key]
    axs[1].plot(b.index,b*100,'o-',color=c,label=label,ms=4)
axs[1].set(xlabel='Recess center (mm)',ylabel='Accuracy (%)',ylim=(-5,106))
axs[1].legend(frameon=False,fontsize=8,loc='lower left')
for ax in axs:
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
fig.tight_layout()
fig.savefig('figures/solid.pdf',bbox_inches='tight')
