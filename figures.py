from study import np, freq, out
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
figs=Path('figures')
figs.mkdir(exist_ok=True)
navy,green,red,grey='#143452','#008578','#ce542c','#657485'
plt.rcParams.update({'font.size':10,'text.color':navy,'axes.labelcolor':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bbc7d1','xtick.color':grey,'ytick.color':grey,'axes.axisbelow':True,'pdf.fonttype':42})
def save(file):
    plt.tight_layout()
    plt.savefig(figs/(file+'.pdf'),bbox_inches='tight')
    plt.close()
def line(ax,x,y,label,c):
    ax.grid(axis='y',alpha=.25)
    ax.plot(x,y,'o-',lw=2,ms=5,label=label,color=c)
def read(key):
    return pd.read_csv(out/(key+'.csv'))
s=read('scores')
t=read('spatial')
f,a=plt.subplots(2,1,figsize=(7,2.6))
for ax,z in zip(a,[2,7]):
    ax.set(xlim=(-.04,1.04),ylim=(-.35,.45))
    ax.axis('off')
    for i in range(10):
        ax.add_patch(Rectangle((i/10,0),.099,.18,color=red if i==z else navy))
        ax.text(i/10+.05,.09,str(i+1),color='white',ha='center',va='center')
    ax.scatter([0,1],[-.08]*2,marker='^',s=140,color=grey)
    ax.add_patch(Rectangle((.07,.18),.06,.17,color=green))
    ax.text(.15,.26,'81 g at 100 mm',color=green,va='center')
    ax.text((z+.5)/10,-.19,'20% loss',color=red,ha='center')
save('beam')
f,axs=plt.subplots(1,2,figsize=(7.3,3),sharey=True)
for ax,p in zip(axs,[0,.1]):
    for z,c in [(2,red),(7,navy)]:
        ax.bar(np.arange(1,7)+(z-4.5)*.07,100*(1-freq(z,.2,p)/freq(probe=p)),width=.34,label='Zone '+str(z+1),color=c)
    ax.set(xlabel='Mode',title='Bare beam' if p==0 else 'Off-center mass')
axs[0].set_ylabel('Frequency decrease (%)')
axs[1].legend(frameon=False,fontsize=8,loc='upper right')
axs[0].set_ylim(0,4.1)
save('mirror')
f,ax=plt.subplots(figsize=(7,3.25))
for (r,g),c in zip(read('sweep').groupby('mass_fraction'),[grey,red,green]):
    line(ax,g.position*1000,g.validation_pct,f'{100*r:g}% mass',c)
ax.set(xlabel='Mass position from left support (mm)',ylabel='Validation accuracy (%)')
ax.legend(frameon=False,loc='lower left')
save('sweep')
f,axs=plt.subplots(1,2,figsize=(7,3.65))
for ax,key,title in zip(axs,['bare','probe'],['Bare beam','Off-center mass']):
    mat=np.loadtxt(out/(key+'.csv'),delimiter=',')/448
    ax.imshow(mat,vmin=0,vmax=1,cmap='Blues')
    ax.set(xticks=range(10),xticklabels=range(1,11),yticks=range(10),yticklabels=range(1,11),xlabel='Predicted zone',ylabel='True zone',title=title)
    for i,j in zip(*np.where(mat>.005)):
        ax.text(j,i,str(round(100*mat[i,j])),fontsize=7,ha='center',va='center',color='white' if mat[i,j]>.55 else navy)
save('confusion')
f,axs=plt.subplots(1,2,figsize=(7.3,3.2))
for name,c in [('bare',grey),('center',red),('probe',green)]:
    v=np.loadtxt(out/(name+'_loss.csv'))
    lineax=axs[0]
    lineax.plot(range(1,len(v)+1),v,label=name,color=c,lw=2)
axs[0].axhline(np.log(2),ls=':',color=navy)
axs[0].set(xlabel='Epoch',ylabel='Training loss')
axs[0].legend(frameon=False)
for (name,g),c in zip(read('modes').groupby('model'),[navy,green]):
    line(axs[1],g.modes,g.accuracy,name.upper(),c)
axs[1].set(xlabel='Number of modes',ylabel='Test accuracy (%)')
axs[1].legend(frameon=False,loc='lower right')
save('learning')
f,ax=plt.subplots(figsize=(7,3))
for name,c in [('library',navy),('linear',red),('mlp',green)]:
    g=s[(s.setup=='probe')&(s.model==name)&s.condition.str.isnumeric()].copy()
    g['sigma']=g.condition.astype(int)
    g=g.groupby('sigma').accuracy.mean()
    line(ax,g.index,g,name.upper(),c)
ax.set(xlabel='Noise standard deviation (ppm)',ylabel='Test accuracy (%)')
ax.legend(frameon=False)
save('noise')
for key,ylabel in [('accuracy','Accuracy (%)'),('wrong_high','Confident errors (% of all cases)')]:
    f,axs=plt.subplots(1,2,figsize=(7.5,3.5),sharey=True)
    for ax,kind in zip(axs,['fixed','varied']):
        for name,c in [('library',navy),('linear',red),('mlp',green)]:
            if key=='wrong_high' and name=='library':continue
            g=t[(t.training==kind)&(t.model==name)].groupby('offset_mm')[key].agg(['mean','std'])
            line(ax,g.index,g['mean'],name.upper(),c)
            if name=='mlp':ax.fill_between(g.index,g['mean']-g['std'],g['mean']+g['std'],color=c,alpha=.2)
        ax.set(xlabel='Absolute offset (mm)',title=kind.capitalize()+' training positions',xticks=g.index,ylim=(-4,105 if key=='accuracy' else 80))
    axs[0].set_ylabel(ylabel)
    axs[1].legend(frameon=False,loc='lower left' if key=='accuracy' else 'upper left')
    save(key)
print(t[t.model=='mlp'].groupby(['training','offset_mm']).accuracy.std())
print(s[(s.setup=='probe')&(s.model=='mlp')].groupby('condition').accuracy.agg(['mean','std']))
print(read('predictions').groupby('setup').confidence.mean())
for p in [0,.1]:
    print(p,freq(probe=p),freq(2,.2,p),freq(7,.2,p))
