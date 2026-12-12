"""Half-width SOLID186 model in SI. Nodes are shared by coordinate."""
from pathlib import Path
import os, subprocess, numpy as np, pandas as pd
centers=[70,130,270,330,470,530,670,730,870,930]
cases=[(x,d) for x in centers for d in (1,2)]
def model(x,d,fine=False):
    dx,ny,zs=(5,3,[0,2,4,6,8,9,10]) if fine else (10,2,[0,4,8,9,10])
    nodes={}
    elements=[]
    def node(c):
        return nodes.setdefault(tuple(c),len(nodes)+1)
    for i in range(0,1000,dx):
        for j in range(ny):
            for a,b in zip(zs,zs[1:]):
                if x-50<=i<x+50 and b>10-d: continue
                corners=[(i+u*dx,(j+v)*15/ny,w) for w in (a,b)
                         for u,v in ((0,0),(1,0),(1,1),(0,1))]
                ids=[node(c) for c in corners]
                for l,r in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
                    ids.append(node([(u+v)/2 for u,v in zip(corners[l],corners[r])]))
                elements.extend([cmd+','.join(map(str,ids[k:k+8])) for cmd,k in [('e,',0),('emore,',8),('emore,',16)]])
    deck=['finish','/clear,nostart','/prep7','et,1,186','mp,ex,1,7e10','mp,dens,1,2700','mp,prxy,1,.33']
    deck.extend(f'n,{num},{i/1000},{j/1000},{k/1000}' for (i,j,k),num in nodes.items())
    deck.extend(elements)
    deck.extend(['et,2,21','keyopt,2,3,2','r,2,.0405','real,2','type,2',f'e,{nodes[100,0,0]}',
                 'seltol,1e-8','nsel,s,loc,x,.1','nsel,r,loc,z,0','cp,1,uz,all','allsel','nsel,s,loc,y,0','d,all,uy,0','nsel,s,loc,x,0','nsel,a,loc,x,1','nsel,r,loc,z,0','d,all,uz,0',
                 'allsel','nsel,s,loc,x,0','nsel,r,loc,z,0','d,all,ux,0','allsel','finish','/solu','antype,modal','modopt,lanb,6','mxpand,6','solve',
                 'finish','/post1','*dim,vals,array,6','*do,ii,1,6','*get,vals(ii),mode,ii,freq','*enddo',
                 '*cfopen,freq,txt,,append','*vwrite,vals(1),vals(2),vals(3),vals(4),vals(5),vals(6)',
                 '(6F19.10)','*cfclos','finish'])
    deck.extend(['/post1','*dim,disp,array,51','*cfopen,shapes,txt,,append'])
    for mode in range(1,7):
        deck.append(f'set,1,{mode}')
        deck.extend(f'*get,disp({j+1}),node,{nodes[j*20,0,0]},u,z' for j in range(51))
        deck.extend(['*vwrite,disp(1)','(E22.13)'])
    deck.extend(['*cfclos','finish'])
    return '\n'.join(deck)+'\n'

def run(tag,tests,fine=False):
    folder=Path('tmp')/(tag+'_line')
    folder.mkdir(exist_ok=True,parents=True)
    rows=[(0,0)]+tests
    with (folder/'solid.inp').open('w') as f:
        for x,d in rows: f.write(model(x,d,fine))
        f.write('/exit,nosave\n')
    (folder/'freq.txt').write_text('')
    (folder/'shapes.txt').write_text('')
    exe=Path(os.environ['AWP_ROOT261'])/'ansys/bin/winx64/ANSYS261.exe'
    subprocess.run([str(exe),'-b','-smp','-np','2','-p','ansys','-j','solid','-i','solid.inp','-o','solid.out'],cwd=folder,check=True)
    a=np.loadtxt(folder/'freq.txt',ndmin=2)
    print(tag,a.shape,a[0])
    assert a.shape==(len(rows),6) and (np.diff(a)>0).all() and 22<a[0,0]<24
    shapes=np.loadtxt(folder/'shapes.txt').reshape(len(rows),6,51)
    shapes/=np.max(abs(shapes),axis=2,keepdims=True)
    np.save('results/'+tag+'_shapes.npy',shapes)
    print('interior sign changes',np.sum(shapes[:,:,1:-2]*shapes[:,:,2:-1]<0,axis=2))
    pd.DataFrame(np.column_stack((rows,a)),columns=['x_mm','depth_mm']+list('abcdef')).to_csv('results/'+tag+'.csv',index=False)

if __name__=='__main__':
    run('solid',cases)
    run('solid_fine',[(70,1),(330,2),(530,1),(870,2)],True)
