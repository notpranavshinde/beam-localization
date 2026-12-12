"""Generate and run the independent MAPDL benchmark on Windows."""
from pathlib import Path
import subprocess,os,sys
import numpy as np
import pandas as pd

def cases():
    return [(z*100+50+o,d) for z in range(10) for o in (-35,-10,10,35)
            if 50<=z*100+50+o<=950 for d in (.155,.245,.345)]

def deck(n,locations):
    lines=[]
    for i,(x,d) in enumerate([(50,0)]+locations):
        left=round((x-50)*n/1000)
        assert abs(left*1000/n+50-x)<1e-7
        lines.append(f"""finish
/clear,nostart
/prep7
et,1,188
keyopt,1,3,3
sectype,1,beam,rect
secdata,.03,.01
mp,ex,1,7e10
mp,prxy,1,.33
mp,dens,1,2700
mp,ex,2,{7e10*(1-d)}
mp,prxy,2,.33
mp,dens,2,2700
*do,ii,0,{n}
n,ii+1,ii/{n}.,0,0
*enddo
type,1
secnum,1
*do,ii,1,{n}
mat,1
*if,ii,gt,{left},then
*if,ii,le,{left+n//10},then
mat,2
*endif
*endif
e,ii,ii+1
*enddo
et,2,21
keyopt,2,3,2
r,2,.081
type,2
real,2
e,{1+n//10}
d,all,uy,0
d,all,rotx,0
d,all,rotz,0
d,1,ux,0
d,1,uz,0
d,{n+1},uz,0
finish
/solu
antype,modal
modopt,lanb,6
solve
finish
/post1
*dim,vals,array,6
*do,ii,1,6
*get,vals(ii),mode,ii,freq
*enddo
*cfopen,freq,txt,,append
*vwrite,vals(1),vals(2),vals(3),vals(4),vals(5),vals(6)
(6F19.10)
*cfclos
finish""")
    return '\n'.join(lines)+'\n/exit,nosave\n'

def run(n,loc,tag):
    folder=Path('tmp')/tag
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'modal.inp').write_text(deck(n,loc))
    (folder/'freq.txt').write_text('')
    exe=Path(os.environ['AWP_ROOT261'])/'ansys/bin/winx64/ANSYS261.exe'
    subprocess.run([str(exe),'-b','-smp','-np','2','-p','ansys','-j','modal','-i','modal.inp','-o','modal.out'],cwd=folder,check=True)
    a=np.loadtxt(folder/'freq.txt',ndmin=2)
    print(tag,a.shape,a[0])
    assert a.shape==(len(loc)+1,6) and (np.diff(a)>0).all() and 22<a[0,0]<24
    df=pd.DataFrame(a,columns=['f'+str(j) for j in range(1,7)])
    df.insert(0,'loss',[0]+[d for x,d in loc])
    df.insert(0,'x_mm',[0]+[x for x,d in loc])
    df.to_csv('results/'+tag+'.csv',index=False)

if __name__=='__main__':
    if 'pilot' in sys.argv: run(200,[(240,.245)],'pilot')
    else:
        run(200,cases(),'mapdl')
        run(400,cases()[::10],'refined')
