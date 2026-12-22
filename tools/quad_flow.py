# Dense 24 fps tracks between the hand marks: Lucas-Kanade forward from one mark and back from the next, blended;
# where the two disagree with the marks, a monotone curve through the marks instead. Author: PZA. Runs in the GVHMR venv.
import json,os,sys,cv2,numpy as np
from scipy.interpolate import PchipInterpolator
fr,src,dst=sys.argv[1:4]; M=json.load(open(src)); out={}
g=lambda i:cv2.createCLAHE(3,(8,8)).apply(cv2.imread('%s/%03d.png'%(fr,i),0)); G={i:g(i) for i in range(1,len(os.listdir(fr))+1)}
def lk(p,a,b):
    st=1 if b>a else -1; T=[np.array(p,np.float32)]; q=T[0].reshape(1,1,2)
    for i in range(a,b,st):
        n,ok,_=cv2.calcOpticalFlowPyrLK(G[i],G[i+st],q,None,winSize=(31,31),maxLevel=4)
        if not ok[0,0]: return None
        q=n; T.append(n.reshape(2))
    return np.array(T)
def camera(a,b):
    """Per frame, the similarity that takes its pixels to frame a's, from what moves together (RANSAC: ground and sky)."""
    H=np.eye(3); out={a:H}
    for i in range(a,b):
        p=cv2.goodFeaturesToTrack(G[i+1],1500,.004,7); q,ok,_=cv2.calcOpticalFlowPyrLK(G[i+1],G[i],p,None,winSize=(21,21),maxLevel=3); ok=ok[:,0]>0
        A,inl=cv2.estimateAffinePartial2D(p[ok],q[ok],method=cv2.RANSAC,ransacReprojThreshold=1.2,maxIters=8000)
        if A is None or inl.mean()<.2: print('  camera: weak fit at frame',i+1)
        H=H@np.vstack([A,[0,0,1]]); out[i+1]=H
    return out
for name,c in M.items():
    tr={}; ends=[]; used=tot=0
    for k,v in c['pts'].items():
        fs=sorted(map(int,v)); xy=np.array([v[str(f)] for f in fs]); f0=min(fs[0],c['start']); F=np.arange(f0,max(fs[-1],c['end'])+1)
        d=PchipInterpolator(fs,xy)(np.clip(F,fs[0],fs[-1])); 
        if k not in('N','J'):
            for a,b,pa,pb in zip(fs,fs[1:],xy,xy[1:]):
                f=lk(pa,a,b); r=lk(pb,b,a); tot+=1
                if f is None or r is None: continue
                e=max(np.hypot(*(f[-1]-pb)),np.hypot(*(r[-1]-pa))); ends.append(e)
                if e<22:
                    used+=1; u=np.linspace(0,1,b-a+1)[:,None]; d[a-f0:b-f0+1]=(1-u)*(f+0*u)+u*r[::-1]
        tr[k]=d[c['start']-f0:c['end']-f0+1].tolist()
    if c['pan']=='camera':                                    # the camera's own pan and zoom taken out
        C=camera(c['start'],c['end']); e=C[c['end']]; print('  camera moved %.0f, %.0f px, zoom %.3f'%(e[0,2],e[1,2],np.hypot(e[0,0],e[1,0])))
        for k,v in tr.items(): tr[k]=[(C[c['start']+i][:2,:2]@np.array(p)+C[c['start']+i][:2,2]).tolist() for i,p in enumerate(v)]
    print(name,'intervals followed by optical flow %d/%d, median flow-vs-mark gap %.1f px'%(used,tot,np.median(ends)))
    out[name]=dict(c,tracks=tr)
json.dump(out,open(dst,'w'))
