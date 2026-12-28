"""Recompute pair hypotheses and a single depth cost profile on the project's input data."""
from pathlib import Path
import sys,json,numpy as np,cv2
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base.parent))
from reconstruction.r2.dense import DenseSettings,load_photos,depth_range,neighbours
from reconstruction.r2.inputs import load_views,load_pairs
from reconstruction.r2.geometry import verify
d=base/'work'
sp=d/'sparse/scan24'
root=d/'r1/scan24'
views=load_views(root,'SIFT',data=base.parent/'data')
pair=next(pair for pair in load_pairs(root,'SIFT',views) if pair.ids==(22,23))
a,b=views[22],views[23]
q,t=pair.indices.T
x,y=a.rays[q],b.rays[t]
u,v=[np.c_[r,np.ones(len(x))] for r in (x,y)]
threshold=1.5/np.mean([c.intrinsics[0,0] for c in (a,b)])
D=np.diag([1,-1,-1])
best=verify(pair,views)
assert best.mask.sum()==165
def pose(R,t,count):
    return dict(R=(D@R.T@D).tolist(),direction=(D@(-R.T@t.ravel())).tolist(),angle=float(np.linalg.norm(cv2.Rodrigues(R)[0])*180/np.pi),votes=int(count))
def candidate(ids):
    E,_=cv2.findEssentialMat(x[ids],y[ids],np.eye(3))
    for M in E.reshape(-1,3,3):
        l2,l1=u@M.T,v@M
        ok=np.abs((v*l2).sum(1)) < threshold*np.minimum(np.linalg.norm(l1[:,:2],axis=1),np.linalg.norm(l2[:,:2],axis=1))
        if ok.sum()<6:continue
        _,R,T,_=cv2.recoverPose(M,x,y,np.eye(3),mask=ok.astype('uint8'))
        item=pose(R,T,ok.sum())
        if item['direction'][0]>.5 and 6<item['angle']<33:yield item
rng=np.random.default_rng(198)
options=[r for _ in range(380) for r in candidate(rng.choice(len(x),5,replace=False))]
win=pose(best.pose[:,:3],best.pose[:,3],best.mask.sum())
fits=[min(options,key=lambda r:abs(r['votes']-s)+np.linalg.norm(np.array(r['direction'])-order)*6) for s,order in [(7,[.72,-.6,.28]),(25,[.67,.66,-.28]),(84,[.93,-.12,-.4])]]+[win]
print([(o['votes'],o['direction'],o['angle']) for o in fits])
sparse=np.load(sp/'point_cloud.npz')
points=sparse['points']
cfg=DenseSettings()
photos=load_photos(sp,cfg.long_edge)
a=photos[22]
src=neighbours(photos,np.median(points,axis=0),cfg)[22][:4]
near,far=depth_range(a,points)
depths=1/np.linspace(1/far,1/near,96)
px,py=297,134
xx,yy=np.meshgrid(np.arange(px-3,px+4),np.arange(py-3,py+4))
ref=a.gray[yy,xx]
def ncc(m):
    return float(np.mean((ref-ref.mean())*(m-m.mean()))/(ref.std()*m.std()+1e-3)) if m.std()>=1.5 else -1.
sweep=[]
for z in depths:
    xyz=a.lift(np.c_[xx.ravel(),yy.ravel()],np.full(49,z))
    sample=[]
    for i in src:
        b=photos[i]
        xy,_=b.project(xyz)
        m=cv2.remap(b.gray,xy.reshape(7,7,2).astype('f'),None,cv2.INTER_LINEAR)
        sample.append([ncc(m),i,m.ravel().astype(int).tolist()])
    sample.sort(reverse=True)
    sweep.append([round((sample[0][0]+sample[1][0])/2,4),*sample[0][1:],sample[1][1]])
print(src,near,far,max(sweep)[0],np.argmax([s[0] for s in sweep]))
# Corresponding 3D points visible in a later view.
tr=np.load(d/'r2/scan24/SIFT/ransac/tracks.npz')
tracksets=[set(tr['track_ids'][tr['image_ids']==i]) for i in range(36)]
order=json.loads((d/'r2/scan24/SIFT/ransac/report.json').read_text())['registered']
eligible=set(sparse['track_ids'])&tracksets[22]&tracksets[23]
i=max((i for i in order[9:]),key=lambda i:len(eligible&tracksets[i]))
ids=[j for j,k in enumerate(sparse['track_ids']) if k in eligible&tracksets[i]]
print('third',i,len(ids))
(base/'assets/optics.js').write_text('const optics='+json.dumps(dict(fits=fits,ref=ref.ravel().astype(int).tolist(),sweep=sweep,depth=depths.tolist(),order=order,third=i,ids=ids))+';')
