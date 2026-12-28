"""Bake the exhibition data. Run after reconstruct.py, from the repository root."""
import base64,json,sys,cv2,trimesh
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
base=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(base.parent))
from reconstruction.r1.preprocessing import load_masks,resize_masks
from reconstruction.r2.geometry import triangulate
w=base/'work'
sp=w/'sparse/scan24'
out=base/'assets'
rng=np.random.default_rng(353)
data={}
def encode(buf):return base64.b64encode(buf).decode()
def array(a):return np.round(a,5).tolist()
def model(name,rot,scale,o):
    m=trimesh.load('results/models/'+name+'/mesh.ply',process=False)
    p,f=trimesh.sample.sample_surface(m,235000,seed=353)
    # soft occlusion from the surrounding surface, sampled from 40 directions
    n=m.vertex_normals
    v=np.array(m.vertices)
    ao=np.zeros(len(v))
    den=np.zeros(len(v))
    for mat in Rotation.random(40,random_state=12).as_matrix():
        x,y,z=(v@mat).T
        xi,yi=[np.clip(((a-a.min())/np.ptp(a)*480+12).astype(int),0,511) for a in (x,y)]
        zbuf=np.full((512,512),-1e5,'f')
        np.maximum.at(zbuf,(xi,yi),z)
        front=cv2.dilate(zbuf,np.ones((11,11),np.uint8))[yi,xi]
        weight=np.maximum(0,n@mat[:,2])
        den+=weight
        ao+=weight*(front<z+.035*scale)
    ao=np.clip(ao/np.maximum(den,.001),0,1)
    b=trimesh.triangles.points_to_barycentric(m.triangles[f],p)
    N=np.einsum('ik,ikj->ij',b,n[m.faces[f]])@rot.T
    A=(ao[m.faces[f]]*b).sum(1)
    p=(p-o)@rot.T/scale
    # Interleave 6 bytes for position, 3 for normal and 1 for occlusion.
    buf=np.hstack([(p*15000).astype('<i2').view('u1').reshape(-1,6),(N*126).astype('i1').view('u1'),(A[:,None]*255).astype('u1')])
    print(name,p.min(0),p.max(0),np.mean(A))
    return encode(buf.tobytes())
cams=json.loads((sp/'cameras.json').read_text())['cameras']
cloud=np.load(sp/'point_cloud.npz')
D=np.diag([1,-1,-1])
R=D@cams[22]['R']
org=np.array([-.49,-.06,5.68])
def world(p):return (p-org)@R.T
data['skull']=model('scan65',np.diag([-1,-1,1])@Rotation.from_euler('yx',[181,-12],degrees=True).as_matrix(),1,np.array([.12,.106,5.495]))
data['house']=model('scan24',R,1,org)
pts=world(cloud['points'])
data['cloud']=encode(np.hstack([pts,cloud['colors']]).astype('<f4').tobytes())
data['cameras']=[]
imgs=[]
for c in cams:
    i=c['image_id']
    M=np.array(c['R']);K=np.array(c['K']);C=world(-M.T@c['t'])
    def ray(x,y):return R@M.T@np.linalg.solve(K,[x,y,1])
    basis=np.array([ray(0,0),ray(1600,0),ray(0,1200)])
    im=cv2.imread(str(sp/'images'/c['image']))
    if i in [22,23]:
        imgs.append(cv2.resize(im,(1200,900),interpolation=cv2.INTER_AREA))
        mask=resize_masks(load_masks('data/dtu/scan24/mask',[c['image']]),[imgs[-1]])[0]
        maskurl=encode(cv2.imencode('.png',mask)[1])
    else:
        im=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
        maskurl=None
    data['cameras'].append(dict(id=int(Path(c['image']).stem),p=array(C),r=array(basis),image=encode(cv2.imencode('.jpg',im,[1,96 if maskurl else 85])[1]),mask=maskurl))
f=w/'r1/scan24/SIFT'
d=w/'r2/scan24/SIFT/ransac'
a,b=[np.load(f/('features/%s.npz'%i)) for i in [22,23]]
gray=cv2.cvtColor(imgs[0],cv2.COLOR_BGR2GRAY)
mask=resize_masks(load_masks('data/dtu/scan24/mask',[cams[22]['image']]),imgs[:1])[0]
k,desc=cv2.SIFT_create(nfeatures=3000).detectAndCompute(gray,mask)
assert np.allclose(desc,a['descriptors'])
data['keys']=np.round([[*u.pt,u.size,u.angle] for u in k],2).tolist()
knn=cv2.BFMatcher().knnMatch(desc,b['descriptors'],k=2)
M=np.load(d/'matches/22_23.npz')
inliers=set(M['query_indices'])
anchor=99
data['feature']=anchor
# Visualize the gradient field independently of the stored OpenCV descriptor.
cx,cy=k[anchor].pt
blur=cv2.GaussianBlur(gray.astype('f'),(0,0),1.1)
dy,dx=np.gradient(blur)
data['field']=[[round(x-cx,2),round(y-cy,2),round(float(dx[y,x])*6,2),round(float(dy[y,x])*6,2)]
               for y in range(round(cy)-30,round(cy)+31,3) for x in range(round(cx)-30,round(cx)+31,3)
               if np.hypot(x-cx,y-cy)<30]
data['desc']=desc[anchor].astype(int).tolist()
def row(i):
    m,n=knn[i]
    return [int(i),*np.round(b['points'][m.trainIdx].astype(float),2),*np.round(b['points'][n.trainIdx].astype(float),2),round(m.distance,2),round(n.distance,2),int(i in inliers)]
data['pairs']=[row(i) for i,(m,n) in enumerate(knn) if m.distance<.75*n.distance]
for i,(m,n) in enumerate(knn):
    x,y=a['points'][i]
    u,v=b['points'][m.trainIdx];s,t=b['points'][n.trainIdx]
    if 530<x<840 and 340<y<720 and 620<u<940 and 620<s<940 and abs(t-v)>185 and m.distance>.96*n.distance:
        data['amb']=row(i);break
# Use both measured rays for two-view triangulation. The cloud itself uses all refined tracks.
def proj(i):
    c=cams[i]
    return np.diag([.75,.75,1])@c['K']@np.column_stack([c['R'],c['t']])
pa,pb=proj(22),proj(23)
x,y=M['points1'].astype(float),M['points2'].astype(float)
p=cv2.triangulatePoints(pa,pb,x.T.copy(),y.T.copy()).T
p=p[:,:3]/p[:,3:]
err=[np.linalg.norm((v[:,:2]/v[:,2:])-obs,axis=1) for mat,obs in [(pa,x),(pb,y)] for v in [p@mat[:,:3].T+mat[:,3]]]
idx=list(M['query_indices']).index(anchor)
data['errors']=[round(e[idx],3) for e in err]
data['target']=array(world(p[idx]))
data['rays']=array(world(p)[(np.maximum(*err)<2.5)&(np.linalg.norm(p-org,axis=1)<2.3)])
valid=(np.maximum(*err)<2.5)&(np.linalg.norm(p-org,axis=1)<2.3)
data['landmarks']={int(q):[array(world(p[i])),*[round(e[i],3) for e in err]]
                   for i,q in enumerate(M['query_indices']) if valid[i]}
print(row(anchor),data['amb'],data['target'],data['errors'],len(data['rays']))
# Estimate a line from the refined cameras for each first-view observation.
e=pb@np.r_[-np.linalg.solve(pa[:,:3],pa[:,3]),1]
F=np.cross(e,pb@np.linalg.pinv(pa),axis=0)
data['F']=array(F*10000)
(out/'scan.js').write_text('const scan='+json.dumps(data,separators=(',',':'))+';')
