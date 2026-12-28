"""Collect the real project data the presentation shows, in one y-up frame of radius 1."""
import json, math, base64, sys
from pathlib import Path
import numpy as np, cv2, trimesh
B=Path("Z:/ultimatebigbrain/projects/cv_project"); REPO=B/"repo"; ACC=REPO/"results/jobs/accurate"; OUT=B/"scratch/web/data"
JOB=dict(scan65="job-494f6yzu",keyboard="job-bvr75juy",scan24="job-c7dj54eu",scan37="job-ix1ke5_b",scan40="job-ks8ga1hs",figurine="job-sizn6rxh",scan55="job-vfyquyd8")
tw=B/"scratch/demo_video/tweak.json"; TW=json.loads(tw.read_text()) if tw.exists() else {}
b64=lambda b: base64.b64encode(b).decode()
def cams(n):
    c=json.loads((ACC/JOB[n]/"objects"/n/"cameras.json").read_text())["cameras"]
    return [(np.array(x["R"]),-np.array(x["R"]).T@np.array(x["t"]).ravel(),x) for x in c if x["registered"]]
def upright(n,center):
    cs=cams(n); right=np.array([R[0] for R,_,_ in cs]); up0=-np.mean([R[1] for R,_,_ in cs],0)
    up=np.linalg.svd(right)[2][-1]; up*=np.sign(up@up0)
    if up@up0/np.linalg.norm(up0)<.6: up=up0/np.linalg.norm(up0)
    d=np.mean([p for _,p,_ in cs],0)-center; d-=up*(d@up); y=-d/np.linalg.norm(d)
    R=np.array([np.cross(y,up),y,up]); p,r,w=[math.radians(v) for v in TW.get(n,[0,0,0])]
    rx=np.array([[1,0,0],[0,math.cos(p),-math.sin(p)],[0,math.sin(p),math.cos(p)]]); ry=np.array([[math.cos(r),0,math.sin(r)],[0,1,0],[-math.sin(r),0,math.cos(r)]])
    rz=np.array([[math.cos(w),-math.sin(w),0],[math.sin(w),math.cos(w),0],[0,0,1]])
    zy=np.array([[1,0,0],[0,0,1],[0,-1,0]])     # z-up to y-up; photographed side faces +z
    return zy@rz@ry@rx@R
D={"frames":{}}
for n in JOB:
    m=trimesh.load(REPO/f"results/models/{n}/mesh.ply",process=False); v=np.asarray(m.vertices)
    R=upright(n,(v.min(0)+v.max(0))/2); q=v@R.T; c=(q.min(0)+q.max(0))/2; s=1/np.linalg.norm(q-c,axis=1).max()
    M=np.eye(4); M[:3,:3]=R*s; M[:3,3]=-c*s
    D["frames"][n]=[round(float(x),6) for x in M.T.ravel()]   # column-major for three.js
    if n=="scan24": H=(R,s,c)
R,s,c=H; n="scan24"; obj=ACC/JOB[n]/"objects"/n
z=np.load(obj/"point_cloud.npz"); print({k:z[k].shape for k in z.files})
P=z["points"]@R.T*s-c*s; C=z["colors"] if "colors" in z.files else z[z.files[1]]
if len(P)!=76962: print("cloud count",len(P))
o=np.random.default_rng(0).permutation(len(P)); P,C=P[o],C[o]
ext=float(np.abs(P).max()); q=np.round(P/ext*32767).astype("<i2"); D["cloud"]=dict(n=len(P),ext=ext,pos=b64(q.tobytes()),col=b64((C*255).round().clip(0,255).astype("u1").tobytes()))
D["cams"]=[]
for Rc,p,x in cams(n):
    im=cv2.imread(str(obj/"images"/x["image"])); h,w=im.shape[:2]; k=512/w
    ok,j=cv2.imencode(".webp",cv2.resize(im,(512,round(h*k)),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_WEBP_QUALITY,72])
    W=(R@Rc.T)@np.diag([1,-1,-1])    # OpenCV camera axes to three.js camera axes
    K=np.array(x["K"]); 
    D["cams"].append(dict(p=(R@p*s-c*s).round(5).tolist(),m=W.T.ravel().round(6).tolist(),f=[float(K[0,0]/w),float(K[1,1]/h),float(K[0,2]/w),float(K[1,2]/h)],a=w/h,img=b64(j.tobytes())))
print("cams",len(D["cams"]),"img kB",sum(len(x["img"]) for x in D["cams"])//1024)
# match pair, same recipe as the deck and demo video
d=REPO/"data/dtu/scan24"; fs=sorted((d/"image").glob("*.png")); ms=sorted((d/"mask").glob("*.png")); sift=cv2.SIFT_create(6000)
def feat(k): return sift.detectAndCompute(cv2.imread(str(fs[k])),(cv2.imread(str(ms[k]),0)>128).astype(np.uint8)*255)
for a,b in ((13,14),(14,15),(22,23),(23,24),(30,31),(31,32),(32,33)):
    (ka,da),(kb,db)=feat(a),feat(b); knn=cv2.BFMatcher().knnMatch(da,db,k=2); m=[p for p,q in knn if p.distance<.75*q.distance]
    pa=np.float32([ka[p.queryIdx].pt for p in m]); pb=np.float32([kb[p.trainIdx].pt for p in m]); _,o=cv2.findFundamentalMat(pa,pb,cv2.USAC_MAGSAC,1.5,.9999,10000)
    print(a,b,len(m),int(o.sum()))
    if (len(m),int(o.sum()))==(593,347):
        h,w=cv2.imread(str(fs[a])).shape[:2]
        rnd=[(ka[p.queryIdx].pt,kb[p.trainIdx].pt) for p,_ in knn]; print("before ratio",len(rnd))
        enc=lambda k:b64(cv2.imencode(".webp",cv2.resize(cv2.imread(str(fs[k])),(1000,round(1000*h/w)),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_WEBP_QUALITY,80])[1].tobytes())
        D["pair"]=dict(a=enc(a),b=enc(b),ar=w/h,m=[[round(float(v),4) for v in (x[0]/w,x[1]/h,y[0]/w,y[1]/h)]+[int(i)] for x,y,i in zip(pa,pb,o.ravel())]); break
assert "pair" in D
# real landmarks for the five poses, read by the project's own recognizer code
sys.path.insert(0,str(REPO)); import mediapipe as mp; from gestures.static import classify, faces_camera, MODEL
V=mp.tasks.vision; det=V.HandLandmarker.create_from_options(V.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),num_hands=1))
D["poses"]={}
best={}
for f in sorted((B/"scratch/demo_video/hagrid").glob("*.jpg")):
    k={"three2":"three2","ok":"ok","palm":"open_palm","stop":"open_palm","fist":"fist","three":"three"}.get(f.stem.rsplit("_",1)[0]); im=cv2.imread(str(f))
    if k is None or im is None: continue
    r=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB))); h,w=im.shape[:2]
    if len(r.hand_landmarks)!=1: continue
    xy=np.array([(p.x*w,p.y*h) for p in r.hand_landmarks[0]]); wp=np.array([(p.x,p.y,p.z) for p in r.hand_world_landmarks[0]]); pose,sc=classify(wp,xy); u=xy[9]-xy[0]; hd=r.handedness[0][0]
    if pose!=k or not faces_camera(wp,hd.category_name,hd.score): continue
    q=sc-abs(math.atan2(u[0],-u[1]))*.8
    if k not in best or q>best[k][0]: best[k]=(q,f.name,xy,wp,sc,hd.category_name)
for k,(q,f,xy,wp,sc,side) in best.items():
    print(k,f,round(sc,2),side)
    e=xy-xy[0]; e/=np.linalg.norm(e[9]); 
    if e[5,0]>e[17,0]: e[:,0]*=-1        # draw every pose as the same hand
    D["poses"][k]=dict(xy=xy.round(1).tolist(),w=wp.round(5).tolist(),d=e.round(3).tolist(),s=round(float(sc),2))
assert len(best)==5
(OUT/"data.json").write_text(json.dumps(D,separators=(",",":"))); print("data.json kB",(OUT/"data.json").stat().st_size//1024)
# reference answers so the JavaScript copy of the pose rules can be checked against Python
rng=np.random.default_rng(1); T=[]
for k,p in D["poses"].items():
    for i in range(80):
        sg=rng.choice([0,.004,.012,.03]); w=np.array(p["w"])+rng.normal(0,sg,(21,3)); xy=np.array(p["xy"])+rng.normal(0,sg*1500,(21,2)); side=str(rng.choice(["Left","Right"])); cf=float(rng.choice([.6,.9]))
        a,b=classify(w,xy); T.append(dict(w=w.tolist(),xy=xy.tolist(),side=side,conf=cf,pose=a,score=b,facing=faces_camera(w,side,cf)))
(OUT/"parity.json").write_text(json.dumps(T))
