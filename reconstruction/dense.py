"""Optional calibrated stereo between the sparse R2 handoff and R3."""
from __future__ import annotations

import argparse
import json
import shutil
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .surface.io import load_object


def unit(v):
    return v / np.linalg.norm(v)


def select_pairs(cameras, target):
    """Prefer modest parallax, similar working distances and broad view coverage."""
    offsets = np.stack([target - c.center for c in cameras])
    distances = np.linalg.norm(offsets, axis=1)
    candidates = []
    for i,j in combinations(range(len(cameras)),2):
        if min(distances[i], distances[j]) < 1e-8:
            continue
        cosine = unit(offsets[i]) @ unit(offsets[j])
        angle = np.degrees(np.arccos(np.clip(cosine,-1,1)))
        difference = abs(np.log(distances[i]/distances[j]))
        if 4 <= angle <= 22 and difference < .32:
            candidates.append((abs(angle-10)+30*difference,i,j))
    degree = np.zeros(len(cameras),int)
    for _,i,j in sorted(candidates):
        if max(degree[i],degree[j]) < 3:
            degree[[i,j]] += 1
            yield i,j


def rectification(left,right,target):
    """World-to-rectified rotation, with the baseline along the new X axis."""
    baseline = right.center-left.center
    forward = target-(left.center+right.center)/2
    if np.linalg.norm(baseline)<1e-9 or np.linalg.norm(np.cross(forward,baseline))<1e-9:
        raise ValueError("Degenerate stereo pair")
    x=unit(baseline)
    y=unit(np.cross(forward,x))
    return np.stack([x,y,np.cross(x,y)]),np.linalg.norm(baseline)


def read_image(cam):
    if cam.dist is not None and np.any(cam.dist):
        raise ValueError("Use R2's undistorted images and intrinsics")
    image=cv2.imread(str(cam.image_path))
    if image is None or image.shape[:2]!=(cam.height,cam.width):
        raise ValueError(f"Missing image or inconsistent camera dimensions for {cam.name}")
    h,w=image.shape[:2]
    mask=np.full((h,w),255,np.uint8)
    if cam.mask_path:
        mask=cv2.imread(str(cam.mask_path),cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape!=(h,w):
            raise ValueError(f"Invalid mask for {cam.name}")
    scale=min(1,1000/max(w,h))
    size=(round(w*scale),round(h*scale))
    K=np.diag([size[0]/w,size[1]/h,1]) @ cam.K
    return (cv2.resize(image,size,interpolation=cv2.INTER_AREA),
            cv2.resize(mask,size,interpolation=cv2.INTER_NEAREST)>127,K)


def disparity(a,b,low,count):
    matcher=cv2.StereoSGBM_create(minDisparity=low,numDisparities=count,blockSize=5,
        P1=8*25,P2=32*25,uniquenessRatio=10,speckleWindowSize=80,speckleRange=2,
        disp12MaxDiff=1,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    return matcher.compute(a,b).astype(np.float32)/16


def stereo_pair(left,right,images,points,target,size=640):
    """Warp both views onto parallel virtual cameras and back-project consistent disparities."""
    R,B=rectification(left,right,target)
    local=(points-(left.center+right.center)/2) @ R.T
    near,far=np.percentile(local[:,2],[1,99])
    if near<=0:return None
    extent=np.percentile((np.abs(local[:,:2])+[B/2,0])/np.maximum(local[:,2:],near),98,axis=0)
    f=.44*size/max(extent)
    k=np.array([[f,0,size/2],[0,f,size/2],[0,0,1]])
    def warp(cam,image):
        rgb,mask,K=image
        H=k @ R @ cam.R.T @ np.linalg.inv(K)
        color=cv2.warpPerspective(rgb,H,(size,size))
        region=cv2.warpPerspective(mask.astype('uint8'),H,(size,size),flags=cv2.INTER_NEAREST)
        return color,cv2.cvtColor(color,cv2.COLOR_BGR2GRAY),cv2.erode(region,np.ones((5,5),np.uint8)).astype(bool)
    color,a,ma=warp(left,images[0])
    _,b,mb=warp(right,images[1])
    low=max(1,int(f*B/(far*1.08))-2)
    high=int(f*B/(near*.92))+3
    count=16*((high-low+15)//16)
    if low+count>=size-5:return None
    dl=disparity(a,b,low,count)
    dr=disparity(b,a,-low-count+1,count)
    y,x=np.nonzero(ma & (dl>=low) & (dl<=high))
    d=dl[y,x]
    xr=np.rint(x-d).astype(int)
    valid=(xr>=0)&(xr<size)
    xr=xr.clip(0,size-1)
    valid &= mb[y,xr] & (dr[y,xr]>=-low-count+1) & (np.abs(d+dr[y,xr])<=1)
    x,y,d=x[valid],y[valid],d[valid]
    xyz=np.column_stack([x-size/2,y-size/2,np.full(len(x),f)])*(B/d[:,None])
    return xyz@R+left.center,color[y,x,::-1]/255.


def aggregate(xyz,rgb,step,min_votes=1):
    cells=np.floor(xyz/step).astype(np.int32)
    _,ids,counts=np.unique(cells,axis=0,return_inverse=True,return_counts=True)
    ids=ids.ravel()
    sums=np.zeros((len(counts),6))
    np.add.at(sums,ids,np.column_stack([xyz,rgb]))
    means=(sums/counts[:,None])[counts>=min_votes]
    return means[:,:3],means[:,3:]


def densify(source,destination):
    source,destination=Path(source),Path(destination)
    if destination.exists():raise FileExistsError(destination)
    obj=load_object(source)
    cameras=[c for c in obj.cameras if c.registered and c.image_path]
    if len(cameras)<3 or len(obj.points)<8:
        raise ValueError("Need three registered views and an initial sparse cloud")
    target=np.median(obj.points,axis=0)
    span=np.linalg.norm(np.ptp(np.percentile(obj.points,[2,98],axis=0),axis=0))
    if span<1e-8:raise ValueError("Degenerate cloud")
    step=span/185
    images=[read_image(c) for c in cameras]
    samples=[]
    pairs=[]
    for i,j in select_pairs(cameras,target):
        result=stereo_pair(cameras[i],cameras[j],(images[i],images[j]),obj.points,target)
        if result is None or not len(result[0]):continue
        # Only one vote per voxel per pair, even for thousands of adjacent pixels.
        samples.append(aggregate(*result,step))
        pairs.append([cameras[i].name,cameras[j].name,len(result[0])])
    if len(samples)<2:raise ValueError("Insufficient overlapping stereo pairs")
    xyz,rgb=aggregate(*(np.vstack(items) for items in zip(*samples)),step,min_votes=2)
    votes=np.zeros(len(xyz),int)
    masked=0
    for cam,(_,mask,K) in zip(cameras,images):
        if not cam.mask_path:continue
        masked+=1
        local=xyz@cam.R.T+cam.t
        uv=local@K.T
        uv=uv[:,:2]/np.maximum(local[:,2:],1e-8)
        h,w=mask.shape
        good=(local[:,2]>0)&(uv>=0).all(1)&(uv<[w,h]).all(1)
        x,y=uv[good].astype(int).T
        votes[good]+=mask[y,x]
    keep=(votes>=.55*masked)
    keep &= cKDTree(xyz).query_ball_point(xyz,step*2.5,return_length=True)>=5
    xyz,rgb=xyz[keep],rgb[keep]
    if len(xyz)<=len(obj.points):raise ValueError("No density gain after consistency checks")
    destination.mkdir(parents=True)
    for name in ("images","masks"):
        if (source/name).is_dir():shutil.copytree(source/name,destination/name)
    shutil.copyfile(source/"cameras.json",destination/"cameras.json")
    np.savez_compressed(destination/"point_cloud.npz",points=xyz,colors=rgb)
    report=dict(sparse=len(obj.points),dense=len(xyz),voxel_size=float(step),pairs=pairs)
    (destination/"stereo.json").write_text(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    report=densify(args.source,args.destination)
    print(report['sparse'],'->',report['dense'],'points from',len(report['pairs']),'pairs')
