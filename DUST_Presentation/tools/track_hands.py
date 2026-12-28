"""Track the five recorded commands with the same recognizer the application uses."""
from pathlib import Path
import cv2,sys,numpy as np
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base.parent))
from gestures.static import Recognizer
for i,(name,pose) in enumerate(zip(['Open palm','Fist','OK','Three2','Three'],['open_palm','fist','ok','three2','three'])):
    cap=cv2.VideoCapture(str(base.parent/'personal/Hand_data'/name/(name+'.mp4')))
    assert cap.isOpened()
    fps=cap.get(5)
    pts=[];ok=[];scores=[];j=0
    with Recognizer() as engine:
        while True:
            ret,bgr=cap.read()
            if not ret:break
            result=engine.process(bgr,time_s=j/fps)
            j+=1
            pts.append(result.landmarks if result.landmarks is not None else np.full((21,2),np.nan))
            ok.append(result.pose==pose)
            scores.append(result.score)
    cap.release()
    pts=np.array(pts)
    a=np.array(ok)&(pts[:,:,0].min(1)>15)&(pts[:,:,0].max(1)<705)
    runs=np.flatnonzero(np.diff(np.r_[0,a,0])).reshape(-1,2)
    print(name,[(int(x),int(y)) for x,y in runs if y-x>20],flush=True)
    np.savez(base/'work'/('tracking%d.npz'%i),xy=pts,ok=ok,scores=scores,fps=fps)
