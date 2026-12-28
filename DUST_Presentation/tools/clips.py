"""Make muted, looping demonstration films and synchronized landmark tracks."""
import base64,json,subprocess,cv2,numpy as np
from pathlib import Path
base=Path(__file__).resolve().parents[1]
size=512
clips=[]
for i,(name,start) in enumerate(zip(['Open palm','Fist','OK','Three2','Three'],[121,33,27,295,292])):
    track=np.load(base/'work'/('tracking%d.npz'%i))
    frames=104
    xy=track['xy'][start:start+frames]
    assert track['ok'][start:start+frames].all()
    cap=cv2.VideoCapture(str(base.parent/'personal/Hand_data'/name/(name+'.mp4')))
    cap.set(1,start)
    center=(xy.min(1)+xy.max(1))/2
    center=cv2.GaussianBlur(center,(1,21),4,borderType=cv2.BORDER_REPLICATE)
    side=np.linalg.norm(xy-center[:,None],axis=2).max()*2.54
    if i==1:side*=1.15
    seq=[];pts=[]
    for j,(a,b) in enumerate(center):
        ret,img=cap.read()
        assert ret
        m=np.array([[1.,0,side/2-a],[0,1,side/2-b]])*(size/side)
        f=cv2.warpAffine(img,m,(size,size),borderMode=cv2.BORDER_CONSTANT,borderValue=(14,13,13))
        uv=(xy[j]-[a,b])/side+.5
        pts.append(np.round(uv,5).tolist())
        q=np.rint(uv*size).astype('int32')
        mask=np.zeros((size,size),np.uint8)
        palm=np.linalg.norm(q[5]-q[17])
        cv2.fillConvexPoly(mask,cv2.convexHull(q[[0,1,2,5,9,13,17]]),255)
        for chain in ([0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[17,0]):
            cv2.polylines(mask,[q[chain]],False,255,int(.37*palm),cv2.LINE_AA)
        cv2.line(mask,q[0],q[0]+(q[0]-q[9])*3,255,int(palm*.98),cv2.LINE_AA)
        blur=cv2.GaussianBlur(cv2.resize(mask,(128,128)),(35,35),4.6)
        alpha=np.clip(cv2.resize(blur,(size,size)).astype('float32')/150,0,1)[:,:,None]
        bg=cv2.resize(cv2.resize(f,(28,28),interpolation=cv2.INTER_AREA),(size,size))*.075+8
        seq.append(np.uint8(alpha*f+bg*(1-alpha)))
    cap.release()
    filename=base/'work'/('hand%d.mp4'%i)
    ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','512x512','-r','30','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-g','15','-movflags','+faststart',str(filename)],stdin=subprocess.PIPE)
    for f in seq+seq[-2:0:-1]:ff.stdin.write(f.tobytes())
    ff.stdin.close();assert ff.wait()==0
    print(name,filename.stat().st_size,flush=True)
    clips.append(dict(fps=30,mp4=base64.b64encode(filename.read_bytes()).decode(),pts=pts+pts[-2:0:-1]))
(base/'assets/handclips.js').write_text('const handClips='+json.dumps(clips,separators=(',',':'))+';',encoding='utf8')
