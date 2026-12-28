"""Steady one packed hand clip without the source footage. Pass clip numbers (0 is the open palm). Needs FFmpeg.

The palm is registered to a fixed pose with its landmarks, refined on the image itself, and the landmark tracks
are moved with the picture. Run it once after clips.py. Running it again only re-compresses the video.
"""
import base64,json,subprocess,sys,tempfile,cv2,numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d as smooth
base=Path(__file__).resolve().parents[1];asset=base/'assets/handclips.js';ffmpeg='ffmpeg'
args=sys.argv[1:]
if '--ffmpeg' in args:k=args.index('--ffmpeg');ffmpeg=args[k+1];del args[k:k+2]
text=asset.read_text(encoding='utf8');clips=json.loads(text[text.index('['):text.rindex(']')+1])
size=512;keep=.12       # share of the slow drift that stays, so the hand does not look frozen
rigid=[0,1,5,9,13,17]
def similarity(a,b):
    """Least-squares rotation, scale and shift taking a to b, as [log scale, angle, x, y] about the frame centre."""
    a,b=a-size/2,b-size/2;ma,mb=a.mean(0),b.mean(0);u,v=(a-ma)@[1,1j],(b-mb)@[1,1j]
    z=(np.conj(u)*v).sum()/(abs(u)**2).sum();t=(mb@[1,1j])-z*(ma@[1,1j]);return np.array([np.log(abs(z)),np.angle(z),t.real,t.imag])
def matrix(p):
    s,c=np.exp(p[0])*np.sin(p[1]),np.exp(p[0])*np.cos(p[1]);h=size/2
    return np.float64([[c,-s,h+p[2]-c*h+s*h],[s,c,h+p[3]-s*h-c*h]])
for i in map(int,args or ['0']):
    clip=clips[i]
    with tempfile.TemporaryDirectory() as d:
        src,dst=Path(d)/'a.mp4',Path(d)/'b.mp4';src.write_bytes(base64.b64decode(clip['mp4']))
        cap=cv2.VideoCapture(str(src));frames=[]
        while True:
            ok,f=cap.read()
            if not ok:break
            frames.append(f)
        cap.release();n=len(frames)//2+1;frames=frames[:n]   # the second half plays backwards
        xy=np.array(clip['pts'][:n])*size;target=np.median(xy,0)
        rough=np.array([similarity(q[rigid],target[rigid]) for q in xy]);rough=smooth(rough,2,axis=0,mode='nearest')
        mask=np.zeros((size,size),np.uint8);cv2.fillConvexPoly(mask,cv2.convexHull(target[rigid].astype('int32')),255);mask=cv2.dilate(mask,np.ones((25,25)))
        gray=[cv2.GaussianBlur(cv2.cvtColor(cv2.warpAffine(f,matrix(p),(size,size),flags=cv2.INTER_CUBIC),cv2.COLOR_BGR2GRAY),(0,0),1.5) for f,p in zip(frames,rough)]
        ref=gray[n//2];fine=[]
        for g in gray:
            w=np.eye(2,3,dtype='float32')
            try:_,w=cv2.findTransformECC(ref,g,w,cv2.MOTION_EUCLIDEAN,(3,80,1e-6),mask,5)
            except cv2.error:pass
            fine.append(w)
        # ref(x) = g(w x), so sampling through w lands every palm on the reference
        total=[np.vstack([cv2.invertAffineTransform(w.astype('float64')),[0,0,1]])@np.vstack([matrix(p),[0,0,1]]) for w,p in zip(fine,rough)]
        drift=-smooth(rough-rough.mean(0),12,axis=0,mode='nearest')*keep
        total=[(np.vstack([matrix(q),[0,0,1]])@m)[:2] for q,m in zip(drift,total)]
        out=[cv2.warpAffine(f,m,(size,size),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE) for f,m in zip(frames,total)]
        pts=np.array([q@m[:,:2].T+m[:,2] for q,m in zip(xy,total)]);pts=smooth(pts,2.2,axis=0,mode='mirror')/size
        ff=subprocess.Popen([ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','512x512','-r','30','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-g','15','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE)
        for f in out+out[-2:0:-1]:ff.stdin.write(f.tobytes())
        ff.stdin.close();assert ff.wait()==0
        pts=np.round(pts,5).tolist();clip['mp4']=base64.b64encode(dst.read_bytes()).decode();clip['pts']=pts+pts[-2:0:-1]
        def shake(seq):
            """Mean optical motion of the palm between frames, in pixels."""
            g=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in seq];return np.mean([np.linalg.norm(cv2.calcOpticalFlowFarneback(a,b,None,.5,3,25,3,5,1.1,0)[mask>0].mean(0)) for a,b in zip(g,g[1:])])
        print('clip',i,'palm motion per frame',round(float(shake(frames)),2),'->',round(float(shake(out)),2),'px,',dst.stat().st_size//1024,'KB')
asset.write_text('const handClips='+json.dumps(clips,separators=(',',':'))+';',encoding='utf8')
