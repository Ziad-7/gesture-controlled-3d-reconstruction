"""Pack Team Study 03 full figures for the offline presenter."""
import json,struct,base64,sys
from pathlib import Path
import numpy as np,cv2
root=Path(__file__).resolve().parents[1]
if len(sys.argv) != 2:
    raise SystemExit('Pass the directory containing the five full-body GLBs.')
src=Path(sys.argv[1])
for n,name in enumerate(['Essmat','Ziad','Hesham','Fathallah','Wagih']):
 b=(src/(name+'-Full.glb')).read_bytes()
 end=20+struct.unpack_from('<I',b,12)[0]
 j=json.loads(b[20:end])
 def read(i,dtype,k):
  v=j['bufferViews'][i]
  return np.frombuffer(b,dtype,v['byteLength']//np.dtype(dtype).itemsize,end+8+v.get('byteOffset',0)).reshape(-1,k)
 v=read(1,'<f4',3)
 v=(v-(v.max(0)+v.min(0))/2)/np.ptp(v,axis=0).max()
 tex=cv2.imdecode(read(5,'u1',1),1)[:,:,::-1]
 uv=np.int32(read(4,'<f4',2)*1024).clip(0,1023)
 col=read(j['meshes'][0]['primitives'][0]['attributes']['COLOR_0'],'<u2',4)[:,:3]/65535
 col=np.where(col<.0031308,col*12.92,1.055*col**(1/2.4)-.055)*tex[uv[:,1],uv[:,0]]
 for r in range(325,95,-15):
  res=np.where(v[:,1]>.354,820,r)
  q=np.rint((v+1)*res[:,None]).astype('i8')
  _,inv=np.unique(q@np.array([4000000,2000,1]),return_inverse=True)
  if inv.max()<65535:break
 count=np.bincount(inv)
 def mean(arr):return np.column_stack([np.bincount(inv,a)/count for a in arr.T])
 f=inv[read(0,'<u4',3)]
 f=f[(f[:,0]!=f[:,1])&(f[:,0]!=f[:,2])&(f[:,1]!=f[:,2])]
 assert len(count)<65536
 data=[base64.b64encode(a.tobytes()).decode() for a in [np.int16(mean(v)*30000),np.uint8(mean(col).clip(0,255)),f.astype('<u2')]]
 (root/'assets/figures'/f'video-{n}.js').write_text('registerFigure('+json.dumps(['video',n,*data])+');')
 print(name,len(count))
