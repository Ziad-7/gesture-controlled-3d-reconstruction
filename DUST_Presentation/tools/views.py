"""Pack the 36 registered photographs for looking through a camera. Run after reconstruct.py, from the repository root.

An object folder with images/ and cameras.json can be passed as the first argument.
"""
import base64,json,sys,cv2
from pathlib import Path
base=Path(__file__).resolve().parent.parent
sp=Path(sys.argv[1]) if len(sys.argv)>1 else base/'work/sparse/scan24'
views={}
for c in json.loads((sp/'cameras.json').read_text())['cameras']:
    im=cv2.resize(cv2.imread(str(sp/'images'/c['image'])),(1000,750),interpolation=cv2.INTER_AREA)
    views[int(Path(c['image']).stem)]=base64.b64encode(cv2.imencode('.webp',im,[cv2.IMWRITE_WEBP_QUALITY,76])[1]).decode()
(base/'assets/views.js').write_text('const views='+json.dumps(views,separators=(',',':'))+';')
print(len(views),'views',(base/'assets/views.js').stat().st_size//1024,'KB')
