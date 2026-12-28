"""Pack exact mesh topology, texture atlases, support distances, sculptures and hand observations."""
from pathlib import Path
import numpy as np, io, json, base64, trimesh, fitz
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
base=Path(__file__).resolve().parents[1]
w=base/'work'
root=base.parent
out=base/'assets'
report=fitz.open(root/'SUBMISSION/Report.pdf')
def pic(k):return Image.open(io.BytesIO(report.extract_image(k)['image'])).convert('RGB')
def image(im,q=93):
    b=io.BytesIO()
    im.save(b,'JPEG',quality=q,subsampling=0)
    return encode(b.getvalue())
def encode(b):return base64.b64encode(b).decode()
def array(a,d):return encode(np.asarray(a,dtype=d).tobytes())
def js(path,name,obj):(out/path).write_text('const '+name+'='+json.dumps(obj,separators=(',',':'))+';')
def pack():
    cams=json.loads((w/'sparse/scan24/cameras.json').read_text())['cameras']
    D=np.diag([1,-1,-1]);R=D@cams[22]['R'];org=np.array([-.49,-.06,5.68])
    models=[]
    for name in ['scan24','scan40','scan55','keyboard','figurine','scan37','scan65']:
        path=root/'results/models'/name
        m=trimesh.load(path/'mesh_textured.glb',force='mesh',process=False)
        solid=trimesh.load(path/'mesh.ply',process=False)
        clean=trimesh.load(path/'cleaned_point_cloud.ply',process=False)
        quality=json.loads((path/'quality.json').read_text())
        stats=json.loads((path/'result.json').read_text())
        rot,origin=D,solid.bounds.mean(0)
        if name=='scan24':
            rot,origin=R,org
            (out/'dense.js').write_text('const denseData="'+array((clean.vertices-org)@R.T,'<f4')+'";')
        if name=='scan65':rot=np.diag([-1,-1,1])@Rotation.from_euler('yx',[181,-12],degrees=True).as_matrix()
        if name=='figurine':rot=D@Rotation.from_euler('x',-22.5,degrees=True).as_matrix()
        texture=m.visual.material.baseColorTexture.convert('RGB')
        texture.thumbnail((3072,3072),Image.Resampling.LANCZOS)
        support=cKDTree(clean.vertices).query(m.vertices)[0]/quality['spacing']
        item=dict(uv=array(np.rint(m.visual.uv*65535),'<u2'),atlas=image(texture,94),
            support=array(np.clip(support*48,0,255),'u1'),points=stats['clean_points'],
            triangles=quality['triangles'],holes=quality['holes'],f=round(quality['fscore'],3),
            iou=round(quality['silhouette_iou'],3),views=stats['views_registered'],total=stats['views_total'],
            method=stats['surface_choice']['method'],coverage=stats['surface_choice']['depth_coverage'])
        v=(m.vertices-origin)@rot.T
        n=solid.vertex_normals[cKDTree(solid.vertices).query(m.vertices)[1]]
        item.update(name=name,pos=array(np.rint(v*10000),'<i2'),idx=array(m.faces,'<u4'),norm=array(np.rint((n@rot.T)*126),'i1'))
        assert abs(v).max()<3.27
        print(name,len(m.faces),np.ptp(v,axis=0).round(2),flush=True)
        models.append(item)
    names=['essmat','ziad','hesham','fathallah','wageeh']
    js('portraits.js','portraitPNGs',[encode((out/'meshy'/(name+'.png')).read_bytes()) for name in names])
    js('collection.js','collection',models)
if __name__=='__main__':
    pack()
    js('evidence.js','evidence',dict(viewer=image(pic(160)),skull=image(pic(84))))
