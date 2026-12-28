from pathlib import Path
import numpy as np,cv2,trimesh
lab=Path(__file__).resolve().parent
work=lab.parent/'work/heads'
work.mkdir(parents=True,exist_ok=True)
names='essmat ziad hesham fathallah wageeh'.split()
app=lab.parents[1]/'app/assets/team/busts'
app.mkdir(exist_ok=True)
(lab/'Color').mkdir(exist_ok=True)
for i,(name,photo) in enumerate(zip(names,'Essmat Rabie Hesham Fathallah Wagih'.split())):
 m=trimesh.load(lab/'Lite'/(name+'.glb'),force='mesh',process=False)
 im=cv2.imread(str(lab/'Lite-inputs'/(photo+'.png')))
 h,w=im.shape[:2];im=cv2.resize(im,(round(300*w/h),300))
 im=cv2.copyMakeBorder(im,0,0,(301-im.shape[1])//2,(300-im.shape[1])//2,0)
 cv2.imwrite(str(work/f'l{i}-3.jpg'),im)
 # Projection coordinates on a 300-unit orthographic reference plate
 x,y,z=(150+m.vertices*[150,-150,-150]).T
 cx,eye,half,lip,chin,fore,ear,px,py,pw,pl,pc,ph,neck,top,cloth=[
 (162,94,17,128,161,49,132,170,109,20,151,188,61,209,158,[46,45,53]),
 (150,102,17,137,175,63,129,148,114,21,157,202,70,216,166,[107,44,53]),
 (143,77,15,113,141,33,138,151,102,22,149,188,49,189,132,[105,135,162]),
 (143,74,15,106,131,40,132,144,98,21,147,183,52,162,104,[23,82,86]),
 (146,82,16,114,143,32,136,151,105,21,152,188,43,177,124,[182,163,144])][i]
 def s(a):return np.clip(.5+a,0,1)
 def mix(a,b,t):return a+(np.asarray(b)-a)*t[:,None]
 d=x-cx;u=abs(d);r=ear-z
 # Fit features independently along both axes
 vv=np.interp(y,[0,fore,eye,lip,chin,neck,293],[0,ph,py,pl,pc,pc+32,300])
 uu=px+d*pw/half
 rgb=np.vstack([cv2.remap(im,a.astype('f')[:,None],b.astype('f')[:,None],1)[:,0,::-1] for a,b in zip(np.array_split(uu,10),np.array_split(vv,10))])
 skin=np.array([191,135,106]) + np.zeros_like(rgb,float)
 pigment=(rgb*[1.10,1.09,1.02]+[9,8,6])
 if i==1:pigment=pigment*[1.03,.98,.9]
 line=fore+np.maximum(0,u-half)*.65
 hair=s((line-y)/4)+s((eye+9-y)/6)*s((u-half*2.32)/4)
 hair=np.maximum(hair,s((eye+np.clip(9-r,0,56)*.97-y)/6)*s((18-r)/9))
 hair=np.maximum(hair,s((-12-r)/6)*s((chin-9-y)/6))
 skin=mix(skin,[38,31,32],np.minimum(hair,1))
 if i==1:skin=mix(skin,[47,36,34],s((y-lip-12+u*.57)/6)*s((r-4)/6)*s((chin-y)/3))
 face=s((half*2.22-u-np.maximum(y-lip,0)*.36-np.maximum(eye-y-15,0)*.16)/8)*s((r-24)/18)*s((y-fore+7)/10)*s((chin-y-1)/7)
 face*=1-s((rgb.min(1).astype(float)-136)/36)*s((u-half*1.25)/6)
 skin=mix(skin,pigment,face)
 skin*=1-.20*s((y-chin+4)/8)[:,None]
 if i in (1,4):skin=mix(skin,[52,44,43],s((2-abs(y-eye+3))/1.8)*s((u-34)/2)*s((r+2)/3))
 # Collar follows front opening around to nape
 edge=neck-np.minimum(neck-top,np.maximum(u*.89+np.maximum(u-25,0)*2,(z-100)*.7))
 edge=np.maximum(edge,chin-10-(np.maximum(z-ear,0)*.48))
 edge=np.where((u>38)&(y>chin),top,edge)
 garment=np.zeros_like(skin)+cloth
 if i==2:
  width=np.maximum(5,31-(y-176)*.085)
  mid=146-(y-185)*.10
  garment=mix(garment,[33,34,41],s((width-abs(x-mid))/2)*s((131-z)/4))
  garment=mix(garment,[222,204,175],s((13-abs(abs(x-mid)-width-7))/3)*s((131-z)/8)*s((201-y)/6+(x<mid)*20))
 if i==4:garment=mix(garment,[39,35,38],s((np.maximum(2,188-y)-abs(x-150))/1.7)*s((110-z)/3))
 col=mix(skin,garment,s((y-edge)/3))
 # Keep equal chest depth, taper the uneven scan bottoms into a level base
 Y=np.interp(y,[0,eye,chin,284,300],[0,85,150,283,283])
 Y=np.where(y<chin,150+(y-chin)*[.91,.82,1.02,1.10,.99][i],Y)
 Y=np.where(Y>275,283-(283-Y)**2/8,Y)
 m.vertices=np.column_stack((x-cx+np.clip((y-chin)/100,0,1)*(cx-150),146-Y,150-z))/150
 m.visual.vertex_colors=np.clip(col,0,255).astype('u1')
 v=m.vertices*1.9
 colors=m.visual.vertex_colors.copy()


 m.visual.vertex_colors=np.rint(255*(colors/255.)**2.2).astype('u1')
 m.export(lab/'Color'/(name+'.glb'),include_normals=True)
 m.visual.vertex_colors=colors
 m.vertices=m.vertices[:,[0,2,1]]*[1,-1,1]
 m.export(work/f'sculptl{i}.ply',vertex_normal=False)
 m.vertices=m.vertices*1.9
 m.vertices[:,2]-=m.vertices[:,2].min()
 m.export(app/(name+'.ply'),vertex_normal=False)
