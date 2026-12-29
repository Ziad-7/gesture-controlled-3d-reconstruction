'use strict';
// The extra stops share slide 13, keeping every subsequent cue number intact.
let introBeat=0;
const searchWeight=()=>S(9.54,10,p)*(1-S(10,10.84,p));
const opticalZoom=()=>p>=12&&p<13?S(0,.57,introBeat)*(1-S(1,2,introBeat)):0;
const poseSweep=()=>S(2.47,3,introBeat)*(1-S(12,12.42,p))*(.38+.62*Math.sin(time*1.18));
const rimRed='#ff5b44';

function introPlate(c,q){
 const k=searchWeight();
 if(k){
  const side=c===A?-1:1;
  // Tilt the existing textured plates, retaining homogeneous depth for the pixel marks.
  const corners=flat(0,0,688).map(([x,y])=>{
   const v=V(x,-y,0).applyEuler(new T.Euler(-.52,-side*.39,side*.09));
   const z=1-v.z/1720;
   return [960+side*475+v.x/z,625-v.y/z,z]
  });
  return blend(q,corners,k)
 }
 const z=opticalZoom();
 if(!z)return q;
 if(c===B)return blend(q,flat(2460,562,895),z);
 // Normalize depth before interpolating toward the orthographic close-up.
 const d=q.reduce((n,a)=>n+a[2]/4,0);
 return blend(q,[[0,0],[1200,0],[0,900],[1200,900]].map(v=>[...sensor(...v),d]),z)
}

// A conjecture, deliberately independent of the recovered landmark.
function hypothesis(t){
 const v=V(290*Math.sin(t*.85),56*Math.cos(t*1.43),255*Math.sin(t*1.31));
 const scale=1200/(1200-v.z);
 return [960+v.x*scale,311+v.y*scale,scale]
}
function drawSearch(){
 const w=searchWeight(),a=at(A,...scan.keys[pick[0]]),b=at(B,pick[1],pick[2]);
 layer(w,()=>{
  const [x,y,r]=hypothesis(time);
  const end=lerp(a,b,.5);
  const point=lerp(end,[x,y],w);
  for(let i=22;i>0;i--){
   const q=hypothesis(time-i*.037);
   layer(.34*S(.72,1,w)*(1-i/23),()=>dot(q[0],q[1],r*3,amber))
  }
  for(const v of [a,b]){
   line(v,point,'#ffbd7cb0',1.7,[6,9]);mark(v,15)
  }
  const [u,v]=point;
  glow(u,v,90*r,'#ff6927',.93);dot(u,v,9*r,white);dot(u,v,20*r,amber,true,1.8);
  label('P  ?',u+30*r,v+6,amber,'left',21,1);
  layer(S(.4,.9,w),()=>{
   txt('Where is the 3D point?',960,159,60,white,550,'center',-2);
  txt('Two matching pixels. One unknown position in space.',960,986,29,soft,450,'center',-.3)
  })
 })
}

// Orthographic observer looking at the virtual image plane. Sensor coordinates
// are in processed pixels. Local +Z points from the optical center to the plane.
const sensorScale=.545, yawK=.46, pitchK=.41;
function sensor(x,y,z=0){
 const u=(x-600)*sensorScale,v=(y-450)*sensorScale,d=z*sensorScale;
 return [1375+u*Math.cos(yawK)+d*Math.sin(yawK),
         430+v*Math.cos(pitchK)+(u*Math.sin(yawK)-d*Math.cos(yawK))*Math.sin(pitchK)]
}
// DTU scan 24, view 30. Scale the measured intrinsics by 1200/1600.
// Use the same fractional focal length change in both pixel axes.
function opticalModel(){
 const trial=introBeat<1?S(.49,.72,introBeat)*(1-S(.75,1,introBeat)):0;
 const offset=trial+(12 in lab.value?val(12):0);
 const fx=2169.25*(1-.31*offset),fy=2162.38*(1-.31*offset);
 const cx=617.4+161*offset,cy=464.3-129*offset;
 return {fx,fy,cx,cy,origin:sensor(cx,cy,-fx),center:sensor(cx,cy),offset}
}

function measure(a,b,name,sign=1){
 const dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy)||1;
 const x=-dy/len*sign,y=dx/len*sign;
 line(a,b,amber,2);
 for(const [u,v] of [a,b])line([u-7*x,v-7*y],[u+7*x,v+7*y],amber,2);
 txt(name,(a[0]+b[0])/2+24*x,(a[1]+b[1])/2+24*y+6,22,amber,560,'center')
}
function drawCalibration(k,hit){
 const {cx,cy,fx,fy,center,origin,offset}=k;
 const right=sensor(1320,cy),top=sensor(cx,-86);
 line(sensor(0,0),sensor(0,-86),'#ffddaf88',1.4,[4,6]);
 line(center,top,'#ffddafbd',1.7,[4,6]);
 line(sensor(1200,0),sensor(1320,0),'#ffddaf88',1.4,[4,6]);
 line(center,right,'#ffddafbd',1.7,[4,6]);
 measure(sensor(0,-86),top,'cₓ',-1);
 measure(sensor(1320,0),right,'cᵧ',-1);
 measure(origin,center,'f',1);
 dot(...center,5,amber);dot(...center,12,amber,true);
 line(origin,hit,white,2.25);mark(hit,10);
 dot(...origin,7,white);glow(...origin,46);
 label('PINHOLE',origin[0]+21,origin[1]+22,white,'left',18);
 label('VIEW 30   /   CAMERA INTRINSICS',96,199,orange,'left',18);
 txt('Inside one camera',93,286,62,white,550,'left',-2.5);
 lines(['The pinhole is the start of the ray.','The principal point is where the optical','axis meets the image plane.'],98,357,27);
 const x=212,y=530;
 txt('K =',96,y+69,44,white,480);
 for(const [u,sgn] of [[x,1],[x+493,-1]]){
  line([u,y-35],[u,y+153],soft,2);
  for(const v of [y-35,y+153])line([u,v],[u+15*sgn,v],soft,2)
 }
 const vals=[[fx,0,cx],[0,fy,cy],[0,0,1]];
 vals.forEach((row,i)=>row.forEach((v,j)=>label(v>1?v.toFixed(1):String(v),x+94+151*j,y+10+i*57,v>1?amber:soft,'center',27,0)));
 label(Math.abs(offset)<.001?'CALIBRATED    /    1,200 × 900 PX':'SIMULATED    /    1,200 × 900 PX',x+246,730,soft,'center',16,1.45);
 txt('fₓ and fᵧ measure focal length in pixels.',98,807,26,white,470,'left',-.3);
 txt('cₓ and cᵧ locate the principal point.',98,849,26,white,470,'left',-.3)
}
function drawRig(){
 const zoom=opticalZoom(),k=opticalModel(),build=S(11.22,11.88,p),rays=S(2,2.65,introBeat);
 const blendOut=S(12.08,12.55,p);
 layer(1-blendOut,()=>{
  for(const c of [A,B]){
   const first=c===A,ghost=first?1:1-zoom;
   if(ghost<.001)continue;
   const o=first?lerp(project(A.p).slice(0,2),k.origin,zoom):lerp(project(B.p),[2460,1240,1],zoom);
   const hit=first?at(A,...scan.keys[pick[0]]):at(B,pick[1],pick[2]);
   layer(ghost,()=>{
    const loop=[0,1,3,2,0];
    for(let j=0;j<4;j++){
     const corner=c.xy[loop[j]],next=c.xy[loop[j+1]];
     const h=clamp((p-11)*6-j*.64);
     if(h>0)line(corner,lerp(corner,next,h),rimRed,2.8);
     if(build>0)line(corner,lerp(corner,o,build),first?'#ff9371bd':'#ffa565c9',1.75,first?[]:[8,6])
    }
    mark(hit,11);
    layer(build*(1-zoom),()=>{
     glow(o[0],o[1],47);dot(o[0],o[1],6,white);
     label('VIEW '+c.id+(first?'':'  ?'),o[0]+(first?-24:24),o[1]+5,amber,first?'right':'left',18)
    });
    if(rays){
     const dir=first?ray(A,...scan.keys[pick[0]]):ray(B,pick[1],pick[2]);
     const end=project(V(...c.p).addScaledVector(dir,mix(5.9,4.36,S(12,12.4,p))).toArray());
     const color=first?orange:amber;
     line(o,lerp(o,hit,clamp(rays*2)),color,2.6);
     if(rays>.5)segment(hit,end,2*rays-1,color,3.3)
    }
   })
  }
  layer(S(11.64,12,p)*(1-S(0,.32,introBeat)),()=>{
   label('FROM PIXELS TO DIRECTIONS',100,275,orange);
   txt('Where does',96,372,68,white,540,'left',-2.5);
   txt('each ray start?',96,445,68,white,540,'left',-2.5);
   lines(['Trace a line from the pinhole','through the matched pixel in','each image.'],101,531,29)
  });
  layer(S(.88,1,zoom),()=>drawCalibration(k,at(A,...scan.keys[pick[0]])));
  layer(S(1.62,2,introBeat)*(1-S(2.04,2.46,introBeat)),()=>{
   label('CALIBRATION   /   BOTH VIEWS',99,270,orange);
   txt('Two bearings',96,366,66,white,550,'left',-2.4);
   lines(['K converts each pixel into a ray','in its own camera frame.','How do we bring the rays','into the same 3D space?'],100,449,28);
   txt('d  ∝  K⁻¹ x',98,686,46,amber,510)
  })
 })
}
