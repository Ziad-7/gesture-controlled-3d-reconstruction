'use strict';
// Spread the original camera azimuths over two staggered arcs for the opening.
// The measured extrinsics are retained separately for the geometry demonstration.
const angles=plates.map((c,i)=>({i,a:Math.atan2(c.p[0],c.p[2]),h:c.p[1]})).sort((u,v)=>v.h-u.h);
const orbits=[];
let manualFit=0,fromFit=0,fitTime=-10;
const fitAt=()=>mix(fromFit,manualFit,S(0,.7,time-fitTime));
for(const [ring,group] of [angles.slice(0,14),angles.slice(14)].entries()){
 group.sort((u,v)=>u.a-v.a).forEach(({i,a,h},j)=>orbits[i]={angle:2*PI*(j+.28)/group.length+(ring?.15:-.08),ring,h,a})
}
function orbitPhoto(c,i,push,t){
 const {angle,ring}=orbits[i],arrive=S(.12+.53*((i*11)%36)/36,.7+.28*((i*7)%37)/37,p);
 const phase=angle+.039*Math.sin(t*.23)+spin.y*.19;
 const theta=phase+.148*Math.sin(phase*2)+(1-arrive)*.88;
 const cs=Math.cos(theta),sn=Math.sin(theta),depth=.5+.5*Math.sin(theta*2+.71+ring);
 const x=960+cs*(ring?811:540)*(1+push*1.9)+(1-arrive)*760*Math.cos(3*theta);
 const y=488+sn*(ring?313:226)*(1+push*1.6)+cs*46+19*Math.sin(i*7+t*.49)+(1-arrive)*660*Math.sin(2*theta);
 const w=(ring?110:97)+depth*36+9*Math.sin(i*3.45);
 const tilt=new T.Euler(.46*sn-.1+.18*Math.sin(i*3)+spin.x*.23,-.65*cs+.13*Math.cos(i*.8)+.85*(1-arrive),.14*Math.sin(theta*3+i*.5)+.1*cs);
 const rect=[[-1,-1],[1,-1],[-1,1],[1,1]].map(([u,v])=>{
  const q=V(u*w*.5,-v*w*.375,0).applyEuler(tilt),z=1-q.z/390;
  return [x+q.x/z,y-q.y/z,z]
 });
 return {rect,arrive,brightness:.6+depth*.38}
}
const original={p:B.p,r:B.r},third=plates[optics.third],baseline=V(...B.p).distanceTo(V(...A.p));
const thirdRef={p:third.p,r:third.r};
// The unregistered camera floats beside the fixed camera in its own frame.
const planeSize=()=>1.42+1.09*S(11,12,p)-.87*S(12,13,p)-.22*S(14,15,p);
const fitNumber=()=>mix(fitAt(),3,S(13,14,p));
const fitQuats=optics.fits.map(h=>new T.Quaternion().setFromRotationMatrix(new T.Matrix4().setFromMatrix3(new T.Matrix3().set(...h.R.flat()))));
function poseFit(){
 const v=fitNumber(),i=Math.floor(v),j=Math.min(i+1,3),f=ease(v-i);
 const fit=S(12.42,13,p);
 const dir=V(...lerp(optics.fits[i].direction,optics.fits[j].direction,f)).normalize();
 const est=V(...A.p).addScaledVector(dir,baseline);
 const guess=V(...A.p).add(V(2.72,.12+.11*Math.sin(time*.9),.09*Math.cos(time*.7)));
 const rot=new T.Quaternion().setFromEuler(new T.Euler(.03*Math.cos(time*.8),-.06+.065*Math.sin(time*.83),.024));
 rot.slerp(fitQuats[i].clone().slerp(fitQuats[j],f),fit);
 // A rigid change in pose carries the pinhole, frame and bearing together.
 const test=poseSweep();
 guess.x+=test*.54;guess.y+=test*.27;
 rot.premultiply(new T.Quaternion().setFromEuler(new T.Euler(.075*test,.40*test,-.095*test)));
 const refine=S(14,15,p);
 B.p=lerp(guess.lerp(est,fit).toArray(),original.p,refine);
 B.r=blend(A.r.map(r=>V(...r).applyQuaternion(rot).toArray()),original.r,refine);
 // Interpolate into the refined multi-view solution. Perturbation exaggerated for teaching.
 const offset=S(17,18,p)*(1-S(18,19,p));
 third.p=lerp(thirdRef.p,thirdRef.p.map((x,j)=>x+[.53,-.29,.25][j]),offset);
 third.r=thirdRef.r.map(r=>V(...r).applyAxisAngle(V(0,1,0),offset*.092).toArray());
}
function poly(vs,fill,stroke=null,width=1){
 ctx.beginPath();vs.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();ctx.fillStyle=fill;ctx.fill();
 if(stroke){ctx.lineWidth=width;ctx.strokeStyle=stroke;ctx.stroke()}
}
function planeEnds(c,n){
 const ends=[];
 for(const [i,j] of [[0,1],[1,3],[3,2],[2,0]]){
  const v=n.dot(V(...c.r[i])),u=n.dot(V(...c.r[j]));
  if(u*v>0)continue;
  const t=v/(v-u);
  ends.push(at(c,mix(i%2,j%2,t)*1200,mix(i>>1,j>>1,t)*900))
 }
 return ends
}
function ray(c,x,y){
 return V(...lerp(lerp(c.r[0],c.r[1],x/1200),lerp(c.r[2],c.r[3],x/1200),y/900))
}
function illustratePose(a,b){
 if(p>=15)return;
 const f=fitNumber(),trial=Math.round(f),test=optics.fits[trial];
 // Show bearings after the two frusta have settled. Only a hypothesized pose
 // puts those bearings into the same frame. No computed 3D point appears yet.
 const travel=S(12,12.5,p),agree=S(13.6,14,p);
 const strands=[pick,...[8,31,67,95,138].map(i=>validPairs[i])];
 layer(travel*(1-S(14,14.86,p)),()=>{
   for(const [i,row] of strands.entries()){
    const k=scan.keys[row[0]],h=S(.065*i,.64+.065*i,travel);
    const ra=ray(A,...k),rb=ray(B,row[1],row[2]);
    const pa=at(A,...k),pb=at(B,row[1],row[2]);
    for(const [camera,dir,hit,color] of [[A,ra,pa,orange],[B,rb,pb,amber]]){
     const end=project(V(...camera.p).addScaledVector(dir,4.36+1.49*S(0,2,f)).toArray());
     layer(i===0?S(12.25,12.5,p):.39,()=>{
       line(project(camera.p),hit,color,i===0?2:1.5);
       dot(...hit,i===0?4:3,white);
       segment(hit,end,h,color,i===0?2.9:1.5)
     })
    }
    if(i===0){
     const normal=V(...B.p).sub(V(...A.p)).cross(ra);
     const ends=planeEnds(B,normal);
     if(ends.length===2)layer(S(12.7,13,p),()=>line(...ends,orange,3.4))
    }
   }
 });
 layer(S(12.52,13,p)*(1-S(14,14.5,p)),()=>{
  // Distances from observed pixels to the epipolar lines for this fit.
  for(let i=0;i<scan.pairs.length;i+=6){
   const row=scan.pairs[i],k=scan.keys[row[0]];
   const ends=planeEnds(B,V(...B.p).sub(V(...A.p)).cross(ray(A,...k)));
   if(ends.length!==2)continue;
   const hit=at(B,row[1],row[2]),u=V(...ends[1]).sub(V(...ends[0])),v=V(...hit).sub(V(...ends[0]));
   const closest=lerp(ends[0],ends[1],clamp(v.dot(u)/u.lengthSq()));
   line(hit,closest,'#ff775298',1.1)
  }
  for(let j=0;j<271;j++){
   const x=101+j*1.9;
   line([x,688],[x,708],j<test.votes?orange:'#ffffff29',1.4)
  }
  label('GEOMETRIC INLIERS',100,753,orange,'left',17);
  txt(test.votes+' / 271',97,817,65,white,550,'left',-2);
  label('FIT 0'+(trial+1)+'    /    '+test.angle.toFixed(1)+'° ROTATION',100,892,amber);
  layer(1-S(13,13.36,p),()=>label('PRESS 1–4 TO COMPARE ESTIMATES',100,963,soft,'left',16,1.6))
 })
}
function registration(final){
 if(introBeat>2)layer(S(2.46,2.91,introBeat),()=>copy(12,12,99,340,'Where is|camera two?',['We fix view 30 as the reference.','The position and rotation of','view 32 are still unknown.'],'TWO CALIBRATED CAMERAS',70));
 copy(13,13,99,296,'Test a pose',['Five matches give candidates for E.','RANSAC tests each candidate','against all 271 matches.'],'ESSENTIAL MATRIX',68);
 layer(by(13,13),()=>lines(['A match is an inlier if it lies close','to its predicted epipolar line.'],101,535,26));
 copy(14,14,99,295,'A relative pose',['165 matches support this estimate.','From E, we choose the pose that','places the points in front of','both cameras.'],'GEOMETRIC CONSENSUS',66);
 layer(by(14,14),()=>label('TRANSLATION SCALE UNKNOWN',99,606,amber,'left',18));
 if(p<=17)return;
 layer(S(17,18,p)*(1-final),()=>{
  const o=project(third.p),t=S(17,18,p);
  for(const c of third.xy)line(c,o,'#ffbe7caa',1.4);
  glow(...o.slice(0,2),43);dot(...o.slice(0,2),6);
  label('VIEW '+third.id,o[0]+30,o[1]+3,orange);
  for(let j=0;j<optics.ids.length;j++){
    const id=optics.ids[j],hit=project(xyz.slice(id*3,id*3+3).map((x,k)=>x+(1-S(18,19,p))*.072*Math.sin(k*7+j*47))),v=S((j%18)*.035,.38+(j%18)*.035,t);
    if(j%4===0)line(o,lerp(o,hit,v),'#ff994764',1.4);
    dot(hit[0],hit[1],v*3.3,amber)
  }
 });
 copy(18,18,93,345,'A new view',['PnP fits a camera to known 3D','landmarks and their observed','pixels in another photograph.'],'PERSPECTIVE-N-POINT',68);
 copy(19,19,93,344,'Bundle|adjustment',['Refine cameras and 3D points','together to reduce the distance','between predicted and observed','pixels.'],'JOINT REFINEMENT',68);
 layer(by(19,19),()=>label('0.191 PX   /   MEDIAN RESIDUAL',96,737,amber));
}
function sparseTitle(alpha){
 layer(alpha,()=>{
  txt('8,085',1406,407,114,white,520,'left',-6);
  txt('sparse points',1410,510,49,white,500,'left',-1.8);
  label('36 REGISTERED VIEWS',1413,606,orange,'left',19);
  txt('DTU   /   Scan 24',1411,668,29,soft,450,'left',-.2);
  label('DRAG TO ORBIT     /     SCROLL TO ZOOM',90,985,soft,'left',16,1.5)
 })
}
