'use strict';
// Cues left out of the talk. Their scenes are still here: empty this set to bring them back.
const skipped=new Set([30,31,32,33,40]);
const allChapters=['Opening','Image acquisition','Feature extraction','Feature matching','Camera geometry','Triangulation','Registration','Dense stereo','Surface & texture','Model gallery','Evaluation','Phone captures','Hand recognition','Gesture controls','The team'];
const allStops=[0,1,4,7,10,15,18,21,24,28,29,32,34,37,41];
const openCues=allStops.map((a,i)=>{for(let n=a;n<(allStops[i+1]??43);n++)if(!skipped.has(n))return n;return -1});
const chapters=allChapters.filter((_,i)=>openCues[i]>=0),stops=openCues.filter(n=>n>=0),chapterFor=n=>stops.findLastIndex(x=>n>=x);
const lastCue=42;
const shownCues=Array.from({length:lastCue+1},(_,i)=>i).filter(n=>!skipped.has(n)),cueNumber=n=>shownCues.filter(k=>k<=n).length;
const orange='#ff8545',white='#faf6ed',soft='#ccc6bc',amber='#ffc496',dark='#08090a';
const key=scan.keys[scan.feature],good=scan.pairs.find(r=>r[0]===scan.feature),bad=scan.amb;
let pick=good,hover=null;
const validPairs=scan.pairs.filter(row=>scan.landmarks[row[0]]);
function nearest(x,y){
 let best=null,dist=Infinity;
 for(const row of validPairs){
   const u=at(A,...scan.keys[row[0]]),d=Math.hypot(x-u[0],y-u[1]);
   if(d<dist){best=row;dist=d}
 }
 return best;
}
function layer(alpha,draw){
 if(alpha<.001)return;ctx.save();ctx.globalAlpha*=clamp(alpha);draw();ctx.restore()
}
function txt(s,x,y,size,color=white,weight=500,align='left',spacing=0,mono=false){
 ctx.font=mono?size+'px Plex':weight+' '+size+'px Manrope';ctx.textAlign=align;ctx.textBaseline='middle';
 ctx.letterSpacing=spacing+'px';ctx.fillStyle=color;ctx.fillText(s,x,y);
}
const label=(s,x,y,color=soft,align='left',size=18,spacing=2)=>txt(s,x,y,size,color,400,align,spacing,true);
function line(a,b,color=orange,width=2,dash=[]){
 ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.strokeStyle=color;ctx.lineWidth=width;
 ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([])
}
function dot(x,y,r,color=white,ring=false,width=1.6){
 if(r<=0)return;ctx.beginPath();ctx.arc(x,y,r,0,2*PI);
 if(ring){ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()}else{ctx.fillStyle=color;ctx.fill()}
}
function glow(x,y,r=40,color='#ff711a',amount=.6){
 const a=ctx.createRadialGradient(x,y,0,x,y,r);a.addColorStop(0,color);a.addColorStop(.27,color+'68');a.addColorStop(1,color+'00');
 layer(amount,()=>{ctx.fillStyle=a;ctx.fillRect(x-r,y-r,2*r,2*r)})
}
function mark([x,y],r=16,c=orange){
 glow(x,y,2.6*r,c);dot(x,y,r,'#00000090',true,4);dot(x,y,r,c,true,2);dot(x,y,4,white);
}
function segment(a,b,t,col=orange,w=2){
 const end=lerp(a,b,t);line(a,end,col,w);if(t>.01&&t<.999){glow(...end.slice(0,2),25);dot(end[0],end[1],3,white)}
}
function header(){
 const n=chapterFor(step);
 layer(S(.3,.95,p),()=>{
  txt('DUST',82,68,28,white,800,'left',4);
  line([213,55],[213,82],'#ffffff60',1);
  label(String(n+1).padStart(2,'0')+'   '+chapters[n].toUpperCase(),248,69,orange);
  label(String(cueNumber(step)).padStart(2,'0')+'  /  '+shownCues.length,1837,69,soft,'right',18,1);
 })
}
const by=(a,b,tail=.32)=>S(a-.65,a,p)*(1-S(b,b+tail,p));
function copy(a,b,x,y,title,lines=[],eyebrow='',size=71,align='left'){
 let v=by(a,b,.45)*textFade();if(v<.001)return;
 y+=24*(1-v);
 layer(v,()=>{
  if(eyebrow)label(eyebrow,x,y-size*.99,orange,align,19);
  title.split('|').forEach((s,i)=>txt(s,x,y+i*size*1.05,size,white,560,align,-size*.045));
  lines.forEach((s,i)=>txt(s,x,y+(title.split('|').length-1)*size*1.05+size*.94+i*40,29,soft,450,align,-.35));
 })
}
const lag=(v,a,b)=>S(a,b,v);
function render(t){
 time=t;ctx.clearRect(0,0,W,H);ctx.lineCap='round';
 for(const c of plates)c.obj.visible=false;
 resetExhibit();
 if(p>20){exhibit(t);return}
 const a=S(0,1,p),push=S(1,2,p),prep=S(2,3,p),detail=S(4,5,p),hist=S(5,6,p),split=S(6,7,p),pose=S(11,12,p),final=S(19,20,p);
 const intro=clamp(p+1), f=figure.material.uniforms;
 fx.clock.value=t;fx.level.value=p;fx.px.value=ctx.canvas.width/W;
 fx.focus.value.set(mix(1.24,.59,a),.56);fx.intensity.value=(.4+.6*intro)*(1-.7*push)+.25*final;
 f.morph.value=a;f.vanish.value=push;f.intro.value=intro;figure.visible=p<2;cloud.visible=p>14;
 cloud.material.uniforms.ghost.value=S(14,15,p)*.13*(1-final);
 cloud.material.uniforms.grow.value=S(19,19.98,p)*1.015;
 if(p<2){
  const entry=1-S(-1,0,p);
  camera(mix(1320,960,a)-push*290,535-43*a, mix(4.05,12.95,a)-entry*1.7-push*1.1,
   -.025+.265*a+.04*Math.sin(t*.39)+spin.x, -.36+.085*Math.sin(t*.28)+a*.19+entry*1.12+spin.y+push*.41,[0,0,0],.05*(1-a));
  // Dolly around the skull, then move out along the capture arc.
  basis.position.z/=spin.z;figure.position.copy(basis.position);
  if(p>0){
   for(const [i,c] of plates.entries()){
    const {rect,arrive,brightness}=orbitPhoto(c,i,c===A?0:push,t);
    if(c!==A)plate(c,rect,arrive*(1-S(1.18,1.83,p)),-.04,-.04,brightness,.42);
    else if(p<1)plate(c,rect,arrive,-.04,-.04,1,1);
    c.start=rect;
   }
  }
 }
 if(p>=11){
   poseFit();
   const lean=S(11,12,p)*.07+.71*S(12,13,p)+.22*S(14,15.8,p),swing=S(16,17,p);
   const orbit=S(17,18,p);
   const unknown=1-S(12,13,p),firstTest=S(12,13,p)*(1-S(0,1,fitNumber()));
   camera(mix(1190,745,final)-125*unknown,mix(516,541,final)-155*firstTest,mix(7.68+.07*S(12,13,p)+1.65*firstTest+3.47*lean+.82*swing+orbit*2.9,6.44,final)/spin.z,
     mix(.30+.65*lean-.17*swing-orbit*.46,.19,final)+spin.x+.03*Math.sin(t*.32),
     mix(-.22+.27*firstTest+.085*lean-.23*swing+orbit*.10,-.22+.31*Math.sin(t*.22),final)+.05*Math.sin(t*.31)+spin.y,
     lerp([1.25,.22+orbit*.72,3.54-.79*lean-orbit*.33],[0,0,0],final),-.07*(1-final));
 }
 if(p>=1&&p<20){
  const fit=flat(935,532,1104);
  let rect=blend(A.start||fit,fit,push);
  if(p>=2){
   rect=blend(fit,flat(1170,535,1010),prep);
   const mag=mix(1010,10500,detail);
   const cx=mix(1170,1240-(key[0]-600)*10500/1200,detail);
   const cy=mix(535,535-(key[1]-450)*10500/1200,detail);
   if(p>=3)rect=flat(cx,cy,mag);
   rect=blend(rect,flat(482,514,800),split);
   rect=blend(rect,plane(A,planeSize()),pose);
  }
  const color=mix(-.045,1.05,S(2.07,2.56,p))-.50*pose;
  const crop=mix(-.04,1.04,S(2.5,2.99,p))-1.1*pose;
  const dim=1-.24*S(3.3,4,p)-.39*detail+.35*split-.25*S(8.3,9,p)+.15*S(10,11,p)+.28*pose;
  const insert=opticalZoom();
  plate(A,introPlate(A,rect),1-final,color-.6*pose,crop,dim+.11*searchWeight(),(1-push)+pose*.85*(1-insert));
  if(p>6){
   let other=flat(1438+(1-split)*970,514,800);
   plate(B,introPlate(B,blend(other,plane(B,planeSize()),pose)),split*(1-final)*(1-insert),1.05-1.1*pose,1.04-1.1*pose,dim+.11*searchWeight(),pose*.85)
  }
 }
 if(p>17)plate(third,plane(third,1.63),S(17,18,p)*(1-final),-.1,-.1,.9,.8);
 gl.render(world,lens);
 if(p<1)opening();
 if(p>0&&p<5)acquire();
 if(p>3&&p<7)features(detail,hist,split);
 if(p>6&&p<12)matching();
 if(p>11)layer(1-look.k,()=>geometry(pose,final));
 header();
}
function opening(){
 const v=S(-.53,-.09,p)*(1-S(0,.45,p));
 if(p<-.025||p>.01)titleDust();
 layer(v,()=>{
  label('CSE 353    /    COMPUTER VISION',143,310,orange,'left',20,3.6);
  txt('DUST',125,488,242,white,760,'left',-9);
  txt('Gesture-controlled 3D reconstruction',143,665,36,soft,450,'left',-.8);
 });
 layer(S(-.98,-.26,p)*(1-S(0,.51,p)),()=>{
   const count=650;
   for(let j=0;j<count;j++){
    const u=Math.sin(j*543.86)*.5+.5,w=Math.sin(j*51.33),fade=1-S(-.46,-.02,p);
    const x=620+u*430+fade*430*w;
    const y=460+Math.sin(j*135.46+time*.16)*130+w*80+fade*280*Math.cos(j*166.);
    dot(x,y,.6+1.1*u,'#ffb673'+(fade>.1?'83':'34'))
   }
 })
}
// Seed the opening letters from the actual typography after the local font loads.
let letters;
function titleDust(){
 if(!letters){
  const buf=document.createElement('canvas');buf.width=840;buf.height=650;
  const g=buf.getContext('2d');g.font='760 242px Manrope';g.textBaseline='middle';g.letterSpacing='-9px';g.fillText('DUST',125,488);
  const pixels=g.getImageData(0,0,840,650).data;
  letters=[];
  for(let y=335;y<650;y+=3)for(let x=104;x<840;x+=3){
    if(pixels[(y*840+x)*4+3]>128)letters.push([x,y,random(),random(),random()])
  }
 }
 const drift=1-S(-.95,-.24,p)+S(0,.63,p);
 layer(S(-.99,-.61,p)*(1-S(-.25,-.02,p)+S(.01,.2,p))*(1-S(.3,.65,p)),()=>{
  for(const [x,y,r,j,z] of letters){
   const d=drift*(.39+j);
   const xx=x+d*((r-.32)*900+160*Math.cos(9*z+time)),yy=y+d*((z-.5)*760+72*Math.sin(5*r+time));
   ctx.fillStyle=r<.48?'#ff904bd9':'#fff1cbe5';ctx.fillRect(xx,yy,1+z*2,1+z*2)
  }
 })
}
function acquire(){
 layer(by(1,1,.4),()=>{
  label('DTU  /  SCAN 24',960,911,orange,'center',17);
  txt('36 views of one house',960,967,51,white,530,'center',-2.7);
 });
 layer(S(1.56,2,p)*(1-S(2,2.32,p)),()=>{
  label('VIEW 30',383,983,orange);
  label('1,600 × 1,200 PX',1486,983,soft,'right');
 });
 copy(3,3,110,387,'Image|preparation',['Resize to 1,200 × 900 px.','Convert to grayscale.','Mask the background.'],'VIEW 30',74);
 copy(4,4,110,388,'2,967|keypoints',['SIFT locates distinctive patterns','at different scales.'],'VIEW 30   /   SIFT',75);
}
function features(detail,hist,split){
 const u=at(A,...key),x=u[0],y=u[1];
 layer((1-detail)*(1-S(4,4.6,p)),()=>{
  const reveal=S(3,4,p)*1.19;
  for(let i=0;i<scan.keys.length;i++){
   const [x,y,s,a]=scan.keys[i],v=clamp((reveal-x/1200-(i%13)*.008)*11);
   if(!v||keyHidden(s))continue;
   const [X,Y]=at(A,x,y);
   if(s<5.4){dot(X,Y,1.5*v,'#ffbd7dd0');continue}
   const r=clamp(s*.59,3,18)*v;
   dot(X,Y,r,'#ff8648d9',true,1.45);line([X,Y],[X+r*Math.cos(a*PI/180),Y+r*Math.sin(a*PI/180)],'#ffbb88',1.3);
  }
 });
 layer(detail*(1-split),()=>{
  const grad=ctx.createLinearGradient(0,0,1100,0);grad.addColorStop(0,'#080809');grad.addColorStop(.5,'#080809ed');grad.addColorStop(1,'#08080900');ctx.fillStyle=grad;ctx.fillRect(0,0,1100,H);
  const size=(A.xy[1][0]-A.xy[0][0])/1200*key[2]*6;
  const angle=key[3]*PI/180;
  ctx.save();ctx.translate(x,y);ctx.rotate(angle);
  const rad=size*1.05;
  dot(0,0,rad,'#ffe0b872',true,1.4);
  for(let i=0;i<72;i++){
    const a=i*PI/36,b=rad+(i%9===0?16:6);
    line([rad*Math.cos(a),rad*Math.sin(a)],[b*Math.cos(a),b*Math.sin(a)],'#ffdfbb8a',1.3)
  }
  layer(1-hist,()=>{
   // Local image derivatives, shown at their measured positions under the compass.
   layer(S(4.48,5,p),()=>{
    ctx.save();ctx.rotate(-angle);
    for(const [ix,iy,dx,dy] of scan.field){
     const scale=size/(key[2]*6),pos=[ix*scale,iy*scale];
     const len=Math.min(17,Math.hypot(dx,dy)*.12);
     if(len<2)continue;
     const z=Math.atan2(dy,dx),to=[pos[0]+len*Math.cos(z),pos[1]+len*Math.sin(z)];
     line(pos,to,'#ffddada6',1.55);
     for(const side of [-.5,.5])line(to,[to[0]-4*Math.cos(z+side),to[1]-4*Math.sin(z+side)],'#ffddada6',1.4)
    }
    ctx.restore()
   });
   const h=rad*S(4.38,5,p);
   line([0,0],[h,0],orange,5);line([h,0],[h-20,-12],orange,5);line([h,0],[h-20,12],orange,5);
  });
  layer(hist,()=>{
   const w=size/4;
   ctx.fillStyle='#120f0ce6';ctx.fillRect(-size/2,-size/2,size,size);
   for(let i=-2;i<=2;i++){
    line([-size/2,i*w],[size/2,i*w],'#ffcc9266',1.7);line([i*w,-size/2],[i*w,size/2],'#ffcc9266',1.7)
   }
   for(let i=0;i<16;i++){
    const a=[(i%4-1.5)*w,(Math.floor(i/4)-1.5)*w];
    dot(...a,w*.39,'#efcf9c2e',true);
    for(let j=0;j<8;j++){
      const z=scan.desc[i*8+j]/155,h=z*w*.41*S(i*.025,.5+i*.03,hist),theta=j*PI/4;
      line(a,[a[0]+h*Math.cos(theta),a[1]+h*Math.sin(theta)],z>.4?orange:amber,4)
    }
   }
  });
  ctx.restore();
 });
 layer(S(3.55,4,p)*(1-split),()=>mark(u,19+detail*3));
 copy(5,5,118,354,'Orientation',['SIFT uses local gradients to find','the dominant direction.'],'VIEW 30   /   WINDOW DETAIL',75);
 layer(by(5,5),()=>txt('90.55°',117,644,93,orange,400,'left',-4));
 copy(6,6,118,355,'128 values',['Each of the 16 cells records','eight gradient directions.'],'SIFT DESCRIPTOR',78);
 layer(by(6,6),()=>{
  const b=scan.desc;for(let i=0;i<b.length;i++){
   const x=120+i*4.95;line([x,705],[x,705-b[i]*.85],i%8<4?orange:amber,2.9)
  }
  label('4 × 4 CELLS     ×     8 BINS',120,760,soft)
 });
}
function matching(){
 const focus=S(10,11,p),away=S(11,12,p),test=S(7,8,p);
 layer(S(6.5,7,p)*(1-away),()=>{
  for(const c of [A,B]){
   const left=c===A,q=c.xy[left?0:1],w=searchWeight();
   label('VIEW '+c.id,mix(left?82:1838,q[0],w),mix(167,q[1]-23,w),soft,left?'left':'right');
  }
 });
 function example(pair,k,reject){
  const a=at(A,...scan.keys[pair[0]]),b=at(B,pair[1],pair[2]),c=at(B,pair[3],pair[4]);
  layer(k,()=>{
   line(a,c,'#fff5d9bf',2.4,[7,9]);mark(c,15,'#d4c5ab');
   segment(a,b,S(6.64,6.98,p),orange,3);mark(a,19);mark(b,16);
   const tag=(v,h,z)=>{
    ctx.fillStyle='#100f0eef';ctx.fillRect(v[0]+28,v[1]-20,113,40);
    label(h.toFixed(2),v[0]+84,v[1],z,'center',21,.5)
   };
   tag(b,pair[5],orange);tag(c,pair[6],white);
   const r=(pair[5]/pair[6]).toFixed(3);
   txt(reject?'Two near-identical distances':'A distinctive match',86,897,52,white,550,'left',-2);
   txt(reject?'The best and second-best SIFT descriptors have almost equal L2 distances.':'The distance ratio falls below 0.75, so we keep the nearest match.',88,958,26,soft,450,'left',-.3);
   label('DISTANCE RATIO     /     '+(reject?'REJECT':'KEEP'),1828,858,orange,'right',19);
   txt(r+(reject?' ≥ ':' < ')+'0.75',1829,929,60,white,480,'right',-1);
  })
 }
 example(bad,S(6.56,7,p)*(1-S(7,7.5,p)),true);
 example(good,S(7.46,8,p)*(1-S(8,8.48,p)),false);
 if(p>8&&p<11){
  const grow=S(8,9,p),remove=S(9,10,p);
  for(const [i,pair] of scan.pairs.entries()){
   const from=at(A,...scan.keys[pair[0]]),to=at(B,pair[1],pair[2]);
   const ok=pair[7],f=S((i%21)*.027,.44+(i%21)*.027,grow),fade=1-S(.015*(i%24),.57+.015*(i%24),remove)*.94;
   if(!f||!fade||matchHidden(pair))continue;
   layer(fade*(1-focus)*(1-searchWeight()),()=>{
    const color=ok?amber:'#ff532d';
    line(from,lerp(from,to,f),ok?'#ffe7bd43':'#ff552876',ok?1.2:1.65);
    dot(...from,2.5,color);dot(...to,2.5,color)
   })
  }
 }
 layer(by(9,9),()=>{
  txt('271 candidate matches',87,898,58,white,530,'left',-2);
  txt('The ratio test compares appearance. Repeated windows can still pass.',89,962,27,soft,450,'left',-.4);
 });
 layer(by(10,10)*(1-searchWeight()),()=>{
  for(const [i,pair] of validPairs.entries()){
   if(i%34!==0)continue;
   const left=at(A,...scan.keys[pair[0]]),right=at(B,pair[1],pair[2]);
   segment(left,right,S(9.15,9.9,p),amber,1.7);mark(left,10);mark(right,10)
  }
 });
 if(searchWeight()>0)drawSearch();

 layer(focus*(1-away)*(1-S(.02,.4,searchWeight())),()=>{
  const choice=hover||pick,point=scan.keys[choice[0]];
  const a=at(A,...point),b=at(B,choice[1],choice[2]);
  for(const pair of validPairs)dot(...at(A,...scan.keys[pair[0]]),2.5,'#ffe1adad');
  label('CLICK A POINT IN VIEW 30 TO TRACE IT',960,168,amber,'center',17,1.4);
  line(a,b,'#ffe1aeaa',2,[6,8]);mark(a);mark(b);
  txt('One detail, two views',87,898,58,white,530,'left',-2);
  txt('Follow one match. If we trace a ray through each pixel, where do the rays meet?',89,962,27,soft,450,'left',-.4);
 });
}
function geometry(pose,final){
 const [point,errA,errB]=scan.landmarks[pick[0]];
 const a=project(A.p),b=project(B.p),target=project(point);
 const first=S(14,15,p),second=S(15,16,p),many=S(16,17,p);
 const fleet=S(18,19,p)*(1-S(19.3,19.96,p));
 if(fleet>0){
  layer(fleet,()=>{
   for(const [i,c] of plates.entries()){
    if(c===A||c===B)continue;
    const v=S(18+optics.order.indexOf(i)*.023,18.25+optics.order.indexOf(i)*.023,p);
    const o=project(c.p),corners=plane(c,.68);
    if(o[2]<.5||o[0]<-100||o[0]>2020||o[1]<-100||o[1]>1180)continue;
    layer(v,()=>{
     for(const [j,k] of [[0,1],[1,3],[3,2],[2,0]]){
      line(o,corners[j],'#ff924786',1.25);line(corners[j],corners[k],'#ffc899c0',1.5)
     }
     glow(o[0],o[1],24);dot(o[0],o[1],3.5,white)
    })
   }

  })
 }
 layer(pose*(1-final),()=>{
  if(p<12.55)drawRig();
  illustratePose(a,b,target,point);
  layer(S(12.08,12.55,p),()=>[A,B].forEach((c,i)=>{
   const start=project(c.p),v=i?at(c,pick[1],pick[2]):at(c,...scan.keys[pick[0]]);
   const uncertain=i===1&&p<13.87;
   c.xy.forEach(corner=>line(start,corner,uncertain?'#ffa565cb':'#ffd3ab85',1.6,uncertain?[7,6]:[]));
   dot(start[0],start[1],5,white);glow(start[0],start[1],35);
   label('VIEW '+c.id+(uncertain&&p<12.6?'  ?':''),start[0]+(i?23:-23),start[1]+4,amber,i?'left':'right');
   mark(v,10);
  }));
  layer(S(13.5,14,p),()=>line(a,b,'#ffb07886',1.4,[6,9]));
  layer(S(13.75,14,p)*(1-first),()=>label('BASELINE',(a[0]+b[0])/2,(a[1]+b[1])/2+34,amber,'center',17));
  if(many>0){
   for(let j=0;j<scan.rays.length;j++){
    const hit=project(scan.rays[j]),t=clamp((many-j/scan.rays.length*.8)*5);
    if(t<=0)continue;
    layer((.16+.65*Math.sin(t*PI))*(1-.94*S(17,18,p)),()=>{
     line(a,lerp(a,hit,t),orange,1.12);line(b,lerp(b,hit,t),amber,1.12)
    });
    if(t>.92)dot(hit[0],hit[1],2.9,white);
   }
  }
  layer(1-many*.57,()=>{
   if(first>0)segment(a,target,first,orange,3.3);
   if(second>0)segment(b,target,second,amber,3.3);
   if(first>.96&&!second){
    line(target,lerp(a,target,1.24),orange,2.2,[7,8]);
    const pulse=lerp(a,target,.34+.68*(.5+Math.sin(time*1.6)*.5));
    glow(pulse[0],pulse[1],35);dot(pulse[0],pulse[1],5)
   }
  });
  layer(S(.91,1,second),()=>{
   glow(target[0],target[1],80+12*Math.sin(time*2),'#ff7c29',.94);
   dot(target[0],target[1],7);dot(target[0],target[1],18,amber,true);
   layer(1-many,()=>label('3D LANDMARK',target[0]+39,Math.max(88,target[1]),orange))
  });
 });
 registration(final);
 copy(15,15,98,385,'One ray',['A pixel gives a direction.','Depth is still unknown.'],'VIEW 30',75);
 copy(16,16,98,370,'One point',['Triangulation estimates depth','from both viewing rays.'],'VIEWS 30 + 32',74);
 layer(by(16,16),()=>{
  label('REPROJECTION ERROR',103,620,orange);label('30    '+errA.toFixed(2)+' px      32    '+errB.toFixed(2)+' px',103,681,white,'left',26,.35);
 });
 copy(17,17,98,342,'Shared|landmarks',['Keep points in front of both','cameras with reprojection','error below 2.5 px.'],'TWO-VIEW TRIANGULATION',72);
 sparseTitle(S(19.65,20,p));
}
