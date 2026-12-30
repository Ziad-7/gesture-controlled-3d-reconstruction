'use strict';
const loadPic=src=>{const im=new Image();im.src='data:image/jpeg;base64,'+src;waitList.push(im.decode());return im};
const screenShot=loadPic(evidence.viewer),skullShots=loadPic(evidence.skull);
// Each video frame has its own measured landmark track. Muted embedded MP4s
// keep both offline file playback and canvas captures independent of a server.
const films=handClips.map(clip=>{
 const v=document.createElement('video');
 v.muted=true;v.loop=true;v.playsInline=true;v.preload='auto';
 waitList.push(new Promise((resolve,reject)=>{v.onloadeddata=resolve;v.onerror=reject}));
 v.src='data:video/mp4;base64,'+clip.mp4;
 let stamp=(_,m)=>{v.frame=Math.round(m.mediaTime*clip.fps);v.requestVideoFrameCallback(stamp)};
 v.requestVideoFrameCallback?.(stamp);
 return v
});
function updateFilms(){
 const active=p>33&&p<39;
 for(const v of films){
  if(active&&v.paused&&!window.exportFrame)v.play().catch(()=>{});
  if(!active&&!v.paused)v.pause()
 }
}
function binary(src,type){const raw=atob(src),a=new Uint8Array(raw.length);for(let i=0;i<a.length;i++)a[i]=raw.charCodeAt(i);return new type(a.buffer)}
const models=collection.map((info,i)=>{
 const geo=new T.BufferGeometry(),member=i>6,attr=(name,key,n,type,scale)=>{
   attribute(geo,name,Float32Array.from(binary(info[key],type),x=>x/scale),n)
 };
 attr('position','pos',3,Int16Array,1e4);attr('normal','norm',3,Int8Array,126);
 if(!member){attr('uv','uv',2,Uint16Array,65535);attr('error','support',1,Uint8Array,48)}
 else attr('paint','color',3,Uint8Array,255);
 geo.setIndex(new T.BufferAttribute(binary(info.idx,Uint32Array),1));
 const mat=shader(`
 attribute float error;attribute vec3 paint;
 varying vec3 N,P,C,local;varying vec2 st;varying float gap;
 void main(){
  vec4 v=modelViewMatrix*vec4(position,1.);
  N=normalMatrix*normal;P=v.xyz;local=position;C=paint;st=uv;gap=error;
  gl_Position=projectionMatrix*v;
 }`,`
 uniform sampler2D atlas;
 uniform float progress,colorize,heat,people,alpha,deposit,clock;
 varying vec3 N,P,C,local;varying vec2 st;varying float gap;
 void main(){
   vec3 n=normalize(N),view=normalize(-P);
   if(dot(n,view)<0.)n=-n;
   float key=max(0.,dot(n,normalize(vec3(-.58,.78,.47))));
   float fill=max(0.,dot(n,normalize(vec3(.69,.43,-.36))));
   float rim=pow(1.-abs(dot(n,view)),3.);
   float spec=pow(max(0.,dot(normalize(view+normalize(vec3(-.6,.75,.3))),n)),16.);
   vec3 base=mix(vec3(1.,.915,.785),C*.72+.41,people);
   vec3 clay=base*(.124+.84*key+.22*spec+.24*rim)+vec3(1.,.43,.17)*(.76*fill+.22*rim);
   if(people>.5){
     vec3 bare=vec3(1.,.94,.83)*(.29+.68*key+.18*rim);
     vec3 pigment=pow(C,vec3(.94,.95,.97));
     clay=pigment*(.83+.33*key+.07*spec)+vec3(.88,.54,.31)*(.25*rim+.16*fill)+vec3(.025,.036,.048)*max(0.,-n.x);
     clay=mix(bare,clay,deposit);
   }
   float noise=fract(sin(dot(floor(local.xy*140.)+floor(local.z*50.),vec2(.432,.892)))*1253.);
   float slice=local.y+noise*.048+sin(local.x*5.)*.018;
   float h=mix(-2.05,2.16,progress)-slice;
   if(h<0.)discard;
   float edge=exp(-abs(h)*24.);
   vec3 albedo=texture2D(atlas,st).rgb;
   float front=people>.5?-5.:mix(-2.1,2.1,colorize)-local.x-.39*local.y-.22*local.z;
   vec3 color=mix(clay,albedo*(.89+.18*key+.14*rim),smoothstep(-.022,.022,front));
   vec3 dist=mix(vec3(.09,.14,.22),vec3(.34,.58,.74),smoothstep(.1,1.1,gap));
   dist=mix(dist,vec3(1.,.28,.05),smoothstep(1.1,2.35,gap));
   dist=mix(dist,vec3(1.,.91,.51),smoothstep(2.35,4.,gap));
   color=mix(color,dist*(.75+.42*key),heat);
   color+=vec3(1.,.45,.14)*(edge+exp(-abs(front)*42.)*.74);
   gl_FragColor=vec4(color,alpha);
 }`,{atlas:{value:member?null:tex(info.atlas)},people:{value:+member},alpha:{value:1},progress:{value:1},colorize:{value:0},heat:{value:0},deposit:{value:0}},{side:T.DoubleSide,transparent:true,forceSinglePass:true});
 const obj=mesh(geo,mat,3);obj.visible=false;
 return obj
});
const denseGeo=new T.BufferGeometry();
attribute(denseGeo,'position',binary(denseData,Float32Array));
const dense=mesh(denseGeo,shader(`
 uniform float px,amount,trim,clock;
 varying vec4 tone;
 void main(){
 vec4 mv=modelViewMatrix*vec4(position,1.);
 gl_Position=projectionMatrix*mv;
 float n=fract(position.y*715.+position.x*538.);
 float phase=clamp((amount-(1.37-position.z)*.24-n*.18)*6.,0.,1.);
 float glow=sin(3.14*phase);
 tone=vec4(mix(vec3(1.,.41,.13),vec3(1.,.91,.76),n),(.32+n*.57)*phase*(1.-smoothstep(position.y-.12,position.y+.02,trim)));
 gl_PointSize=px*(1.7+n*2.5+2.*glow);
 }`,`varying vec4 tone;void main(){gl_FragColor=vec4(tone.rgb,tone.a*(1.-smoothstep(.2,.5,distance(gl_PointCoord,vec2(.5)))));}`,{amount:{value:0},trim:{value:0}},{depthWrite:false,transparent:true,blending:T.AdditiveBlending}),2,true);
function resetExhibit(){for(const m of models)m.visible=false;dense.visible=false;for(const m of figures.values())m.visible=false}
function show(i,x,y,d,rx,ry,photo=1,alpha=1,grow=1,heat=0,roll=0,zoom=1){
 const obj=models[i];if(alpha<=0)return;
 obj.visible=true;
 obj.position.set((x-shift[0])*d/focal,(shift[1]-y)*d/focal,-d);
 obj.scale.setScalar(zoom);obj.rotation.set(rx,ry,roll,'XYZ');
 const u=obj.material.uniforms;u.alpha.value=alpha;u.progress.value=grow;u.colorize.value=photo;u.heat.value=heat;
 return obj
}
function exhibit(t){
 fx.clock.value=t;fx.px.value=ctx.canvas.width/W;
 fx.intensity.value=.47;fx.focus.value.set(.8,.54);
 cloud.visible=figure.visible=false;
 camera(960,540,7,0,0);
 let paint;
 if(p<=27)paint=recover(t);
 else if(p<=33)paint=gallery(t);
 else if(p<=40)paint=gestures(t);
 else paint=credits(t);
 gl.render(world,lens);paint();layer(1-S(41,41.35,p),header)
}
const number=x=>x.toLocaleString('en-US');
const showText=(s,x,y,size=68,align='left')=>txt(s,x,y,size,white,550,align,-size*.04);
function lines(arr,x,y,sz=29,align='left'){arr.forEach((s,i)=>txt(s,x,y+i*sz*1.4,sz,soft,450,align,-.48))}
function gridPatch(x,y,data,title){
 const k=24;
 for(let i=0;i<49;i++){
  const v=data[i];ctx.fillStyle='rgb('+[v,v,v].join(',')+')';
  ctx.fillRect(x+(i%7)*k,y+Math.floor(i/7)*k,k-1,k-1)
 }
 label(title,x,y-28,amber,'left',17,1)
}
function recover(t){
 const enter=S(20,21,p),match=S(21,22,p),fill=S(22,23,p),slice=S(23,24,p),clay=S(24,25,p),dancer=S(25,26,p),back=S(26,27,p),wire=S(24.5,25,p)*(1-dancer);
 const x=745+enter*437+match*161-fill*153+slice*60-clay*290+290*back;
 const rx=.19+.17*enter-.19*fill+.055*Math.sin(t*.42)*enter,ry=-.22+.31*Math.sin(t*.22)-.73*enter+.68*match+.15*slice+.11*clay;
 const d=(6.44+enter*1.4-match*.81+.35*slice+.7*clay)/spin.z;
 camera(x,541,d,rx+spin.x,ry+spin.y,[0,0,0],0);
 if(!viewing())basis.position.set(0,0,-d);
 cloud.position.copy(basis.position);cloud.visible=p<23;
 cloud.material.uniforms.grow.value=1.02-1.1*fill;
 cloud.material.uniforms.ghost.value=0;
 dense.visible=p>22&&p<25||build()<1;
 dense.position.copy(basis.position);dense.quaternion.copy(basis.quaternion);
 dense.material.uniforms.amount.value=fill*1.04;
 dense.material.uniforms.trim.value=-1.68+clay*Math.min(1,build())*3.62;
 if(p>24){
   const body=show(0,x-1210*(dancer-back),541,d,rx+spin.x,ry+spin.y, S(26.42,27,p)*clamp(build()-1),1-dancer+back,clay*Math.min(1,build()));
   if(body){body.quaternion.copy(basis.quaternion);if(viewing())body.position.copy(basis.position)}
   const demo=dancer-back;
   if(demo>0)show(4,1220+900*(1-demo),556,4.12/spin.z,.04+spin.x,-.3+.18*Math.sin(t*.45)+spin.y,0,demo,S(25.23,26,p));
 }
 const depthIndex=Math.round(95*S(20.04,20.91,p)*(1-match)+42*match);
 const proj=optics.depth[depthPick(depthIndex)],surface=plane(A,proj);
 return ()=>{
  sparseTitle(1-S(20,20.3,p));
  layer(enter*(1-fill),()=>{
   for(let j=0;j<96;j+=6){
    const vs=plane(A,optics.depth[j]);poly([vs[0],vs[1],vs[3],vs[2]],'#ff822503','#ffd8a52b',1.4)
   }
   poly([surface[0],surface[1],surface[3],surface[2]],'#ff75253a',orange,2.4);
   for(let k=1;k<10;k++){
    line(lerp(surface[0],surface[1],k/10),lerp(surface[2],surface[3],k/10),'#ffce9449',1);
    line(lerp(surface[0],surface[2],k/10),lerp(surface[1],surface[3],k/10),'#ffce9449',1)
   }
   const dotAt=V(...A.p).addScaledVector(ray(A,668,301),proj);
   mark(project(dotAt.toArray()),15);
  });
  copy(21,21,96,355,'96 depth planes',['For each pixel, sweep from far to','near in equal steps of inverse depth.'],'MULTI-VIEW STEREO',65);
  layer(by(21,21),()=>{label('FAR',100,608,amber);label('NEAR',615,608,amber,'right');
   for(let j=0;j<96;j++)line([103+j*5.3,652],[103+j*5.3,688+j%8],j===depthPick(depthIndex)?orange:'#ffd9b66b',j===depthPick(depthIndex)?4:1.5)
  });
  layer(S(21.14,21.67,p)*(1-S(22,22.48,p)),()=>{
   showText('Which depth fits?',90,203,64);
   lines(['Compare 7 × 7 patches in four nearby views.','Average the two best correlations.'],94,286,28);
   const k=depthPick(Math.round(95*S(21.1,21.68,p)*(1-S(21.69,22,p))+42*S(21.69,22,p))),sample=optics.sweep[k];
   gridPatch(96,448,optics.ref,'VIEW 30');gridPatch(301,448,sample[2],'VIEW '+plates[sample[1]].id);
   label('MEAN NCC',524,485,orange,'left',18);showText(sample[0].toFixed(3),519,564,63);
   const curve=optics.sweep.map(([n],i)=>[97+6.9*i,889-154*clamp(n)]);
   for(let i=1;i<96;i++)line(curve[i-1],curve[i],i<=k?orange:'#ffdfbf52',2.6);
   line([97,897],[756,897],'#ffffff50',1);mark(curve[k],10);
   label('PLANE '+(k+1)+'  /  96',97,929,amber,'left',17);
   label('PATCH SCORE BEFORE SMOOTHING',756,929,soft,'right',15,1)
  });
  copy(23,23,96,320,'76,156 points',['Smooth nearby depths, then refine','with 9 × 9 patches. Two other views','must confirm a depth before fusion.'],'AFTER FUSION AND CLEANING',65);
  layer(by(23,23),()=>{label('SPARSE',98,636,soft);label('8,085',650,636,amber,'right');line([98,675],[157,675],amber,6);
   label('DENSE',98,755,soft);label('76,156',650,755,orange,'right');line([98,794],[650,794],orange,6)});
  layer(by(24,24),()=>voxel());
  layer(by(25,25),()=>{
    showText('Marching cubes',960,181,69,'center');
    lines(['Triangles follow the zero crossing between voxels.'],960,951,29,'center')
  });
  if(wire>0)layer(wire,()=>cellDemo());
  copy(26,26,99,343,'Poisson',['Depth covers 38% of the dancer.','Below 50%, DUST fits a surface','to oriented points. It can bridge','gaps the cameras never saw.'],'ALTERNATIVE SURFACE FIT',77);
  layer(by(26,26),()=>{
   for(let j=0;j<23;j++){
    const a=j*.24,x=129+j*20,y=730+38*Math.sin(a+t*.4),u=-Math.cos(a+t*.4)*25;
    line([x,y],[x+u,y-55],orange,1.8);dot(x,y,4)
   }
  });
  copy(27,27,98,367,'Photo texture',['DUST chooses a visible source','photograph for each triangle.'],'218,487 TRIANGLES',69)
 }
}
function voxel(){
 showText('TSDF fusion',96,210,73);label('HOUSE   /   72% DEPTH COVERAGE',99,292,orange);
 lines(['Each voxel stores a weighted, truncated','signed distance to the measured surface.'],99,365,28);
 const shift=performance.now()*.0005,fn=x=>687+Math.sin(x*.013+shift)*64;
 for(let j=0;j<9;j++)for(let i=0;i<15;i++){
  const x=100+i*38,y=531+j*38,dist=(fn(x)-y)/truncation();
  layer(.21+.65*clamp(Math.abs(dist)),()=>{ctx.fillStyle=dist>0?'#e46729':'#577594';ctx.fillRect(x-1,y-1,34,34)})
 }
 for(let i=0;i<561;i+=3)line([100+i,fn(100+i)+16],[103+i,fn(103+i)+16],white,3.4);
 label('+ IN FRONT',101,491,amber,'left',17);
 label('− BEHIND',101,904,'#a9cfee','left',17);
 label('ZERO CROSSING',661,904,white,'right',17)
}
function cellDemo(){
 if(cubeActive())return cubeLab();
 const pts=[];
 for(let i=0;i<8;i++){
   const v=V(i&1?85:-85,i&2?85:-85,i&4?85:-85).applyEuler(new T.Euler(.36,time*.26,0));
   pts.push([315+v.x,565+v.y])
 }
 for(let i=0;i<8;i++)for(let bit of [1,2,4])if(!(i&bit))line(pts[i],pts[i+bit],'#ffcb9699',1.8);
 const x=[0,1,5,4].map((j,i)=>lerp(pts[j],pts[j+2],[.31,.67,.73,.35][i]));
 poly(x,'#ff843786',amber,2);line(x[0],x[2],white,2);pts.forEach((v,i)=>dot(...v,6,(i&2)?'#83acd8':orange));
}

const names=['Courtyard house','Stone blocks','Rabbit','Keyboard','Dancer','Scissors & clamp','Skull'];
const homePos=[[.18,-.18,7.48,0],[.24,-.12,7.36,0],[.02,-.25,6.32,0],[.54,-.91,7.45,-.748],[-.08,-.3,4.94,0],[.28,.1,7.26,.05],[.02,.12,5.3,0]];
const pos=(i,phase=0)=>{
 const [x,y,d,r]=homePos[i];return [x+.034*Math.sin(time*.51),y+.22*Math.cos(time*.37)+phase,d,r]
};
function artifact(i,x,y,alpha=1,mag=1,phase=0,heat=0,photo=1,tilt=0){
 const [rx,ry,d,roll]=pos(i,phase);
 show(i,x,y,d/(mag*spin.z),rx+spin.x+tilt,ry+spin.y,photo*texMix,alpha,1,heat,roll)
}
function shadow(x,y,w,v){
 layer(v,()=>{ctx.save();ctx.translate(x,y);ctx.scale(1,.09);glow(0,0,w,'#fc8640',.37);ctx.restore()})
}
// One stop for the collection. Opening a model keeps the presenter on cue 29.
const seats=[[282,314],[730,314],[1185,314],[1638,314],[470,718],[960,718],[1450,718]];
let selected=-1;
function selectModel(i){
 snapshot();reset();selected=selected===i?-1:i;play('inspect',.45)
}
function ensemble(t){
 const enter=S(27,28,p),depart=S(28,29,p);
 fx.focus.value.set(.58+.28*depart,.55);fx.intensity.value=.71;
 camera(mix(1250,960,enter),mix(541,540,enter),7,0,0);
 const views=m=>m.views+' / '+m.total+' VIEWS';
 const detail=selected!==-1;
 for(let j=0;j<7;j++){
   if(detail&&j!==selected)continue;
   let [x,y]=seats[j],z=[.338,.338,.333,.37,.327,.32,.33][j],alpha=S(.71+j*.015,.87+j*.02,enter)*(1-S(0,.49,depart));
   y+=(1-alpha)*76;
   if(j===0){
    x=mix(1250,x,enter);y=mix(541,314,enter);
    z=mix(1.02,z,enter);alpha=1-S(0,.49,depart)
   }
   if(j===6){
    x=mix(x,1270,depart);y=mix(718+(1-enter)*76,540,depart);
    z=mix(z,1.1,depart);alpha=S(.70,.98,enter)
   }
   if(detail){x=960;y=524;z=.97}
   if(j===0&&enter<1){
    const [rx,ry,d,roll]=pos(0);
    show(0,x,y,mix(7.38,d,enter)/(mix(1,.338,S(0,.79,enter))*spin.z),mix(.17+.055*Math.sin(t*.42),rx,enter)+spin.x,mix(-.01+.31*Math.sin(t*.22),ry,enter)+spin.y,1,1)
   }else artifact(j,x,y,alpha,z,(1-enter)*.8,Math.max(heatMix,depart))
 }
 return ()=>{
  layer(S(.82,.994,enter)*(1-S(0,.23,depart)),()=>{
   label('252 OF 256 VIEWS REGISTERED',960,140,amber,'center',18,2.6);
   if(!detail){
    seats.forEach(([x,y],j)=>{
     const m=collection[j];
     layer(S(.71+j*.015,.87+j*.02,enter),()=>{
      shadow(x,y+121,181,.62);
      txt(names[j],x,y+166,32,white,530,'center',-1);
      label(views(m)+'   ·   '+number(m.points)+' PTS',x,y+211,soft,'center',17,1)
     })
    })
   }else {
    const i=selected,m=collection[i];
    shadow(960,i===3?822:922,415,.8);
    label(m.name.startsWith('scan')?'DTU    /    '+m.name.toUpperCase():'PHONE CAPTURE',87,381,orange);
    const words=names[i].replace(' house','|house').replace(' blocks','|blocks').replace(' & clamp','|& clamp').split('|');
    words.forEach((s,j)=>showText(s,84,471+j*77,72));
    label(m.method.toUpperCase()+'    /    '+views(m),90,660,soft,'left',18,1);
    [number(m.points),number(m.triangles),m.iou.toFixed(3)].forEach((v,j)=>{
      showText(v,1826,360+j*149,57,'right');
      label(['CLEAN POINTS','TRIANGLES','OUTLINE IoU'][j],1825,417+j*149,soft,'right',17,1.6)
    })
   }
   label(heatMix>.5?'H    /    RESTORE TEXTURE':'H    /    SUPPORT HEATMAP',87,1000,amber,'left',16,1.6);
   label(detail?'0    /    BACK TO ALL MODELS':'CLICK A MODEL OR PRESS 1–7 TO INSPECT',1829,1000,amber,'right',16,1.6)
  });
  supportCaption(S(.53,1,depart))
 }
}
// Mean distance, comment, F-score against our own points and against the DTU scan. Report, table 8.
const accuracy=[
 ['0.50 mm',['The house is the closest of the four.','Its brick and windows give every photo','plenty of detail to match.'],'0.970','0.92'],
 ['0.55 mm',['The rabbit was our validation object.','We checked it once and did not tune','the settings on it.'],'0.992','0.90'],
 ['0.60 mm',['The blocks have large, rough faces with','enough texture for dense stereo.'],'0.986','0.87'],
 ['2.40 mm',['The scissors fit the reconstructed points','well, but the camera alignment shifts','the mesh against the reference scan.'],'0.942','0.17']
];
function gallery(t){
 if(p<=29)return ensemble(t);
 fx.focus.value.set(.86,.55);fx.intensity.value=.71;
 const compare=S(29,30,p),gap=S(30,31,p),keys=S(31,32,p),cal=S(32,33,p);
 const skull=1-compare+gap-keys;
 if(skull>.001)artifact(6,1270-200*compare+220*gap,540,skull,1.1-.16*gap,.65*gap,1-compare,1,.46*gap);
 if(compare>gap)artifact([0,2,1,5][accPick],1324,445,compare-gap,.82,.07,0);
 if(keys>cal)show(3,960,488,5.66/spin.z,.46+spin.x,-.88+.11*Math.cos(t*.35)+spin.y,1,keys-cal,1,0,-.898);
 if(cal)artifact(4,1320,530,cal,1.12);
 return ()=>{
  supportCaption(1-S(0,.46,compare));
  layer(S(.48,1,compare)*(1-S(0,.45,gap)),()=>{
   label('CAMERA-ALIGNED DTU COMPARISON',97,181,orange);
   showText(accuracy[accPick][0],87,297,119);
   lines(accuracy[accPick][1],96,427,29);
   label('INTERNAL F-SCORE',99,606,soft);label('REFERENCE F @ 1 MM',465,606,soft);
   showText(accuracy[accPick][2],95,672,59);showText(accuracy[accPick][3],465,672,59);
   label('MEAN BIDIRECTIONAL DISTANCE',99,798,soft,'left',17);
   const items=[['House',.5],['Rabbit',.55],['Blocks',.6],['Scissors',2.4]];
   items.forEach(([name,d],j)=>{
    const x=100+j*446;txt(name,x,873,27,white);label(d.toFixed(2)+' mm',x+361,873,j===accPick?orange:amber,'right',19);
    line([x,928],[x+361,928],'#ffffff26',4);line([x,928],[x+361*d/2.4*compare,928],j===accPick?orange:amber,5)
   })
  });
  layer(S(.46,1,gap)*(1-S(0,.43,keys)),()=>{
   label('SCAN 65    /    ALL 36 VIEWS REGISTERED',97,196,orange);
   showText('The missing crown',94,275,70);
   lines(['Smooth bone gives competing depths','similar patch scores. The crown stays','open even with full camera coverage.'],98,368,28);
   const im=skullShots,sw=im.width/3;
   for(const [j,k] of [0,2].entries()){
    ctx.drawImage(im,k*sw,30,sw,im.height-30,98+j*326,553,306,220);
    label(j?'MISSING AREA':'SOURCE PHOTO',98+j*326,812,amber,'left',17)
   }
   label('0.788 OUTLINE IoU',99,933,white,'left',20)
  });
  layer(S(.49,1,keys)*(1-S(0,.45,cal)),()=>{
   showText('Why SIFT?',960,181,68,'center');
   lines(['Repeated keys look alike. Similar inlier rates led to very different camera coverage.'],960,778,28,'center');
   for(let j=0;j<2;j++){
    const x=245+j*798;
    label(j?'ORB   /   3 OF 11 VIEWS':'SIFT   /   11 OF 11 VIEWS',x,872,j?soft:orange,'left',21);
    for(let k=0;k<11;k++)line([x+k*52,931],[x+k*52+38,931],k<(j?3:11)*keys?(j?amber:orange):'#ffffff33',9)
   }
  });
  layer(S(.48,1,cal),()=>{
   label('PHONE CALIBRATION',97,246,orange);showText('Digital zoom',94,334,82);
   lines(['Zoom changed the field of view in','60 of the 65 dancer photographs.','We corrected the focal length and','refined the camera fit.'],98,456);
   showText('49  →  61',92,738,83);label('REGISTERED VIEWS OUT OF 65',98,828,amber)
  })
 }
}
function supportCaption(v){
 layer(v,()=>{
  label('INTERNAL QUALITY CHECK',96,247,orange);
  showText('Surface support',92,340,70);
  lines(['How far is each mesh vertex from','the nearest cleaned point? Warm','regions have less local support.'],96,446);
  const g=ctx.createLinearGradient(100,0,665,0);
  ['#172438','#5794be','#ff460c','#ffe88a'].forEach((s,j)=>g.addColorStop([0,.275,.58,1][j],s));
  ctx.fillStyle=g;ctx.fillRect(100,669,565,12);
  label('0',100,717,soft);label('4+ POINT SPACINGS',665,717,soft,'right');
  lines(['Independent scans test absolute accuracy.'],98,845,25)
 })
}
const commands=['Zoom in','Zoom out','Rotate right','Rotate left','Reset view'],holds=[.28,.28,.16,.16,.75],hands=['Open palm','Fist','OK','Three2','Three'];
let heatGoal=0,action=2,previous=2,startedAt=-10,rot=0,mag=1,heatMix=0,portrait=-1,portraitMix=0,oldPortrait=-1;
const teamPrints=portraitPNGs.map(data=>{
 const im=new Image();im.src='data:image/png;base64,'+data;waitList.push(im.decode());return im
});
function teamPrint(i,x,y,h,opacity,progress){
 const im=teamPrints[i];
 if(!im.naturalWidth||opacity<.001)return;
 const [l,top,r,b]=[[114,36,410,508],[80,57,459,472],[86,38,447,512],[91,74,460,445],[108,49,418,512]][i];
 const w=h*(r-l)/(b-top);
 layer(opacity,()=>{
   const dy=y-h*.5;
   ctx.save();
   ctx.beginPath();ctx.rect(x-w/2-10,dy-8,w+20,16+h*progress);ctx.clip();
   ctx.filter='sepia(26%) brightness(1.06) contrast(1.08)';
   ctx.drawImage(im,l,top,r-l,b-top,x-w*.5,dy,w,h);
   ctx.restore();
   if(progress<.998)layer(1-S(.74,1,progress),()=>{
     ctx.fillStyle=amber;
     for(let k=0;k<260;k++){
       const u=Math.sin(17*k+2*i),v=Math.cos(k*37.54+3*i);
       ctx.fillRect(x+w*.48*u,dy+h*progress+v*14+34*Math.sin(k*64+time*2),1.5,1.5)
     }
   })
 })
}
function resetAction(){
 editionOpen=false;
 selected=-1;heatMix=heatGoal=0;portrait=-1;oldPortrait=-1;portraitMix=0;rot=0;mag=1;action=previous=2;startedAt=-10
}
function runHand(i){
 const sec=time-startedAt-holds[action];
 const progress=ease(sec/1.04);
 rot=action===4?rot*(1-progress):rot+(action===2?1:action===3?-1:0)*progress*.91;
 mag=action===4?mix(mag,1,progress):clamp(mag*(action===0?1+.28*progress:action===1?1-.22*progress:1),.52,1.52);
 previous=action;action=i;startedAt=time;play('select',.33)
}
function focusMember(i){
 reset();oldPortrait=portrait;portrait=portrait===i?-1:i;startedAt=time;play('inspect',.42)
}
function extraKey(k){
 if(animation)return false;
 if(step===41&&(k==='b'||editionOpen&&(k==='escape'||k==='0'))){toggleEditions();return true}
 if(step===41&&editionOpen&&/^[1-5]$/.test(k))editionOpen=false;
 if(step===13&&/^[1-4]$/.test(k)){fromFit=fitAt();manualFit=+k-1;fitTime=time;play('turn',.65);return true}
 if(step===28&&/^[0-7]$/.test(k)){selectModel(+k-1);return true}
 if(step===28&&k==='h'){heatGoal=1-heatGoal;play('inspect');return true}
 if(step===38&&/^[1-5]$/.test(k)){runHand(+k-1);return true}
 if(step===41&&/^[1-5]$/.test(k)){focusMember(+k-1);return true}
 if(k==='0'&&step===41&&portrait!==-1){focusMember(portrait);return true}
 return false
}
function extraClick(e){
 if(animation||!menu.inert)return false;
 const r=gl.domElement.getBoundingClientRect(),x=(e.clientX-r.left)*1920/r.width,y=(e.clientY-r.top)*1080/r.height;
 if(step===41&&figureInput(x,y))return true;
 if(step===28){
  if(y>957&&x<445)return extraKey('h');
  if(selected>=0){if(y>960&&x>1250)return extraKey('0')}
  else{
   const j=seats.findIndex(([a,b])=>Math.abs(x-a)<208&&y>b-150&&y<b+228);
   if(j>=0){selectModel(j);return true}
  }
 }
 if(step===38&&!live&&y>=842&&y<1010){runHand(clamp(Math.floor((x-85)/350),0,4));return true}
 if(step===41&&y>=170&&y<965){
  if(portrait!==-1)return false;
  else focusMember(clamp(Math.round((x-280)/340),0,4));return true
 }
 return false
}
function hand(i,x,y,w,amount,photographic=1,accent=false){
 const im=films[i],clip=handClips[i],frame=window.exportFrame||im.frame==null?Math.round(im.currentTime*clip.fps):im.frame;
 const pts=clip.pts[frame%clip.pts.length].map(([u,v])=>[x+w*(u-.5),y+w*(v-.5)]);
 if(amount>.9)handPts=pts;
 if(photographic>0)layer(photographic,()=>{
  ctx.save();
  ctx.beginPath();ctx.arc(x,y,w*.498,0,2*PI);ctx.clip();
  ctx.filter='saturate(86%) contrast(105%)';ctx.drawImage(im,x-w*.5,y-w*.5,w,w);ctx.filter='none';
  const grad=ctx.createRadialGradient(x,y,w*.1,x,y,w*.505);grad.addColorStop(0,'#120a061a');grad.addColorStop(.78,'#15100e78');grad.addColorStop(1,'#0b0b0cf0');ctx.fillStyle=grad;ctx.fillRect(x-w/2,y-w/2,w,w);
  ctx.restore()
 });
 if(amount<=0)return;
 const chains=[[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[0,17]];
 if(accent)poly([pts[0],pts[5],pts[17]],'#ff873228',amber,1.7);
 for(let chain of chains)for(let j=1;j<chain.length;j++){
    const a=chain[j-1],b=chain[j];
    const f=S(b*.035,.26+b*.035,amount);
    if(f>0)line(pts[a],lerp(pts[a],pts[b],f),amber,3)
 }
 pts.forEach(([u,v],j)=>{
   const f=S(.035*j,.26+.035*j,amount);
   if(f===0)return;
   glow(u,v,27*f,'#ff6e22',.8);dot(u,v,6.9*f,orange);dot(u,v,3.8*f,white);
   if(accent&&[0,5,17].includes(j)||i===2&&[4,8].includes(j))label(String(j),u+(j===4?-24:22),v-15,white,'center',18,0)
 });
 if(i===2&&amount>.9)mark(lerp(pts[4],pts[8],.5),34)
}
function gestures(t){
 const enter=S(33,34,p),hybrid=S(34,35,p),rules=S(35,36,p),timing=S(36,37,p),demo=S(37,38,p),fail=S(38,39,p),app=S(39,40,p);
 if(enter<1){
  if(skipped.has(33))artifact(6,1270-260*enter,540,1-S(0,.5,enter),1.1-.2*enter,0,1);
  else artifact(4,1320-860*enter,530,1-enter,1.12-.32*enter)
 }
 const dt=t-startedAt;
 const held=live?live.held:startedAt<0?S(37.42,38,p):clamp(dt/holds[action]);
 const response=live?0:startedAt<0?S(37.67,38,p):ease((dt-holds[action])/1.04);
 if(demo>0&&fail<1){
  const k=action===4?1-response:1;
  const zoom=mix(1,mag,k)*(action===0?1+.28*response:action===1?1-.22*response:1);
  const turn=rot*k+(action===2?1:action===3?-1:0)*response*.91;
  artifact(2,1355+360*(1-demo)+480*fail,483,demo*(1-fail),.77*zoom,turn)
 }
 return ()=>{
  if(skipped.has(33))supportCaption(1-S(0,.46,enter));
  layer(enter*(1-S(0,.52,timing)),()=>{
   const x=1300-812*hybrid+810*rules;
   hand(0,x,540,737,S(33.36,34,p),1-.69*hybrid+.05*rules,rules>.55)
  });
  layer(by(34,34),()=>{
   label('MEDIAPIPE   /   HAND LANDMARKER',96,247,orange);showText('21 landmarks',90,351,89);
   lines(['Image coordinates locate fingertips.','3D landmarks capture finger extension','and the direction of the palm.'],98,483);
   label('WRIST   /   0',99,725,amber);label('FINGERTIPS   /   4, 8, 12, 16, 20',99,776,amber)
  });
  layer(by(35,35),()=>{
   label('TRAINED CLASSIFIER   /   VALIDATION',991,220,orange);
   showText('Two classifiers',986,302,73);
   lines(['ResNet-18 reads the image crop. An SVM','reads the landmark geometry. We combine','the scores and require 4 of 5 frames to agree.'],991,402,28);
   line([993,564],[1188,564],orange,9);line([1199,564],[1784,564],amber,9);
   label('25% IMAGE',990,612,orange);label('75% LANDMARKS',1787,612,amber,'right');
   showText('69.8%',985,730,77);showText('73.3%',1409,730,77);
   label('ACCURACY',990,799);label('MACRO-F1',1412,799);
   lines(['397 images from one validation participant'],990,912,25)
  });
  copy(36,36,94,294,'Pose rules',['The live viewer scores finger reach,','contact and orientation. The weakest','required condition sets the score.'],'LIVE VIEWER   /   GEOMETRY',76);
  layer(by(36,36),()=>{
   label('MINIMUM FIT',98,575,orange);showText('0.65',95,647,62);
   lines(['For zoom, the palm must face the camera','within 45.6°. Points 0, 5 and 17 define','the palm plane.'],98,765,27)
  });
  layer(S(.46,1,timing)*(1-S(0,.46,demo)),()=>{
    hand(2,482,530,698,S(36,37,p),.47);
    label('TEMPORAL CONFIRMATION',975,219,orange);showText('Hold the pose',969,310,78);
    lines(['Changing pose restarts the timer. Releasing','a pose stops continuous movement.'],976,409,28);
    [0.16,0.28,0.75].forEach((n,j)=>{
      const y=561+110*j;label(['ROTATE','ZOOM','RESET ONCE'][j],979,y,white);label(n.toFixed(2)+' s',1766,y,amber,'right',20);
      line([978,y+36],[1764,y+36],'#ffffff28',5);line([978,y+36],[978+786*Math.min(n/.75,S(36.26,37,p)),y+36],orange,5)
    });
    lines(['Reset unlocks after a 0.40 s release.'],975,932,25)
  });
  layer(S(.5,1,demo)*(1-S(0,.47,fail)),()=>{
   const blend=startedAt<0?1:clamp(dt/.16);
   if(blend<1)layer(1-blend,()=>hand(previous,392,495,523,1,.63));
   layer(blend,()=>live?drawLive(392,495,523):hand(action,392,495,523,1,.63));
   label(live?'LIVE CAMERA   /   NOTHING IS RECORDED':'RECORDED VIDEO   /   PRESS 1–5 OR CLICK',960,168,amber,'center',18);
   showText(live?live.word:commands[action],908,405,54,'center');
   ctx.beginPath();ctx.arc(908,547,61,-PI/2,2*PI*held-PI/2);ctx.strokeStyle=orange;ctx.lineWidth=4;ctx.stroke();
   label((live?live.need:holds[action]).toFixed(2)+' s',908,547,white,'center',19,0);
   label(live?live.note:held===1?'CONFIRMED':'HOLD',908,657,amber,'center',17);
   hands.forEach((h,j)=>{
    const x=250+j*350;label((j+1)+'    '+h.toUpperCase(),x,891,action===j?orange:soft,'center',17);
    txt(commands[j],x,950,34,action===j?white:soft,520,'center',-1);
    if(action===j)line([x-63,998],[x+63,998],orange,3)
   })
  });
  failScene(fail,S(.45,1,fail)*(1-S(0,.46,app)));
  viewerFrame(S(.44,1,app))
 }
}
function failScene(fail,v){
  layer(v,()=>{
   label('DEVELOPMENT REPLAY   /   33 OF 34 CLIPS PASSED',960,171,orange,'center');
   showText('A fist before the turn',960,267,75,'center');
   const sweep=S(.46,.98,fail),stamp=s=>238+s*1030;
   const events=[[.302,'Zoom out',orange],[.804,'No command',soft],[1.374,'Rotate left',amber]];
   line([238,561],[1680,561],'#ffffff27',2);
   for(let j=0;j<15;j++)line([stamp(j/10),551],[stamp(j/10),572],'#ffffff52',1.7);
   events.forEach(([s,text,color],i)=>{
    const x=stamp(s),v=S(s-.16,s,1.42*sweep);
    layer(v,()=>{
      label(s.toFixed(3)+' S',x,438,color,'center',21);
      txt(text,x,490,34,white,500,'center',-.7);
      line([x,531],[x,587],color,2);dot(x,561,6,color)
    })
   });
   for(let j=0;j<12;j++){
    const s=.302+j*.402/11,x=stamp(s);
    layer(S(s-.1,s,1.42*sweep),()=>line([x,603],[x,651],orange,17))
   }
   layer(S(.52,.63,sweep),()=>label('12 FALSE TRIGGERS',stamp(.503),710,orange,'center',18));
   layer(S(.92,1,sweep),()=>{glow(stamp(1.374),623,49);mark([stamp(1.374),623],19);dot(stamp(1.374),623,7,amber)});
   lines(['A closed hand lasted long enough to trigger 12 unwanted zoom frames.','The palm faced the camera, so the orientation check also passed.'],960,869,29,'center')
  })
}
function viewerFrame(v){
 layer(v,()=>{
  ctx.drawImage(screenShot,84,194,1160,652.5);
  label('POLYSCOPE   /   VIEWER',1315,264,orange);
  showText('60 fps',1310,376,88);
  lines(['The viewer keeps rendering','while a separate process','reads 10–13 camera frames','per second.'],1317,503,28);
  lines(['Recognition takes about 18 ms','per frame, before confirmation','and display delay.'],1317,732,26);
  label('RECORDED FIST   /   ZOOM OUT',85,906,amber)
 })
}
const creditsData=[['Abdelrahman Essmat','Feature matching'],['Ziad Rabie','Camera geometry'],['Hesham Elkateb','Surface reconstruction'],['Ziad Fathallah','Gesture recognition'],['Mohammed Wagih','Hand controls']];
const contributions=[
 ['Prepared the photographs and masks,','compared SIFT with ORB and matched','features between camera views.'],
 ['Recovered camera poses, triangulated','sparse points and connected the stages','of the reconstruction pipeline.'],
 ['Turned point clouds into textured meshes,','checked surface quality and integrated','hand controls into the viewer.'],
 ['Combined the ResNet-18 image classifier','with a landmark SVM and mapped their','predictions to camera commands.'],
 ['Built the pose rules, confirmation timers','and dashboard for hand tracking and','response times.']
];
function credits(t){
 const enter=S(40,41,p),close=S(41,42,p);
 const focus=S(0,.75,t-startedAt);
 const weight=i=>mix(i===oldPortrait?1:0,i===portrait?1:0,focus);
 const any=creditsData.reduce((a,_,i)=>a+weight(i),0);
 const places=[];
 fx.intensity.value=.72;
 for(let i=0;i<5;i++){
   const v=S(40+i*.097,40.61+i*.097,p),w=weight(i),x=mix(280+340*i,1335,w),y=mix(515,540,w);
   const opacity=v*(1-S(.1+i*.035,.66+i*.035,close))*(1-any+w);
   places.push([x,opacity,v,w,drawEdition(i,x,w,opacity,t)])
 }
 return ()=>{
  if(skipped.has(40))failScene(1,1-S(40,40.42,p));else viewerFrame(1-S(40,40.42,p));
  layer(enter*(1-close)*(1-any),()=>{
   label('EGYPT UNIVERSITY OF INFORMATICS    /    CSE 353',960,166,amber,'center',18);
   label('1–5    SELECT A PORTRAIT',960,981,soft,'center',16)
  });
  creditsData.forEach(([name,job],i)=>{
   const [x,v,progress,w,sculpture]=places[i];
   const h=mix([440,335,400,309,441][i],Math.min(755,665*clamp(spin.z,.78,1.42)),w);
   if(!sculpture)teamPrint(i,x,mix(520,540,w)+30*(1-progress),h,v,S(.04,.95,progress));
   layer(v*(1-any),()=>{
    shadow(x,762,143,.8);txt(name,x,801,26,white,600,'center',-.65);label(job.toUpperCase(),x,848,orange,'center',15,1)
   });
   layer(weight(i)*(1-close),()=>{
    showText(name,100,344,66);txt(job,104,441,38,amber,450,'left',-.8);
    lines(contributions[i],104,565,28);label((sculpture?'DRAG TO TURN    /    ':'')+'SCROLL TO ZOOM    /    0 TO RETURN',105,852,soft)
   })
  });
  layer(enter*(1-close),editionMenu);
  if(close>.04){
   if(!letters)titleDust();
   layer(S(.04,.39,close)*(1-S(.8,1,close)),()=>{
    for(const [x,y,r,j,z] of letters||[]){
     const drift=1-S(.2,.95,close),u=(x-426)*1.63+960,b=(y-488)*1.63+486;
     ctx.fillStyle=j<.5?'#ff8d49':'#ffedc9';ctx.fillRect(mix(u,54+r*1812,drift),mix(b,887-z*636,drift),2+3*j,2+3*j)
    }
   });
   layer(S(.78,1,close),()=>{
    txt('DUST',960,486,394,white,760,'center',-14.7);
    label('GESTURE-CONTROLLED 3D RECONSTRUCTION',960,740,amber,'center',24,4);
    showText('Thank you',960,910,38,'center')
   })
  }
 }
}
