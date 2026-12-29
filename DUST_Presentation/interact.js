'use strict';
// Hands-on layer. Each settled cue may offer a slider, clickable objects or a lab panel.
// Controls fade in with the dock, so an untouched cue looks exactly as it did without this file.
const views36=views,handPoses={"fist":{"side":"Left","w":[[-0.138,0.807,-0.216],[-0.365,0.554,-0.278],[-0.466,0.28,-0.197],[-0.527,-0.05,-0.185],[-0.339,-0.227,-0.141],[-0.289,-0.064,0.075],[-0.295,-0.165,-0.14],[-0.327,-0.09,-0.258],[-0.307,0.093,-0.148],[-0.038,-0.057,0.09],[-0.065,-0.203,-0.28],[-0.22,0.034,-0.389],[-0.086,0.136,-0.06],[0.207,0.028,-0.04],[0.097,-0.119,-0.353],[-0.009,0.121,-0.432],[0.069,0.255,-0.235],[0.283,0.17,-0.18],[0.292,-0.021,-0.346],[0.166,0.081,-0.446],[0.176,0.247,-0.328]],"xy":[[191,383],[127,334],[91,271],[94,210],[135,195],[161,217],[147,176],[135,227],[144,252],[196,224],[182,180],[166,249],[178,266],[235,232],[225,185],[202,251],[210,275],[275,253],[265,205],[239,251],[240,276]]},"ok":{"side":"Right","w":[[-0.087,0.955,-0.021],[0.21,0.738,0.046],[0.449,0.52,0.061],[0.68,0.291,0.089],[0.816,0.029,0.122],[0.222,-0.01,0.134],[0.42,-0.138,0.001],[0.588,-0.131,-0.08],[0.728,0.034,-0.315],[-0.005,-0.062,0.065],[0.103,-0.423,-0.042],[0.253,-0.557,-0.213],[0.465,-0.63,-0.391],[-0.164,-0.01,-0.094],[-0.236,-0.39,-0.157],[-0.168,-0.616,-0.276],[-0.074,-0.78,-0.457],[-0.295,0.104,-0.203],[-0.459,-0.097,-0.226],[-0.576,-0.318,-0.239],[-0.607,-0.478,-0.328]],"xy":[[270,422],[321,385],[362,338],[400,306],[421,270],[304,263],[348,225],[385,233],[415,252],[276,250],[288,183],[325,156],[359,144],[250,254],[228,183],[238,138],[252,107],[230,276],[184,236],[160,203],[146,172]]},"open_palm":{"side":"Right","w":[[0.031,0.972,-0.06],[0.314,0.732,-0.16],[0.516,0.464,-0.262],[0.628,0.153,-0.303],[0.722,-0.116,-0.251],[0.267,-0.029,0.02],[0.303,-0.322,-0.073],[0.305,-0.539,-0.154],[0.254,-0.667,-0.451],[0.017,-0.059,0.071],[0.041,-0.454,-0.022],[0.037,-0.692,-0.214],[0.075,-0.87,-0.433],[-0.193,-0.006,-0.009],[-0.196,-0.35,-0.123],[-0.194,-0.538,-0.294],[-0.15,-0.715,-0.482],[-0.37,0.146,-0.098],[-0.407,-0.083,-0.144],[-0.433,-0.268,-0.271],[-0.442,-0.434,-0.391]],"xy":[[266,395],[320,360],[346,303],[362,257],[380,225],[300,234],[306,175],[307,142],[304,111],[266,229],[267,162],[268,122],[264,90],[234,239],[226,178],[225,142],[224,109],[204,262],[189,220],[182,193],[177,168]]},"three2":{"side":"Right","w":[[-0.05,0.84,0.439],[0.185,0.608,0.212],[0.413,0.325,0.121],[0.621,0.114,0.08],[0.885,-0.08,0.088],[0.216,-0.088,0.015],[0.332,-0.318,-0.008],[0.472,-0.539,0.04],[0.524,-0.79,-0.06],[0.019,-0.067,0.039],[-0.078,-0.363,-0.09],[-0.157,-0.612,-0.247],[-0.165,-0.891,-0.315],[-0.147,0.03,-0.004],[-0.193,-0.014,-0.312],[-0.106,0.208,-0.442],[0.038,0.376,-0.411],[-0.327,0.209,-0.034],[-0.334,0.152,-0.207],[-0.214,0.227,-0.324],[-0.064,0.36,-0.257]],"xy":[[160,367],[190,339],[218,292],[249,264],[281,253],[192,253],[214,204],[230,172],[239,147],[163,256],[147,201],[137,164],[125,133],[139,271],[127,257],[146,286],[163,306],[120,293],[114,279],[132,296],[150,311]]},"three":{"side":"Right","w":[[-0.017,1.01,0.218],[0.2,0.816,0.036],[0.212,0.552,-0.212],[0.017,0.254,-0.435],[-0.273,0.128,-0.395],[0.238,-0.055,-0.047],[0.32,-0.392,-0.154],[0.354,-0.641,-0.159],[0.342,-0.891,-0.268],[0.036,-0.074,0.034],[0.05,-0.518,-0.0],[0.038,-0.772,-0.029],[0.046,-1.035,-0.116],[-0.165,-0.004,0.025],[-0.19,-0.345,-0.074],[-0.215,-0.598,-0.202],[-0.201,-0.85,-0.316],[-0.342,0.211,0.025],[-0.271,0.06,-0.098],[-0.175,0.129,-0.201],[-0.139,0.308,-0.242]],"xy":[[268,440],[312,400],[318,344],[266,305],[216,291],[311,247],[324,165],[327,114],[332,69],[269,246],[269,155],[268,101],[270,57],[233,264],[221,183],[215,131],[212,78],[200,305],[204,262],[220,285],[229,318]]}};
const lab={show:0,value:{},grab:null,panel:0,panelGoal:0,at:null,used:false,last:0,hits:[]};
const look={k:0,goal:0,c:null,pos:null,quat:null};   // looking through one camera
const rig={k:0,goal:0};                               // the 36 cameras around the textured house
const front={k:0,goal:0,c:null};                      // a photograph brought forward on cue 2
let mouse=null,downAt=null,texMix=1,texGoal=1,accPick=3,noRansac=1,cell=[5,2],pose3=0,palm=[0,0],live=null,liveBusy=false,liveNote='',handPts=[],swept=0;
const quiet=()=>window.labOff;
const settled=n=>!animation&&p===step&&step===n;
const glide=(a,b,r,dt)=>Math.abs(b-a)<.002?b:a+(b-a)*(1-Math.exp(-r*dt));

/* sliders */
const sliders={
 12:{x:101,y:947,w:510,label:'MOVE THE PINHOLE',min:-.45,max:1,step:.005,def:0,ends:['',''],fmt:v=>Math.abs(v)<.001?'CALIBRATED':'0 TO RESET',when:()=>introBeat===1},
 4:{x:112,y:722,w:470,label:'SMALLEST PATTERN',min:2,max:20,step:.5,def:2,ends:['FINE DETAIL','LARGE SHAPES'],fmt:v=>v<=2?'ALL':v.toFixed(1)+' PX'},
 9:{x:1270,y:930,w:560,label:'RATIO CUTOFF',min:.4,max:.75,step:.01,def:.75,ends:['STRICT','AS USED'],fmt:v=>v.toFixed(2)},
 13:{x:101,y:1012,w:515,label:'',min:0,max:3,step:.01,def:0,ends:[],fmt:()=>'',get:()=>fitAt(),set:v=>{manualFit=fromFit=v},drop:()=>{fromFit=manualFit;manualFit=Math.round(manualFit);fitTime=time;play('turn',.4)},stop:1},
 15:{x:98,y:760,w:500,label:'DEPTH ALONG THE RAY',min:.6,max:1.5,step:.005,def:1,ends:['NEARER','FARTHER'],fmt:v=>v===1?'MATCH':(v>1?'+':'−')+Math.abs(100*(v-1)).toFixed(0)+'%'},
 16:{x:98,y:845,w:500,label:'MOVE THE PIXEL IN VIEW 32',min:-30,max:30,step:.5,def:0,ends:['30 PX LEFT','30 PX RIGHT'],fmt:v=>(v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(1)+' PX'},
 19:{x:610,y:975,w:700,label:'',min:0,max:1,step:.01,def:.55,ends:['3D POINTS','PHOTOGRAPH'],fmt:()=>'',when:()=>look.goal},
 21:{x:103,y:670,w:504,min:0,max:95,step:1,def:95,strip:1},
 22:{x:97,y:815,w:655,min:0,max:95,step:1,def:42,strip:1,tall:88},
 24:{x:101,y:985,w:560,label:'TRUNCATION',min:30,max:180,step:1,def:92,ends:['NARROW BAND','WIDE BAND'],fmt:v=>(v/38).toFixed(1)+' VOXELS'},
 25:{x:112,y:812,w:406,label:'MOVE THE SURFACE THROUGH THE CUBE',min:-.8,max:.8,step:.01,def:0,ends:['BELOW','ABOVE'],fmt:()=>''},
 27:{x:99,y:700,w:500,label:'REBUILD THE HOUSE',min:0,max:2,step:.01,def:2,ends:['POINTS','TEXTURE'],mid:'SURFACE',fmt:()=>'',when:()=>!rig.goal,ease:1},
 39:{x:238,y:785,w:560,label:'IF ZOOM WAITED LONGER',min:.28,max:.8,step:.01,def:.28,ends:['0.28 S AS TESTED','0.80 S'],fmt:v=>v.toFixed(2)+' s'}
};
const lookMix={x:610,y:975,w:700,label:'',min:0,max:1,step:.01,def:1,ends:['3D MODEL','PHOTOGRAPH'],fmt:()=>''};
const slider=()=>step===27&&look.goal?lookMix:sliders[step];
const slot=s=>s===lookMix?'mix':step;
function val(n){return n in lab.value?lab.value[n]:n==='mix'?lookMix.def:sliders[n].def}
const read=s=>s.get?s.get():val(slot(s));
function put(s,v){
 v=clamp(Math.round(v/s.step)*s.step,s.min,s.max);
 const old=read(s);if(s.set)s.set(v);else lab.value[slot(s)]=v;
 lab.used=true;if(s.step/(s.max-s.min)>.009&&v!==old&&time-swept>.05){swept=time;play('select',.09,1+.4*(v-s.min)/(s.max-s.min))}
}
const depthPick=v=>(step===21||step===22)&&!animation&&step in lab.value?lab.value[step]:v;
const usable=s=>s&&settled(step)&&!lab.panelGoal&&(!s.when||s.when())&&!quiet();
const onSlider=(s,x,y)=>usable(s)&&x>s.x-24&&x<s.x+s.w+24&&Math.abs(y-s.y)<(s.tall||30);

/* what each cue asks the original drawing code to do differently */
const keyHidden=s=>step===4&&!animation&&s<val(4)-.001&&val(4)>2;
const matchHidden=r=>step===9&&!animation&&r[5]/r[6]>=val(9)&&val(9)<.75;
const truncation=()=>step===24&&!animation?val(24):92;
const cubeActive=()=>step===25&&!animation&&25 in lab.value&&!quiet();
const viewing=()=>look.k>0||rig.k>0;
const textFade=()=>1-Math.max(look.k,step===27?rig.k:0);
const build=()=>step===27&&!animation?val(27):2;

/* camera flight */
function eyeOf(c){
 const [a,b,d]=c.r.map(r=>V(...r)),x=b.clone().sub(a).normalize(),y=a.clone().sub(d).normalize(),z=x.clone().cross(y),m=new T.Matrix4().makeBasis(x,y,z);
 const q=new T.Quaternion().setFromRotationMatrix(m).invert(),mid=b.clone().add(d).multiplyScalar(.5).applyQuaternion(q);
 return {q,e:V(...c.p),s:[960+focal*mid.x/mid.z,500-focal*mid.y/mid.z]}
}
const eyeFrom=()=>basis.position.clone().negate().applyQuaternion(basis.quaternion.clone().invert());
function fly(to,k){
 const e=eyeFrom().lerp(to.e,k);shift=lerp(shift,to.s,k);basis.quaternion.slerp(to.q,k);
 basis.position.copy(e.applyQuaternion(basis.quaternion).negate())
}
const baseCamera=camera;
camera=function(...a){
 baseCamera(...a);cloudPx.value=fx.px.value;if(quiet()||!viewing())return;
 if(rig.k>0){
  const q=new T.Quaternion().setFromEuler(new T.Euler(.34+spin.x+.02*Math.sin(time*.32),-.27+.05*Math.sin(time*.31)+spin.y,-.07,'XYZ')),t=V(1.1,.55,2.3).applyQuaternion(q).negate();t.z-=13.4/spin.z;
  fly({q,e:t.negate().applyQuaternion(q.clone().invert()),s:[1130,540]},ease(rig.k))
 }
 if(look.k>0)fly(look.eye,ease(look.k));
 lens.projectionMatrix.elements[8]=1-shift[0]/960;lens.projectionMatrix.elements[9]=shift[1]/540-1;
 for(const m of [cloud,figure,dense]){m.position.copy(basis.position);m.quaternion.copy(basis.quaternion)}
 if(look.k>0){
  const c=look.c,d=c===A||c===B?planeSize():c===third&&step===19?1.63:.68,s=step===27?lookMix:sliders[19];
  if(step===19){ // the points give way as the photograph comes up
   const v=read(s);cloud.material.uniforms.ghost.value=mix(.13,.62*Math.pow(1-v,1.35),ease(look.k));cloudPx.value=fx.px.value*mix(1,.55,ease(look.k))
  }
  basePlate(c,plane(c,d),S(0,.3,look.k)*mix(1,read(s),S(.8,1,look.k)),-.1,-.1,1,.5*(1-look.k));c.obj.renderOrder=50
 }
};
const basePlate=plate;
plate=function(c,xy,opacity,...rest){
 if(quiet())return basePlate(c,xy,opacity,...rest);
 if(look.k>0){if(c===look.c)return;opacity*=1-look.k}
 if(step===1&&front.k>0){
  if(c===front.c){basePlate(c,blend(xy,flat(960,470,958),ease(front.k)),opacity,-.04,-.04,mix(rest[2],1,front.k),.42);c.obj.renderOrder=95;return}
  rest[2]*=1-.62*front.k
 }
 basePlate(c,xy,opacity,...rest)
};
const cloudPx=cloud.material.uniforms.px={value:1};
// The small photographs become sharp ones when a camera is opened.
function sharpen(c){
 if(c.sharp||c===A||c===B)return;c.sharp=true;
 const im=new Image();im.onload=()=>{const t=new T.Texture(im);t.needsUpdate=true;c.obj.material.uniforms.photo.value=t;if(c.obj.material.uniforms.cut.value)c.obj.material.uniforms.cut.value=t};im.src='data:image/webp;base64,'+views36[c.id]
}
function openCamera(c){sharpen(c);look.next=null;if(look.k>.02&&look.c!==c){snapshot();look.k=.72}look.c=c;look.eye=eyeOf(c);look.goal=1;play('shutter',.4)}
function closeCamera(){look.goal=0;play('back',.4)}
const ring=()=>optics.order.map(i=>plates[i]);
function stepCamera(d){const r=ring(),i=r.indexOf(look.c);openCamera(r[(i+d+36)%36])}
function camerasOut(){return step===19&&settled(19)||step===27&&settled(27)&&rig.k>.6}
function nearestCamera(x,y){
 if(!camerasOut()||look.goal)return null;let best=null,far=52;
 for(const c of plates){const o=project(c.p),f=plane(c,.68),m=[(f[0][0]+f[3][0])/2,(f[0][1]+f[3][1])/2];if(o[2]<.5)continue;
  for(const q of [o,m]){const d=Math.hypot(q[0]-x,q[1]-y);if(d<far){far=d;best=c}}}
 return best
}
function inside(xy,x,y){
 const q=[xy[0],xy[1],xy[3],xy[2]];let s=0;
 for(let i=0;i<4;i++){const a=q[i],b=q[(i+1)%4],k=Math.sign((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]));if(s&&k&&k!==s)return false;s=k||s}
 return true
}
function photoUnder(x,y){if(!settled(1)||front.goal)return null;return plates.filter(c=>c.xy&&inside(c.xy,x,y)).sort((a,b)=>b.obj.renderOrder-a.obj.renderOrder)[0]||null}

/* reset, called by go() and resetAction() callers */
const labDirty=()=>lab.used||look.k>0||rig.k>0||front.k>0||lab.panel>0||texMix!==1||accPick!==3;
function resetLab(){
 lab.value={};lab.used=false;lab.grab=null;lab.panel=lab.panelGoal=0;look.k=look.goal=0;rig.k=rig.goal=0;front.k=front.goal=0;texMix=texGoal=1;accPick=3;noRansac=1;lab.ransacOff=false;cell=[5,2];pose3=0;palm=[0,0];cloud.renderOrder=2;cubeTilt=.36;
 if(live)stopLive()
}

/* keys and pointer */
const hasPanel=n=>n===14||n===35||n===36;
function labKey(k){
 if(quiet()||animation||!menu.inert)return false;
 if(k==='escape'||k==='0'){
  if(lab.panelGoal){lab.panelGoal=0;play('back',.4);return true}
  if(look.goal){closeCamera();return true}
  if(rig.goal){rig.goal=0;play('back',.4);return true}
  if(front.goal){front.goal=0;play('back',.4);return true}
  if(live){stopLive();return true}
  if(k==='0'&&lab.used){snapshot();lab.value={};lab.used=false;if(step===13)manualFit=fromFit=0;return step===12}
  return false
 }
 if(k==='arrowup'||k==='arrowdown'){
  if(look.goal&&step===19||look.goal&&step===27||usable(slider())){const s=slider(),d=(s.max-s.min)/(s.strip?95:20);put(s,read(s)+(k==='arrowup'?d:-d));if(s.drop&&!s.strip)s.drop();wake()}return true
 }
 if(k==='e'&&hasPanel(step)){lab.panelGoal=1-lab.panelGoal;play(lab.panelGoal?'inspect':'back',.42);return true}
 if(k==='e'&&step===27){if(look.goal)closeCamera();rig.goal=1-rig.goal;if(rig.goal){lab.value={};play('turn',.45)}else play('back',.4);return true}
 if(look.goal&&(k===','||k==='.')){stepCamera(k==='.'?1:-1);return true}
 if(step===28&&k==='t'){texGoal=1-texGoal;play('inspect');return true}
 if(step===30&&/^[1-4]$/.test(k)){pickAccuracy(+k-1);return true}
 if(step===36&&lab.panelGoal&&/^[1-5]$/.test(k)){pose3=+k-1;play('select',.33);return true}
 if(step===38&&k==='l'){live?stopLive():startLive();return true}
 return false
}
const baseKey=extraKey;extraKey=k=>labKey(k)||(lab.panelGoal||live&&/^[1-5]$/.test(k)?false:baseKey(k));
addEventListener('keydown',e=>{ // sliders repeat while an arrow is held; Escape closes a lab
 if(e.ctrlKey||e.metaKey||e.altKey)return;const k=e.key.toLowerCase();
 if(e.repeat&&(k==='arrowup'||k==='arrowdown')&&labKey(k))e.preventDefault()
});
function pickAccuracy(j){if(j===accPick)return;snapshot();accPick=j;play('inspect',.42)}
const where=e=>{const r=gl.domElement.getBoundingClientRect();return [(e.clientX-r.left)*W/r.width,(e.clientY-r.top)*H/r.height]};
const hitAt=(x,y)=>lab.show>.3?lab.hits.find(h=>x>h[0]&&x<h[0]+h[2]&&y>h[1]&&y<h[1]+h[3]):null;
gl.domElement.addEventListener('pointerdown',e=>{
 if(quiet()||animation||!menu.inert)return;const [x,y]=where(e),stop=()=>{e.stopImmediatePropagation();gl.domElement.setPointerCapture(e.pointerId)};mouse=[x,y];
 downAt=[x,y];wake();
 const h=hitAt(x,y);if(h){stop();downAt=null;h[4]();return}
 const s=slider();if(onSlider(s,x,y)&&(!s.strip||step!==22||x<770)){stop();downAt=null;lab.grab=s;put(s,mix(s.min,s.max,(x-s.x)/s.w));return}
 if(lab.panelGoal){stop();panelDown(x,y);return}
 if(look.goal||front.goal){stop();return}
 if(step===30&&y>838&&y<948&&x>90){stop();downAt=null;pickAccuracy(clamp(Math.floor((x-85)/446),0,3));return}
},true);
addEventListener('pointermove',e=>{
 if(quiet())return;mouse=where(e);
 if(lab.grab){const s=lab.grab;put(s,mix(s.min,s.max,(mouse[0]-s.x)/s.w))}
 else if(lab.panelGoal&&lab.at&&step===36){palm=[clamp(lab.at[2]+(mouse[1]-lab.at[1])*.008,-1.2,1.2),lab.at[3]+(mouse[0]-lab.at[0])*.008]}
 if(!animation&&menu.inert&&(hitAt(...mouse)||onSlider(slider(),...mouse)||nearestCamera(...mouse)||photoUnder(...mouse)))gl.domElement.style.cursor='pointer'
});
addEventListener('pointerup',e=>{
 if(quiet())return;const [x,y]=where(e);
 if(lab.grab){lab.grab.drop?.();lab.grab=null}
 lab.at=null;
 if(!downAt||Math.hypot(x-downAt[0],y-downAt[1])>6||animation||!menu.inert){downAt=null;return}
 downAt=null;if(lab.panelGoal)return;
 if(look.goal){closeCamera();return}
 if(front.goal){front.goal=0;play('back',.4);return}
 const c=nearestCamera(x,y);if(c){openCamera(c);return}
 const f=photoUnder(x,y);if(f){sharpen(f);front.c=f;front.goal=1;play('shutter',.36)}
});
addEventListener('pointercancel',()=>{lab.grab=lab.at=downAt=null});

/* drawing helpers in the DUST style */
function button(s,x,y,fn,align='left',color=amber,size=16){
 label(s,x,y,color,align,size,1.6);const w=ctx.measureText(s).width,l=align==='center'?x-w/2:align==='right'?x-w:x,over=mouse&&mouse[0]>l-14&&mouse[0]<l+w+14&&Math.abs(mouse[1]-y)<24;
 if(over)line([l,y+17],[l+w,y+17],orange,1.6);lab.hits.push([l-14,y-24,w+28,48,fn])
}
function drawSlider(s){
 const v=read(s),u=(v-s.min)/(s.max-s.min),x=s.x+s.w*u,y=s.y;
 if(s.strip)return;
 if(s.label)label(s.label,s.x,y-34,amber,'left',16,1.6);
 const f=s.fmt(v);if(f)label(f,s.x+s.w,y-34,white,'right',19,.5);
 line([s.x,y],[s.x+s.w,y],'#ffffff30',4);line([s.x,y],[x,y],orange,4);
 if(s.stop)for(let i=0;i<4;i++)dot(s.x+s.w*i/3,y,4.5,'#d9b899');
 glow(x,y,34);dot(x,y,9,orange);dot(x,y,4,white);
 if(s.ends[0]){label(s.ends[0],s.x,y+32,soft,'left',14,1.2);label(s.ends[1],s.x+s.w,y+32,soft,'right',14,1.2)}
 if(s.mid)label(s.mid,s.x+s.w/2,y+32,soft,'center',14,1.2)
}
function veil(a){ctx.save();ctx.globalAlpha*=a;ctx.fillStyle=dark;ctx.fillRect(0,104,W,H);ctx.restore()}
function box(c,color,width,size=.68){const o=project(c.p),q=plane(c,size);if(o[2]<.5)return null;for(const [j,k] of [[0,1],[1,3],[3,2],[2,0]]){line(o,q[j],color,width);line(q[j],q[k],color,width+.3)}return [o,q]}

/* geometry on cues 16 and 17 */
function pixelIn(c,X){ // where a 3D point lands in a 1200 x 900 photograph
 const [a,b,d]=c.r.map(r=>V(...r)),n=b.clone().sub(a),m=d.clone().sub(a),v=V(...X).sub(V(...c.p));
 const k=new T.Matrix3().set(a.x,n.x,m.x,a.y,n.y,m.y,a.z,n.z,m.z).invert(),q=v.applyMatrix3(k);return [1200*q.y/q.x,900*q.z/q.x]
}
function crossing(a,u,b,v){ // midpoint of the shortest segment between two rays
 const w=a.clone().sub(b),A2=u.dot(u),B2=u.dot(v),C2=v.dot(v),D2=u.dot(w),E2=v.dot(w),n=A2*C2-B2*B2,s=(B2*E2-C2*D2)/n,t=(A2*E2-B2*D2)/n;
 const x=a.clone().addScaledVector(u,s),y=b.clone().addScaledVector(v,t);return {x,y,mid:x.clone().lerp(y,.5)}
}
const cut=(x,y)=>x>=0&&x<=1200&&y>=0&&y<=900;
function depthDemo(v){
 const X=V(...scan.landmarks[pick[0]][0]),a=V(...A.p),P=a.clone().lerp(X,val(15)),hit=pixelIn(B,P.toArray()),o=project(P.toArray()),off=val(15)!==1;
 const trail=[];for(let i=0;i<=36;i++){const q=pixelIn(B,a.clone().lerp(X,.6+.9*i/36).toArray());if(cut(...q))trail.push(at(B,...q))}
 layer(v,()=>{
  for(let i=1;i<trail.length;i++)line(trail[i-1],trail[i],amber,3);
  line(project(B.p),o,'#ffe0b8cc',1.8,[7,8]);glow(o[0],o[1],46);dot(o[0],o[1],8,white);dot(o[0],o[1],17,orange,true,2);
  if(cut(...hit)){const q=at(B,...hit);glow(...q,26);dot(...q,6,white)}
  const miss=Math.hypot(hit[0]-pick[1],hit[1]-pick[2]);
  lines(['Move the point along the ray. View 30','never changes. In view 32 it slides','along the epipolar line.'],98,585,25);
  if(off)label(cut(...hit)?miss.toFixed(0)+' PX FROM THE MATCH IN VIEW 32':'OUTSIDE VIEW 32',98,848,miss<6?white:orange,'left',18)
 })
}
function noiseDemo(v){
 const d=val(16),X=scan.landmarks[pick[0]][0],a=V(...A.p),b=V(...B.p),k=scan.keys[pick[0]],u=ray(A,...k),t0=crossing(a,u,b,ray(B,pick[1],pick[2])).mid,r=crossing(a,u,b,ray(B,pick[1]+d,pick[2]));
 layer(v,()=>{
  if(d){
   const m=project(r.mid.toArray()),far=project(b.clone().addScaledVector(ray(B,pick[1]+d,pick[2]),4.3).toArray()),o=project(b.toArray()),h=at(B,pick[1]+d,pick[2]);
   line(o,m,white,2.2,[9,7]);if(m[2]>.2)line(project(X),m,'#ff8545aa',1.6,[3,5]);dot(...h,5,white);glow(m[0],m[1],52);dot(m[0],m[1],8,white);dot(m[0],m[1],18,white,true,2);
   const change=100*(r.mid.distanceTo(a)/t0.distanceTo(a)-1),gap=pixelIn(B,r.mid.toArray()),e=Math.hypot(gap[0]-pick[1]-d,gap[1]-pick[2]);
   label('DEPTH '+(change>0?'+':'−')+Math.abs(change).toFixed(1)+'%      VIEW 32 ERROR '+e.toFixed(2)+' PX',98,935,orange,'left',18,1)
  }else label('A SMALL PIXEL ERROR MOVES THE POINT ALONG THE RAY',98,935,soft,'left',15,1)
 })
}
/* magnifier on cue 12 */
function loupe(v){
 const row=hover||pick,k=scan.keys[row[0]],R=104;
 layer(v,()=>[[A,k[0],k[1]],[B,row[1],row[2]]].forEach(([c,x,y],i)=>{
  const im=c.obj.material.uniforms.photo.value.image,o=at(c,x,y),q=[clamp(o[0]+(i?150:-150),(i?1038:82)+R,(i?1838:882)-R),o[1]>430?o[1]-160:o[1]+170],n=im.naturalWidth/1200,s=92*n;
  line(o,q,'#ffc496aa',1.6);ctx.save();ctx.beginPath();ctx.arc(...q,R,0,2*PI);ctx.fillStyle=dark;ctx.fill();ctx.clip();ctx.drawImage(im,x*n-s/2,y*n-s/2,s,s,q[0]-R,q[1]-R,2*R,2*R);ctx.restore();
  dot(...q,R,'#000000a0',true,7);dot(...q,R,orange,true,2.4);dot(...q,9,orange,true,2)
 }))
}
/* one marching cubes cell: a tilted surface moves through it and the triangles follow */
let cubeTilt=.36; // leans forward when used, so the surface is never seen edge-on
function cubeLab(){
 const level=val(25),turn=new T.Euler(cubeTilt=mix(cubeTilt,.78,.09),time*.26,0),place=(x,y,z)=>{const v=V(x*85,y*85,z*85).applyEuler(turn);return [315+v.x,565+v.y,v.z]};
 // Height of the surface above the cell centre. The tilt and level match the original drawing at rest.
 const gap=(x,y,z)=>-.04-level*2+.37*x+.05*z-y;      // positive in front of the surface, negative behind it
 const at8=i=>[i&1?1:-1,i&2?1:-1,i&4?1:-1],f=[...Array(8).keys()].map(i=>gap(...at8(i))),hits=[];
 for(let i=0;i<8;i++)for(const bit of [1,2,4])if(!(i&bit)){
  const a=at8(i),b=at8(i+bit);line(place(...a),place(...b),'#ffcb9699',1.8);
  if(f[i]*f[i+bit]<0)hits.push(lerp(a,b,f[i]/(f[i]-f[i+bit])))
 }
 if(hits.length>2){
  const m=hits.reduce((a,b)=>a.map((v,i)=>v+b[i]/hits.length),[0,0,0]),n=V(.37,-1,.05).normalize(),u=V(1,0,0).cross(n).normalize(),w=n.clone().cross(u);
  hits.sort((a,b)=>{const g=q=>{const d=V(q[0]-m[0],q[1]-m[1],q[2]-m[2]);return Math.atan2(d.dot(w),d.dot(u))};return g(a)-g(b)});
  const q=hits.map(h=>place(...h));poly(q,'#ff843786',amber,2);for(let i=2;i<q.length-1;i++)line(q[0],q[i],white,2);q.forEach(h=>dot(h[0],h[1],4.5,white))
 }
 const front=f.filter(v=>v>0).length,cuts=hits.length;
 f.forEach((v,i)=>{const [x,y]=place(...at8(i));dot(x,y,7,v>0?orange:'#83acd8')});
 label(front+' IN FRONT',112,372,orange,'left',17,1);label(8-front+' BEHIND',518,372,'#a9cfee','right',17,1);
 label(cuts>2?cuts+' EDGES CROSSED    /    '+(cuts-2)+(cuts===3?' TRIANGLE':' TRIANGLES'):'NO SIGN CHANGE    /    NO TRIANGLES',315,905,cuts>2?white:soft,'center',17,1)
}
/* lab panels */
const sets=[['Keyboard',11,11],['Dancer',65,49],['House',36,36]];
function ransacPanel(){
 const on=noRansac;label('SIFT MATCHES    /    EARLY CAMERA STAGE',97,196,orange);showText(on>.5?'With RANSAC':'Without RANSAC',94,284,76);
 lines(['Each square is one photograph. A filled square','means the pipeline found its camera.'],98,376,28);
 showText(String(Math.round(96*on)),1826,258,150,'right');label('OF 112 CAMERAS PLACED',1826,372,amber,'right',18);
 let x=98;sets.forEach(([n,t,k],j)=>{
  const cols=[4,16,9][j],w=54;txt(n,x,503,32,white,540,'left',-1);label((on>.5?k:0)+' / '+t,x,544,amber,'left',18,1);
  for(let i=0;i<t;i++){const u=x+(i%cols)*w,q=572+Math.floor(i/cols)*w,f=i<k?S(i/t*.5,.5+i/t*.5,on):0;ctx.strokeStyle='#ffffff38';ctx.lineWidth=2;ctx.strokeRect(u+1,q+1,42,42);if(f>0){ctx.fillStyle=orange;layer(f,()=>ctx.fillRect(u+22-22*f,q+22-22*f,44*f,44*f))}}
  x+=cols*w+84
 });
 button(lab.ransacOff?'TURN RANSAC ON':'TURN RANSAC OFF',98,940,()=>{lab.ransacOff=!lab.ransacOff;play(lab.ransacOff?'off':'on',.45)},'left',orange,20);
 if(on<.5)label('WITHOUT IT, WRONG MATCHES BEND EVERY CAMERA FIT',560,940,soft,'left',15,1)
}
const classes=['Zoom in','Zoom out','Reset','Rotate left','Rotate right','No command'],confusion=[[28,0,0,0,0,9],[0,44,0,0,0,18],[0,0,39,0,0,17],[0,0,0,50,1,19],[0,0,0,0,75,27],[0,2,14,9,4,41]];
const gx=880,gy=300,gw=152,gh=98;
function matrixPanel(){
 label('TRAINED CLASSIFIER    /    397 IMAGES',97,196,orange);showText('Where it fails',94,284,76);
 lines(['Rows show the pose in the photograph.','Columns show what the model read.'],98,376,28);
 if(mouse&&mouse[0]>gx&&mouse[0]<gx+6*gw&&mouse[1]>gy&&mouse[1]<gy+6*gh)cell=[Math.floor((mouse[1]-gy)/gh),Math.floor((mouse[0]-gx)/gw)];
 classes.forEach((c,i)=>{txt(c,gx+gw*(i+.5)-3,gy-30,20,soft,500,'center',-.4);txt(c,gx-22,gy+gh*(i+.5)-3,22,soft,500,'right',-.4)});
 confusion.forEach((r,i)=>{const n=r.reduce((a,b)=>a+b);r.forEach((v,j)=>{const x=gx+j*gw,y=gy+i*gh,f=v/n;ctx.fillStyle='#ffffff0d';ctx.fillRect(x,y,gw-6,gh-6);if(v)layer(.12+.88*f,()=>{ctx.fillStyle=i===j?orange:'#5f8db4';ctx.fillRect(x,y,gw-6,gh-6)});
  txt(String(v),x+gw/2-3,y+gh/2-2,30,v?white:'#ffffff55',560,'center',-.5);if(i===cell[0]&&j===cell[1]){ctx.strokeStyle=amber;ctx.lineWidth=3;ctx.strokeRect(x-1,y-1,gw-4,gh-4)}})});
 const [i,j]=cell,n=confusion[i].reduce((a,b)=>a+b),v=confusion[i][j];
 showText(v+' of '+n,95,560,90);lines(i===j?['“'+classes[i]+'” images were read correctly.']:['“'+classes[i]+'” images were read as','“'+classes[j]+'”.'],98,650,28);
 if(i!==j&&v)lines(j===5?['A missed command. The user holds the pose','a little longer.']:i===5?['The model moves when nobody asked. This is','the more disturbing mistake.']:['One command taken for another. This is rare.'],98,760,26);
 label('POINT AT A CELL',98,940,amber,'left',16,1.6)
}
const poseKeys=['open_palm','fist','ok','three2','three'];
function drawSolidHand(q,pts,side,ok,cos){
 const palmSide=cos>0,skin=palmSide?'#bd7d57':'#586a7d',rim=palmSide?'#7a4a30':'#364452',glint=palmSide?'#dca67f66':'#8195aa66',wide=[0,62,58,52,48,58,52,48,44,60,54,50,46,58,52,48,44,52,46,42,38];
 const parts=[];for(const ch of [[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16],[17,18,19,20]])for(let j=1;j<4;j++)parts.push([(q[ch[j-1]][2]+q[ch[j]][2])/2,ch[j-1],ch[j]]);
 const z=(q[0][2]+q[5][2]+q[17][2])/3;parts.push([z,-1]);parts.sort((a,b)=>b[0]-a[0]);
 const axis=V(...pts[5]).sub(V(...pts[17])).normalize(),vec=(a,b)=>V(...pts[b]).sub(V(...pts[a])).normalize();
 // Back of a finger: across the hand axis and the bone, on the side away from the palm.
 const out=V(...pts[5]).sub(V(...pts[0])).cross(V(...pts[17]).sub(V(...pts[0]))).normalize().multiplyScalar(side),sign=Math.sign(axis.clone().cross(vec(0,9)).dot(out))||1;
 const bone=(a,b,w,c)=>line(q[a],q[b],c,w*(q[a][3]+q[b][3])/2);
 for(const [,a,b] of parts){
  if(a<0){
   for(const [grow,c] of [[64,rim],[56,skin]]){ctx.lineJoin='round';poly([0,1,5,9,13,17].map(i=>q[i]),c,c,grow*q[0][3])}
   if(palmSide){ // creases
    ctx.strokeStyle='#8d583a';ctx.lineWidth=4;const m=(i,j,t)=>lerp(q[i],q[j],t),curve=(u,v,w)=>{ctx.beginPath();ctx.moveTo(u[0],u[1]);ctx.quadraticCurveTo(v[0],v[1],w[0],w[1]);ctx.stroke()};
    curve(m(17,0,.18),m(9,0,.36),m(5,9,.55));curve(m(5,0,.16),m(9,0,.42),m(17,0,.5));curve(m(5,1,.3),m(9,0,.55),m(0,9,.12))
   }else for(const i of [5,9,13,17]){dot(q[i][0],q[i][1],17*q[i][3],'#7f93a8');line(q[i],lerp(q[i],q[0],.62),'#73879b',5)} // knuckles and tendons
   continue
  }
  const w=(wide[a]+wide[b])/2*.9;ctx.lineCap='butt';bone(a,b,w+8,rim);ctx.lineCap='round';if(b%4===0)dot(q[b][0],q[b][1],(w+8)*q[b][3]/2,rim);bone(a,b,w,skin);bone(a,b,w*.42,glint);
  const d=vec(a,b),back=axis.clone().cross(d).multiplyScalar(sign).normalize();
  if(b>4&&b%4===0&&back.z<-.12){ // a nail, only when this fingertip shows its back
   const v=lerp(q[a],q[b],1.02),t=Math.atan2(q[b][1]-q[a][1],q[b][0]-q[a][0]);ctx.save();ctx.translate(v[0],v[1]);ctx.rotate(t);ctx.beginPath();ctx.ellipse(0,0,15*q[b][3],Math.max(2,12*-back.z)*q[b][3],0,0,2*PI);ctx.fillStyle='#f1ddcd';ctx.fill();ctx.restore()
  }
 }
 ctx.save();ctx.globalAlpha*=.9;for(const ch of [[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[0,17]])for(let j=1;j<ch.length;j++)line(q[ch[j-1]],q[ch[j]],amber,2.6);q.forEach(v=>{dot(v[0],v[1],6.5*v[3],orange);dot(v[0],v[1],3.2*v[3],white)});ctx.restore();
 label(palmSide?'PALM SIDE':'BACK OF THE HAND',1290,918,palmSide?amber:'#a9cfee','center',19,2)
}
const palmCos=()=>{const h=handPoses[poseKeys[pose3]],e=new T.Euler(palm[0],-palm[1],0,'XYZ');return poseRules.facing(h.w.map(q=>V(...q).applyEuler(e).toArray()))*(h.side==='Left'?1:-1)};
function palmPanel(){
 const src=handPoses[poseKeys[pose3]],e=new T.Euler(palm[0],-palm[1],0,'XYZ'),pts=src.w.map(q=>V(...q).applyEuler(e).toArray());
 const side=src.side==='Left'?1:-1,cos=palmCos(),deg=Math.acos(clamp(cos,-1,1))*180/PI,ok=cos>=.7;
 const [,,scores]=poseRules.classify(pts,Math.abs(palm[0])+Math.abs(palm[1])<.02?src.xy:null);
 label('MEASURED LANDMARKS    /    THE VIEWER’S OWN RULES',97,196,orange);showText('Turn the hand',94,284,76);
 lines(['Finger reach is measured in 3D, relative to','palm size, so turning the hand does not','change its pose score. The palm check','does change.'],98,376,28);
 const cx=1290,cy=520,mid=pts[9].map((v,i)=>(v+pts[0][i])/2),scale=292/V(...src.w[9]).sub(V(...src.w[0])).length();
 // Perspective and a solid skin make it clear which side is towards the camera.
 const q=pts.map(v=>{const x=(v[0]-mid[0])*scale,y=(v[1]-mid[1])*scale,z=(v[2]-mid[2])*scale,k=1350/(1350+z);return [cx+x*k,cy+y*k+62,z,k]});
 drawSolidHand(q,pts,side,ok,cos);
 label('PALM ANGLE',98,585,soft);showText(deg.toFixed(0)+'°',95,650,66);label(ok?'FACES THE CAMERA':'ZOOM BLOCKED',300,652,ok?amber:'#a9cfee','left',19);
 poseKeys.forEach((k,j)=>{const y=742+j*40,v=scores[k]||0;label((j+1)+'  '+hands[j].toUpperCase(),98,y,j===pose3?orange:soft,'left',16,1);line([300,y],[640,y],'#ffffff28',5);if(v>.01)line([300,y],[300+340*v,y],v>=.65?orange:'#8fb7d8',5);lab.hits.push([90,y-18,560,36,()=>{pose3=j;play('select',.33)}])});
 line([521,722],[521,922],'#ffffff66',1.4,[4,6]);label('0.65',521,944,soft,'center',14,.5);
 label('DRAG THE HAND    /    1–5 CHANGE POSE',cx,962,amber,'center',16,1.6)
}
function panelDown(x,y){if(step===36)lab.at=[x,y,palm[0],palm[1]]}

/* webcam control on cue 39, only after the presenter asks for it */
function stopLive(){const l=live;live=null;if(!l)return;l.on=false;clearTimeout(l.timer);l.stream.getTracks().forEach(t=>t.stop());l.video.srcObject=null;l.det.close();rot=0;mag=1;action=previous=2;startedAt=-10;play('off',.4)}
async function startLive(){
 if(liveBusy||live)return;liveBusy=true;liveNote='LOADING THE HAND MODEL';let stream,det;const here=()=>step===38;
 try{
  if(!window.HandPack)await new Promise((ok,no)=>{const s=document.createElement('script');s.src='assets/livehand.js';s.onload=ok;s.onerror=()=>no(Error('ASSETS/LIVEHAND.JS IS MISSING'));document.head.append(s)});
  if(!navigator.mediaDevices?.getUserMedia)throw Error('THIS BROWSER BLOCKS THE CAMERA. USE CHROME OR EDGE');
  det=await HandPack.create();liveNote='ALLOW THE CAMERA';
  stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},frameRate:{ideal:30}}}).catch(e=>{throw Error(e.name==='NotFoundError'?'NO CAMERA FOUND':e.name==='NotReadableError'?'ANOTHER APP IS USING THE CAMERA':'CAMERA BLOCKED. ALLOW IT IN THE ADDRESS BAR')});
  const video=document.createElement('video');video.muted=true;video.playsInline=true;video.srcObject=stream;await video.play();
  if(!here()||animation){stream.getTracks().forEach(t=>t.stop());det.close();return}
  const g=new poseRules.Gate();live={on:true,stream,det,video,pts:null,cmd:'',pose:'',held:0,need:.28,seen:0,word:'Show a pose',note:'RAISE ONE HAND'};
  rot=0;mag=1;startedAt=-10;play('on',.5);
  const l=live;let frame=-1;
  const scan1=()=>{
   if(!l.on)return;l.timer=setTimeout(scan1,10);if(video.currentTime===frame||video.readyState<2)return;frame=video.currentTime;
   const w=video.videoWidth,h=video.videoHeight,r=det.detectForVideo(video,performance.now()),up=r.landmarks.map((_,i)=>i).filter(i=>{const q=r.landmarks[i];return (q[0].y-q[9].y)*h>.75*Math.abs(q[0].x-q[9].x)*w});
   let pose='',turn=false;l.pts=null;
   if(up.length===1){const i=up[0],xy=r.landmarks[i].map(q=>[q.x*w,q.y*h]);l.pts=r.landmarks[i].map(q=>[q.x,q.y]);
    if(xy.every(([x,y])=>x>=0&&y>=0&&x<w&&y<h)){const wp=r.worldLandmarks[i].map(q=>[q.x,q.y,q.z]);pose=poseRules.classify(wp,xy)[0];
     if(pose==='open_palm'||pose==='fist'){const s=(r.handedness||r.handednesses)[i]?.[0];if(!s||!poseRules.facesCamera(wp,s.categoryName,s.score)){pose='';turn=true}}}}
   if(pose===poseRules.IDLE)pose='';
   const [cmd,held,need]=g.update(pose||poseRules.IDLE,performance.now()/1000),j=poseKeys.indexOf(pose);
   if(cmd!==poseRules.IDLE&&l.cmd!==cmd)play('select',.33);
   l.cmd=cmd===poseRules.IDLE?'':cmd;l.pose=pose;l.held=held;l.need=need||.28;l.seen=performance.now();if(j>=0){action=j;l.word=commands[j]}else l.word=turn?'Turn your palm':'Show a pose';if(cmd==='reset')l.home=true;
   l.note=turn?'FACE THE CAMERA':j<0?(up.length>1?'ONE HAND ONLY':'RAISE ONE HAND'):l.cmd||held>=1?'CONFIRMED':'HOLD'
  };scan1()
 }catch(e){console.warn(e);stream?.getTracks().forEach(t=>t.stop());det?.close();message(e.message);if(live)stopLive()}
 finally{liveBusy=false}
}
function moveLive(dt){
 if(!live)return;const c=performance.now()-live.seen<450?live.cmd:'';
 rot+=(c==='rotate_right'?1:c==='rotate_left'?-1:0)*.96*dt;mag=clamp(mag*Math.exp((c==='zoom_in'?1:c==='zoom_out'?-1:0)*.42*dt),.52,1.52);
 if(live.home){rot=Math.atan2(Math.sin(rot),Math.cos(rot));rot=glide(rot,0,5,dt);mag=glide(mag,1,5,dt);if(!rot&&mag===1)live.home=false}if(c&&c!=='reset')live.home=false
}
function drawLive(x,y,w){
 const v=live.video,s=Math.min(v.videoWidth,v.videoHeight),sx=(v.videoWidth-s)/2,sy=(v.videoHeight-s)/2;
 ctx.save();ctx.beginPath();ctx.arc(x,y,w*.498,0,2*PI);ctx.clip();ctx.translate(x,y);ctx.scale(-1,1);ctx.filter='saturate(80%) contrast(105%)';ctx.drawImage(v,sx,sy,s,s,-w/2,-w/2,w,w);ctx.filter='none';
 const g=ctx.createRadialGradient(0,0,w*.1,0,0,w*.505);g.addColorStop(0,'#120a0626');g.addColorStop(.78,'#15100e78');g.addColorStop(1,'#0b0b0cf0');ctx.fillStyle=g;ctx.fillRect(-w/2,-w/2,w,w);ctx.restore();
 if(!live.pts)return;const q=live.pts.map(([a,b])=>[x-w*((a*v.videoWidth-sx)/s-.5),y+w*((b*v.videoHeight-sy)/s-.5)]);
 for(const ch of [[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[0,17]])for(let j=1;j<ch.length;j++)line(q[ch[j-1]],q[ch[j]],amber,3);
 q.forEach(([a,b])=>{glow(a,b,24,'#ff6e22',.8);dot(a,b,6.4,orange);dot(a,b,3.5,white)})
}
const joints='Wrist,Thumb base,Thumb knuckle,Thumb joint,Thumb tip,Index base,Index middle joint,Index upper joint,Index tip,Middle base,Middle middle joint,Middle upper joint,Middle tip,Ring base,Ring middle joint,Ring upper joint,Ring tip,Little base,Little middle joint,Little upper joint,Little tip'.split(',');

/* one overlay per settled cue, faded by v */
function overlayFor(v){
 const s=slider();if(usable(s)&&!(s===sliders[19]||s===lookMix))layer(v,()=>drawSlider(s));
 if(step===1){
  layer(v*(1-front.k),()=>label('CLICK A PHOTOGRAPH TO BRING IT FORWARD',960,1022,amber,'center',16,1.6));
  const c=!drag&&mouse&&photoUnder(...mouse);if(c)layer(v,()=>{const q=c.xy;for(const [a,b] of [[0,1],[1,3],[3,2],[2,0]])line(q[a],q[b],orange,2.6);label('VIEW '+c.id,(q[2][0]+q[3][0])/2,Math.max(q[2][1],q[3][1])+22,orange,'center',16)});
  if(front.k>.01)layer(front.k,()=>{label('VIEW '+front.c.id,481,866,orange);label('0    /    BACK TO THE ORBIT',1439,866,amber,'right',16,1.6)})
 }
 if(step===4&&val(4)>2)layer(v,()=>label(number(scan.keys.filter(k=>k[2]>=val(4)-.001).length)+' KEYPOINTS LEFT',112,815,orange,'left',18));
 if(step===9){const cutoff=val(9),on=scan.pairs.filter(r=>cutoff>=.75||r[5]/r[6]<cutoff),good=on.filter(r=>r[7]).length;layer(v,()=>label(on.length+' MATCHES    /    '+Math.round(100*good/on.length)+'% FIT THE FINAL GEOMETRY',1830,846,orange,'right',18,1.2))}
 if(step===11)loupe(v);
 if(step===14)layer(v*(1-lab.panel),()=>button('E    /    WHAT IF WE KEEP EVERY MATCH?',99,985,()=>labKey('e')));
 if(step===15)depthDemo(v);
 if(step===16)noiseDemo(v);
 if(step===19||step===27){
  if(step===27&&rig.k>0)layer(rig.k*(1-look.k),()=>{for(const c of plates){const r=box(c,'#ff924786',1.25);if(r){glow(r[0][0],r[0][1],22);dot(r[0][0],r[0][1],3.2,white)}}});
  const c=!drag&&mouse&&nearestCamera(...mouse);
  if(c)layer(v,()=>{const [o,q]=box(c,orange,2.8),im=c.obj.material.uniforms.photo.value.image,x=clamp(o[0]+34,60,1640),y=clamp(o[1]-90,120,840);ctx.drawImage(im,x,y,216,162);ctx.strokeStyle=orange;ctx.lineWidth=2;ctx.strokeRect(x,y,216,162);label('VIEW '+c.id,x,y+184,orange,'left',17)});
  if(step===19)layer(v*(1-look.k),()=>label('CLICK A CAMERA TO LOOK THROUGH IT',96,985,amber,'left',16,1.6));
  else layer(v*(1-look.k),()=>{button(rig.goal?'E    /    PUT THE CAMERAS AWAY':'E    /    SHOW THE 36 CAMERAS',99,rig.goal?985:845,()=>labKey('e'));if(rig.goal)label('CLICK A CAMERA TO LOOK THROUGH IT',99,940,soft,'left',16,1.6)});
  if(look.k>0)layer(S(.75,1,look.k),()=>{
   const q=look.c.xy;ctx.save();ctx.globalAlpha*=.84;ctx.fillStyle=dark;ctx.beginPath();ctx.rect(0,100,W,H-100);ctx.moveTo(...q[0]);for(const j of [2,3,1])ctx.lineTo(q[j][0],q[j][1]);ctx.closePath();ctx.fill('evenodd');ctx.restore();
   label('VIEW '+look.c.id,471,898,orange);label(step===19?'LANDMARKS PROJECTED THROUGH THE ESTIMATED CAMERA':'THE SAME CAMERA, PHOTOGRAPH OR MODEL',1449,898,soft,'right',15,1);
   drawSlider(slider());button('<    PREVIOUS',300,500,()=>stepCamera(-1),'center');button('NEXT    >',1620,500,()=>stepCamera(1),'center');button('0    /    BACK',300,975,closeCamera,'center')
  })
 }
 if(step===21||step===22){const k=depthPick(sliders[step].def);layer(v,()=>{if(step===21){mark([103+k*5.3,672],9);label('DRAG TO SWEEP    /    PLANE '+(k+1),103,755,amber,'left',16,1.6)}else label('DRAG ALONG THE CURVE TO TEST A DEPTH',97,982,amber,'left',16,1.6)})}
 if(step===24&&mouse){const [x,y]=mouse,i=Math.floor((x-100)/38),j=Math.floor((y-531)/38);if(i>=0&&i<15&&j>=0&&j<9)layer(v,()=>{const cx=100+i*38,cy=531+j*38,d=clamp((687+Math.sin(cx*.013+performance.now()*.0005)*64-cy)/truncation(),-1,1);ctx.strokeStyle=white;ctx.lineWidth=2.5;ctx.strokeRect(cx-1,cy-1,34,34);ctx.fillStyle='#100f0ef2';ctx.fillRect(cx+44,cy-6,104,44);label((d>0?'+':'−')+Math.abs(d).toFixed(2),cx+96,cy+17,d>0?orange:'#a9cfee','center',21,.5)})}
 if(step===28)layer(v,()=>button(texGoal?'T    /    REMOVE THE PHOTO TEXTURE':'T    /    RESTORE THE PHOTO TEXTURE',960,1000,()=>labKey('t'),'center'));
 if(step===30)layer(v,()=>label('CLICK A MODEL OR PRESS 1–4 TO COMPARE',97,985,amber,'left',16,1.6));
 if(step===34&&mouse&&handPts.length){let b=-1,f=34;handPts.forEach((q,i)=>{const d=Math.hypot(q[0]-mouse[0],q[1]-mouse[1]);if(d<f){f=d;b=i}});if(b>=0)layer(v,()=>{mark(handPts[b],15);const x=handPts[b][0]+34,y=handPts[b][1]-4;ctx.font='21px Plex';ctx.fillStyle='#100f0ef2';ctx.fillRect(x-14,y-24,330,48);label(b+'   '+joints[b].toUpperCase(),x,y,amber,'left',17,1)});else layer(v,()=>label('POINT AT A LANDMARK TO NAME IT',98,905,amber,'left',16,1.6))}
 if(step===35)layer(v*(1-lab.panel),()=>button('E    /    SEE EVERY MISTAKE',990,985,()=>labKey('e')));
 if(step===36)layer(v*(1-lab.panel),()=>button('E    /    TURN A HAND IN 3D',98,925,()=>labKey('e')));
 if(step===38)layer(v,()=>button(live?'L    /    BACK TO THE RECORDINGS':liveBusy?liveNote:'L    /    USE YOUR OWN HAND',908,745,()=>labKey('l'),'center'));
 if(step===39){const h=val(39),n=Array.from({length:12},(_,j)=>.302+j*.402/11).filter(s=>s+1e-6>=.022+h).length;layer(v,()=>{label(n?n+' OF 12 FALSE TRIGGERS WOULD REMAIN':'NO FALSE TRIGGER WOULD REMAIN',900,770,n?orange:white,'left',18,1.4);label('EVERY ZOOM WOULD START '+(h-.28).toFixed(2)+' s LATER',900,806,soft,'left',16,1.2)});
  if(h>.28)layer(v,()=>{for(let j=0;j<12;j++){const s=.302+j*.402/11;if(s+1e-6<.022+h)line([238+s*1030,603],[238+s*1030,651],'#4a342a',18)}const x=238+(.022+h)*1030;line([x,528],[x,664],white,2,[6,6])})}
}
const baseRender=render;
render=function(t){
 if(quiet())return baseRender(t);
 const now=performance.now(),dt=clamp((now-lab.last)/1000,0,.1);lab.last=now;
 const awake=started&&!animation&&p===step&&menu.inert&&(!dock.classList.contains('quiet')||lab.grab||look.goal||lab.panelGoal||live);
 lab.show=animation?0:glide(lab.show,awake?1:0,awake?7:4,dt);
 look.k=glide(look.k,look.goal,3.4,dt);rig.k=glide(rig.k,rig.goal,3.2,dt);front.k=glide(front.k,front.goal,6,dt);lab.panel=glide(lab.panel,lab.panelGoal,9,dt);texMix=glide(texMix,texGoal,8,dt);noRansac=glide(noRansac,lab.ransacOff?0:1,3,dt);
 cloud.renderOrder=look.k>0?60:2;moveLive(dt);
 baseRender(t);lab.hits=[];
 if(animation)return;
 if(lab.show>.001||look.k>0||rig.k>0||front.k>0)overlayFor(lab.show);
 if(lab.panel>0&&hasPanel(step)){lab.hits=[];layer(lab.panel,()=>{veil(1);({14:ransacPanel,35:matrixPanel,36:palmPanel})[step]();button('0    /    BACK',1826,1000-(step===14?60:0),()=>labKey('0'),'right')})}
};
