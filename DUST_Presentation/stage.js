'use strict';
const $=s=>document.querySelector(s), T=THREE, V=(...v)=>new T.Vector3(...v),
 clamp=(x,l=0,h=1)=>Math.min(h,Math.max(l,x)), mix=(a,b,t)=>a+t*(b-a),
 ease=t=>(t=clamp(t),t*t*(3-2*t)), S=(a,b,x)=>ease((x-a)/(b-a)),
 lerp=(a,b,t)=>a.map((v,i)=>mix(v,b[i],t)), PI=Math.PI,
 unpack=s=>Uint8Array.from(atob(s),ch=>ch.charCodeAt(0)),
 spin={x:0,y:0,z:1}, W=1920,H=1080;
let p=0,time=0,started=false,step=0;
const gl=new T.WebGLRenderer({canvas:$('#world'),alpha:false,antialias:true,powerPreference:'high-performance'}),
 ctx=$('#ink').getContext('2d'), world=new T.Scene(), lens=new T.PerspectiveCamera(34,16/9,.05,80);
gl.setClearColor(0x080809);
function resize(){
 const w=clamp(Math.round($('main').clientWidth*devicePixelRatio),1280,2560),h=Math.round(w*9/16);
 gl.setSize(w,h,false);ctx.canvas.width=w;ctx.canvas.height=h;ctx.setTransform(w/W,0,0,h/H,0,0);
}
resize();addEventListener('resize',resize);
const waitList=[document.fonts.load('500 40px Manrope'),document.fonts.load('16px Plex')];
function tex(s,type='jpeg'){
 let image=new Image();image.src='data:image/'+type+';base64,'+s;
 const t=new T.Texture(image);waitList.push(image.decode().then(()=>t.needsUpdate=true));return t;
}
const fx={clock:{value:0},level:{value:0},px:{value:1},focus:{value:new T.Vector2()},intensity:{value:0}};
function shader(vertexShader,fragmentShader,extra={},opt={}){
 return new T.ShaderMaterial({uniforms:{...fx,...extra},vertexShader,fragmentShader,...opt})
}
function mesh(geom,mat,order=0,points=false){
 const m=points?new T.Points(geom,mat):new T.Mesh(geom,mat);
 m.renderOrder=order;m.frustumCulled=false;world.add(m);return m
}
const backdrop=mesh(new T.PlaneGeometry(2,2),shader(
 'varying vec2 v; void main(){v=uv;gl_Position=vec4(position.xy,0.,1.);}',`
 varying vec2 v;uniform vec2 focus;uniform float clock,intensity;
 float hash(vec2 p){return fract(52.982*fract(dot(p,vec2(.06711,.005837))));}
 float noise(vec2 x){
  vec2 f=fract(x),i=floor(x);f=f*f*(3.-2.*f);
  return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
 }
 void main(){
  vec2 q=v*vec2(1.7778,1.),t=q-vec2(.015*clock,0.);
  float haze=.44*noise(t*4.)+.31*noise(t*12.)+.15*noise(t*29.)+.1*noise(t*63.);
  float r=length(q-focus);
  vec3 col=vec3(.024,.025,.029)+vec3(.033,.035,.039)*haze*(1.-smoothstep(.1,1.1,length(q-vec2(.9,.5))));
  col+=intensity*(.18+haze*haze)*(vec3(.28,.143,.075)*exp(-r*r*6.)+vec3(.32,.085,.014)*exp(-16.*length(q-focus-vec2(.23,.13))));
  gl_FragColor=vec4(col+(hash(gl_FragCoord.xy)-.5)*.016,1.);
 }`,{},{depthTest:false,depthWrite:false}),-100);
let seed=4927;
const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
const attribute=(g,k,a,d=3)=>g.setAttribute(k,new T.BufferAttribute(a,d));
const dustGeo=new T.BufferGeometry();
attribute(dustGeo,'position',Float32Array.from({length:5300*3},random));
const dust=mesh(dustGeo,shader(`
uniform float clock,px,intensity;varying vec4 shade;
void main(){
 vec3 r=position;
 vec2 xy=fract(r.xy+vec2(.013*clock*(.2+r.z),.017*sin(8.*r.x+clock*.34)+.004*clock));
 gl_Position=vec4(2.*xy-1.,.98,1.);
 float size=pow(r.z,36.);
 gl_PointSize=px*(1.15+r.z*1.6+size*10.);
 shade=vec4(mix(vec3(1.,.4,.12),vec3(1.,.9,.75),r.y),(.06+.35*intensity)*(.45+.4*sin(177.*r.x+clock))*(1.-size*.88));
}`,`varying vec4 shade;void main(){float f=1.-smoothstep(.0,.5,length(gl_PointCoord-.5));gl_FragColor=vec4(shade.rgb,shade.a*f);}`,{},{depthWrite:false,transparent:true,blending:T.AdditiveBlending}),-10,true);
const grain=new T.BufferGeometry();
function readModel(key,name){
 const buf=new DataView(unpack(scan[key]).buffer),n=buf.byteLength/10;
 const pos=new Float32Array(n*3),norm=new Float32Array(n*4);
 for(let i=0;i<n;i++){
  for(let j=0;j<3;j++){pos[3*i+j]=buf.getInt16(i*10+j*2,true)/15000;norm[4*i+j]=buf.getInt8(i*10+6+j)/126}
  norm[4*i+3]=buf.getUint8(i*10+9)/255;
 }
 attribute(grain,name,pos);attribute(grain,key+'N',norm,4);
}
readModel('skull','position');readModel('house','home');
attribute(grain,'rand',Float32Array.from({length:235000*3},random));
const figure=mesh(grain,shader(`
attribute vec4 skullN,houseN;attribute vec3 rand,home;
uniform float level,clock,px,morph,vanish,intro;
varying vec3 tint;
void main(){
 float k=smoothstep(rand.x*.42,rand.x*.42+.58,morph);
 vec4 n=mix(skullN,houseN,k);
 vec3 pt=mix(position,home,k);
 float fall=1.-smoothstep(.0,.7,intro-.26*rand.x+.06*position.y);
 float twist=sin(3.14159*k);
 float flight=fall+twist+vanish;
 vec3 turbulence=vec3(sin(rand.x*17.+pt.y*4.+clock*.5),cos(13.*rand.y+pt.z*2.),sin(14.*rand.z+pt.x*3.));
 pt+=flight*(turbulence*vec3(1.6,1.,1.5)+vec3(2.3*fall,0.,.2));
 vec3 N=normalize(normalMatrix*n.xyz);
 float occlusion=.20+.80*n.w;
 float key=max(0.,dot(N,normalize(vec3(-.7,.75,.48))));
 float fill=max(0.,dot(N,normalize(vec3(.8,.48,-.18))));
 float rim=pow(1.-abs(N.z),3.);
 float ash=(1.-morph)*smoothstep(.03,.75,position.x+.09*sin(8.*position.y+clock*.6))*pow(rand.y,3.);
 pt.x+=ash*(2.+rand.z*2.);pt.yz+=ash*turbulence.yz*.65;
 pt.y+=sin(clock*.52+rand.x*12.)*.002;
 vec4 mv=modelViewMatrix*vec4(pt,1.);
 gl_Position=projectionMatrix*mv;
 float hot=min(1.,(ash*5.+flight*.78));
 float diffuse=(.07+key*.98+rim*.35)*occlusion;
 vec3 pearl=vec3(1.,.94,.83)*diffuse + vec3(1.,.43,.16)*(fill*.8+rim*.19)*occlusion;
 tint=mix(pearl,vec3(1.,.35,.065)*(.65+rand.x*.6),hot);
 tint*=.5+rand.z*.94+pow(rand.y,15.)*.48;
 tint*=smoothstep(.01,.38,intro)*(1.-vanish)*mix(1.,.49,clamp(flight,0.,1.));
 tint+=k*(1.-vanish)*vec3(1.,.81,.65)*(.115+.59*max(0.,N.z))*(.24+.76*n.w)*(.7+rand.y*.68);
 gl_PointSize=px*clamp((.85+rand.x*2.35+pow(rand.z,20.)*2.1)*4.0/(-mv.z),1.,6.);
}`,`varying vec3 tint;void main(){
 float d=length(gl_PointCoord-.5);if(d>.49)discard;
 gl_FragColor=vec4(tint*(1.-.35*smoothstep(.25,.5,d)),1.);
}`,{morph:{value:0},vanish:{value:0},intro:{value:1}}),1,true);
// One draw call for the exported sparse landmarks, with a moving reconstruction front.
const raw=new Float32Array(unpack(scan.cloud).buffer),cloudGeo=new T.BufferGeometry();
const xyz=[],rgb=[];
for(let i=0;i<raw.length;i+=6){xyz.push(...raw.subarray(i,i+3));rgb.push(...raw.subarray(i+3,i+6))}
attribute(cloudGeo,'position',new Float32Array(xyz));attribute(cloudGeo,'albedo',new Float32Array(rgb));
attribute(cloudGeo,'rand',Float32Array.from({length:xyz.length},random));
const cloud=mesh(cloudGeo,shader(`
attribute vec3 albedo,rand;uniform float clock,px,grow,ghost;
varying vec4 tint;
void main(){
 float t=clamp((grow-(position.y+1.4)*.19-rand.y*.26)/.21,0.,1.);
 float pulse=sin(t*3.14159);
 vec3 point=position+vec3(0.,-.25*pow(1.-t,3.),0.);
 vec4 mv=modelViewMatrix*vec4(point,1.);
 gl_Position=projectionMatrix*mv;
 gl_PointSize=px*clamp((4.1+4.6*rand.z+5.*pulse)*5.6/-mv.z,1.6,15.);
 vec3 warm=mix(vec3(1.,.36,.086),vec3(1.,.94,.82),smoothstep(.12,.67,albedo.g+.22*rand.x));
 tint=vec4(mix(warm,vec3(1.,.54,.2),pulse),max(ghost,t)*(.67+.32*rand.x+sin(clock+rand.z*290.)*.08));
}`,`varying vec4 tint;void main(){float r=length(gl_PointCoord-.5);
 gl_FragColor=vec4(tint.rgb,tint.a*(1.-smoothstep(.12,.5,r)));}`,{grow:{value:0},ghost:{value:0}},{depthWrite:false,transparent:true,blending:T.AdditiveBlending}),2,true);
const basis=new T.Object3D(),focal=540/Math.tan(17*PI/180);
let shift=[960,540];
function camera(x,y,d,rx,ry,pivot=[0,0,0],rz=0){
 shift=[x,y];lens.projectionMatrix.elements[8]=1-x/960;lens.projectionMatrix.elements[9]=y/540-1;
 basis.rotation.set(rx,ry,rz,'XYZ');basis.position.copy(V(...pivot).applyQuaternion(basis.quaternion).negate());basis.position.z-=d;
 for(const m of [cloud,figure]){m.position.copy(basis.position);m.quaternion.copy(basis.quaternion)}
}
function project(vec){
 const v=V(...vec).applyQuaternion(basis.quaternion).add(basis.position),k=focal/Math.max(.15,-v.z);
 return [shift[0]+k*v.x,shift[1]-k*v.y,-v.z];
}
// Project the image plane through the same camera as the rays. Interpolate
// homogeneous screen coordinates when a photograph leaves the 3D rig.
const plates=scan.cameras.map((c,i)=>{
 const g=new T.PlaneGeometry(2,2),pix=tex(c.image),mask=c.mask?tex(c.mask,'png'):pix;
 const mat=shader(`varying vec2 st;void main(){ st=uv;
  gl_Position=vec4((position.x/960.-1.)*position.z,(1.-position.y/540.)*position.z,0.,position.z);
 }`,`varying vec2 st;uniform sampler2D photo,cut;
 uniform float opacity,mono,masking,dim,frame,fadeEdge;
 void main(){
 vec3 col=texture2D(photo,st).rgb;float y=dot(col,vec3(.299,.587,.114));
 float gray=1.-smoothstep(mono-.018,mono+.018,st.x);
 col=mix(col,y*vec3(1.015,1.,.98),gray);
 float gate=1.-smoothstep(masking-.02,masking+.02,st.x);
 float a=mix(1.,texture2D(cut,st).r,gate);
 vec2 e=min(st,1.-st)*vec2(1.333,1.);
 float edge=min(e.x,e.y);col*=dim;
 col=mix(col,vec3(1.,.65,.37),frame*(1.-smoothstep(.002,.009,edge)));
 float wipe=max(1.-smoothstep(.0,.003,abs(st.x-mono)),1.-smoothstep(.0,.003,abs(st.x-masking)));
 col+=vec3(1.,.5,.21)*wipe;
 gl_FragColor=vec4(col,opacity*mix(a,1.,wipe)*mix(1.,smoothstep(.0,.14,edge),fadeEdge));
 }`,{photo:{value:pix},cut:{value:mask},opacity:{value:1},mono:{value:0},masking:{value:0},dim:{value:1},frame:{value:0},fadeEdge:{value:0}},{depthTest:false,depthWrite:false,transparent:true,side:T.DoubleSide,forceSinglePass:true});
 const obj=mesh(g,mat,4);obj.visible=false;
 c.r.push(lerp(c.r[1],c.r[2],.5).map((v,j)=>2*v-c.r[0][j]));
 c.obj=obj;return c
});
const A=plates[22],B=plates[23];
function plane(c,d){return c.r.map(r=>project(r.map((v,i)=>v*d+c.p[i])))}
function flat(x,y,w){return [[-1,-1],[1,-1],[-1,1],[1,1]].map(([u,v])=>[x+u*w/2,y+v*w*.375,1])}
function blend(a,b,t){return a.map((v,i)=>lerp(v,b[i],t))}
function plate(c,corners,opacity,mono=-.05,masking=-.05,dim=1,frame=0,fadeEdge=0){
 const obj=c.obj;obj.visible=opacity>.001;c.xy=corners;if(!obj.visible)return;
 const z=obj.geometry.attributes.position;
 corners.forEach(([x,y,d],i)=>z.setXYZ(i,x,y,d));z.needsUpdate=true;
 const u=obj.material.uniforms;for(const [k,v] of Object.entries({opacity,mono,masking,dim,frame,fadeEdge}))u[k].value=v;
 obj.renderOrder=(c===A?40:c===B?36:25)-corners[0][2]*.5;
}
function at(c,x,y){
 const q=c.xy,w=x/1200,h=y/900;
 const r=q.map(([x,y,z])=>[x*z,y*z,z]);
 const [u,v,d]=lerp(lerp(r[0],r[1],w),lerp(r[2],r[3],w),h);return [u/d,v/d]
}
