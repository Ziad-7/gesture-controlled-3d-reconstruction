'use strict';
// Slide 37. Load geometry only on explicit selection. The original Pro opening stays intact.
const editions=[
 ['pro','Marble portraits'],['video','Video reconstructions'],['lite','Meshy Lite']
];
const choices=Array(5).fill(0), figures=new Map(),requests=new Set();
let editionOpen=false,editionTarget=-1;
function editionKey(k,n){return editions[k][0]+'-'+n}
function registerFigure([name,n,vertices,colors,indices]){
 const geo=new T.BufferGeometry();
 attribute(geo,'position',Float32Array.from(binary(vertices,Int16Array),v=>v/30000));
 attribute(geo,'color',Float32Array.from(binary(colors,Uint8Array),v=>v/255));
 geo.setIndex(new T.BufferAttribute(binary(indices,name==='lite'?Uint32Array:Uint16Array),1));geo.computeVertexNormals();
 const mat=new T.ShaderMaterial({
  transparent:true,side:T.DoubleSide,forceSinglePass:true,vertexColors:true,
  uniforms:{amount:{value:1},stone:{value:0}},
  vertexShader:`varying vec3 rgb,N;void main(){
    rgb=color;N=normalMatrix*normal;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
  }`,
  fragmentShader:`varying vec3 rgb,N;uniform float amount,stone;void main(){
    vec3 n=normalize(N);if(n.z<0.)n=-n;
    float k=max(0.,dot(n,normalize(vec3(-.55,.65,.56))));
    float rim=pow(1.-abs(n.z),3.);
    vec3 col=mix(rgb*(.83+.33*k),vec3(1.,.91,.82)*(.26+.69*k),stone);
    gl_FragColor=vec4(col+vec3(.31,.18,.1)*rim,amount);
  }`
 });
 const m=new T.Mesh(geo,mat);m.visible=false;m.renderOrder=51;world.add(m);
 figures.set(name+'-'+n,m)
}
function pickEdition(k){
 const ids=editionTarget<0?[0,1,2,3,4]:[editionTarget];
 snapshot();reset();editionOpen=false;play('select',.34);
 for(const i of ids){
  choices[i]=k;
  const id=editionKey(k,i);
  if(!k||requests.has(id))continue;
  requests.add(id);
  const script=document.createElement('script');
  script.src='assets/figures/'+id+'.js';
  script.onerror=()=>{requests.delete(id);if(choices[i]===k)choices[i]=0;message('FIGURE UNAVAILABLE')};
  document.head.append(script)
 }
}
function toggleEditions(){
 editionOpen=!editionOpen;editionTarget=portrait;drag=null;play('turn',.35)
}
function figureInput(x,y){
 if(!editionOpen){
  if(y>901&&y<975&&Math.abs(x-(portrait<0?960:320))<245){toggleEditions();return true}
  return false
 }
 if(y>=350&&y<710&&x>=500&&x<1420)pickEdition(Math.floor((y-350)/120));
 else toggleEditions();
 return true
}
function editionMenu(){
 const i=portrait,chosen=i<0?(choices.every(k=>k===choices[0])?choices[0]:-1):choices[i];
 const caption=chosen<0?'Mixed lineup':editions[chosen][1];
 label('B    /    '+caption.toUpperCase()+'    ›',i<0?960:320,940,amber,'center',18,1.5);
 if(!editionOpen)return;
 ctx.fillStyle='#0a0908f7';ctx.fillRect(0,0,W,H);
 label('DUST    /    TEAM',510,190,orange);
 txt(i<0?'Choose the lineup':creditsData[i][0],506,265,56,white,550,'left',-2);
 editions.forEach(([key,name],j)=>{
   const x=510,y=410+j*120;
   line([x,y-60],[1410,y-60],'#ffffff33',1);
   label('0'+(j+1),x,y,amber,'left',17);
   txt(name,x+68,y,36,j===chosen?orange:white,520,'left',-.5);
   label(['MESHY PRO    /    STILL','FULL BODY    /    3D','COLOR    /    3D'][j],1350,y,soft,'right',15,1);
   if(j===chosen)dot(1390,y,6,orange)
 });
 line([510,710],[1410,710],'#ffffff33',1);
 label(i<0?'APPLY TO ALL FIVE':'APPLY TO THIS MEMBER ONLY',510,790,soft,'left',17);
 label('B    CLOSE',1410,790,amber,'right',17)
}
function drawEdition(i,x,w,opacity,t){
 const k=choices[i],m=figures.get(editionKey(k,i));
 if(!k||!m||opacity<.001)return false;
 const d=12,h=mix(k===1?442:332,745*clamp(spin.z,.78,1.32),w);
 m.visible=true;m.position.set((x-960)*d/focal,mix(21,0,w)*d/focal,-d);
 m.scale.setScalar(h*d/focal);
 m.rotation.set(w*spin.x*.33,Math.atan((960-x)/focal)+.12*Math.sin(t*.55+i)+w*spin.y,0);
 m.material.uniforms.amount.value=opacity;m.material.uniforms.stone.value=0;
 return true
}
