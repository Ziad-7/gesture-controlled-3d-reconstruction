'use strict';
const duration=[5.2,3.9,2.7,2.5,2.45,2.3,1.95,2.35,1.55,2.1,2.2,1.85,3.2,3.65,4.8,2,1.95,2.9,2.8,3.3,4.35,3.8,4,3.7,3.1,3,3,3.45,3.2,3,3.3,3,2.9,2.8,3.3,2.6,2.5,2.8,2.3,2.5,2.5,4.7,5.2];
const sounds='dust team shutter inspect select turn inspect shutter select navigate off inspect turn inspect finish navigate finish inspect shutter inspect finish turn inspect finish turn inspect turn team finish inspect on off navigate turn team inspect select inspect finish turn navigate team dust'.split(' ');
let muted=false,active=new Set(),animation=null,ready=false,drag=null,dockTimer,msgTimer,cues=[],overlay=null;
const dock=$('#dock'),menu=$('#menu'),start=$('#start');
const clips={};for(const s of new Set([...sounds,'back','on'])){const a=new Audio('assets/sounds/'+s+'.wav');a.preload='auto';clips[s]=a}
function play(name,volume=.47,rate=1){
 if(muted)return;
 const a=clips[name].cloneNode();a.volume=Math.min(1,volume*1.35);a.playbackRate=rate;a.preservesPitch=false;
 a.onended=()=>active.delete(a);active.add(a);a.play().catch(()=>active.delete(a))
}
function stopAudio(){for(const a of active)a.pause();active.clear()}
function message(s){
 $('#msg').textContent=s;$('#msg').style.opacity=1;clearTimeout(msgTimer);msgTimer=setTimeout(()=>$('#msg').style.opacity=0,1300)
}
function wake(){
 dock.classList.remove('quiet');document.body.style.cursor='';
 clearTimeout(dockTimer);if(started)dockTimer=setTimeout(()=>{dock.classList.add('quiet');document.body.style.cursor=menu.inert?'none':''},2150)
}
function mute(){
 muted=!muted;$('#slash').style.display=muted?'':'none';stopAudio();if(!muted)play('on');
 start.lastChild.textContent=muted?'Begin muted':'Begin with sound';
 message(muted?'SOUND OFF':'SOUND ON');
}
function snapshot(){
 if(overlay)overlay.remove();
 gl.render(world,lens);
 const c=document.createElement('canvas');c.width=ctx.canvas.width;c.height=ctx.canvas.height;
 const buffer=c.getContext('2d');buffer.drawImage(gl.domElement,0,0);buffer.drawImage(ctx.canvas,0,0);
 c.style.pointerEvents='none';$('#ink').after(c);overlay=c;
 c.animate([{opacity:1},{opacity:0}],{duration:650,easing:'ease-in-out',fill:'forwards'}).onfinish=()=>c.remove()
}
// Skipped cues collapse into one move from the cue before them to the cue after them.
const bridges=shownCues.slice(1).map((b,i)=>[shownCues[i],b]).filter(([a,b])=>b-a>1);
function go(n,replay=false){
 if(!ready)return;
 if(step!==13||replay)manualFit=fromFit=0;
 if(selected>=0||heatMix||portrait!==-1||step===38&&startedAt>=0||labDirty())snapshot();
 resetAction();resetLab();
 if(!started){
   started=true;start.style.opacity=0;start.inert=true;wake();
   if(n<=0)n=0;
 }else if(n<0||n>lastCue){message(n<0?'OPENING   /   R TO REPLAY':'DUST   /   C FOR CHAPTERS');return}
 if(n<11||n===11&&replay)pick=good;
 if(!replay&&n===12&&hover)pick=hover;
 hover=null;
 const bridge=!replay&&bridges.find(([a,b])=>n===b&&(p===a||p>b-1&&p<b)||n===a&&p>b-1&&p<=b);
 if(bridge&&p===bridge[0])p=bridge[1]-1+1e-6;
 const jump=!bridge&&(Math.abs(n-p)>1.02||replay||n===0&&p===0);
 if(jump){snapshot();p=n-1}
 if(n===12)introBeat=step>12&&!replay?3:0;
 else if(n>12)introBeat=3;
 const backwards=n<p,to=bridge&&n===bridge[0]?bridge[1]-1+1e-6:n;step=n;
 if(n===p){animation=null;cues=[];stopAudio();reset();return}
 let seconds=duration[backwards?(bridge?bridge[1]:n+1):n]||2;
 if(backwards)seconds*=.78;
 animation={from:p,to,at:performance.now(),duration:Math.max(.48,seconds*Math.min(1,Math.abs(to-p)))*1000};
 stopAudio();play(backwards?'back':sounds[n],n===0?.72:.51,n===12?.7:1);
 cues=backwards?[]:({
  1:[[.48,'shutter',.2],[.63,'shutter',.22],[.75,'shutter',.23]],
  3:[[.52,'select',.27]],4:[[.53,'inspect',.24]],5:[[.67,'select',.28]],
  10:[[.68,'select',.26]],12:[[.72,'shutter',.33]],16:[[.68,'select',.45]],
  17:[[.43,'select',.28],[.56,'select',.22],[.68,'select',.18]],
  20:[[.49,'team',.37]],14:[[.21,'select',.3],[.5,'select',.3],[.75,'finish',.4]],23:[[.52,'inspect',.35]],41:[[.62,'inspect',.24]]
 }[n]||[]);
}
const beside=d=>{let n=step+d;while(skipped.has(n))n+=d;return n};
// Keep the public index at 13 while the presenter inspects the pinhole.
function advanceRig(direction){
 if(step!==12||!started)return false;
 const current=animation?.beatTo??Math.round(introBeat);
 const dest=current+direction;
 if(dest<0||dest>3||(!direction&&!dest))return false;
 if(labDirty()||!direction)snapshot();
 resetLab();reset();drag=null;stopAudio();cues=[];
 if(!direction)introBeat=dest-1;
 const acrossLens=Math.max(current,dest)===1;
 const seconds=duration[12]*(acrossLens?1.60:.78);
 animation={from:p,to:12,beatFrom:introBeat,beatTo:dest,at:performance.now(),
  duration:seconds*1000*(direction<0?.78:1)};
 play(direction<0?'back':dest===1?'inspect':dest===2?'turn':'shutter',.39);
 if(dest===1&&direction>=0)cues=[[.72,'select',.32]];
 return true
}
function next(){if(!advanceRig(1))go(started?beside(1):0)}
function back(){if(started&&!advanceRig(-1))go(beside(-1))}
function replay(){if(!advanceRig(0))go(step,true)}
function full(){(document.fullscreenElement?document.exitFullscreen():$('main').requestFullscreen()).catch(()=>message('USE F11 FOR FULLSCREEN'))}
function toggle(show=menu.inert){
 menu.inert=!show;menu.classList.toggle('open',show);
 document.querySelectorAll('nav button').forEach((b,i)=>b.classList.toggle('active',i===chapterFor(step)));
 if(show){wake();$('#close').focus()}else document.activeElement.blur();
}
chapters.forEach((s,i)=>{
 const b=document.createElement('button');b.innerHTML='<b>'+String(i+1).padStart(2,'0')+'</b>'+s+'<em>'+String(cueNumber(stops[i])).padStart(2,'0')+'</em>';
 b.onclick=()=>{toggle(false);go(stops[i],true)};$('nav').append(b)
});
function reset(){spin.x=spin.y=0;spin.z=1}
for(const [k,fn] of Object.entries({index:()=>toggle(),close:()=>toggle(false),full,next,prev:back,replay,audio:mute,start:next})){
 $('#'+k).onclick=e=>{e.currentTarget.blur();fn()}
}
addEventListener('keydown',e=>{
 if(e.ctrlKey||e.metaKey||e.altKey||e.repeat)return;
 const k=e.key.toLowerCase();
 if(k==='escape'&&!menu.inert){toggle(false);return}
 if(k==='c'||k==='?'||k==='tab'&&menu.inert){e.preventDefault();toggle();return}
 if(!menu.inert&&/^[1-9]$/.test(k)){$('nav').children[+k-1].click();return}
 if(!menu.inert)return;
 if(extraKey(k)){e.preventDefault();return}
 const fn={' ':next,arrowright:next,pagedown:next,enter:next,arrowleft:back,pageup:back,f:full,m:mute,r:replay,home:()=>go(0,true),end:()=>go(lastCue,true),'0':()=>{reset();pick=good;hover=null}}[k];
 if(fn){e.preventDefault();fn()}
});
const interactive=()=>!animation&&!(step===12&&introBeat===1)&&(step<=1||step>=12&&step<=33&&(step!==28||selected>=0)||step===38||step===41)&&menu.inert;
function choose(e){
 if(animation||step!==11||!menu.inert)return null;
 const r=gl.domElement.getBoundingClientRect();
 const x=W*(e.clientX-r.left)/r.width,y=H*(e.clientY-r.top)/r.height;
 return x>82&&x<882&&y>214&&y<814?nearest(x,y):null;
}
gl.domElement.onpointerdown=e=>{
 if(extraClick(e))return;
 const row=choose(e);
 if(row){pick=row;hover=null;play('select',.32);return}
 if(!interactive())return;gl.domElement.setPointerCapture(e.pointerId);
 drag={x:e.clientX,y:e.clientY,a:spin.x,b:spin.y}
};
addEventListener('pointermove',e=>{
 wake();hover=choose(e);gl.domElement.style.cursor=hover?'crosshair':'';if(!drag||!interactive())return;

 const s=step>=12&&step<20?.002:.005;
 spin.y=drag.b+(e.clientX-drag.x)*s;
 spin.x=clamp(drag.a+(e.clientY-drag.y)*s,-1.35,1.35);
 if(step>=12&&step<20){spin.x=clamp(spin.x,-.5,.48);spin.y=clamp(spin.y,-.7,.7)}
});
addEventListener('pointerup',e=>{if(drag&&step===41&&portrait!==-1&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<5)focusMember(portrait);drag=null});addEventListener('pointercancel',()=>drag=null);
gl.domElement.ondblclick=reset;
gl.domElement.onwheel=e=>{if(interactive())spin.z=clamp(spin.z*Math.exp(-e.deltaY*.001),.72,step===1?1.11:step>11&&step<20?1.28:1.95)};
let last=performance.now(),elapsed=0;
function tick(now){
 const delta=Math.min(.1,(now-last)/1000);last=now;elapsed+=delta;
 if(animation){
   const u=clamp((now-animation.at)/animation.duration);
   p=mix(animation.from,animation.to,ease(u));
   if(animation.beatTo!==undefined)introBeat=mix(animation.beatFrom,animation.beatTo,ease(u));
   const restore=Math.exp(-delta*7);spin.x*=restore;spin.y*=restore;spin.z=mix(1,spin.z,restore);
   while(cues.length&&u>=cues[0][0]){const [,id,gain]=cues.shift();play(id,gain)}
   if(u===1){p=step;if(animation.beatTo!==undefined)introBeat=animation.beatTo;animation=null;reset();if(step!==13)manualFit=fromFit=0}
 }
 heatMix=mix(heatMix,heatGoal,1-Math.exp(-delta*8));updateFilms();render(elapsed);requestAnimationFrame(tick);
}
Promise.all(waitList).then(()=>{
 render(0);ready=true;$('#load').remove();requestAnimationFrame(tick)
}).catch(err=>{$('#load').textContent='Could not load a local asset';console.error(err)})
