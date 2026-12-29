const {chromium}=require("playwright-core"),{spawn,execFileSync}=require('child_process'),path=require('path'),fs=require('fs'),{pathToFileURL}=require('url');
process.chdir(path.resolve(__dirname,'../work'));
(async()=>{
const browser=await chromium.launch({channel:'chrome',headless:true});
try{
 const page=await browser.newPage({viewport:{width:1920,height:1080}});
 page.on('pageerror',console.error);await page.goto(pathToFileURL(path.resolve('../index.html')).href);await page.waitForFunction('ready');
 await page.evaluate(()=>{window.requestAnimationFrame=()=>0;const c=document.createElement('canvas');c.width=1920;c.height=1080;window.c=c;window.buf=c.getContext('2d');started=true;window.exportFrame=true});
 const fps=24;
 const tail=process.argv.includes('--team');
 const out=tail?'team-silent.mp4':'silent.mp4';
 const ff=spawn('ffmpeg',['-loglevel','error','-y','-f','image2pipe','-r',String(fps),'-vcodec','mjpeg','-i','-','-c:v','libx264','-preset','veryfast','-crf','19','-maxrate','9100k','-bufsize','14500k','-pix_fmt','yuv420p',out],{windowsHide:true,stdio:['pipe','inherit','inherit']});
 const end=new Promise(resolve=>ff.on('exit',resolve));
 const times=await page.evaluate('duration.map((d,i)=>i===0||i===42?4.3:i===14?3.35:d*.57)');
 const hold=times.map((_,i)=>i===41?18.3:i===0?1.48:i===42?2.28:i===28?2.75:i===38?8.45:.8);
 const names=await page.evaluate('sounds');
 // Include the three presenter advances inside camera geometry.
 const lensStops=[times[12],3.8,1.7,1.9];
 times[12]=lensStops.reduce((a,b)=>a+b);
 let frame=0,events=[];
 const skipped=await page.evaluate('[...skipped]');
 for(let i=tail?41:0;i<43;i++){
  if(skipped.includes(i))continue;
  if(i===41)for(let j=0;j<5;j++)events.push([frame/fps+times[i]+1.35+3.22*j,'inspect',.33]);
  events.push([frame/fps,names[i],i===0?.96:.71]);
  if(i===1)for(let delay of [1.13,1.53,1.94])events.push([frame/fps+delay,'shutter',.33]);
  if(i===12)for(const [j,sfx] of ['inspect','turn','shutter'].entries())
    events.push([frame/fps+lensStops.slice(0,j+1).reduce((a,b)=>a+b),sfx,.4]);
  if(i===14)for(const offset of [.98,1.65,2.31])events.push([frame/fps+offset,'select',.39]);
  if(i===20)events.push([frame/fps+.32,'team',.59]);
  if(i===38)for(let j=0;j<4;j++)events.push([frame/fps+times[i]+1.22+j*1.66,'select',.34]);
  let count=Math.round((times[i]+hold[i])*fps);
  console.log(i,frame);
  for(let k=0;k<count;k++){
   let jpg=await page.evaluate(async ([i,u,t,settled,stops])=>{
    step=i;p=i-1+Math.max(1e-6,ease(u));
    if(i===12){
     let remain=stops.reduce((a,b)=>a+b)+settled,j=0;
     while(j<3&&remain>=stops[j])remain-=stops[j++];
     const part=ease(remain/stops[j]);
     p=j?12:11+Math.max(1e-6,part);introBeat=j?j-1+part:0
    }
    if(i===41&&settled>=1.35){
      let offset=settled-1.35,member=Math.floor(offset/3.22);
      if(member<5){
        time=t;muted=true;
        let wanted=offset%3.22<2.28?member:-1;
        if(portrait!==wanted)focusMember(member)
      }
    }
    if(i===38&&settled>=1.22){
     const next=[0,1,3,4][Math.min(3,Math.floor((settled-1.22)/1.66))];
     if(action!==next){muted=true;time=t;runHand(next)}
    }
    if(p>33&&p<39){
     const items=p<36.5?[0]:t-startedAt<.5&&startedAt>0?[previous,action]:[action];
     await Promise.all(items.map(j=>new Promise(resolve=>{
       const v=films[j];v.onseeked=resolve;v.currentTime=t%v.duration
     })))
    }
    render(t);buf.drawImage(gl.domElement,0,0);buf.drawImage(ctx.canvas,0,0);return c.toDataURL('image/jpeg',.94).split(',')[1]
   },[i,k/(fps*times[i]),frame/fps,k/fps-times[i],lensStops]);
   if(!ff.stdin.write(Buffer.from(jpg,'base64')))await new Promise(ok=>ff.stdin.once('drain',ok));
   frame++;
  }
 }
 ff.stdin.end();if(await end)throw Error('ffmpeg');
 const args=['-loglevel','error','-y','-i',out],fx=[];
 events.forEach(([time,name,vol],i)=>{args.push('-i','../assets/sounds/'+name+'.wav');fx.push('['+(i+1)+':a]volume='+vol+',adelay='+Math.round(time*1000)+':all=1[s'+i+']')});
 fx.push(events.map((_,i)=>'[s'+i+']').join('')+'amix=inputs='+events.length+':normalize=0,volume=1.8,apad,afade=t=out:st='+(frame/fps-1)+':d=.9[a]');
 execFileSync('ffmpeg',args.concat(['-filter_complex',fx.join(';').replace('d=.9','d=0.9'),'-map','0:v','-map','[a]','-shortest','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',tail?'team.mp4':'full.mp4']),{windowsHide:true});
 console.log('done',frame)
}finally{await browser.close()}
})()
