const {chromium}=require('playwright-core'),path=require('path'),url=require('url'),assert=require('node:assert');
(async()=>{
const browser=await chromium.launch({channel:'chrome',headless:true});
try{
 const page=await browser.newPage({viewport:{width:1920,height:1080}});
 let errors=[];page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 page.on('pageerror',e=>{errors.push(e.message);console.log(e)});
 await page.goto(url.pathToFileURL(path.resolve(__dirname,'../index.html')).href);
 await page.waitForFunction('ready',null,{timeout:25000});
 const shot=n=>page.screenshot({path:path.resolve(__dirname,'../work/'+n+'.jpg'),quality:87});
 await page.evaluate(()=>{window.sfx=[];const play=HTMLMediaElement.prototype.play;HTMLMediaElement.prototype.play=function(){return play.call(this).then(()=>this.tagName==='AUDIO'&&sfx.push(this.src))};
 window.framesAt=[];function count(t){framesAt.push(t);requestAnimationFrame(count)}requestAnimationFrame(count);
 if(location.hash!=='#full'&&window.fastTest)duration.fill(.15)});
 if(!process.argv.includes('--realtime'))await page.evaluate('duration.fill(.17)');
 const press=key=>page.keyboard.press(key),wait=async n=>{
  await page.waitForFunction('!animation && step==='+n+' && p==='+n,null,{timeout:12000});
  const x=await page.evaluate(()=>{let a=framesAt.splice(0);return [Math.round(a.length*1000/(a[a.length-1]-a[0])),sfx.length,innerWidth,innerHeight]});
  console.log('stop',n,'fps,sounds,viewport',x);
 };
 await press('f');await page.waitForFunction('document.fullscreenElement!==null');
 await press('Space');await wait(0);
 const shown=await page.evaluate('shownCues');
 for(const i of shown.slice(1)){
   await press(i%2?'ArrowRight':'Space');await wait(i);
   if(i===1)await shot('photos');
   if(i===11){await page.mouse.click(400,367);assert(await page.evaluate('pick!==good'))}
   if(i===12){
     for(let beat=1;beat<=3;beat++){
       await press('Space');await wait(12);assert.equal(await page.evaluate('introBeat'),beat);
       if(beat===1){
         const before=await page.evaluate('opticalModel()');
         await page.mouse.click(555,947);
         const after=await page.evaluate('opticalModel()');
         assert(after.cx>before.cx&&after.cy<before.cy&&after.fx<before.fx);
         await press('0');assert.equal(await page.evaluate('opticalModel().offset'),0);
       }
       await shot('bearings'+beat);
     }
     await press('r');await wait(12);assert.equal(await page.evaluate('introBeat'),3)
   }
   if(i===13){for(let j=1;j<=4;j++){await press(String(j));await page.waitForTimeout(800);assert(await page.evaluate('manualFit==='+ (j-1)));await shot('fit'+j)}}
   if(i===20){
    await page.mouse.move(705,530);await page.mouse.down();await page.mouse.move(815,650);await page.mouse.up();await page.mouse.wheel(0,-200);
    await page.waitForTimeout(300);assert(await page.evaluate('spin.z>1&&spin.x>0&&spin.y>0'));
    await press('0');assert(await page.evaluate('spin.z===1&&spin.x===0'));
   }
   if(i===28){
    await shot('collection');await page.mouse.click(1195,329);await page.waitForTimeout(770);assert(await page.evaluate('selected===2'));await shot('inspect');
    for(let j of [1,2,4,5,6,7]){await press(String(j));await page.waitForTimeout(100);assert(await page.evaluate('selected==='+ (j-1)))}
    await press('0');assert(await page.evaluate('selected===-1'));await press('h');await page.waitForTimeout(700);assert(await page.evaluate('heatMix>.9'));await shot('support');await press('h')}
   if(i===34){
     const a=await page.evaluate('films[0].currentTime');await page.waitForTimeout(500);
     assert(await page.evaluate('films[0].currentTime')>a);await shot('tracked')
   }
   if(i===38){for(const j of [1,2,3,4,5]){await press(String(j));await page.waitForTimeout(630);await shot('video'+j);assert(await page.evaluate('action==='+ (j-1)))}await page.waitForTimeout(1200);await shot('handdemo')}
   if(i===41){await page.mouse.click(950,551);await page.waitForTimeout(970);await shot('teamZoom');assert(await page.evaluate('portrait===2'));await press('3');await page.waitForTimeout(850)}
 }
 await press('ArrowLeft');await wait(41);await press('r');await wait(41);
 await press('m');assert(await page.evaluate('muted'));
 await press('c');await page.waitForTimeout(420);await shot('chapters');
 await press('3');await wait(4);await press('m');assert(await page.evaluate('!muted'));
 await press('ArrowRight');await page.waitForTimeout(214);await press('ArrowLeft');await wait(4);
 await press('f');assert(await page.evaluate('sfx.length>=shownCues.length-1'));
 await page.evaluate('duration.fill(.13);muted=true');
 await press('End');await wait(42);
 for(const i of shown.slice(0,-1).reverse()){
   await press('ArrowLeft');await wait(i);
   if(i===12)for(let beat=2;beat>=0;beat--){
     await press('ArrowLeft');await wait(i);assert.equal(await page.evaluate('introBeat'),beat)
   }
 }
 const chapters=await page.evaluate('stops');
 for(let i=chapters.length-1;i>=0;i--){await press('c');await page.locator('nav button').nth(i).click();await wait(chapters[i])}
 await page.setViewportSize({width:1366,height:768});await page.waitForTimeout(360);
 await shot('small');console.log('errors',errors);assert(!errors.length);console.log('PASS')
}finally{await browser.close()}
})()
