// Checks the hands-on layer: sliders, clickable cameras and lab panels. Needs playwright-core and local Chrome.
const {chromium}=require('playwright-core'),path=require('path'),url=require('url'),assert=require('node:assert');
(async()=>{
const browser=await chromium.launch({channel:'chrome',headless:true});
try{
 const page=await browser.newPage({viewport:{width:1920,height:1080}}),errors=[],ev=s=>page.evaluate(s),press=k=>page.keyboard.press(k);
 page.on('pageerror',e=>errors.push(e.message));
 await page.goto(url.pathToFileURL(path.resolve(__dirname,'../index.html')).href);await page.waitForFunction('ready');
 await ev('muted=true;duration.fill(.1)');await press('Space');
 const cue=async n=>{await ev('go('+n+',true)');await page.waitForFunction('!animation&&p==='+n);await page.mouse.move(960,1000);await page.waitForFunction('lab.show>.9')};
 for(const n of [4,9,13,15,16,21,22,24,25,27,39]){
  await cue(n);const [x,y,w,before]=await ev('(()=>{const s=slider();return [s.x,s.y,s.w,read(s)]})()');
  await page.mouse.move(x+w*.5,y);await page.mouse.down();await page.mouse.move(x+w*.42,y,{steps:3});assert.notEqual(await ev('read(slider())'),before,'slider '+n);await page.mouse.up();
  await cue(n);assert.equal(await ev('Object.keys(lab.value).length'),0,'reset '+n);
 }
 await cue(1);await ev('downAt=null');const photo=await ev('(()=>{const q=plates[5].xy;return [(q[0][0]+q[3][0])/2,(q[0][1]+q[3][1])/2]})()');
 await page.mouse.click(...photo);await page.waitForFunction('front.k===1');await press('0');await page.waitForFunction('front.k===0');
 for(const n of [19,27]){
  await cue(n);if(n===27){await press('e');await page.waitForFunction('rig.k===1')}
  const at=await ev('project(plates[12].p)');await page.mouse.click(at[0],at[1]);await page.waitForFunction('look.k===1',null,{timeout:8000});
  await press('.');await page.waitForFunction('look.c!==plates[12]&&look.k===1');await press('0');await page.waitForFunction('look.k===0',null,{timeout:8000});assert.equal(await ev('step'),n);
 }
 for(const n of [14,35,36]){await cue(n);await press('e');await page.waitForFunction('lab.panel===1');await press('ArrowRight');await page.waitForFunction('!animation&&step==='+(n+1));assert.equal(await ev('lab.panel'),0)}
 // The points on cue 20 fade as the photograph comes up.
 await cue(19);await ev('openCamera(plates[12])');await page.waitForFunction('look.k===1',null,{timeout:8000});
 const ghost=async v=>{await ev('put(sliders[19],'+v+')');await page.waitForTimeout(80);return ev('cloud.material.uniforms.ghost.value')};
 assert(await ghost(0)>.5);assert(await ghost(.5)<.3);assert.equal(await ghost(1),0);
 // Turning the hand half way round must report its back.
 await cue(36);await press('e');await page.waitForFunction('lab.panel===1');assert(await ev('palmCos()')>.7);await ev('palm=[0,Math.PI]');assert(await ev('palmCos()')<-.7);
 // Skipped cues: one move each way, and the counter has no gaps.
 for(const [a,b] of await ev('bridges')){
  await cue(a);await press('ArrowRight');assert.equal(await ev('step'),b);await page.waitForFunction('!animation&&p==='+b);await press('ArrowLeft');await page.waitForFunction('!animation&&p==='+a);
  assert.equal(await ev('cueNumber('+b+')-cueNumber('+a+')'),1)
 }
 await cue(28);await press('t');await page.waitForFunction('texMix===0');await cue(30);assert.equal(await ev('texMix'),1);
 await page.mouse.click(700,890);assert.equal(await ev('accPick'),1);await press('4');assert.equal(await ev('accPick'),3);
 assert.deepEqual(errors,[]);console.log('PASS');
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
