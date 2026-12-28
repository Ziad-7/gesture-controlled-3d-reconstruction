import { open, settle, URL0 } from './pw.mjs';
const { b, p } = await open({}, ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', '--use-file-for-fake-video-capture=Z:/ultimatebigbrain/projects/cv_project/scratch/web/data/cam.mjpeg']);
await p.goto(URL0 + '#hands'); await p.waitForFunction(() => window.__ready); await p.waitForTimeout(500);
// 1. pressing a pose button runs the hold rules
for (const [n, k] of [['rotate left', 'three2'], ['zoom in', 'open_palm'], ['reset', 'three']]) { const q = () => p.evaluate(() => [__stage.tgt.th, __stage.tgt.d].map((x) => +x.toFixed(2))); const a = await q(); const r = await (await p.$(`[data-pose=${k}]`)).boundingBox(); await p.mouse.move(r.x + 20, r.y + 20); await p.mouse.down(); await p.waitForTimeout(1100); const t = await p.textContent('.hold span'); await p.mouse.up(); await p.waitForTimeout(200); console.log(n, a, '->', await q(), '|', t); }
const a = await p.evaluate(() => __stage.tgt.th); const r = await (await p.$('[data-pose=ok]')).boundingBox(); await p.mouse.move(r.x + 20, r.y + 20); await p.mouse.down(); await p.waitForTimeout(70); await p.mouse.up(); await p.waitForTimeout(300); console.log('quick tap moves by', (await p.evaluate(() => __stage.tgt.th)) - a);
// 2. webcam
const t0 = Date.now(); await p.click('#t-live'); await p.waitForSelector('#t-live.on', { timeout: 30000 }).catch(async () => console.log('LIVE FAILED', await p.textContent('#live p'))); console.log('live after', Date.now() - t0, 'ms');
const seen = {}; let shot = 0; for (let i = 0; i < 300; i++) { const s = await p.textContent('#live p'); seen[s] = (seen[s] || 0) + 1; if (!shot && s === 'Rotate left, active') { shot = 1; await p.screenshot({ path: 'shots/live.jpg', type: 'jpeg', quality: 85 }); } await p.waitForTimeout(50); } console.log(seen);
await p.click('#t-live'); await settle(p); const f = await p.evaluate(() => __stage.frames); await p.waitForTimeout(800); console.log('idle after stop', (await p.evaluate(() => __stage.frames)) - f, 'panel hidden', await p.isHidden('#live'));
console.log(p.errs.filter((e) => !/INFO|XNNPACK|W0|I0/.test(e))); await b.close();
