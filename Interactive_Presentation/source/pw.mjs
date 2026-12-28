import { createRequire } from 'module'; const { chromium, webkit } = createRequire(import.meta.url)('playwright-core');
export const URL0 = 'file:///Z:/ultimatebigbrain/projects/cv_project/Presentations/Interactive/Presentation.html';
export { webkit };
export async function open(opt = {}, args = []) {
  const b = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', ...args] });
  const c = await b.newContext({ viewport: { width: 1600, height: 900 }, ...opt }); const p = await c.newPage(); p.errs = [];
  p.on('pageerror', (e) => p.errs.push('ERR ' + e.message)); p.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') p.errs.push(m.type() + ' ' + m.text().slice(0, 300)); }); return { b, c, p };
}
export const settle = (p) => p.waitForFunction(() => { const s = window.__stage; return s && !s.raf; }, null, { timeout: 15000, polling: 120 }).catch(() => console.log('NOT IDLE'));
