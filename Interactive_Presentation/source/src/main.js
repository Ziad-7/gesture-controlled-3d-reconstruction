import { Stage } from './stage.js';
import { classify, facesCamera, Gate, COMMANDS, IDLE } from './rules.js';

const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const D = JSON.parse($('#data').textContent), T = JSON.parse($('#thumbs').textContent);
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const slides = $$('.s'), at = (id) => slides.findIndex((s) => s.id === id);
let stage = null;
try { stage = new Stage($('#gl'), D, reduced); } catch (e) { console.error(e); $('#gl').remove(); $$('.stage').forEach((s) => (s.textContent = 'This browser has WebGL turned off, so the 3D model cannot be drawn.')); }
const press = (list, el) => list.forEach((b) => { b.classList.toggle('on', b === el); b.setAttribute('aria-pressed', b === el); });

const NOTES = JSON.parse($('#notes').textContent);
const V = { // where the camera starts on each slide
  start: { th: 0.35, ph: 0.12, d: 2.75 }, cameras: { th: 0.62, ph: 0.3, d: 5.6 }, surface: { th: -0.45, ph: 0.42, d: 2.35 }, objects: { th: 0.35, ph: 0.32, d: 2.9 },
  accuracy: { th: 0.55, ph: 0.32, d: 2.9 }, hands: { th: 0.3, ph: 0.15, d: 3.15 }, end: { th: 0.35, ph: 0.42, d: 2.9 },
};
const SIDE = { scan24: -0.45, scan37: -0.3, scan40: -0.35 }; // each object's best side
function aim() { const id = slides[cur].id, n = id === 'objects' ? objName : id === 'accuracy' ? accName : null; stage.view({ ...V[id], ...(n in SIDE ? { th: SIDE[n] } : {}) }); }
let cur = -1, objName = 'scan24', accName = 'scan24';
const enter = {
  start: () => stage?.show('scan55', 2, cur < 0),
  cameras: () => { stage?.show('scan24'); if (stage) stage.tgt.ring = 1; },
  surface: () => { develop(0); stage?.show('scan24', 0); },
  objects: () => pickObject(objName), accuracy: () => pickBar(accName),
  hands: () => stage?.show('scan55'), end: () => stage?.show('scan65'),
  matches: () => { layoutPair(); }, ransac: () => ransac(false),
};
function place(now) {
  const r = $('.stage', slides[cur])?.getBoundingClientRect(); if (!r || !stage) return;
  stage.region(r, now); const st = document.body.style; st.setProperty('--sx', r.left + r.width / 2 + 'px'); st.setProperty('--sy', r.top + r.height / 2 + 'px');
}
function go(i) {
  i = Math.max(0, Math.min(slides.length - 1, i)); if (i === cur) return;
  const first = cur < 0, s = slides[i]; leaveShot();
  slides.forEach((x, j) => { x.classList.toggle('on', j === i); x.inert = j !== i; });
  document.body.dataset.theme = s.dataset.theme || 'blue'; document.body.dataset.slide = s.id;
  const has = !!$('.stage', s); if (stage) { stage.tgt.ring = 0; stage.mark(-1); if (!has) stage.show(null); }
  enter[s.id]?.(); cur = i; place(first); if (V[s.id] && stage) aim();
  $$('nav li button').forEach((b, j) => { b.classList.toggle('on', j === i); b.classList.toggle('past', j < i); j === i ? b.setAttribute('aria-current', 'step') : b.removeAttribute('aria-current'); });
  $('.now').textContent = `${s.dataset.label}, ${i + 1} of ${slides.length}`;
  $('[data-step="-1"]').disabled = i === 0; $('[data-step="1"]').disabled = i === slides.length - 1;
  try { history.replaceState(null, '', '#' + s.id); } catch {} notes();
}

/* navigation */
slides.forEach((s, i) => { const li = document.createElement('li'), b = document.createElement('button'); b.textContent = s.dataset.label; b.title = s.dataset.label; b.setAttribute('aria-label', s.dataset.label); b.onclick = () => go(i); li.append(b); $('nav ol').append(li); });
$$('[data-step]').forEach((b) => (b.onclick = () => go(cur + +b.dataset.step)));
$$('[data-go]').forEach((b) => (b.onclick = () => go(at(b.dataset.go))));
const POSES = [['three2', 'Thumb, index, middle', 'Rotate left'], ['ok', 'OK sign', 'Rotate right'], ['open_palm', 'Open palm', 'Zoom in'], ['fist', 'Fist', 'Zoom out'], ['three', 'Three fingers', 'Reset']];
addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return; const k = e.key, onRange = e.target.type === 'range', onBtn = e.target.tagName === 'BUTTON';
  if (k === 'PageDown' || (k === 'ArrowRight' && !onRange) || (k === ' ' && !onBtn)) { e.preventDefault(); go(cur + 1); }
  else if (k === 'PageUp' || (k === 'ArrowLeft' && !onRange)) { e.preventDefault(); go(cur - 1); }
  else if (k === 'Home') go(0); else if (k === 'End') go(slides.length - 1);
  else if (k === 'Escape') leaveShot(); else if (/^f$/i.test(k)) full(); else if (/^n$/i.test(k)) openNotes();
  else if (/^[1-5]$/.test(k) && slides[cur].id === 'hands' && !e.repeat) hold(POSES[k - 1][0]);
});
addEventListener('keyup', (e) => { if (/^[1-5]$/.test(e.key)) hold(null); });
let wheelAt = 0;
addEventListener('wheel', (e) => {
  if (e.target.id === 'gl' && stage?.active && stage.photo === null) { const r = stage.rect; if (r && e.clientX > r.left && e.clientX < r.right && e.clientY > r.top && e.clientY < r.bottom) { e.preventDefault(); stage.zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY)) * 0.003)); return; } }
  if (Math.abs(e.deltaY) < 12 || Date.now() - wheelAt < 800) return; wheelAt = Date.now(); go(cur + Math.sign(e.deltaY));
}, { passive: false });
const full = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.());
$('#t-full').onclick = full; document.addEventListener('fullscreenchange', () => ($('#t-full').textContent = document.fullscreenElement ? 'Exit full screen' : 'Full screen'));
$$('input[type=range]').forEach((r) => r.addEventListener('pointerup', () => r.blur())); // arrow keys go back to changing slides

/* presenter notes, in their own window */
let win = null, began = 0;
function openNotes() {
  if (win && !win.closed) { win.focus(); return; }
  win = open('', 'notes', 'width=640,height=520'); if (!win) { alertLine('Allow pop-ups for this page to open the notes.'); return; }
  began ||= Date.now(); win.document.title = 'Speaker notes';
  win.document.body.innerHTML = '<style>body{margin:0;padding:28px;background:#00243f;color:#e8f4ff;font:22px/1.5 "Segoe UI",system-ui,sans-serif}h1{font-size:26px;margin:0 0 12px}footer{color:#a9cce8;font-size:17px;margin-top:24px}</style><h1></h1><p></p><footer></footer>';
  win.document.onkeydown = (e) => { if (['ArrowRight', 'PageDown', ' '].includes(e.key)) go(cur + 1); if (['ArrowLeft', 'PageUp'].includes(e.key)) go(cur - 1); }; notes();
}
function notes() { if (!win || win.closed) return; const d = win.document, m = Math.floor((Date.now() - began) / 1000); $('h1', d).textContent = $('h1,h2', slides[cur]).textContent; $('p', d).textContent = NOTES[slides[cur].id]; $('footer', d).textContent = `Slide ${cur + 1} of ${slides.length}. Next: ${slides[cur + 1]?.dataset.label || 'end'}. Time ${Math.floor(m / 60)}:${String(m % 60).padStart(2, '0')}`; }
setInterval(notes, 1000); $('#t-notes').onclick = openNotes;
function alertLine(t) { $('#live').hidden = false; $('#live p').textContent = t; }

/* overview connectors */
function joins() {
  const box = $('.paths'), R = box.getBoundingClientRect(), q = (el) => { const r = el.getBoundingClientRect(); return { l: ((r.left - R.left) / R.width) * 100, r: ((r.right - R.left) / R.width) * 100, y: ((r.top + r.height / 2 - R.top) / R.height) * 100 }; };
  const b = $$('button', box).map((x) => q($('img,svg', x))), p = []; for (let i = 0; i < 3; i++) p.push(`M${b[i].r} ${b[i].y}H${b[i + 1].l}`);
  const mid = (b[3].r + b[5].l) / 2; p.push(`M${b[3].r} ${b[3].y}H${mid}V${b[5].y}H${b[5].l}`, `M${b[4].r} ${b[4].y}H${mid}V${b[5].y}`); $('.join').innerHTML = p.map((d) => `<path d="${d}"/>`).join('');
}

/* matches */
const P = D.pair, pic = $$('.photos img'), pc = $('.photos canvas'); pic[0].src = 'data:image/webp;base64,' + P.a; pic[1].src = 'data:image/webp;base64,' + P.b;
let mode = 'all', near = P.m.findIndex((m) => m[4] && m[0] > 0.42 && m[0] < 0.6 && m[1] > 0.4 && m[1] < 0.6), pr = null; if (near < 0) near = P.m.findIndex((m) => m[4]);
const shown = (m) => mode === 'all' || (mode === 'keep') === !!m[4];
function layoutPair() { const o = pc.getBoundingClientRect(); if (!o.width) return; pr = pic.map((i) => { const r = i.getBoundingClientRect(); return { x: r.left - o.left, y: r.top - o.top, w: r.width, h: r.height }; }); const k = Math.min(2, devicePixelRatio); pc.width = o.width * k; pc.height = o.height * k; drawPair(); }
function drawPair() {
  if (!pr?.[0].w) return; const g = pc.getContext('2d'), k = pc.width / pc.getBoundingClientRect().width; g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, pc.width, pc.height);
  const A = (m) => [pr[0].x + m[0] * pr[0].w, pr[0].y + m[1] * pr[0].h], B = (m) => [pr[1].x + m[2] * pr[1].w, pr[1].y + m[3] * pr[1].h];
  for (const ok of [1, 0]) { g.beginPath(); for (const m of P.m) if (m[4] === ok && shown(m)) { g.moveTo(...A(m)); g.lineTo(...B(m)); } g.strokeStyle = ok ? 'rgba(144,205,255,.42)' : 'rgba(255,194,75,.5)'; g.lineWidth = 1; g.stroke(); }
  const m = P.m[near]; if (!m || !shown(m)) return; const a = A(m), b = B(m), R = Math.min(92, pr[0].h * 0.24);
  g.strokeStyle = '#fff'; g.lineWidth = 3; g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke();
  [[pic[0], m[0], m[1], a, pr[0]], [pic[1], m[2], m[3], b, pr[1]]].forEach(([im, u, v, c, r]) => {
    const s = im.naturalWidth * 0.075, x = Math.min(r.x + r.w - R, Math.max(r.x + R, c[0])), y = c[1] - R * 1.25 < r.y + R ? c[1] + R * 1.25 : c[1] - R * 1.25;
    g.save(); g.beginPath(); g.arc(x, y, R, 0, 7); g.fillStyle = '#003153'; g.fill(); g.clip(); g.drawImage(im, u * im.naturalWidth - s / 2, v * im.naturalHeight - s / 2, s, s, x - R, y - R, 2 * R, 2 * R); g.restore();
    g.strokeStyle = m[4] ? '#e8f4ff' : '#ffc24b'; g.lineWidth = 4; g.beginPath(); g.arc(x, y, R, 0, 7); g.stroke(); g.lineWidth = 2; g.beginPath(); g.arc(x, y, 7, 0, 7); g.stroke(); g.fillStyle = g.strokeStyle; g.beginPath(); g.arc(...c, 5, 0, 7); g.fill();
  });
}
const seek = (x, y) => { let best = 1e9, n = near; P.m.forEach((m, i) => { if (!shown(m)) return; for (const [r, u, v] of [[pr[0], m[0], m[1]], [pr[1], m[2], m[3]]]) { const d = Math.hypot(r.x + u * r.w - x, r.y + v * r.h - y); if (d < best) { best = d; n = i; } } }); return n; };
const over = (e) => { if (!pr) return; const o = pc.getBoundingClientRect(), n = seek(e.clientX - o.left, e.clientY - o.top); if (n !== near) { near = n; drawPair(); } };
$('.photos').addEventListener('pointermove', over); $('.photos').addEventListener('pointerdown', over);
const mb = $$('[data-m]'); mb.forEach((b) => (b.onclick = () => { mode = b.dataset.m; press(mb, b); const m = P.m[near]; if (!shown(m)) near = pr ? seek(pr[0].x + m[0] * pr[0].w, pr[0].y + m[1] * pr[0].h) : 0; drawPair(); })); press(mb, mb[0]);
pic.forEach((i) => (i.onload = layoutPair));

/* RANSAC */
const SETS = [['Keyboard', 11, 11], ['Figurine', 65, 49], ['House', 36, 36]];
$('.dots').innerHTML = SETS.map(([n, t, k]) => `<div><b>${n}</b><span></span><div class="g">${Array.from({ length: t }, (_, i) => `<i data-k="${i < k ? 1 : 0}" style="--d:${((i / t) * 0.6).toFixed(2)}s"></i>`).join('')}</div></div>`).join('');
let cnt = 0; function ransac(on) {
  const sw = $('.switch'); sw.setAttribute('aria-checked', on); $('span', sw).textContent = on ? 'RANSAC on' : 'RANSAC off';
  $$('.dots i').forEach((d) => d.classList.toggle('ok', on && d.dataset.k === '1')); $$('.dots>div>span').forEach((s, i) => (s.textContent = `${on ? SETS[i][2] : 0} of ${SETS[i][1]}`));
  const el = $('.count strong'), to = on ? 96 : 0, from = +el.textContent, t0 = performance.now(), me = ++cnt; if (reduced) { el.textContent = to; return; }
  const f = (t) => { if (me !== cnt) return; const q = Math.min(1, Math.max(0, (t - t0) / 800)); el.textContent = Math.round(from + (to - from) * q); if (q < 1) requestAnimationFrame(f); }; requestAnimationFrame(f);
}
$('.switch').onclick = () => ransac($('.switch').getAttribute('aria-checked') !== 'true');

/* cameras */
const ph = $('#photo'), mix = $('#mix'), fill = (r) => r.style.setProperty('--v', ((r.value - r.min) / (r.max - r.min)) * 100 + '%');
let shot = null, lastShot = 7;
function openShot(i) { if (!stage) return; shot = lastShot = (i + D.cams.length) % D.cams.length; stage.enter(shot); ph.style.opacity = 0; ph.src = 'data:image/webp;base64,' + D.cams[shot].img; mix.value = 100; fill(mix); $('.intro').hidden = $('.enter').hidden = true; $('.inside').hidden = false; place(); }
function leaveShot() { if (shot === null) return; shot = null; stage.leave(); ph.style.opacity = 0; $('.intro').hidden = $('.enter').hidden = false; $('.inside').hidden = true; if (cur >= 0) place(); }
function showPhoto() { if (shot === null || !stage.atPhoto) { ph.style.opacity = 0; return; } const r = stage.photoRect(); Object.assign(ph.style, { left: r.x + 'px', top: r.y + 'px', width: r.w + 'px', height: r.h + 'px', opacity: mix.value / 100 }); }
if (stage) { stage.onpick = openShot; stage.onframe = showPhoto; }
mix.oninput = () => { fill(mix); showPhoto(); }; $('.enter').onclick = () => openShot(lastShot);
$$('[data-shot]').forEach((b) => (b.onclick = () => (+b.dataset.shot ? openShot(shot + +b.dataset.shot) : leaveShot())));

/* surface */
const dev = $('#dev'), st = $$('.stops button');
function develop(v, slow) { dev.value = v * 100; fill(dev); press(st, st[Math.round(v)]); stage?.develop(v, !slow); }
dev.oninput = () => develop(dev.value / 100); let sweep = 0;
st.forEach((b) => (b.onclick = () => { const to = +b.dataset.s, from = dev.value / 100, t0 = performance.now(), me = ++sweep; if (reduced) return develop(to); const f = (t) => { if (me !== sweep) return; const q = Math.min(1, Math.max(0, (t - t0) / (1100 * Math.max(1, Math.abs(to - from))))), e = q * q * (3 - 2 * q); develop(from + (to - from) * e); if (q < 1) requestAnimationFrame(f); }; requestAnimationFrame(f); }));
dev.addEventListener('pointerdown', () => sweep++);

/* objects */
const O = { scan24: ['House', '36 of 36', '218,487', 'Fair', 'TSDF fusion'], scan55: ['Rabbit', '36 of 36', '151,961', 'Good', 'TSDF fusion'], scan40: ['Stone blocks', '36 of 36', '251,210', 'Good', 'TSDF fusion'], scan37: ['Scissors', '36 of 36', '197,752', 'Fair', 'TSDF fusion'], scan65: ['Skull', '36 of 36', '112,854', 'Fair', 'Poisson'], keyboard: ['Keyboard', '11 of 11, by phone', '47,975', 'Good', 'Poisson'], figurine: ['Figurine', '61 of 65, by phone', '93,382', 'Fair', 'Poisson'] };
$('.strip').innerHTML = Object.keys(O).map((k) => `<button data-o="${k}"><img src="data:image/webp;base64,${T[k]}" alt="">${O[k][0]}</button>`).join('');
const vb = $$('[data-v]'); function pickObject(n) { objName = n; const o = O[n]; press($$('[data-o]'), $(`[data-o=${n}]`)); press(vb, vb[0]); $('.gallery h3').textContent = o[0]; $('.gallery dl').innerHTML = `<dt>Photos placed</dt><dd>${o[1]}</dd><dt>Triangles</dt><dd>${o[2]}</dd><dt>Surface method</dt><dd>${o[4]}</dd><dt>Quality grade</dt><dd>${o[3]}</dd>`; stage?.show(n); }
$$('[data-o]').forEach((b) => (b.onclick = () => { pickObject(b.dataset.o); if (stage) aim(); }));
vb.forEach((b) => (b.onclick = () => { const v = b.dataset.v; press(vb, b); stage?.wire(v === 'wire'); stage?.develop({ photo: 2, clay: 1, wire: 1, points: 0 }[v]); if (stage) { aim(); if (v === 'wire') stage.zoom(0.8); } }));

/* accuracy */
const ACC = [['scan24', 0.5, 'House: the average error is half a millimetre.'], ['scan55', 0.55, 'Rabbit: our validation object, kept out of tuning.'], ['scan40', 0.6, 'Stone blocks: large flat faces with enough texture to match.'], ['scan37', 2.4, 'Scissors: the shape is right, but the estimated cameras are slightly rotated, which moves the whole model.']];
$('.bars').innerHTML = ACC.map(([k, v]) => `<button data-b="${k}"><span>${O[k][0]}</span><i><u data-w="${(v / 2.4) * 80}"></u><em>${v.toFixed(2)}</em></i></button>`).join('');
function pickBar(n) { accName = n; press($$('[data-b]'), $(`[data-b=${n}]`)); $('.acc .why').textContent = ACC.find((a) => a[0] === n)[2]; $$('.bars u').forEach((u) => (u.style.width = u.dataset.w + '%')); stage?.show(n); }
$$('[data-b]').forEach((b) => (b.onclick = () => { pickBar(b.dataset.b); if (stage) aim(); }));

/* hand drawing: 21 real MediaPipe points per pose */
const CH = [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]], PALM = [0, 1, 5, 9, 13, 17], pt = (p, c) => c.map((i) => p[i].map((v) => v.toFixed(3)).join(',')).join(' ');
const drawHand = (p) => `<g class="skin"><polygon points="${pt(p, PALM)}" stroke-width=".34"/>${CH.map((c, i) => `<polyline points="${pt(p, i ? c : c.slice(1))}" fill="none" stroke-width="${[0.27, 0.25, 0.26, 0.25, 0.21][i]}"/>`).join('')}</g><g>${[...CH, [0, 5, 9, 13, 17, 0]].map((c) => `<polyline class="bone" points="${pt(p, c)}"/>`).join('')}${p.map((q) => `<circle class="joint" cx="${q[0].toFixed(3)}" cy="${q[1].toFixed(3)}" r=".045"/>`).join('')}</g>`;
let hand = D.poses.open_palm.d.map((q) => [...q]), handTo = D.poses.open_palm.d; const svg = $('.palm svg'); svg.innerHTML = drawHand(hand);
{ const m = $('.mini'); m.setAttribute('viewBox', '-2 -2.3 4 3'); m.innerHTML = drawHand(D.poses.three2.d); }
const pb = $('.poses'); pb.innerHTML = POSES.map(([k, n, c], i) => `<button data-pose="${k}"><b>${c}</b><span>${n}</span></button>`).join('');

/* the real hold rules drive the model, from a button or from the webcam */
const gate = new Gate(); let held = null, loop = 0, lt = 0, live = null, liveCmd = IDLE;
const word = { rotate_left: 'Rotate left', rotate_right: 'Rotate right', zoom_in: 'Zoom in', zoom_out: 'Zoom out', reset: 'Reset' };
function feedback(pose, cmd, prog, need) {
  $('.hold i').style.transform = `scaleX(${prog})`; const c = word[COMMANDS[pose]];
  $('.hold span').textContent = !c ? (live ? 'Show a pose to the camera' : 'Press and hold a pose below') : pose === 'three' && prog >= 1 ? 'Reset done' : cmd !== IDLE ? `${c}, active` : `Hold for ${need.toFixed(2)} s`;
  $$('[data-pose]').forEach((b) => b.classList.toggle('on', b.dataset.pose === pose));
}
function command(cmd) { if (!stage) return; stage.spin.yaw = cmd === 'rotate_left' ? -0.96 : cmd === 'rotate_right' ? 0.96 : 0; stage.spin.zoom = cmd === 'zoom_in' ? -0.55 : cmd === 'zoom_out' ? 0.55 : 0; if (cmd === 'reset') stage.reset(); if (cmd !== IDLE) stage.wake(); }
function hold(pose) { if (live) return; held = pose; if (pose) handTo = D.poses[pose].d; if (!loop) { lt = performance.now(); loop = requestAnimationFrame(run); } }
function run(t) {
  loop = 0; const a = reduced ? 1 : 1 - Math.exp((-14 * Math.max(1, t - lt)) / 1000); lt = t; let far = 0;
  hand.forEach((q, i) => { for (const j of [0, 1]) { const d = handTo[i][j] - q[j]; q[j] += d * a; far = Math.max(far, Math.abs(d)); } }); svg.innerHTML = drawHand(hand);
  if (!live) { const [cmd, prog, need] = gate.update(held || IDLE, t / 1000); command(cmd); feedback(held || IDLE, cmd, prog, need); }
  if (held || live || far > 0.004) loop = requestAnimationFrame(run);
}
feedback(IDLE, IDLE, 0, 0);
$$('[data-pose]').forEach((b) => { b.onpointerdown = (e) => { b.setPointerCapture(e.pointerId); hold(b.dataset.pose); }; b.onpointerup = b.onpointercancel = b.onlostpointercapture = () => hold(null); b.oncontextmenu = (e) => e.preventDefault(); b.onkeydown = (e) => { if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) { e.preventDefault(); hold(b.dataset.pose); } }; b.onkeyup = () => hold(null); b.onblur = () => held === b.dataset.pose && hold(null); });

/* live webcam control */
const panel = $('#live'), say = $('p', panel), vid = $('video', panel), ov = $('canvas', panel);
function stopLive(msg) { live?.stop(); live = null; command(IDLE); gate.cand = IDLE; $('#t-live').classList.remove('on'); $('#t-live').textContent = 'Use my hand'; $('.btn', panel).textContent = 'Close'; if (msg) say.textContent = msg; else panel.hidden = true; feedback(IDLE, IDLE, 0, 0); }
$('.btn', panel).onclick = () => stopLive();
let starting = false;
$('#t-live').onclick = async () => {
  if (live) return stopLive(); if (starting) return; starting = true; panel.hidden = false; say.textContent = 'Loading the hand model…'; $('.btn', panel).textContent = 'Close';
  try {
    if (!window.HandPack) await new Promise((ok, no) => { const s = document.createElement('script'); s.src = 'hand-control.js'; s.onload = ok; s.onerror = () => no(new Error('Put hand-control.js in the same folder as this file, then try again.')); document.head.append(s); });
    const det = await HandPack.create(); if (!navigator.mediaDevices?.getUserMedia) throw new Error('This browser does not allow the camera here. Open the file in Chrome or Edge on a computer.');
    say.textContent = 'Allow the camera to continue.';
    const cam = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } } }).catch((e) => { throw new Error(e.name === 'NotFoundError' ? 'No camera found. Connect one and try again.' : e.name === 'NotReadableError' ? 'Another app is using the camera. Close it and try again.' : 'The camera is blocked. Allow it in the address bar, then try again.'); });
    if (panel.hidden) { cam.getTracks().forEach((t) => t.stop()); det.close(); return; }
    vid.srcObject = cam; await vid.play(); let on = true, id = 0, watchdog = 0; const g = ov.getContext('2d');
    live = { stop() { on = false; clearTimeout(id); clearTimeout(watchdog); cam.getTracks().forEach((t) => t.stop()); vid.srcObject = null; det.close(); } };
    $('#t-live').classList.add('on'); $('#t-live').textContent = 'Stop my hand'; $('.btn', panel).textContent = 'Stop camera'; let seen = -1; lt = performance.now(); if (!loop) loop = requestAnimationFrame(run);
    const step = () => {
      if (!on) return; id = setTimeout(step, 12); if (vid.currentTime === seen || vid.readyState < 2) return; seen = vid.currentTime; clearTimeout(watchdog); watchdog = setTimeout(() => command(IDLE), 450);
      const now = performance.now(), w = vid.videoWidth, h = vid.videoHeight, r = det.detectForVideo(vid, now), up = r.landmarks.map((l, i) => i).filter((i) => { const l = r.landmarks[i]; return (l[0].y - l[9].y) * h > 0.75 * Math.abs(l[0].x - l[9].x) * w; });
      let pose = IDLE, turn = false, xy = null;
      if (up.length === 1) { const i = up[0]; xy = r.landmarks[i].map((p) => [p.x * w, p.y * h]); if (xy.every(([x, y]) => x >= 0 && y >= 0 && x < w && y < h)) { const wp = r.worldLandmarks[i].map((p) => [p.x, p.y, p.z]); pose = classify(wp, xy)[0]; if (pose === 'open_palm' || pose === 'fist') { const s = (r.handedness || r.handednesses)[i]?.[0]; if (!s || !facesCamera(wp, s.categoryName, s.score)) { pose = IDLE; turn = true; } } } }
      const [cmd, prog, need] = gate.update(pose, performance.now() / 1000); command(cmd); feedback(pose, cmd, prog, need);
      ov.width = w; ov.height = h; if (xy) { g.strokeStyle = '#ffc24b'; g.lineWidth = w / 130; g.lineJoin = 'round'; for (const c of [...CH, [0, 5, 9, 13, 17, 0]]) { g.beginPath(); c.forEach((i, n) => g[n ? 'lineTo' : 'moveTo'](...xy[i])); g.stroke(); }
        const a = xy[0], L = Math.hypot(xy[9][0] - a[0], xy[9][1] - a[1]) || 1; handTo = xy.map(([x, y]) => [-(x - a[0]) / L, (y - a[1]) / L]); }
      say.textContent = turn ? 'Turn your palm to the camera' : cmd !== IDLE ? `${word[cmd]}, active` : pose !== IDLE ? (pose === 'three' && prog >= 1 ? 'Reset done. Lower your hand.' : `${word[COMMANDS[pose]]}: hold still`) : up.length > 1 ? 'Use one hand only' : xy ? 'Pose not recognized. Try one of the five.' : 'Raise one hand, palm to the camera';
    }; step();
  } catch (e) { console.error(e); stopLive(e.message); } finally { starting = false; }
};
document.addEventListener('visibilitychange', () => { if (document.hidden) { hold(null); command(IDLE); } else stage?.wake(); }); addEventListener('blur', () => held && hold(null));

/* classifier */
const CL = ['Zoom in', 'Zoom out', 'Reset', 'Rotate left', 'Rotate right', 'No command'], CM = [[28, 0, 0, 0, 0, 9], [0, 44, 0, 0, 0, 18], [0, 0, 39, 0, 0, 17], [0, 0, 0, 50, 1, 19], [0, 0, 0, 0, 75, 27], [0, 2, 14, 9, 4, 41]];
$('.matrix').innerHTML = '<span class="ax">Shown / Read as</span>' + CL.map((c) => `<span class="c">${c}</span>`).join('') + CM.map((r, i) => { const n = r.reduce((a, b) => a + b); return `<span>${CL[i]}</span>` + r.map((v, j) => { const q = v / n; return `<button data-c="${i},${j}" aria-label="${CL[i]} read as ${CL[j]}: ${v}" style="background:color-mix(in srgb,#1848a0 ${Math.round(q * 100)}%,#d2e3ef);color:${q > 0.42 ? '#fff' : '#00243f'}">${v}</button>`; }).join(''); }).join('');
const cell = (b) => { const [i, j] = b.dataset.c.split(',').map(Number), n = CM[i].reduce((a, c) => a + c), v = CM[i][j]; press($$('[data-c]'), b); $('.conf .why').textContent = i === j ? `${v} of ${n} “${CL[i]}” images were read correctly.` : `${v} of ${n} “${CL[i]}” images were read as “${CL[j]}”.` + (v && j === 5 ? ' The command is missed, so the user holds the pose again.' : v && i === 5 ? ' The model moves when nobody asked, which is the more disturbing mistake.' : ''); };
$$('[data-c]').forEach((b) => { b.onclick = b.onpointerenter = b.onfocus = () => cell(b); }); cell($('[data-c="5,2"]'));

/* viewer */
const pv = $$('[data-p]'), im = $$('.shot img'); pv.forEach((b, i) => (b.onclick = () => { press(pv, b); im.forEach((x, j) => x.classList.toggle('on', i === j)); })); pv[0].click();

const relayout = () => { stage?.resize(); place(true); joins(); layoutPair(); showPhoto(); };
addEventListener('resize', relayout); addEventListener('hashchange', () => { const i = at(location.hash.slice(1)); if (i >= 0) go(i); });
(async () => { await document.fonts.ready; go(Math.max(0, at(location.hash.slice(1)))); joins(); fill(dev); window.__stage = stage; if (stage) for (const n of ['scan24', 'scan55', 'scan37', 'scan40', 'scan65', 'keyboard', 'figurine']) { await new Promise((r) => setTimeout(r, 350)); await stage.load(n); } window.__ready = true; })();
