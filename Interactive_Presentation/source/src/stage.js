// One persistent 3D stage. It draws only while something moves.
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';

export const bytes = (b64) => { const s = atob(b64), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; };
const DITHER = 'float dither(){return fract(52.9829189*fract(dot(floor(gl_FragCoord.xy),vec2(.06711056,.00583715))));}';
const MESH_V = `uniform vec3 uAxis; varying vec2 vUv; varying vec3 vN; varying float vP;
void main(){ vec4 w=modelMatrix*vec4(position,1.); vUv=uv; vN=normalize(mat3(viewMatrix)*mat3(modelMatrix)*normal); vP=dot(w.xyz,uAxis)*.5+.5; gl_Position=projectionMatrix*viewMatrix*w; }`;
const MESH_F = `uniform sampler2D map; uniform float uS,uFade,uWire; uniform vec3 uEdge; varying vec2 vUv; varying vec3 vN; varying float vP; ${DITHER}
void main(){ if(vP>uS||dither()>=uFade) discard;
 vec3 n=normalize(vN); if(!gl_FrontFacing) n=-n;
 float key=max(dot(n,normalize(vec3(-.45,.7,.6))),0.), fill=n.y*.5+.5;
 vec3 clay=vec3(.80,.87,.93)*(.34+.22*fill+.52*key); clay=mix(clay,vec3(.0,.19,.42),uWire);
 vec3 c=vP<uS-1.?texture2D(map,vUv).rgb:clay;
 float e=min(abs(vP-uS),abs(vP-uS+1.)); c=mix(uEdge,c,smoothstep(.0,.007,e)); gl_FragColor=vec4(c,1.); }`;
const PTS_V = (own) => `uniform vec3 uAxis; uniform sampler2D map; uniform float uPx,uGather; ${own ? 'attribute vec3 tint;' : ''} varying vec3 vC; varying float vP;
float h(float n){return fract(sin(n)*43758.5453);}
void main(){ vec4 w=modelMatrix*vec4(position,1.); float i=float(gl_VertexID); vP=dot(w.xyz,uAxis)*.5+.5;
 vec3 r=vec3(h(i*1.13+.7),h(i*2.71+.3),h(i*.77+.9))*2.-1.; float t=clamp(uGather*1.6-.6*h(i*3.3),0.,1.); t=1.-pow(1.-t,3.);
 w.xyz=mix(normalize(r)*(1.5+1.4*h(i)),w.xyz,t); vC=${own ? 'tint' : 'texture2D(map,uv).rgb'}; vC=mix(vec3(.75,.88,1.),vC,t);
 vec4 v=viewMatrix*w; gl_Position=projectionMatrix*v; gl_PointSize=clamp(uPx/-v.z,1.,uPx*.6); }`;
const PTS_F = `uniform float uS,uFade; varying vec3 vC; varying float vP; ${DITHER}
void main(){ if(vP<uS||dither()>=uFade||length(gl_PointCoord-.5)>.5) discard; gl_FragColor=vec4(vC,1.); }`;

export class Stage {
  constructor(canvas, data, reduced) {
    this.data = data; this.reduced = reduced; this.canvas = canvas;
    this.gl = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: 'high-performance' });
    this.gl.setPixelRatio(Math.min(devicePixelRatio, 2)); this.gl.outputColorSpace = THREE.LinearSRGBColorSpace;
    THREE.ColorManagement.enabled = false;
    this.scene = new THREE.Scene(); this.cam = new THREE.PerspectiveCamera(35, 1, 0.02, 60);
    this.axis = new THREE.Vector3(1, 0, 0); this.objects = {}; this.loading = {};
    this.home = { th: 0.5, ph: 0.35, d: 3.1 };
    this.cur = { ...this.home, cx: innerWidth / 2, cy: innerHeight / 2, size: innerHeight, k: 0, ring: 0 };
    this.tgt = { ...this.cur }; this.photo = null; this.pPos = new THREE.Vector3(); this.pQ = new THREE.Quaternion();
    this.spin = { yaw: 0, zoom: 0 }; this.active = null; this.frames = 0; this.onframe = () => {};
    this.ring(); this.resize(); this.input();
  }
  resize() { this.gl.setSize(innerWidth, innerHeight, false); this.wake(); }
  async load(name) {
    if (this.objects[name]) return this.objects[name];
    return (this.loading[name] ||= (async () => {
      const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
      const gltf = await loader.parseAsync(bytes(document.getElementById('m-' + name).textContent).buffer, '');
      let src; gltf.scene.updateMatrixWorld(true); gltf.scene.traverse((o) => { if (o.isMesh) src = o; });
      const map = src.material.map; map.colorSpace = THREE.NoColorSpace; map.anisotropy = 4;
      const u = { map: { value: map }, uAxis: { value: this.axis }, uS: { value: 0 }, uFade: { value: 0 }, uGather: { value: 1 }, uPx: { value: 3 }, uWire: { value: 0 }, uEdge: { value: new THREE.Color(1, 0.76, 0.29) } };
      const g = new THREE.Group(), frame = new THREE.Matrix4().fromArray(this.data.frames[name]);
      const mesh = new THREE.Mesh(src.geometry, new THREE.ShaderMaterial({ uniforms: u, vertexShader: MESH_V, fragmentShader: MESH_F, side: THREE.DoubleSide }));
      mesh.matrixAutoUpdate = false; mesh.matrix.multiplyMatrices(frame, src.matrixWorld);
      let pg = src.geometry, own = false;
      const pts = new THREE.Points(pg, null);
      if (name === 'scan24') { // the real 76,962-point cloud from the pipeline
        const c = this.data.cloud, a = new Int16Array(bytes(c.pos).buffer); own = true; pg = new THREE.BufferGeometry();
        pg.setAttribute('position', new THREE.BufferAttribute(a, 3, true)); pg.setAttribute('tint', new THREE.BufferAttribute(bytes(c.col), 3, true));
        pts.geometry = pg; pts.matrix.makeScale(c.ext, c.ext, c.ext);
      } else { // other objects: mesh corners, without the index so each is drawn once
        pg = new THREE.BufferGeometry(); pg.setAttribute('position', src.geometry.attributes.position); pg.setAttribute('uv', src.geometry.attributes.uv); pts.geometry = pg; pts.matrix.copy(mesh.matrix);
      }
      pts.material = new THREE.ShaderMaterial({ uniforms: u, vertexShader: PTS_V(own), fragmentShader: PTS_F }); pts.matrixAutoUpdate = false;
      mesh.frustumCulled = pts.frustumCulled = false; g.add(mesh, pts); g.visible = false; this.scene.add(g);
      this.gl.initTexture(map);
      return (this.objects[name] = { name, g, mesh, pts, u, s: 0, gather: 1, fade: 0, ts: 2, tf: 0, wire: false });
    })());
  }
  async show(name, s = 2, intro = false) {
    this.want = name; if (name) await this.load(name); if (this.want !== name) return;
    for (const o of Object.values(this.objects)) o.tf = o.name === name ? 1 : 0;
    const o = this.objects[name]; this.active = o || null;
    if (o) { if (o.fade < 0.02) { o.s = intro ? 0 : s; o.gather = intro ? 0 : 1; } o.ts = s; this.wire(false); if (this.reduced) { o.s = s; o.gather = 1; } }
    this.wake();
  }
  develop(s, now) { const o = this.active; if (!o) return; o.ts = s; if (now || this.reduced) o.s = s; this.wake(); }
  wire(on) { const o = this.active; if (o) { o.mesh.material.wireframe = on; o.u.uWire.value = on ? 1 : 0; this.wake(); } }
  view(v) { this.home = { th: v.th, ph: v.ph, d: v.d }; const c = this.cur; // take the short way round
    let th = v.th; while (th - c.th > Math.PI) th -= 2 * Math.PI; while (th - c.th < -Math.PI) th += 2 * Math.PI;
    Object.assign(this.tgt, { th, ph: v.ph, d: v.d }); this.wake(); }
  reset() { this.view(this.home); }
  region(r, now) { Object.assign(this.tgt, { cx: r.left + r.width / 2, cy: r.top + r.height / 2, size: Math.min(r.width, r.height) }); this.rect = r; if (now) Object.assign(this.cur, { cx: this.tgt.cx, cy: this.tgt.cy, size: this.tgt.size }); this.wake(); }
  // cameras and photos of the house
  ring() {
    const C = this.data.cams, depth = 0.5, pos = [], uv = [], lin = [], N = 6; this.shots = [];
    const cv = document.createElement('canvas'); cv.width = 384 * N; cv.height = 288 * N; const ctx = cv.getContext('2d');
    const tex = new THREE.CanvasTexture(cv); tex.anisotropy = 4;
    C.forEach((c, i) => {
      const a = c.m, m = new THREE.Matrix4().set(a[0], a[3], a[6], 0, a[1], a[4], a[7], 0, a[2], a[5], a[8], 0, 0, 0, 0, 1), q = new THREE.Quaternion().setFromRotationMatrix(m), p = new THREE.Vector3(...c.p); this.shots.push({ p, q, c });
      const w = depth / c.f[0] / 2, h = depth / c.f[1] / 2;
      const k = [[-w, h], [w, h], [w, -h], [-w, -h]].map(([x, y]) => new THREE.Vector3(x, y, -depth).applyQuaternion(q).add(p));
      for (const j of [0, 3, 1, 1, 3, 2]) { pos.push(...k[j].toArray()); const cx = i % N, cy = (i / N) | 0; uv.push((cx + (j === 1 || j === 2 ? 1 : 0)) / N, 1 - (cy + (j > 1 ? 1 : 0)) / N); }
      for (let j = 0; j < 4; j++) lin.push(...p.toArray(), ...k[j].toArray(), ...k[j].toArray(), ...k[(j + 1) % 4].toArray());
      const im = new Image(); im.onload = () => { ctx.drawImage(im, (i % N) * 384, ((i / N) | 0) * 288, 384, 288); if (++this.painted === C.length) { tex.needsUpdate = true; this.wake(); } }; im.src = 'data:image/webp;base64,' + c.img;
    }); this.painted = 0; this.mid = this.shots.reduce((a, s) => a.add(s.p), new THREE.Vector3()).multiplyScalar(0.5 / C.length);
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    const l = new THREE.BufferGeometry(); l.setAttribute('position', new THREE.Float32BufferAttribute(lin, 3));
    this.cards = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true }));
    this.lines = new THREE.LineSegments(l, new THREE.LineBasicMaterial({ color: 0x9fcdf0, transparent: true }));
    this.hot = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xffc24b, transparent: true })); this.lin = lin; this.hover = -1;
    this.rig = new THREE.Group(); this.rig.add(this.cards, this.lines, this.hot); this.rig.visible = false; this.scene.add(this.rig); this.ray = new THREE.Raycaster();
  }
  mark(i) { if (i === this.hover) return; this.hover = i; this.hot.geometry.setAttribute('position', new THREE.Float32BufferAttribute(i < 0 ? [] : this.lin.slice(i * 48, i * 48 + 48), 3)); this.wake(); }
  pick(x, y) { if (this.tgt.ring < 1 || this.photo !== null) return -1; this.ray.setFromCamera(new THREE.Vector2((x / innerWidth) * 2 - 1, 1 - (y / innerHeight) * 2), this.cam); const h = this.ray.intersectObject(this.cards)[0]; return h ? (h.faceIndex / 2) | 0 : -1; }
  enter(i) { if (this.photo === null && this.cur.k < 0.02) { this.pPos.copy(this.cam.position); this.pQ.copy(this.cam.quaternion); this.pf = null; } this.photo = i; this.tgt.k = 1; this.mark(-1); this.wake(); }
  leave() { this.photo = null; this.tgt.k = 0; this.wake(); }
  photoRect() { const r = this.rect, a = 4 / 3, h = Math.min(r.height, r.width / a); return { w: h * a, h, x: r.left + r.width / 2 - (h * a) / 2, y: r.top + r.height / 2 - h / 2 }; }

  input() {
    const el = this.canvas, P = new Map(); let moved = 0, gap = 0;
    el.addEventListener('pointerdown', (e) => { el.setPointerCapture(e.pointerId); P.set(e.pointerId, [e.clientX, e.clientY]); moved = 0; gap = 0; });
    el.addEventListener('pointermove', (e) => {
      const p = P.get(e.pointerId);
      if (!p) { if (e.pointerType === 'mouse') { const i = this.pick(e.clientX, e.clientY); this.mark(i); el.style.cursor = i >= 0 ? 'pointer' : ''; } return; }
      const dx = e.clientX - p[0], dy = e.clientY - p[1]; P.set(e.pointerId, [e.clientX, e.clientY]); moved += Math.abs(dx) + Math.abs(dy);
      if (this.photo !== null) return;
      if (P.size === 2) { const [a, b] = [...P.values()], g = Math.hypot(a[0] - b[0], a[1] - b[1]); if (gap) this.zoom(gap / g); gap = g; return; }
      this.tgt.th -= dx * 0.008; this.tgt.ph = Math.min(1.45, Math.max(-0.6, this.tgt.ph + dy * 0.006)); this.wake();
    });
    const up = (e) => { if (P.delete(e.pointerId) && moved < 6 && e.type === 'pointerup') { const i = this.pick(e.clientX, e.clientY); if (i >= 0) this.onpick?.(i); } gap = 0; };
    el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
  }
  zoom(f) { this.tgt.d = Math.min(9, Math.max(1.3, this.tgt.d * f)); this.wake(); }
  wake() { if (!this.raf) { this.last = performance.now(); this.raf = requestAnimationFrame((t) => this.tick(t)); } }
  tick(now) {
    const dt = Math.min(0.05, Math.max(0.001, (now - this.last) / 1000)); this.last = now; this.raf = 0; let busy = false;
    const go = (o, key, to, rate) => { const d = to - o[key]; if (Math.abs(d) < 0.0006 * Math.max(1, Math.abs(to))) o[key] = to; else { o[key] += this.reduced ? d : d * (1 - Math.exp(-rate * dt)); busy = true; } };
    const c = this.cur, t = this.tgt;
    if (this.spin.yaw || this.spin.zoom) { t.th -= this.spin.yaw * dt; t.d = Math.min(9, Math.max(1.3, t.d * Math.exp(this.spin.zoom * dt))); busy = true; }
    for (const k of ['th', 'ph', 'd', 'cx', 'cy', 'size']) go(c, k, t[k], 5.5);
    go(c, 'ring', t.ring, 6); { const d = t.k - c.k; if (Math.abs(d) < 0.002) c.k = t.k; else { c.k += this.reduced ? d : d * (1 - Math.exp(-4.2 * dt)); busy = true; } }
    const pos = new THREE.Vector3(Math.sin(c.th) * Math.cos(c.ph), Math.sin(c.ph), Math.cos(c.th) * Math.cos(c.ph)).multiplyScalar(c.d);
    const cam = this.cam, look = this.mid.clone().multiplyScalar(c.ring); cam.position.copy(pos).add(look); cam.up.set(0, 1, 0); cam.lookAt(look);
    let tan = 0.32, size = c.size, ox = 0, oy = 0;
    if (this.photo !== null) { const s = this.shots[this.photo]; this.pf = s.c.f; const a = this.reduced ? 1 : 1 - Math.exp(-6 * dt); this.pPos.lerp(s.p, a); this.pQ.slerp(s.q, a); if (this.pPos.distanceTo(s.p) > 0.0008) busy = true; else { this.pPos.copy(s.p); this.pQ.copy(s.q); } }
    if (c.k > 0 && this.pf) {
      const k = c.k, f = this.pf, r = this.photoRect(); cam.position.lerp(this.pPos, k); cam.quaternion.slerp(this.pQ, k);
      tan += (0.5 / f[1] - tan) * k; size += (r.h - size) * k; ox = (f[2] - 0.5) * r.w * k; oy = (f[3] - 0.5) * r.h * k;
      this.canvas.style.clipPath = `inset(${r.y * k}px ${(innerWidth - r.x - r.w) * k}px ${(innerHeight - r.y - r.h) * k}px ${r.x * k}px round 6px)`;
    } else if (this.canvas.style.clipPath) this.canvas.style.clipPath = '';
    this.atPhoto = this.photo !== null && c.k > 0.985 && !busy;
    const W = innerWidth, H = innerHeight; cam.aspect = W / H; cam.fov = (2 * Math.atan((tan * H) / size) * 180) / Math.PI;
    cam.setViewOffset(W, H, W / 2 - c.cx - ox, H / 2 - c.cy - oy, W, H); cam.updateMatrixWorld(); this.axis.setFromMatrixColumn(cam.matrixWorld, 0);
    const px = Math.max(1.6, size / 330) * this.gl.getPixelRatio() * 3.1;
    for (const o of Object.values(this.objects)) {
      go(o, 'fade', o.tf, 7); { const d = o.ts - o.s; if (o.gather >= 0.55 && d) { const st = (this.reduced ? 9 : 1.15) * dt * (o.quick ? 2.4 : 1); if (Math.abs(d) <= st) o.s = o.ts; else { o.s += Math.sign(d) * st; busy = true; } } else if (d) busy = true; }
      if (o.gather < 1) { o.gather = Math.min(1, o.gather + dt / 2.1); busy = true; }
      o.g.visible = o.fade > 0.01; if (!o.g.visible) continue;
      const full = o.s >= 2; o.u.uS.value = o.s <= 0 ? -9 : full ? 99 : o.s; o.u.uFade.value = o.fade >= 1 ? 2 : o.fade; o.u.uGather.value = o.gather; o.u.uPx.value = px * (o.name === 'scan24' ? 1 : 0.8);
      o.pts.visible = !full; o.mesh.visible = o.s > 0;
    }
    this.rig.visible = c.ring > 0.01; this.cards.material.opacity = c.ring * (1 - c.k); this.lines.material.opacity = c.ring * (1 - c.k) * 0.8; this.hot.material.opacity = c.ring * (1 - c.k);
    this.gl.render(this.scene, cam); this.frames++; this.onframe(busy);
    if (busy && !document.hidden) this.wake();
  }
}
