'use strict';
// Browser copy of gestures/static.py (classify, faces_camera and Gate), for the pose lab and live hand control.
const poseRules=(()=>{
const COMMANDS = { three2: 'rotate_left', ok: 'rotate_right', open_palm: 'zoom_in', fist: 'zoom_out', three: 'reset' };
const IDLE = 'no_command';
const clip = (v) => Math.min(1, Math.max(0, v));
const sub = (a, b) => a.map((v, i) => v - b[i]);
const len = (a) => Math.hypot(...a);
const dist = (a, b) => len(sub(a, b));

function facesCamera(p, side, conf) {
  if ((side !== 'Left' && side !== 'Right') || !(conf >= 0.75 && conf <= 1)) return false;
  const [a, b] = [sub(p[5], p[0]), sub(p[17], p[0])];
  const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const l = len(n), toward = side === 'Left' ? n[2] : -n[2];
  return l > 1e-8 && toward >= 0.7 * l;
}

function classify(pts, xy) {
  const size = (dist(pts[9], pts[0]) + dist(pts[5], pts[17])) / 2;
  if (!(size > 1e-8)) return [IDLE, 0, {}];
  const p = pts.map((q) => sub(q, pts[0]).map((v) => v / size));
  const reach = [8, 12, 16, 20].map((i) => len(p[i]) - len(p[i - 2]));
  const [index, middle, ring, pinky] = reach.map((r) => clip((r - 0.035) / 0.345));
  const thumb = clip((dist(p[4], p[17]) - 0.8) / 0.45);
  const tucked = clip((0.87 - dist(p[4], p[5])) / 0.37);
  const pinch = clip((0.91 - dist(p[4], p[8])) / 0.34);
  const straight = clip((reach[0] - 0.245) / 0.145);
  let contact = 0;
  if (xy) {
    const palm = Math.max(dist(xy[0], xy[9]), dist(xy[5], xy[17]), 1e-8);
    contact = clip(Math.min((0.35 - dist(xy[4], xy[8]) / palm) / 0.2, (0.52 - reach[0]) / 0.14));
  }
  const s = {
    fist: Math.min(tucked, 1 - Math.max(index, middle, ring, pinky)),
    open_palm: Math.min(straight, middle, ring, pinky, thumb, 1 - contact),
    three: Math.min(index, middle, ring, 1 - pinky, 1 - thumb),
    three2: Math.min(thumb, index, middle, 1 - ring, 1 - pinky),
    ok: Math.min(Math.max(contact, Math.min(pinch, 1 - straight)), middle, ring, pinky),
  };
  const pose = Object.keys(s).reduce((a, b) => (s[b] > s[a] ? b : a));
  return [s[pose] >= 0.65 ? pose : IDLE, s[pose], s];
}

class Gate {
  constructor() { Object.assign(this, { cand: IDLE, prev: null, start: 0, lastResetPose: null, lastRotation: -Infinity, locked: false }); }
  update(pose, now) { // now in seconds; returns [command, hold progress, hold needed]
    const command = COMMANDS[pose] || IDLE;
    if (pose !== this.cand || this.prev === null || now - this.prev > 0.3) { this.cand = pose; this.start = now; }
    this.prev = now;
    if (command !== 'reset' && this.lastResetPose !== null && now - this.lastResetPose >= 0.4) this.locked = false;
    if (command === IDLE) return [IDLE, 0, 0];
    if (command === 'reset') { this.lastResetPose = now; if (this.locked) return [IDLE, 1, 0.75]; }
    const delay = command.startsWith('zoom_') ? (this.start - this.lastRotation <= 0.25 ? 0.75 : 0.28) : command === 'reset' ? 0.75 : 0.16;
    const progress = Math.min(1, (now - this.start) / delay);
    if (progress < 1) return [IDLE, progress, delay];
    if (command === 'reset') this.locked = true;
    if (command.startsWith('rotate_')) this.lastRotation = now;
    return [command, 1, delay];
  }
}
return {COMMANDS,IDLE,classify,facesCamera,Gate,
 facing(p){const a=sub(p[5],p[0]),b=sub(p[17],p[0]),n=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];return n[2]/len(n)}};
})();
