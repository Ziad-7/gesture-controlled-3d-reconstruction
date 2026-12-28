import { readFileSync } from 'fs';
import { classify, facesCamera, Gate } from './src/rules.js';
const T = JSON.parse(readFileSync('data/parity.json')); let bad = 0; const seen = {};
for (const t of T) { const [p, s] = classify(t.w, t.xy); seen[p] = (seen[p] || 0) + 1; if (p !== t.pose || Math.abs(s - t.score) > 1e-9 || facesCamera(t.w, t.side, t.conf) !== t.facing) bad++; }
console.log('pose rules', T.length, 'cases,', bad, 'differ from Python', seen);
const g = new Gate(); let n = 0; for (let t = 0; t < 3; t += 1 / 30) if (g.update('three', t)[0] === 'reset') n++; console.log('reset fires', n, 'time(s) in a 3 s hold');
if (bad || n !== 1) process.exit(1);
