import { HandLandmarker } from '@mediapipe/tasks-vision';
const raw = (b) => { const s = atob(b), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; };
let urls;
export async function create() {
  if (!urls) {
    const wasm = await new Response(new Blob([raw(WASM)]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    urls = { js: URL.createObjectURL(new Blob([LOADER], { type: 'text/javascript' })), wasm: URL.createObjectURL(new Blob([wasm], { type: 'application/wasm' })) };
  }
  return HandLandmarker.createFromOptions({ wasmLoaderPath: urls.js, wasmBinaryPath: urls.wasm }, { baseOptions: { modelAssetBuffer: raw(TASK), delegate: 'CPU' }, runningMode: 'VIDEO', numHands: 2 });
}
