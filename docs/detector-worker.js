/* Runs the person-detection model in the background, so the camera picture on the page stays smooth.
 * The page sends a picture (ImageBitmap); this worker shrinks it, runs the model and sends back the boxes. */

importScripts('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.js');
ort.env.logLevel = 'error';   // hide a harmless note that a few steps run on the processor instead of the GPU
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
// All processor cores (up to 4) when the browser allows it; otherwise one.
const THREADS = self.crossOriginIsolated ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2)) : 1;
ort.env.wasm.numThreads = THREADS;

const IOU = 0.7;          // boxes overlapping more than this are the same person: keep the surer one
const MAX_PEOPLE = 300;
const models = {};        // "key|runOn" -> { session, engine, note, check, bytes }
const loading = {};
const bytesFor = {};      // key -> downloaded model file

// ---- loading ---------------------------------------------------------------------------------------

async function download(key, url) {
  if (bytesFor[key]) return bytesFor[key];
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download the model (${res.status})`);
  const total = Number(res.headers.get('content-length')) || 0;
  let bytes;
  if (!res.body || !total) {
    bytes = new Uint8Array(await res.arrayBuffer());
  } else {
    const reader = res.body.getReader(), parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      self.postMessage({ type: 'progress', key, value: got / total });
    }
    bytes = new Uint8Array(got);
    let at = 0;
    for (const p of parts) { bytes.set(p, at); at += p.length; }
  }
  bytesFor[key] = bytes;
  return bytes;
}

const makeSession = (bytes, ep) => ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: 'all' });

// The same made-up picture goes through the graphics chip and the processor; their answers must match.
function testInput(size) {
  const n = size * size, a = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) for (let y = 0; y < size; y++) for (let x = 0; x < size; x++)
    a[c * n + y * size + x] = 0.5 + 0.45 * Math.sin(x * 0.031 + c) * Math.cos(y * 0.047 - c);
  return new ort.Tensor('float32', a, [1, 3, size, size]);
}

async function chipGivesSameAnswers(gpu, cpu) {
  const feed = () => ({ [gpu.inputNames[0]]: testInput(320) });
  const a = (await gpu.run(feed()))[gpu.outputNames[0]], b = (await cpu.run(feed()))[cpu.outputNames[0]];
  const N = a.dims[2];
  let boxDiff = 0, scoreDiff = 0;
  for (let i = 0; i < a.data.length; i++) {
    if (!Number.isFinite(a.data[i])) return { ok: false, why: 'not-a-number results' };
    const d = Math.abs(a.data[i] - b.data[i]);
    if (i < 4 * N) boxDiff = Math.max(boxDiff, d); else scoreDiff = Math.max(scoreDiff, d);
  }
  return { ok: boxDiff < 1.5 && scoreDiff < 0.02, why: `box difference ${boxDiff.toFixed(2)} px, score difference ${scoreDiff.toFixed(3)}` };
}

async function buildModel(bytes, runOn) {
  if (runOn === 'wasm' || !navigator.gpu) {
    const note = runOn === 'wasm' ? 'processor chosen in Model settings' : 'this browser has no graphics-chip support';
    return { session: await makeSession(bytes, 'wasm'), engine: 'wasm', note, check: note };
  }
  let gpu = null;
  try { gpu = await makeSession(bytes, 'webgpu'); } catch (e) { console.warn('Graphics chip could not start', e); }
  if (!gpu) {
    const note = 'the graphics chip could not start';
    return { session: await makeSession(bytes, 'wasm'), engine: 'wasm', note, check: note };
  }
  if (runOn === 'webgpu') {
    const note = 'graphics chip chosen in Model settings (not tested)';
    return { session: gpu, engine: 'webgpu', note, check: note };
  }
  const cpu = await makeSession(bytes, 'wasm');
  let verdict;
  try { verdict = await chipGivesSameAnswers(gpu, cpu); } catch (e) { verdict = { ok: false, why: e.message || String(e) }; }
  const check = `graphics chip ${verdict.ok ? 'passed' : 'FAILED'} the test (${verdict.why})`;
  if (verdict.ok) { cpu.release && cpu.release(); return { session: gpu, engine: 'webgpu', note: 'graphics chip tested: OK', check }; }
  gpu.release && gpu.release();
  return { session: cpu, engine: 'wasm', note: 'the graphics chip gave wrong results on this device, so the processor is used', check };
}

function getModel(key, url, runOn) {
  const k = `${key}|${runOn}`;
  if (models[k]) return Promise.resolve(models[k]);
  if (!loading[k]) {
    loading[k] = (async () => {
      const m = await buildModel(await download(key, url), runOn);
      m.bytes = bytesFor[key];
      models[k] = m;
      return m;
    })().finally(() => { delete loading[k]; });
  }
  return loading[k];
}

async function run(m, feeds) {
  try {
    return await m.session.run(feeds);
  } catch (e) {
    if (m.engine === 'wasm') throw e;
    // Some phones' graphics chips can't do every step. Carry on with the processor (slower, but works).
    console.warn('Graphics chip failed, switching to the processor', e);
    m.session = await makeSession(m.bytes, 'wasm');
    m.engine = 'wasm';
    m.note = 'the graphics chip failed during use, so the processor is used';
    return await m.session.run(feeds);
  }
}

// ---- preparing the picture -------------------------------------------------------------------------

let canvas = null, ctx = null, canvasSize = 0, blankFrames = 0, otherCanvas = false;

function getCanvas(size) {
  if (!canvas || canvasSize !== size) {
    canvas = new OffscreenCanvas(size, size);
    ctx = canvas.getContext('2d', otherCanvas ? {} : { willReadFrequently: true });
    canvasSize = size;
  }
  return ctx;
}

// Shrink the picture to fit size x size with grey bars (as during training), then turn it into numbers 0-1.
function prepare(bitmap, size) {
  const w = bitmap.width, h = bitmap.height;
  const r = Math.min(size / w, size / h);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const left = Math.floor((size - nw) / 2), top = Math.floor((size - nh) / 2);
  const c = getCanvas(size);
  c.fillStyle = 'rgb(114,114,114)';
  c.fillRect(0, 0, size, size);
  c.drawImage(bitmap, left, top, nw, nh);
  const px = c.getImageData(0, 0, size, size).data;

  // Is the picture blank? Some devices hand an empty picture to one kind of canvas; then use the other kind.
  let lo = 255, hi = 0;
  const stepY = Math.max(1, nh >> 4), stepX = Math.max(1, nw >> 4);
  for (let y = top + 1; y < top + nh - 1; y += stepY) for (let x = left + 1; x < left + nw - 1; x += stepX) {
    const v = px[(y * size + x) * 4 + 1];
    if (v < lo) lo = v; if (v > hi) hi = v;
  }
  const blank = hi - lo < 4;
  blankFrames = blank ? blankFrames + 1 : 0;
  let switched = false;
  if (blankFrames >= 3 && !otherCanvas) { otherCanvas = true; canvas = null; blankFrames = 0; switched = true; }

  const n = size * size, input = new Float32Array(3 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    input[i] = px[j] / 255; input[n + i] = px[j + 1] / 255; input[2 * n + i] = px[j + 2] / 255;
  }
  return { input, r, left, top, w, h, info: blank ? 'BLANK' : `brightness ${lo}-${hi}`, switched };
}

function iou(a, b) {
  const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1), h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter);
}

// ---- finding people --------------------------------------------------------------------------------

async function detect({ key, url, runOn, bitmap, size, conf }) {
  const m = await getModel(key, url, runOn);
  const p = prepare(bitmap, size);
  bitmap.close();
  const t0 = performance.now();
  const out = await run(m, { [m.session.inputNames[0]]: new ort.Tensor('float32', p.input, [1, 3, size, size]) });
  const ms = performance.now() - t0;
  // Candidate boxes, stored as rows: centre x, centre y, width, height, then one score per kind of object.
  // Our models know only 'person'; the general model knows 80 kinds, and 'person' is the first.
  const t = out[m.session.outputNames[0]], N = t.dims[2], y = t.data;
  const found = [];
  let best = 0;
  for (let i = 0; i < N; i++) {
    const score = y[4 * N + i];
    if (score > best) best = score;
    if (score < conf) continue;
    const cx = y[i], cy = y[N + i], bw = y[2 * N + i], bh = y[3 * N + i];
    found.push({ x1: cx - bw / 2, y1: cy - bh / 2, x2: cx + bw / 2, y2: cy + bh / 2, score });
  }
  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const b of found) {
    if (kept.length >= MAX_PEOPLE) break;
    if (kept.every((k) => iou(k, b) <= IOU)) kept.push(b);
  }
  const clamp = (v, max) => Math.max(0, Math.min(max, v));
  const boxes = kept.map((b) => ({
    x1: clamp((b.x1 - p.left) / p.r, p.w), y1: clamp((b.y1 - p.top) / p.r, p.h),
    x2: clamp((b.x2 - p.left) / p.r, p.w), y2: clamp((b.y2 - p.top) / p.r, p.h), score: b.score,
  }));
  return { boxes, best, ms, engine: m.engine, note: m.note, check: m.check + (p.switched ? ' | the picture was blank, switched to the other canvas' : ''), input: p.info };
}

// ---- messages from the page ------------------------------------------------------------------------

let chain = Promise.resolve();   // one job at a time
self.onmessage = (e) => {
  const msg = e.data;
  chain = chain.then(async () => {
    try {
      if (msg.type === 'load') {
        const m = await getModel(msg.key, msg.url, msg.runOn);
        self.postMessage({ id: msg.id, ok: true, engine: m.engine, note: m.note, check: m.check, threads: THREADS });
      } else if (msg.type === 'detect') {
        self.postMessage({ id: msg.id, ok: true, threads: THREADS, ...(await detect(msg)) });
      }
    } catch (err) {
      if (msg.bitmap) try { msg.bitmap.close(); } catch { /* already closed */ }
      self.postMessage({ id: msg.id, ok: false, error: err.message || String(err) });
    }
  });
};
