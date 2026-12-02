// Sapiens2 Web: runs Meta's Sapiens2 pose (308 keypoints) and body-part
// segmentation (29 classes) models in the browser with onnxruntime-web.
// The photo never leaves the page; only the model files are downloaded.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs'
import KP from './keypoints308.js'

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'
ort.env.logLevel = 'error'

// ------------------------------------------------------------------ models
const SAPIENS_REPO = 'https://huggingface.co/WeReCooking/sapiens2-onnx/resolve/2d6b460e42ddb77c9694ca7787e9ca35e00cb9ce/'
const YOLOS_REPO = 'https://huggingface.co/Xenova/yolos-tiny/resolve/4c9a10a995f309a4183e74e0f5e9963418e7462d/'
const MODELS = {
  pose: {
    label: 'Pose, Sapiens2 0.4B',
    detail: 'fp32, 308 keypoints',
    graph: SAPIENS_REPO + 'pose/pose_0.4b_fp32.onnx',
    data: SAPIENS_REPO + 'pose/pose_0.4b_fp32.onnx.data',
    dataName: 'pose_0.4b_fp32.onnx.data',
    bytes: 3771752 + 1703149568,
  },
  seg: {
    label: 'Body parts, Sapiens2 0.4B',
    detail: 'fp16, 29 classes',
    graph: SAPIENS_REPO + 'seg/seg_0.4b_fp16.onnx',
    data: SAPIENS_REPO + 'seg/seg_0.4b_fp16.onnx.data',
    dataName: 'seg_0.4b_fp16.onnx.data',
    bytes: 3765586 + 813395582,
    needsF16: true,
  },
  det: {
    label: 'Person finder, YOLOS-tiny',
    detail: 'fp32, used before pose',
    graph: YOLOS_REPO + 'onnx/model.onnx',
    bytes: 26227993,
  },
}
const CACHE_NAME = 'sapiens2-web-models-v1'

// Input size of every Sapiens2 model: 1024 high, 768 wide. Normalization from
// the upstream configs (RGB, mean/std on the 0-255 scale).
const IN_H = 1024, IN_W = 768
const MEAN = [123.675, 116.28, 103.53]
const STD = [58.395, 57.12, 57.375]

const SEG_CLASSES = [
  ['Background', [50, 50, 50]], ['Apparel', [255, 218, 0]], ['Eyeglass', [14, 204, 182]], ['Face and neck', [128, 200, 255]],
  ['Hair', [255, 0, 109]], ['Left foot', [189, 0, 204]], ['Left hand', [255, 0, 218]], ['Left lower arm', [0, 160, 204]],
  ['Left lower leg', [0, 255, 145]], ['Left shoe', [204, 0, 131]], ['Left sock', [182, 0, 255]], ['Left upper arm', [255, 109, 0]],
  ['Left upper leg', [0, 255, 255]], ['Lower clothing', [72, 0, 255]], ['Right foot', [204, 131, 0]], ['Right hand', [255, 0, 0]],
  ['Right lower arm', [72, 255, 0]], ['Right lower leg', [189, 204, 0]], ['Right shoe', [182, 255, 0]], ['Right sock', [102, 0, 204]],
  ['Right upper arm', [32, 72, 204]], ['Right upper leg', [0, 145, 255]], ['Torso', [14, 204, 0]], ['Upper clothing', [0, 128, 72]],
  ['Lower lip', [235, 205, 119]], ['Upper lip', [115, 227, 112]], ['Lower teeth', [157, 113, 143]], ['Upper teeth', [132, 93, 50]],
  ['Tongue', [82, 21, 114]],
]

// ------------------------------------------------------------------ dom
const $ = id => document.getElementById(id)
const canvas = $('canvas')
const ctx = canvas.getContext('2d')

const state = {
  backend: null,          // 'webgpu' | 'wasm'
  f16: false,             // WebGPU adapter supports shader-f16
  image: null,            // ImageBitmap
  name: 'photo',
  task: 'pose',
  results: { pose: null, seg: null },
  sessions: {},           // task -> InferenceSession
  loading: {},            // task -> Promise<InferenceSession>
  busy: false,
}

// ------------------------------------------------------------------ setup
async function detectBackend() {
  let reason = ''
  // ?backend=wasm forces the CPU path, for testing the fallback.
  if (new URLSearchParams(location.search).get('backend') === 'wasm') reason = 'The page was opened with ?backend=wasm.'
  else if (!('gpu' in navigator)) reason = 'This browser does not expose WebGPU.'
  else {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
      if (!adapter) reason = 'WebGPU is present but no GPU adapter is available.'
      else { state.f16 = adapter.features.has('shader-f16'); state.backend = 'webgpu' }
    } catch (e) { reason = 'WebGPU failed to start: ' + e.message }
  }
  if (!state.backend) {
    state.backend = 'wasm'
    // Run inference in a worker so the page stays responsive during the long CPU run.
    ort.env.wasm.proxy = true
    showNotice('<b>WebGPU is not available.</b> ' + escapeHtml(reason) + ' The page falls back to WebAssembly on the CPU, which can take several minutes per photo, and body-part segmentation is turned off because its model needs WebGPU with 16-bit float support. Recent Chrome or Edge on a desktop or laptop give the best results.')
  } else if (!state.f16) {
    showNotice('<b>Body parts need 16-bit float support on the GPU,</b> which this adapter does not report. Pose still runs on WebGPU.')
  }
  $('backendLabel').textContent = state.backend === 'webgpu'
    ? 'Running on WebGPU' + (state.f16 ? '' : ' (no fp16)')
    : 'Running on the CPU (WebAssembly)'
}

function escapeHtml(t) {
  return String(t).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]))
}

function showNotice(html, isError) {
  const n = $('notice')
  n.innerHTML = html
  n.classList.toggle('error', !!isError)
  n.hidden = false
}

function segAvailable() { return state.backend === 'webgpu' && state.f16 }

function fmtBytes(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(2) + ' GB'
  if (n >= 1e6) return (n / 1e6).toFixed(0) + ' MB'
  return (n / 1e3).toFixed(0) + ' kB'
}

function renderModelRows() {
  const box = $('models')
  box.innerHTML = ''
  for (const key of ['pose', 'seg', 'det']) {
    const m = MODELS[key]
    const row = document.createElement('div')
    row.className = 'model'
    row.innerHTML = `<div class="row"><span class="name"></span><button type="button">Load</button></div>
      <div class="meta"></div><div class="state"></div><progress max="1" value="0" hidden></progress>`
    row.querySelector('.name').textContent = m.label
    row.querySelector('.meta').textContent = `${fmtBytes(m.bytes)} download, ${m.detail}`
    const btn = row.querySelector('button')
    btn.addEventListener('click', () => loadModel(key).catch(() => {}))
    if (key === 'seg' && !segAvailable()) { btn.disabled = true; setModelState(row, 'Needs WebGPU with fp16') }
    m.row = row
    box.appendChild(row)
  }
}

function setModelState(row, text, cls, progress) {
  const s = row.querySelector('.state')
  s.textContent = text
  s.className = 'state' + (cls ? ' ' + cls : '')
  const p = row.querySelector('progress')
  if (progress == null) p.hidden = true
  else { p.hidden = false; p.value = progress }
}

function setStatus(text, isError) {
  const s = $('status')
  s.textContent = text
  s.classList.toggle('err', !!isError)
}

// ------------------------------------------------------------------ download + cache
async function openCache() {
  try { return await caches.open(CACHE_NAME) } catch (_e) { return null }
}

const CHUNK = 32 * 1024 * 1024
const sleep = ms => new Promise(r => setTimeout(r, ms))

// Fetches bytes [start, start + CHUNK) of url, retrying with backoff. Ranged
// requests let a long download survive a dropped connection.
async function readAll(res, onPartial) {
  const parts = []
  let n = 0
  const reader = res.body.getReader()
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value)
    n += value.byteLength
    onPartial(n)
  }
  const buf = new Uint8Array(n)
  let o = 0
  for (const p of parts) { buf.set(p, o); o += p.byteLength }
  return buf
}

async function fetchRange(url, start, onPartial) {
  let last
  for (let attempt = 0; attempt < 6; attempt++) {
    try {
      const res = await fetch(url, { mode: 'cors', headers: { Range: `bytes=${start}-${start + CHUNK - 1}` } })
      if (res.status === 206) {
        const total = +(res.headers.get('content-range') || '').split('/')[1]
        return { buf: await readAll(res, onPartial), total }
      }
      if (res.status === 200 && start === 0) {
        const buf = await readAll(res, onPartial)
        return { buf, total: buf.byteLength }
      }
      last = new Error(`HTTP ${res.status}`)
      if (res.status >= 400 && res.status < 500 && res.status !== 429) break
    } catch (e) { last = e }
    await sleep(1000 * 2 ** attempt)
  }
  throw Object.assign(new Error(`Download failed for ${url.split('/').pop()}: ${last && last.message}`), { network: true })
}

// A stream of the whole file, pulled one ranged chunk at a time.
function rangeStream(url, onBytes) {
  let pos = 0, total = Infinity
  return new ReadableStream({
    async pull(ctrl) {
      const { buf, total: t } = await fetchRange(url, pos, n => onBytes(pos + n, false))
      total = t || pos + buf.byteLength
      pos += buf.byteLength
      onBytes(pos, false)
      ctrl.enqueue(buf)
      if (pos >= total || !buf.byteLength) ctrl.close()
    },
  }, { highWaterMark: 0 })
}

// Returns a Blob of the file at url, from the Cache API when present. Large
// files stay out of the JS heap: the download streams straight into Cache
// Storage and is read back as a disk-backed Blob.
async function fetchBlob(url, onBytes) {
  const cache = await openCache()
  if (cache) {
    const hit = await cache.match(url)
    if (hit) { const b = await hit.blob(); onBytes(b.size, true); return b }
    try {
      await cache.put(url, new Response(rangeStream(url, onBytes), { headers: { 'content-type': 'application/octet-stream' } }))
      const stored = await cache.match(url)
      if (stored) return await stored.blob()
    } catch (e) {
      if (e.network) throw e
      console.warn('Cache Storage refused the model file, keeping it in memory instead.', e)
    }
  }
  return await new Response(rangeStream(url, onBytes)).blob()
}

async function cachedSize() {
  const cache = await openCache()
  if (!cache) return 0
  let total = 0
  for (const req of await cache.keys()) {
    total += (await (await cache.match(req)).blob()).size
  }
  return total
}

async function refreshCacheNote() {
  const size = await cachedSize()
  $('cacheNote').textContent = size
    ? `${fmtBytes(size)} of model files stored in this browser.`
    : 'Models are stored in this browser\'s cache after the first download.'
  $('clearCacheBtn').disabled = !size
}

// ------------------------------------------------------------------ sessions
function loadModel(key) {
  if (state.sessions[key]) return Promise.resolve(state.sessions[key])
  if (state.loading[key]) return state.loading[key]
  const m = MODELS[key]
  const row = m.row
  const btn = row.querySelector('button')
  btn.disabled = true
  const p = (async () => {
    // Keep only one of the two large Sapiens2 models in memory at a time.
    if (key !== 'det') {
      const other = key === 'pose' ? 'seg' : 'pose'
      if (state.sessions[other]) {
        await state.sessions[other].release().catch(() => {})
        delete state.sessions[other]
        setModelState(MODELS[other].row, 'Unloaded to free memory. Cached on disk.')
        MODELS[other].row.querySelector('button').disabled = other === 'seg' && !segAvailable()
      }
    }
    const t0 = performance.now()
    let graphBytes = 0, dataBytes = 0, fromCache = true
    const total = m.bytes
    const report = () => {
      const got = graphBytes + dataBytes
      setModelState(row, `${fromCache ? 'Reading from cache' : 'Downloading'} ${fmtBytes(got)} of ${fmtBytes(total)}`, '', got / total)
    }
    const graphBlob = await fetchBlob(m.graph, (n, cached) => { graphBytes = n; fromCache = fromCache && cached; report() })
    let dataBlob = null
    if (m.data) dataBlob = await fetchBlob(m.data, (n, cached) => { dataBytes = n; fromCache = fromCache && cached; report() })
    refreshCacheNote()
    setModelState(row, 'Preparing the model on the ' + (state.backend === 'webgpu' ? 'GPU' : 'CPU') + '…', '', null)
    const graph = new Uint8Array(await graphBlob.arrayBuffer())
    const options = {
      executionProviders: [key === 'det' ? 'wasm' : state.backend],
      graphOptimizationLevel: 'all',
      logSeverityLevel: 3, // errors only; ORT warns about CPU-assigned shape ops, which is expected
    }
    let dataUrl = null
    if (dataBlob) {
      dataUrl = URL.createObjectURL(dataBlob)
      options.externalData = [{ path: m.dataName, data: dataUrl }]
    }
    try {
      const session = await ort.InferenceSession.create(graph, options)
      state.sessions[key] = session
      setModelState(row, `Ready (${((performance.now() - t0) / 1000).toFixed(1)} s to load)`, 'ok')
      return session
    } finally {
      if (dataUrl) URL.revokeObjectURL(dataUrl)
    }
  })()
  state.loading[key] = p
  p.catch(e => {
    console.error(e)
    setModelState(row, 'Failed: ' + (e.message || e), 'err')
    btn.disabled = false
  }).finally(() => { delete state.loading[key]; updateButtons() })
  return p
}

// ------------------------------------------------------------------ image input
async function setImage(blob, name) {
  let bmp
  try { bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' }) } catch (_e) {
    setStatus('That file is not an image this browser can read.', true)
    return
  }
  if (state.image) state.image.close()
  state.image = bmp
  state.name = (name || 'photo').replace(/\.[^.]+$/, '')
  state.results = { pose: null, seg: null }
  $('drop').classList.add('small')
  $('empty').hidden = true
  canvas.hidden = false
  renderLegend()
  render()
  setStatus(`${bmp.width} x ${bmp.height} px`)
  updateButtons()
}

function updateButtons() {
  const canRun = !!state.image && !state.busy && (state.task === 'pose' || segAvailable())
  $('runBtn').disabled = !canRun
  $('downloadBtn').disabled = !state.image || state.busy
}

// ------------------------------------------------------------------ preprocessing
// Draws the region (sx, sy, sw, sh) of the image into a 768 x 1024 canvas and
// returns a normalized NCHW float tensor. Pixels outside the image stay black,
// like cv2.warpAffine in the upstream pipeline.
function toTensor(sx, sy, sw, sh, mirror) {
  const c = new OffscreenCanvas(IN_W, IN_H)
  const g = c.getContext('2d', { willReadFrequently: true })
  g.fillStyle = '#000'
  g.fillRect(0, 0, IN_W, IN_H)
  g.imageSmoothingQuality = 'high'
  if (mirror) { g.translate(IN_W, 0); g.scale(-1, 1) }
  g.drawImage(state.image, sx, sy, sw, sh, 0, 0, IN_W, IN_H)
  const px = g.getImageData(0, 0, IN_W, IN_H).data
  const n = IN_W * IN_H
  const out = new Float32Array(3 * n)
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[i] = (px[j] - MEAN[0]) / STD[0]
    out[n + i] = (px[j + 1] - MEAN[1]) / STD[1]
    out[2 * n + i] = (px[j + 2] - MEAN[2]) / STD[2]
  }
  return new ort.Tensor('float32', out, [1, 3, IN_H, IN_W])
}

// ------------------------------------------------------------------ person finder
async function findPeople() {
  const session = await loadModel('det')
  const { width: W, height: H } = state.image
  // YOLOS preprocessing: shortest edge 512 (rounded to the 16 px patch grid), ImageNet mean/std.
  const s = 512 / Math.min(W, H)
  const w = Math.max(16, Math.round(W * s / 16) * 16), h = Math.max(16, Math.round(H * s / 16) * 16)
  const c = new OffscreenCanvas(w, h)
  const g = c.getContext('2d', { willReadFrequently: true })
  g.drawImage(state.image, 0, 0, w, h)
  const px = g.getImageData(0, 0, w, h).data
  const n = w * h, data = new Float32Array(3 * n)
  const m = [0.485, 0.456, 0.406], sd = [0.229, 0.224, 0.225]
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    data[i] = (px[j] / 255 - m[0]) / sd[0]
    data[n + i] = (px[j + 1] / 255 - m[1]) / sd[1]
    data[2 * n + i] = (px[j + 2] / 255 - m[2]) / sd[2]
  }
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', data, [1, 3, h, w]) })
  const logits = out.logits, boxes = out.pred_boxes
  const [, Q, C] = logits.dims
  const L = logits.data, B = boxes.data
  const found = []
  for (let q = 0; q < Q; q++) {
    let max = -Infinity
    for (let k = 0; k < C; k++) max = Math.max(max, L[q * C + k])
    let sum = 0
    for (let k = 0; k < C; k++) sum += Math.exp(L[q * C + k] - max)
    const p = Math.exp(L[q * C + 1] - max) / sum // COCO class 1 = person
    if (p < 0.5) continue
    const [cx, cy, bw, bh] = [B[q * 4], B[q * 4 + 1], B[q * 4 + 2], B[q * 4 + 3]]
    found.push({ score: p, x1: (cx - bw / 2) * W, y1: (cy - bh / 2) * H, x2: (cx + bw / 2) * W, y2: (cy + bh / 2) * H })
  }
  found.sort((a, b) => b.score - a.score)
  const kept = []
  for (const b of found) if (kept.every(k => iou(k, b) < 0.6)) kept.push(b)
  // Ignore tiny boxes: a person under 4% of the photo height gives a blurry crop.
  return kept.filter(b => b.y2 - b.y1 > 0.04 * H).slice(0, 6)
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1))
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1))
  const inter = ix * iy
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter)
}

// ------------------------------------------------------------------ pose
// Top-down pose: each person box is padded by 1.25, widened to a 3:4 aspect,
// cropped to 768 x 1024, and decoded from 192 x 256 heatmaps with the UDP
// codec and DARK refinement used upstream.
async function runPose(onStep) {
  const session = await loadModel('pose')
  const { width: W, height: H } = state.image
  let boxes = []
  if ($('detect').checked) {
    onStep('Finding people…')
    boxes = await findPeople()
  }
  const wholeImage = !boxes.length
  if (wholeImage) boxes = [{ x1: 0, y1: 0, x2: W - 1, y2: H - 1, score: 1 }]
  const flip = $('flip').checked
  const persons = []
  for (let i = 0; i < boxes.length; i++) {
    onStep(`Estimating pose for person ${i + 1} of ${boxes.length}…`)
    const b = boxes[i]
    const cx = (b.x1 + b.x2) / 2, cy = (b.y1 + b.y2) / 2
    let sw = (b.x2 - b.x1) * 1.25, sh = (b.y2 - b.y1) * 1.25
    const aspect = IN_W / IN_H
    if (sw > sh * aspect) sh = sw / aspect; else sw = sh * aspect
    const sx = cx - sw / 2, sy = cy - sh / 2
    const inputName = session.inputNames[0], outputName = session.outputNames[0]
    const r = await session.run({ [inputName]: toTensor(sx, sy, sw, sh, false) })
    const heat = r[outputName]
    const [, K, hh, hw] = heat.dims
    let hm = heat.data
    if (flip) {
      const rf = await session.run({ [inputName]: toTensor(sx, sy, sw, sh, true) })
      const hf = rf[outputName].data
      const avg = new Float32Array(hm.length)
      const plane = hh * hw
      for (let k = 0; k < K; k++) {
        const src = KP.flip[k] * plane, dst = k * plane
        for (let y = 0; y < hh; y++) {
          const row = y * hw
          for (let x = 0; x < hw; x++) avg[dst + row + x] = (hm[dst + row + x] + hf[src + row + (hw - 1 - x)]) / 2
        }
      }
      hm = avg
    }
    const { xs, ys, scores } = decodeHeatmaps(hm, K, hh, hw)
    const pts = new Float32Array(K * 2)
    for (let k = 0; k < K; k++) {
      pts[2 * k] = xs[k] / (hw - 1) * sw + sx
      pts[2 * k + 1] = ys[k] / (hh - 1) * sh + sy
    }
    persons.push({ box: b, points: pts, scores })
  }
  return { persons, wholeImage }
}

// Gaussian kernel used by cv2.GaussianBlur with ksize 11 and sigma 0 (sigma = 2).
const BLUR_K = 11, BLUR_R = 5
const BLUR_W = (() => {
  const sigma = 0.3 * ((BLUR_K - 1) * 0.5 - 1) + 0.8
  const w = []
  let s = 0
  for (let i = -BLUR_R; i <= BLUR_R; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); w.push(v); s += v }
  return w.map(v => v / s)
})()

function decodeHeatmaps(hm, K, H, W) {
  const xs = new Float32Array(K), ys = new Float32Array(K), scores = new Float32Array(K)
  const plane = H * W
  for (let k = 0; k < K; k++) {
    const off = k * plane
    let best = 0, bv = -Infinity
    for (let i = 0; i < plane; i++) { const v = hm[off + i]; if (v > bv) { bv = v; best = i } }
    const px = best % W, py = (best - px) / W
    scores[k] = bv
    // Blurred, log-scaled values in the 5 x 5 neighborhood (edge-clamped), as
    // in refine_keypoints_dark_udp. Only the local values are needed.
    const at = (x, y) => {
      x = Math.min(W - 1, Math.max(0, x)); y = Math.min(H - 1, Math.max(0, y))
      let s = 0
      for (let dy = -BLUR_R; dy <= BLUR_R; dy++) {
        const yy = y + dy
        if (yy < 0 || yy >= H) continue
        let row = 0
        for (let dx = -BLUR_R; dx <= BLUR_R; dx++) {
          const xx = x + dx
          if (xx < 0 || xx >= W) continue
          row += BLUR_W[dx + BLUR_R] * hm[off + yy * W + xx]
        }
        s += BLUR_W[dy + BLUR_R] * row
      }
      return Math.log(Math.min(50, Math.max(1e-3, s)))
    }
    const i0 = at(px, py)
    const ix1 = at(px + 1, py), ix1_ = at(px - 1, py)
    const iy1 = at(px, py + 1), iy1_ = at(px, py - 1)
    const ix1y1 = at(px + 1, py + 1), ix1_y1_ = at(px - 1, py - 1)
    const dx = 0.5 * (ix1 - ix1_), dy = 0.5 * (iy1 - iy1_)
    const dxx = ix1 - 2 * i0 + ix1_, dyy = iy1 - 2 * i0 + iy1_
    const dxy = 0.5 * (ix1y1 - ix1 - iy1 + i0 + i0 - ix1_ - iy1_ + ix1_y1_)
    const eps = 1.1920929e-7
    const a = dxx + eps, b = dxy, c = dxy, d = dyy + eps
    const det = a * d - b * c
    let ox = 0, oy = 0
    if (Math.abs(det) > 1e-12) {
      ox = (d * dx - b * dy) / det
      oy = (-c * dx + a * dy) / det
    }
    // Keep the refinement inside the pixel; flat or noisy peaks can push it far away.
    xs[k] = px - Math.max(-1, Math.min(1, ox))
    ys[k] = py - Math.max(-1, Math.min(1, oy))
  }
  return { xs, ys, scores }
}

// ------------------------------------------------------------------ segmentation
// Upstream test pipeline resizes the whole photo to 768 x 1024 without keeping
// the aspect ratio; the class map is stretched back the same way.
async function runSeg(onStep) {
  const session = await loadModel('seg')
  const { width: W, height: H } = state.image
  onStep('Labeling body parts…')
  const r = await session.run({ [session.inputNames[0]]: toTensor(0, 0, W, H, false) })
  const out = r[session.outputNames[0]]
  const [, C, h, w] = out.dims
  const L = out.data
  const n = h * w
  const labels = new Uint8Array(n)
  const best = new Float32Array(L.subarray(0, n))
  for (let c = 1; c < C; c++) {
    const off = c * n
    for (let i = 0; i < n; i++) { const v = L[off + i]; if (v > best[i]) { best[i] = v; labels[i] = c } }
  }
  const counts = new Array(C).fill(0)
  for (let i = 0; i < n; i++) counts[labels[i]]++
  return { labels, w, h, counts }
}

// ------------------------------------------------------------------ run
async function run() {
  if (!state.image || state.busy) return
  const task = state.task
  if (task === 'seg' && !segAvailable()) return
  state.busy = true
  updateButtons()
  const t0 = performance.now()
  try {
    if (!state.sessions[task]) setStatus('Loading the model. The first time, this downloads ' + fmtBytes(MODELS[task].bytes) + '.')
    const onStep = t => setStatus(t)
    let tRun = 0
    if (task === 'pose') {
      await loadModel('pose')
      if ($('detect').checked) await loadModel('det')
      tRun = performance.now()
      state.results.pose = await runPose(onStep)
    } else {
      await loadModel('seg')
      tRun = performance.now()
      state.results.seg = await runSeg(onStep)
    }
    const secs = ((performance.now() - tRun) / 1000).toFixed(1)
    render()
    renderLegend()
    if (task === 'pose') {
      const { persons, wholeImage } = state.results.pose
      const thr = +$('threshold').value
      const shown = persons.map(p => p.scores.filter(s => s >= thr).length)
      setStatus(`${persons.length} ${persons.length === 1 ? 'person' : 'people'}${wholeImage ? ' (whole photo used as one box)' : ''}, ${shown.join(' + ')} of 308 keypoints above ${thr.toFixed(2)}. Inference ${secs} s.`)
    } else {
      setStatus(`Body parts labeled. Inference ${secs} s.`)
    }
    return { task, seconds: (performance.now() - t0) / 1000 }
  } catch (e) {
    console.error(e)
    setStatus('Something went wrong: ' + (e.message || e), true)
    throw e
  } finally {
    state.busy = false
    updateButtons()
  }
}

// ------------------------------------------------------------------ drawing
function render() {
  if (!state.image) return
  const { width: W, height: H } = state.image
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H }
  ctx.globalAlpha = 1
  ctx.drawImage(state.image, 0, 0)
  if (state.task === 'pose' && state.results.pose) drawPose(state.results.pose)
  if (state.task === 'seg' && state.results.seg) drawSeg(state.results.seg)
}

const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`

function drawPose({ persons, wholeImage }) {
  const { width: W, height: H } = state.image
  const short = Math.min(W, H)
  const radius = Math.max(2, short / 300)
  const thick = Math.max(1.5, short / 350)
  const thr = +$('threshold').value
  ctx.lineCap = 'round'
  for (const p of persons) {
    if ($('boxes').checked && !wholeImage) {
      ctx.strokeStyle = '#F26822'
      ctx.lineWidth = Math.max(2, short / 400)
      ctx.strokeRect(p.box.x1, p.box.y1, p.box.x2 - p.box.x1, p.box.y2 - p.box.y1)
    }
    const P = p.points, S = p.scores
    ctx.lineWidth = thick
    KP.links.forEach(([a, b], i) => {
      if (S[a] < thr || S[b] < thr) return
      ctx.strokeStyle = rgb(KP.linkColors[i])
      ctx.beginPath()
      ctx.moveTo(P[2 * a], P[2 * a + 1])
      ctx.lineTo(P[2 * b], P[2 * b + 1])
      ctx.stroke()
    })
    for (let k = 0; k < S.length; k++) {
      if (S[k] < thr) continue
      ctx.fillStyle = rgb(KP.colors[k])
      ctx.beginPath()
      ctx.arc(P[2 * k], P[2 * k + 1], radius, 0, Math.PI * 2)
      ctx.fill()
    }
  }
}

function drawSeg({ labels, w, h }) {
  const mask = new OffscreenCanvas(w, h)
  const g = mask.getContext('2d')
  const img = g.createImageData(w, h)
  const d = img.data
  for (let i = 0; i < labels.length; i++) {
    const c = labels[i]
    if (c === 0) continue
    const col = SEG_CLASSES[c][1]
    d[4 * i] = col[0]; d[4 * i + 1] = col[1]; d[4 * i + 2] = col[2]; d[4 * i + 3] = 255
  }
  g.putImageData(img, 0, 0)
  ctx.save()
  ctx.globalAlpha = +$('opacity').value
  ctx.imageSmoothingEnabled = false
  ctx.drawImage(mask, 0, 0, canvas.width, canvas.height)
  ctx.restore()
}

function renderLegend() {
  const box = $('legend')
  const r = state.results.seg
  if (!r) { box.innerHTML = '<span class="small">Run the model to see the parts it found.</span>'; return }
  box.innerHTML = ''
  const person = r.counts.reduce((a, b, i) => a + (i ? b : 0), 0) || 1
  r.counts.map((n, i) => [i, n]).filter(([i, n]) => i && n).sort((a, b) => b[1] - a[1]).forEach(([i, n]) => {
    const row = document.createElement('div')
    row.className = 'row'
    row.innerHTML = '<i></i><span class="what"></span><em></em>'
    row.querySelector('i').style.background = rgb(SEG_CLASSES[i][1])
    row.querySelector('.what').textContent = SEG_CLASSES[i][0]
    const pct = 100 * n / person
    row.querySelector('em').textContent = pct < 0.1 ? '<0.1%' : pct.toFixed(1) + '%'
    box.appendChild(row)
  })
  if (!box.children.length) box.innerHTML = '<span class="small">No person found in this photo.</span>'
}

function download() {
  if (!state.image) return
  canvas.toBlob(blob => {
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `${state.name}-sapiens2-${state.task === 'pose' ? 'pose' : 'parts'}.png`
    document.body.appendChild(a)
    a.click()
    a.remove()
    setTimeout(() => URL.revokeObjectURL(a.href), 10000)
  }, 'image/png')
}

// ------------------------------------------------------------------ camera
let stream = null
async function openCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 } }, audio: false })
  } catch (e) {
    setStatus('The camera is not available: ' + e.message, true)
    return
  }
  const v = $('video')
  v.srcObject = stream
  await v.play()
  $('camera').hidden = false
}
function closeCamera() {
  if (stream) stream.getTracks().forEach(t => t.stop())
  stream = null
  $('camera').hidden = true
}
function capture() {
  const v = $('video')
  const c = document.createElement('canvas')
  c.width = v.videoWidth; c.height = v.videoHeight
  c.getContext('2d').drawImage(v, 0, 0)
  closeCamera()
  c.toBlob(b => setImage(b, 'camera').then(() => run().catch(() => {})), 'image/png')
}

// ------------------------------------------------------------------ events
function setTask(task) {
  state.task = task
  $(task === 'pose' ? 'taskPose' : 'taskSeg').checked = true
  $('poseOptions').hidden = task !== 'pose'
  $('segOptions').hidden = task !== 'seg'
  render()
  updateButtons()
  if (task === 'seg' && !segAvailable()) setStatus('Body parts need WebGPU with fp16 support, which this browser does not offer.', true)
  else if (state.image && !state.results[task]) {
    if (state.sessions[task]) run().catch(() => {})
    else setStatus('Press Run to load the ' + (task === 'pose' ? 'pose' : 'body-part') + ' model and analyze this photo.')
  }
}

async function onFile(file) {
  if (!file) return
  await setImage(file, file.name)
  if (state.sessions[state.task]) run().catch(() => {})
  else setStatus(`${state.image.width} x ${state.image.height} px. Press Run to load the model and analyze the photo.`)
}

function wire() {
  const drop = $('drop'), input = $('file')
  input.addEventListener('change', () => { onFile(input.files[0]); input.value = '' })
  drop.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click() } })
  for (const t of ['dragenter', 'dragover']) drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over') })
  for (const t of ['dragleave', 'drop']) drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('over') })
  drop.addEventListener('drop', e => onFile([...e.dataTransfer.files].find(f => f.type.startsWith('image/'))))
  document.addEventListener('paste', e => {
    const item = [...(e.clipboardData?.items || [])].find(i => i.type.startsWith('image/'))
    if (item) onFile(item.getAsFile())
  })
  document.querySelectorAll('input[name=task]').forEach(r => r.addEventListener('change', () => setTask(r.value)))
  $('runBtn').addEventListener('click', () => run().catch(() => {}))
  $('downloadBtn').addEventListener('click', download)
  $('threshold').addEventListener('input', () => { $('thresholdValue').textContent = (+$('threshold').value).toFixed(2); render() })
  $('boxes').addEventListener('change', render)
  $('opacity').addEventListener('input', render)
  $('cameraBtn').addEventListener('click', openCamera)
  $('closeCameraBtn').addEventListener('click', closeCamera)
  $('captureBtn').addEventListener('click', capture)
  if (!navigator.mediaDevices?.getUserMedia) $('cameraBtn').hidden = true
  $('clearCacheBtn').addEventListener('click', async () => {
    try { await caches.delete(CACHE_NAME) } catch (_e) { /* no cache storage */ }
    refreshCacheNote()
  })
}

// Small hook for automated tests and the console:
//   await sapiens2Web.run(fileOrBlob, { task: 'pose' | 'seg' })
window.sapiens2Web = {
  state, ort,
  async run(blob, opts = {}) {
    if (opts.task) setTask(opts.task)
    await setImage(blob, blob.name || 'photo')
    await run()
    const r = state.results[state.task]
    if (state.task === 'pose') {
      return {
        task: 'pose', backend: state.backend,
        persons: r.persons.map(p => ({ box: p.box, points: Array.from(p.points), scores: Array.from(p.scores) })),
        wholeImage: r.wholeImage,
      }
    }
    return { task: 'seg', backend: state.backend, counts: r.counts }
  },
  loadModel,
}

await detectBackend()
renderModelRows()
wire()
refreshCacheNote()
updateButtons()
