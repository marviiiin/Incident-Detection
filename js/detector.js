// YOLOv9t thermal vehicle detector (fine-tuned, mAP@50 0.970) running in the browser.
// Input: CLAHE-enhanced grey frame, letterboxed to the model size. Output (1, 5, N): cx, cy, w, h, score.
/* global ort */


export class Detector {
  // url: model file; iw, ih: its input width and height (multiples of 32)
  async load(url, iw, ih, onStatus) {
    this.iw = iw; this.ih = ih;
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    const providers = navigator.gpu ? ['webgpu', 'wasm'] : ['wasm'];
    for (const p of providers) {
      try {
        this.session = await ort.InferenceSession.create(url, { executionProviders: [p], graphOptimizationLevel: 'all' });
        this.provider = p;
        break;
      } catch (e) { onStatus?.(`${p} unavailable (${e.message}); trying next`); }
    }
    if (!this.session) throw new Error('could not load the model');
    this.input = this.session.inputNames[0];
    this.tensor = new Float32Array(3 * iw * ih);
    return this.provider;
  }

  // gray: Uint8Array (w*h), already CLAHE-enhanced. Returns [[x1,y1,x2,y2,score]] in frame pixels.
  async detect(gray, w, h, conf = 0.05, iouThr = 0.5) {
    const IW = this.iw, IH = this.ih;
    const r = Math.min(IW / w, IH / h), nw = Math.round(w * r), nh = Math.round(h * r);
    const px = Math.floor((IW - nw) / 2), py = Math.floor((IH - nh) / 2);
    const t = this.tensor, plane = IW * IH;
    t.fill(114 / 255);
    for (let y = 0; y < nh; y++) {
      const sy = Math.min(h - 1, Math.floor((y + 0.5) / r));
      for (let x = 0; x < nw; x++) {
        const v = gray[sy * w + Math.min(w - 1, Math.floor((x + 0.5) / r))] / 255, k = (y + py) * IW + x + px;
        t[k] = v; t[k + plane] = v; t[k + 2 * plane] = v;
      }
    }
    const out = await this.session.run({ [this.input]: new ort.Tensor('float32', t, [1, 3, IH, IW]) });
    const res = out[this.session.outputNames[0]], o = res.data, n = res.dims[2];
    const boxes = [];
    for (let i = 0; i < n; i++) {
      const s = o[4 * n + i];
      if (s < conf) continue;
      const cx = (o[i] - px) / r, cy = (o[n + i] - py) / r, bw = o[2 * n + i] / r, bh = o[3 * n + i] / r;
      boxes.push([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, s]);
    }
    return nms(boxes, iouThr);
  }
}

function nms(boxes, thr) {
  boxes.sort((a, b) => b[4] - a[4]);
  const keep = [];
  for (const b of boxes) {
    let ok = true;
    for (const k of keep) {
      const iw = Math.min(b[2], k[2]) - Math.max(b[0], k[0]), ih = Math.min(b[3], k[3]) - Math.max(b[1], k[1]);
      if (iw > 0 && ih > 0) {
        const inter = iw * ih, u = (b[2] - b[0]) * (b[3] - b[1]) + (k[2] - k[0]) * (k[3] - k[1]) - inter;
        if (inter / u > thr) { ok = false; break; }
      }
    }
    if (ok) keep.push(b);
    if (keep.length >= 300) break;
  }
  return keep;
}
