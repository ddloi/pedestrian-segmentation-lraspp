/* Giao diện demo phân đoạn người đi bộ: gọi /api/predict, rồi tự áp ngưỡng, màu và độ đậm trên canvas. */
"use strict";

(() => {
  const $ = (s, root = document) => root.querySelector(s);
  const $$ = (s, root = document) => Array.from(root.querySelectorAll(s));
  const motionOK = () => !matchMedia("(prefers-reduced-motion: reduce)").matches;
  const nf = {};
  const fmt = (x, d) => (nf[d] ||= new Intl.NumberFormat("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d })).format(x);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const PAGE = 9;
  const MAX_FILE = 15 * 1024 * 1024;
  const ERR = { tp: [19, 207, 112], fp: [217, 48, 44], fn: [42, 132, 180] };   // đúng / thừa / thiếu

  const state = {
    thr: 0.5, color: "#ffe500", alpha: 0.5, view: "split",
    items: [], hint: null, page: 0, source: null, pending: null, result: null, seq: 0, frame: 0,
  };
  const el = {
    stage: $("#stage"), src: $("#cv-src"), out: $("#cv-out"), msg: $("#stage-msg"), legend: $("#legend"),
    outTag: $("#out-tag"), source: $("#source"), download: $("#download"), file: $("#file"), drop: $("#drop"),
    gallery: $("#gallery"), note: $("#gallery-note"), pager: $("#pager"),
    pagerNum: $("#pager-num"), ticks: $("#pager-ticks"), thr: $("#thr"), thrOut: $("#thr-out"),
    alpha: $("#alpha"), alphaOut: $("#alpha-out"), custom: $("#color-custom"), swCustom: $("#sw-custom"),
    errView: $('input[name="view"][value="err"]'),
    stat: { infer: $("#s-infer"), fps: $("#s-fps"), cov: $("#s-cov"), iou: $("#s-iou"), total: $("#s-total") },
  };

  /* ------------------------------------------------------------------ màu */
  const hexRgb = (h) => { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
  const LUT = (() => {     // bản đồ xác suất: tối → xanh dữ liệu → vàng hệ thống
    const stops = [[0, [21, 22, 24]], [0.5, [42, 132, 180]], [1, [255, 229, 0]]];
    const lut = new Uint8ClampedArray(256 * 3);
    for (let v = 0; v < 256; v++) {
      const t = v / 255, k = t < 0.5 ? 0 : 1, [t0, a] = stops[k], [t1, b] = stops[k + 1], u = (t - t0) / (t1 - t0);
      for (let c = 0; c < 3; c++) lut[v * 3 + c] = a[c] + (b[c] - a[c]) * u;
    }
    return lut;
  })();

  /* ------------------------------------------------------------------ vẽ kết quả */
  function render() {
    const r = state.result;
    if (!r) return;
    const { src, prob, gt } = r, out = r.outImage.data, n = r.w * r.h;
    const t = state.thr * 255, a = state.alpha, b = 1 - a, [cr, cg, cb] = hexRgb(state.color);
    const view = state.view === "err" && !gt ? "split" : state.view;
    let fg = 0, tp = 0, fp = 0, fn = 0;
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      const p = prob[i] > t;                 // giống bản cũ: xác suất lớn hơn ngưỡng là người đi bộ
      const g = gt ? gt[i] > 127 : false;
      if (p) fg++;
      if (gt) { if (p && g) tp++; else if (p) fp++; else if (g) fn++; }
      if (view === "prob") {
        const k = prob[i] * 3;
        out[j] = LUT[k]; out[j + 1] = LUT[k + 1]; out[j + 2] = LUT[k + 2];
      } else if (view === "err") {
        const c = p && g ? ERR.tp : p ? ERR.fp : g ? ERR.fn : null;
        if (c) {
          out[j] = src[j] * b + c[0] * a; out[j + 1] = src[j + 1] * b + c[1] * a; out[j + 2] = src[j + 2] * b + c[2] * a;
        } else {                             // nền làm nhạt để vùng sai nổi lên
          out[j] = src[j] * 0.4 + 153; out[j + 1] = src[j + 1] * 0.4 + 153; out[j + 2] = src[j + 2] * 0.4 + 153;
        }
      } else if (p) {
        out[j] = src[j] * b + cr * a; out[j + 1] = src[j + 1] * b + cg * a; out[j + 2] = src[j + 2] * b + cb * a;
      } else {
        out[j] = src[j]; out[j + 1] = src[j + 1]; out[j + 2] = src[j + 2];
      }
      out[j + 3] = 255;
    }
    el.out.getContext("2d").putImageData(r.outImage, 0, 0);
    const iou = gt && tp + fp + fn > 0 ? tp / (tp + fp + fn) : null;
    setNum(el.stat.cov, (fg / n) * 100, 1, false);
    setNum(el.stat.iou, iou, 2, false);
    renderLegend(view, { tp: tp / n, fp: fp / n, fn: fn / n });
  }

  function schedule() {
    cancelAnimationFrame(state.frame);
    state.frame = requestAnimationFrame(render);
  }

  function renderLegend(view, share) {
    const thr = fmt(state.thr, 2);
    const tags = { split: "Kết quả", overlay: "Kết quả", prob: "Bản đồ xác suất", err: "So với nhãn gốc" };
    el.outTag.textContent = tags[view];
    if (view === "prob") {
      el.legend.innerHTML = `<span class="ramp"><span>0</span><span class="ramp-bar"><span class="ramp-mark" style="--t:${state.thr * 100}%"></span></span><span>1</span></span>
        <span>Vạch đen là ngưỡng hiện tại (<b>${thr}</b>); vùng càng vàng, mô hình càng chắc chắn đó là người.</span>`;
    } else if (view === "err") {
      const k = (name, rgb, v) => `<span class="key"><i style="--c:rgb(${rgb})"></i>${name} <b>${fmt(v * 100, 1)}%</b></span>`;
      el.legend.innerHTML = k("Đúng", ERR.tp, share.tp) + k("Thừa (nền bị tô)", ERR.fp, share.fp) + k("Thiếu (người bị bỏ sót)", ERR.fn, share.fn)
        + `<span>tính theo diện tích ảnh, ngưỡng <b>${thr}</b></span>`;
    } else {
      el.legend.innerHTML = `<span class="key"><i style="--c:${esc(state.color)}"></i>Điểm ảnh có xác suất người đi bộ lớn hơn <b>${thr}</b></span>`;
    }
  }

  /* ------------------------------------------------------------------ số liệu */
  function setNum(node, value, digits, animate = true) {
    if (value == null || !Number.isFinite(value)) { node.textContent = "—"; node.dataset.v = ""; return; }
    const from = parseFloat(node.dataset.v);
    node.dataset.v = value;
    if (!animate || !motionOK() || !Number.isFinite(from)) { node.textContent = fmt(value, digits); return; }
    const t0 = performance.now(), dur = 450;
    const step = (now) => {
      const k = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - k, 4);
      node.textContent = fmt(from + (value - from) * e, digits);
      if (k < 1 && node.dataset.v === String(value)) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  function updateSource() {
    const r = state.result;
    const parts = [`<b>${esc(r.name)}</b>`, `${r.w} × ${r.h} px`, "ONNX Runtime"];
    if (r.iou_eval != null) parts.push(`IoU đánh giá ${fmt(r.iou_eval, 2)}`);
    el.source.innerHTML = parts.join(" · ");
  }

  /* ------------------------------------------------------------------ gọi mô hình */
  const loadImage = (url) => new Promise((ok, fail) => {
    const im = new Image();
    im.onload = () => ok(im);
    im.onerror = () => fail(new Error("Trình duyệt không giải mã được ảnh trả về."));
    im.src = url;
  });

  function pixels(img, w, h) {
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(img, 0, 0, w, h);
    return g.getImageData(0, 0, w, h).data;
  }

  function channel(rgba) {      // ảnh xám: lấy kênh đỏ
    const out = new Uint8Array(rgba.length / 4);
    for (let i = 0; i < out.length; i++) out[i] = rgba[i * 4];
    return out;
  }

  async function analyze(source) {
    const seq = ++state.seq;
    state.pending = source;
    el.stage.setAttribute("aria-busy", "true");
    el.download.disabled = true;
    el.msg.hidden = true;
    el.source.textContent = "Đang chạy mô hình…";
    markThumbs();
    const t0 = performance.now();
    try {
      const body = source.kind === "sample"
        ? { sample: source.id }
        : { image: source.dataUrl, name: source.name };
      let res;
      try {
        res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      } catch {
        throw Object.assign(new Error("Không kết nối được máy chủ. Hãy kiểm tra cửa sổ terminal đang chạy python app.py."), { retry: true });
      }
      const data = await res.json().catch(() => ({ error: `Máy chủ trả về dữ liệu không hợp lệ (mã ${res.status}).` }));
      if (!res.ok) throw Object.assign(new Error(data.error || `Máy chủ báo lỗi (mã ${res.status}).`), { retry: res.status >= 500 });
      const [img, prob, gt] = await Promise.all([loadImage(data.image), loadImage(data.prob), data.gt ? loadImage(data.gt) : null]);
      if (seq !== state.seq) return;                  // đã có yêu cầu mới hơn
      state.source = source;
      const w = data.width, h = data.height;
      el.src.width = el.out.width = w;
      el.src.height = el.out.height = h;
      el.src.getContext("2d").drawImage(img, 0, 0, w, h);
      state.result = {
        ...data, w, h, src: pixels(img, w, h), prob: channel(pixels(prob, w, h)),
        gt: gt ? channel(pixels(gt, w, h)) : null, outImage: el.out.getContext("2d").createImageData(w, h),
      };
      el.errView.disabled = !gt;
      if (!gt && state.view === "err") setView("split");
      fitStage();
      render();
      if (motionOK()) { el.out.classList.remove("is-reveal"); void el.out.offsetWidth; el.out.classList.add("is-reveal"); }
      updateSource();
      setNum(el.stat.infer, data.infer_ms, 1);
      setNum(el.stat.fps, 1000 / data.infer_ms, 0);
      setNum(el.stat.total, performance.now() - t0, 0);
      el.download.disabled = false;
    } catch (e) {
      if (seq !== state.seq) return;
      showError(e.message || String(e), e.retry ? source : null);
    } finally {
      if (seq === state.seq) { state.pending = null; el.stage.setAttribute("aria-busy", "false"); markThumbs(); }
    }
  }

  function showError(text, retrySource) {
    el.msg.hidden = false;
    el.msg.innerHTML = `<svg class="ico" aria-hidden="true"><use href="#i-alert"/></svg><p></p><div class="actions"></div>`;
    $("p", el.msg).textContent = text;
    const actions = $(".actions", el.msg);
    if (retrySource) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "btn btn-dark btn-sm"; b.textContent = "Thử lại";
      b.addEventListener("click", () => analyze(retrySource));
      actions.append(b);
    }
    if (state.result) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "btn btn-ghost btn-sm"; b.textContent = "Đóng, giữ kết quả trước";
      b.addEventListener("click", () => { el.msg.hidden = true; updateSource(); });
      actions.append(b);
      el.source.textContent = "Không phân tích được ảnh mới";
    } else {
      el.source.textContent = "Chưa có kết quả";
    }
  }

  /* ------------------------------------------------------------------ thư viện ảnh mẫu */
  function renderGallery() {
    const pages = Math.max(1, Math.ceil(state.items.length / PAGE));
    state.page = Math.min(state.page, pages - 1);
    const items = state.items.slice(state.page * PAGE, (state.page + 1) * PAGE);
    el.gallery.innerHTML = items.map((it) => {
      const label = it.iou != null ? `${it.label}, IoU khi đánh giá ${fmt(it.iou, 2)}` : it.label;
      return `<button type="button" class="thumb" data-id="${esc(it.id)}" aria-pressed="false" aria-label="${esc(label)}">
        <img src="/api/thumb/${encodeURIComponent(it.id)}" alt="" width="240" height="180">
        ${it.iou != null ? `<span class="thumb-iou" aria-hidden="true">${fmt(it.iou, 2)}</span>` : ""}</button>`;
    }).join("");
    el.note.textContent = state.hint || "";
    el.pager.hidden = pages <= 1;
    el.pagerNum.textContent = `${state.page + 1}/${pages}`;
    el.pagerNum.setAttribute("aria-label", `Trang ${state.page + 1} trên ${pages}`);
    el.ticks.innerHTML = Array.from({ length: pages }, (_, i) => `<i${i === state.page ? ' class="is-on"' : ""}></i>`).join("");
    $$(".pager-btn", el.pager).forEach((b) => { b.disabled = (b.dataset.dir < 0 && state.page === 0) || (b.dataset.dir > 0 && state.page >= pages - 1); });
    markThumbs();
  }

  function markThumbs() {
    const s = state.pending || state.source;
    const id = s && s.kind === "sample" ? s.id : null;
    $$(".thumb", el.gallery).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
  }

  async function loadSamples() {
    try {
      const data = await (await fetch("/api/samples")).json();
      state.items = data.items;
      state.hint = data.hint;
    } catch {
      el.stage.setAttribute("aria-busy", "false");
      showError("Không tải được danh sách ảnh mẫu. Hãy kiểm tra máy chủ python app.py.", null);
      return;
    }
    renderGallery();
    if (state.items.length) analyze({ kind: "sample", id: state.items[0].id });
    else showEmpty();
  }

  function showEmpty() {        // chưa có dữ liệu Penn-Fudan: mời người dùng tải ảnh của mình
    el.stage.setAttribute("aria-busy", "false");
    el.source.textContent = "Chưa có ảnh";
    el.msg.hidden = false;
    el.msg.innerHTML = `<svg class="ico ico-muted" aria-hidden="true"><use href="#i-image"/></svg>
      <p>Chưa có ảnh mẫu vì thư mục data/ chưa có tập Penn-Fudan. Hãy tải một ảnh có người đi bộ lên để bắt đầu.</p>
      <div class="actions"><button type="button" class="btn btn-dark btn-sm" data-upload>Tải ảnh lên</button></div>`;
    $("[data-upload]", el.msg).addEventListener("click", () => el.file.click());
  }

  /* ------------------------------------------------------------------ tải ảnh lên */
  function pickFile(file, scroll) {
    if (!file) return;
    const typeOK = /^image\/(png|jpeg|webp)$/.test(file.type) || (!file.type && /\.(jpe?g|png|webp)$/i.test(file.name));
    if (!typeOK) return showError("Tệp này không phải ảnh JPG, PNG hoặc WebP.", null);
    if (file.size === 0) return showError("Tệp ảnh trống.", null);
    if (file.size > MAX_FILE) return showError("Ảnh quá lớn. Hãy chọn ảnh dưới 15 MB.", null);
    const reader = new FileReader();
    reader.onload = () => analyze({ kind: "file", name: file.name, dataUrl: reader.result });
    reader.onerror = () => showError("Không đọc được tệp này.", null);
    reader.readAsDataURL(file);
    if (scroll) $("#phan-tich").scrollIntoView({ behavior: motionOK() ? "smooth" : "auto" });
  }

  /* ------------------------------------------------------------------ điều khiển */
  function setView(v) {
    state.view = v;
    el.stage.dataset.view = v;
    const input = $(`input[name="view"][value="${v}"]`);
    if (input) input.checked = true;
    fitStage();
  }

  function fitStage() {      // khung xem ôm theo tỉ lệ ảnh, không để thừa khoảng trống
    const r = state.result;
    if (!r) return;
    const narrow = matchMedia("(max-width: 760px)").matches;
    const cols = state.view === "split" && !narrow ? 2 : 1;
    const paneW = (el.stage.clientWidth - 24 - (cols - 1) * 12) / cols - 24;
    const maxH = Math.max(240, innerHeight * (narrow ? 0.62 : 0.7));
    const scale = Math.min(paneW / r.w, maxH / r.h, 2);
    const dw = Math.max(1, Math.floor(r.w * scale)), dh = Math.max(1, Math.floor(r.h * scale));
    el.stage.style.setProperty("--cw", `${dw}px`);
    el.stage.style.setProperty("--ch", `${dh}px`);
    el.stage.style.setProperty("--pane-h", `${Math.max(dh, 160) + 52}px`);
  }

  function setRange(input, out, text) {
    input.style.setProperty("--p", `${input.value * 100}%`);
    out.textContent = text;
  }

  function bind() {
    $$('input[name="view"]').forEach((i) => i.addEventListener("change", () => { setView(i.value); render(); }));
    el.thr.addEventListener("input", () => { state.thr = +el.thr.value; setRange(el.thr, el.thrOut, fmt(state.thr, 2)); schedule(); });
    el.alpha.addEventListener("input", () => { state.alpha = +el.alpha.value; setRange(el.alpha, el.alphaOut, `${fmt(state.alpha * 100, 0)}%`); schedule(); });
    $$('input[name="color"]').forEach((i) => i.addEventListener("change", () => {
      state.color = i.value; el.swCustom.classList.remove("is-on"); schedule();
    }));
    el.custom.addEventListener("input", () => {
      state.color = el.custom.value;
      $$('input[name="color"]').forEach((i) => { i.checked = false; });
      el.swCustom.classList.add("is-on");
      el.swCustom.style.setProperty("--c", state.color);
      schedule();
    });
    el.gallery.addEventListener("click", (e) => {
      const b = e.target.closest(".thumb");
      if (b) analyze({ kind: "sample", id: b.dataset.id });
    });
    el.pager.addEventListener("click", (e) => {
      const b = e.target.closest(".pager-btn");
      if (b && !b.disabled) { state.page += +b.dataset.dir; renderGallery(); }
    });
    el.file.addEventListener("change", () => { pickFile(el.file.files[0], el.file.dataset.scroll === "1"); el.file.value = ""; el.file.dataset.scroll = ""; });
    $$("[data-upload]").forEach((b) => b.addEventListener("click", () => { el.file.dataset.scroll = "1"; el.file.click(); }));
    ["dragenter", "dragover"].forEach((t) => addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.add("is-over"); }));
    ["dragleave", "drop"].forEach((t) => addEventListener(t, (e) => {
      if (t === "dragleave" && e.relatedTarget) return;
      e.preventDefault();
      el.drop.classList.remove("is-over");
      if (t === "drop") pickFile(e.dataTransfer.files[0], true);
    }));
    addEventListener("paste", (e) => {
      const f = Array.from(e.clipboardData?.files || []).find((x) => x.type.startsWith("image/"));
      if (f) pickFile(f, true);
    });
    el.download.addEventListener("click", () => {
      if (!state.result) return;
      el.out.toBlob((blob) => {
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = `ketqua_${String(state.result.name).replace(/\.[a-z0-9]+$/i, "").replace(/[^\w-]+/g, "_")}_${state.view}.png`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      }, "image/png");
    });
  }

  /* ------------------------------------------------------------------ cuộn trang */
  function scrollEffects() {
    const links = $$(".rail-links a");
    const spy = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (!en.isIntersecting) return;
        links.forEach((a) => (a.dataset.spy === en.target.id ? a.setAttribute("aria-current", "location") : a.removeAttribute("aria-current")));
      });
    }, { rootMargin: "-40% 0px -55% 0px" });
    $$("main > section[id]").forEach((s) => spy.observe(s));

    const once = new IntersectionObserver((entries) => {
      entries.forEach((en) => { if (en.isIntersecting) { en.target.classList.add("is-in"); once.unobserve(en.target); } });
    }, { threshold: 0.25 });
    $$(".band, #models, #rt-bars").forEach((n) => once.observe(n));

    const word = $(".hero-word");
    let ticking = false;
    addEventListener("scroll", () => {
      if (ticking || !motionOK()) return;
      ticking = true;
      requestAnimationFrame(() => { word.style.setProperty("--drift", `${-Math.min(scrollY, 1200) * 0.3}px`); ticking = false; });
    }, { passive: true });
  }

  let resizing = 0;
  addEventListener("resize", () => { cancelAnimationFrame(resizing); resizing = requestAnimationFrame(fitStage); });
  setRange(el.thr, el.thrOut, fmt(state.thr, 2));
  setRange(el.alpha, el.alphaOut, `${fmt(state.alpha * 100, 0)}%`);
  bind();
  scrollEffects();
  loadSamples();
})();
