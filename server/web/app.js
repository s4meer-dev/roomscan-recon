/* Room Scan Studio: the laptop's view of every job the phones send. Talks only to this server's
   own API (docs/SERVER.md). Every value from the server is set with textContent, never as HTML. */
"use strict";

(function () {
  const $ = (id) => document.getElementById(id);
  const STAGE_ICON = { done: "✓", failed: "!", running: "", pending: "", skipped: "–" };
  const FILES = [
    ["room.glb", "3D model", "glTF"], ["model.ply", "Point cloud", "PLY"], ["plan.svg", "Floor plan", "SVG"],
    ["plan.dxf", "CAD plan", "DXF"], ["topdown.png", "Top view", "PNG"], ["preview.png", "Preview", "PNG"],
    ["cameras.json", "Camera path", "JSON"], ["summary.json", "Summary", "JSON"],
  ];
  const S = { local: null, sys: null, scans: [], sel: null, filter: "all", frames: {}, view: null, log: null, ok: true, states: {} };
  /** Runs fn unless the previous call is still waiting for the server (slow while a job uses the CPU). */
  const once = (fn) => { let busy = false; return async () => { if (busy) return; busy = true; try { await fn(); } finally { busy = false; } }; };

  /** Element helper: h("div.card.x", {attrs}, children...). Strings become text nodes. */
  function h(spec, attrs, ...kids) {
    const [tag, ...cls] = spec.split(".");
    const e = document.createElement(tag || "div");
    if (cls.length) e.className = cls.join(" ");
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (k === "style") Object.assign(e.style, v);
      else e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of kids.flat()) if (c != null && c !== false) e.append(c.nodeType ? c : String(c));
    return e;
  }
  const api = (p, opt) => fetch(p, { cache: "no-store", ...opt }).then(async (r) => {
    if (!r.ok) { let m = r.status + ""; try { m = (await r.json()).error || m; } catch (_) { /* not json */ } throw new Error(m); }
    return r.headers.get("content-type")?.includes("json") ? r.json() : r;
  });
  const enc = encodeURIComponent;
  const fileUrl = (s, n) => `/api/v1/scans/${enc(s.id)}/files/${n}`;
  const mb = (b) => b >= 1 << 20 ? (b / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1024)) + " KB";
  const num = (n) => n == null ? "—" : Number(n).toLocaleString();
  const dur = (s) => s == null ? "" : s < 60 ? s.toFixed(s < 10 ? 1 : 0) + " s" : Math.floor(s / 60) + " min " + Math.round(s % 60) + " s";
  const ago = (iso) => { if (!iso) return ""; const s = (Date.now() - Date.parse(iso)) / 1000;
    return s < 60 ? "just now" : s < 3600 ? Math.round(s / 60) + " min ago" : s < 86400 ? Math.round(s / 3600) + " h ago" : new Date(iso).toLocaleDateString(); };
  const stateText = { queued: "Waiting", processing: "Processing", done: "Ready", failed: "Failed" };
  const kindText = (s) => s.kind === "video" ? "Video" : "Room scan";
  function toast(t) { const e = $("toast"); e.textContent = t; e.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => { e.hidden = true; }, 3200); }

  // ---- data -----------------------------------------------------------------------------
  async function pollScans() {
    try {
      const { scans } = await api("/api/v1/scans");
      S.ok = true; S.scans = scans;
      for (const s of scans) { // a job that starts again gets a fresh log and frame list
        const was = S.states[s.id];
        if (was && was !== s.state && (s.state === "queued" || s.state === "processing")) {
          delete S.frames[s.id]; if (S.log && S.log.id === s.id) S.log = null;
        }
        S.states[s.id] = s.state;
      }
      if (S.sel && !scans.some((s) => s.id === S.sel)) select(null);
      if (!S.sel && scans.length && !location.hash) select(scans[0].id, true);
      renderJobs(); renderMain();
    } catch (e) { S.ok = false; $("host").textContent = "The server is not answering. Is its window still open?"; }
  }
  async function pollLocal() {
    try { S.local = await api("/api/v1/local"); renderTop(); } catch (_) { /* shown by pollScans */ }
  }
  async function pollSystem() {
    try { S.sys = await api("/api/v1/system"); renderMeters(); } catch (_) { /* optional */ }
  }

  // ---- top bar -------------------------------------------------------------------------
  function renderTop() {
    const l = S.local; if (!l) return;
    $("host").textContent = `${l.name} · v${l.version}` + (l.gpu ? ` · ${l.gpu}` : " · CPU only");
    const code = l.code || "";
    $("code").textContent = code.slice(0, 3) + " " + code.slice(3);
    $("address").textContent = "http://" + l.address; $("home").textContent = l.home;
    const online = l.devices.filter((d) => d.seen_s_ago != null && d.seen_s_ago < 25);
    $("connectDot").className = "dot" + (online.length ? " on" : "");
    $("connectText").textContent = online.length ? `${online[0].name} · ${online[0].via === "usb" ? "USB" : "Wi-Fi"}` : l.devices.length ? "Phone offline" : "Connect a phone";
    const ph = $("phones");
    ph.replaceChildren(...(l.devices.length ? l.devices.slice().reverse().map((d) => {
      const on = d.seen_s_ago != null && d.seen_s_ago < 25;
      return h("div.phone", {}, h("span.dot" + (on ? ".on" : "")), d.name, h("span.via", {}, on ? (d.via === "usb" ? "USB cable" : "Wi-Fi") : "offline"));
    }) : [h("p.soft.small", { style: { margin: 0 } }, "No phone paired yet.")]));
  }

  function meter(label, value, frac, cls) {
    return h("div.meter" + (cls ? "." + cls : "") + (frac > 0.85 ? ".hot" : ""), { title: label }, label, h("b", {}, value),
      h("span.gauge", {}, h("i", { style: { width: Math.round(Math.min(1, frac) * 100) + "%" } })));
  }
  function renderMeters() {
    const s = S.sys; if (!s) return;
    const m = [meter("CPU", Math.round(s.cpu_pct) + "%", s.cpu_pct / 100),
      meter("RAM", `${s.mem_used_gb.toFixed(1)}/${Math.round(s.mem_total_gb)} GB`, s.mem_used_gb / s.mem_total_gb)];
    if (s.gpu) m.push(meter("GPU", `${Math.round(s.gpu.util_pct)}% · ${(s.gpu.mem_used_mb / 1024).toFixed(1)}/${Math.round(s.gpu.mem_total_mb / 1024)} GB`, s.gpu.util_pct / 100, "gpu"));
    m.push(meter("Disk", `${Math.round(s.disk_free_gb)} GB free`, 1 - s.disk_free_gb / s.disk_total_gb));
    if (s.queued) m.push(h("div.meter", {}, "Queue", h("b", {}, s.queued)));
    $("meters").replaceChildren(...m);
  }

  // ---- job list -------------------------------------------------------------------------
  const shown = () => S.scans.filter((s) => S.filter === "all" || (S.filter === "active" ? s.state === "queued" || s.state === "processing" : s.state === S.filter));
  function thumbOf(s) {
    const t = h("div.thumb");
    const img = s.files && (s.files["preview.png"] ? "preview.png" : s.files["topdown.png"] ? "topdown.png" : null);
    if (img) t.style.backgroundImage = `url("${fileUrl(s, img)}")`;
    else t.append(h("span", { "aria-hidden": "true" }, s.kind === "video" ? "▶" : "◇"));
    return t;
  }
  function renderJobs() {
    $("jobCount").textContent = S.scans.length || "";
    const list = shown();
    // Rebuild only when something visible changed: keeps keyboard focus and loaded thumbnails.
    const key = JSON.stringify([S.sel, S.filter, list.map((s) => [s.id, s.state, Math.round((s.progress || 0) * 100), s.name, ago(s.created), Object.keys(s.files || {}).length])]);
    if (key === renderJobs.key) return;
    renderJobs.key = key;
    $("jobs").replaceChildren(...(list.length ? list.map((s) => {
      const bar = s.state === "processing" || s.state === "queued";
      return h("button.job" + (s.id === S.sel ? ".sel" : ""), { onclick: () => select(s.id), "aria-current": s.id === S.sel ? "true" : null },
        thumbOf(s),
        h("div", { style: { minWidth: 0 } },
          h("div.job-name", {}, s.name || s.id),
          h("div.job-meta", {}, h("span.badge", {}, kindText(s)), h("span.state." + s.state, {}, s.state === "processing" ? Math.round((s.progress || 0) * 100) + "%" : stateText[s.state] || s.state), h("span", {}, ago(s.created))),
          bar ? h("div.job-bar", {}, h("i", { style: { width: Math.round((s.progress || 0) * 100) + "%" } })) : null));
    }) : [h("p.soft.small", { style: { padding: "8px 10px" } }, S.scans.length ? "Nothing here." : "No jobs yet.")]));
  }

  function select(id, quiet) {
    if (S.sel === id) return;
    S.sel = id; S.log = null;
    if (S.view) { S.view.v.destroy(); S.view = null; }
    if (!quiet) history.replaceState(null, "", id ? "#/job/" + enc(id) : "#");
    $("main").replaceChildren(); $("main").scrollTop = 0;
    renderJobs(); renderMain(); pollLog();
  }

  // ---- main -----------------------------------------------------------------------------
  function renderMain() {
    const s = S.scans.find((x) => x.id === S.sel);
    if (!s) return renderEmpty();
    let root = $("job");
    const shape = s.id + ":" + (s.state === "done" ? "done" : "work");
    if (!root || root.dataset.shape !== shape) {
      if (S.view && !shape.endsWith("done")) { S.view.v.destroy(); S.view = null; }
      root = buildJob(s, shape);
      $("main").replaceChildren(root);
    }
    updateJob(s);
  }

  function renderEmpty() {
    if ($("empty")) return;
    const code = S.local ? S.local.code : "";
    $("main").replaceChildren(h("div.empty", { id: "empty" }, h("div.empty-in", {},
      h("h1", {}, "From a phone video ", h("em", {}, "to a 3D model.")),
      h("p", {}, "Record or pick any video in the Room Scan app. The phone picks the sharpest, best-overlapping frames and sends only those here; this computer builds the model and sends it back."),
      h("div.flow", {},
        h("div.card", {}, h("div.n", {}, "01"), h("b", {}, "Connect"), h("span", {}, code ? `USB cable, or code ${code.slice(0, 3)} ${code.slice(3)} on Wi-Fi.` : "USB cable or Wi-Fi code (top right).")),
        h("div.card", {}, h("div.n", {}, "02"), h("b", {}, "Video to 3D"), h("span", {}, "Walk slowly around the subject for 30–90 s.")),
        h("div.card", {}, h("div.n", {}, "03"), h("b", {}, "Watch it build"), h("span", {}, "Every step shows up here live."))))));
  }

  function buildJob(s, shape) {
    const done = s.state === "done";
    const root = h("div.wrap", { id: "job", "data-shape": shape },
      h("div.head", {},
        h("div.grow", {}, h("h1", { id: "jName" }), h("div.meta", { id: "jMeta" })),
        h("div.actions", {},
          h("button.btn", { id: "jRetry", onclick: () => act("retry", s) }, "Process again"),
          h("button.btn.danger", { onclick: () => act("delete", s) }, "Delete"))),
      done ? viewerStage(s) : h("div.card.hero", { id: "jHero" }),
      done ? h("section.section", {}, h("h3.section-title", {}, "Result"), h("div.stats", { id: "jStats" }), h("div", { id: "jNotes" })) : null,
      h("section.section", { id: "jDownloads" }, h("h3.section-title", {}, "Downloads"), h("div.downloads", { id: "jFiles" })),
      h("section.section", { id: "jVideoSec", hidden: true }, h("h3.section-title", {}, "Original video ", h("span.mono", { id: "jVideoSize" })), h("div.card.video-card", { id: "jVideo" })),
      h("div.cols.section", {},
        h("section", {}, h("h3.section-title", {}, "Pipeline ", h("span.mono", { id: "jTotal" })), h("div.card.timeline", { id: "jSteps" })),
        h("section", {}, h("h3.section-title", {}, "Input frames ", h("span.mono", { id: "jFrameCount" })), h("div.card", {}, h("div.frames", { id: "jFrames" })))),
      h("section.section", {}, h("h3.section-title", {}, "Job log ", h("span.mono", {}, "job.log")), h("pre.log.card", { id: "jLog" })));
    return root;
  }

  function viewerStage(s) {
    const canvas = h("canvas", { "aria-label": "3D model, drag to turn" });
    const info = h("div.stage-info");
    const msg = h("div.stage-msg", {}, h("div.skeleton", { style: { width: "160px", height: "8px" } }));
    const seg = (items, cb) => h("div.seg", {}, items.map(([k, t]) => h("button", { "data-k": k, onclick: (e) => { cb(k); for (const b of e.target.parentNode.children) b.classList.toggle("on", b === e.target); } }, t)));
    const stage = h("div.stage", {}, canvas, info, msg,
      h("div.stage-bar", {},
        seg([["mesh", "Surface"], ["cloud", "Points"]], (k) => S.view && S.view.v.setMode(k)),
        seg([["cams", "Cameras"], ["spin", "Turn"], ["reset", "Reset"]], (k) => {
          if (!S.view) return; const v = S.view.v;
          if (k === "cams") { v.showCams = !v.showCams; v.dirty = true; } else if (k === "spin") v.spin = !v.spin; else v.reset();
        }),
        h("span.stage-hint", {}, "drag to turn · right-drag to move · scroll to zoom")));
    queueMicrotask(() => loadModel(s, canvas, info, msg, stage));
    return stage;
  }

  async function loadModel(s, canvas, info, msg, stage) {
    let v;
    try { v = new window.RoomViewer(canvas); } catch (e) { msg.replaceChildren(e.message); return; }
    S.view = { id: s.id, v };
    const parts = [];
    try {
      for (const [kind, f] of [["cloud", "cloud.bin"], ["mesh", "mesh.bin"]]) {
        if (!s.files[f]) continue;
        const buf = await (await api(fileUrl(s, f))).arrayBuffer();
        if (S.view?.v !== v) return; // another job was opened meanwhile
        const r = v.add(kind, buf);
        parts.push(kind === "mesh" ? `${num(r.triangles)} triangles` : `${num(r.points)} points`);
      }
      v.setMode(s.files["mesh.bin"] ? "mesh" : "cloud");
      for (const b of stage.querySelectorAll(".seg button[data-k=mesh], .seg button[data-k=cloud]")) b.classList.toggle("on", b.dataset.k === v.mode);
      stage.querySelector(".seg button[data-k=cams]")?.classList.add("on");
      if (s.files["cameras.json"]) { const cams = await api(fileUrl(s, "cameras.json")); if (S.view?.v !== v) return; v.setCameras(cams); }
      info.textContent = parts.join(" · ") + (s.summary && s.summary.metric === false ? " · scale: model units" : " · metres");
      msg.remove();
    } catch (e) { msg.replaceChildren("The model could not be shown: " + e.message); }
  }

  function updateJob(s) {
    $("jName").textContent = s.name || s.id;
    const m = [h("span.badge", {}, kindText(s)), h("span.state." + s.state, {}, stateText[s.state] || s.state), h("span", {}, s.device || "phone"),
      h("span", {}, new Date(s.created).toLocaleString()), h("span.mono", {}, s.id)];
    if (s.size) m.push(h("span", {}, mb(s.size) + " sent"));
    $("jMeta").replaceChildren(...m);
    $("jRetry").hidden = s.state === "queued" || s.state === "processing";
    const steps = s.stages || [];
    const total = steps.reduce((a, x) => a + (x.seconds || 0), 0);
    $("jTotal").textContent = total ? dur(total) : "";
    $("jSteps").replaceChildren(...(steps.length ? steps.map(stepRow) : [h("p.soft", { style: { padding: "14px 18px", margin: 0 } }, s.state === "queued" ? "Waiting for the job before it to finish." : "Starting…")]));
    if ($("jHero")) updateHero(s, steps);
    if ($("jStats")) updateResult(s);
    updateDownloads(s);
    updateVideo(s);
    loadFrames(s);
  }

  function stepRow(st) {
    const kv = Object.entries(st.metrics || {}).filter(([, v]) => v != null && v !== "")
      .map(([k, v]) => h("span", {}, h("b", {}, k.replaceAll("_", " ")), typeof v === "number" ? (Number.isInteger(v) ? num(v) : v) : String(v)));
    return h("div.step." + st.state, {},
      h("div", { style: { position: "relative", display: "grid", placeItems: "center" } }, h("div.step-ic", {}, STAGE_ICON[st.state] ?? "")),
      h("div.step-label", {}, st.label),
      h("div.step-time", {}, st.state === "running" ? "running" : dur(st.seconds)),
      st.detail ? h("div.step-detail", {}, st.detail) : null,
      kv.length ? h("div.kv", {}, kv) : null);
  }

  function updateHero(s, steps) {
    const p = s.state === "processing" ? s.progress || 0 : s.state === "failed" ? Math.max(0.02, (steps.filter((x) => x.state === "done").length) / Math.max(1, steps.length)) : 0;
    const C = 2 * Math.PI * 56, run = steps.find((x) => x.state === "running");
    const title = s.state === "failed" ? "Processing stopped" : s.state === "queued" ? "In the queue" : (run ? run.label : s.label || "Starting");
    const sub = s.state === "failed" ? "Fix the cause below, then process again." : s.state === "queued" ? "It starts as soon as the computer is free." : run && run.detail ? run.detail : `Step ${Math.max(1, steps.findIndex((x) => x.state === "running") + 1)} of ${steps.length || "?"}`;
    $("jHero").replaceChildren(
      h("div.ring" + (s.state === "failed" ? ".failed" : ""), {},
        svgRing(C, C * (1 - p)), h("div.ring-num", {}, h("span", {}, Math.round(p * 100), h("small", {}, "%")))),
      h("div", {}, h("h2", {}, title), h("p", {}, sub), s.error ? h("div.err", {}, s.error) : null));
  }
  function svgRing(C, off) {
    const NS = "http://www.w3.org/2000/svg", svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 128 128");
    for (const [cls, extra] of [["track", {}], ["val", { "stroke-dasharray": C, "stroke-dashoffset": off }]]) {
      const c = document.createElementNS(NS, "circle");
      for (const [k, v] of Object.entries({ cx: 64, cy: 64, r: 56, class: cls, ...extra })) c.setAttribute(k, v);
      svg.append(c);
    }
    return svg;
  }

  function updateResult(s) {
    const m = s.summary || {}, metric = m.metric !== false;
    const cell = (k, v, unit, wide) => h("div.card.stat" + (wide ? ".wide" : ""), {}, h("div.k", {}, k), h("div.v", {}, v, unit ? h("small", {}, unit) : null));
    const cells = [cell("Points", num(m.points)), cell("Triangles", num(m.triangles)), cell("Frames used", `${num(m.photos_used)}`, `of ${num(m.photos_total)}`)];
    if (metric) {
      if (m.floor_area_m2) cells.push(cell("Floor area", m.floor_area_m2.toFixed(1), "m²"));
      if (m.ceiling_height_m) cells.push(cell("Ceiling", m.ceiling_height_m.toFixed(2), "m"));
      if (m.perimeter_m) cells.push(cell("Perimeter", m.perimeter_m.toFixed(1), "m"));
    } else {
      const total = (s.stages || []).reduce((a, x) => a + (x.seconds || 0), 0);
      const sp = (s.stages || []).find((x) => x.key === "sparse");
      cells.push(cell("Build time", dur(total) || "—"), cell("Reprojection", sp?.metrics?.reprojection_px ?? "—", "px"),
        cell("Scale", "relative", "no metres from a video"));
    }
    $("jStats").replaceChildren(...cells);
    $("jNotes").replaceChildren(...(m.warnings && m.warnings.length ? [h("div.card.notes", {}, h("ul", { style: { margin: 0, paddingLeft: "18px" } }, m.warnings.map((w) => h("li", {}, w))))] : []));
  }

  function updateDownloads(s) {
    const items = FILES.filter(([f]) => s.files && s.files[f]).map(([f, label, ext]) =>
      h("a.btn", { href: fileUrl(s, f), download: `${s.id}_${f}` }, label, h("small", {}, `${ext} · ${mb(s.files[f])}`)));
    if (s.video_size) items.unshift(h("a.btn.primary-soft", { href: `/api/v1/scans/${enc(s.id)}/video`, download: `${s.id}.mp4` }, "Original video", h("small", {}, `MP4 · ${mb(s.video_size)}`)));
    if (s.input_size) items.push(h("a.btn", { href: `/api/v1/scans/${enc(s.id)}/input`, download: "" }, s.kind === "video" ? "Input frames" : "Scan as sent", h("small", {}, `ZIP · ${mb(s.input_size)}`)));
    const key = items.map((e) => e.textContent).join("|");
    if ($("jFiles").dataset.key === key) return;
    $("jFiles").dataset.key = key;
    $("jFiles").replaceChildren(...(items.length ? items : [h("p.soft.small", { style: { margin: 0 } }, "Files appear here as they arrive.")]));
  }

  /** The phone's original video, playable here (sent after the frames, so it can appear later). */
  function updateVideo(s) {
    const sec = $("jVideoSec"); if (!sec) return;
    sec.hidden = !s.video_size;
    if (!s.video_size) return;
    $("jVideoSize").textContent = mb(s.video_size);
    const box = $("jVideo");
    if (box.dataset.size === String(s.video_size)) return;
    box.dataset.size = String(s.video_size);
    box.replaceChildren(h("video", { controls: true, preload: "metadata", playsinline: true, src: `/api/v1/scans/${enc(s.id)}/video` }));
  }

  // ---- frames + log ---------------------------------------------------------------------
  async function loadFrames(s) {
    const have = S.frames[s.id];
    if (have && (have.list.length || Date.now() - have.at < 4000)) return renderFrames(s);
    S.frames[s.id] = { list: have ? have.list : [], at: Date.now() };
    try { S.frames[s.id] = { list: (await api(`/api/v1/scans/${enc(s.id)}/frames`)).frames, at: Date.now() }; } catch (_) { /* not unpacked yet */ }
    renderFrames(s);
  }
  function renderFrames(s) {
    const box = $("jFrames"); if (!box || S.sel !== s.id) return;
    const list = S.frames[s.id].list;
    $("jFrameCount").textContent = list.length ? list.length + " pictures" : "";
    if (box.childElementCount === list.length && list.length) return;
    if (!list.length) { box.replaceChildren(h("p.soft.small", { style: { margin: "8px" } }, s.state === "failed" ? "No frames were unpacked." : "Frames appear once the job unpacks the upload.")); return; }
    const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { const i = e.target; i.src = i.dataset.src; io.unobserve(i); } }), { root: box, rootMargin: "200px" });
    box.replaceChildren(...list.map((_, i) => {
      const img = h("img", { alt: `Frame ${i + 1}`, "data-src": `/api/v1/scans/${enc(s.id)}/frames/${i}?size=160`, width: 92, height: 92 });
      img.addEventListener("load", () => img.classList.add("ld"));
      io.observe(img);
      return h("button", { onclick: () => openFrame(s, i), "aria-label": `Open frame ${i + 1}` }, img, h("span.n", {}, i + 1));
    }));
  }
  function openFrame(s, i) {
    const n = S.frames[s.id].list.length; i = (i + n) % n;
    $("lightboxImg").src = `/api/v1/scans/${enc(s.id)}/frames/${i}?size=960`;
    $("lightboxText").textContent = `${i + 1} / ${n}`;
    $("lightbox").hidden = false; $("lightbox").dataset.i = i;
  }

  async function pollLog() {
    const s = S.scans.find((x) => x.id === S.sel), box = $("jLog");
    if (!s || !box) return;
    const live = s.state === "processing";
    if (S.log && S.log.id === s.id && !live && S.log.final) return;
    try {
      const first = !S.log || S.log.id !== s.id;
      const r = await api(`/api/v1/scans/${enc(s.id)}/log?offset=${first ? -24576 : S.log.offset}`);
      if (S.sel !== s.id) return;
      const follow = box.scrollTop + box.clientHeight >= box.scrollHeight - 30;
      if (first || r.reset) box.replaceChildren();
      for (const line of r.text.split(/\r?\n/)) {
        if (!line) continue;
        if (/^[IW]\d{8} /.test(line) && !/Elapsed|Registering image|Processed file/.test(line)) continue; // COLMAP chatter
        const cls = /error|Traceback|failed/i.test(line) ? "e" : /roomscan\.(progress|job)/.test(line) ? "s" : null;
        box.append(cls ? h("span." + cls, {}, line + "\n") : line + "\n");
      }
      while (box.childNodes.length > 1500) box.firstChild.remove();
      if (!box.childNodes.length) box.textContent = "No log yet.";
      if (follow || first) box.scrollTop = box.scrollHeight;
      S.log = { id: s.id, offset: r.offset, final: !live };
    } catch (_) { /* job folder gone */ }
  }

  async function act(what, s) {
    try {
      if (what === "delete") {
        if (!confirm(`Delete "${s.name || s.id}" and all its files on this computer?`)) return;
        await api(`/api/v1/scans/${enc(s.id)}`, { method: "DELETE" });
        toast("Deleted."); select(null);
      } else {
        await api(`/api/v1/scans/${enc(s.id)}/retry`, { method: "POST" });
        toast("Queued again."); S.log = null; delete S.frames[s.id];
      }
      pollScans();
    } catch (e) { toast("Could not " + what + ": " + e.message); }
  }

  // ---- wiring ---------------------------------------------------------------------------
  for (const b of document.querySelectorAll(".chip")) b.addEventListener("click", () => {
    S.filter = b.dataset.filter;
    for (const x of document.querySelectorAll(".chip")) { x.classList.toggle("on", x === b); x.setAttribute("aria-selected", x === b); }
    renderJobs();
  });
  const pop = $("connectPop"), btn = $("connectBtn");
  btn.addEventListener("click", (e) => { e.stopPropagation(); pop.hidden = !pop.hidden; btn.setAttribute("aria-expanded", !pop.hidden); });
  document.addEventListener("click", (e) => { if (!pop.hidden && !pop.contains(e.target)) { pop.hidden = true; btn.setAttribute("aria-expanded", "false"); } });
  const lb = $("lightbox"), step = (d) => { const s = S.scans.find((x) => x.id === S.sel); if (s) openFrame(s, +lb.dataset.i + d); };
  $("lightboxClose").addEventListener("click", () => { lb.hidden = true; });
  $("lightboxPrev").addEventListener("click", () => step(-1));
  $("lightboxNext").addEventListener("click", () => step(1));
  lb.addEventListener("click", (e) => { if (e.target === lb) lb.hidden = true; });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { lb.hidden = true; pop.hidden = true; }
    if (!lb.hidden && e.key === "ArrowRight") step(1);
    if (!lb.hidden && e.key === "ArrowLeft") step(-1);
  });
  const fromHash = () => { const m = location.hash.match(/^#\/job\/(.+)$/); if (m) select(decodeURIComponent(m[1]), true); };
  window.addEventListener("hashchange", fromHash);

  fromHash();
  const scansTick = once(pollScans), localTick = once(pollLocal), sysTick = once(pollSystem), logTick = once(pollLog);
  localTick(); sysTick(); scansTick();
  setInterval(scansTick, 1500); setInterval(localTick, 3000); setInterval(sysTick, 2500); setInterval(logTick, 1500);
})();
