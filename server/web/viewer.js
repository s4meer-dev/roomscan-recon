/* Room Scan Studio 3D viewer: WebGL2, no libraries. Reads the server's phone formats
   (server/products.py): cloud.bin "RSPC" and mesh.bin "RSMH", Y-up, floor at y = 0, and draws
   the camera path from cameras.json. Orbit: drag; pan: right-drag or shift-drag; zoom: wheel. */
"use strict";

(function () {
  const VS_MESH = `#version 300 es
  layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec4 c;
  uniform mat4 mvp; uniform mat4 view; out vec3 vc; out vec3 vn; out float vd;
  void main(){ gl_Position = mvp*vec4(p,1.); vc = c.rgb; vn = mat3(view)*n; vd = gl_Position.w; }`;
  const FS_MESH = `#version 300 es
  precision mediump float; in vec3 vc; in vec3 vn; in float vd; out vec4 o; uniform float fog;
  void main(){ vec3 N = normalize(vn); float l = 0.55 + 0.45*abs(N.z) + 0.12*max(N.y,0.);
    vec3 col = vc*l; col = mix(col, vec3(0.06,0.07,0.075), clamp((vd-fog)/(fog*2.5),0.,0.6)); o = vec4(col,1.); }`;
  const VS_PTS = `#version 300 es
  layout(location=0) in vec3 p; layout(location=2) in vec4 c;
  uniform mat4 mvp; uniform float size; out vec3 vc;
  void main(){ gl_Position = mvp*vec4(p,1.); gl_PointSize = clamp(size/gl_Position.w, 1.5, 9.); vc = c.rgb; }`;
  const FS_PTS = `#version 300 es
  precision mediump float; in vec3 vc; out vec4 o;
  void main(){ vec2 d = gl_PointCoord-0.5; if(dot(d,d)>0.25) discard; o = vec4(vc,1.); }`;
  const VS_LINE = `#version 300 es
  layout(location=0) in vec3 p; uniform mat4 mvp; void main(){ gl_Position = mvp*vec4(p,1.); }`;
  const FS_LINE = `#version 300 es
  precision mediump float; uniform vec4 col; out vec4 o; void main(){ o = col; }`;

  // ---- tiny matrix helpers (column-major) ----
  const mul = (a, b) => { const o = new Float32Array(16);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s; }
    return o; };
  const persp = (fovy, asp, n, f) => { const t = 1 / Math.tan(fovy / 2), o = new Float32Array(16);
    o[0] = t / asp; o[5] = t; o[10] = (f + n) / (n - f); o[11] = -1; o[14] = 2 * f * n / (n - f); return o; };
  const lookAt = (e, c, u) => { const z = norm(sub(e, c)), x = norm(cross(u, z)), y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1]); };
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

  function parse(buf) {
    const dv = new DataView(buf);
    if (buf.byteLength < 12) throw new Error("file too short");
    const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    if (dv.getUint32(4, true) !== 1) throw new Error("unknown version");
    const n = dv.getUint32(8, true);
    if (magic === "RSPC") {
      if (buf.byteLength !== 12 + n * 16) throw new Error("wrong size");
      return { kind: "cloud", stride: 16, count: n, data: new Uint8Array(buf, 12, n * 16), colorAt: 12 };
    }
    if (magic === "RSMH") {
      const nt = dv.getUint32(12, true);
      if (buf.byteLength !== 16 + n * 28 + nt * 12) throw new Error("wrong size");
      return { kind: "mesh", stride: 28, count: n, data: new Uint8Array(buf, 16, n * 28), colorAt: 24,
        index: new Uint32Array(buf.slice(16 + n * 28)), tris: nt };
    }
    throw new Error("not a model file");
  }

  function bounds(m) {
    const f = new Float32Array(m.data.buffer, m.data.byteOffset, m.data.byteLength / 4), s = m.stride / 4;
    let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    const step = Math.max(1, Math.floor(m.count / 50000));
    for (let i = 0; i < m.count; i += step) for (let k = 0; k < 3; k++) {
      const v = f[i * s + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
    return { lo, hi, centre: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2],
      radius: Math.max(0.2, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2) };
  }

  class Viewer {
    constructor(canvas) {
      this.c = canvas;
      const gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: false });
      if (!gl) throw new Error("This browser cannot show 3D (WebGL2 is off).");
      this.gl = gl;
      this.progs = { mesh: this.prog(VS_MESH, FS_MESH), pts: this.prog(VS_PTS, FS_PTS), line: this.prog(VS_LINE, FS_LINE) };
      this.models = {}; this.mode = "mesh"; this.showCams = true; this.spin = false;
      this.yaw = 0.8; this.pitch = 0.55; this.dist = 4; this.target = [0, 0.8, 0]; this.home = null;
      this.lines = null; this.grid = null; this.alive = true; this.dirty = true;
      this.bind();
      this.ro = new ResizeObserver(() => { this.dirty = true; }); this.ro.observe(canvas);
      const loop = () => { if (!this.alive) return; this.frame(); requestAnimationFrame(loop); };
      requestAnimationFrame(loop);
    }

    prog(vs, fs) {
      const gl = this.gl, p = gl.createProgram();
      for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
        const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
        gl.attachShader(p, sh);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      const u = {}; for (const n of ["mvp", "view", "size", "col", "fog"]) u[n] = gl.getUniformLocation(p, n);
      return { p, u };
    }

    upload(m) {
      const gl = this.gl, vao = gl.createVertexArray(); gl.bindVertexArray(vao);
      const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, m.data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, m.stride, 0);
      if (m.kind === "mesh") { gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, m.stride, 12); }
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, m.stride, m.colorAt);
      if (m.index) { const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m.index, gl.STATIC_DRAW); }
      gl.bindVertexArray(null);
      return { vao, count: m.count, tris: m.tris || 0, kind: m.kind };
    }

    lineBuffer(arr) {
      const gl = this.gl, vao = gl.createVertexArray(); gl.bindVertexArray(vao);
      const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0); gl.bindVertexArray(null);
      return { vao, n: arr.length / 3 };
    }

    /** kind: "mesh" | "cloud"; buf: ArrayBuffer of mesh.bin / cloud.bin. */
    add(kind, buf) {
      const m = parse(buf);
      this.models[kind] = this.upload(m);
      if (!this.home || kind === "cloud") {
        const b = bounds(m);
        this.home = { target: b.centre, dist: b.radius * 2.3, radius: b.radius };
        this.reset();
        const r = Math.ceil(b.radius * 1.4), step = r > 8 ? 1 : r > 3 ? 0.5 : 0.25, g = [];
        for (let v = -r; v <= r + 1e-6; v += step) { g.push(b.centre[0] - r, 0, b.centre[2] + v, b.centre[0] + r, 0, b.centre[2] + v,
          b.centre[0] + v, 0, b.centre[2] - r, b.centre[0] + v, 0, b.centre[2] + r); }
        this.grid = this.lineBuffer(g);
      }
      if (!this.models[this.mode]) this.mode = kind;
      this.dirty = true;
      return { points: m.kind === "cloud" ? m.count : 0, triangles: m.tris || 0 };
    }

    setCameras(doc) {
      if (!doc || !doc.cameras || !doc.cameras.length) return;
      const s = (this.home ? this.home.radius : 1) * 0.035, a = [], path = [];
      const hw = doc.width / (2 * doc.fx), hh = doc.height / (2 * doc.fy);
      for (const cam of doc.cameras) {
        const R = cam.rotation, p = cam.position;
        const w = (x, y, z) => [p[0] + s * (R[0][0] * x + R[0][1] * y + R[0][2] * z), p[1] + s * (R[1][0] * x + R[1][1] * y + R[1][2] * z), p[2] + s * (R[2][0] * x + R[2][1] * y + R[2][2] * z)];
        const k = [w(-hw, -hh, 1), w(hw, -hh, 1), w(hw, hh, 1), w(-hw, hh, 1)];
        for (const q of k) a.push(...p, ...q);
        for (let i = 0; i < 4; i++) a.push(...k[i], ...k[(i + 1) % 4]);
        path.push(p);
      }
      for (let i = 1; i < path.length; i++) a.push(...path[i - 1], ...path[i]);
      this.lines = this.lineBuffer(a); this.dirty = true;
    }

    reset() { if (!this.home) return; this.target = this.home.target.slice(); this.dist = this.home.dist; this.yaw = 0.8; this.pitch = 0.55; this.dirty = true; }
    setMode(m) { if (this.models[m]) { this.mode = m; this.dirty = true; } }

    bind() {
      const c = this.c; let drag = null;
      c.addEventListener("contextmenu", (e) => e.preventDefault());
      c.addEventListener("pointerdown", (e) => { c.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey }; this.spin = false; });
      c.addEventListener("pointerup", () => { drag = null; });
      c.addEventListener("pointercancel", () => { drag = null; });
      c.addEventListener("pointermove", (e) => {
        if (!drag) return;
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
        if (drag.pan) {
          const k = this.dist * 0.0016, cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
          this.target[0] -= (dx * cy) * k; this.target[2] += (dx * sy) * k; this.target[1] += dy * k;
        } else { this.yaw -= dx * 0.006; this.pitch = Math.min(1.5, Math.max(-1.4, this.pitch + dy * 0.006)); }
        this.dirty = true;
      });
      c.addEventListener("wheel", (e) => { e.preventDefault(); this.dist *= Math.exp(e.deltaY * 0.0012);
        const r = this.home ? this.home.radius : 1; this.dist = Math.min(r * 12, Math.max(r * 0.05, this.dist)); this.dirty = true; }, { passive: false });
      c.addEventListener("dblclick", () => this.reset());
    }

    frame() {
      if (this.spin) { this.yaw += 0.0035; this.dirty = true; }
      if (!this.dirty) return;
      this.dirty = false;
      const gl = this.gl, c = this.c, dpr = Math.min(2, window.devicePixelRatio || 1);
      const W = Math.max(1, Math.round(c.clientWidth * dpr)), H = Math.max(1, Math.round(c.clientHeight * dpr));
      if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
      gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      const r = this.home ? this.home.radius : 1;
      const eye = [this.target[0] + this.dist * Math.cos(this.pitch) * Math.sin(this.yaw), this.target[1] + this.dist * Math.sin(this.pitch),
        this.target[2] + this.dist * Math.cos(this.pitch) * Math.cos(this.yaw)];
      const view = lookAt(eye, this.target, [0, 1, 0]);
      const mvp = mul(persp(0.85, W / H, Math.max(0.01, this.dist * 0.01), this.dist + r * 8), view);
      if (this.grid) { const pr = this.progs.line; gl.useProgram(pr.p); gl.uniformMatrix4fv(pr.u.mvp, false, mvp);
        gl.uniform4f(pr.u.col, 1, 1, 1, 0.06); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false); gl.bindVertexArray(this.grid.vao); gl.drawArrays(gl.LINES, 0, this.grid.n); gl.depthMask(true); gl.disable(gl.BLEND); }
      const m = this.models[this.mode];
      if (m && m.kind === "mesh") {
        const pr = this.progs.mesh; gl.useProgram(pr.p); gl.uniformMatrix4fv(pr.u.mvp, false, mvp); gl.uniformMatrix4fv(pr.u.view, false, view);
        gl.uniform1f(pr.u.fog, this.dist * 1.2); gl.bindVertexArray(m.vao); gl.drawElements(gl.TRIANGLES, m.tris * 3, gl.UNSIGNED_INT, 0);
      } else if (m) {
        const pr = this.progs.pts; gl.useProgram(pr.p); gl.uniformMatrix4fv(pr.u.mvp, false, mvp);
        gl.uniform1f(pr.u.size, H * 0.006 * r); gl.bindVertexArray(m.vao); gl.drawArrays(gl.POINTS, 0, m.count);
      }
      if (this.lines && this.showCams) { const pr = this.progs.line; gl.useProgram(pr.p); gl.uniformMatrix4fv(pr.u.mvp, false, mvp);
        gl.uniform4f(pr.u.col, 0.56, 0.57, 1.0, 0.9); gl.bindVertexArray(this.lines.vao); gl.drawArrays(gl.LINES, 0, this.lines.n); }
      gl.bindVertexArray(null);
    }

    destroy() { this.alive = false; this.ro.disconnect(); const ext = this.gl.getExtension("WEBGL_lose_context"); if (ext) ext.loseContext(); }
  }

  window.RoomViewer = Viewer;
})();
