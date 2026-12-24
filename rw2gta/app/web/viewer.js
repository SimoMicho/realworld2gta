"use strict";
// Small WebGL2 viewer for a generated map. World axes: x east, y north, z up, in metres.
const Viewer = (() => {
  const VERTEX = `#version 300 es
    in vec4 p; in vec2 t; uniform mat4 m; out vec2 uv; out vec3 at; out float sky;
    void main() { uv = t; at = p.xyz; sky = p.w; gl_Position = m * vec4(p.xyz, 1.0); }`;
  const FRAGMENT = `#version 300 es
    precision highp float; in vec2 uv; in vec3 at; in float sky; uniform sampler2D s; uniform vec3 eye; uniform float water; out vec4 c;
    void main() {
      vec3 n = normalize(cross(dFdx(at), dFdy(at)));
      vec3 base = water > 0.5 ? vec3(0.17, 0.33, 0.42) : pow(texture(s, uv).rgb, vec3(2.2));
      float solid = water > 0.5 ? 1.0 : texture(s, uv).a;
      if (water > 0.5) n = vec3(0.0, 0.0, 1.0);
      float sun = max(dot(n, normalize(vec3(-0.45, -0.6, 0.75))), 0.0);
      vec3 lit = base * (vec3(0.42, 0.47, 0.57) * (0.75 + 0.25 * n.z) * sky + vec3(1.0, 0.95, 0.85) * sun * (0.55 + 0.45 * sky));
      float fog = 1.0 - exp(-pow(distance(at, eye) / 3800.0, 2.0));
      c = vec4(pow(mix(lit, vec3(0.50, 0.65, 0.77), fog), vec3(1.0 / 2.2)), solid);
    }`;
  let gl, canvas, program, scene = null, view, frame = 0;

  function shader(type, source) {
    const s = gl.createShader(type);
    gl.shaderSource(s, source); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function setup(target) {
    canvas = target;
    gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
    if (!gl) throw new Error("This PC cannot show the 3D preview (WebGL 2 is missing).");
    program = gl.createProgram();
    gl.attachShader(program, shader(gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, FRAGMENT));
    gl.bindAttribLocation(program, 0, "p"); gl.bindAttribLocation(program, 1, "t");
    gl.linkProgram(program); gl.useProgram(program);
    let drag = null;
    canvas.onpointerdown = e => { drag = { x: e.clientX, y: e.clientY, pan: e.button !== 0 || e.shiftKey }; canvas.setPointerCapture(e.pointerId); };
    canvas.onpointerup = canvas.onpointercancel = () => { drag = null; };
    canvas.onpointermove = e => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.pan) {
        const k = view.distance * 0.0012, c = Math.cos(view.turn), s = Math.sin(view.turn);
        view.x += (-dx * c - dy * s) * k; view.y += (-dx * s + dy * c) * k;
      } else {
        view.turn -= dx * 0.005;
        view.tilt = Math.min(1.55, Math.max(0.03, view.tilt + dy * 0.005));
      }
      redraw();
    };
    canvas.oncontextmenu = e => e.preventDefault();
    canvas.addEventListener("wheel", e => { e.preventDefault(); view.distance = Math.min(6000, Math.max(12, view.distance * Math.exp(e.deltaY * 0.0011))); redraw(); }, { passive: false });
    new ResizeObserver(redraw).observe(canvas);
  }
  function redraw() { if (scene && !frame) frame = requestAnimationFrame(() => { frame = 0; draw(); }); }

  function matrix(eye, aspect) {
    const near = Math.max(0.5, view.distance / 200), far = 12000, f = 1 / Math.tan(0.45);
    const ct = Math.cos(view.turn), st = Math.sin(view.turn), cp = Math.cos(view.tilt), sp = Math.sin(view.tilt);
    const right = [ct, st, 0], up = [-st * sp, ct * sp, cp], back = [st * cp, -ct * cp, sp];
    const dot = a => -(a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2]);
    const a = (far + near) / (near - far), b = 2 * far * near / (near - far), m = [];
    for (let i = 0; i < 3; i++) m.push(right[i] * f / aspect, up[i] * f, back[i] * a, -back[i]);
    m.push(dot(right) * f / aspect, dot(up) * f, dot(back) * a + b, -dot(back));
    return m;
  }
  function draw() {
    if (!scene) return;
    const w = Math.round(canvas.clientWidth * devicePixelRatio), h = Math.round(canvas.clientHeight * devicePixelRatio);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const flat = Math.cos(view.tilt) * view.distance;
    const eye = [view.x + Math.sin(view.turn) * flat, view.y - Math.cos(view.turn) * flat, Math.max(1, view.z + Math.sin(view.tilt) * view.distance)];
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.73, 0.83, 0.89, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    const u = n => gl.getUniformLocation(program, n);
    gl.uniformMatrix4fv(u("m"), false, matrix(eye, w / h));
    gl.uniform3fv(u("eye"), eye);
    gl.enable(gl.CULL_FACE);
    gl.uniform1f(u("water"), 0);
    gl.bindVertexArray(scene.vao);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.polygonOffset(-2, -4);
    for (const d of scene.draws) {
      const film = d.texture.startsWith("d_");      // grass fringes, dirt and cracks lie on other surfaces
      for (const f of [gl.BLEND, gl.POLYGON_OFFSET_FILL]) film ? gl.enable(f) : gl.disable(f);
      gl.bindTexture(gl.TEXTURE_2D, d.image);
      gl.drawElements(gl.TRIANGLES, d.count, gl.UNSIGNED_INT, d.first * 4);
    }
    gl.disable(gl.BLEND); gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.disable(gl.CULL_FACE);
    gl.uniform1f(u("water"), 1);
    gl.bindVertexArray(scene.sea);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }
  function buffers(vertices, indices, floats = 6) {   // maps from older versions have 5: no sky light
    const vao = gl.createVertexArray(), v = gl.createBuffer(), all = [v];
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, v); gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, floats - 2, gl.FLOAT, false, floats * 4, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, floats * 4, floats * 4 - 8);
    if (indices) { const i = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, i); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW); all.push(i); }
    return [vao, all];
  }
  async function texture(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error("A texture of this map is missing.");
    const bitmap = await createImageBitmap(await r.blob()), t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    const ext = gl.getExtension("EXT_texture_filter_anisotropic");
    if (ext) gl.texParameterf(gl.TEXTURE_2D, ext.TEXTURE_MAX_ANISOTROPY_EXT, 8);
    return t;
  }
  function close() {
    if (!scene) return;
    scene.draws.forEach(d => gl.deleteTexture(d.image)); scene.buffers.forEach(b => gl.deleteBuffer(b));
    gl.deleteVertexArray(scene.vao); gl.deleteVertexArray(scene.sea);
    scene = null;
  }
  async function open(base, target) {
    if (!gl) setup(target);
    close();
    const reply = await fetch(base + "scene.json");
    if (!reply.ok) throw new Error("This map has no 3D preview. Generate it again.");
    const info = await reply.json(), data = await (await fetch(base + "scene.bin")).arrayBuffer();
    const images = await Promise.all(info.draws.map(d => texture(base + encodeURIComponent(d.texture) + ".png")));
    const floats = info.floats || 5;
    const [vao, a] = buffers(new Float32Array(data, 0, info.vertices * floats), new Uint32Array(data, info.vertices * floats * 4, info.indices), floats);
    const s = 9000, q = [[-s, -s], [s, -s], [s, s], [-s, -s], [s, s], [-s, s]].flatMap(([x, y]) => [x, y, 0, 1, 0, 0]);
    const [sea, b] = buffers(new Float32Array(q));
    scene = { vao, sea, buffers: [...a, ...b], draws: info.draws.map((d, i) => ({ ...d, image: images[i] })) };
    view = { x: 0, y: 0, z: 10, turn: 0.6, tilt: 0.5, distance: Math.max(info.half[0], 300) * 1.1 };
    draw();
  }
  return { open, close, set: v => { Object.assign(view, v); draw(); } };
})();
