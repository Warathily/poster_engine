"""V2 True Multi-Layer 2.5D WebGL Compositor (Premultiplied Alpha + Per-Layer DepthFlow Relief).

Upgrades from V1:
1. Premultiplied Alpha end-to-end:
   - Downsampling Straight-Alpha RGBA layers in premultiplied space eliminates dark edge halos.
   - WebGL uploads color layers with `UNPACK_PREMULTIPLY_ALPHA_WEBGL = true` and composites via
     canonical Porter-Duff `gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)`.
2. Per-Layer Independent 16-bit Depth Maps (`layer.depth_map_01`) with DepthFlow-inspired
   2-stage coarse-to-fine ray-marching on spatial layers (`is_rigid=False`), while keeping
   typography and isolated rigid subjects (`is_rigid=True`) 100% distortion-free!
3. Also provides `render_multilayer_parallax_view(...)` for deterministic offscreen Python
   rendering of any `MultiLayerStack` at exact `(yaw_deg, pitch_deg, max_shift_ratio)` for
   Phase 5 side-by-side ablation grids and visual verification.
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from poster_engine.layers.seethrough_backend import MultiLayerStack


def _resize_rgba_premultiplied(rgba: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize Straight-Alpha RGBA safely in premultiplied color space (zero dark-edge fringing)."""
    h, w = rgba.shape[:2]
    if (w, h) == (target_w, target_h):
        return rgba
    rgb = rgba[:, :, :3].astype(np.float32)
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb_pre = rgb * a

    interp = cv2.INTER_AREA if (target_w < w or target_h < h) else cv2.INTER_LINEAR
    rgb_pre_r = cv2.resize(rgb_pre, (target_w, target_h), interpolation=interp)
    a_r = cv2.resize(a[:, :, 0], (target_w, target_h), interpolation=interp)[:, :, None]

    # Recover Straight Alpha cleanly for PNG encoding
    safe_a = np.maximum(a_r, 1e-4)
    rgb_straight = np.where(a_r > 0.004, rgb_pre_r / safe_a, 0.0)
    rgb_u8 = np.clip(np.rint(rgb_straight), 0, 255).astype(np.uint8)
    a_u8 = np.clip(np.rint(a_r * 255.0), 0, 255).astype(np.uint8)
    return np.concatenate([rgb_u8, a_u8], axis=-1)


def _encode_layer_data_uri(rgba: np.ndarray, target_w: int, target_h: int, opaque: bool) -> str:
    h, w = rgba.shape[:2]
    if opaque:
        arr = rgba[:, :, :3]
        if (w, h) != (target_w, target_h):
            interp = cv2.INTER_AREA if (target_w < w or target_h < h) else cv2.INTER_LINEAR
            arr = cv2.resize(arr, (target_w, target_h), interpolation=interp)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    arr_rgba = _resize_rgba_premultiplied(rgba, target_w, target_h)
    buf = io.BytesIO()
    Image.fromarray(arr_rgba, mode="RGBA").save(buf, format="PNG", compress_level=1)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _encode_depth_16bit_rg(closeness_01: np.ndarray, target_w: int, target_h: int) -> str:
    d = np.asarray(closeness_01, dtype=np.float32)
    if d.shape[:2] != (target_h, target_w):
        d = cv2.resize(d, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    u16 = np.rint(np.clip(d, 0.0, 1.0) * 65535.0).astype(np.uint16)
    hi = ((u16 >> 8) & 0xFF).astype(np.uint8)
    lo = (u16 & 0xFF).astype(np.uint8)
    rg = np.stack([hi, lo, np.zeros_like(hi)], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rg, mode="RGB").save(buf, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_multilayer_parallax_view(
    stack: MultiLayerStack,
    *,
    yaw_deg: float = 10.0,
    pitch_deg: float = 0.0,
    depth_strength: float = 1.0,
    max_shift_ratio: float = 0.025,
    focus_depth: float = 0.45,
    enable_per_layer_depth: bool = True,
    preview_max_dim: int = 960,
) -> np.ndarray:
    """Deterministic Python/NumPy renderer matching the V2 WebGL compositor (Premultiplied Alpha).

    Used for side-by-side Phase 5 regression comparisons at identical viewing angles & shift strength.
    """
    cw, ch = stack.canvas_width, stack.canvas_height
    if max(cw, ch) > preview_max_dim:
        scale = preview_max_dim / float(max(cw, ch))
        tw, th = max(64, int(round(cw * scale))), max(64, int(round(ch * scale)))
    else:
        tw, th = cw, ch

    ref_sin = math.sin(math.radians(15.0))
    vx = max(-1.4, min(1.4, math.sin(math.radians(yaw_deg)) / ref_sin))
    vy = max(-1.4, min(1.4, math.sin(math.radians(pitch_deg)) / ref_sin))
    aspect = float(tw) / float(th)
    overscan = 1.0 + min(0.09, max_shift_ratio * depth_strength * 2.2)

    xs = np.linspace(0.0, 1.0, tw, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, th, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    base_u = (grid_x - 0.5) / overscan + 0.5
    base_v = (grid_y - 0.5) / overscan + 0.5

    # Premultiplied float32 canvas [0..1]
    canvas_rgb = np.zeros((th, tw, 3), dtype=np.float32)

    for layer in stack.layers:
        if not layer.visible:
            continue
        rgba_r = _resize_rgba_premultiplied(layer.rgba, tw, th)
        rgb_f = rgba_r[:, :, :3].astype(np.float32) / 255.0
        a_f = rgba_r[:, :, 3:4].astype(np.float32) / 255.0
        rgb_pre = rgb_f * a_f

        rel_d = (float(layer.closeness) - focus_depth) * depth_strength
        sx = max(-max_shift_ratio * 1.4, min(max_shift_ratio * 1.4, rel_d * vx * max_shift_ratio * 1.6))
        sy = max(-max_shift_ratio * 1.4, min(max_shift_ratio * 1.4, rel_d * vy * max_shift_ratio * 1.6)) * aspect

        u = base_u - sx
        v = base_v - sy

        d_map = layer.depth_map_01
        if d_map is None and layer.is_background:
            d_map = stack.background_depth_01
        if (
            enable_per_layer_depth
            and layer.allow_depth_warp
            and (not layer.is_rigid)
            and d_map is not None
        ):
            d_r = cv2.resize(d_map.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
            # Bounded intra-layer depth relief relative to layer base closeness
            delta = np.clip(d_r - float(layer.closeness), -0.22, 0.22) * depth_strength
            u = u - delta * (vx * max_shift_ratio * 0.85)
            v = v - delta * (vy * max_shift_ratio * 0.85 * aspect)

        map_x = (u * (tw - 1)).astype(np.float32)
        map_y = (v * (th - 1)).astype(np.float32)

        border_m = cv2.BORDER_REPLICATE if layer.is_background else cv2.BORDER_CONSTANT
        warped_pre = cv2.remap(rgb_pre, map_x, map_y, cv2.INTER_LINEAR, borderMode=border_m, borderValue=(0, 0, 0))
        warped_a = cv2.remap(a_f[:, :, 0], map_x, map_y, cv2.INTER_LINEAR, borderMode=border_m, borderValue=0.0)[:, :, None]

        # Canonical Premultiplied Porter-Duff SrcOver: out = src_pre + dst * (1 - src_a)
        canvas_rgb = warped_pre + canvas_rgb * (1.0 - warped_a)

    return np.clip(np.rint(canvas_rgb * 255.0), 0, 255).astype(np.uint8)


def build_multilayer_webgl_html(
    stack: MultiLayerStack,
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    depth_strength: float = 1.0,
    max_shift_ratio: float = 0.025,
    focus_depth: float = 0.45,
    title: str = "V2 Multi-Layer 2.5D Parallax",
    subtitle: str = "",
    height_px: int = 580,
    max_texture_dim: int = 960,
    enable_bg_depth_warp: bool = True,
) -> str:
    """Return a self-contained Gradio iframe running V2 Premultiplied Multi-Layer + Per-Layer DepthFlow WebGL."""
    cw, ch = stack.canvas_width, stack.canvas_height
    if max(cw, ch) > max_texture_dim:
        scale = max_texture_dim / float(max(cw, ch))
        tw, th = max(64, int(round(cw * scale))), max(64, int(round(ch * scale)))
    else:
        tw, th = cw, ch

    layers_payload = []
    any_layer_depth = False
    for idx, layer in enumerate(stack.layers):
        opaque = layer.is_background and bool(np.all(layer.rgba[:, :, 3] >= 250))
        uri = _encode_layer_data_uri(layer.rgba, tw, th, opaque=opaque)

        d_map = layer.depth_map_01
        if d_map is None and layer.is_background and stack.background_depth_01 is not None:
            d_map = stack.background_depth_01

        depth_uri = ""
        if (
            enable_bg_depth_warp
            and layer.allow_depth_warp
            and (not layer.is_rigid)
            and d_map is not None
        ):
            depth_uri = _encode_depth_16bit_rg(d_map, tw, th)
            any_layer_depth = True

        layers_payload.append(
            {
                "id": idx,
                "name": layer.name,
                "closeness": round(float(layer.closeness), 4),
                "is_bg": bool(layer.is_background),
                "is_rigid": bool(layer.is_rigid),
                "allow_depth_warp": bool(layer.allow_depth_warp),
                "visible": bool(layer.visible),
                "src": uri,
                "depth_src": depth_uri,
            }
        )

    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle or f"{len(layers_payload)} layers · {stack.source_type}")
    badge_label = (
        f"LDI DEPTH-AWARE ({len(layers_payload)} LAYERS)"
        if stack.source_type == "ldi_depth_layers"
        else f"MULTI-LAYER V2 ({len(layers_payload)} LAYERS)"
    )
    layers_json = json.dumps(layers_payload, ensure_ascii=False)

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #0d1117;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }}
  .bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 8px 12px;
    background: #161b22;
    border-bottom: 1px solid #30363d;
    font-size: 12px;
  }}
  .title {{ font-weight: 600; color: #f0f6fc; }}
  .sub {{ color: #8b949e; margin-left: 8px; }}
  .badge {{
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    background: #122d42;
    color: #58a6ff;
    border: 1px solid #1f6feb;
  }}
  .main {{
    flex: 1;
    display: flex;
    min-height: 0;
  }}
  .stage {{
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    padding: 12px;
    overflow: hidden;
    cursor: grab;
    user-select: none;
    perspective: 1100px;
  }}
  .stage:active {{ cursor: grabbing; }}
  canvas {{
    max-width: 100%;
    max-height: 100%;
    border-radius: 10px;
    box-shadow: 0 20px 48px rgba(0, 0, 0, 0.7);
    border: 1px solid #30363d;
    background: #0a0c10;
    transition: transform 0.04s linear;
  }}
  .hud {{
    position: absolute;
    left: 16px;
    bottom: 14px;
    background: rgba(13, 17, 23, 0.85);
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 11px;
    color: #c9d1d9;
    pointer-events: none;
  }}
  .drawer {{
    width: 196px;
    background: #13171f;
    border-left: 1px solid #30363d;
    padding: 8px;
    overflow-y: auto;
    font-size: 11px;
  }}
  .drawer h4 {{
    color: #8b949e;
    margin-bottom: 6px;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .layer-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    padding: 4px 5px;
    border-radius: 5px;
    margin-bottom: 3px;
    background: #1b212c;
  }}
  .layer-row label {{
    display: flex;
    align-items: center;
    gap: 5px;
    color: #e6edf3;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    cursor: pointer;
  }}
  .ztag {{
    color: #79c0ff;
    font-family: ui-monospace, monospace;
    font-size: 10px;
    flex-shrink: 0;
  }}
  .rtag {{
    color: #3fb950;
    font-size: 9px;
    margin-left: 2px;
  }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 6px 12px;
    background: #161b22;
    border-top: 1px solid #30363d;
    font-size: 12px;
  }}
  button {{
    background: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px 10px;
    cursor: pointer;
    font-size: 11px;
  }}
  button:hover {{ background: #30363d; }}
  .controls label {{ display: inline-flex; align-items: center; gap: 5px; color: #8b949e; }}
</style>
</head>
<body>
  <div class="bar">
    <div><span class="title">{safe_title}</span><span class="sub">{safe_sub}</span></div>
    <span class="badge">{badge_label}</span>
  </div>
  <div class="main">
    <div class="stage" id="stage">
      <canvas id="glcanvas" width="{tw}" height="{th}"></canvas>
      <div class="hud" id="hud">V2 预乘 Alpha 多层视差（文字刚性保护 + 层内独立深度）| yaw={yaw_deg:.1f}° pitch={pitch_deg:.1f}°</div>
    </div>
    <div class="drawer" id="drawer">
      <h4>图层栈 (前 → 后)</h4>
    </div>
  </div>
  <div class="controls">
    <button id="btnReset">重置视角</button>
    <label><input type="checkbox" id="chkHover" checked /> 鼠标跟随</label>
    <label><input type="checkbox" id="chkTilt" checked /> 3D 卡片微倾</label>
    <label><input type="checkbox" id="chkLayerDepth" {"checked" if any_layer_depth else "disabled"} /> 层内独立深度 (DepthFlow)</label>
    <span style="margin-left:auto;color:#8b949e;">{tw}×{th} | MaxShift: {max_shift_ratio:.3f}</span>
  </div>
<script>
(() => {{
  const LAYERS = {layers_json};
  const canvas = document.getElementById('glcanvas');
  const stage = document.getElementById('stage');
  const hud = document.getElementById('hud');
  const drawer = document.getElementById('drawer');
  const chkHover = document.getElementById('chkHover');
  const chkTilt = document.getElementById('chkTilt');
  const chkLayerDepth = document.getElementById('chkLayerDepth');
  const btnReset = document.getElementById('btnReset');

  const gl = canvas.getContext('webgl', {{ antialias: true, alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: true }});
  if (!gl) {{
    hud.textContent = 'WebGL 不可用';
    return;
  }}

  const vsSrc = `
    attribute vec2 a_pos;
    varying vec2 v_uv;
    void main() {{
      v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
      gl_Position = vec4(a_pos, 0.0, 1.0);
    }}
  `;

  // V2 Premultiplied-Alpha Fragment Shader with DepthFlow 2-stage coarse-to-fine
  // intra-layer relief for spatial strata (u_useLayerDepth > 0.5) and 100% rigid
  // translation for protected text layers (u_useLayerDepth < 0.5).
  const fsSrc = `
    precision highp float;
    uniform sampler2D u_tex;
    uniform sampler2D u_layerDepthRG;
    uniform vec2 u_shift;
    uniform float u_zoom;
    uniform float u_useLayerDepth;
    uniform float u_layerBaseZ;
    uniform vec2 u_intraOffset;
    uniform float u_isBg;
    varying vec2 v_uv;

    float sampleLayerDepth(vec2 uv) {{
      vec4 rg = texture2D(u_layerDepthRG, clamp(uv, 0.0, 1.0));
      return (rg.r * 255.0 * 256.0 + rg.g * 255.0) / 65535.0;
    }}

    void main() {{
      vec2 baseUV = (v_uv - 0.5) / u_zoom + 0.5;
      vec2 uv = baseUV - u_shift;

      if (u_useLayerDepth > 0.5) {{
        // DepthFlow-inspired 2-stage coarse-to-fine ray-marching within this layer's local depth band
        const int COARSE = 6;
        const int FINE = 6;
        float loH = clamp(u_layerBaseZ - 0.22, 0.0, 1.0);
        float hiH = clamp(u_layerBaseZ + 0.22, 0.0, 1.0);
        float hitH = u_layerBaseZ;
        float prevH = hiH;
        bool found = false;

        for (int i = 0; i <= COARSE; i++) {{
          float h = mix(hiH, loH, float(i) / float(COARSE));
          vec2 probeUV = uv - (h - u_layerBaseZ) * u_intraOffset;
          float d = clamp(sampleLayerDepth(probeUV), loH, hiH);
          if (!found && d >= h) {{
            hitH = h;
            prevH = (i == 0) ? hiH : mix(hiH, loH, float(i - 1) / float(COARSE));
            found = true;
          }}
        }}

        if (found) {{
          // Stage 2: reverse fine search between [hitH, prevH]
          float bestH = hitH;
          for (int j = 1; j <= FINE; j++) {{
            float h = mix(hitH, prevH, float(j) / float(FINE));
            vec2 probeUV = uv - (h - u_layerBaseZ) * u_intraOffset;
            float d = clamp(sampleLayerDepth(probeUV), loH, hiH);
            if (d >= h) {{
              bestH = h;
            }}
          }}
          uv = uv - (bestH - u_layerBaseZ) * u_intraOffset;
        }} else {{
          float d0 = clamp(sampleLayerDepth(uv), loH, hiH);
          uv = uv - (d0 - u_layerBaseZ) * u_intraOffset;
        }}
      }}

      if (u_isBg > 0.5) {{
        uv = clamp(uv, 0.0, 1.0);
      }} else if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {{
        gl_FragColor = vec4(0.0);
        return;
      }}
      gl_FragColor = texture2D(u_tex, uv);
    }}
  `;

  function compile(type, src) {{
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return s;
  }}

  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  gl.useProgram(prog);

  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
  const locPos = gl.getAttribLocation(prog, 'a_pos');
  gl.enableVertexAttribArray(locPos);
  gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 0, 0);

  const uTex = gl.getUniformLocation(prog, 'u_tex');
  const uLayerDepth = gl.getUniformLocation(prog, 'u_layerDepthRG');
  const uShift = gl.getUniformLocation(prog, 'u_shift');
  const uZoom = gl.getUniformLocation(prog, 'u_zoom');
  const uUseLayerDepth = gl.getUniformLocation(prog, 'u_useLayerDepth');
  const uLayerBaseZ = gl.getUniformLocation(prog, 'u_layerBaseZ');
  const uIntraOffset = gl.getUniformLocation(prog, 'u_intraOffset');
  const uIsBg = gl.getUniformLocation(prog, 'u_isBg');

  // Canonical Premultiplied Alpha blending (eliminates black/grey halos around text & edges!)
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  function createTex(img, linear, premultiply) {{
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, premultiply ? 1 : 0);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, linear ? gl.LINEAR : gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, linear ? gl.LINEAR : gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    return t;
  }}

  const state = LAYERS.map(l => ({{ ...l, tex: null, depthTex: null }}));
  let loadedCount = 0;
  const totalToLoad = state.reduce((acc, item) => acc + 1 + (item.depth_src ? 1 : 0), 0);

  // Build layer visibility drawer (front -> back)
  [...state].reverse().forEach(item => {{
    const row = document.createElement('div');
    row.className = 'layer-row';
    const lbl = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = item.visible;
    cb.addEventListener('change', () => {{ item.visible = cb.checked; draw(); }});
    const txt = document.createElement('span');
    txt.textContent = item.name;
    lbl.appendChild(cb);
    lbl.appendChild(txt);
    const z = document.createElement('span');
    z.className = 'ztag';
    const tagHtml = item.depth_src
      ? '<span class="rtag">D</span>'
      : (item.is_rigid ? '<span class="rtag">R</span>' : (!item.allow_depth_warp ? '<span class="rtag">L</span>' : ''));
    z.innerHTML = `z=${{item.closeness.toFixed(2)}}` + tagHtml;
    row.appendChild(lbl);
    row.appendChild(z);
    drawer.appendChild(row);
  }});

  let yaw = {float(yaw_deg):.4f};
  let pitch = {float(pitch_deg):.4f};
  const maxShift = {float(max_shift_ratio):.6f};
  const strength = {float(depth_strength):.4f};
  const focus = {float(focus_depth):.4f};
  const aspect = {float(tw) / float(th):.6f};

  function draw() {{
    if (loadedCount < totalToLoad) return;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.05, 0.06, 0.08, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const refSin = Math.sin(15.0 * Math.PI / 180.0);
    const vx = Math.max(-1.4, Math.min(1.4, Math.sin(yaw * Math.PI / 180.0) / refSin));
    const vy = Math.max(-1.4, Math.min(1.4, Math.sin(pitch * Math.PI / 180.0) / refSin));

    if (chkTilt.checked) {{
      canvas.style.transform = `rotateY(${{(yaw * 0.45).toFixed(2)}}deg) rotateX(${{(-pitch * 0.45).toFixed(2)}}deg)`;
    }} else {{
      canvas.style.transform = 'none';
    }}

    const overscan = 1.0 + Math.min(0.09, maxShift * strength * 2.2);
    gl.uniform1f(uZoom, overscan);
    gl.uniform1i(uTex, 0);
    gl.uniform1i(uLayerDepth, 1);

    for (const item of state) {{
      if (!item.visible || !item.tex) continue;
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, item.tex);

      const relD = (item.closeness - focus) * strength;
      const sx = Math.max(-maxShift * 1.4, Math.min(maxShift * 1.4, relD * vx * maxShift * 1.6));
      const sy = Math.max(-maxShift * 1.4, Math.min(maxShift * 1.4, relD * vy * maxShift * 1.6)) * aspect;
      gl.uniform2f(uShift, sx, sy);
      gl.uniform1f(uLayerBaseZ, item.closeness);
      gl.uniform1f(uIsBg, item.is_bg ? 1.0 : 0.0);

      const useD = (!item.is_rigid && item.allow_depth_warp && item.depthTex && chkLayerDepth.checked) ? 1.0 : 0.0;
      gl.uniform1f(uUseLayerDepth, useD);
      if (useD > 0.5) {{
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, item.depthTex);
        gl.uniform2f(uIntraOffset, vx * maxShift * strength * 0.85, vy * maxShift * strength * 0.85 * aspect);
      }} else {{
        gl.uniform2f(uIntraOffset, 0.0, 0.0);
      }}

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }}

    hud.textContent = `V2 预乘 Alpha 多层视差（文字刚性 + 独立层深度）| yaw=${{yaw.toFixed(1)}}° pitch=${{pitch.toFixed(1)}}°`;
  }}

  state.forEach(item => {{
    const img = new Image();
    img.onload = () => {{ item.tex = createTex(img, true, true); loadedCount++; draw(); }};
    img.src = item.src;

    if (item.depth_src) {{
      const dimg = new Image();
      dimg.onload = () => {{ item.depthTex = createTex(dimg, false, false); loadedCount++; draw(); }};
      dimg.src = item.depth_src;
    }}
  }});

  let dragging = false;
  function updateFromEvent(e) {{
    const r = canvas.getBoundingClientRect();
    const nx = ((e.clientX - r.left) / Math.max(1, r.width)) * 2.0 - 1.0;
    const ny = ((e.clientY - r.top) / Math.max(1, r.height)) * 2.0 - 1.0;
    yaw = Math.max(-15, Math.min(15, nx * 12.0));
    pitch = Math.max(-15, Math.min(15, ny * 12.0));
    draw();
  }}

  stage.addEventListener('pointerdown', (e) => {{ dragging = true; updateFromEvent(e); }});
  window.addEventListener('pointerup', () => {{ dragging = false; }});
  stage.addEventListener('pointermove', (e) => {{
    if (dragging || chkHover.checked) updateFromEvent(e);
  }});
  chkTilt.addEventListener('change', draw);
  chkLayerDepth.addEventListener('change', draw);
  btnReset.addEventListener('click', () => {{ yaw = 0; pitch = 0; draw(); }});
}})();
</script>
</body>
</html>"""

    escaped = html.escape(doc, quote=True)
    return (
        f'<iframe srcdoc="{escaped}" '
        f'style="width:100%;height:{int(height_px)}px;border:1px solid #30363d;border-radius:10px;background:#0d1117;" '
        f'sandbox="allow-scripts"></iframe>'
    )
