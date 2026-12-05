"""Real depth-driven WebGL 2.5D Parallax Viewer component for Gradio Poster Lab.

Uploads the actual poster RGB image and the actual 16-bit depth closeness map (encoded
losslessly into RG channels of a PNG texture) to WebGL, and runs real 16-step Parallax
Occlusion Mapping (POM) in a GLSL fragment shader controlled by mouse/pointer tilt or sliders.
"""

from __future__ import annotations

import base64
import html
import io
from typing import Optional

import cv2
import numpy as np
from PIL import Image


def _encode_rgb_data_uri(image_rgb: np.ndarray, max_dim: int = 1024) -> tuple[str, int, int]:
    h, w = image_rgb.shape[:2]
    rgb = image_rgb
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        h, w = nh, nw
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", w, h


def _encode_16bit_depth_rg_data_uri(closeness_01: np.ndarray, target_w: int, target_h: int) -> str:
    """Losslessly pack uint16 closeness [0..65535] into R (high byte) & G (low byte) of PNG."""
    d = np.asarray(closeness_01, dtype=np.float32)
    if d.shape[:2] != (target_h, target_w):
        d = cv2.resize(d, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    u16 = np.rint(np.clip(d, 0.0, 1.0) * 65535.0).astype(np.uint16)
    hi = ((u16 >> 8) & 0xFF).astype(np.uint8)
    lo = (u16 & 0xFF).astype(np.uint8)
    zeros = np.zeros_like(hi)
    rg_rgb = np.stack([hi, lo, zeros], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rg_rgb, mode="RGB").save(buf, format="PNG", compress_level=1)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_webgl_parallax_html(
    image_rgb: np.ndarray,
    closeness_01: np.ndarray,
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    depth_strength: float = 1.0,
    max_shift_ratio: float = 0.025,
    focus_depth: float = 0.5,
    title: str = "Real-Depth WebGL Parallax Preview",
    subtitle: str = "",
    fallback_notice: Optional[str] = None,
    height_px: int = 560,
    max_texture_dim: int = 1024,
) -> str:
    """Return a self-contained Gradio HTML snippet (iframe srcdoc) running real GLSL POM."""
    color_uri, tw, th = _encode_rgb_data_uri(image_rgb, max_dim=max_texture_dim)
    depth_uri = _encode_16bit_depth_rg_data_uri(closeness_01, tw, th)

    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    fallback_badge = (
        f'<span class="badge warn">FLAT FALLBACK: {html.escape(fallback_notice)}</span>'
        if fallback_notice
        else '<span class="badge ok">16-BIT REAL DEPTH ACTIVE</span>'
    )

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
    letter-spacing: 0.02em;
  }}
  .badge.ok {{ background: #132e21; color: #3fb950; border: 1px solid #238636; }}
  .badge.warn {{ background: #3b2306; color: #f0883e; border: 1px solid #9e6a03; }}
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
  }}
  .stage:active {{ cursor: grabbing; }}
  canvas {{
    max-width: 100%;
    max-height: 100%;
    border-radius: 10px;
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.65);
    border: 1px solid #30363d;
    background: #000;
  }}
  .hud {{
    position: absolute;
    left: 16px;
    bottom: 14px;
    background: rgba(13, 17, 23, 0.82);
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 11px;
    color: #c9d1d9;
    pointer-events: none;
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
  label {{ display: inline-flex; align-items: center; gap: 5px; color: #8b949e; }}
</style>
</head>
<body>
  <div class="bar">
    <div><span class="title">{safe_title}</span><span class="sub">{safe_sub}</span></div>
    {fallback_badge}
  </div>
  <div class="stage" id="stage">
    <canvas id="glcanvas" width="{tw}" height="{th}"></canvas>
    <div class="hud" id="hud">拖动或移动鼠标观察 2.5D 真实深度视差 | yaw={yaw_deg:.1f}° pitch={pitch_deg:.1f}°</div>
  </div>
  <div class="controls">
    <button id="btnReset">重置视角</button>
    <label><input type="checkbox" id="chkHover" checked /> 鼠标跟随倾斜</label>
    <label><input type="checkbox" id="chkDepth" /> 叠加深度图</label>
    <span style="margin-left:auto;color:#8b949e;">Tex: {tw}×{th} | MaxShift: {max_shift_ratio:.3f} | Strength: {depth_strength:.2f}</span>
  </div>
<script>
(() => {{
  const canvas = document.getElementById('glcanvas');
  const stage = document.getElementById('stage');
  const hud = document.getElementById('hud');
  const chkHover = document.getElementById('chkHover');
  const chkDepth = document.getElementById('chkDepth');
  const btnReset = document.getElementById('btnReset');

  const gl = canvas.getContext('webgl', {{ antialias: true, preserveDrawingBuffer: true }});
  if (!gl) {{
    hud.textContent = 'WebGL 不可用，请使用下方服务器端真实渲染视差预览。';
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

  const fsSrc = `
    precision highp float;
    uniform sampler2D u_color;
    uniform sampler2D u_depthRG;
    uniform vec2 u_offset;
    uniform float u_strength;
    uniform float u_focus;
    uniform float u_showDepth;
    varying vec2 v_uv;

    float sampleDepth(vec2 uv) {{
      vec2 c = clamp(uv, 0.0, 1.0);
      vec4 rg = texture2D(u_depthRG, c);
      float raw16 = (rg.r * 255.0 * 256.0 + rg.g * 255.0) / 65535.0;
      return clamp(u_focus + (raw16 - u_focus) * u_strength, 0.0, 1.0);
    }}

    void main() {{
      // DepthFlow-inspired 2-stage coarse-to-fine ray-marching around focus plane
      const int COARSE_STEPS = 16;
      const int FINE_STEPS = 10;
      vec2 bestUV = v_uv;
      float hitH = 0.0;
      float prevH = 1.0;
      bool hit = false;

      // Stage 1: Forward coarse probe from near (1.0) to far (0.0)
      for (int i = 0; i <= COARSE_STEPS; i++) {{
        float layerH = 1.0 - float(i) / float(COARSE_STEPS);
        vec2 sampleUV = v_uv - (layerH - u_focus) * u_offset;
        float d = sampleDepth(sampleUV);
        if (!hit && d >= layerH) {{
          hitH = layerH;
          prevH = (i == 0) ? 1.0 : (1.0 - float(i - 1) / float(COARSE_STEPS));
          hit = true;
        }}
      }}

      if (hit) {{
        // Stage 2: Reverse fine search between [hitH, prevH] for crisp silhouette intersection
        float refinedH = hitH;
        for (int j = 1; j <= FINE_STEPS; j++) {{
          float h = mix(hitH, prevH, float(j) / float(FINE_STEPS));
          vec2 probeUV = v_uv - (h - u_focus) * u_offset;
          float d = sampleDepth(probeUV);
          if (d >= h) {{
            refinedH = h;
          }}
        }}
        bestUV = v_uv - (refinedH - u_focus) * u_offset;
      }} else {{
        bestUV = v_uv - (0.0 - u_focus) * u_offset;
      }}
      bestUV = clamp(bestUV, 0.0, 1.0);
      vec4 col = texture2D(u_color, bestUV);
      if (u_showDepth > 0.5) {{
        float dv = sampleDepth(bestUV);
        col = mix(col, vec4(dv, dv * 0.65, 1.0 - dv * 0.8, 1.0), 0.55);
      }}
      gl_FragColor = col;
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

  const uColor = gl.getUniformLocation(prog, 'u_color');
  const uDepth = gl.getUniformLocation(prog, 'u_depthRG');
  const uOffset = gl.getUniformLocation(prog, 'u_offset');
  const uStrength = gl.getUniformLocation(prog, 'u_strength');
  const uFocus = gl.getUniformLocation(prog, 'u_focus');
  const uShowDepth = gl.getUniformLocation(prog, 'u_showDepth');

  function makeTex(unit, img, linear) {{
    const t = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, linear ? gl.LINEAR : gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, linear ? gl.LINEAR : gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    return t;
  }}

  let yaw = {float(yaw_deg):.4f};
  let pitch = {float(pitch_deg):.4f};
  const maxShift = {float(max_shift_ratio):.6f};
  const strength = {float(depth_strength):.4f};
  const focus = {float(focus_depth):.4f};
  const aspect = {float(tw) / float(th):.6f};
  let ready = 0;

  function draw() {{
    if (ready < 2) return;
    gl.viewport(0, 0, canvas.width, canvas.height);
    const refSin = Math.sin(15.0 * Math.PI / 180.0);
    const vx = Math.max(-1.5, Math.min(1.5, Math.sin(yaw * Math.PI / 180.0) / refSin));
    const vy = Math.max(-1.5, Math.min(1.5, Math.sin(pitch * Math.PI / 180.0) / refSin));
    const ox = Math.max(-maxShift, Math.min(maxShift, vx * maxShift));
    const oy = Math.max(-maxShift, Math.min(maxShift, vy * maxShift)) * aspect;

    gl.uniform1i(uColor, 0);
    gl.uniform1i(uDepth, 1);
    gl.uniform2f(uOffset, ox, oy);
    gl.uniform1f(uStrength, strength);
    gl.uniform1f(uFocus, focus);
    gl.uniform1f(uShowDepth, chkDepth.checked ? 1.0 : 0.0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    hud.textContent = `真实 16-bit 深度 POM 视差 | yaw=${{yaw.toFixed(1)}}° pitch=${{pitch.toFixed(1)}}°`;
  }}

  const imgColor = new Image();
  const imgDepth = new Image();
  imgColor.onload = () => {{ makeTex(0, imgColor, true); ready++; draw(); }};
  imgDepth.onload = () => {{ makeTex(1, imgDepth, false); ready++; draw(); }};
  imgColor.src = "{color_uri}";
  imgDepth.src = "{depth_uri}";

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
  chkDepth.addEventListener('change', draw);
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
