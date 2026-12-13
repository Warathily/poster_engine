'use strict';
const $ = (q, root = document) => root.querySelector(q);
const escapeHTML = v => String(v ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const E = escapeHTML;

const labels = {
  queued:'等待开始', running:'处理中', paused:'已暂停', cancelled:'已停止',
  completed:'已完成', needs_attention:'待处理', searching:'检索中',
  reviewing:'筛选中', downloading:'下载中', waiting:'待确认',
  failed:'失败', config_error:'需配置凭据', partial:'部分完成'
};
const scriptLabels = {
  simplified:'简体中文', traditional:'繁体中文', mixed:'简繁混排',
  shared:'仅共用字', unclear:'无法确认'
};
const mediaLabels = {movie:'电影', tv:'剧集', anime:'番剧'};

const ICONS = {
  plus:'<path d="M12 5v14M5 12h14"/>',
  folder:'<path d="M3 6a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  more:'<circle cx="12" cy="12" r="1.4"/><circle cx="19" cy="12" r="1.4"/><circle cx="5" cy="12" r="1.4"/>',
  chevron:'<path d="m6 9 6 6 6-6"/>',
  chevronLeft:'<path d="m15 18-6-6 6-6"/>',
  external:'<path d="M14 5h5v5M10 14 19 5M19 13v4a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h4"/>',
  close:'<path d="M18 6 6 18M6 6l12 12"/>',
  eye:'<path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6Z"/><circle cx="12" cy="12" r="3"/>',
  eyeOff:'<path d="M3 3l18 18M10.6 10.6a2.5 2.5 0 0 0 3.5 3.5M9.9 4.2A10.4 10.4 0 0 1 12 4c6.5 0 10 8 10 8a17 17 0 0 1-3.2 4.3M6.6 6.6A17 17 0 0 0 2 12s3.5 8 10 8a10.4 10.4 0 0 0 4.4-.9"/>',
  search:'<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
  flip:'<path d="M7 16V4m0 0L3 8m4-4 4 4M17 8v12m0 0 4-4m-4 4-4-4"/>',
  copy:'<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
  check:'<path d="m5 12 5 5L20 7"/>',
  list:'<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>'
};

function icon(name, cls = 'icon') {
  return `<svg class="${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ''}</svg>`;
}

let token = '', settings = {}, state = {jobs:[],items:[],posters:[]}, page = 'tasks';
let composeOpen = false;
let draft = '', batchTitle = '', galleryQuery = '', galleryKind = 'all', archiveKind = 'all', previousState = '', polling = false, showArchived = false;
const desktopMode = Boolean(window.posterDesktop);
const expanded = new Set();
let taskView = 'current', taskViewInitialized = false, selectedTaskId = '';
const flippedCards = new Set();
const expandedSeries = new Set();
const seriesMotions = new WeakMap();
let activeSeriesMotions = 0;
let posterReviewCards = false;
let resumeAvailable = false;

const RHINE_GRID_LIMIT = 144;
const RHINE_HERO_LIMIT = 1;
const rhine = {
  columns: [],
  colMemory: {},
  lanePos: 0, laneTarget: 0, laneVel: 0, activeLane: 0,
  pos: 0, target: 0, vel: 0, activeSlot: 0,
  shoulderPos: 0, shoulderVel: 0, shoulderLane: 0, shoulderLaneVel: 0,
  coast: null,
  inspectYaw: 0, inspectYawTarget: 0, dragStartYaw: 0,
  detailOpen: false, detailMix: 0, detailSlot: 0, detailLane: 0, flipMix: 0,
  hoveredSlot: null,
  hoveredLane: null,
  hoverMix: new Map(),
  extractMix: new Map(),
  pulses: [],
  parX: 0, parY: 0, parTargetX: 0, parTargetY: 0,
  idleGain: 0, lastInteractAt: 0, lastIdlePaintAt: 0,
  rollDir: 1, lastHudSig: '',
  theme: 'light',
  raf: 0, lastFrameAt: 0, layoutAt: 0, layoutSize: '',
  dragDown: false, dragMoved: false, dragMode: '', dragPointerId: null, suppressClickUntil: 0,
  dragStartX: 0, dragStartY: 0, dragLastTime: 0,
  dragStartPos: 0, dragStartLane: 0, dragMap: null, dragSamples: [],
  cards: [],
  dom: null, cellMap: new Map(), freeCells: [], visibleCells: [], frustumAt: 0,
  resizeObserver: null, visHandler: null
};

/* Archive sound and motion adapted from https://github.com/LBEILC/RhineLabUI
MIT License

Copyright (c) 2026 LBEILC

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
const archiveAudio = {
  enabled: true,
  context: null,
  last: new Map(),
  start() {
    if (!this.enabled || !window.AudioContext || document.hidden) return;
    try {
      if (!this.context) {
        const c = new AudioContext({ latencyHint: 'interactive' });
        this.output = c.createGain();
        this.output.gain.value = .55;
        this.output.connect(c.destination);
        this.noise = c.createBuffer(1, Math.ceil(c.sampleRate * .3), c.sampleRate);
        const samples = this.noise.getChannelData(0);
        for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
        this.context = c;
      }
      if (this.context.state === 'suspended') this.context.resume().catch(() => {});
      return this.context;
    } catch { return null; }
  },
  close() {
    this.context?.close().catch(() => {});
    this.context = this.output = this.noise = null;
    this.last.clear();
  },
  play(type, pan = 0) {
    if (page !== 'archive') return;
    const c = this.start();
    if (!c || (c.state !== 'running' && !navigator.userActivation.isActive)) return;
    const at = c.currentTime + .004;
    const interval = type === 'tick' || type === 'column' ? .055 : .12;
    if (at - (this.last.get(type) ?? -Infinity) < interval) return;
    this.last.set(type, at);
    const bus = c.createStereoPanner();
    bus.pan.value = pan;
    bus.connect(this.output);
    let active = 0;
    const sound = (hz, volume, seconds, delay, attack, noiseTo = 0) => {
      const start = at + delay;
      const src = noiseTo ? c.createBufferSource() : c.createOscillator();
      const envelope = c.createGain();
      if (noiseTo) {
        src.buffer = this.noise;
        const band = c.createBiquadFilter();
        band.type = 'bandpass';
        band.Q.value = .8;
        band.frequency.setValueAtTime(hz, start);
        band.frequency.exponentialRampToValueAtTime(noiseTo, start + seconds);
        src.connect(band).connect(envelope);
      } else {
        src.frequency.value = hz;
        src.connect(envelope);
      }
      envelope.gain.setValueAtTime(0, start);
      envelope.gain.linearRampToValueAtTime(volume, start + Math.min(attack, seconds * .3));
      envelope.gain.exponentialRampToValueAtTime(.00001, start + seconds);
      envelope.gain.linearRampToValueAtTime(0, start + seconds + .012);
      envelope.connect(bus);
      active++;
      src.onended = () => {
        src.disconnect();
        envelope.disconnect();
        if (!--active) bus.disconnect();
      };
      src.start(start);
      src.stop(start + seconds + .015);
    };
    const glass = (hz, gain, decay, delay = 0) => {
      for (const [ratio, amplitude, duration] of [[1,1,1],[1.47,.39,.66],[2.09,.21,.4],[2.73,.095,.25],[3.86,.035,.15]]) {
        if (hz * ratio <= Math.min(8500, c.sampleRate * .42))
          sound(hz * ratio, gain * amplitude, decay * duration, delay, .0012);
      }
      sound(4800, gain * .24, .013, delay, .0008, 3600);
    };
    switch (type) {
      case 'tick': glass(1680, .064, .24); break;
      case 'column': glass(1280, .065, .32); glass(2050, .016, .18, .045); break;
      case 'open':
        glass(1150, .071, .58);
        glass(2180, .025, .36, .16);
        sound(3100, .014, .25, .035, .025, 4400);
        break;
      case 'back': glass(1120, .066, .22); sound(560, .012, .1, .025, .002); break;
      case 'ui-tick': sound(1500, .042, .036, 0, .003, 1200); sound(820, .022, .052, 0, .003); break;
    }
  }
};

function rhineSetStyle(el, name, value) {
  let cache = el._s;
  if (!cache) cache = el._s = {};
  if (cache[name] !== value) {
    cache[name] = value;
    el.style[name] = value;
  }
}

function rhineFmtAlpha(v) {
  if (v <= 0.001) return '0';
  if (v >= 0.999) return '1';
  return String(Math.round(v * 50) / 50);
}

function rhineHexToRgb(hex) {
  const m = hex.trim().match(/^#?([0-9a-f]{6})$/i);
  if (!m) return [235, 231, 222];
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function rhineMixRgb(a, b, t) {
  const k = Math.max(0, Math.min(1, t));
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * k)},${Math.round(a[1] + (b[1] - a[1]) * k)},${Math.round(a[2] + (b[2] - a[2]) * k)})`;
}

function rhineWrap(k, len) {
  if (!len) return 0;
  return ((k % len) + len) % len;
}

function rhineSmooth(v) {
  const c = Math.max(0, Math.min(1, v));
  return c * c * c * (10 + c * (-15 + 6 * c));
}

function rhineSpring(value, velocity, target, rate, dt) {
  const delta = value - target;
  const impulse = velocity + rate * delta;
  const decay = Math.exp(-rate * dt);
  return [
    target + (delta + impulse * dt) * decay,
    (velocity - rate * impulse * dt) * decay
  ];
}

function rhineRippleY(slotIdx, laneIdx, nowSec, unit) {
  let sum = 0;
  for (let i = 0; i < rhine.pulses.length; i++) {
    const p = rhine.pulses[i];
    const age = nowSec - p.time;
    if (age <= 0 || age > 3.2) continue;
    const dist = Math.hypot(slotIdx - p.row, (laneIdx - p.lane) * 2.2);
    const phase = dist - age * 8;
    const bell = Math.exp(-0.5 * Math.pow(phase / 3.4, 2));
    sum -= .8 * unit * rhineSmooth(age / .2) * Math.exp(-age * 1.15) * Math.cos(phase * .58) * bell;
  }
  return Math.max(-0.6 * unit, Math.min(0.6 * unit, sum));
}

function rhineBreathingY(slotIdx, laneIdx, nowSec, unit) {
  if (rhine.idleGain < 0.004) return 0;
  const w1 = 0.075 * Math.sin(nowSec * Math.PI * 2 / 8 + slotIdx * 0.3 - laneIdx * 0.45);
  const w2 = 0.027 * Math.sin(nowSec * Math.PI * 2 / 13 - slotIdx * 0.17 + laneIdx * 0.3);
  return (w1 + w2) * unit * rhine.idleGain;
}

// Reference: eh() is the standing ridge, separate from its travelling selection pulse.
// Convert its world units to our portrait case height; keep all existing CSS materials.
function rhineShoulderY(row, lane, unit) {
  const distance = row - rhine.shoulderPos;
  const ridge = Math.max(-0.42, 2.15 - 0.17 * (Math.sqrt(distance * distance + 1) - 1));
  const laneDistance = (lane - rhine.shoulderLane) / 0.55;
  return -ridge * unit * (0.25 + 0.75 * Math.exp(-0.5 * laneDistance * laneDistance));
}

function rhineTouchInteraction() {
  rhine.lastInteractAt = performance.now();
}

function rhineCurrentColumn(laneIdx = Math.round(rhine.laneTarget)) {
  if (!rhine.columns.length) return null;
  return rhine.columns[rhineWrap(laneIdx, rhine.columns.length)];
}

function notify(message) {
  const toast = $('#toast');
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(notify.timer);
  notify.timer = setTimeout(() => toast.classList.remove('show'), 4500);
}

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method:'POST',
    headers:{'Content-Type':'application/json','X-App-Token':token},
    body:JSON.stringify(body)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || '操作失败');
  return result;
}

function badge(status) {
  const tone = status === 'completed' ? 'good' : ['waiting','needs_attention','config_error','partial','failed'].includes(status) ? 'warn' : '';
  return `<span class="badge ${tone}">${E(labels[status] || status)}</span>`;
}

function heading(title, extra = '', cls = '') {
  return `<div class="heading ${cls}"><h1>${title}</h1>${extra}</div>`;
}

function syncNavPill(animate = true) {
  const nav = $('nav'), pill = $('.nav-pill'), active = $('nav button.active');
  if (!nav || !pill || !active) return;
  const navRect = nav.getBoundingClientRect(), btnRect = active.getBoundingClientRect();
  const x = btnRect.left - navRect.left, w = btnRect.width;
  if (!animate || matchMedia('(prefers-reduced-motion: reduce)').matches) {
    pill.style.transition = 'none';
    pill.style.width = `${w}px`;
    pill.style.transform = `translateX(${x}px)`;
    pill.style.opacity = '1';
    pill.getBoundingClientRect();
    pill.style.transition = '';
    return;
  }
  pill.style.width = `${w}px`;
  pill.style.transform = `translateX(${x}px)`;
  pill.style.opacity = '1';
}

function navigate(next) {
  if(next==='download'){composeOpen=true;next='tasks';}
  const changed = next !== page;
  page = next;
  location.hash = next;
  document.querySelectorAll('nav button').forEach(b => {
    const active = b.dataset.page === page;
    b.classList.toggle('active', active);
    b.setAttribute('aria-current', active ? 'page' : 'false');
  });
  syncNavPill(changed);
  render(changed);
  $('#main').focus({preventScroll:true});
}

function render(transition = false) {
  stopRhineLoop();
  const isArch = page === 'archive';
  $('.shell')?.classList.toggle('shell-archive', isArch);
  document.body.classList.toggle('is-archive-page', isArch);
  document.body.classList.toggle('is-archive-dark', isArch && rhine.theme === 'dark');
  const oldBars=captureProgress();
  const focused=page==='tasks' && $('#main').contains(document.activeElement)?document.activeElement.dataset:null;
  const focusKey=focused?.action?{action:focused.action,id:focused.id,view:focused.view}:null;
  $('#task-count').textContent = state.jobs.length;
  $('#main').innerHTML = `<div class="page-view${transition ? ' page-enter' : ''}">${({
    download:downloadPage,
    tasks:homePage,
    library:libraryPage,
    archive:archivePage,
    settings:settingsPage
  }[page] || downloadPage)()}</div>`;
  animateProgress(oldBars);
  syncNavPill(false);
  if (page === 'archive') initRhineStage();
  if(focusKey) [...document.querySelectorAll('#main button[data-action]')].find(button=>button.dataset.action===focusKey.action && button.dataset.id===focusKey.id && button.dataset.view===focusKey.view)?.focus({preventScroll:true});
}

function countNames(text) {
  return new Set(text.split(/[\\\r\n;；]+/).map(x => x.trim()).filter(Boolean)).size;
}

function downloadPage() {
  const configured = settings.tmdb_token_set || settings.tmdb_api_key_set;
  return `<div class="compose-wrap">
    ${!configured ? '<div class="config-note">尚未配置 TMDB 凭据，请先完成设置。<button data-action="go-settings">前往设置</button></div>' : ''}
    <form id="job-create" class="card compose-single">
      <div class="field">
        <label for="batch-title">列表名称 <span class="muted">（可选）</span></label>
        <input id="batch-title" name="title" maxlength="80" value="${E(batchTitle)}" placeholder="例如：科幻片单">
      </div>
      <div class="field">
        <label for="film-list">片单</label>
        <textarea id="film-list" name="text" required placeholder="每行一部，或用反斜杠、分号分隔">${E(draft)}</textarea>
      </div>
      <div class="toolbar">
        <div class="actions">
          <label for="list-file" class="secondary file-label">导入文本文件</label>
          <input id="list-file" class="hidden" type="file" accept=".txt,text/plain">
          <span class="muted tabular" id="film-count">${countNames(draft)} 部</span>
        </div>
        <button class="primary" type="submit">开始下载</button>
      </div>
      <div class="hint path-line">保存目录：${E(settings.output_dir || '')}</div>
    </form>
  </div>`;
}

function homePage() {
  return heading('首页',`<button class="secondary" data-action="new">${icon('plus')}新建片单</button>`)+
    `<details class="flow-details new-list" ${composeOpen?'open':''}><summary>${icon('list')}<span>添加想下载的作品</span>${icon('chevron')}</summary><div class="flow-panel">${downloadPage()}</div></details><section id="home-tasks" aria-label="任务列表">${tasksPage()}</section>`;
}

function captureProgress() {
  return new Map([...document.querySelectorAll('[data-progress-key]')].map(bar=>[bar.dataset.progressKey,bar.querySelector('.progress-fill').getBoundingClientRect().width / (bar.clientWidth || 1)*100]));
}

function animateProgress(previous) {
  document.querySelectorAll('[data-progress-key]').forEach(bar=>{
    const from=previous.get(bar.dataset.progressKey),to=bar.classList.contains('is-unknown')?100:Number(bar.dataset.value);
    bar.querySelector('.progress-fill').style.width=`${to}%`;
    if(from!==undefined && from!==to && !matchMedia('(prefers-reduced-motion: reduce)').matches)
      bar.querySelector('.progress-fill').animate([{width:`${from}%`},{width:`${to}%`}],{duration:300,easing:'cubic-bezier(.2,.8,.2,1)'});
  });
}

function progressBar(key,done,total,active,label,unknown=false) {
  const value=Math.min(100,Math.max(0,done/(total || 1)*100));
  return `<div class="live-progress ${active?'is-active':''} ${unknown?'is-unknown':''}" data-progress-key="${E(key)}" data-value="${value}" role="progressbar" aria-label="${E(label)}" ${unknown?'':`aria-valuenow="${done}" aria-valuemin="0" aria-valuemax="${total || 1}"`} aria-valuetext="${E(label)}"><span class="progress-fill"></span></div>`;
}

function itemStage(item) {
  const season=item.curation_progress?.season ?? item.active_season;
  const scope=season!==null && season!==undefined?`第 ${season} 季`:(item.selected?.media_type==='tv'?'整剧封面':'');
  return `${item.query}${scope?' · '+scope:''} · ${item.status==='searching'?'查找作品':item.status==='reviewing'?'挑选合适海报':'保存海报'}`;
}

function itemProgressBar(item,job) {
  const p=taskProgress(item),active=['running','queued'].includes(job.status) && ['searching','reviewing','downloading'].includes(item.status);
  const total=p.groups_total || p.seasons_total || 1,done=item.status==='completed'?total:(p.groups_done ?? p.seasons_done ?? 0);
  return progressBar('item-'+item.id,done,total,active,`${item.query}：${active?itemStage(item):taskItemState(item,job).text}`,active && !p.seasons_total);
}

function optionIdentity(option) {
  return JSON.stringify([option.provider, option.media_type, option.provider_id]);
}

function reviewOptions(item) {
  const rejected = new Set((item.rejected_options || []).map(optionIdentity));
  return item.options
    .map((option, index) => ({option, index}))
    .filter(row => !rejected.has(optionIdentity(row.option)))
    .sort((a, b) =>
      Number(item.query === b.option.title || item.query === b.option.original_title) -
      Number(item.query === a.option.title || item.query === a.option.original_title)
    );
}

function matchSearch(item) {
  return `<form class="match-search" data-match-search="${item.id}">
    <label for="match-query-${item.id}">补充片名、原名或年份</label>
    <input id="match-query-${item.id}" name="query" value="${E(item.query)}" required>
    <button type="submit" class="secondary">重新搜索</button>
  </form>`;
}

function matchTicket(item, inDialog = false) {
  const available = reviewOptions(item), current = available[0];
  if (!current) {
    return `<article class="match-ticket match-exhausted ${inDialog ? 'match-dialog-ticket' : ''}" data-review-item="${item.id}">
      <div class="match-head"><strong>${E(item.query)}</strong></div>
      <div class="match-empty">
        <img src="/no-poster.svg" alt="无匹配条目">
        <h3>${item.options.length ? '已排除本组全部条目' : '未检索到匹配条目'}</h3>
        ${matchSearch(item)}
        ${item.options.length ? `<button class="quiet" data-action="review-reset" data-id="${item.id}">重新查看本组</button>` : ''}
      </div>
    </article>`;
  }
  const {option, index} = current;
  return `<article class="match-ticket ${inDialog ? 'match-dialog-ticket' : ''}" data-review-item="${item.id}">
    <div class="match-head">
      <strong>${E(item.query)}</strong>
      <span class="match-count tabular">1 / ${available.length}</span>
    </div>
    <div class="match-image">
      <img src="/api/option-poster/${item.id}/${index}" alt="${E(option.title)}">
    </div>
    <div class="match-info">
      <div class="match-meta">
        <span>${E(mediaLabels[option.media_type] || option.media_type)}</span>
        <span>${E(option.date || '日期未知')}</span>
        <span>${E(option.provider)}</span>
      </div>
      <h3>${E(option.title)}</h3>
      <div class="match-original">${E(option.original_title)}</div>
      <p class="match-plot">${E(option.overview || '暂无简介')}</p>
      <div class="match-links">
        <a href="${E(option.source_url)}" target="_blank" rel="noreferrer">查看来源 ${icon('external')}</a>
        ${!inDialog ? `<button class="quiet" data-action="item" data-id="${item.id}">详情</button>` : ''}
      </div>
    </div>
    <div class="match-divider" aria-hidden="true"></div>
    <div class="match-choice">
      <button class="primary" data-action="review-confirm" data-id="${item.id}" data-index="${index}">确认</button>
      <button class="secondary" data-action="review-reject" data-id="${item.id}" data-index="${index}">不是这个</button>
    </div>
  </article>`;
}

function reviewQueue(jobId = null) {
  if (!posterReviewCards) {
    return '<div class="config-note">当前连接的是旧版服务，请重启后使用海报卡片确认，或点击下方「确认」处理。</div>';
  }
  const items = state.items.filter(item => item.status === 'waiting' && (!jobId || item.job_id===jobId));
  if (!items.length) return '';
  return `<section class="review-queue" aria-label="待确认作品">
    <div class="review-heading">
      <h2>待确认作品</h2>
      <span class="pill tabular">${items.length} 部</span>
    </div>
    <div class="match-grid">${items.map(item => matchTicket(item)).join('')}</div>
  </section>`;
}

function jobActions(job, items) {
  const active = ['running', 'queued'].includes(job.status);
  const canResume = ['paused', 'cancelled'].includes(job.status) && items.some(item=>item.status!=='completed');
  const hasFailed = items.some(i => ['failed', 'config_error', 'partial'].includes(i.status));
  const moreItems = [];
  if (['queued','running','paused'].includes(job.status)) moreItems.push(`<button type="button" data-action="control" data-id="${job.id}" data-control="cancel">停止任务</button>`);
  moreItems.push(`<button type="button" data-action="folder" data-id="${job.id}">打开保存目录</button>`);
  if (settings.visual_dedup && !active) {
    moreItems.push(`<button type="button" data-action="refine" data-id="${job.id}">重新精选</button>`);
  }
  moreItems.push(`<a href="/api/reports/${job.id}" download>导出报告</a>`);
  if (!active) {
    moreItems.push(`<button type="button" class="danger-item" data-action="hide-job" data-id="${job.id}">移除记录</button>`);
  }
  return `<div class="actions">
    ${active ? `<button class="primary" data-action="control" data-id="${job.id}" data-control="pause">暂停</button>` : ''}
    ${canResume ? `<button class="primary" data-action="control" data-id="${job.id}" data-control="resume" ${resumeAvailable?'':'disabled title="请重新打开软件以启用断点继续"'}>继续未完成</button>` : ''}
    ${!active && !canResume && hasFailed ? `<button class="primary" data-action="control" data-id="${job.id}" data-control="retry" ${resumeAvailable?'':'disabled title="请重新打开软件以启用断点继续"'}>补齐失败项</button>` : ''}
    ${job.status==='completed'?(job.downloaded===0 && job.archived_count>0?'<button class="secondary" data-action="original-folder">打开历史目录</button>':`<button class="secondary" data-action="folder" data-id="${job.id}">打开海报目录</button>`):''}
    <details class="menu">
      <summary class="quiet" aria-label="更多操作">${icon('more')}更多</summary>
      <div class="menu-panel">${moreItems.join('')}</div>
    </details>
  </div>`;
}

function formatProgress(item) {
  const p = item.curation_progress;
  if (item.status !== 'reviewing' || !p) return '';
  const seasonText = p.season !== undefined && p.season !== null
    ? `第 ${p.season} 季`
    : (item.selected?.media_type === 'tv' ? '整剧封面' : '');
  const prefix = seasonText ? `${seasonText} · ` : '';
  return `（${prefix}已识别 ${p.ocr_checked || 0} 张，已选 ${p.selected || 0} 张）`;
}

function taskProgress(item) {
  if (item.resume_progress) return item.resume_progress;
  const seasons=new Set((item.selected?.seasons || []).map(season=>season.season_number));
  const savedSeasons=new Set((item.season_results || []).filter(row=>row.season!==null && row.downloaded>0).map(row=>row.season));
  (item.curation_results || []).filter(row=>row.season!==null && row.selected>0).forEach(row=>savedSeasons.add(row.season));
  return {saved:item.downloaded || 0,seasons_saved:savedSeasons.size,seasons_total:Math.max(seasons.size,savedSeasons.size),needs_retry:['partial','failed','config_error'].includes(item.status) || (item.curation_results || []).some(row=>row.ocr_errors>0)};
}

function taskItemState(item,job) {
  const p=taskProgress(item), active=['searching','reviewing','downloading'].includes(item.status);
  if (item.status==='completed') return {text:'已完成',tone:'done'};
  if (active && job.status==='paused') return {text:'正在暂停',tone:'paused'};
  if (active && job.status==='cancelled') return {text:'正在停止',tone:'paused'};
  if (active) return {text:labels[item.status],tone:'active'};
  if (item.status==='waiting') return {text:'需要确认',tone:'attention'};
  if (item.status==='config_error') return {text:'需要配置',tone:'attention'};
  if (p.needs_retry) return {text:'待补齐',tone:'attention'};
  if (p.saved) return {text:job.status==='paused'?'已暂停':'等待接续',tone:'paused'};
  return {text:'未开始',tone:'pending'};
}

function taskItemRow(item,job,index) {
  const p=taskProgress(item), status=taskItemState(item,job);
  const summary=[];
  summary.push(p.saved?`已保存 ${p.saved} 张`:p.archived?`${p.archived} 张海报已归入历史留存`:(item.status==='completed'?'未找到符合条件的海报':'尚未保存海报'));
  if(p.seasons_total) summary.push(`${p.seasons_saved} / ${p.seasons_total} 季已有海报`);
  const running=['queued','running'].includes(job.status) && ['searching','reviewing','downloading'].includes(item.status);
  const stage=running?itemStage(item):'';
  return `<div class="item-row" data-item-id="${item.id}">
    <span class="item-step ${status.tone}" aria-hidden="true">${status.tone==='done'?icon('check','icon-xs'):String(index+1).padStart(2,'0')}</span>
    <div class="item-main"><div class="item-title">${E(item.query)}</div><div class="item-desc">${E(summary.join(' · '))}</div>${stage?`<div class="item-stage">${E(stage)}</div>`:''}${running?itemProgressBar(item,job):''}</div>
    <div class="actions"><span class="task-item-status ${status.tone}">${E(status.text)}</span><button class="item-detail-btn" data-action="item" data-id="${item.id}">${item.status==='waiting'?'确认':'详情'}</button></div>
  </div>`;
}

function tasksPage() {
  const current=state.jobs.filter(job=>!['completed','cancelled'].includes(job.status)), history=state.jobs.filter(job=>['completed','cancelled'].includes(job.status));
  if(!taskViewInitialized){taskView=current.length?'current':'history';taskViewInitialized=true;}
  if(taskView==='current' && history.some(job=>job.id===selectedTaskId)) taskView='history';
  const visible=taskView==='current'?current:history;
  const selected=visible.find(job=>job.id===selectedTaskId) || visible[0];
  if(selected)selectedTaskId=selected.id;
  const tabs=`<div class="task-tabs segmented" role="group" aria-label="任务范围"><button type="button" data-action="task-view" data-view="current" class="${taskView==='current'?'active':''}">当前任务 <span>${current.length}</span></button><button type="button" data-action="task-view" data-view="history" class="${taskView==='history'?'active':''}">历史记录 <span>${history.length}</span></button></div>`;
  const head=`<div class="home-task-heading"><h2>下载进度</h2>${tabs}</div>`;
  if(!selected)return head+empty(taskView==='current'?'没有待处理的任务':'暂无历史记录',taskView==='current'?'已完成和已停止的片单可在「历史记录」中查看。':'添加片单后，任务会在这里保留。');
  const items=state.items.filter(item=>item.job_id===selected.id);
  const saved=items.reduce((count,item)=>count+taskProgress(item).saved,0);
  const archived=items.reduce((count,item)=>count+(taskProgress(item).archived || 0),0), archiveOnly=saved===0 && archived>0;
  const withPosters=items.filter(item=>taskProgress(item).saved>0).length, complete=items.filter(item=>item.status==='completed').length;
  const interrupted=['paused','cancelled'].includes(selected.status);
  const message=!resumeAvailable && interrupted?'软件已更新，请重新打开后启用断点继续。':interrupted?'已保存的海报会保留；继续时跳过已完成季度，只处理剩余部分。':selected.status==='completed'?(archiveOnly?'这一片单的海报已归入历史留存，可从海报库查看。':'这一片单已处理完成，海报已保存到作品目录。'):'已保存的海报可以使用；未完成的作品继续处理。';
  const settling=interrupted && items.some(item=>['searching','reviewing','downloading'].includes(item.status));
  const jobBadge=settling?`<span class="badge">${selected.status==='paused'?'正在暂停当前请求':'正在停止当前请求'}</span>`:badge(selected.status);
  const activeItem=items.find(item=>['searching','reviewing','downloading'].includes(item.status));
  const working=['running','queued'].includes(selected.status);
  const progressUnits=items.reduce((sum,item)=>{const p=taskProgress(item),total=p.groups_total || p.seasons_total;return sum+(item.status==='completed'?1:(total?(p.groups_done ?? p.seasons_done ?? 0)/total:0));},0);
  const stageLine=working?(activeItem?itemStage(activeItem):'正在等待处理'):message;
  return head+`<div class="task-workspace"><aside class="task-index" aria-label="片单列表">${visible.map(job=>{
    const children=state.items.filter(item=>item.job_id===job.id), count=children.reduce((total,item)=>total+taskProgress(item).saved,0), old=children.reduce((total,item)=>total+(taskProgress(item).archived || 0),0);
    const date=job.created_at?new Intl.DateTimeFormat('zh-CN',{timeZone:'Asia/Shanghai',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'}).format(new Date(job.created_at)):'';
    return `<button type="button" class="task-index-button ${job.id===selected.id?'selected':''}" data-action="select-task" data-id="${job.id}" aria-pressed="${job.id===selected.id}"><strong>${E(job.title)}</strong><span>${E(labels[job.status])} · ${count || old} 张${!count && old?'历史海报':'海报'}</span><small>${E(date)}</small></button>`;
  }).join('')}</aside><section class="job" data-job-id="${selected.id}"><div class="job-top"><div class="job-title-row"><h2>${E(selected.title)}</h2>${jobBadge}</div>${jobActions(selected,items)}</div><div class="job-summary"><div><strong>${archiveOnly?archived:saved}<small> 张</small></strong><span>${archiveOnly?'历史留存':`已保存 · ${withPosters} / ${items.length} 部已有海报`}</span></div><div class="job-completion"><span>全部完成 <strong>${complete} / ${items.length}</strong> 部</span></div></div><div class="job-live-status">${progressBar('job-'+selected.id,progressUnits,items.length,working,`全部完成 ${complete} / ${items.length} 部；${stageLine}`)}<p class="job-resume-note" role="status">${E(stageLine)}</p></div>${reviewQueue(selected.id)}<div class="job-items">${items.map((item,index)=>taskItemRow(item,selected,index)).join('')}</div></section></div>`;
}

function empty(title, text) {
  return `<div class="empty"><img src="/logo.svg" alt=""><strong>${title}</strong><span>${text}</span></div>`;
}

function posterKind(p) {
  return p.work_key.includes(':movie:') ? 'movie' : 'tv';
}

function libraryPosters(ignoreKind = false) {
  const unique = new Map();
  state.posters
    .filter(p => p.status === 'downloaded' && (showArchived || p.selection_status !== 'archived'))
    .forEach(p => unique.set(p.path, p));
  const query = galleryQuery.trim().toLowerCase();
  return [...unique.values()].filter(p => {
    const matchText = `${p.title} ${p.original_title}`.toLowerCase().includes(query);
    const matchKind = ignoreKind || galleryKind === 'all' || posterKind(p) === galleryKind;
    return matchText && matchKind;
  });
}

function libraryCards(posters) {
  const groups = new Map();
  for (const poster of posters) {
    const identity = JSON.stringify([poster.work_key, poster.season, poster.selection_status === 'archived']);
    if (!groups.has(identity)) groups.set(identity, []);
    groups.get(identity).push(poster);
  }
  const cards = [];
  for (const records of groups.values()) {
    for (let index = 0; index < records.length; index += 2) {
      const pair = records.slice(index, index + 2);
      cards.push({key:JSON.stringify(pair.map(p => p.id)), posters:pair});
    }
  }
  return cards;
}

function languageText(p) {
  if (p.chinese_script_review?.script === 'simplified') return '简体中文';
  if (p.retained_language === 'zh') return '中文';
  return p.retained_language || p.language || '';
}

function seasonLabel(p) {
  if (p.season !== null && p.season !== undefined) return `第 ${p.season} 季`;
  if (!p.work_key.includes(':movie:')) return '整剧封面';
  return '';
}

function cardIndicator(card, back) {
  if (card.posters.length === 2) return `${back ? 2 : 1} / 2`;
  return back ? '背面' : '1 / 1';
}

function posterBody(card, back) {
  const p = back && card.posters[1] ? card.posters[1] : card.posters[0];
  const season = seasonLabel(p);
  const parts = [`${p.width} × ${p.height}`, p.source, languageText(p)].filter(Boolean);
  return `${season ? `<div class="season-heading">${E(season)}</div>` : ''}<div class="poster-head">
      <h3 title="${E(p.title)}">${E(p.title)}</h3>
      <button class="quiet poster-open" data-action="poster" data-id="${p.id}">原图</button>
    </div>
    <p class="poster-meta tabular">${E(parts.join(' · '))}${p.selection_status === 'archived' ? ' <span class="badge">历史留存</span>' : ''}</p>`;
}

function flipPosterCard(card, collapseKey = null) {
  const front = card.posters[0], second = card.posters[1], back = flippedCards.has(card.key);
  const season = seasonLabel(front);
  return `<article class="poster flip-poster ${back ? 'is-flipped' : ''}" data-card-key="${E(card.key)}" data-work-key="${E(front.work_key)}" data-season="${E(front.season ?? '')}">
    <button class="poster-visual flip-trigger" data-action="flip-poster" data-card-key="${E(card.key)}" aria-label="翻转《${E(front.title)}》${season ? ' ' + E(season) : ''}海报" aria-pressed="${back}">
      ${season ? `<span class="season-ribbon" aria-hidden="true">${E(season)}</span>` : ''}
      <span class="poster-flip-inner">
        <span class="flip-face flip-face-front" aria-hidden="${back}">
          <img loading="lazy" src="/media/${front.id}/thumbnail" alt="${E(front.title)}">
        </span>
        <span class="flip-face flip-face-back" aria-hidden="${!back}">
          ${second
            ? `<img loading="lazy" src="/media/${second.id}/thumbnail" alt="${E(second.title)}">`
            : `<span class="flip-title-back">
                <strong>${E(front.title)}</strong>
                ${season ? `<span class="flip-season">${E(season)}</span>` : ''}
                ${front.original_title && front.original_title !== front.title ? `<span class="flip-original">${E(front.original_title)}</span>` : ''}
              </span>`}
        </span>
      </span>
      <span class="flip-badge tabular" aria-hidden="true">${icon('flip', 'icon-xs')}${cardIndicator(card, back)}</span>
    </button>
    ${collapseKey ? `<button type="button" class="pack-close" data-action="collapse-series" aria-label="收起《${E(front.title)}》卡包" title="收起卡包">${icon('chevronLeft')}</button>` : ''}
    <div class="poster-body">${posterBody(card, back)}</div>
  </article>`;
}

function flipPoster(button) {
  const key = button.dataset.cardKey;
  const card = libraryCards(libraryPosters()).find(row => row.key === key);
  if (!card) return;
  const back = !flippedCards.has(key);
  if (back) flippedCards.add(key); else flippedCards.delete(key);
  const article = button.closest('.flip-poster');
  article.classList.toggle('is-flipped', back);
  button.setAttribute('aria-pressed', String(back));
  article.querySelector('.flip-face-front').setAttribute('aria-hidden', String(back));
  article.querySelector('.flip-face-back').setAttribute('aria-hidden', String(!back));
  article.querySelector('.flip-badge').innerHTML = `${icon('flip', 'icon-xs')}${cardIndicator(card, back)}`;
  article.querySelector('.poster-body').innerHTML = posterBody(card, back);
}

function libraryEntries(cards) {
  const entries = [], series = new Map();
  for (const card of cards) {
    const poster = card.posters[0];
    if (posterKind(poster) === 'movie') { entries.push({card}); continue; }
    if (!series.has(poster.work_key)) {
      const entry = {workKey:poster.work_key, cards:[]};
      series.set(poster.work_key, entry);
      entries.push(entry);
    }
    series.get(poster.work_key).cards.push(card);
  }
  return entries;
}

function seriesPack(entry) {
  const cards = [...entry.cards].sort((a, b) => {
    const x=a.posters[0], y=b.posters[0];
    return (x.season ?? Infinity) - (y.season ?? Infinity) || Number(x.selection_status==='archived') - Number(y.selection_status==='archived');
  });
  const general = cards.find(card => card.posters[0].season == null);
  const cover = (general || cards[0]).posters[0];
  const seasons = new Set(cards.map(card=>card.posters[0].season).filter(number=>number!=null));
  const total = cards.reduce((count,card)=>count+card.posters.length,0);
  return `<details class="series-pack" data-series-key="${E(entry.workKey)}" ${expandedSeries.has(entry.workKey)?'open':''}>
    <summary aria-label="《${E(cover.title)}》剧集卡包">
      <span class="pack-art"><img loading="lazy" src="/media/${cover.id}/thumbnail" alt="${E(cover.title)}卡包封面"><span class="pack-type">剧集卡包</span><span class="pack-count"><strong>${seasons.size}</strong> 季已保存</span></span>
      <span class="pack-info"><strong>${E(cover.title)}</strong><span class="pack-original">${E(cover.original_title)}</span><span class="pack-meta">${seasons.size} 个季度 · ${total} 张海报${general?' · 含整剧封面':''}</span><span class="pack-toggle"><span class="pack-expand">展开季度</span><span class="pack-collapse">收起季度</span>${icon('chevron')}</span></span>
    </summary>
    <div class="pack-content"><div class="season-gallery">${[...(general ? [general] : []),...cards.filter(card=>card!==general)].map((card,index)=>flipPosterCard(card,index===0?entry.workKey:null)).join('')}</div></div>
  </details>`;
}

const UI_DURATION = 300;
const UI_EASE = 'cubic-bezier(.22,1,.36,1)';
const menuMotions = new WeakMap();
let dialogTrigger = null, dialogMotion = null;

function anchoredFrames(panel, trigger) {
  const rect=panel.getBoundingClientRect(), anchor=trigger.getBoundingClientRect();
  panel.style.transformOrigin=`${anchor.left+anchor.width/2-rect.left}px ${anchor.top+anchor.height/2-rect.top}px`;
  return [{opacity:0,transform:'scale(.92)'},{opacity:1,transform:'scale(1)'}];
}

async function setMenuOpen(menu, opening) {
  const previous=menuMotions.get(menu), panel=menu.querySelector('.menu-panel');
  if (!previous && menu.open===opening) return;
  const current=previous?{opacity:getComputedStyle(panel).opacity,transform:getComputedStyle(panel).transform}:null;
  previous?.animation.cancel();
  menu.open=true;
  panel.inert=!opening;
  Object.assign(panel.style,{left:'',right:'',top:'',bottom:''});
  const bounds=panel.getBoundingClientRect();
  if (bounds.right>innerWidth-12) Object.assign(panel.style,{left:'auto',right:'0'});
  if (bounds.bottom>innerHeight-12) Object.assign(panel.style,{top:'auto',bottom:'calc(100% + 8px)'});
  const frames=anchoredFrames(panel,menu.querySelector('summary'));
  const animation=panel.animate([current || frames[opening?0:1],frames[opening?1:0]],{
    duration:matchMedia('(prefers-reduced-motion: reduce)').matches?0:UI_DURATION,easing:UI_EASE,fill:'both'});
  animation.id='anchored-overlay-motion';
  const entry={animation,target:opening};menuMotions.set(menu,entry);
  await animation.finished.catch(()=>{});
  if (menuMotions.get(menu)!==entry) return;
  if (!opening) menu.open=false;
  animation.cancel();menuMotions.delete(menu);
}

function showDetailDialog(trigger) {
  const dialog=$('#detail-dialog');
  if (dialog.open) return;
  dialogTrigger=trigger || document.activeElement;
  dialog.showModal();
  const frames=anchoredFrames(dialog,dialogTrigger);
  dialogMotion=dialog.animate(frames,{duration:matchMedia('(prefers-reduced-motion: reduce)').matches?0:UI_DURATION,easing:UI_EASE,fill:'both'});
  dialogMotion.id='anchored-overlay-motion';
  const animation=dialogMotion;
  animation.finished.then(()=>{if(dialogMotion===animation){animation.cancel();dialogMotion=null;}}).catch(()=>{});
}

async function closeDetailDialog() {
  const dialog=$('#detail-dialog');
  if (!dialog.open) return;
  const current={opacity:getComputedStyle(dialog).opacity,transform:getComputedStyle(dialog).transform};
  dialogMotion?.cancel();
  const animation=dialog.animate([current,{opacity:0,transform:'scale(.92)'}],{
    duration:matchMedia('(prefers-reduced-motion: reduce)').matches?0:UI_DURATION,easing:UI_EASE,fill:'both'});
  animation.id='anchored-overlay-motion';dialogMotion=animation;
  await animation.finished.catch(()=>{});
  if (dialogMotion!==animation) return;
  dialog.close();animation.cancel();dialogMotion=null;
  if (dialogTrigger?.isConnected) dialogTrigger.focus({preventScroll:true});
}

function visibleLibraryTiles(grid) {
  return [...grid.querySelectorAll(':scope > .flip-poster, .series-pack:not([open]), .series-pack[open] .flip-poster')];
}

// Expand into the same grid slots: the first card occupies the original pack's slot.
async function toggleSeriesPack(pack) {
  const existing = seriesMotions.get(pack);
  if (existing) { existing.target = !existing.target; return; }
  const motion = {target:!pack.open};
  seriesMotions.set(pack, motion);
  activeSeriesMotions++;
  pack.dataset.motion = 'running';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const play = async animations => {
    await Promise.allSettled(animations.map(animation=>animation.finished));
    animations.forEach(animation=>animation.cancel());
  };
  const animate = (element, frames, duration, delay=0) => {
    const animation = element.animate(frames,{duration,delay,easing:UI_EASE,fill:'both'});
    animation.id = 'series-pack-motion';
    return animation;
  };
  try {
    while (pack.isConnected && pack.open !== motion.target) {
      const opening = motion.target;
      const grid = pack.closest('.library-gallery');
      const cards = [...pack.querySelectorAll('.flip-poster')];
      const nodes = visibleLibraryTiles(grid);
      const before = new Map(nodes.map(node=>[node,node.getBoundingClientRect()]));
      const origin = opening ? pack.getBoundingClientRect() : cards[0].getBoundingClientRect();
      const ghosts = [];
      if (!opening && !reduced) for (const card of cards) {
        const rect = card.getBoundingClientRect(), ghost = card.cloneNode(true);
        ghost.classList.add('motion-ghost');
        ghost.inert = true;
        ghost.setAttribute('aria-hidden','true');
        Object.assign(ghost.style,{position:'fixed',left:rect.left+'px',top:rect.top+'px',width:rect.width+'px',height:rect.height+'px',margin:'0',zIndex:'90',pointerEvents:'none'});
        document.body.append(ghost);
        ghosts.push({ghost,rect});
      }
      pack.open = opening;
      opening ? expandedSeries.add(pack.dataset.seriesKey) : expandedSeries.delete(pack.dataset.seriesKey);
      if (opening) pack.querySelector('.pack-close')?.focus({preventScroll:true});
      if (reduced) continue;
      const animations = [];
      for (const node of visibleLibraryTiles(grid)) {
        if (opening && cards.includes(node)) continue;
        const first = before.get(node) || origin, last = node.getBoundingClientRect();
        const dx=first.left-last.left, dy=first.top-last.top;
        if (Math.abs(dx)+Math.abs(dy)>.5) animations.push(animate(node,[{transform:`translate(${dx}px,${dy}px)`},{transform:'translate(0,0)'}],UI_DURATION));
      }
      if (opening) {
        cards.forEach((card,index)=>{
          const rect=card.getBoundingClientRect();
          const dx=origin.left-rect.left, dy=origin.top-rect.top;
          const delay=Math.min(index,5)*15;
          animations.push(animate(card,[{opacity:index===0?.6:0,transform:`translate(${dx}px,${dy}px) scale(.97)`},{opacity:1,transform:'translate(0,0) scale(1)'}],UI_DURATION-delay,delay));
        });
      } else {
        const destination=pack.getBoundingClientRect();
        for (const {ghost,rect} of ghosts) animations.push(animate(ghost,[{opacity:1,transform:'none'},{opacity:0,transform:`translate(${destination.left-rect.left}px,${destination.top-rect.top}px) scale(.97)`}],UI_DURATION));
      }
      await play(animations);
      ghosts.forEach(({ghost})=>ghost.remove());
    }
  } finally {
    delete pack.dataset.motion;
    seriesMotions.delete(pack);
    activeSeriesMotions--;
  }
}

function libraryBodyHtml() {
  const posters = libraryPosters(false), cards = libraryCards(posters);
  const entries = libraryEntries(cards), packs = entries.filter(entry=>!entry.card).length;
  return {
    countText: `${packs ? `${packs} 个剧集卡包 · ` : ''}${cards.length} 张卡片 · ${posters.length} 张海报`,
    bodyHtml: cards.length
      ? `<div class="gallery library-gallery">${entries.map(entry=>entry.card?flipPosterCard(entry.card):seriesPack(entry)).join('')}</div>`
      : empty(galleryQuery || galleryKind !== 'all' ? '没有匹配的海报' : '海报库为空', galleryQuery || galleryKind !== 'all' ? '换一个关键词或切换筛选试试。' : '下载完成后会在这里展示。')
  };
}

function updateLibraryResults() {
  const countEl = $('.library-count'), bodyEl = $('#library-body');
  if (!countEl || !bodyEl) return;
  const {countText, bodyHtml} = libraryBodyHtml();
  countEl.textContent = countText;
  bodyEl.innerHTML = bodyHtml;
}

function libraryPage() {
  const busy = state.jobs.some(j => ['running', 'queued'].includes(j.status));
  const menuItems = [
    `<button type="button" data-action="archive-toggle">${showArchived ? '隐藏历史留存' : '显示历史留存'}</button>`,
    showArchived ? '<button type="button" data-action="original-folder">打开历史留存目录</button>' : '',
    settings.visual_dedup ? `<button type="button" data-action="refresh-simplified" ${busy ? 'disabled' : ''}>补找简体中文</button>` : '',
    settings.visual_dedup ? `<button type="button" data-action="ocr-current" ${busy ? 'disabled' : ''}>核查当前海报</button>` : ''
  ].filter(Boolean).join('');
  const filterTabs = `<div class="segmented" role="group" aria-label="类型筛选">
    <button type="button" data-action="kind-filter" data-kind="all" class="${galleryKind === 'all' ? 'active' : ''}">全部</button>
    <button type="button" data-action="kind-filter" data-kind="movie" class="${galleryKind === 'movie' ? 'active' : ''}">电影</button>
    <button type="button" data-action="kind-filter" data-kind="tv" class="${galleryKind === 'tv' ? 'active' : ''}">剧集</button>
  </div>`;
  const {countText, bodyHtml} = libraryBodyHtml();
  return heading('海报库', `<button class="secondary" data-action="folder">${icon('folder')}打开目录</button>`) +
    `<div class="toolbar library-toolbar">
      <div class="actions">
        ${filterTabs}
        <details class="menu">
          <summary class="secondary menu-trigger">${icon('more')}更多操作${icon('chevron', 'icon-xs')}</summary>
          <div class="menu-panel left-aligned">${menuItems}</div>
        </details>
      </div>
      <div class="search-box">
        ${icon('search')}
        <input id="gallery-search" type="search" value="${E(galleryQuery)}" placeholder="搜索作品名" aria-label="搜索作品名">
      </div>
    </div><div class="library-count muted tabular" aria-live="polite">${countText}</div><div id="library-body">${bodyHtml}</div>`;
}

function buildArchiveColumns() {
  const unique = new Map();
  state.posters
    .filter(p => p.status === 'downloaded' && p.selection_status !== 'archived')
    .forEach(p => unique.set(p.path, p));
  const allList = [...unique.values()];
  const sortCards = list => libraryCards(list).sort((a, b) => {
    const x = a.posters[0], y = b.posters[0];
    if (x.work_key === y.work_key) return (x.season ?? -1) - (y.season ?? -1);
    return 0;
  });
  const cols = [
    { key: 'all', label: '全部作品', shortLabel: '全部', cards: sortCards(allList) },
    { key: 'movie', label: '电影档案', shortLabel: '电影', cards: sortCards(allList.filter(p => posterKind(p) === 'movie')) },
    { key: 'tv', label: '剧集档案', shortLabel: '剧集', cards: sortCards(allList.filter(p => posterKind(p) === 'tv')) }
  ].filter(c => c.cards.length > 0);
  return cols;
}

function archiveCode(card, index) {
  const p = card.posters[0];
  const prefix = posterKind(p) === 'movie' ? 'MV' : (p.season != null ? `TV·S${String(p.season).padStart(2, '0')}` : 'TV');
  return `${prefix} · ${String(index + 1).padStart(3, '0')}`;
}

function archiveShortTag(card) {
  const p = card.posters[0];
  if (posterKind(p) === 'movie') return 'MV';
  return p.season != null ? `S${String(p.season).padStart(2, '0')}` : 'TV';
}

function bindRhineMainSlot(el, slotIdx, col, loadMedia = false) {
  if (!col || !col.cards.length) return;
  const cardIdx = rhineWrap(slotIdx, col.cards.length);
  const card = col.cards[cardIdx];
  if (!card) return;
  const back = flippedCards.has(card.key);
  const bindSig = `${col.key}:${slotIdx}:${card.key}`;
  const metaChanged = el.dataset.bindSig !== bindSig;
  const needMedia = loadMedia && el._rhineMediaSig !== bindSig;
  if (el.dataset.slotIdx !== String(slotIdx)) el.dataset.slotIdx = String(slotIdx);
  if (el.dataset.rhineIndex !== String(cardIdx)) el.dataset.rhineIndex = String(cardIdx);
  el.classList.toggle('is-flipped', back);
  if (!metaChanged && !needMedia) return;

  const front = card.posters[0], second = card.posters[1];
  const season = seasonLabel(front);
  const code = archiveCode(card, cardIdx);
  const num = String(cardIdx + 1).padStart(3, '0');
  const spineTitle = season ? `${front.title} · ${season}` : front.title;

  if (metaChanged) {
    el.dataset.bindSig = bindSig;
    el.dataset.cardKey = card.key;
    el.setAttribute('aria-label', `${code} ${spineTitle}`);
    const refs = el._rhineRefs;
    if (refs) {
      refs.spineNum.textContent = num;
      refs.spineTitle.textContent = spineTitle;
      refs.spineTag.textContent = archiveShortTag(card);
      refs.labelNum.textContent = `NO.${num}`;
      refs.labelTitle.textContent = front.title;
    }
  }
  if (needMedia) {
    el._rhineMediaSig = bindSig;
    const refs = el._rhineRefs;
    const img = refs?.frontImg;
    const src = `/media/${front.id}/thumbnail`;
    if (img) {
      if (img.getAttribute('src') !== src && img.getAttribute('src') !== `/media/${front.id}/original`) {
        img.src = src;
        img.alt = front.title;
      }
      img.dataset.originalSrc = `/media/${front.id}/original`;
    }
    const art = refs?.backArt;
    if (art) {
      if (second) {
        const backSrc = `/media/${second.id}/thumbnail`;
        const backOrig = `/media/${second.id}/original`;
        const existingImg = art.firstElementChild?.tagName === 'IMG' ? art.firstElementChild : null;
        if (existingImg) {
          if (existingImg.getAttribute('src') !== backSrc && existingImg.getAttribute('src') !== backOrig) {
            existingImg.src = backSrc;
            existingImg.alt = second.title;
          }
          existingImg.dataset.originalSrc = backOrig;
        } else {
          art.innerHTML = `<img loading="eager" draggable="false" src="${backSrc}" data-original-src="${backOrig}" alt="${E(second.title)}">`;
        }
      } else {
        art.innerHTML = `<div class="rhine-title-plate">
            <span class="rhine-plate-code tabular">${E(code)}</span>
            <strong>${E(front.title)}</strong>
            ${season ? `<span class="rhine-plate-season">${E(season)}</span>` : ''}
            ${front.original_title && front.original_title !== front.title ? `<span class="rhine-plate-orig">${E(front.original_title)}</span>` : ''}
          </div>`;
      }
    }
  }
}

function bindRhineVaultSlot(el, row, lane, col, textured) {
  const index = rhineWrap(row, col.cards.length);
  const card = col.cards[index], p = card.posters[0];
  const sig = `${lane}:${row}:${card.key}`;
  if (el.dataset.boundSig !== sig) {
    el.dataset.boundSig = sig;
    el.dataset.slotIdx = row;
    el.dataset.laneIdx = lane;
    el.dataset.cardKey = card.key;
    el._rhine.spine.dataset.num = String(index + 1).padStart(3, '0');
    el.setAttribute('aria-label', `${col.label} ${archiveCode(card, index)} ${p.title}`);
    el._rhine.title.textContent = `${p.title}${seasonLabel(p) ? ` · ${seasonLabel(p)}` : ''}`;
  }
  // Distant shells keep their existing frosted material without decoding an invisible poster.
  const img = el._rhine.img;
  if (textured && img.getAttribute('src') !== `/media/${p.id}/thumbnail`) img.src = `/media/${p.id}/thumbnail`;
}

function archivePage() {
  const columns = buildArchiveColumns();
  rhine.columns = columns;
  if (!columns.length) {
    return `<section class="rhine-terminal ${rhine.theme === 'dark' ? 'is-dark' : ''}">
      <header class="rhine-float-head">
        <div class="rhine-brand-block">
          <h1>档案陈列</h1>
          <span class="rhine-sub">POSTER ARCHIVE</span>
        </div>
      </header>
      <div class="rhine-empty">${empty('暂无可陈列的海报卡片', '完成下载后即可浏览。')}</div>
    </section>`;
  }

  const colIdx = Math.max(0, columns.findIndex(c => c.key === archiveKind));
  rhine.lanePos = colIdx;
  rhine.laneTarget = colIdx;
  rhine.laneVel = 0;
  rhine.activeLane = colIdx;
  const col = columns[colIdx];
  rhine.cards = col.cards;
  const savedPos = rhine.colMemory[col.key] ?? 0;
  rhine.pos = savedPos;
  rhine.target = savedPos;
  rhine.vel = 0;
  rhine.activeSlot = Math.round(savedPos);
  rhine.shoulderPos = savedPos;
  rhine.shoulderVel = 0;
  rhine.shoulderLane = colIdx;
  rhine.shoulderLaneVel = 0;
  rhine.detailOpen = false;
  rhine.coast = null;
  rhine.inspectYaw = 0;
  rhine.inspectYawTarget = 0;
  rhine.detailMix = 0;
  rhine.flipMix = 0;
  rhine.hoveredSlot = null;
  rhine.hoverMix.clear();
  rhine.extractMix.clear();
  rhine.pulses = [];
  rhine.lastHudSig = '';
  rhine.idleGain = 0;
  rhine.layoutAt = 0;
  rhine.layoutSize = '';
  rhine.frustumAt = 0;
  rhine.lastInteractAt = performance.now();

  const filterTabs = `<div class="rhine-filters" role="group" aria-label="档案分类">
    ${columns.map((c, idx) => `<button type="button" data-action="archive-col" data-col-key="${c.key}" data-col-idx="${idx}" class="${idx === colIdx ? 'active' : ''}">${E(c.shortLabel)}</button>`).join('')}
  </div>`;
  const themeBtn = `<button type="button" class="rhine-theme-btn" data-action="rhine-theme" aria-pressed="${rhine.theme === 'dark'}">${rhine.theme === 'dark' ? '亮色' : '暗色'}</button>`;

  const vaultPoolHtml = () => Array.from({ length: RHINE_GRID_LIMIT }, (_, k) =>
    `<div class="rhine-vault-case" data-pool-k="${k}" role="button" tabindex="-1">
      <div class="rhine-v-face rhine-v-top"><span class="rhine-top-notch"></span></div>
      <div class="rhine-v-face rhine-v-spine"><span class="rhine-corner-tab"></span><span class="rhine-v-strip"><span class="rhine-v-title"></span></span></div>
      <div class="rhine-v-face rhine-v-edge"></div><div class="rhine-v-face rhine-v-side"><img class="rhine-v-poster" loading="lazy" draggable="false" src="" alt=""><span class="rhine-v-frosted"></span><span class="rhine-rivet"></span></div>
    </div>`
  ).join('');

  const mainPoolHtml = Array.from({ length: RHINE_HERO_LIMIT }, (_, k) =>
    `<div class="rhine-item" data-pool-k="${k}" role="button" tabindex="-1" aria-expanded="false">
      <div class="rhine-box">
        <div class="rhine-face rhine-face-spine">
          <span class="rhine-corner-tab" aria-hidden="true"></span>
          <span class="rhine-spine-num tabular"></span>
          <span class="rhine-spine-strip"><span class="rhine-spine-title"></span></span>
          <span class="rhine-spine-tag tabular"></span>
        </div>
        <div class="rhine-face rhine-face-top" aria-hidden="true"><span class="rhine-top-notch"></span></div>
        <div class="rhine-face rhine-face-back-edge" aria-hidden="true"></div>
        <div class="rhine-face rhine-face-front">
          <div class="rhine-art">
            <img loading="lazy" draggable="false" src="" alt="">
            <span class="rhine-scanline" aria-hidden="true"></span>
          </div>
          <div class="rhine-sleeve-veil" aria-hidden="true">
            <span class="rhine-rivet"></span>
            <span class="rhine-sleeve-label"><span class="rhine-sleeve-org">POSTER ARCHIVE</span><strong></strong><small></small></span>
            <span class="rhine-sleeve-sheen"></span>
          </div>
        </div>
        <div class="rhine-face rhine-face-back">
          <div class="rhine-art"></div>
        </div>
      </div>
    </div>`
  ).join('');

  return `<section class="rhine-terminal ${rhine.theme === 'dark' ? 'is-dark' : ''}" id="rhine-terminal" aria-label="档案陈列">
    <div class="rhine-stage" id="rhine-stage">
      <div class="rhine-spotlight" aria-hidden="true"></div>
      <div class="rhine-reading-field" aria-hidden="true"></div>
      <div class="rhine-fog-top" aria-hidden="true"></div>
      <canvas class="rhine-far-field" id="rhine-far-field" aria-label="远景档案阵列"></canvas>
      <div class="rhine-world" id="rhine-world">
        <div class="rhine-vault-lane" id="rhine-grid">${vaultPoolHtml()}</div>
      </div>
      <div class="rhine-preview-shade" aria-hidden="true"></div>
      <div class="rhine-world rhine-preview-world">
        <div class="rhine-rack" id="rhine-deck">${mainPoolHtml}</div>
      </div>

      <header class="rhine-float-head">
        <div class="rhine-brand-block">
          <div class="rhine-brand-title">
            <h1>档案陈列</h1>
            <span class="rhine-sub">POSTER ARCHIVE · OS</span>
          </div>
          <button type="button" class="rhine-back-btn" id="rhine-back-btn" data-action="rhine-collapse">← 返回总览 <kbd>ESC</kbd></button>
        </div>
        <div class="rhine-top-right">
          ${filterTabs}
          <button type="button" class="rhine-theme-btn" data-action="rhine-sound" aria-label="档案音效" aria-pressed="${archiveAudio.enabled}">${archiveAudio.enabled ? '音效开' : '音效关'}</button>
          ${themeBtn}
        </div>
      </header>

      <div class="rhine-hover-tip" id="rhine-hover-tip" aria-hidden="true"></div>

      <aside class="rhine-callout" id="rhine-callout" aria-live="polite"></aside>

      <div class="rhine-inspect-hint" aria-hidden="true"><span>DRAG TO INSPECT</span><span class="rhine-inspect-arrows">↔</span></div>

      <aside class="rhine-detail-panel" id="rhine-detail-panel" aria-hidden="true"></aside>

      <footer class="rhine-stage-footer">
        <div class="rhine-big-index">
          <span class="rhine-big-eyebrow">ARCHIVE / SELECT</span>
          <div class="rhine-big-num tabular">
            <span class="rhine-roll-wrap"><strong id="rhine-reticle-num">${String(rhineWrap(rhine.activeSlot, col.cards.length) + 1).padStart(2, '0')}</strong></span>
            <span id="rhine-total-num">/ ${String(col.cards.length).padStart(2, '0')}</span>
          </div>
        </div>
        <div class="rhine-controls-mid">
          <div class="rhine-gauge" aria-label="列内项目刻度">
            <button type="button" class="rhine-gauge-arrow" data-action="rhine-step" data-delta="-1" aria-label="上一部">↑</button>
            <div class="rhine-gauge-ticks" id="rhine-gauge-ticks"></div>
            <button type="button" class="rhine-gauge-arrow" data-action="rhine-step" data-delta="1" aria-label="下一部">↓</button>
          </div>
          <div class="rhine-col-nav" aria-label="阵列列切换">
            <button type="button" class="rhine-gauge-arrow" data-action="rhine-col-step" data-delta="-1" aria-label="上一列">←</button>
            <div class="rhine-col-meta">
              <span class="rhine-col-count tabular" id="rhine-col-count">COLUMN 01 / ${String(columns.length).padStart(2, '0')}</span>
              <strong id="rhine-col-name">${E(col.label)}</strong>
            </div>
            <button type="button" class="rhine-gauge-arrow" data-action="rhine-col-step" data-delta="1" aria-label="下一列">→</button>
          </div>
        </div>
        <div class="rhine-stage-credit">
          <span class="rhine-stage-hint">← → 切换列 · ↑ ↓ / 滚轮选片 · 拖拽滑动 · 回车展开</span>
        </div>
      </footer>
    </div>
  </section>`;
}

function stopRhineLoop() {
  if (rhine.raf) { cancelAnimationFrame(rhine.raf); rhine.raf = 0; }
  if (page !== 'archive') archiveAudio.close();
  if (rhine.resizeObserver) { rhine.resizeObserver.disconnect(); rhine.resizeObserver = null; }
  if (rhine.visHandler) { document.removeEventListener('visibilitychange', rhine.visHandler); rhine.visHandler = null; }
  rhine.dom = null;
  rhine.cellMap.clear();
  rhine.freeCells = [];
}

// The overview selects the existing physical case. This separate shell only binds
// poster media when opening detail, avoiding image/DOM churn during overview drag.
function prepareRhineHero(dom, key, row, lane, loadMedia) {
  let el = dom.heroes.find(node => node._rhineKey === key);
  if (!el) {
    el = dom.heroes.find(node => !node._rhineKey)
      || dom.heroes.filter(node => node !== dom.hero).sort((a, b) => a._rhineAlpha - b._rhineAlpha)[0]
      || dom.heroes[0];
    if (loadMedia) {
      for (const face of el._rhineFaces) rhineSetStyle(face, 'opacity', '0');
      el._rhineAlpha = 0;
    }
    el._rhineKey = key;
    el._rhineReady = true;
    el.dataset.laneIdx = lane;
    bindRhineMainSlot(el, row, rhineCurrentColumn(lane), loadMedia);
  } else if (loadMedia && el._rhineMediaSig !== el.dataset.bindSig) {
    if (el._rhineAlpha <= 0.01) {
      for (const face of el._rhineFaces) rhineSetStyle(face, 'opacity', '0');
    }
    bindRhineMainSlot(el, row, rhineCurrentColumn(lane), true);
  }
  dom.hero = el;
  return el;
}

function rhineEmitPulse(row, lane) {
  if (rhine.dom?.reducedMotion.matches) return;
  const nowSec = performance.now() * 0.001;
  rhine.pulses.push({ row, lane, time: nowSec });
  if (rhine.pulses.length > 6) rhine.pulses.shift();
}

function rhineSelectColumn(nextLaneTarget, row = null) {
  if (!rhine.columns.length) return;
  rhineTouchInteraction();
  rhine.coast = null;
  const prevLane = Math.round(rhine.laneTarget);
  const prevCol = rhineCurrentColumn(prevLane);
  if (prevCol) rhine.colMemory[prevCol.key] = Math.round(rhine.target);

  const nextLane = Math.round(nextLaneTarget);
  rhine.rollDir = nextLane >= prevLane ? 1 : -1;
  rhine.laneTarget = nextLane;
  const nextCol = rhineCurrentColumn(nextLane);
  if (nextCol) {
    archiveKind = nextCol.key;
    rhine.cards = nextCol.cards;
    const remembered = row ?? rhine.colMemory[nextCol.key] ?? 0;
    rhine.target = remembered;
    rhine.vel = 0;
    rhine.activeSlot = Math.round(remembered);
    rhine.hoveredSlot = null;
    rhineEmitPulse(rhine.activeSlot, nextLane);
    archiveAudio.play('column', Math.sign(nextLane - prevLane) * .45);
  }
  if (rhine.detailOpen) setRhineDetailOpen(false);
  updateRhineHud(true);
  scheduleRhineTick();
}

function rhineJumpColumnByKey(colKey) {
  const idx = rhine.columns.findIndex(c => c.key === colKey);
  if (idx < 0) return;
  const curLane = Math.round(rhine.laneTarget);
  const curMod = rhineWrap(curLane, rhine.columns.length);
  let delta = idx - curMod;
  if (delta > rhine.columns.length / 2) delta -= rhine.columns.length;
  if (delta < -rhine.columns.length / 2) delta += rhine.columns.length;
  rhineSelectColumn(curLane + delta);
}

function setRhineDetailOpen(open) {
  rhineTouchInteraction();
  const next = Boolean(open);
  if (next === rhine.detailOpen) return;
  archiveAudio.play(next ? 'open' : 'back');
  rhine.detailOpen = next;
  rhine.coast = null;
  if (!next) rhine.inspectYawTarget = 0;
  if (next) {
    rhine.detailSlot = Math.round(rhine.target);
    rhine.detailLane = Math.round(rhine.laneTarget);
    rhine.target = rhine.detailSlot;
    rhine.laneTarget = rhine.detailLane;
    rhine.hoveredSlot = null;
    const col = rhineCurrentColumn(rhine.detailLane);
    const card = col?.cards?.[rhineWrap(rhine.detailSlot, col.cards.length)];
    if (rhine.detailMix <= 0.002) rhine.flipMix = (card && flippedCards.has(card.key)) ? 1 : 0;
    updateRhineHoverTip();
    // Bind media and upgrade expanded poster faces to high-resolution original image
    if (rhine.dom) {
      const heroKey = `${rhine.detailLane}:${rhine.detailSlot}`;
      const activeEl = prepareRhineHero(rhine.dom, heroKey, rhine.detailSlot, rhine.detailLane, true);
      if (activeEl) {
        activeEl.querySelectorAll('.rhine-art img[data-original-src]').forEach(img => {
          const original = img.dataset.originalSrc;
          if (img.getAttribute('src') === original) return;
          const decoded = new Image();
          decoded.src = original;
          decoded.decode().then(() => {
            if (img.isConnected && img.dataset.originalSrc === original) img.src = original;
          }).catch(() => {});
        });
      }
    }
  }
  const term = $('#rhine-terminal');
  if (term) term.classList.toggle('has-expanded', next);
  const callout = $('#rhine-callout');
  if (callout) callout.inert = next || rhine.detailMix > .42;
  const panel = $('#rhine-detail-panel');
  if (panel) panel.setAttribute('aria-hidden', String(!next));
  renderRhineDetailPanel();
  updateRhineHud(false);
  scheduleRhineTick();
}

function renderRhineDetailPanel() {
  const panel = $('#rhine-detail-panel');
  const col = rhineCurrentColumn(rhine.detailOpen ? rhine.detailLane : Math.round(rhine.laneTarget));
  if (!panel || !col || !col.cards.length) return;
  const slotIdx = rhine.detailOpen ? rhine.detailSlot : Math.round(rhine.target);
  const index = rhineWrap(slotIdx, col.cards.length);
  const card = col.cards[index];
  const back = flippedCards.has(card.key);
  const p = back && card.posters[1] ? card.posters[1] : card.posters[0];
  const season = seasonLabel(p);
  const code = archiveCode(card, index);
  const numStr = String(index + 1).padStart(3, '0');
  const lang = languageText(p) || '未标注';

  panel.innerHTML = `<div class="rhine-dp-head">
      <span class="rhine-dp-code tabular">FILE ${E(code)}</span>
      <span class="rhine-dp-col">${E(col.label)}</span>
    </div>
    <div class="rhine-dp-title-block">
      <h2 class="rhine-dp-title">${E(p.title)}</h2>
      ${p.original_title && p.original_title !== p.title ? `<div class="rhine-dp-orig">${E(p.original_title)}</div>` : ''}
    </div>
    <div class="rhine-dp-rule" aria-hidden="true"></div>
    <div class="rhine-dp-grid">
      <div><span class="rhine-dp-label">ARCHIVE NO.</span><strong class="tabular">${numStr} / ${String(col.cards.length).padStart(3, '0')}</strong></div>
      <div><span class="rhine-dp-label">CATEGORY / 分类</span><strong>${E(posterKind(p) === 'movie' ? '电影' : '剧集')}${season ? ` · ${E(season)}` : ''}</strong></div>
      <div><span class="rhine-dp-label">RESOLUTION / 规格</span><strong class="tabular">${p.width} × ${p.height} · ${E(p.orientation || '竖版')}</strong></div>
      <div><span class="rhine-dp-label">SOURCE / 语言</span><strong>${E(p.source)} · ${E(lang)}</strong></div>
    </div>
    <div class="rhine-dp-actions">
      <button type="button" class="rhine-btn primary-rhine" data-action="poster" data-id="${p.id}">查看原图 ↗</button>
      <button type="button" class="rhine-btn" data-action="rhine-flip">${icon('flip')}翻面 <span class="tabular">${cardIndicator(card, back)}</span></button>
      <button type="button" class="rhine-btn quiet-rhine" data-action="rhine-collapse">收起 <kbd>ESC</kbd></button>
    </div>
    <details class="rhine-dp-file">
      <summary>LOCAL FILE <span>文件信息</span><span class="rhine-file-toggle" aria-hidden="true">＋</span></summary>
      <div class="rhine-dp-path">
        <span class="rhine-dp-path-val">${E(p.path)}</span>
        <button type="button" class="rhine-btn quiet-rhine" data-action="copy-path" data-path="${E(p.path)}">${icon('copy')}复制路径</button>
      </div>
    </details>`;
}

function updateRhineHoverTip() {
  const tip = $('#rhine-hover-tip');
  if (!tip) return;
  const col = rhineCurrentColumn(rhine.hoveredLane ?? Math.round(rhine.laneTarget));
  if (rhine.detailOpen || rhine.hoveredSlot === null || (rhine.hoveredSlot === Math.round(rhine.target) && rhine.hoveredLane === Math.round(rhine.laneTarget)) || !col || !col.cards.length) {
    tip.classList.remove('is-shown');
    tip.setAttribute('aria-hidden', 'true');
    return;
  }
  const idx = rhineWrap(rhine.hoveredSlot, col.cards.length);
  const card = col.cards[idx];
  const p = card.posters[0];
  const season = seasonLabel(p);
  tip.innerHTML = `<span class="tabular">${String(idx + 1).padStart(2, '0')}</span><strong>${E(p.title)}</strong>${season ? `<small>${E(season)}</small>` : ''}`;
  tip.classList.add('is-shown');
  tip.setAttribute('aria-hidden', 'false');
}

function renderRhineGauge(centerSlot, col) {
  const host = $('#rhine-gauge-ticks');
  if (!host || !col || !col.cards.length) return;
  if (!host.children.length) host.innerHTML = Array.from({ length: 9 }, (_, i) => `<button type="button" class="rhine-tick ${i === 4 ? 'is-current' : ''}" data-action="rhine-jump"></button>`).join('');
  for (let delta = -4; delta <= 4; delta++) {
    const slotIdx = centerSlot + delta;
    const cardIdx = rhineWrap(slotIdx, col.cards.length);
    const title = col.cards[cardIdx]?.posters[0]?.title || '';
    const button = host.children[delta + 4];
    button.dataset.slot = slotIdx;
    button.dataset.index = cardIdx;
    button.title = `${String(cardIdx + 1).padStart(2, '0')} · ${title}`;
    button.setAttribute('aria-label', `跳转到第 ${cardIdx + 1} 张：${title}`);
  }
}

function updateRhineHud(animateRoll = true) {
  const col = rhineCurrentColumn(Math.round(rhine.laneTarget));
  if (!col || !col.cards.length) return;
  const slotIdx = rhine.detailOpen ? rhine.detailSlot : Math.round(rhine.target);
  const index = rhineWrap(slotIdx, col.cards.length);
  const card = col.cards[index];
  const p = card.posters[0];
  const season = seasonLabel(p);
  const code = archiveCode(card, index);
  const numStr = String(index + 1).padStart(2, '0');
  const sig = `${col.key}:${index}`;
  const changed = sig !== rhine.lastHudSig;
  if (!changed) return;
  rhine.lastHudSig = sig;
  const rollCls = animateRoll && changed ? (rhine.rollDir >= 0 ? 'rhine-roll-up' : 'rhine-roll-down') : '';

  const reticle = $('#rhine-reticle-num');
  if (reticle) {
    reticle.textContent = numStr;
    if (rollCls) reticle.animate([{ transform: `translateY(${rhine.rollDir >= 0 ? 65 : -65}%)`, opacity: 0 }, { transform: 'translateY(0)', opacity: 1 }], { duration: 260, easing: 'ease-out' });
  }
  const totalEl = $('#rhine-total-num');
  if (totalEl) totalEl.textContent = `/ ${String(col.cards.length).padStart(2, '0')}`;

  const colMod = rhineWrap(Math.round(rhine.laneTarget), rhine.columns.length);
  const colCount = $('#rhine-col-count'), colName = $('#rhine-col-name');
  if (colCount) colCount.textContent = `COLUMN ${String(colMod + 1).padStart(2, '0')} / ${String(rhine.columns.length).padStart(2, '0')}`;
  if (colName) colName.textContent = col.label;
  document.querySelectorAll('.rhine-filters button').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.colKey === col.key);
  });

  renderRhineGauge(slotIdx, col);

  const callout = $('#rhine-callout');
  if (callout) {
    if (!callout.firstElementChild) callout.innerHTML = `<div class="rhine-callout-eyebrow">INTERNAL ARCHIVE · ${E(col.label)}</div>
      <button type="button" class="rhine-callout-title ${rollCls}" data-action="rhine-expand">${E(p.title)}</button>
      <div class="rhine-callout-guide ${changed ? 'is-drawing' : ''}" aria-hidden="true"><span class="rhine-guide-dot"></span><span class="rhine-guide-line"></span></div>
      <div class="rhine-callout-sub ${rollCls}">
        <span>${E(code)}${season ? ` · ${E(season)}` : ''}</span>
        <span>${p.width}×${p.height} · ${E(p.source)} · ${E(languageText(p) || '未标注')}</span>
      </div>
      <div class="rhine-callout-bar">
        <button type="button" class="rhine-callout-cta" data-action="rhine-expand">展开海报档案 <span class="rhine-arrow">→</span></button>
      </div>`;
    callout.querySelector('.rhine-callout-eyebrow').textContent = `INTERNAL ARCHIVE · ${col.label}`;
    const title = callout.querySelector('.rhine-callout-title');
    title.className = 'rhine-callout-title';
    title.textContent = p.title;
    const sub = callout.querySelector('.rhine-callout-sub');
    sub.className = 'rhine-callout-sub';
    sub.children[0].textContent = `${code}${season ? ` · ${season}` : ''}`;
    sub.children[1].textContent = `${p.width}×${p.height} · ${p.source} · ${languageText(p) || '未标注'}`;
    if (rollCls) for (const node of [title, sub]) {
      node.getAnimations().forEach(animation => animation.cancel());
      node.animate([{ transform: `translateY(${rhine.rollDir >= 0 ? 12 : -12}px)`, opacity: 0 }, { transform: 'translateY(0)', opacity: 1 }], { duration: 260, easing: 'ease-out' });
    }
  }
  if (rhine.detailOpen) renderRhineDetailPanel();
}

function layoutRhineDeck(nowMs = performance.now(), idleOnly = false) {
  const dom = rhine.dom;
  if (!dom || !rhine.columns.length) return;
  const { stage, world, term } = dom;
  const nowSec = nowMs * 0.001;
  const width = dom.width || (dom.width = stage.clientWidth);
  const height = dom.height || (dom.height = stage.clientHeight);
  if (!width || !height) return;
  const compact = width <= 720;
  const caseHeight = compact ? 264 : width <= 1000 ? 292 : 326;
  const unit = caseHeight / 3.76;
  // Only the closed sleeves use the landscape footprint. The extracted poster stays portrait.
  const caseDepth = compact ? 176 : unit * 5.02;
  const caseThickness = compact ? 18 : unit * .32;
  const perspective = compact ? 1440 : Math.round(height * 140 / 7.33);
  const reduced = dom.reducedMotion ? dom.reducedMotion.matches : matchMedia('(prefers-reduced-motion: reduce)').matches;
  const dm = rhine.detailMix;
  const frameDt = Math.min(0.05, Math.max(0.004, (nowMs - (rhine.layoutAt || nowMs - 16.67)) * 0.001));
  // One reversible timeline: lift the sleeve first, then orbit and reveal the print.
  const lift = rhineSmooth(dm / .46);
  const orbit = rhineSmooth((dm - .25) / .69);
  const detailProgress = rhineSmooth((dm - .18) / .76);
  const hideOverview = rhine.detailOpen || dm > .42;
  if (dom.callout.inert !== hideOverview) dom.callout.inert = hideOverview;
  const write = rhineSetStyle;
  const progress = detailProgress.toFixed(4), reveal = rhineSmooth((dm - .62) / .34).toFixed(4);
  if (dom.varProgress !== progress) {
    dom.varProgress = progress;
    write(dom.shade, 'opacity', progress);
    term.style.setProperty('--rhine-detail-progress', progress);
  }
  if (dom.varReveal !== reveal) { dom.varReveal = reveal; term.style.setProperty('--rhine-detail-reveal', reveal); }
  const layoutSize = `${width}:${height}`;
  if (rhine.layoutSize !== layoutSize) {
    rhine.layoutSize = layoutSize;
    term.style.setProperty('--rhine-ui-unit', `${width >= 1280 && height >= 600 ? height / 1080 : 1}px`);
    write(stage, 'perspective', `${perspective}px`);
    dom.grid.style.setProperty('--case-d', `${caseDepth}px`);
    dom.grid.style.setProperty('--case-t', `${caseThickness}px`);
  }
  const activeLaneIdx = Math.round(rhine.lanePos);
  if (activeLaneIdx !== rhine.activeLane) {
    rhine.activeLane = activeLaneIdx;
    if (rhine.coast || (rhine.dragDown && rhine.dragMoved)) {
      // Crossing a lane changes the HUD, never the physical identities or row coordinates.
      rhine.cards = rhineCurrentColumn(activeLaneIdx).cards;
      archiveKind = rhineCurrentColumn(activeLaneIdx).key;
      updateRhineHud(true);
    }
  }
  // Reference Y0(): fit a 7.33-unit view to 16:9, rather than scaling only with window width.
  const aspect = width / height;
  const viewSpan = compact ? Math.max(7.33, 8.4 / aspect) : Math.max(7.33, 7.33 * (16 / 9) / aspect);
  const sceneScale = compact ? 1 : height / (viewSpan * unit);
  const baseX = compact ? -10 : -width * .126;
  const baseY = height * ((compact ? -0.14 : 0) + (compact ? 2.675 : 1.99) * Math.cos(19 * Math.PI / 180) / viewSpan);
  const baseZ = compact ? -86 : -106;
  const baseRx = compact ? -22 : -19;
  const baseRy = compact ? -32 : -31;
  // The model's broad face is along local X. Convert the reference inspection
  // direction (-.277, .238, .931) into the rack's CSS coordinate system.
  const overviewX = baseRx + (reduced ? 0 : rhine.parY * 1.25);
  const overviewY = baseRy + (reduced ? 0 : rhine.parX * 2);
  const rx = overviewX + (-13.77 - overviewX) * orbit;
  const ry = overviewY + (-73.43 - overviewY) * orbit;
  const originX = baseX + (reduced ? 0 : rhine.parX * 10 * (1 - orbit));
  const px = originX + orbit * ((compact ? baseX : -width * .205) - originX);
  const originY = baseY + (reduced ? 0 : rhine.parY * 6.5 * (1 - orbit));
  const py = originY + orbit * (height * (compact ? .28 : .9) - originY);
  const pz = baseZ + orbit * (compact ? 110 : 185);
  const previewY = originY + orbit * ((compact ? -height * .12 - 10 : height * .065 - 34) - originY);
  if (!idleOnly) {
    // Independent 3D contexts keep the turning poster out of the shelf's depth sort.
    const camera = (x, y, z) => `translate3d(${x.toFixed(1)}px,${y.toFixed(1)}px,${z.toFixed(1)}px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) scale3d(${sceneScale.toFixed(4)},${sceneScale.toFixed(4)},${sceneScale.toFixed(4)})`;
    write(world, 'transform', camera(px, py, pz));
    write(dom.previewWorld, 'transform', camera(originX + (compact ? 0 : 8 * orbit), previewY, pz));
  }

  const stepX = compact ? 30 : unit * 0.62;
  const laneStepZ = compact ? 248 : unit * 5.2;
  // Move the common rack once; distant cases need no per-frame transform or poster paint.
  if (!idleOnly) {
    write(dom.grid, 'transform', `translate3d(${((dom.originRow - rhine.pos) * stepX).toFixed(1)}px,0px,${((rhine.lanePos - dom.originLane) * laneStepZ).toFixed(1)}px)`);
  }
  // Compress only lanes behind the focus. Adjacent faces share a boundary
  // even during a fractional lane drag. CSS, canvas and culling use the same depth.
  const depthAt = n => compact ? n : n - .48 * Math.max(0, n - .5);
  const laneZ = n => -.5 * laneStepZ * (depthAt(n - .5) + depthAt(n + .5));
  const depthScale = n => depthAt(n + .5) - depthAt(n - .5);
  const pos = rhine.pos;
  const centerSlot = Math.round(pos);
  const selLane = (rhine.detailOpen || dm > 0.002) ? rhine.detailLane : Math.round(rhine.laneTarget);
  const selSlot = (rhine.detailOpen || dm > 0.002) ? rhine.detailSlot : Math.round(rhine.target);
  const heroKey = `${selLane}:${selSlot}`;
  const inspecting = rhine.detailOpen || dm > .002;
  if (centerSlot !== rhine.activeSlot && !rhine.detailOpen) {
    rhine.rollDir = centerSlot >= rhine.activeSlot ? 1 : -1;
    rhine.activeSlot = centerSlot;
    rhine.colMemory[rhineCurrentColumn().key] = centerSlot;
    if (rhine.dragDown || rhine.coast) {
      rhineEmitPulse(centerSlot, activeLaneIdx);
      archiveAudio.play('tick');
    }
    updateRhineHud(true);
  }
  const sinY = Math.sin(ry * Math.PI / 180), cosY = Math.cos(ry * Math.PI / 180);
  const sinX = Math.sin(rx * Math.PI / 180), cosX = Math.cos(rx * Math.PI / 180);

  const ox = compact ? .5 : .46, oy = compact ? .42 : .45;
  const baseOx = width * ox, baseOy = height * oy;
  const offPx = width * (.5 - ox) + px, offPy = height * (.5 - oy) + py;
  // Invert the screen-space derivatives of the rack at its focus. Freeze
  // the mapping on pointerdown so parallax cannot steer an ongoing gesture.
  if (!idleOnly && !inspecting) {
    const f = perspective / (perspective - pz);
    const track = (x, z) => {
      const depth = z * cosX * f / perspective;
      return {
        x: sceneScale * f * (x + offPx * depth),
        y: sceneScale * f * (-z * sinX + offPy * depth),
      };
    };
    const row = track(-stepX * cosY, stepX * sinY);
    const lane = track(laneStepZ * sinY, laneStepZ * cosY);
    const det = row.x * lane.y - row.y * lane.x;
    dom.dragMap = (dx, dy) => ({
      row: (dx * lane.y - dy * lane.x) / det,
      lane: (dy * row.x - dx * row.y) / det,
    });
  }
  const wave = (row, lane) => reduced ? 0 :
    (rhineRippleY(row, lane, nowSec, unit) + rhineBreathingY(row, lane, nowSec, unit)) * (1 - detailProgress);
  const framePoses = new Map();
  const pose = (row, lane, key, hero = false) => {
    const cacheKey = `${key}:${hero ? 1 : 0}`;
    const cached = framePoses.get(cacheKey);
    if (cached) return cached;
    const selected = key === heroKey;
    const hovered = !rhine.detailOpen && row === rhine.hoveredSlot && lane === rhine.hoveredLane && !selected;
    const ext = rhine.extractMix.get(key) ?? (selected ? 1 : 0);
    const nextExt = reduced ? +selected : ext + (+selected - ext) * (1 - Math.exp(-12 * frameDt));
    const hov = rhine.hoverMix.get(key) ?? 0;
    const nextHov = reduced ? +hovered : hov + (+hovered - hov) * (1 - Math.exp(-15 * frameDt));
    if (nextExt > .001 || selected) rhine.extractMix.set(key, nextExt); else rhine.extractMix.delete(key);
    if (nextHov > .001 || hovered) rhine.hoverMix.set(key, nextHov); else rhine.hoverMix.delete(key);
    const d = row - pos;
    const x = d * stepX;
    const rise = selected ? lift * (compact ? .58 : .92) * unit : 0;
    const shelfY = rhineShoulderY(row, lane, unit) - nextExt * .4 * unit - rise;
    let y = hero ? shelfY + ((compact ? -18.5 : -30.8) - shelfY) * orbit
      : shelfY + nextHov * (compact ? -16 : -22) * (1 - lift);
    const drift = wave(row, lane);
    y += drift;
    const z = laneZ(lane - rhine.lanePos) + (compact ? nextExt * 24 * (1 - orbit) : 0);
    const result = { x, y, z, hovered, drift };
    framePoses.set(cacheKey, result);
    return result;
  };

  // Position-driven frustum refresh: updates immediately on movement, zero idle churn or 120ms pop-in.
  const refreshFrustum = !rhine.frustumAt
    || dom.frustumSize !== layoutSize
    || dom.frustumOrbit !== orbit
    || Math.abs(pos - dom.frustumPos) > 0.22
    || Math.abs(rhine.lanePos - dom.frustumLane) > 0.07;
  if (refreshFrustum) {
    const visible = [];
    const ht = caseThickness * 0.5, hh = caseHeight * 0.5, hd = caseDepth * 0.5;
    const margin = 48;
    for (let lane = Math.floor(rhine.lanePos) - 3; lane <= Math.floor(rhine.lanePos) + 14; lane++) {
      const z = laneZ(lane - rhine.lanePos);
      const rowCenter = pos + (-px / sceneScale - sinY * z) / (cosY * stepX);
      const radius = Math.ceil(width / (sceneScale * cosY * stepX) / 2) + 10;
      const rStart = Math.floor(rowCenter) - radius, rEnd = Math.ceil(rowCenter) + radius;
      for (let row = rStart; row <= rEnd; row++) {
        const cx = (row - pos) * stepX, cy = rhineShoulderY(row, lane, unit);
        let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
        for (let ix = -1; ix <= 1; ix += 2) {
          const vx = cx + ix * ht;
          for (let iz = -1; iz <= 1; iz += 2) {
            const vz = z + iz * hd * depthScale(lane - rhine.lanePos);
            const xx = vx * cosY + vz * sinY, zz = -vx * sinY + vz * cosY;
            for (let iy = -1; iy <= 1; iy += 2) {
              const vy = cy + iy * hh;
              const yy = vy * cosX - zz * sinX, zzz = vy * sinX + zz * cosX;
              const f = perspective / (perspective - (zzz * sceneScale + pz));
              const sx = baseOx + (offPx + xx * sceneScale) * f;
              const sy = baseOy + (offPy + yy * sceneScale) * f;
              if (sx < left) left = sx;
              if (sx > right) right = sx;
              if (sy < top) top = sy;
              if (sy > bottom) bottom = sy;
            }
          }
        }
        if (right < -margin || left > width + margin || bottom < -margin || top > height + margin) continue;
        visible.push({ key: `${lane}:${row}`, row, lane });
      }
    }
    visible.sort((a, b) => Math.abs(a.lane - rhine.lanePos) - Math.abs(b.lane - rhine.lanePos));
    rhine.visibleCells = visible;
    dom.farCells = visible.filter(point => point.lane - rhine.lanePos > 2).sort((a, b) => b.lane - a.lane || a.row - b.row);
    rhine.frustumAt = nowMs;
    dom.frustumSize = layoutSize;
    dom.frustumOrbit = orbit;
    dom.frustumPos = pos;
    dom.frustumLane = rhine.lanePos;

  }

  const drawn = [];
  for (let i = 0; i < rhine.visibleCells.length; i++) {
    const point = rhine.visibleCells[i];
    if (point.lane - rhine.lanePos <= 2.5) drawn.push(point);
  }
  if (!idleOnly) {
    const keys = new Set();
    for (let i = 0; i < drawn.length; i++) keys.add(drawn[i].key);
    for (const [key, el] of rhine.cellMap) {
      if (keys.has(key)) continue;
      write(el, 'display', 'none');
      rhine.cellMap.delete(key);
      rhine.extractMix.delete(key); rhine.hoverMix.delete(key);
      rhine.freeCells.push(el);
    }
  }
  const gridOffX = (pos - dom.originRow) * stepX;
  const gridOffZ = (rhine.lanePos - dom.originLane) * laneStepZ;
  const previewAlpha = rhineSmooth((dm - .22) / .23);
  const detailFade = 1 - rhineSmooth((dm - .31) / .17);
  for (let i = 0; i < drawn.length; i++) {
    const point = drawn[i];
    const { key, row, lane } = point;
    const distance = lane - rhine.lanePos;
    const depthGain = 1 - rhineSmooth((distance - 2) * 2);
    const { x, y, z, hovered, drift } = pose(row, lane, key, key === heroKey && inspecting);
    let el = rhine.cellMap.get(key);
    if (!el) {
      el = rhine.freeCells.pop();
      if (!el) continue;
      rhine.cellMap.set(key, el); write(el, 'display', 'block');
      bindRhineVaultSlot(el, row, lane, rhineCurrentColumn(lane), true);
    }
    if (!idleOnly) {
      const depthClass = distance > .5 ? 'is-back' : distance < -.5 ? 'is-front' : '';
      const cls = `rhine-vault-case ${depthClass}${hovered ? ' is-hovered' : ''}${key === heroKey ? ' is-selected' : ''}`;
      if (el.className !== cls) el.className = cls;
      write(el._rhine.img, 'opacity', key === heroKey ? '0.72' : distance > .5 ? '0.16' : '0.26');
      const lodOpacity = rhineFmtAlpha(depthGain * (key === heroKey ? detailFade : 1));
      const faces = el._rhine.faces;
      for (let f = 0; f < faces.length; f++) write(faces[f], 'opacity', lodOpacity);
    }
    const tx = Math.round((x + gridOffX) * 2) / 2;
    // Keep the wave continuous where the canvas and the physical sleeves overlap.
    const ty = Math.round(((y - drift) * depthGain + drift) * 100) / 100;
    const tz = Math.round((z - gridOffZ) * 2) / 2;
    write(el, 'transform', `translate3d(${tx}px,${ty}px,${tz}px) scaleZ(${depthScale(distance).toFixed(4)})`);
  }

  // Far shells share a single canvas and use the same perspective as the sleeves.
  const farNeedAnimate = rhine.pulses.length > 0 || rhine.idleGain > .004;
  const farSig = `${layoutSize}:${px.toFixed(0)}:${py.toFixed(0)}:${pz.toFixed(0)}:${rx.toFixed(1)}:${ry.toFixed(1)}:${pos.toFixed(2)}:${rhine.lanePos.toFixed(2)}:${rhine.shoulderPos.toFixed(1)}:${rhine.shoulderLane.toFixed(1)}:${farNeedAnimate ? Math.floor(nowMs / (idleOnly ? 100 : 40)) : ''}:${term.className}`;
  if (farSig !== dom.farSig) {
    dom.farSig = farSig;
    dom.farPaintedAt = nowMs;
    const ratio = Math.min(1, 1600 / width);
    const cw = Math.round(width * ratio), ch = Math.round(height * ratio);
    if (dom.canvas.width !== cw || dom.canvas.height !== ch) {
      dom.canvas.width = cw; dom.canvas.height = ch;
    }
    const ctx = dom.context;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const isDark = term.classList.contains('is-dark');
    if (dom.paintDark !== isDark) {
      dom.paintDark = isDark;
      const fog = isDark ? [16, 22, 25] : [238, 235, 227];
      const topBase = isDark ? [58, 70, 77] : [250, 247, 241];
      const spineBase = isDark ? [41, 51, 57] : [222, 215, 206];
      const sideBase = isDark ? [27, 36, 41] : [191, 180, 167];
      dom.paintStops = Array.from({ length: 8 }, (_, s) => {
        const f = Math.min(.68, s * .085);
        return [
          rhineMixRgb(topBase, fog, f),
          rhineMixRgb(spineBase, fog, f),
          rhineMixRgb(sideBase, fog, f)
        ];
      });
    }
    const t = caseThickness * 0.5, h = caseHeight * 0.5, d = caseDepth * 0.5;
    const far = dom.farCells || [];
    dom.farSnap = {
      far, sinY, cosY, sinX, cosX, perspective, sceneScale, baseOx, baseOy, offPx, offPy, pz,
      t, h
    };
    const stops = dom.paintStops;
    for (let i = 0; i < far.length; i++) {
      const cell = far[i];
      const dist = cell.lane - rhine.lanePos;
      const gain = dist < 2.5 ? 1 - rhineSmooth((dist - 2) * 2) : 0;
      let cx, cy, cz;
      if (gain > 0) {
        const pt = pose(cell.row, cell.lane, cell.key);
        cx = pt.x; cy = (pt.y - pt.drift) * gain + pt.drift; cz = pt.z;
      } else {
        cx = (cell.row - pos) * stepX; cy = wave(cell.row, cell.lane); cz = laneZ(dist);
      }

      cell.paintX = cx; cell.paintY = cy; cell.paintZ = cz; cell.halfDepth = d * depthScale(dist);
      // Project the 7 visible box corners inline (zero array allocations)
      const x0 = cx - t, x1 = cx + t, y0 = cy - h, y1 = cy + h, z0 = cz - cell.halfDepth, z1 = cz + cell.halfDepth;
      const xx00 = x0 * cosY + z0 * sinY, zz00 = -x0 * sinY + z0 * cosY;
      const xx10 = x1 * cosY + z0 * sinY, zz10 = -x1 * sinY + z0 * cosY;
      const xx11 = x1 * cosY + z1 * sinY, zz11 = -x1 * sinY + z1 * cosY;
      const xx01 = x0 * cosY + z1 * sinY, zz01 = -x0 * sinY + z1 * cosY;

      let yy, zzz, f;
      yy = y0 * cosX - zz00 * sinX; zzz = y0 * sinX + zz00 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
      const p0x = baseOx + (offPx + xx00 * sceneScale) * f, p0y = baseOy + (offPy + yy * sceneScale) * f;
      yy = y0 * cosX - zz10 * sinX; zzz = y0 * sinX + zz10 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
      const p1x = baseOx + (offPx + xx10 * sceneScale) * f, p1y = baseOy + (offPy + yy * sceneScale) * f;
      yy = y0 * cosX - zz11 * sinX; zzz = y0 * sinX + zz11 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
      const p2x = baseOx + (offPx + xx11 * sceneScale) * f, p2y = baseOy + (offPy + yy * sceneScale) * f;
      yy = y0 * cosX - zz01 * sinX; zzz = y0 * sinX + zz01 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
      const p3x = baseOx + (offPx + xx01 * sceneScale) * f, p3y = baseOy + (offPy + yy * sceneScale) * f;
      yy = y1 * cosX - zz10 * sinX; zzz = y1 * sinX + zz10 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
      const p5x = baseOx + (offPx + xx10 * sceneScale) * f, p5y = baseOy + (offPy + yy * sceneScale) * f;
      yy = y1 * cosX - zz11 * sinX; zzz = y1 * sinX + zz11 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
      const p6x = baseOx + (offPx + xx11 * sceneScale) * f, p6y = baseOy + (offPy + yy * sceneScale) * f;
      yy = y1 * cosX - zz01 * sinX; zzz = y1 * sinX + zz01 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
      const p7x = baseOx + (offPx + xx01 * sceneScale) * f, p7y = baseOy + (offPy + yy * sceneScale) * f;

      if (Math.max(p5y, p6y, p7y) < 0 || Math.min(p0y, p1y, p2y, p3y) > height) continue;
      const stop = stops[Math.min(7, Math.max(0, Math.floor((dist - 1.5) * 0.65)))];
      // Side face (shaded)
      ctx.beginPath();
      ctx.moveTo(p1x, p1y); ctx.lineTo(p5x, p5y); ctx.lineTo(p6x, p6y); ctx.lineTo(p2x, p2y);
      ctx.closePath();
      const slope = (p2y - p1y) / (p1x - p2x);
      const reach = unit * sceneScale * .38;
      const shade = ctx.createLinearGradient(p1x, p1y, p1x + slope * reach, p1y + reach);
      shade.addColorStop(0, stop[1]);
      shade.addColorStop(1, stop[2]);
      ctx.fillStyle = shade; ctx.fill();
      // Spine face (mid-tone)
      ctx.beginPath();
      ctx.moveTo(p3x, p3y); ctx.lineTo(p2x, p2y); ctx.lineTo(p6x, p6y); ctx.lineTo(p7x, p7y);
      ctx.closePath();
      ctx.fillStyle = stop[1]; ctx.fill();
      // Top face (brightest)
      ctx.beginPath();
      ctx.moveTo(p0x, p0y); ctx.lineTo(p1x, p1y); ctx.lineTo(p2x, p2y); ctx.lineTo(p3x, p3y);
      ctx.closePath();
      ctx.fillStyle = stop[0]; ctx.fill();
      if (dist > 2.5 && p1y > 0) {
        ctx.fillStyle = stop[2];
        ctx.beginPath();
        ctx.ellipse(p1x + (p2x - p1x) * .035, p1y + (p2y - p1y) * .035 + unit * sceneScale * .14,
          unit * sceneScale * .022, unit * sceneScale * .044, .15, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  if (!idleOnly) {
    const currentHero = prepareRhineHero(dom, heroKey, selSlot, selLane, inspecting);
    for (let i = 0; i < dom.heroes.length; i++) {
      const el = dom.heroes[i];
      if (!el._rhineKey) continue;
      const isCurrent = el === currentHero;
      const ready = el._rhineReady;
      el._rhineAlpha = isCurrent && ready ? previewAlpha : 0;
      if (!isCurrent && el._rhineAlpha < .003) {
        write(el, 'display', 'none');
        el.classList.remove('is-selected', 'is-expanded', 'is-retiring');
        el.setAttribute('aria-expanded', 'false'); el.tabIndex = -1;
        el._rhineKey = ''; continue;
      }
      const row = Number(el.dataset.slotIdx), lane = Number(el.dataset.laneIdx);
      const isDetailTarget = isCurrent && inspecting;
      const hp = pose(row, lane, el._rhineKey, isDetailTarget);
      write(el, 'transform', `translate3d(${hp.x.toFixed(1)}px,${hp.y.toFixed(1)}px,${(hp.z + .8).toFixed(1)}px)`);
      write(el, 'display', ready ? 'block' : 'none');
      const alpha = rhineFmtAlpha(el._rhineAlpha);
      for (let f = 0; f < el._rhineFaces.length; f++) write(el._rhineFaces[f], 'opacity', alpha);
      el.classList.toggle('is-selected', isCurrent && !rhine.detailOpen);
      el.classList.toggle('is-retiring', !isCurrent);
      el.classList.toggle('is-resting', !inspecting);
      el.classList.toggle('is-expanded', isDetailTarget);
      if (isDetailTarget) {
        const pr = rhineSmooth((dm - .46) / .45).toFixed(4);
        if (el._rhineReveal !== pr) { el._rhineReveal = pr; el.style.setProperty('--rhine-poster-reveal', pr); }
      }
      el.setAttribute('aria-expanded', String(isDetailTarget));
      el.tabIndex = isCurrent ? 0 : -1;
      const box = el.firstElementChild;
      if (box) {
        if (isDetailTarget) {
          const t = orbit;
          const turn = rhineSmooth((dm - .4) / .54);
          // Translate along the screen normal, then apply the remaining sleeve tilt.
          // Otherwise the deep extraction travels sideways as the camera orbits.
          const rotY = (1 - turn) * (90 + ry);
          const tilt = (1 - turn) * rx;
          const sleeveWidth = caseDepth / (compact ? 176 : width <= 1000 ? 202 : 218);
          const stretch = 1 + (sleeveWidth - 1) * (1 - rhineSmooth((dm - .32) / .42));
          box.style.setProperty('--rhine-sleeve-width', stretch.toFixed(4));
          const targetHeight = compact ? Math.min(height * 0.36, 300) : Math.min(height * .68, height - 178, width * .54);
          const targetScale = Math.max(0.68, Math.min(1.95, targetHeight / (caseHeight * sceneScale * (compact ? 1.16 : 1.03))));
          const scale = 1 + t * (targetScale - 1);
          const pullX = t * (compact ? 6 : -width * (width <= 1000 ? .025 : .069) / sceneScale);
          const pullY = t * (compact ? -30 : height * 0.02 / sceneScale);
          // Keep clearance in world units, including on wide displays where the rack scales up.
          const pullZ = t * (compact ? 150 : caseDepth + caseHeight * .55);
          const flipY = 180 * rhineSmooth(rhine.flipMix) + rhine.inspectYaw * t;
          write(box, 'transform', `rotateY(${(-ry).toFixed(2)}deg) rotateX(${(-rx).toFixed(2)}deg) translate3d(${pullX.toFixed(1)}px,${pullY.toFixed(1)}px,${pullZ.toFixed(1)}px) scale(${scale.toFixed(3)}) rotateX(${tilt.toFixed(2)}deg) rotateY(${(rotY + flipY).toFixed(2)}deg) scaleX(${stretch.toFixed(4)})`);
        } else {
          write(box, 'transform', '');
        }
      }
    }
  }
  rhine.layoutAt = nowMs;
}

function scheduleRhineTick() {
  if (rhine.raf || page !== 'archive' || document.hidden) return;
  const motionQuery = rhine.dom?.reducedMotion || matchMedia('(prefers-reduced-motion: reduce)');
  rhine.lastFrameAt = performance.now();
  const step = now => {
    rhine.raf = 0;
    if (page !== 'archive' || !rhine.dom) return;
    if (document.hidden) return;
    const dt = Math.min(0.05, Math.max(0.004, (now - rhine.lastFrameAt) * 0.001));
    rhine.lastFrameAt = now;
    const detailTarget = rhine.detailOpen ? 1 : 0;
    const detailCol = rhineCurrentColumn(rhine.detailLane);
    const detailCard = detailCol?.cards?.[rhineWrap(rhine.detailSlot, detailCol.cards.length)];
    const flipTarget = (rhine.detailOpen && detailCard && flippedCards.has(detailCard.key)) ? 1 : 0;

    if (motionQuery.matches) {
      rhine.pos = rhine.target;
      rhine.vel = 0;
      rhine.lanePos = rhine.laneTarget;
      rhine.laneVel = 0;
      rhine.shoulderPos = rhine.target;
      rhine.shoulderVel = 0;
      rhine.shoulderLane = rhine.laneTarget;
      rhine.shoulderLaneVel = 0;
      rhine.detailMix = detailTarget;
      rhine.flipMix = flipTarget;
      rhine.parX = 0;
      rhine.parY = 0;
      rhine.idleGain = 0;
      rhine.pulses.length = 0;
      rhine.inspectYaw = rhine.inspectYawTarget;
      rhine.coast = null;
      layoutRhineDeck(now, false);
      return;
    }

    // Critically damped springs for row & column motion
    if (rhine.coast) {
      const speed = rhine.coast;
      const decay = Math.exp(-2.4 * dt);
      const travel = (1 - decay) / 2.4;
      rhine.pos = rhine.target += speed.row * travel;
      rhine.lanePos = rhine.laneTarget += speed.lane * travel;
      speed.row *= decay;
      speed.lane *= decay;
      if (Math.max(Math.abs(speed.row), Math.abs(speed.lane)) < .6) {
        rhine.vel = speed.row;
        rhine.laneVel = speed.lane;
        settleRhinePlane();
      }
    } else if (rhine.dragDown && rhine.dragMoved && rhine.dragMode !== 'inspect') {
      rhine.pos = rhine.target;
      rhine.lanePos = rhine.laneTarget;
    } else {
      [rhine.pos, rhine.vel] = rhineSpring(rhine.pos, rhine.vel, rhine.target, 11.5, dt);
      [rhine.lanePos, rhine.laneVel] = rhineSpring(rhine.lanePos, rhine.laneVel, rhine.laneTarget, 10.5, dt);
    }

    // Continuous detail extraction & flip spring
    [rhine.shoulderPos, rhine.shoulderVel] = rhineSpring(rhine.shoulderPos, rhine.shoulderVel, rhine.target, 5, dt);
    [rhine.shoulderLane, rhine.shoulderLaneVel] = rhineSpring(rhine.shoulderLane, rhine.shoulderLaneVel, rhine.laneTarget, 4, dt);
    const travel = rhine.detailOpen ? dt / 1.3 : -dt / .98;
    rhine.detailMix = Math.max(0, Math.min(1, rhine.detailMix + travel));
    rhine.flipMix += (flipTarget - rhine.flipMix) * (1 - Math.exp(-10.5 * dt));
    if (Math.abs(flipTarget - rhine.flipMix) < 0.002) rhine.flipMix = flipTarget;
    rhine.inspectYaw += (rhine.inspectYawTarget - rhine.inspectYaw) * (1 - Math.exp(-7 * dt));
    if (Math.abs(rhine.inspectYawTarget - rhine.inspectYaw) < 0.01) rhine.inspectYaw = rhine.inspectYawTarget;

    // Subtle mouse parallax spring
    const parRate = 6.5;
    rhine.parX += (rhine.parTargetX - rhine.parX) * (1 - Math.exp(-parRate * dt));
    rhine.parY += (rhine.parTargetY - rhine.parY) * (1 - Math.exp(-parRate * dt));
    if (Math.abs(rhine.parTargetX - rhine.parX) < 0.0005) rhine.parX = rhine.parTargetX;
    if (Math.abs(rhine.parTargetY - rhine.parY) < 0.0005) rhine.parY = rhine.parTargetY;

    // Idle breathing resumes after 2.5s stillness
    const idleReady = !rhine.dragDown && !rhine.coast && !rhine.detailOpen && rhine.detailMix < .01 && (now - rhine.lastInteractAt > 2500);
    const idleTarget = idleReady ? 1 : 0;
    const idleRate = idleReady ? 0.8 : 4;
    rhine.idleGain += (idleTarget - rhine.idleGain) * (1 - Math.exp(-idleRate * dt));
    if (Math.abs(idleTarget - rhine.idleGain) < 0.002) rhine.idleGain = idleTarget;

    // Prune expired ripple pulses
    const nowSec = now * 0.001;
    if (rhine.pulses.length) rhine.pulses = rhine.pulses.filter(p => nowSec - p.time <= 3.2);

    const settled = !rhine.dragDown && !rhine.coast
      && Math.abs(rhine.pos - rhine.target) < 0.0005 && Math.abs(rhine.vel) < 0.002
      && Math.abs(rhine.lanePos - rhine.laneTarget) < 0.0005 && Math.abs(rhine.laneVel) < 0.002
      && Math.abs(rhine.shoulderPos - rhine.target) < 0.001 && Math.abs(rhine.shoulderVel) < 0.002
      && Math.abs(rhine.shoulderLane - rhine.laneTarget) < 0.001 && Math.abs(rhine.shoulderLaneVel) < 0.002
      && rhine.detailMix === detailTarget
      && Math.abs(rhine.flipMix - flipTarget) < 0.001
      && Math.abs(rhine.inspectYaw - rhine.inspectYawTarget) < 0.01
      && Math.abs(rhine.parX - rhine.parTargetX) < 0.001
      && Math.abs(rhine.parY - rhine.parTargetY) < 0.001
      && rhine.pulses.length === 0
      && rhine.hoverMix.size === 0
      && rhine.extractMix.size <= 1;

    if (settled && rhine.detailOpen) {
      layoutRhineDeck(now, false);
      return; // Stop rAF completely while reading detail view (0% idle CPU)
    }

    const idleBreathingOnly = settled && !rhine.detailOpen && rhine.idleGain >= 0.99;
    if (idleBreathingOnly) {
      if (now - rhine.lastIdlePaintAt >= 40) {
        rhine.lastIdlePaintAt = now;
        layoutRhineDeck(now, true);
      }
    } else {
      layoutRhineDeck(now, false);
    }
    rhine.raf = requestAnimationFrame(step);
  };
  rhine.raf = requestAnimationFrame(step);
}

function settleRhinePlane() {
  rhine.laneTarget = Math.round(rhine.laneTarget);
  const col = rhineCurrentColumn();
  rhine.cards = col.cards;
  archiveKind = col.key;
  setRhineTarget(Math.round(rhine.target));
  updateRhineHud(true);
}

function setRhineTarget(next, steps = 1) {
  if (rhine.coast) rhine.laneTarget = Math.round(rhine.laneTarget);
  rhine.coast = null;
  rhineTouchInteraction();
  const prev = Math.round(rhine.target);
  const val = Math.round(next);
  rhine.hoveredSlot = null;
  updateRhineHoverTip();
  rhine.target = val;
  const col = rhineCurrentColumn();
  if (col) rhine.colMemory[col.key] = val;
  if (val !== prev) {
    rhine.rollDir = val > prev ? 1 : -1;
    // A single wheel event can cross several sleeves. Render and sound it once.
    for (let i = steps - 1; i >= 0; i--)
      rhineEmitPulse(val - i * rhine.rollDir, Math.round(rhine.laneTarget));
    archiveAudio.play('tick');
    updateRhineHud(true);
  }
  scheduleRhineTick();
}

function flipRhineActive() {
  const col = rhineCurrentColumn(rhine.detailOpen ? rhine.detailLane : Math.round(rhine.laneTarget));
  if (!col || !col.cards.length) return;
  const slotIdx = rhine.detailOpen ? rhine.detailSlot : Math.round(rhine.target);
  const cardIdx = rhineWrap(slotIdx, col.cards.length);
  const card = col.cards[cardIdx];
  if (!card) return;
  if (!rhine.detailOpen) {
    setRhineDetailOpen(true);
    return;
  }
  archiveAudio.play('ui-tick');
  const back = !flippedCards.has(card.key);
  if (back) flippedCards.add(card.key); else flippedCards.delete(card.key);
  const el = rhine.dom?.hero;
  if (el) {
    el.classList.toggle('is-flipped', back);
    const scan = el.querySelector('.rhine-scanline');
    if (scan) { scan.classList.remove('is-scanning'); void scan.offsetWidth; scan.classList.add('is-scanning'); }
  }
  renderRhineDetailPanel();
  layoutRhineDeck();
  scheduleRhineTick();
}

function rhinePointInQuad(px, py, x0, y0, x1, y1, x2, y2, x3, y3) {
  let inside = false;
  if ((y0 > py) !== (y3 > py) && px < (x3 - x0) * (py - y0) / (y3 - y0) + x0) inside = !inside;
  if ((y1 > py) !== (y0 > py) && px < (x0 - x1) * (py - y1) / (y0 - y1) + x1) inside = !inside;
  if ((y2 > py) !== (y1 > py) && px < (x1 - x2) * (py - y2) / (y1 - y2) + x2) inside = !inside;
  if ((y3 > py) !== (y2 > py) && px < (x2 - x3) * (py - y3) / (y2 - y3) + x3) inside = !inside;
  return inside;
}

function rhinePointerCell(event) {
  const el = event.target.closest('.rhine-item, .rhine-vault-case');
  if (el) return { row: Number(el.dataset.slotIdx), lane: Number(el.dataset.laneIdx) };
  const dom = rhine.dom;
  if (!dom || event.target !== dom.canvas || rhine.detailOpen || !dom.farSnap) return null;
  const rect = dom.rect || (dom.rect = dom.stage.getBoundingClientRect());
  const x = event.clientX - rect.left, y = event.clientY - rect.top;
  const s = dom.farSnap;
  const { far, sinY, cosY, sinX, cosX, perspective, sceneScale, baseOx, baseOy, offPx, offPy, pz,
    t, h } = s;
  for (let n = far.length - 1; n >= 0; n--) {
    const cell = far[n];
    const cx = cell.paintX, cy = cell.paintY, cz = cell.paintZ;
    const x0 = cx - t, x1 = cx + t, y0 = cy - h, y1 = cy + h, z0 = cz - cell.halfDepth, z1 = cz + cell.halfDepth;
    const xx00 = x0 * cosY + z0 * sinY, zz00 = -x0 * sinY + z0 * cosY;
    const xx10 = x1 * cosY + z0 * sinY, zz10 = -x1 * sinY + z0 * cosY;
    const xx11 = x1 * cosY + z1 * sinY, zz11 = -x1 * sinY + z1 * cosY;
    const xx01 = x0 * cosY + z1 * sinY, zz01 = -x0 * sinY + z1 * cosY;
    let yy, zzz, f;
    yy = y0 * cosX - zz00 * sinX; zzz = y0 * sinX + zz00 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
    const p0x = baseOx + (offPx + xx00 * sceneScale) * f, p0y = baseOy + (offPy + yy * sceneScale) * f;
    yy = y0 * cosX - zz10 * sinX; zzz = y0 * sinX + zz10 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
    const p1x = baseOx + (offPx + xx10 * sceneScale) * f, p1y = baseOy + (offPy + yy * sceneScale) * f;
    yy = y0 * cosX - zz11 * sinX; zzz = y0 * sinX + zz11 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
    const p2x = baseOx + (offPx + xx11 * sceneScale) * f, p2y = baseOy + (offPy + yy * sceneScale) * f;
    yy = y0 * cosX - zz01 * sinX; zzz = y0 * sinX + zz01 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
    const p3x = baseOx + (offPx + xx01 * sceneScale) * f, p3y = baseOy + (offPy + yy * sceneScale) * f;
    yy = y1 * cosX - zz10 * sinX; zzz = y1 * sinX + zz10 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
    const p5x = baseOx + (offPx + xx10 * sceneScale) * f, p5y = baseOy + (offPy + yy * sceneScale) * f;
    yy = y1 * cosX - zz11 * sinX; zzz = y1 * sinX + zz11 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
    const p6x = baseOx + (offPx + xx11 * sceneScale) * f, p6y = baseOy + (offPy + yy * sceneScale) * f;
    yy = y1 * cosX - zz01 * sinX; zzz = y1 * sinX + zz01 * cosX; f = perspective / (perspective - (zzz * sceneScale + pz));
    const p7x = baseOx + (offPx + xx01 * sceneScale) * f, p7y = baseOy + (offPy + yy * sceneScale) * f;
    if (rhinePointInQuad(x, y, p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y)
      || rhinePointInQuad(x, y, p3x, p3y, p2x, p2y, p6x, p6y, p7x, p7y)
      || rhinePointInQuad(x, y, p1x, p1y, p5x, p5y, p6x, p6y, p2x, p2y)) {
      return { row: cell.row, lane: cell.lane };
    }
  }
  return null;
}

function initRhineStage() {
  const stage = $('#rhine-stage');
  if (!stage || !rhine.columns.length) return;
  rhine.cellMap.clear();
  rhine.freeCells = [...stage.querySelectorAll('.rhine-vault-case')];
  for (const el of rhine.freeCells) el._rhine = { title: el.querySelector('.rhine-v-title'), img: el.querySelector('.rhine-v-poster'), spine: el.querySelector('.rhine-v-spine'), faces: [...el.querySelectorAll('.rhine-v-face')] };
  const canvas = $('#rhine-far-field');
  const heroes = [...$('#rhine-deck').children];
  for (const el of heroes) {
    el._rhineKey = '';
    el._rhineMediaSig = '';
    el._rhineAlpha = 0;
    el._rhineReady = false;
    el._rhineFaces = [...el.querySelectorAll('.rhine-face')];
    el._rhineRefs = {
      spineNum: el.querySelector('.rhine-spine-num'),
      spineTitle: el.querySelector('.rhine-spine-title'),
      spineTag: el.querySelector('.rhine-spine-tag'),
      labelNum: el.querySelector('.rhine-sleeve-label strong'),
      labelTitle: el.querySelector('.rhine-sleeve-label small'),
      frontImg: el.querySelector('.rhine-face-front .rhine-art img'),
      backArt: el.querySelector('.rhine-face-back .rhine-art')
    };
  }
  const rect = stage.getBoundingClientRect();
  rhine.dom = {
    stage, canvas, context: canvas.getContext('2d', { alpha: true }),
    farSnap: null, farCells: [], drawnCells: [],
    width: stage.clientWidth || Math.round(rect.width),
    height: stage.clientHeight || Math.round(rect.height),
    rect,
    reducedMotion: matchMedia('(prefers-reduced-motion: reduce)'),
    previewWorld: $('.rhine-preview-world'), shade: $('.rhine-preview-shade'), callout: $('#rhine-callout'),
    world: $('#rhine-world'), grid: $('#rhine-grid'), term: $('#rhine-terminal'), heroes, hero: heroes[0],
    originRow: Math.round(rhine.pos), originLane: Math.round(rhine.lanePos),
    frustumPos: NaN, frustumLane: NaN
  };
  if (typeof ResizeObserver !== 'undefined') {
    rhine.resizeObserver = new ResizeObserver(() => {
      if (!rhine.dom) return;
      rhine.dom.width = stage.clientWidth;
      rhine.dom.height = stage.clientHeight;
      rhine.dom.rect = stage.getBoundingClientRect();
      rhine.frustumAt = 0;
      layoutRhineDeck();
      scheduleRhineTick();
    });
    rhine.resizeObserver.observe(stage);
  }
  rhine.visHandler = () => {
    if (document.hidden) archiveAudio.close();
    if (!document.hidden && page === 'archive') {
      rhine.lastFrameAt = performance.now();
      scheduleRhineTick();
    }
  };
  document.addEventListener('visibilitychange', rhine.visHandler);
  layoutRhineDeck();
  updateRhineHud(false);
  scheduleRhineTick();

  // Accumulate small trackpad deltas. Each full detent selects a real row.
  let wheelTotal = 0, wheelTime = 0;
  stage.addEventListener('wheel', event => {
    if (event.ctrlKey || rhine.dragDown || event.target.closest('.rhine-detail-panel')) return;
    event.preventDefault();
    const now = performance.now();
    const primary = Math.abs(event.deltaY) >= Math.abs(event.deltaX) ? event.deltaY : event.deltaX;
    const scale = event.deltaMode === 1 ? 40 : event.deltaMode === 2 ? stage.clientHeight : 1;
    const delta = Math.max(-300, Math.min(300, primary * scale));
    if (now - wheelTime > 180 || Math.sign(delta) !== Math.sign(wheelTotal)) wheelTotal = 0;
    wheelTime = now;
    wheelTotal += delta;
    const steps = Math.floor(Math.abs(wheelTotal) / 100);
    if (!steps) return;
    const direction = Math.sign(wheelTotal);
    wheelTotal -= direction * steps * 100;
    if (rhine.detailOpen) setRhineDetailOpen(false);
    setRhineTarget(Math.round(rhine.target) + direction * steps, steps);
  }, { passive: false });

  // Mouse parallax + hover lift + Drag with rolling-window inertia
  stage.addEventListener('pointerdown', event => {
    if (event.button !== 0 || rhine.dragDown || !rhine.dom?.dragMap) return;
    if (event.target.closest('button, a, .rhine-detail-panel, .rhine-float-head, .rhine-stage-footer, .rhine-callout')) return;
    rhineTouchInteraction();
    rhine.coast = null;
    rhine.dragDown = true;
    rhine.dragMoved = false;
    rhine.dragMode = rhine.detailOpen && event.target.closest('.rhine-item.is-expanded') ? 'inspect' : 'plane';
    rhine.dragStartYaw = rhine.inspectYawTarget;
    rhine.dragPointerId = event.pointerId;
    rhine.dragStartX = event.clientX;
    rhine.dragStartY = event.clientY;
    rhine.dragMap = rhine.dom.dragMap;
    rhine.dragLastTime = event.timeStamp;
    rhine.dragStartPos = rhine.pos;
    rhine.dragStartLane = rhine.lanePos;
    rhine.dragSamples = [{ x: event.clientX, y: event.clientY, t: event.timeStamp }];
    wheelTotal = 0;
  });

  stage.addEventListener('pointermove', event => {
    const dom = rhine.dom;
    if (!dom) return;
    const rect = dom.rect || (dom.rect = stage.getBoundingClientRect());
    // Subtle restrained camera parallax
    if (rhine.dragDown || rhine.detailOpen || event.target === dom.canvas) {
      // A small camera shift can put a nearer spine over a distant pointer target.
      rhine.parTargetX = rhine.parX;
      rhine.parTargetY = rhine.parY;
    } else if (event.pointerType !== 'touch') {
      rhine.parTargetX = Math.max(-1, Math.min(1, ((event.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1));
      rhine.parTargetY = Math.max(-1, Math.min(1, ((event.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1));
      if (!rhine.raf) scheduleRhineTick();
    }

    if (rhine.dragDown && event.pointerId === rhine.dragPointerId) {
      const dx = event.clientX - rhine.dragStartX;
      const dy = event.clientY - rhine.dragStartY;
      if (!rhine.dragMoved) {
        if (Math.hypot(dx, dy) <= 7) return;
        rhine.dragMoved = true;
        if (rhine.dragMode !== 'inspect') {
          rhine.vel = rhine.laneVel = 0;
          if (rhine.detailOpen) setRhineDetailOpen(false);
        }
        rhine.hoveredSlot = null;
        updateRhineHoverTip();
        stage.classList.add('is-dragging');
        try { stage.setPointerCapture?.(event.pointerId); } catch {}
      }
      rhineTouchInteraction();
      if (rhine.dragMode === 'inspect') {
        rhine.inspectYawTarget = Math.max(-46, Math.min(46, rhine.dragStartYaw + dx * (0.004 * 180 / Math.PI)));
      } else {
        const offset = rhine.dragMap(dx, dy);
        rhine.target = rhine.dragStartPos + offset.row;
        rhine.laneTarget = rhine.dragStartLane + offset.lane;
        const samples = rhine.dragSamples;
        const record = point => {
          const x = point.clientX, y = point.clientY, t = point.timeStamp;
          const last = samples.at(-1), prior = samples.at(-2);
          if (x === last.x && y === last.y) return;
          if (prior && (x-last.x)*(last.x-prior.x) + (y-last.y)*(last.y-prior.y) < 0)
            samples.splice(0, samples.length - 1);
          if (last.t === t) samples.pop();
          samples.push({x, y, t});
          while (samples.length > 32 || t - samples[0].t > 120) samples.shift();
          rhine.dragLastTime = t;
        };
        for (const point of event.getCoalescedEvents?.() || []) record(point);
        record(event);
      }
      scheduleRhineTick();
      return;
    }

    // Hover lift detection on unselected spines
    if (event.pointerType !== 'touch' && !rhine.detailOpen) {
      const cell = rhinePointerCell(event);
      const hovSlot = cell?.row ?? null;
      const hovLane = cell?.lane ?? null;
      if (hovSlot !== rhine.hoveredSlot || hovLane !== rhine.hoveredLane) {
        rhine.hoveredSlot = hovSlot;
        rhine.hoveredLane = hovLane;
        if (hovSlot !== null) rhineTouchInteraction();
        updateRhineHoverTip();
        scheduleRhineTick();
      }
    }
  });

  const endDrag = event => {
    if (!rhine.dragDown || event.pointerId !== rhine.dragPointerId) return;
    rhine.dragDown = false;
    rhine.dragPointerId = null;
    stage.classList.remove('is-dragging');
    try { stage.releasePointerCapture?.(event.pointerId); } catch {}
    if (!rhine.dragMoved) {
      rhine.laneTarget = Math.round(rhine.laneTarget);
      setRhineTarget(Math.round(rhine.target));
      return;
    }
    rhine.suppressClickUntil = performance.now() + 180;
    rhine.dragMoved = false;
    if (rhine.dragMode === 'inspect') return;
    const samples = rhine.dragSamples;
    rhine.dragSamples = [];
    const first = samples[0], last = samples.at(-1);
    const span = last.t - first.t;
    rhine.pos = rhine.target;
    rhine.lanePos = rhine.laneTarget;
    if (event.type !== 'pointercancel' && !rhine.dom.reducedMotion.matches &&
        event.timeStamp - rhine.dragLastTime <= 80 && span >= 8) {
      const delta = rhine.dragMap(last.x - first.x, last.y - first.y);
      const peak = Math.max(Math.abs(delta.row), Math.abs(delta.lane));
      if (peak * 1000 / span >= .75) {
        // A shared limit preserves the direction of fast diagonal flicks.
        const rate = Math.min(1000 / span, 22 / peak);
        rhine.coast = { row: delta.row * rate, lane: delta.lane * rate };
        scheduleRhineTick();
        return;
      }
    }
    settleRhinePlane();
  };
  stage.addEventListener('pointerup', endDrag);
  stage.addEventListener('pointercancel', endDrag);

  stage.addEventListener('pointerleave', () => {
    rhine.parTargetX = 0;
    rhine.parTargetY = 0;
    if (rhine.hoveredSlot !== null) {
      rhine.hoveredSlot = null;
      updateRhineHoverTip();
    }
  });

  stage.addEventListener('scroll', () => {
    if (stage.scrollLeft || stage.scrollTop) {
      stage.scrollLeft = 0;
      stage.scrollTop = 0;
    }
  });
  stage.addEventListener('mousedown', event => {
    if (event.target.closest('.rhine-item, .rhine-vault-case')) event.preventDefault();
  });

  stage.addEventListener('click', event => {
    if (rhine.dragMoved || performance.now() < rhine.suppressClickUntil) { rhine.dragMoved = false; return; }
    if (event.target.closest('.rhine-stage-footer, .rhine-callout, .rhine-detail-panel, .rhine-float-head, button, a')) return;
    const cell = rhinePointerCell(event);
    if (!cell) {
      if (rhine.detailOpen) setRhineDetailOpen(false);
      return;
    }
    const slotIdx = cell.row;
    const laneIdx = cell.lane;
    if (laneIdx !== Math.round(rhine.laneTarget)) {
      rhineSelectColumn(laneIdx, slotIdx);
      return;
    }
    if (rhine.detailOpen) {
      if (slotIdx === rhine.detailSlot) {
        flipRhineActive();
      } else {
        setRhineDetailOpen(false);
        setRhineTarget(slotIdx);
      }
      return;
    }
    if (slotIdx === Math.round(rhine.target)) {
      setRhineDetailOpen(true);
    } else {
      setRhineTarget(slotIdx);
    }
  });
}

function passwordField(id, label, link = '', help = '') {
  return `<div class="field">
    <div class="label-row">
      <label for="${id}">${label} ${settings[id + '_set'] ? '<span class="badge good">已保存</span>' : ''}</label>
      ${link ? `<a href="${link}" target="_blank" rel="noreferrer">获取凭据 ${icon('external')}</a>` : ''}
    </div>
    <div class="password-wrap">
      <input id="${id}" name="${id}" type="password" autocomplete="new-password" placeholder="${settings[id + '_set'] ? '留空保持不变' : '填写凭据'}">
      <button type="button" class="toggle-vis" data-action="toggle-secret" data-target="${id}" aria-label="显示凭据" aria-pressed="false">${icon('eye')}</button>
    </div>
    ${help ? `<span class="hint">${help}</span>` : ''}
  </div>`;
}

function settingsPage() {
  return heading('软件设置') +
    `<form id="settings-form">
      <div class="settings-grid">
        <section class="card">
          <h2>数据源</h2>
          ${passwordField('tmdb_token', 'TMDB Read Access Token', 'https://www.themoviedb.org/settings/api')}
          <details class="sub-details">
            <summary class="quiet sub-summary">改用 TMDB API Key ${icon('chevron', 'icon-xs')}</summary>
            ${passwordField('tmdb_api_key', 'TMDB API Key')}
          </details>
          ${passwordField('fanart_key', 'Fanart.tv API Key', 'https://fanart.tv/get-an-api-key/')}
          <label class="check"><input name="use_bangumi" type="checkbox" ${settings.use_bangumi ? 'checked' : ''}>启用 Bangumi 番剧补充</label>
          <div class="actions card-actions">
            <button type="button" class="secondary" data-action="test" data-target="tmdb">测试 TMDB</button>
            <button type="button" class="secondary" data-action="test" data-target="fanart">测试 Fanart.tv</button>
          </div>
        </section>

        <section class="card">
          <h2>DeepSeek</h2>
          ${passwordField('deepseek_key', 'DeepSeek API Key', 'https://platform.deepseek.com/')}
          <label class="check"><input name="use_deepseek" type="checkbox" ${settings.use_deepseek ? 'checked' : ''}>启用译名检索</label>
          <label class="check"><input name="visual_dedup" type="checkbox" ${settings.visual_dedup ? 'checked' : ''}>启用 OCR 简体筛选与构图去重</label>
          <div class="actions card-actions">
            <button type="button" class="secondary" data-action="test" data-target="deepseek">测试 DeepSeek</button>
          </div>
        </section>

        <section class="card">
          <h2>网络代理</h2>
          <div class="field">
            <label for="api_proxy">接口代理</label>
            <input id="api_proxy" name="api_proxy" value="${E(settings.api_proxy)}" placeholder="留空直连，例如 http://127.0.0.1:7897">
          </div>
          <div class="field">
            <label for="image_proxy">图片代理</label>
            <input id="image_proxy" name="image_proxy" value="${E(settings.image_proxy)}" placeholder="留空直连，例如 http://127.0.0.1:7897">
          </div>
          <div class="actions card-actions">
            <button type="button" class="secondary" data-action="test" data-target="image">测试图片连接</button>
          </div>
          <div id="test-result" class="test-result" role="status"></div>
        </section>

        <section class="card">
          <h2>保存与目录</h2>
          <div class="field">
            <label for="output_dir">海报保存目录</label>
            <div class="folder-picker">
              <input id="output_dir" name="output_dir" value="${E(settings.output_dir)}">
              ${desktopMode ? '<button type="button" class="secondary" data-action="choose-folder">选择文件夹</button>' : ''}
            </div>
          </div>
          <p class="hint">电影与剧集每季最多保存 2 张（简体中文优先，无简体使用原版）。</p>
          <p class="hint path-line">数据目录：${E(settings.data_dir)}</p>
        </section>
      </div>
      <div class="settings-actions">
        <button type="submit" class="primary">保存设置</button>
      </div>
    </form>
    <div class="attribution">
      <a href="https://www.themoviedb.org" target="_blank" rel="noreferrer"><img src="/tmdb-logo.svg" width="84" alt="TMDB"></a>
      <p class="hint">图片来源：TMDB、Fanart.tv、Bangumi。This product uses the TMDB API but is not endorsed or certified by TMDB.</p>
    </div>`;
}

async function saveSettings() {
  const form = $('#settings-form');
  if (!form) return;
  const data = Object.fromEntries(new FormData(form));
  data.use_deepseek = form.elements.use_deepseek.checked;
  data.use_bangumi = form.elements.use_bangumi.checked;
  data.visual_dedup = form.elements.visual_dedup.checked;
  settings = await api('/api/settings', data);
  ['tmdb_token','tmdb_api_key','fanart_key','deepseek_key'].forEach(k => {
    if (form.elements[k]) {
      form.elements[k].value = '';
      form.elements[k].type = 'password';
      form.elements[k].placeholder = '留空保持不变';
    }
  });
}

function seasonTitleForItem(item, season) {
  if (season !== null && season !== undefined) return `第 ${season} 季`;
  return item.selected?.media_type === 'movie' ? '电影' : '整剧封面';
}

function openItem(id, trigger) {
  const item = state.items.find(i => i.id === id);
  if (!item) return;
  const job=state.jobs.find(job=>job.id===item.job_id) || {status:'paused'};
  const body = $('#dialog-content');
  const curation = (item.curation_results || []).map(r => {
    const excluded = r.ocr_checked ? (r.decisions || []).filter(d => ['exclude_ocr_version', 'ocr_error', 'unreadable_image'].includes(d.decision)).slice(0, 12) : [];
    const prefix = r.season !== undefined ? `${seasonTitleForItem(item, r.season)} · ` : '';
    return `<div class="evidence">
      <strong>${E(prefix)}筛选统计</strong>：已识别 ${r.ocr_checked || 0} 张，排除 ${r.ocr_excluded || 0} 张，失败 ${r.ocr_errors || 0} 张，保留 ${r.selected} 张。
      ${r.unreviewed_by_source_language ? `<br>其他或未核查图片 ${r.unreviewed_by_source_language} 张。` : ''}
      ${r.scope_note?`<p class="hint">${E(r.scope_note)}</p>`:''}
      ${excluded.length ? `<details class="debug-details"><summary>查看未保留项（${excluded.length}）</summary>${excluded.map(d => `<div class="sub-item"><strong>${E(d.source)}</strong>：${E(d.reason)}${d.ocr_result ? `<details><summary>OCR 原文</summary><pre class="ocr-text">${E(d.ocr_result.text)}</pre></details>` : ''}</div>`).join('')}</details>` : ''}
    </div>`;
  }).join('');
  body.innerHTML = `<div class="dialog-head">
      <h2 id="dialog-title">${E(item.query)}</h2>
      <button type="button" class="dialog-x" data-action="close-dialog" aria-label="关闭弹窗">${icon('close')}</button>
    </div>
    <div class="item-progress-summary" data-live-item="${id}">${itemProgressSummary(item,job)}</div>
    ${item.status === 'waiting' ? (posterReviewCards ? matchTicket(item, true) : `<div class="options">${item.options.map(o => `<article class="option"><h3>${E(o.title)} · ${E(o.date)}</h3><p>${E(o.original_title)} · ${E(mediaLabels[o.media_type] || o.media_type)}</p><p>${E(o.overview || '')}</p><button class="primary" data-action="confirm" data-id="${id}" data-provider="${E(o.provider)}" data-kind="${E(o.media_type)}" data-provider-id="${E(o.provider_id)}">确认</button></article>`).join('')}</div>`) : ''}
    ${['waiting','failed','config_error','partial'].includes(item.status) ? `<form id="item-search" data-id="${id}"><div class="field"><label for="refine-query">补充片名或原名重新搜索</label><input id="refine-query" name="query" value="${E(item.query)}" required></div><button class="secondary">重新搜索</button></form>` : ''}
    <details class="flow-details processing-log"><summary>处理日志 <span class="muted">来源、筛选与错误记录</span>${icon('chevron')}</summary><div class="flow-panel"><p class="hint">来源返回的是图片资料条数，不等于已下载图片数量。日志为打开时的记录；上方进度持续更新。</p>
    ${item.error ? `<p class="muted">${E(item.error)}</p>` : ''}
    ${item.selected ? `<div class="evidence">${E(item.selected.title)} / ${E(item.selected.original_title)}${item.selected.date ? ' · ' + E(item.selected.date) : ''}<br>来源：${E(item.selected.provider)} · <a href="${E(item.selected.source_url)}" target="_blank" rel="noreferrer">查看来源 ${icon('external')}</a></div>` : ''}
    ${item.aliases.map(a => `<div class="evidence"><strong>${E(a.name)}</strong><br>${E(a.quote)} · <a href="${E(a.url)}" target="_blank" rel="noreferrer">来源 ${icon('external')}</a></div>`).join('')}
    ${item.season_results.map(s => `<p class="muted tabular">${E(seasonTitleForItem(item, s.season))}：来源返回 ${s.available} 张，保存 ${s.downloaded} 张${s.failed ? '（部分失败）' : ''}</p>`).join('')}
    ${curation}
    ${item.warnings.length ? `<div class="evidence"><strong>处理提示</strong>${item.warnings.map(w => `<div class="sub-item">${E(w)}</div>`).join('')}</div>` : ''}</div></details>`;
  showDetailDialog(trigger);
  animateProgress(new Map());
}

function itemProgressSummary(item,job) {
  const p=taskProgress(item),status=taskItemState(item,job),active=['running','queued'].includes(job.status) && ['searching','reviewing','downloading'].includes(item.status);
  return `<strong>${active?E(itemStage(item)):E(status.text)}</strong><p>已保存 ${p.saved} 张${p.seasons_total?` · ${p.seasons_saved} / ${p.seasons_total} 季已有海报`:''}</p>${itemProgressBar(item,job)}<p class="hint">${status.tone==='attention'?'已有海报会保留，需要处理的原因可在下方日志中查看。':active?'正在处理，保存的海报会逐步出现在海报库。':'已保存的海报可在海报库查看。'}</p>`;
}

function openPoster(id, trigger) {
  const p = state.posters.find(p => p.id === id);
  if (!p) return;
  const season = seasonLabel(p);
  const lang = languageText(p) || '未标注';
  const hasDebug = p.ocr_review || p.chinese_script_review || p.visual_review;
  const debugHtml = hasDebug ? `<details class="debug-details">
    <summary>筛选与识别记录</summary>
    <div class="evidence">
      ${p.ocr_review ? `<strong>文字识别</strong><br>主标题：${E(p.ocr_review.title_text || '无')}<br>依据：${E(p.ocr_review.evidence.join('；') || '无')}<br>理由：${E(p.ocr_review.reason)}<details><summary>完整 OCR 原文</summary><pre class="ocr-text">${E(p.ocr_result.text)}</pre></details>` : ''}
      ${p.chinese_script_review ? `<strong>简繁核查</strong><br>结果：${E(scriptLabels[p.chinese_script_review.script] || p.chinese_script_review.script)}<br>依据：${E(p.chinese_script_review.evidence.join('；'))}<br>说明：${E(p.chinese_script_review.reason)}<br>` : ''}
      ${p.visual_review ? `<strong>构图比对</strong><br>${E(p.visual_review.reason)}` : ''}
    </div>
  </details>` : '';
  $('#dialog-content').innerHTML = `<div class="dialog-head">
      <h2 id="dialog-title">${E(p.title)}${season ? ` <small class="muted">${E(season)}</small>` : ''}</h2>
      <button type="button" class="dialog-x" data-action="close-dialog" aria-label="关闭弹窗">${icon('close')}</button>
    </div>
    <div class="detail-stage"><img class="detail-image" src="/media/${p.id}/original" alt="${E(p.title)}"></div>
    <div class="evidence detail-meta">
      <div class="meta-chips">
        <span class="meta-chip tabular">${p.width} × ${p.height}</span>
        <span class="meta-chip">${E(p.orientation)}</span>
        <span class="meta-chip">${E(p.source)}</span>
        <span class="meta-chip">${E(lang)}</span>
      </div>
      <div class="path-row">
        <span class="path-line">文件：${E(p.path)}</span>
        <button type="button" class="quiet copy-path-btn" data-action="copy-path" data-path="${E(p.path)}">${icon('copy', 'icon-xs')}复制路径</button>
      </div>
    </div>
    <div class="actions">
      <a class="primary" href="/media/${p.id}/original" target="_blank">打开原图 ${icon('external')}</a>
      <a class="secondary" href="${E(p.source_url)}" target="_blank" rel="noreferrer">查看来源 ${icon('external')}</a>
    </div>
    ${debugHtml}`;
  showDetailDialog(trigger);
}

async function refresh(force = false) {
  if (polling) return;
  polling = true;
  try {
    const fresh = await api('/api/state');
    const serialized = JSON.stringify(fresh);
    state = fresh;
    $('#task-count').textContent = state.jobs.length;
    const live=$('[data-live-item]');
    if(live){const item=state.items.find(item=>item.id===live.dataset.liveItem),job=item && state.jobs.find(job=>job.id===item.job_id);if(item && job){const bars=captureProgress();live.innerHTML=itemProgressSummary(item,job);animateProgress(bars);}}
    if (force || serialized !== previousState) {
      previousState = serialized;
      if ((page === 'tasks' || page === 'library') && !activeSeriesMotions && !$('#detail-dialog').open && !$('details.menu[open]') && document.activeElement?.id !== 'gallery-search') {
        if(page==='tasks' && $('#home-tasks')) {
          const focused=document.activeElement, key=focused?.dataset, bars=captureProgress();
          $('#home-tasks').innerHTML=tasksPage();animateProgress(bars);
          if(key?.action && !focused.isConnected)[...document.querySelectorAll('#home-tasks button')].find(button=>button.dataset.action===key.action && button.dataset.id===key.id && button.dataset.view===key.view)?.focus({preventScroll:true});
        } else render();
      }
    }
  } finally {
    polling = false;
  }
}

document.addEventListener('keydown', event => {
  if (page === 'archive' && !$('#detail-dialog').open && !['INPUT','TEXTAREA'].includes(document.activeElement?.tagName)) {
    if (event.key === 'Escape' && rhine.detailOpen) { event.preventDefault(); setRhineDetailOpen(false); return; }
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      if (rhine.detailOpen) setRhineDetailOpen(false);
      setRhineTarget(Math.round(rhine.target) + 1);
      return;
    }
    if (event.key === 'ArrowUp') {
      event.preventDefault();
      if (rhine.detailOpen) setRhineDetailOpen(false);
      setRhineTarget(Math.round(rhine.target) - 1);
      return;
    }
    if (event.key === 'ArrowRight') {
      event.preventDefault();
      rhineSelectColumn(Math.round(rhine.laneTarget) + 1);
      return;
    }
    if (event.key === 'ArrowLeft') {
      event.preventDefault();
      rhineSelectColumn(Math.round(rhine.laneTarget) - 1);
      return;
    }
    if (event.key === 'Home') {
      event.preventDefault();
      if (rhine.detailOpen) setRhineDetailOpen(false);
      const col = rhineCurrentColumn();
      if (col) {
        const base = Math.round(rhine.pos);
        const curIdx = rhineWrap(base, col.cards.length);
        const delta = curIdx > col.cards.length / 2 ? col.cards.length - curIdx : -curIdx;
        setRhineTarget(base + delta);
      }
      return;
    }
    if (event.key === 'Enter' || event.key === ' ') {
      if (event.target.closest('button, a')) return;
      event.preventDefault();
      if (rhine.detailOpen) flipRhineActive(); else setRhineDetailOpen(true);
      return;
    }
  }
  const menu=event.target.closest('details.menu');
  if (menu && ['ArrowDown','ArrowUp','Home','End'].includes(event.key)) {
    event.preventDefault();
    void setMenuOpen(menu,true);
    const items=[...menu.querySelectorAll('.menu-panel button:not(:disabled), .menu-panel a[href]')];
    if (!items.length) return;
    const current=items.indexOf(document.activeElement);
    const next=event.key==='Home'?0:event.key==='End'?items.length-1:event.key==='ArrowDown'?(current+1)%items.length:(current<0?items.length-1:(current-1+items.length)%items.length);
    items[next].focus();
    return;
  }
  if (event.key === 'Escape') {
    document.querySelectorAll('details.menu[open]').forEach(el => {
      void setMenuOpen(el,false);
      el.querySelector('summary')?.focus();
    });
  }
});

const flowMotions=new WeakMap();
async function setFlowOpen(details,opening) {
  const current=details.getBoundingClientRect().height;
  flowMotions.get(details)?.animation.cancel();
  const panel=details.querySelector(':scope > .flow-panel');
  details.open=true;panel.inert=!opening;
  const full=details.getBoundingClientRect().height,closed=full-panel.getBoundingClientRect().height;
  if(details.classList.contains('new-list'))composeOpen=opening;
  const animation=details.animate([{height:`${current}px`},{height:`${opening?full:closed}px`}],{duration:matchMedia('(prefers-reduced-motion: reduce)').matches?0:300,easing:'cubic-bezier(.2,.8,.2,1)',fill:'both'});
  const entry={animation,target:opening};flowMotions.set(details,entry);animation.id='flow-collapse-motion';
  await animation.finished.catch(()=>{});
  if(flowMotions.get(details)!==entry)return;
  details.open=opening;animation.cancel();flowMotions.delete(details);
  if(!opening && panel.contains(document.activeElement))details.querySelector('summary').focus();
}

document.addEventListener('click', async event => {
  const flowSummary=event.target.closest('details.flow-details > summary');
  if(flowSummary){event.preventDefault();const details=flowSummary.parentElement;void setFlowOpen(details,!(flowMotions.get(details)?.target ?? details.open));return;}
  const menuSummary=event.target.closest('details.menu > summary');
  if (menuSummary) {
    event.preventDefault();
    const menu=menuSummary.parentElement;
    document.querySelectorAll('details.menu[open]').forEach(other=>{if(other!==menu)void setMenuOpen(other,false);});
    await setMenuOpen(menu,!(menuMotions.get(menu)?.target ?? menu.open));
    return;
  }
  const packSummary = event.target.closest('.series-pack > summary');
  if (packSummary) {
    event.preventDefault();
    await toggleSeriesPack(packSummary.parentElement);
    return;
  }
  if (!event.target.closest('details.menu')) {
    document.querySelectorAll('details.menu[open]').forEach(el => { void setMenuOpen(el,false); });
  }
  const button = event.target.closest('button');
  if (!button) return;
  if (button.dataset.page) {
    navigate(button.dataset.page);
    if (page === 'archive') archiveAudio.play('ui-tick');
    return;
  }
  const {action, id} = button.dataset;
  if (!action) return;
  if(action==='new'){
    if(page!=='tasks')navigate('tasks');
    const details=$('.new-list');await setFlowOpen(details,!composeOpen);
    if(composeOpen)$('#film-list').focus({preventScroll:true});
    return;
  }
  if (action==='task-view') { taskView=button.dataset.view;taskViewInitialized=true;selectedTaskId='';render();return; }
  if (action==='select-task') { selectedTaskId=id;render();return; }
  if (action === 'flip-poster') { flipPoster(button); return; }
  if (action === 'archive-col') { rhineJumpColumnByKey(button.dataset.colKey || 'all'); return; }
  if (action === 'rhine-col-step') { rhineSelectColumn(Math.round(rhine.laneTarget) + Number(button.dataset.delta || 0)); return; }
  if (action === 'rhine-jump') {
    const slotIdx = Number(button.dataset.slot ?? button.dataset.index);
    if (rhine.detailOpen) setRhineDetailOpen(false);
    setRhineTarget(slotIdx);
    return;
  }
  if (action === 'rhine-step') {
    if (rhine.detailOpen) setRhineDetailOpen(false);
    setRhineTarget(Math.round(rhine.target) + Number(button.dataset.delta || 0));
    return;
  }
  if (action === 'rhine-expand') { setRhineDetailOpen(true); return; }
  if (action === 'rhine-collapse') { setRhineDetailOpen(false); return; }
  if (action === 'rhine-flip') { flipRhineActive(); return; }
  if (action === 'rhine-sound') {
    archiveAudio.enabled = !archiveAudio.enabled;
    button.setAttribute('aria-pressed', String(archiveAudio.enabled));
    button.textContent = archiveAudio.enabled ? '音效开' : '音效关';
    if (archiveAudio.enabled) archiveAudio.play('ui-tick');
    else archiveAudio.close();
    return;
  }
  if (action === 'rhine-theme') {
    archiveAudio.play('ui-tick');
    rhine.theme = rhine.theme === 'dark' ? 'light' : 'dark';
    const isDark = rhine.theme === 'dark';
    const term = $('#rhine-terminal');
    if (term) term.classList.toggle('is-dark', isDark);
    document.body.classList.toggle('is-archive-dark', page === 'archive' && isDark);
    button.setAttribute('aria-pressed', String(isDark));
    button.textContent = isDark ? '亮色' : '暗色';
    if (rhine.dom) { layoutRhineDeck(); scheduleRhineTick(); }
    return;
  }
  if (action === 'close-dialog') { await closeDetailDialog(); return; }
  if (action === 'copy-path') {
    const value = button.dataset.path || '';
    try { await navigator.clipboard.writeText(value); notify('已复制文件路径'); } catch { notify('无法访问剪贴板'); }
    return;
  }
  if (action === 'collapse-series') {
    const pack=button.closest('.series-pack');
    await toggleSeriesPack(pack);
    if (!pack.open) pack.querySelector('summary').focus({preventScroll:true});
    return;
  }
  if (action === 'kind-filter') {
    galleryKind = button.dataset.kind || 'all';
    render();
    [...document.querySelectorAll('.segmented button')].find(item=>item.dataset.kind===galleryKind)?.focus({preventScroll:true});
    return;
  }
  if (action === 'toggle-secret') {
    const input = document.getElementById(button.dataset.target);
    if (!input) return;
    const next = input.type === 'password';
    input.type = next ? 'text' : 'password';
    button.setAttribute('aria-pressed', String(next));
    button.setAttribute('aria-label', next ? '隐藏凭据' : '显示凭据');
    button.innerHTML = icon(next ? 'eyeOff' : 'eye');
    return;
  }
  const parentMenu = button.closest('details.menu');
  if (parentMenu) void setMenuOpen(parentMenu,false);
  button.disabled = true;
  try {
    if (action === 'choose-folder' && desktopMode) {
      const folder = await window.posterDesktop.chooseOutputFolder($('#output_dir').value);
      if (folder) { $('#output_dir').value = folder; notify('已选择文件夹，保存后生效'); }
    }
    if (action === 'go-settings') navigate('settings');
    if (action === 'control') {
      await api('/api/control', {id, action:button.dataset.control});
      taskView=button.dataset.control==='cancel'?'history':'current';taskViewInitialized=true;selectedTaskId=id;
      await refresh(true);
    }
    if (action === 'hide-job') { await api('/api/jobs/hide', {id}); await refresh(true); notify('已移除任务记录'); }
    if (action === 'folder') { const result = await api('/api/open-folder', id ? {job_id:id} : {}); notify(result.message); }
    if (action === 'original-folder') { const result = await api('/api/open-folder', {originals:true}); notify(result.message); }
    if (action === 'archive-toggle') { showArchived = !showArchived; render(); }
    if (action === 'refresh-simplified') { const job=await api('/api/refresh-simplified', {});selectedTaskId=job.id;taskView='current'; await refresh(); navigate('tasks'); notify('已开始补找简体中文海报'); }
    if (action === 'ocr-current') { const job=await api('/api/ocr-current', {});selectedTaskId=job.id;taskView='current'; await refresh(); navigate('tasks'); notify('已开始核查当前海报'); }
    if (action === 'refine') { const job=await api('/api/refine', {id});selectedTaskId=job.id;taskView='current'; await refresh(true); notify('已创建重新精选任务'); }
    if (action === 'item') openItem(id,button);
    if (action === 'poster') openPoster(id,button);
    if (action === 'test') {
      await saveSettings();
      const result = await api('/api/test', {target:button.dataset.target});
      $('#test-result').textContent = result.message;
      notify(result.message);
    }
    if (action === 'review-confirm' || action === 'review-reject' || action === 'review-reset') {
      const item = state.items.find(row => row.id === id), index = Number(button.dataset.index), wasDialog = $('#detail-dialog').open;
      if (action === 'review-confirm') {
        const row = reviewOptions(item).find(row => row.index === index);
        if (!row) throw new Error('条目已更新，请重新核对');
        const option = row.option;
        await api('/api/confirm', {id, provider:option.provider, media_type:option.media_type, provider_id:option.provider_id});
        if (wasDialog) await closeDetailDialog();
        await refresh(true);
        notify('已确认，开始下载');
      } else {
        await api(action === 'review-reset' ? '/api/reset-options' : '/api/reject-option', action === 'review-reset' ? {id} : {id, index});
        await refresh(true);
        if (wasDialog) openItem(id);
        notify(action === 'review-reset' ? '已恢复本组条目' : '已跳过，切换下一条');
      }
    }
    if (action === 'confirm') {
      await api('/api/confirm', {id, provider:button.dataset.provider, media_type:button.dataset.kind, provider_id:button.dataset.providerId});
      await closeDetailDialog();
      notify('已确认，继续下载');
      await refresh(true);
    }
  } catch (error) {
    notify(error.message);
    if (action === 'test' && $('#test-result')) $('#test-result').textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

document.addEventListener('submit', async event => {
  if (!['job-create','settings-form','item-search'].includes(event.target.id) && !event.target.matches('[data-match-search]')) return;
  event.preventDefault();
  const form = event.target;
  const button = $('button[type=submit]', form) || $('button', form);
  if (button.disabled) return;
  button.disabled = true;
  try {
    if (form.id === 'job-create') {
      const job=await api('/api/jobs', {text:form.elements.text.value, title:form.elements.title.value});
      selectedTaskId=job.id;taskView='current';taskViewInitialized=true;
      draft = ''; batchTitle = '';composeOpen=false;
      await refresh();
      navigate('tasks');
      notify('已加入任务列表');
    }
    if (form.id === 'settings-form') {
      await saveSettings();
      render();
      notify('设置已保存');
    }
    if (form.dataset.matchSearch) {
      await api('/api/search', {id:form.dataset.matchSearch, query:form.elements.query.value});
      await refresh(true);
      if ($('#detail-dialog').open) openItem(form.dataset.matchSearch);
    }
    if (form.id === 'item-search') {
      await api('/api/search', {id:form.dataset.id, query:form.elements.query.value});
      await refresh();
      openItem(form.dataset.id);
    }
  } catch (error) {
    notify(error.message);
  } finally {
    button.disabled = false;
  }
});

let searchTimer = null;
document.addEventListener('input', event => {
  if (event.target.id === 'film-list') { draft = event.target.value; $('#film-count').textContent = countNames(draft) + ' 部'; }
  if (event.target.id === 'batch-title') batchTitle = event.target.value;
  if (event.target.id === 'gallery-search') {
    galleryQuery = event.target.value;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { if (page === 'library') updateLibraryResults(); }, 130);
  }
});

document.addEventListener('change', async event => {
  if (event.target.id === 'gallery-search') {
    clearTimeout(searchTimer);
    queueMicrotask(() => { if (page === 'library') updateLibraryResults(); });
    return;
  }
  if (event.target.id === 'list-file') {
    const file = event.target.files[0];
    if (!file) return;
    if (file.size > 400000) { notify('文本文件过大，请拆分后导入'); return; }
    try {
      draft = await file.text();
      $('#film-list').value = draft;
      $('#film-count').textContent = countNames(draft) + ' 部';
      notify('已导入片单');
    } catch {
      notify('无法读取文本文件');
    }
  }
});

document.addEventListener('toggle', event => {
  if (event.target.matches('details[data-series-key]')) {
    const key = event.target.dataset.seriesKey;
    event.target.open ? expandedSeries.add(key) : expandedSeries.delete(key);
  }
  if (event.target.matches('details[data-job]')) {
    event.target.open ? expanded.add(event.target.dataset.job) : expanded.delete(event.target.dataset.job);
  }
}, true);

window.addEventListener('hashchange', () => {
  const next = location.hash.slice(1);
  if (['download','tasks','library','archive','settings'].includes(next) && next !== page) navigate(next);
});

async function init() {
  try {
    if (desktopMode) {
      const info = await window.posterDesktop.getInfo();
      $('.brand em').textContent = '桌面版 ' + info.version;
      document.title = '海报拾光';
    }
    const bootstrap = await api('/api/bootstrap');
    token = bootstrap.token;
    posterReviewCards = Array.isArray(bootstrap.features) && bootstrap.features.includes('poster-review-cards');
    resumeAvailable = Array.isArray(bootstrap.features) && bootstrap.features.includes('resumable-downloads-v1');
    settings = bootstrap.settings;
    await refresh();
    navigate(['download','tasks','library','archive','settings'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'tasks');
    setInterval(() => refresh().catch(() => notify(desktopMode ? '后台连接中断，请重新打开应用' : '服务连接中断，请检查后台是否仍在运行')), 2000);
  } catch (error) {
    $('#main').textContent = error.message;
  }
}

init();

document.addEventListener('close', event => {
  if (event.target.id === 'detail-dialog' && ['tasks','library'].includes(page)) {
    render();
    if (dialogTrigger) [...document.querySelectorAll('button[data-action]')].find(button=>button.dataset.action===dialogTrigger.dataset.action && button.dataset.id===dialogTrigger.dataset.id)?.focus({preventScroll:true});
  }
}, true);

window.addEventListener('resize', () => { syncNavPill(false); if (page === 'archive') layoutRhineDeck(); });

$('#detail-dialog')?.addEventListener('click', event => {
  if (event.target === event.currentTarget) void closeDetailDialog();
});

document.addEventListener('cancel', event => {
  if (event.target.id==='detail-dialog') {
    event.preventDefault();
    void closeDetailDialog();
  }
}, true);
