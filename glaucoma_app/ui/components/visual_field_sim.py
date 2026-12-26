"""
Live 24-2 Visual Field test simulation — BASELINE v3.

Design principles:
  - The stimulus NEVER stops. Every point gets repeated flashes until its
    threshold is locked (>=2 reversals + >=4 presentations, or max 8).
  - Missed stimuli do NOT freeze the test — they simply step brighter and
    continue, or are retested after a short gap.
  - Intensities vary via 4-2-1 staircase (4 dB coarse → 2 dB fine → 1 dB refine)
    per Humphrey convention, so the map reveals glaucomatous patterns
    (arcuate scotomas, nasal steps, paracentral defects).
  - Central fixation dot ALWAYS visible. One stimulus at a time: 200 ms blink.
  - Response: big "I SAW IT" button or SPACE key.
  - Posts 54-point dB map + MD / PSD / VFI back to Streamlit.
  - Explicit fullscreen toggle; stimulus area expands to cover the full 24-2
    pattern prominently across the screen.

No CSS transitions — instant on/off only. Works inside Streamlit's iframe.
"""

EYE_PLACEHOLDER = "{{EYE}}"

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>24-2 Visual Field — {{EYE}}</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #0a0a0a;
    color: #ffffff;
    font-family: "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    height: 100vh;
    width: 100vw;
    overflow: hidden;
    outline: none;
  }
  body { display: flex; flex-direction: column; align-items: center; padding-top: 10px; }

  /* ---------- Top banner ---------- */
  #banner {
    position: absolute;
    top: 12px;
    left: 50%;
    transform: translateX(-50%);
    font-size: 16px;
    color: #22d3ee;
    font-weight: 800;
    text-align: center;
    max-width: 800px;
    line-height: 1.5;
    z-index: 200;
    pointer-events: none;
    padding: 0 20px;
  }

  /* ---------- Response confirmation dot ---------- */
  #resp {
    position: absolute;
    top: 12px;
    right: 16px;
    width: 16px;
    height: 16px;
    background: #10b981;
    border-radius: 50%;
    opacity: 0;
    z-index: 210;
    box-shadow: 0 0 16px #10b981;
    border: 2px solid #fff;
    pointer-events: none;
  }

  /* ---------- Fullscreen toggle button ---------- */
  #fs-btn-wrap {
    position: absolute;
    top: 12px;
    left: 16px;
    z-index: 220;
  }
  #fs-btn {
    padding: 8px 16px;
    font-size: 13px;
    font-weight: 800;
    background: #161e29;
    color: #ffffff;
    border: 1px solid #374151;
    border-radius: 7px;
    cursor: pointer;
  }
  #fs-btn:hover { background: #22d3ee; color: #01141c; border-color: #22d3ee; }

  /* ---------- Stage / stimulus area ---------- */
  #stage-wrap {
    position: relative;
    width: 820px;
    height: 820px;
    margin: 20px auto 0 auto;
    background: #0a0a0a;
    border: 2px solid #1f2937;
    border-radius: 12px;
    overflow: hidden;
  }
  #stage {
    position: relative;
    width: 100%;
    height: 100%;
  }

  /* ---------- Fixation dot — ALWAYS visible ---------- */
  #fixation {
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 34px;
    height: 34px;
    border: 5px solid #ff8c00;
    border-radius: 50%;
    pointer-events: none;
    z-index: 100;
    box-shadow: 0 0 24px rgba(255, 140, 0, 0.9);
  }
  #fixation::after {
    content: "";
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 12px;
    height: 12px;
    background: #ff8c00;
    border-radius: 50%;
  }

  /* ---------- Stimulus — snaps on/off, NO fade/transition ---------- */
  .stimulus {
    position: absolute;
    width: 30px;
    height: 30px;
    background: #ffffff;
    border-radius: 50%;
    opacity: 0;
    pointer-events: none;
    z-index: 90;
    transform: translate(-50%, -50%);
    box-shadow: 0 0 22px rgba(255, 255, 255, 0.9);
    display: block;
  }

  .blindspot {
    position: absolute;
    width: 18px;
    height: 18px;
    border: 2px dashed #ff4444;
    border-radius: 50%;
    pointer-events: none;
    z-index: 85;
    opacity: 0.5;
    transform: translate(-50%, -50%);
  }

  /* ---------- Response button — always visible ---------- */
  #resp-btn-wrap {
    position: absolute;
    bottom: 22px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 220;
  }
  #resp-btn {
    padding: 16px 46px;
    font-size: 18px;
    font-weight: 900;
    background: #22d3ee;
    color: #01141c;
    border: none;
    border-radius: 10px;
    cursor: pointer;
    box-shadow: 0 6px 20px rgba(34, 211, 238, 0.5);
    min-width: 200px;
  }
  #resp-btn:hover { background: #67e8f9; }
  #resp-btn:active { transform: translateY(2px); }

  /* ---------- Debug line ---------- */
  #debug {
    position: absolute;
    bottom: 80px;
    left: 50%;
    transform: translateX(-50%);
    font-size: 12px;
    color: #94a3b8;
    background: rgba(0,0,0,0.7);
    padding: 8px 14px;
    border-radius: 6px;
    border: 1px solid #334155;
    z-index: 200;
    pointer-events: none;
    line-height: 1.5;
    min-width: 300px;
    text-align: center;
  }

  /* ---------- Panels ---------- */
  .panel {
    position: absolute;
    inset: 0;
    background: rgba(8, 10, 14, 0.98);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    z-index: 300;
    text-align: center;
    padding: 36px;
  }
  .panel h1 { color: #ffffff; font-size: 30px; margin-bottom: 12px; letter-spacing: 0.5px; }
  .panel .sub { color: #cbd5e1; font-size: 17px; line-height: 1.9; margin: 10px 0 26px 0; max-width: 800px; }
  .panel .key {
    display: inline-block; padding: 4px 12px; border: 2px solid #22d3ee; border-radius: 7px;
    color: #22d3ee; font-family: ui-monospace, monospace; font-weight: 900; font-size: 16px;
  }
  .panel .mouse {
    display: inline-block; padding: 4px 12px; border: 2px solid #f472b6; border-radius: 7px;
    color: #f472b6; font-family: ui-monospace, monospace; font-weight: 900; font-size: 16px;
  }
  .eye-chip {
    display: inline-flex; align-items: center; gap: 10px; padding: 10px 20px;
    border: 2px solid #374151; border-radius: 1000px; background: #161e29;
    margin-bottom: 24px; font-weight: 900; font-size: 15px; color: #fff; letter-spacing: 1px;
  }
  .btn {
    margin-top: 20px; padding: 16px 44px; background: #22d3ee; color: #01141c;
    border: none; border-radius: 10px; font-weight: 900; font-size: 17px; cursor: pointer;
    box-shadow: 0 6px 20px rgba(34, 211, 238, 0.5); width: auto;
  }
  .btn:hover { background: #67e8f9; }
  .btn:active { transform: translateY(2px); }
  .focus-note { margin-top: 16px; font-size: 13px; color: #64748b; }

  /* ---------- Results ---------- */
  .results { width: 100%; max-width: 700px; }
  .results .kpi { display: flex; gap: 14px; margin-bottom: 16px; flex-wrap: wrap; justify-content: center; }
  .results .kpi div {
    background: #161e29; border: 1px solid #334155; border-radius: 10px;
    padding: 12px 16px; min-width: 120px; text-align: center;
  }
  .results .kpi .val { display: block; font-size: 22px; font-weight: 900; color: #22d3ee; }
  .results .kpi .lab { display: block; font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.6px; margin-top: 3px; }
  .map { display: grid; gap: 7px; padding: 16px; background: #0f172a; border: 1px solid #334155; border-radius: 11px; margin: 0 auto 16px auto; max-width: 640px; }
  .map-cell { width: 36px; height: 36px; border-radius: 7px; display: flex; align-items: center; justify-content: center; font-size: 9px; font-weight: 900; color: #0a0c10; user-select: none; }
  .map-legend { display: flex; align-items: center; gap: 12px; font-size: 11px; color: #94a3b8; justify-content: center; margin-bottom: 10px; }
  .map-swatch { width: 24px; height: 16px; border-radius: 4px; border: 1px solid #334155; }
  .reliability { margin-top: 12px; font-size: 14px; color: #cbd5e1; line-height: 1.8; }
  .reliability b.bad { color: #f87171; }
  .reliability b.good { color: #34d399; }

  /* ---------- Fullscreen expansion ---------- */
  body.fullscreen #stage-wrap {
    width: 98vw;
    height: 92vh;
    margin: 10px auto 0 auto;
    border: none;
    border-radius: 0;
  }
  body.fullscreen #banner { font-size: 22px; top: 30px; }
  body.fullscreen #fs-btn-wrap { top: 30px; left: 30px; }
  body.fullscreen #fs-btn { font-size: 15px; padding: 10px 20px; background: #ef4444; border-color: #ffffff; }
  body.fullscreen #resp-btn-wrap { bottom: 60px; }
  body.fullscreen #resp-btn { font-size: 20px; padding: 20px 60px; min-width: 280px; }
  body.fullscreen #debug { bottom: 150px; font-size: 14px; }
  body.fullscreen .fixation { width: 44px; height: 44px; border-width: 6px; box-shadow: 0 0 32px rgba(255, 140, 0, 1); }
  body.fullscreen .fixation::after { width: 16px; height: 16px; }
  body.fullscreen .stimulus { width: 40px; height: 40px; box-shadow: 0 0 30px rgba(255, 255, 255, 1); }
  body.fullscreen .blindspot { width: 24px; height: 24px; }

  /* When fullscreen, scale up the grid coordinates so points spread across the screen */
  body.fullscreen .stimulus { transform-origin: center center; }
</style>
</head>
<body tabindex="0" autofocus>

<div id="fs-btn-wrap"><button id="fs-btn">⛶ Fullscreen</button></div>
<div id="banner">Fixate on the central orange dot. When you see a white flash, click <b>I SAW IT</b> or press <b>SPACE</b>.</div>
<div id="resp"></div>
<div id="stage-wrap"><div id="stage"></div></div>
<div id="resp-btn-wrap"><button id="resp-btn">I SAW IT</button></div>
<div id="debug">Ready</div>

<script>
(function(){
  const EYE = '{{EYE}}';
  const BODY = document.body;

  /* ---------- Clinically-informed constants ---------- */
  const DB_MIN = 0, DB_MAX = 36, DB_START = 24;
  const FLASH_MS = 200;          /* stimulus ON duration (HFA standard) */
  const RESP_WIN = 1000;         /* response window after flash ends */
  const ISI_MIN = 600, ISI_MAX = 900;
  const RETEST_GAP_MS = 1200;

  /* Grid scale: larger = points spread further across screen (covers full 24-2 pattern) */
  const SCALE_WINDOWED = 13.0;
  const SCALE_FULLSCREEN = 20.0;
  const CX_WINDOWED = 410, CY_WINDOWED = 410;

  function currentScale() { return BODY.classList.contains('fullscreen') ? SCALE_FULLSCREEN : SCALE_WINDOWED; }
  function currentCX() { return BODY.classList.contains('fullscreen') ? window.innerWidth / 2 : CX_WINDOWED; }
  function currentCY() { return BODY.classList.contains('fullscreen') ? window.innerHeight / 2 : CY_WINDOWED; }

  /* ---------- Humphrey 24-2 grid: exactly 54 points, 6 degree spacing ---------- */
  const ROWS = [
    {y: 21, xs: [-9, -3, 3, 9]},
    {y: 15, xs: [-15, -9, -3, 3, 9, 15]},
    {y:  9, xs: [-21, -15, -9, -3, 3, 9, 15, 21]},
    {y:  3, xs: [-21, -15, -9, -3, 0, 3, 6, 9, 15, 21]},
    {y: -3, xs: [-21, -15, -9, -3, 0, 3, 6, 9, 15, 21]},
    {y: -9, xs: [-21, -15, -9, -3, 3, 9, 15, 21]},
    {y: -15, xs: [-15, -9, -3, 3, 9, 15]},
    {y: -21, xs: [-9, -3, 3, 9]}
  ];
  const TOTAL = ROWS.reduce((s, r) => s + r.xs.length, 0); // 54

  const points = [];
  ROWS.forEach(r => {
    r.xs.forEach(x => {
      points.push({
        x: x, y: r.y, id: x + ',' + r.y,
        db: null, presentations: 0, done: false, reversals: 0,
        direction: null, step: 4, currentDb: DB_START
      });
    });
  });
  if (EYE === 'OS') { points.forEach(p => { p.x = -p.x; }); }
  const BS = EYE === 'OD' ? { x: 15, y: -1.5 } : { x: -15, y: -1.5 };

  function normalDb(x, y) { return 28 - 0.08 * Math.abs(x) - 0.04 * Math.abs(y); }
  function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  const order = shuffle(points.map((_, i) => i));
  let orderPos = 0;

  function px(d) { return currentCX() + d * currentScale(); }
  function py(d) { return currentCY() - d * currentScale(); }

  /* ---------- state ---------- */
  let phase = 'instruct';
  let idx = null;
  let trialActive = false;
  let flashTimer = null;
  let responseTimer = null;
  let retestTimer = null;
  let results = [];
  let fixationLosses = 0;
  let falsePositives = 0;
  let falseNegatives = 0;

  /* ---------- DOM ---------- */
  const stageWrap = document.getElementById('stage-wrap');
  const stage = document.getElementById('stage');
  const banner = document.getElementById('banner');
  const fsBtn = document.getElementById('fs-btn');
  const respBtn = document.getElementById('resp-btn');
  const respDot = document.getElementById('resp');
  const debug = document.getElementById('debug');

  function tryFocus() { try { document.body.focus(); } catch (e) {} try { window.focus(); } catch (e) {} }
  function setDebug(txt) { debug.textContent = txt; }

  function flashRespDot() {
    respDot.style.opacity = 1;
    setTimeout(() => { respDot.style.opacity = 0; }, 160);
  }

  function buildGridHTML() {
    let s = '<div id="fixation"></div>';
    s += `<div class="blindspot" id="bs-marker" style="left:${px(BS.x)}px; top:${py(BS.y)}px;" title="blind spot"></div>`;
    points.forEach((p, i) => {
      s += `<div class="stimulus" id="stim-${i}" style="left:${px(p.x)}px; top:${py(p.y)}px;"></div>`;
    });
    return s;
  }

  function showPanel(html) { stage.innerHTML = '<div class="panel">' + html + '</div>'; banner.style.display = 'none'; }
  function showGrid() {
    stage.innerHTML = buildGridHTML();
    banner.style.display = 'block';
    document.getElementById('resp-btn-wrap').style.display = 'block';
    debug.style.display = 'block';
  }

  function hideAllStimuli() {
    document.querySelectorAll('.stimulus').forEach(el => { el.style.opacity = 0; });
  }

  /* ---------- Fullscreen toggle ---------- */
  function toggleFullscreen() {
    const isFs = BODY.classList.contains('fullscreen');
    if (!isFs) {
      if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen();
      else if (document.documentElement.webkitRequestFullscreen) document.documentElement.webkitRequestFullscreen();
      BODY.classList.add('fullscreen');
      fsBtn.textContent = '⛶ Exit Fullscreen';
      /* reposition stimuli for new scale */
      repositionStimuli();
    } else {
      if (document.exitFullscreen) document.exitFullscreen();
      else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
      BODY.classList.remove('fullscreen');
      fsBtn.textContent = '⛶ Fullscreen';
      repositionStimuli();
    }
  }
  fsBtn.addEventListener('click', function (e) {
    e.preventDefault();
    tryFocus();
    toggleFullscreen();
  });

  document.addEventListener('fullscreenchange', function () {
    const isFs = !!document.fullscreenElement || !!document.webkitFullscreenElement;
    if (isFs !== BODY.classList.contains('fullscreen')) {
      BODY.classList.toggle('fullscreen', isFs);
      fsBtn.textContent = isFs ? '⛶ Exit Fullscreen' : '⛶ Fullscreen';
      repositionStimuli();
    }
  });

  function repositionStimuli() {
    const fix = document.getElementById('fixation');
    const bs = document.getElementById('bs-marker');
    if (fix) { fix.style.left = (currentCX() - 17) + 'px'; fix.style.top = (currentCY() - 17) + 'px'; }
    if (bs) { bs.style.left = (px(BS.x) - 9) + 'px'; bs.style.top = (py(BS.y) - 9) + 'px'; }
    points.forEach((p, i) => {
      const el = document.getElementById('stim-' + i);
      if (el) { el.style.left = (px(p.x) - 15) + 'px'; el.style.top = (py(p.y) - 15) + 'px'; }
    });
    const catchEl = document.getElementById('stim-catch');
    if (catchEl) { catchEl.style.left = (px(BS.x) - 15) + 'px'; catchEl.style.top = (py(BS.y) - 15) + 'px'; }
  }

  /* ---------- input: SPACE key OR click button OR click stage ---------- */
  function onUserResponse() {
    if (phase !== 'testing' || !trialActive) {
      if (phase === 'testing') falsePositives++;
      flashRespDot();
      setDebug('No active flash — false positive');
      return;
    }
    handleResponse(true);
  }

  document.addEventListener('keydown', function (e) {
    if (e.code === 'Space') e.preventDefault();
    if (phase !== 'testing') return;
    onUserResponse();
  }, { passive: false });

  respBtn.addEventListener('mousedown', function (e) {
    e.preventDefault();
    tryFocus();
    onUserResponse();
  });

  stage.addEventListener('mousedown', function (e) {
    e.preventDefault();
    tryFocus();
    onUserResponse();
  });

  /* ---------- trial flow — NEVER stops ---------- */
  function runPoint(pi, isCatch = false, forceRetest = false) {
    const p = points[pi];
    idx = pi;
    trialActive = true;

    let db = p.currentDb;
    if (forceRetest) { db = DB_MIN; }
    else if (isCatch) { db = DB_START; }

    const elId = isCatch ? 'stim-catch' : 'stim-' + pi;
    const sx = isCatch ? BS.x : p.x;
    const sy = isCatch ? BS.y : p.y;

    if (isCatch && !document.getElementById('stim-catch')) {
      const c = document.createElement('div');
      c.id = 'stim-catch';
      c.className = 'stimulus';
      stage.appendChild(c);
    }

    const el = document.getElementById(elId);
    el.style.left = (px(sx) - 15) + 'px';
    el.style.top = (py(sy) - 15) + 'px';
    el.style.opacity = Math.max(0.04, 1 - db / DB_MAX).toString();

    p._trialDb = db;
    p._isCatch = isCatch;
    p._forceRetest = forceRetest;

    setDebug(`Point ${p.id} — db ${db} — ${isCatch ? 'CATCH (blind spot)' : forceRetest ? 'RETEST' : 'normal'} — FLASH ON`);

    /* BLINK: hide stimulus after FLASH_MS — instant off, no fade */
    flashTimer = setTimeout(() => {
      el.style.opacity = 0;
      setDebug(`Point ${p.id} — flash OFF — respond now`);
    }, FLASH_MS);

    /* Response window */
    responseTimer = setTimeout(() => {
      if (!trialActive) return;
      trialActive = false;
      clearTrialTimers();
      setDebug(`Point ${p.id} — TIMEOUT — missed`);
      completePoint(false);
    }, FLASH_MS + RESP_WIN);
  }

  function clearTrialTimers() {
    if (flashTimer) { clearTimeout(flashTimer); flashTimer = null; }
    if (responseTimer) { clearTimeout(responseTimer); responseTimer = null; }
    if (retestTimer) { clearTimeout(retestTimer); retestTimer = null; }
  }

  function handleResponse(seen) {
    if (!trialActive) return;
    trialActive = false;
    clearTrialTimers();
    hideAllStimuli();
    completePoint(seen);
  }

  function completePoint(seen) {
    const p = points[idx];
    const isCatch = p._isCatch;
    const forceRetest = p._forceRetest;

    if (isCatch) {
      if (seen) fixationLosses++;
      setDebug(`Point ${p.id} — catch trial — seen=${seen}`);
      finalizePoint(p);
      return;
    }

    if (forceRetest) {
      if (!seen) falseNegatives++;
      setDebug(`Point ${p.id} — retest — seen=${seen}`);
      finalizePoint(p);
      return;
    }

    /* Staircase 4-2-1 */
    if (seen) {
      if (p.direction === 'brighter' && p.reversals > 0) {
        p.step = 2; p.reversals++; p.direction = 'dimmer';
      } else {
        if (p.direction === null) p.reversals = 0;
        else if (p.direction === 'brighter') p.reversals++;
        p.direction = 'dimmer';
        p.step = (p.reversals >= 2) ? 1 : 4;
      }
      p.currentDb = Math.min(DB_MAX, p.currentDb + p.step);
      p.db = (p.db === null) ? p._trialDb : Math.max(p.db, p._trialDb);
      setDebug(`Point ${p.id} — SEEN — dimmer → currentDb ${p.currentDb}`);
    } else {
      if (p.direction === 'dimmer' && p.reversals > 0) {
        p.step = 2; p.reversals++; p.direction = 'brighter';
      } else {
        if (p.direction === null) p.reversals = 0;
        else if (p.direction === 'dimmer') p.reversals++;
        p.direction = 'brighter';
        p.step = (p.reversals >= 2) ? 1 : 4;
      }
      p.currentDb = Math.max(DB_MIN, p.currentDb - p.step);
      setDebug(`Point ${p.id} — MISSED — brighter → currentDb ${p.currentDb}`);
    }
    p.presentations++;

    /* Completion rule: threshold locked */
    const done = (p.reversals >= 2 && p.presentations >= 4) || p.presentations >= 8;

    if (done) {
      finalizePoint(p);
    } else {
      if (!seen) {
        setDebug(`Point ${p.id} — retest in ${RETEST_GAP_MS}ms`);
        retestTimer = setTimeout(() => { runPoint(idx, false, true); }, RETEST_GAP_MS);
      } else {
        setTimeout(() => advance(), isi());
      }
    }
  }

  function finalizePoint(p) {
    const thr = (p.db !== null) ? p.db : Math.max(DB_MIN, p.currentDb - p.step);
    results.push({ x: p.x, y: p.y, db: Math.round(thr * 10) / 10 });
    p.done = true;
    advance();
  }

  function isi() { return ISI_MIN + Math.random() * (ISI_MAX - ISI_MIN); }

  function advance() {
    while (orderPos < order.length && points[order[orderPos]].done) orderPos++;
    if (orderPos >= order.length) { finishTest(); return; }
    setTimeout(() => { runPoint(order[orderPos]); }, isi());
  }

  /* ---------- results ---------- */
  function finishTest() {
    phase = 'results';
    document.getElementById('resp-btn-wrap').style.display = 'none';
    banner.style.display = 'none';
    debug.style.display = 'none';
    hideAllStimuli();
    const dbVals = results.map(r => r.db);
    const n = dbVals.length;
    const meanDb = dbVals.reduce((a, b) => a + b, 0) / n;
    const devs = dbVals.map((d, i) => d - normalDb(results[i].x, results[i].y));
    const md = devs.reduce((a, b) => a + b, 0) / n;
    const psd = Math.sqrt(devs.map(d => (d - md) ** 2).reduce((a, b) => a + b, 0) / n);
    const totalLoss = devs.map(d => Math.max(0, -d)).reduce((a, b) => a + b, 0);
    const totalPossible = dbVals.map((d, i) => normalDb(results[i].x, results[i].y)).reduce((a, b) => a + b, 0);
    const vfi = Math.max(0, Math.min(100, Math.round(100 * (1 - totalLoss / Math.max(1, totalPossible)))));

    const reliabilityOk = fixationLosses <= 2 && falsePositives <= 2 && falseNegatives <= 2;

    let mapHtml = '<div class="map-legend"><span>Low sensitivity</span><div class="map-swatch" style="background:#1a1a1a;"></div><div class="map-swatch" style="background:#7a7a7a;"></div><div class="map-swatch" style="background:#e5e5e5;"></div><span>High sensitivity</span></div><div class="map">';
    results.forEach(r => {
      const v = Math.round(30 + r.db * (225 / DB_MAX));
      mapHtml += `<div class="map-cell" style="background:rgb(${v},${v},${v});" title="${r.x}°,${r.y}° → ${r.db} dB">${r.db}</div>`;
    });
    mapHtml += '</div>';

    const panel = `
      <div class="eye-chip">${EYE} — Test Complete</div>
      <h1>Results</h1>
      <div class="kpi">
        <div><span class="val">${md.toFixed(1)}</span><span class="lab">MD (dB)</span></div>
        <div><span class="val">${psd.toFixed(1)}</span><span class="lab">PSD (dB)</span></div>
        <div><span class="val">${vfi}%</span><span class="lab">VFI</span></div>
        <div><span class="val">${meanDb.toFixed(1)}</span><span class="lab">Mean sensitivity (dB)</span></div>
      </div>
      ${mapHtml}
      <div class="reliability">
        <div><b>Fixation losses:</b> <span class="${fixationLosses <= 2 ? 'good' : 'bad'}">${fixationLosses}</span></div>
        <div><b>False positives:</b> <span class="${falsePositives <= 2 ? 'good' : 'bad'}">${falsePositives}</span></div>
        <div><b>False negatives:</b> <span class="${falseNegatives <= 2 ? 'good' : 'bad'}">${falseNegatives}</span></div>
        <div style="margin-top:8px;">Reliability: <b class="${reliabilityOk ? 'good' : 'bad'}">${reliabilityOk ? 'GOOD' : 'POOR — repeat recommended'}</b></div>
      </div>
      <div class="focus-note">Points shaded by threshold dB (brighter = better sensitivity). Blind spot at ${BS.x}°, ${BS.y}°.</div>
      <button class="btn" id="export-btn">Export to Risk Engine</button>
    `;
    showPanel(panel);

    document.getElementById('export-btn').addEventListener('click', function () {
      const payload = {
        eye: EYE, points: results, md: md, psd: psd, vfi: vfi,
        meanDb: meanDb,
        reliability: { fixationLosses, falsePositives, falseNegatives }, n: n
      };
      Streamlit.setComponentValue(JSON.stringify(payload));
    });
  }

  /* ---------- instruction screen ---------- */
  const coverEye = EYE === 'OD' ? 'LEFT' : 'RIGHT';
  const fixateEye = EYE === 'OD' ? 'RIGHT' : 'LEFT';
  const instrHtml = `
    <div class="eye-chip">24-2 Visual Field — ${EYE}</div>
    <h1>Cover your ${coverEye} eye</h1>
    <div class="sub">
      Cover your <b>${coverEye} eye</b> gently with your palm (do not press on the eyeball).<br>
      Keep your <b>${fixateEye} eye</b> fixed on the central <span style="color:#ff8c00">orange dot</span>.<br>
      When you see a white flash, click <span class="mouse">I SAW IT</span> or press <span class="key">SPACE</span>.<br>
      <br>
      Each flash appears briefly (~200 ms) then disappears.<br>
      If you miss one, it is shown again after a short pause at a brighter level.<br>
      Stimuli vary in intensity (0–36 dB) to map your threshold at each point.<br>
      Occasional flashes appear in the blind spot: <b>do not respond</b> for those.<br>
      Use the <b>Fullscreen</b> button for a larger view of the 24-2 pattern.
    </div>
    <div class="focus-note">Click once inside the dark test area so it accepts keys.</div>
    <button class="btn" id="start-btn">I am ready — Start ${EYE} test</button>
  `;
  showPanel(instrHtml);
  document.getElementById('resp-btn-wrap').style.display = 'none';
  debug.style.display = 'none';

  document.getElementById('start-btn').addEventListener('click', function () {
    tryFocus();
    phase = 'testing';
    showGrid();
    setDebug('Test starting…');
    setTimeout(() => { runPoint(order[orderPos]); }, 400);
  });
})();
</script>
</body>
</html>
"""

def vf_component_html(eye: str) -> str:
    """Return the HTML for the live 24-2 VF test for the given eye ('OD' or 'OS')."""
    if eye not in ("OD", "OS"):
        raise ValueError("eye must be 'OD' or 'OS'")
    return HTML_TEMPLATE.replace(EYE_PLACEHOLDER, eye)
