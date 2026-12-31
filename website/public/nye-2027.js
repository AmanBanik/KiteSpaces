(() => {
  const now = new Date();
  const START = new Date(2026, 11, 31, 0, 0, 0, 0);      // Dec 31, 2026
  const END   = new Date(2027,  0,  7, 23, 59, 59, 999); // Jan 7, 2027
  const forcePreview = new URLSearchParams(window.location.search).has('preview-nye');
  if (!forcePreview && (now < START || now > END)) return;

  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const STORAGE_KEY = 'kitespaces_nye_2027_v2_seen';

  // Exact KiteSpaces Download button coral-crimson tokens (light / dark)
  const isSiteDark = () => {
    const theme = document.documentElement.dataset.theme;
    if (theme === 'dark') return true;
    if (theme === 'light') return false;
    return window.matchMedia('(prefers-color-scheme: dark)').matches;
  };
  const PALETTE = ['#c8234a', '#e6b84c', '#0d9488', '#e84a6f', '#1d63d8'];
  const GLYPHS = ['∫', 'Σ', 'π', 'α', '∞', '∂'];

  // Inject minimal scoped styles
  const style = document.createElement('style');
  style.textContent = `
    #ks-nye-root {
      position: fixed; inset: 0; z-index: 9999;
      background: rgba(250, 246, 240, 0.72);
      backdrop-filter: blur(8px) saturate(1.1);
      -webkit-backdrop-filter: blur(8px) saturate(1.1);
      opacity: 1; transform: scale(1);
      transition: opacity 520ms cubic-bezier(0.22,1,0.36,1), transform 520ms cubic-bezier(0.22,1,0.36,1);
      cursor: pointer; user-select: none; overflow: hidden;
    }
    #ks-nye-root.ks-nye-fade { opacity: 0; transform: scale(1.03); pointer-events: none; }
    #ks-nye-canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
    #ks-nye-hint {
      position: absolute; left: 50%; bottom: 22px; transform: translateX(-50%);
      font: 500 11px/1 var(--font-sans, system-ui, -apple-system, sans-serif); letter-spacing: 0.06em;
      color: rgba(31, 27, 30, 0.52); text-transform: uppercase; pointer-events: none;
    }
    #ks-nye-pill {
      position: fixed; left: 16px; bottom: 16px; z-index: 40;
      padding: 6px 12px; border-radius: 999px;
      border: 1px solid rgba(200, 35, 74, 0.28);
      background: rgba(255, 253, 249, 0.88); color: #1f1b1e;
      font: 600 12px/1 var(--font-sans, system-ui, -apple-system, sans-serif);
      backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px); cursor: pointer;
      box-shadow: 0 4px 14px rgba(31, 27, 30, 0.08);
      opacity: 0.85; transition: opacity 180ms ease, transform 180ms ease, border-color 180ms ease;
    }
    #ks-nye-pill:hover { opacity: 1; transform: translateY(-1px); border-color: rgba(200, 35, 74, 0.65); }
    html[data-theme='dark'] #ks-nye-root { background: rgba(20, 19, 22, 0.78); }
    html[data-theme='dark'] #ks-nye-hint { color: rgba(243, 237, 228, 0.48); }
    html[data-theme='dark'] #ks-nye-pill {
      background: rgba(29, 27, 33, 0.86); color: #f3ede4;
      border-color: rgba(232, 74, 111, 0.34);
    }
    html[data-theme='dark'] #ks-nye-pill:hover { border-color: rgba(232, 74, 111, 0.7); }
  `;
  document.head.appendChild(style);

  // Easing utilities
  const clamp01 = (v) => Math.max(0, Math.min(1, v));
  const prog = (t, a, b) => clamp01((t - a) / (b - a));
  const easeOutCubic = (x) => 1 - Math.pow(1 - x, 3);
  const easeInOutQuart = (x) => x < 0.5 ? 8 * x * x * x * x : 1 - Math.pow(-2 * x + 2, 4) / 2;
  const easeOutBack = (x) => { const c1 = 1.70158, c3 = c1 + 1; return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2); };
  const lerp = (a, b, t) => a + (b - a) * t;

  // Normalized digit stroke definitions (in 0..64 x 0..84 local box)
  // Each digit is an array of cubic bezier segments: [x0,y0, x1,y1, x2,y2, x3,y3]
  const DIGITS = {
    '2': [
      [8, 22, 10, 2, 54, 2, 54, 22],
      [54, 22, 54, 42, 22, 58, 6, 78],
      [6, 78, 24, 78, 42, 78, 58, 78],
    ],
    '0': [
      [32, 6, 8, 6, 6, 78, 32, 78],
      [32, 78, 58, 78, 56, 6, 32, 6],
    ],
    '6': [
      [50, 10, 22, 4, 8, 36, 10, 58],
      [10, 58, 12, 82, 54, 82, 54, 58],
      [54, 58, 54, 38, 18, 38, 11, 56],
    ],
    '7': [
      [8, 10, 24, 10, 42, 10, 58, 10],
      [58, 10, 44, 32, 30, 56, 22, 80],
    ],
  };

  function evalCubic(seg, t) {
    const u = 1 - t;
    const x = u*u*u*seg[0] + 3*u*u*t*seg[2] + 3*u*t*t*seg[4] + t*t*t*seg[6];
    const y = u*u*u*seg[1] + 3*u*u*t*seg[3] + 3*u*t*t*seg[5] + t*t*t*seg[7];
    return [x, y];
  }

  function drawPartialDigit(ctx, key, ox, oy, sx, sy, p, color, lineWidth) {
    if (p <= 0) return null;
    const segs = DIGITS[key];
    const total = segs.length;
    const scaled = p * total;
    let tip = null;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();

    for (let i = 0; i < total; i++) {
      const localP = clamp01(scaled - i);
      if (localP <= 0) break;
      const seg = segs[i];
      const steps = 18;
      const maxStep = Math.max(1, Math.round(steps * localP));
      for (let s = 0; s <= maxStep; s++) {
        const pt = evalCubic(seg, (s / steps) * (localP < 1 ? (localP / (maxStep / steps)) : 1));
        const px = ox + pt[0] * sx;
        const py = oy + pt[1] * sy;
        if (s === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
        tip = [px, py];
      }
    }
    ctx.stroke();
    ctx.restore();
    return tip;
  }

  function drawSelectionBox(ctx, x, y, w, h, opts = {}) {
    const { color = '#c8234a', alpha = 1, handles = true, rotateStem = false, label = '', dashed = false } = opts;
    if (alpha <= 0.01 || (w < 1 && h < 1)) return;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    if (dashed) ctx.setLineDash([5, 4]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);

    if (rotateStem) {
      ctx.beginPath();
      ctx.moveTo(x + w / 2, y);
      ctx.lineTo(x + w / 2, y - 18);
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(x + w / 2, y - 18, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    if (handles) {
      const hs = 6.5;
      const pts = [
        [x, y], [x + w / 2, y], [x + w, y],
        [x, y + h / 2], [x + w, y + h / 2],
        [x, y + h], [x + w / 2, y + h], [x + w, y + h],
      ];
      ctx.fillStyle = '#ffffff';
      for (const [hx, hy] of pts) {
        ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
        ctx.strokeRect(hx - hs / 2, hy - hs / 2, hs, hs);
      }
    }

    if (label) {
      ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      const tw = ctx.measureText(label).width + 12;
      const bx = x + w / 2 - tw / 2;
      const by = y + h + 9;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.roundRect(bx, by, tw, 18, 5);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, x + w / 2, by + 9.5);
    }
    ctx.restore();
  }

  function drawVectorCursor(ctx, x, y, alpha = 1, active = false, accent = '#c8234a') {
    if (alpha <= 0.01) return;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(x, y);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(0, 17);
    ctx.lineTo(4.6, 13);
    ctx.lineTo(8.2, 20);
    ctx.lineTo(11, 18.6);
    ctx.lineTo(7.4, 11.8);
    ctx.lineTo(13, 11.4);
    ctx.closePath();
    ctx.fillStyle = active ? accent : '#1f1b1e';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.6;
    ctx.lineJoin = 'round';
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  function drawKite(ctx, cx, cy, size, rot, alpha, accent, accentSoft, accentMid) {
    if (alpha <= 0.01 || size <= 1) return;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(cx, cy);
    ctx.rotate(rot);
    // Origami diamond kite
    ctx.beginPath();
    ctx.moveTo(0, -size * 0.62);
    ctx.lineTo(size * 0.48, -size * 0.06);
    ctx.lineTo(0, size * 0.66);
    ctx.lineTo(-size * 0.48, -size * 0.06);
    ctx.closePath();
    ctx.fillStyle = accentSoft;
    ctx.fill();
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.stroke();
    // Inner structural spars
    ctx.beginPath();
    ctx.moveTo(0, -size * 0.62);
    ctx.lineTo(0, size * 0.66);
    ctx.moveTo(-size * 0.48, -size * 0.06);
    ctx.lineTo(size * 0.48, -size * 0.06);
    ctx.strokeStyle = accentMid;
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();
  }

  let activeCleanup = null;

  function playIntro() {
    if (prefersReduced) return;
    if (activeCleanup) activeCleanup();

    const isDark = isSiteDark();
    const ACCENT = isDark ? '#e84a6f' : '#c8234a';
    const ACCENT_SOFT = isDark ? 'rgba(232, 74, 111, 0.18)' : 'rgba(200, 35, 74, 0.13)';
    const ACCENT_MID = isDark ? 'rgba(232, 74, 111, 0.58)' : 'rgba(200, 35, 74, 0.55)';
    const ACCENT_BORDER = isDark ? 'rgba(232, 74, 111, 0.42)' : 'rgba(200, 35, 74, 0.34)';
    const INK = isDark ? '#f3ede4' : '#1f1b1e';
    const SIX_BLUE = isDark ? '#63a0ff' : '#1d63d8';
    const GRID_DOT = isDark ? 'rgba(243,237,228,0.10)' : 'rgba(31,27,30,0.10)';

    const root = document.createElement('div');
    root.id = 'ks-nye-root';
    root.setAttribute('aria-label', 'Happy New Year 2027 — click or press Escape to skip');
    root.innerHTML = `<canvas id="ks-nye-canvas"></canvas><div id="ks-nye-hint">Click anywhere or press Esc</div>`;
    document.body.appendChild(root);

    const canvas = root.querySelector('#ks-nye-canvas');
    const ctx = canvas.getContext('2d');
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    let W = window.innerWidth, H = window.innerHeight;
    const resize = () => {
      W = window.innerWidth; H = window.innerHeight;
      canvas.width = Math.floor(W * dpr);
      canvas.height = Math.floor(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    // Fireworks particles, expanding shockwave rings & origin blooms
    const particles = [];
    const rings = [];
    const blooms = [];
    const firedBursts = new Set();

    function spawnBurst(cx, cy, scale = 1) {
      const burstColor = PALETTE[Math.floor(Math.random() * PALETTE.length)];
      blooms.push({ x: cx, y: cy, r: 10 * scale, maxR: 88 * scale, life: 1, color: burstColor });
      rings.push({ x: cx, y: cy, r: 4, maxR: 82 * scale, life: 1, lw: 1.8, color: burstColor });
      rings.push({ x: cx, y: cy, r: 2, maxR: 118 * scale, life: 0.85, lw: 1.0, color: burstColor });
      const rayCount = 28;
      for (let i = 0; i < rayCount; i++) {
        const angle = (Math.PI * 2 * i) / rayCount + (Math.random() - 0.5) * 0.14;
        const speed = (2.6 + Math.random() * 4.5) * scale;
        particles.push({
          kind: 'ray', x: cx, y: cy,
          vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed,
          life: 1, decay: 0.012 + Math.random() * 0.008,
          color: PALETTE[i % PALETTE.length], w: 2.3 + Math.random() * 1.2,
        });
      }
      const shapeKinds = ['diamond', 'tri', 'ring'];
      for (let s = 0; s < 12; s++) {
        const angle = Math.random() * Math.PI * 2;
        const speed = (1.5 + Math.random() * 3.1) * scale;
        particles.push({
          kind: shapeKinds[s % shapeKinds.length], x: cx, y: cy,
          vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed - 0.55,
          rot: Math.random() * Math.PI, vrot: (Math.random() - 0.5) * 0.12,
          size: (4 + Math.random() * 5.2) * scale,
          life: 1, decay: 0.010 + Math.random() * 0.006,
          color: PALETTE[(s + 1) % PALETTE.length],
        });
      }
      for (let g = 0; g < 7; g++) {
        const angle = Math.random() * Math.PI * 2;
        const speed = (1.1 + Math.random() * 2.2) * scale;
        particles.push({
          kind: 'glyph', x: cx, y: cy,
          vx: Math.cos(angle) * speed, vy: Math.sin(angle) * speed - 0.65,
          glyph: GLYPHS[Math.floor(Math.random() * GLYPHS.length)],
          life: 1, decay: 0.009 + Math.random() * 0.005,
          color: PALETTE[(g + 2) % PALETTE.length],
        });
      }
    }

    const burstSchedule = [
      [2180, 0.20, 0.28, 1.18],
      [2300, 0.80, 0.26, 1.18],
      [2460, 0.16, 0.68, 1.05],
      [2580, 0.84, 0.70, 1.08],
      [2720, 0.34, 0.18, 0.96],
      [2850, 0.68, 0.20, 1.00],
    ];

    let lastTs = performance.now();
    let t = 0;
    let rafId = 0;
    let dismissed = false;
    let fadeTimer = null;

    function tick(nowTs) {
      const rawDt = Math.min(40, Math.max(0, nowTs - lastTs));
      lastTs = nowTs;
      // Smoothly ease playback speed from 1.0x -> 0.98x -> 0.85x as fireworks bloom
      const slowP = easeOutCubic(prog(t, 2120, 3250));
      const timeScale = lerp(1.0, 0.85, slowP);
      const dt = rawDt * timeScale;
      const step = dt / 16.6667;
      t += dt;
      ctx.clearRect(0, 0, W, H);

      // Responsive stage metrics
      const unit = Math.min(1.18, Math.max(0.62, Math.min(W / 680, H / 460)));
      const cx = W / 2;
      const cy = H / 2 - 12 * unit;

      // 1. Subtle blueprint dot grid (fades in 0..350ms)
      const gridAlpha = easeOutCubic(prog(t, 0, 350));
      if (gridAlpha > 0.01) {
        const step = 28;
        ctx.save();
        ctx.fillStyle = GRID_DOT;
        ctx.globalAlpha = gridAlpha;
        for (let gx = (W % step) / 2; gx < W; gx += step) {
          for (let gy = (H % step) / 2; gy < H; gy += step) {
            ctx.fillRect(gx, gy, 1.5, 1.5);
          }
        }
        ctx.restore();
      }

      // Stage bounding box for "2 0 2 6/7"
      const digitW = 64 * unit;
      const digitH = 84 * unit;
      const gap = 22 * unit;
      const totalW = digitW * 4 + gap * 3;
      const startX = cx - totalW / 2;
      const startY = cy - digitH / 2;
      const padX = 28 * unit;
      const padY = 22 * unit;
      const frameFullW = totalW + padX * 2;
      const frameFullH = digitH + padY * 2;

      // 2. Live-Resizing Marquee Frame (120..680ms)
      const marqueeP = easeInOutQuart(prog(t, 120, 680));
      const marqueeFade = 1 - easeOutCubic(prog(t, 2150, 2500));
      const curW = Math.max(2, frameFullW * marqueeP);
      const curH = Math.max(2, frameFullH * marqueeP);
      const fx = startX - padX;
      const fy = startY - padY;

      if (marqueeP > 0 && marqueeFade > 0.01) {
        const showLabel = t < 820 ? `${Math.round(curW)} × ${Math.round(curH)} px` : '';
        drawSelectionBox(ctx, fx, fy, curW, curH, {
          color: isDark ? 'rgba(163, 153, 160, 0.52)' : 'rgba(107, 98, 104, 0.55)',
          alpha: marqueeFade * 0.85,
          handles: t < 1500,
          dashed: t < 720,
          label: showLabel,
        });
      }

      // 3. Origami Kite primitive live-scaling & rotating above-left of frame (220..950ms)
      const kiteP = easeOutBack(prog(t, 220, 880));
      const kiteSize = 46 * unit * Math.max(0, kiteP);
      const kiteRot = lerp(-0.48, 0.12, easeOutCubic(prog(t, 260, 960)));
      const kiteX = fx + 12 * unit;
      const kiteY = fy - 24 * unit;
      if (kiteP > 0.02) {
        drawKite(ctx, kiteX, kiteY, kiteSize, kiteRot, 0.95, ACCENT, ACCENT_SOFT, ACCENT_MID);
        const kiteBoxFade = 1 - easeOutCubic(prog(t, 920, 1250));
        if (kiteBoxFade > 0.02) {
          const kb = kiteSize * 1.18;
          drawSelectionBox(ctx, kiteX - kb / 2, kiteY - kb / 2, kb, kb, {
            color: ACCENT,
            alpha: kiteBoxFade * 0.85,
            handles: true,
            rotateStem: true,
            label: `${Math.round((kiteRot * 180) / Math.PI)}°`,
          });
        }
      }

      // 4. Live Vector Ink Drawing: "2 0 2" (620..1400ms) + "6" (1220..1520ms)
      const strokeW = 6.2 * unit;
      const d0 = easeOutCubic(prog(t, 620, 960));
      const d1 = easeOutCubic(prog(t, 820, 1140));
      const d2 = easeOutCubic(prog(t, 1020, 1340));
      const d3 = easeOutCubic(prog(t, 1220, 1520));

      let nibTip = null;
      const t0 = drawPartialDigit(ctx, '2', startX, startY, unit, unit, d0, INK, strokeW);
      if (t >= 620 && t < 960 && t0) nibTip = t0;
      const t1 = drawPartialDigit(ctx, '0', startX + (digitW + gap), startY, unit, unit, d1, INK, strokeW);
      if (t >= 820 && t < 1140 && t1) nibTip = t1;
      const t2 = drawPartialDigit(ctx, '2', startX + (digitW + gap) * 2, startY, unit, unit, d2, INK, strokeW);
      if (t >= 1020 && t < 1340 && t2) nibTip = t2;

      // 5. Slot 4: Live Vector Resize & Transform ("6" -> squash -> "7" springs in with snap guides!)
      const s4x = startX + (digitW + gap) * 3;
      const s4y = startY;
      const shrinkP = easeInOutQuart(prog(t, 1580, 1920)); // 6 shrinks 1 -> 0
      const growP = prog(t, 1940, 2320);                    // 7 springs 0 -> 1

      if (t < 1940) {
        const sc6 = Math.max(0.01, 1 - shrinkP);
        ctx.save();
        ctx.globalAlpha = 1 - shrinkP * 0.9;
        ctx.translate(s4x + digitW / 2, s4y + digitH / 2);
        ctx.scale(sc6, sc6);
        ctx.rotate(-shrinkP * 0.25);
        const t3 = drawPartialDigit(ctx, '6', -digitW / 2, -digitH / 2, unit, unit, d3, SIX_BLUE, strokeW);
        ctx.restore();
        if (t >= 1220 && t < 1520 && t3) nibTip = [s4x + t3[0] + digitW / 2, s4y + t3[1] + digitH / 2];

        // Live selection box around '6' shrinking with corner handles
        if (t >= 1500) {
          const bw = (digitW + 14 * unit) * sc6;
          const bh = (digitH + 14 * unit) * sc6;
          drawSelectionBox(ctx, s4x + digitW / 2 - bw / 2, s4y + digitH / 2 - bh / 2, bw, bh, {
            color: SIX_BLUE,
            alpha: 1 - shrinkP * 0.7,
            handles: true,
            label: `${Math.round(bw)} × ${Math.round(bh)}`,
          });
        }
      } else {
        // Bold coral-crimson '7' live-resizing into place with overshoot bounce
        const sc7 = Math.max(0.01, easeOutBack(growP));
        const bw = (digitW + 16 * unit) * sc7;
        const bh = (digitH + 16 * unit) * sc7;
        const bx = s4x + digitW / 2 - bw / 2;
        const by = s4y + digitH / 2 - bh / 2;

        ctx.save();
        ctx.translate(s4x + digitW / 2, s4y + digitH / 2);
        ctx.scale(sc7, sc7);
        drawPartialDigit(ctx, '7', -digitW / 2, -digitH / 2, unit, unit, 1, ACCENT, strokeW * 1.12);
        ctx.restore();

        // Selection box around '7' dissolves once snapped
        const box7Alpha = 1 - easeOutCubic(prog(t, 2320, 2660));
        if (box7Alpha > 0.02) {
          drawSelectionBox(ctx, bx, by, bw, bh, {
            color: ACCENT,
            alpha: box7Alpha,
            handles: true,
            label: growP < 0.96 ? `${Math.round(bw)} × ${Math.round(bh)}` : 'snapped ✓',
          });
        }

        // Smart alignment snap guides flashing across the artboard!
        const snapAlpha = Math.sin(prog(t, 2120, 2560) * Math.PI);
        if (snapAlpha > 0.02) {
          ctx.save();
          ctx.strokeStyle = ACCENT;
          ctx.globalAlpha = snapAlpha * 0.55;
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 4]);
          // Baseline + top cap guides
          ctx.beginPath();
          ctx.moveTo(fx - 40, startY + digitH);
          ctx.lineTo(fx + frameFullW + 40, startY + digitH);
          ctx.moveTo(fx - 40, startY);
          ctx.lineTo(fx + frameFullW + 40, startY);
          ctx.stroke();
          ctx.restore();
        }
      }

      // Glowing stylus nib while sketching digits
      if (nibTip) {
        ctx.save();
        ctx.fillStyle = ACCENT;
        ctx.shadowColor = ACCENT;
        ctx.shadowBlur = 12;
        ctx.beginPath();
        ctx.arc(nibTip[0], nibTip[1], 4.2 * unit, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      // 6. Live-Stretching Subtitle Pill underneath ("KITESPACES v1.0.1 · HAPPY 2027")
      const pillP = easeOutCubic(prog(t, 2150, 2550));
      if (pillP > 0.02) {
        const pillFullW = 286 * unit;
        const pillH = 30 * unit;
        const pw = pillFullW * pillP;
        const px = cx - pw / 2;
        const py = startY + digitH + 34 * unit;
        ctx.save();
        ctx.fillStyle = isDark ? 'rgba(29, 27, 33, 0.90)' : 'rgba(255, 253, 249, 0.92)';
        ctx.strokeStyle = ACCENT_BORDER;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.roundRect(px, py, pw, pillH, 999);
        ctx.fill();
        ctx.stroke();

        // Side stretch handles that fade once expanded
        const handleAlpha = 1 - easeOutCubic(prog(t, 2550, 2850));
        if (handleAlpha > 0.02) {
          ctx.globalAlpha = handleAlpha;
          ctx.fillStyle = '#ffffff';
          ctx.strokeStyle = ACCENT;
          ctx.fillRect(px - 3, py + pillH / 2 - 3, 6, 6);
          ctx.strokeRect(px - 3, py + pillH / 2 - 3, 6, 6);
          ctx.fillRect(px + pw - 3, py + pillH / 2 - 3, 6, 6);
          ctx.strokeRect(px + pw - 3, py + pillH / 2 - 3, 6, 6);
        }

        // Crisp text clipped inside stretched pill
        ctx.globalAlpha = easeOutCubic(prog(t, 2320, 2600));
        ctx.fillStyle = INK;
        ctx.font = `600 ${11.5 * unit}px system-ui, -apple-system, sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('KITESPACES v1.0.1  ·  HAPPY 2027', cx, py + pillH / 2 + 0.5);
        ctx.restore();
      }

      // 7. Animated Vector Cursor Choreography (tracks live resize handles!)
      let curX = fx + curW, curY = fy + curH, curAlpha = 0, curActive = false;
      if (t >= 100 && t < 720) {
        curAlpha = easeOutCubic(prog(t, 100, 220));
        curX = fx + curW; curY = fy + curH; curActive = true;
      } else if (t >= 720 && t < 1580) {
        const moveP = easeInOutQuart(prog(t, 1340, 1580));
        curAlpha = easeOutCubic(prog(t, 1340, 1460));
        curX = lerp(fx + frameFullW, s4x + digitW + 7 * unit, moveP);
        curY = lerp(fy + frameFullH, s4y + digitH + 7 * unit, moveP);
      } else if (t >= 1580 && t < 1940) {
        const sc6 = Math.max(0.01, 1 - shrinkP);
        curAlpha = 1; curActive = true;
        curX = s4x + digitW / 2 + ((digitW + 14 * unit) * sc6) / 2;
        curY = s4y + digitH / 2 + ((digitH + 14 * unit) * sc6) / 2;
      } else if (t >= 1940 && t < 2520) {
        const sc7 = Math.max(0.01, easeOutBack(growP));
        curAlpha = 1 - easeOutCubic(prog(t, 2320, 2520));
        curActive = growP < 1;
        curX = s4x + digitW / 2 + ((digitW + 16 * unit) * sc7) / 2;
        curY = s4y + digitH / 2 + ((digitH + 16 * unit) * sc7) / 2;
      }
      drawVectorCursor(ctx, curX, curY, curAlpha, curActive, ACCENT);

      // 8. Trigger Multi-Layer Vector Fireworks
      for (let i = 0; i < burstSchedule.length; i++) {
        const [bt, rx, ry, sc] = burstSchedule[i];
        if (t >= bt && !firedBursts.has(i)) {
          firedBursts.add(i);
          spawnBurst(W * rx, H * ry, sc * unit);
        }
      }

      // Draw soft radial origin blooms
      for (let i = blooms.length - 1; i >= 0; i--) {
        const b = blooms[i];
        b.r += (b.maxR - b.r) * (1 - Math.pow(0.84, step));
        b.life -= 0.036 * step;
        if (b.life <= 0) { blooms.splice(i, 1); continue; }
        const grad = ctx.createRadialGradient(b.x, b.y, 0, b.x, b.y, b.r);
        grad.addColorStop(0, b.color);
        grad.addColorStop(1, 'transparent');
        ctx.save();
        ctx.globalAlpha = b.life * (isDark ? 0.34 : 0.24);
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(b.x, b.y, b.r, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      // Draw expanding double shockwave rings
      for (let i = rings.length - 1; i >= 0; i--) {
        const r = rings[i];
        r.r += (r.maxR - r.r) * (1 - Math.pow(0.86, step));
        r.life -= 0.026 * step;
        if (r.life <= 0) { rings.splice(i, 1); continue; }
        ctx.save();
        ctx.globalAlpha = Math.max(0, r.life * 0.42);
        ctx.strokeStyle = r.color;
        ctx.lineWidth = r.lw;
        ctx.beginPath();
        ctx.arc(r.x, r.y, r.r, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      // Draw bloomy comet rays, rotating micro-shapes, and math embers
      const drag = Math.pow(0.968, step);
      for (let i = particles.length - 1; i >= 0; i--) {
        const p = particles[i];
        p.x += p.vx * step; p.y += p.vy * step;
        p.vx *= drag; p.vy = p.vy * drag + 0.038 * step;
        p.life -= p.decay * step;
        if (p.life <= 0) { particles.splice(i, 1); continue; }

        ctx.save();
        ctx.globalAlpha = Math.max(0, p.life);
        if (p.kind === 'ray') {
          ctx.strokeStyle = p.color;
          ctx.shadowColor = p.color;
          ctx.shadowBlur = 10;
          ctx.lineWidth = p.w * (0.45 + 0.65 * p.life);
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(p.x, p.y);
          ctx.lineTo(p.x - p.vx * 4.4, p.y - p.vy * 4.4);
          ctx.stroke();
        } else if (p.kind === 'glyph') {
          ctx.fillStyle = p.color;
          ctx.shadowColor = p.color;
          ctx.shadowBlur = 9;
          ctx.font = `700 ${Math.round(15.5 * unit)}px system-ui, sans-serif`;
          ctx.fillText(p.glyph, p.x, p.y);
        } else {
          p.rot += p.vrot * step;
          const sz = p.size * (0.5 + 0.5 * Math.sin(p.life * Math.PI));
          ctx.translate(p.x, p.y);
          ctx.rotate(p.rot);
          ctx.strokeStyle = p.color;
          ctx.shadowColor = p.color;
          ctx.shadowBlur = 7;
          ctx.lineWidth = 1.6;
          if (p.kind === 'ring') {
            ctx.beginPath(); ctx.arc(0, 0, sz, 0, Math.PI * 2); ctx.stroke();
          } else if (p.kind === 'diamond') {
            ctx.beginPath();
            ctx.moveTo(0, -sz * 1.2); ctx.lineTo(sz * 0.85, 0);
            ctx.lineTo(0, sz * 1.2); ctx.lineTo(-sz * 0.85, 0);
            ctx.closePath(); ctx.stroke();
          } else {
            ctx.beginPath();
            ctx.moveTo(0, -sz); ctx.lineTo(sz, sz); ctx.lineTo(-sz, sz);
            ctx.closePath(); ctx.stroke();
          }
        }
        ctx.restore();
      }

      if (t >= 4050 && !dismissed) dismiss();
      rafId = requestAnimationFrame(tick);
    }

    const dismiss = () => {
      if (dismissed) return;
      dismissed = true;
      root.classList.add('ks-nye-fade');
      fadeTimer = setTimeout(cleanup, 540);
    };
    const onKey = (e) => { if (e.key === 'Escape') dismiss(); };
    const cleanup = () => {
      clearTimeout(fadeTimer);
      cancelAnimationFrame(rafId);
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('resize', resize);
      root.remove();
      activeCleanup = null;
    };
    activeCleanup = cleanup;

    root.addEventListener('click', dismiss, { once: true });
    window.addEventListener('keydown', onKey);
    window.addEventListener('resize', resize);
    rafId = requestAnimationFrame(tick);
  }

  function mountReplayPill() {
    if (prefersReduced || document.getElementById('ks-nye-pill')) return;
    const btn = document.createElement('button');
    btn.id = 'ks-nye-pill';
    btn.type = 'button';
    btn.textContent = '✦ 2027';
    btn.title = 'Replay New Year 2027 vector sketch';
    btn.addEventListener('click', playIntro);
    document.body.appendChild(btn);
  }

  const init = () => {
    mountReplayPill();
    if (forcePreview || !sessionStorage.getItem(STORAGE_KEY)) {
      try { sessionStorage.setItem(STORAGE_KEY, '1'); } catch {}
      playIntro();
    }
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init, { once: true });
  } else {
    init();
  }
})();
