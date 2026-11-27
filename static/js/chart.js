// Minimal plotting for this app: one class, two surfaces (paper and dark video), thin marks,
// recessive axes, DPR-aware canvas.
import { FONT, sizeCanvas } from './draw.js';

export const THEMES = {
  paper: { text: '#5D6570', faint: '#8A929C', grid: '#ECEEF1', axis: '#C9CED4', ref: '#2F6FDB', you: '#D9661A', ink: '#1B1F24',
    bad: '#C2322B', warn: '#B57A06', ok: '#1E7F46', band: 'rgba(31,95,191,.06)', surface: '#FFFFFF' },
  plate: { text: '#A3AEAB', faint: '#7C8784', grid: 'rgba(236,241,239,.08)', axis: 'rgba(236,241,239,.3)', ref: '#5B8CF0', you: '#E07B30', ink: '#ECF1EF',
    bad: '#F0564A', warn: '#E0B23A', ok: '#3FB57A', band: 'rgba(236,241,239,.06)', surface: '#101417' },
};

export function niceTicks(min, max, n = 5) {
  const span = max - min || 1;
  const step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

export class Plot {
  constructor(canvas, { theme = 'paper', pad = [10, 12, 26, 40] } = {}) {
    this.canvas = canvas; this.t = THEMES[theme]; this.padCss = pad;
  }

  frame(xd, yd) {
    const { g, w, h, dpr } = sizeCanvas(this.canvas);
    this.g = g; this.dpr = dpr; this.w = w; this.h = h;
    const [pt, pr, pb, pl] = this.padCss.map((v) => v * dpr);
    this.box = { x: pl, y: pt, w: Math.max(1, w - pl - pr), h: Math.max(1, h - pt - pb) };
    this.xd = xd; this.yd = yd;
    g.clearRect(0, 0, w, h);
    return this;
  }
  x(v) { return this.box.x + (v - this.xd[0]) / (this.xd[1] - this.xd[0] || 1) * this.box.w; }
  y(v) { return this.box.y + this.box.h - (v - this.yd[0]) / (this.yd[1] - this.yd[0] || 1) * this.box.h; }
  inv(px) { return this.xd[0] + (px * this.dpr - this.box.x) / this.box.w * (this.xd[1] - this.xd[0]); }
  font(size = 11, weight = 500) { this.g.font = `${weight} ${size * this.dpr}px ${FONT}`; }

  axes({ xticks, yticks, xfmt = (v) => v, yfmt = (v) => v, xlabel, ylabel, ygrid = true } = {}) {
    const { g, box, t, dpr } = this;
    g.save();
    this.font(11);
    g.fillStyle = t.text; g.strokeStyle = t.grid; g.lineWidth = dpr;
    (yticks ?? niceTicks(...this.yd, 4)).forEach((v) => {
      const y = Math.round(this.y(v)) + 0.5;
      if (ygrid) { g.beginPath(); g.moveTo(box.x, y); g.lineTo(box.x + box.w, y); g.stroke(); }
      g.textAlign = 'right'; g.textBaseline = 'middle';
      g.fillText(yfmt(v), box.x - 6 * dpr, y);
    });
    g.strokeStyle = t.axis;
    g.beginPath(); g.moveTo(box.x, box.y + box.h + 0.5); g.lineTo(box.x + box.w, box.y + box.h + 0.5); g.stroke();
    (xticks ?? niceTicks(...this.xd, 6)).forEach((v) => {
      const x = Math.round(this.x(v)) + 0.5;
      g.beginPath(); g.moveTo(x, box.y + box.h); g.lineTo(x, box.y + box.h + 4 * dpr); g.stroke();
      g.textAlign = 'center'; g.textBaseline = 'top';
      g.fillText(xfmt(v), x, box.y + box.h + 6 * dpr);
    });
    g.fillStyle = t.faint;
    if (xlabel) { g.textAlign = 'right'; g.textBaseline = 'bottom'; g.fillText(xlabel, box.x + box.w, box.y + box.h - 4 * dpr); }
    if (ylabel) { g.textAlign = 'left'; g.textBaseline = 'top'; g.fillText(ylabel, box.x + 4 * dpr, box.y + 2 * dpr); }
    g.restore();
  }

  band(x0, x1, color, { y0, y1 } = {}) {
    const { g, box } = this;
    g.fillStyle = color;
    const top = y1 == null ? box.y : this.y(y1), bot = y0 == null ? box.y + box.h : this.y(y0);
    g.fillRect(this.x(x0), top, this.x(x1) - this.x(x0), bot - top);
  }
  hatch(x0, x1, color) {
    const { g, box, dpr } = this;
    g.save();
    g.beginPath(); g.rect(this.x(x0), box.y, this.x(x1) - this.x(x0), box.h); g.clip();
    g.strokeStyle = color; g.lineWidth = dpr;
    for (let x = this.x(x0) - box.h; x < this.x(x1); x += 6 * dpr) { g.beginPath(); g.moveTo(x, box.y + box.h); g.lineTo(x + box.h, box.y); g.stroke(); }
    g.restore();
  }

  // xs, ys: arrays; null y breaks the line
  line(xs, ys, { color, width = 2, alpha = 1, dash = null } = {}) {
    const { g, dpr } = this;
    g.save();
    g.strokeStyle = color; g.lineWidth = width * dpr; g.globalAlpha = alpha; g.lineJoin = 'round'; g.lineCap = 'round';
    if (dash) g.setLineDash(dash.map((d) => d * dpr));
    g.beginPath();
    let pen = false;
    for (let i = 0; i < xs.length; i++) {
      const v = ys[i];
      if (v == null || Number.isNaN(v)) { pen = false; continue; }
      const px = this.x(xs[i]), py = this.y(v);
      if (!pen) { g.moveTo(px, py); pen = true; } else g.lineTo(px, py);
    }
    g.stroke();
    g.restore();
  }
  dots(xs, ys, { color, r = 1.6, alpha = 1 } = {}) {
    const { g, dpr } = this;
    g.save(); g.fillStyle = color; g.globalAlpha = alpha;
    for (let i = 0; i < xs.length; i++) {
      if (ys[i] == null) continue;
      g.beginPath(); g.arc(this.x(xs[i]), this.y(ys[i]), r * dpr, 0, 7); g.fill();
    }
    g.restore();
  }
  vline(xv, color, width = 1.5, dash = null) {
    const { g, box, dpr } = this;
    g.save(); g.strokeStyle = color; g.lineWidth = width * dpr;
    if (dash) g.setLineDash(dash.map((d) => d * dpr));
    const x = Math.round(this.x(xv)) + 0.5;
    g.beginPath(); g.moveTo(x, box.y); g.lineTo(x, box.y + box.h); g.stroke(); g.restore();
  }
  hline(yv, color, width = 1, dash = null) {
    const { g, box, dpr } = this;
    g.save(); g.strokeStyle = color; g.lineWidth = width * dpr;
    if (dash) g.setLineDash(dash.map((d) => d * dpr));
    const y = Math.round(this.y(yv)) + 0.5;
    g.beginPath(); g.moveTo(box.x, y); g.lineTo(box.x + box.w, y); g.stroke(); g.restore();
  }
  text(s, xv, yv, { color, align = 'left', base = 'middle', size = 11, weight = 500, dx = 0, dy = 0 } = {}) {
    const { g, dpr } = this;
    this.font(size, weight);
    g.fillStyle = color ?? this.t.text; g.textAlign = align; g.textBaseline = base;
    g.fillText(s, this.x(xv) + dx * dpr, this.y(yv) + dy * dpr);
  }
}

// A direct-label legend in the top-right corner of the plot box.
export function legend(p, items) {
  const { g, box, dpr } = p;
  p.font(11, 560);
  let x = box.x + box.w;
  for (const it of [...items].reverse()) {
    const w = g.measureText(it.label).width;
    x -= w;
    g.fillStyle = p.t.text; g.textAlign = 'left'; g.textBaseline = 'middle';
    g.fillText(it.label, x, box.y + 8 * dpr);
    x -= 20 * dpr;
    g.strokeStyle = it.color; g.lineWidth = 2.5 * dpr;
    if (it.dash) g.setLineDash(it.dash.map((d) => d * dpr));
    g.beginPath(); g.moveTo(x, box.y + 8 * dpr); g.lineTo(x + 14 * dpr, box.y + 8 * dpr); g.stroke();
    g.setLineDash([]);
    x -= 14 * dpr;
  }
}
