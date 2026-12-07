
/* ---------------- 前端快算（拖拽预览，移植 pzsyn/poly.py，纯函数） ---------------- */
const cAdd = (a, b) => ({ re: a.re + b.re, im: a.im + b.im });
const cMul = (a, b) => ({ re: a.re * b.re - a.im * b.im,
                          im: a.re * b.im + a.im * b.re });
const cMulS = (s, u) => u.map(c => ({          // 复标量 × 多项式
  re: s.re * c.re - s.im * c.im,
  im: s.re * c.im + s.im * c.re }));
const cDiv = (a, b) => { const d = b.re * b.re + b.im * b.im;
  return { re: (a.re * b.re + a.im * b.im) / d,
           im: (a.im * b.re - a.re * b.im) / d }; };
const cSqrt = (a) => { const r = Math.hypot(a.re, a.im);
  const re = Math.sqrt(Math.max(0, (r + a.re) / 2));
  const im = (a.im >= 0 ? 1 : -1) * Math.sqrt(Math.max(0, (r - a.re) / 2));
  return { re, im }; };

// 多项式一律降幂数组；复数项为 {re,im}，实数项为 number
function cConv(u, v) {
  const out = Array.from({ length: u.length + v.length - 1 },
    () => ({ re: 0, im: 0 }));
  for (let i = 0; i < u.length; i++)
    for (let j = 0; j < v.length; j++) {
      const p = cMul(u[i], v[j]);
      out[i + j].re += p.re; out[i + j].im += p.im;
    }
  return out;
}
function cPolyAdd(u, v) {          // 尾对齐相加（降幂）
  const n = Math.max(u.length, v.length), out = [];
  for (let i = 0; i < n; i++) {
    const a = u[u.length - 1 - i] || { re: 0, im: 0 };
    const b = v[v.length - 1 - i] || { re: 0, im: 0 };
    out.unshift(cAdd(a, b));
  }
  return out;
}
function polyMulReal(u, v) {
  const out = new Array(u.length + v.length - 1).fill(0);
  for (let i = 0; i < u.length; i++)
    for (let j = 0; j < v.length; j++) out[i + j] += u[i] * v[j];
  return out;
}
function polyFromRoots(roots) {    // 复根 -> 降幂复系数
  let p = [{ re: 1, im: 0 }];
  for (const r of roots) {
    const nxt = Array.from({ length: p.length + 1 }, () => ({ re: 0, im: 0 }));
    for (let i = 0; i < p.length; i++) {
      nxt[i] = cAdd(nxt[i], p[i]);
      nxt[i + 1] = cAdd(nxt[i + 1], { re: -cMul(p[i], r).re,
                                       im: -cMul(p[i], r).im });
    }
    p = nxt;
  }
  return p;
}
function polyRootsReal(cd) {       // 实系数降幂 -> 复根（Durand–Kerner）
  const n = cd.length - 1;
  const asc = cd.slice().reverse();
  const a0 = asc[n];
  for (let i = 0; i <= n; i++) asc[i] /= a0;
  let rMax = 1;
  for (let i = 0; i < n; i++) rMax = Math.max(rMax, Math.abs(asc[i]));
  const roots = [];
  for (let k = 0; k < n; k++) {
    const ang = -Math.PI / 2 + (2 * Math.PI * (k + 1)) / (n + 1) + 0.4;
    roots.push({ re: 0.7 * rMax * Math.cos(ang),
                 im: 0.7 * rMax * Math.sin(ang) });
  }
  const peval = (z) => {
    let s = { re: asc[n], im: 0 };
    for (let i = n - 1; i >= 0; i--) s = cAdd(cMul(s, z), { re: asc[i], im: 0 });
    return s;
  };
  for (let iter = 0; iter < 300; iter++) {
    let maxd = 0;
    for (let i = 0; i < n; i++) {
      const p = peval(roots[i]);
      let den = { re: 1, im: 0 };
      for (let j = 0; j < n; j++)
        if (j !== i) den = cMul(den, cAdd(roots[i],
          { re: -roots[j].re, im: -roots[j].im }));
      const d = cDiv(p, den);
      roots[i] = cAdd(roots[i], { re: -d.re, im: -d.im });
      maxd = Math.max(maxd, Math.hypot(d.re, d.im));
    }
    if (maxd < 1e-13) break;
  }
  return roots;
}
// Cameron U/V 递归 -> F(Ω)（复数中间量，实数结果）
function uvRecursion(order, zs) {
  const zk = zs.map(z => ({ re: z.re, im: z.im }));
  while (zk.length < order) zk.push({ re: Infinity, im: 0 });
  const z0 = zk[0];
  let u, v;
  if (!isFinite(z0.re)) {
    u = [{ re: 1, im: 0 }, { re: 0, im: 0 }]; v = [{ re: 1, im: 0 }];
  } else {
    const inv = cDiv({ re: 1, im: 0 }, z0);
    const t = cDiv({ re: 1, im: 0 }, cMul(z0, z0));
    u = [{ re: 1, im: 0 }, { re: -inv.re, im: -inv.im }];
    v = [cSqrt({ re: 1 - t.re, im: -t.im })];
  }
  const w2 = [{ re: 1, im: 0 }, { re: 0, im: 0 }, { re: -1, im: 0 }];
  for (let k = 2; k <= order; k++) {
    const z = zk[k - 1];
    let a, b;
    if (!isFinite(z.re)) {
      a = [{ re: 1, im: 0 }, { re: 0, im: 0 }]; b = { re: 1, im: 0 };
    } else {
      const inv = cDiv({ re: 1, im: 0 }, z);
      const t = cDiv({ re: 1, im: 0 }, cMul(z, z));
      a = [{ re: 1, im: 0 }, { re: -inv.re, im: -inv.im }];
      b = cSqrt({ re: 1 - t.re, im: -t.im });
    }
    const u2 = cPolyAdd(cConv(u, a), cMulS(b, cConv(w2, v)));
    const v2 = cPolyAdd(cConv(v, a), cMulS(b, u));
    u = u2; v = v2;
  }
  return u;
}
function realPolyClean(u) {        // 共轭对称 -> 实系数（按 max 归一）
  let mx = 0;
  for (const c of u) mx = Math.max(mx, Math.hypot(c.re, c.im));
  if (!mx) throw new Error("多项式全零");
  let imMax = 0;
  const out = u.map(c => {
    imMax = Math.max(imMax, Math.abs(c.im) / mx);
    return c.re / mx;
  });
  if (imMax > 1e-7) throw new Error("传输零点必须共轭成对");
  return out;
}
function spectralFactorE(fw, pw, eps) {
  const ff = polyMulReal(fw, fw);
  const pp = polyMulReal(pw, pw).map(v => v / (eps * eps));
  const L = Math.max(ff.length, pp.length);
  const pad = (arr) => [...Array(L - arr.length).fill(0), ...arr];
  const R = pad(ff).map((v, i) => v + pad(pp)[i]);
  const up = polyRootsReal(R).filter(r => r.im > 0);
  if (up.length !== fw.length - 1) throw new Error("谱分解失败");
  const e = polyFromRoots(up);
  const lead = Math.sqrt(Math.abs(R[0]));
  return e.map(c => ({ re: c.re * lead, im: c.im * lead }));
}
function cPolyEval(coeffs, z) {    // 复系数降幂 Horner
  let s = { re: 0, im: 0 };
  for (const c of coeffs) s = cAdd(cMul(s, z), c);
  return s;
}
function rPolyEvalC(coeffs, z) {   // 实系数降幂，复点求值
  let re = 0, im = 0;
  for (const c of coeffs) {
    const nre = re * z.re - im * z.im + c;
    const nim = re * z.im + im * z.re;
    re = nre; im = nim;
  }
  return { re, im };
}
// 纯函数入口：拖拽预览的完整综合（GHz 口径）
function localSynthCurves(order, rl_db, qu, span, zsExp, f0, fbw, points) {
  if (zsExp.length > order) throw new Error("零点数超过阶数");
  for (const z of zsExp)
    if (Math.hypot(z.re, z.im) <= 1.0) throw new Error("|Ω| 必须 > 1");
  const u = uvRecursion(order, zsExp);
  const fw0 = realPolyClean(u);
  const fw = fw0.map(v => v / fw0[0]);
  const pw = realPolyClean(polyFromRoots(zsExp));
  const f1 = rPolyEvalC(fw, { re: 1, im: 0 }).re;
  const p1 = rPolyEvalC(pw, { re: 1, im: 0 }).re;
  if (Math.abs(f1) < 1e-12 || Math.abs(p1) < 1e-12) throw new Error("带边为零");
  const eps = Math.abs(p1 / f1) / Math.sqrt(Math.pow(10, rl_db / 10) - 1);
  const ew = spectralFactorE(fw, pw, eps);
  const bwG = fbw * f0;
  const delta = qu > 0 ? 1 / (qu * fbw) : 0;
  const n = Math.max(101, Math.min(801, points | 0 || 401));
  const freq = [], s21db = [], s11db = [];
  for (let i = 0; i < n; i++) {
    const fG = f0 - span * bwG + (2 * span * bwG) * i / (n - 1);
    const om = (fG / f0 - f0 / fG) / fbw;
    const z = { re: om, im: -delta };
    const ev = cPolyEval(ew, z);
    const s21 = cDiv(rPolyEvalC(pw, z),
                     { re: eps * ev.re, im: eps * ev.im });
    const s11 = cDiv(rPolyEvalC(fw, z), ev);
    freq.push(fG);
    s21db.push(20 * Math.log10(Math.max(Math.hypot(s21.re, s21.im), 1e-15)));
    s11db.push(20 * Math.log10(Math.max(Math.hypot(s11.re, s11.im), 1e-15)));
  }
  return { freq, s21db, s11db };
}

module.exports = { localSynthCurves };
