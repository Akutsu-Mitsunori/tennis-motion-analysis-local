// 時系列処理の小さなユーティリティ（依存ライブラリなし）

export function median(values: number[]): number {
  const v = values.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (v.length === 0) return NaN;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

/** 中央値絶対偏差を正規分布の標準偏差相当に換算したもの（外れ値に強いばらつきの指標） */
export function robustStd(values: number[]): number {
  const m = median(values);
  return 1.4826 * median(values.map((x) => Math.abs(x - m)));
}

/** 端を最近傍値で延長した移動中央値（単発・2 フレーム程度のスパイクを除去） */
export function rollingMedian(x: number[], width: number): number[] {
  const h = Math.floor(width / 2);
  return x.map((_, i) => {
    const win: number[] = [];
    for (let k = i - h; k <= i + h; k++) win.push(x[Math.min(Math.max(k, 0), x.length - 1)]);
    return median(win);
  });
}

/** NaN を前後の有効値から線形補間（端は最近傍でホールド） */
export function fillNaN(x: number[]): number[] {
  const out = x.slice();
  const valid = out.map((v, i) => (Number.isFinite(v) ? i : -1)).filter((i) => i >= 0);
  if (valid.length === 0) return out.map(() => 0);
  for (let i = 0; i < out.length; i++) {
    if (Number.isFinite(out[i])) continue;
    const next = valid.find((j) => j > i);
    const prev = [...valid].reverse().find((j) => j < i);
    if (prev === undefined) out[i] = out[next as number];
    else if (next === undefined) out[i] = out[prev];
    else out[i] = out[prev] + ((out[next] - out[prev]) * (i - prev)) / (next - prev);
  }
  return out;
}

/** 放物線補間によるサブフレーム精度のピーク（値と時刻） */
export function refinePeak(y: number[], t: number[], i: number): { value: number; time: number } {
  if (i <= 0 || i >= y.length - 1) return { value: y[i], time: t[i] };
  const a = y[i - 1], b = y[i], c = y[i + 1];
  const denom = a - 2 * b + c;
  if (denom === 0) return { value: b, time: t[i] };
  const off = Math.max(-0.5, Math.min(0.5, (0.5 * (a - c)) / denom));
  const dt = off >= 0 ? t[i + 1] - t[i] : t[i] - t[i - 1];
  return { value: b - 0.25 * (a - c) * off, time: t[i] + off * dt };
}

export function argmax(y: number[], from = 0, to = y.length - 1): number {
  let best = Math.max(0, from);
  for (let i = best; i <= Math.min(to, y.length - 1); i++) if (y[i] > y[best]) best = i;
  return best;
}

/** idx から step 方向へ進み、y が level を下回る時刻を線形補間で返す（見つからなければ端の時刻） */
export function crossingTime(y: number[], t: number[], idx: number, level: number, step: 1 | -1): number {
  let i = idx;
  while (i + step >= 0 && i + step < y.length) {
    const j = i + step;
    if (y[j] <= level) {
      const frac = (y[i] - level) / Math.max(y[i] - y[j], 1e-9);
      return t[i] + (t[j] - t[i]) * frac;
    }
    i = j;
  }
  return t[i];
}
