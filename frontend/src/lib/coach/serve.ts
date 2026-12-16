// サーブ 1 本分の解析 JSON から、部位ごとの速さの時系列・局面・ピークを取り出す。
//
// 入力は各関節の rel_coord（腰原点・体幹長で正規化し、腰ラインを x 軸に揃えた座標）。
// - 単位は「体幹長/秒」（関節の曲げ伸ばしは「度/秒」）。
// - 腰ラインの回転は縦軸まわりだけなので、y は元画像の縦方向そのまま。画像全体基準の座標
//   （coord_frame = image_normalized）なら y に 高さ/幅 を掛けて縦横の縮尺を揃えられる。
// - 毎フレーム腰を原点に揃えているため、腰の回転速度と体全体の上下動は測れない。
// - ラケット (ID 99) は未検出フレームで手首位置の代用値になるため使わず、手首 (ID 16) を基準にする。

import { argmax, crossingTime, fillNaN, median, refinePeak, robustStd, rollingMedian } from './signal';

const POS_IDS = {
  shoulder: 12, shoulderL: 11, elbow: 14, wrist: 16, head: 100,
  hipR: 24, kneeR: 26, ankleR: 28, hipL: 23, kneeL: 25, ankleL: 27,
} as const;
type PosKey = keyof typeof POS_IDS;
type Vec = [number, number, number];

/** 速さの系列（体幹長/秒） */
export type SpeedKey = 'shoulder' | 'shoulderL' | 'elbow' | 'wrist' | 'head' | 'upperArm' | 'forearm';
/** 関節を伸ばす速さの系列（度/秒、伸ばす向きが正） */
export type AngularKey = 'elbowExt' | 'kneeExtR' | 'kneeExtL';

/** 解析 JSON のうち、ここで使う部分だけの型 */
export interface MotionJson {
  metadata?: {
    fps?: number;
    resolution?: { width?: number; height?: number };
    coord_frame?: string;
    skeleton_refined?: { enabled?: boolean };
  };
  frames?: {
    frame_index?: number;
    timestamp?: number;
    skeletons?: {
      keypoints?: { id: number; rel_coord?: { x: number; y: number; z: number }; visibility?: number }[];
    }[];
  }[];
}

export interface PeakInfo {
  value: number; // 体幹長/秒 または 度/秒
  time: number;  // 秒（動画先頭から）
  noise: number; // ピーク付近の値のばらつき（同じ単位）
}

/** 部位ごとの最高速 */
export interface PartPeaks {
  wrist: PeakInfo;    // 手首
  shoulder: PeakInfo; // 右肩
  upperArm: PeakInfo; // 上腕の振り（肩に対する肘の速さ）
  forearm: PeakInfo;  // 前腕の振り（肘に対する手首の速さ）
  elbowExt: PeakInfo; // 肘を伸ばす速さ
  kneeExt: PeakInfo;  // 膝を伸ばす速さ（左右の大きい方）
}

export interface ServeAnalysis {
  fps: number;
  times: number[];
  /** 移動中央値で平滑化した速さ */
  smooth: Record<SpeedKey, number[]>;
  impactIdx: number;
  impactTime: number;
  /** 手首の速さが最高速の ACCEL_LEVEL を超えた時刻 = 加速の開始 */
  accelStartTime: number;
  /** インパクト後に手首の速さが ACCEL_LEVEL を下回った時刻 = フォロースルーの終わり */
  followEndTime: number;
  /** 運動連鎖のタイミング用（各関節そのものの最高速） */
  peaks: Record<'shoulder' | 'elbow' | 'wrist', PeakInfo>;
  parts: PartPeaks;
  /** インパクト ±IMPACT_WINDOW 秒の頭の平均の速さ */
  headMotion: { value: number; noise: number };
  aspect: number | null;
  /** y の縦横比を補正できたか（画像全体基準の座標のときのみ可能） */
  aspectCorrected: boolean;
  refined: boolean | null;
  warnings: string[];
}

const ACCEL_LEVEL = 0.35;     // 加速区間を決める閾値（手首最高速に対する割合）
const IMPACT_WINDOW = 0.1;    // 頭のブレを測るインパクト前後の幅（秒）
const SMOOTH_WIDTH = 5;       // 移動中央値の幅（フレーム）
const GLITCH_RATIO = 2.5;     // 体幹付近が同時に跳ねるフレームの判定（速さ / 近傍中央値）
const NOISE_FLOOR = 0.05;     // ピーク値のブレの下限（値に対する割合）。30fps の標本化で最高速は数 % 揺れるため
// 体幹に近い点（両肩・頭）はスイング中も急には動かないので、これらが同時に跳ねたフレームは推定の乱れとみなす
const GLITCH_PROBES: SpeedKey[] = ['shoulder', 'shoulderL', 'head'];

const sub = (a: Vec, b: Vec): Vec => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm = (a: Vec) => Math.hypot(a[0], a[1], a[2]);

function extractPositions(json: MotionJson, yScale: number) {
  const frames = json.frames ?? [];
  const fps = json.metadata?.fps || 30;
  const times = frames.map((f, i) => (typeof f.timestamp === 'number' ? f.timestamp : i / fps));
  const pos = {} as Record<PosKey, Vec[]>;
  (Object.keys(POS_IDS) as PosKey[]).forEach((key) => {
    const comps: number[][] = [[], [], []];
    frames.forEach((f) => {
      const c = f.skeletons?.[0]?.keypoints?.find((k) => k.id === POS_IDS[key])?.rel_coord;
      comps[0].push(c ? c.x : NaN);
      comps[1].push(c ? c.y * yScale : NaN);
      comps[2].push(c ? c.z : NaN);
    });
    const [x, y, z] = comps.map(fillNaN);
    pos[key] = x.map((_, i) => [x[i], y[i], z[i]] as Vec);
  });
  return { times, pos };
}

/** 中心差分による時間微分（両端は片側差分） */
function derivative<T>(series: T[], times: number[], diff: (a: T, b: T) => number): number[] {
  const n = series.length;
  return series.map((_, i) => {
    const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1);
    const dt = times[b] - times[a];
    return dt > 0 ? diff(series[b], series[a]) / dt : 0;
  });
}

const speedOf = (p: Vec[], times: number[]) => derivative(p, times, (b, a) => norm(sub(b, a)));

/** 3 点 a-b-c の b における角度（度） */
function angleSeries(a: Vec[], b: Vec[], c: Vec[]): number[] {
  return b.map((bi, i) => {
    const u = sub(a[i], bi), v = sub(c[i], bi);
    const cos = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / Math.max(norm(u) * norm(v), 1e-9);
    return (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;
  });
}

function peakIn(raw: number[], smooth: number[], times: number[], from: number, to: number): PeakInfo {
  const i = argmax(smooth, from, to);
  const { value, time } = refinePeak(smooth, times, i);
  const lo = Math.max(0, i - 5), hi = Math.min(raw.length, i + 6);
  const resid = raw.slice(lo, hi).map((v, k) => v - smooth[lo + k]);
  return { value, time, noise: Math.max(robustStd(resid), NOISE_FLOOR * Math.abs(value)) };
}

export function analyzeServe(json: MotionJson): ServeAnalysis {
  const warnings: string[] = [];
  const fps = json.metadata?.fps || 30;
  const res = json.metadata?.resolution;
  const aspect = res?.width && res?.height ? res.height / res.width : null;
  const aspectCorrected = json.metadata?.coord_frame === 'image_normalized' && aspect !== null;
  const refined = json.metadata?.skeleton_refined ? !!json.metadata.skeleton_refined.enabled : null;

  const { times, pos } = extractPositions(json, aspectCorrected ? (aspect as number) : 1);
  const n = times.length;
  if (n < 15) throw new Error(`フレーム数が少なすぎます（${n} フレーム）。`);

  // 速さ（体幹長/秒）と関節を伸ばす速さ（度/秒）の生の系列
  const rawSpeed: Record<SpeedKey, number[]> = {
    shoulder: speedOf(pos.shoulder, times),
    shoulderL: speedOf(pos.shoulderL, times),
    elbow: speedOf(pos.elbow, times),
    wrist: speedOf(pos.wrist, times),
    head: speedOf(pos.head, times),
    upperArm: speedOf(pos.elbow.map((e, i) => sub(e, pos.shoulder[i])), times),
    forearm: speedOf(pos.wrist.map((w, i) => sub(w, pos.elbow[i])), times),
  };
  const angDiff = (b: number, a: number) => b - a;
  const rawAng: Record<AngularKey, number[]> = {
    elbowExt: derivative(angleSeries(pos.shoulder, pos.elbow, pos.wrist), times, angDiff),
    kneeExtR: derivative(angleSeries(pos.hipR, pos.kneeR, pos.ankleR), times, angDiff),
    kneeExtL: derivative(angleSeries(pos.hipL, pos.kneeL, pos.ankleL), times, angDiff),
  };

  // 体幹付近が同時に跳ねたフレームは欠損扱いにして補間
  const base = Object.fromEntries(GLITCH_PROBES.map((k) => [k, rollingMedian(rawSpeed[k], 7)])) as Record<SpeedKey, number[]>;
  const glitch = times.map((_, i) =>
    median(GLITCH_PROBES.map((k) => rawSpeed[k][i] / Math.max(base[k][i], 0.3))) > GLITCH_RATIO);
  const clean = (x: number[]) => fillNaN(x.map((v, i) => (glitch[i] ? NaN : v)));
  const speed = Object.fromEntries(Object.entries(rawSpeed).map(([k, v]) => [k, clean(v)])) as Record<SpeedKey, number[]>;
  const ang = Object.fromEntries(Object.entries(rawAng).map(([k, v]) => [k, clean(v)])) as Record<AngularKey, number[]>;
  const smooth = Object.fromEntries(
    Object.entries(speed).map(([k, v]) => [k, rollingMedian(v, SMOOTH_WIDTH)]),
  ) as Record<SpeedKey, number[]>;
  const angSmooth = Object.fromEntries(
    Object.entries(ang).map(([k, v]) => [k, rollingMedian(v, SMOOTH_WIDTH)]),
  ) as Record<AngularKey, number[]>;

  // インパクト = 平滑化した手首の速さが最大のフレーム（端の 2 フレームは除外）
  const impactIdx = argmax(smooth.wrist, 2, n - 3);
  const wristPeak = refinePeak(smooth.wrist, times, impactIdx);
  if (impactIdx <= 3 || impactIdx >= n - 4) {
    warnings.push('インパクトが動画の端に近く、スイング全体が収まっていない可能性があります。');
  }
  const level = ACCEL_LEVEL * wristPeak.value;
  const accelStartTime = crossingTime(smooth.wrist, times, impactIdx, level, -1);
  const followEndTime = crossingTime(smooth.wrist, times, impactIdx, level, 1);

  // 腕の部位は「加速開始の少し前〜インパクト直後」、膝は脚の蹴りが先に来るので「加速開始の 0.6 秒前〜インパクト」で探す
  const idxAt = (t: number, fallback: number) => {
    const i = times.findIndex((x) => x >= t);
    return i < 0 ? fallback : i;
  };
  const armFrom = idxAt(accelStartTime - 0.2, 0);
  const armTo = idxAt(wristPeak.time + 0.1, n - 1);
  const legFrom = idxAt(accelStartTime - 0.6, 0);
  const arm = (k: SpeedKey) => peakIn(speed[k], smooth[k], times, armFrom, armTo);

  const wrist: PeakInfo = {
    value: wristPeak.value, time: wristPeak.time,
    noise: arm('wrist').noise,
  };
  const kneeR = peakIn(ang.kneeExtR, angSmooth.kneeExtR, times, legFrom, impactIdx);
  const kneeL = peakIn(ang.kneeExtL, angSmooth.kneeExtL, times, legFrom, impactIdx);

  const parts: PartPeaks = {
    wrist,
    shoulder: arm('shoulder'),
    upperArm: arm('upperArm'),
    forearm: arm('forearm'),
    elbowExt: peakIn(ang.elbowExt, angSmooth.elbowExt, times, armFrom, armTo),
    kneeExt: kneeR.value >= kneeL.value ? kneeR : kneeL,
  };
  const peaks = { shoulder: parts.shoulder, elbow: arm('elbow'), wrist };

  const idxs = times.map((t, i) => (Math.abs(t - wristPeak.time) <= IMPACT_WINDOW ? i : -1)).filter((i) => i >= 0);
  const headVals = idxs.map((i) => smooth.head[i]);
  const headMean = headVals.reduce((a, b) => a + b, 0) / Math.max(headVals.length, 1);
  const headMotion = {
    value: headMean,
    noise: Math.max(
      robustStd(idxs.map((i) => speed.head[i] - smooth.head[i])) / Math.sqrt(Math.max(headVals.length, 1)),
      NOISE_FLOOR * headMean,
    ),
  };

  return {
    fps, times, smooth, impactIdx, impactTime: wristPeak.time,
    accelStartTime, followEndTime, peaks, parts, headMotion,
    aspect, aspectCorrected, refined, warnings,
  };
}
