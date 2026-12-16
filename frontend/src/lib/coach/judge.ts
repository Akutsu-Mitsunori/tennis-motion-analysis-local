// 自分とお手本のサーブを部位ごとの速さ・タイミングで比べ、改善ポイントを上位 3 件まで選ぶ（ルールベース）。
//
// 判定の考え方:
//   お手本が 1 本しかないため、σ は「2 本それぞれの測定のブレ」を合成したものとする。
//   差が 2σ を超え、かつ動作として意味のある最小の差 (minDiff) も超えたものだけを指摘する。
//   指摘の順位は |差| / σ × 信頼度の重み。

import { analyzeServe, MotionJson, PeakInfo, PartPeaks, ServeAnalysis } from './serve';

export type Phase = '加速' | 'インパクト' | 'フォロースルー';
export type Confidence = 'high' | 'medium';
/** 似た内容の指摘が上位を占めないよう、上位 3 件は同じグループから 1 件ずつ優先して選ぶ */
export type FeatureGroup = 'speed' | 'legs' | 'timing' | 'follow' | 'head';

export interface FeatureResult {
  id: string;
  label: string;
  phase: Phase;
  group: FeatureGroup;
  /** 表示用に整形した値 */
  userText: string;
  refText: string;
  diffText: string;
  /** 判定に使う差（速さの特徴量は 自分/お手本 − 1、時間の特徴量は 秒の差） */
  diff: number;
  sigma: number;
  minDiff: number;
  /** 差の大きさ（σ の何倍か） */
  z: number;
  /** 測定のブレと最小差を超えた差か */
  significant: boolean;
  /** お手本と比べて改善が必要な向きの差か */
  needsWork: boolean;
  confidence: Confidence;
  score: number;
  message: string;
  /** 部位の速さの項目のみ：部位名と お手本比の増減（%） */
  part?: { name: string; percent: number };
}

export interface CoachReport {
  stroke: 'serve';
  user: ServeAnalysis;
  ref: ServeAnalysis;
  features: FeatureResult[];
  top: FeatureResult[];
  warnings: string[];
}

const TOP_N = 3;
const Z_THRESHOLD = 2;
const PART_MIN_DIFF = 0.1; // 部位の速さは 10% 未満の差は指摘しない
const WEIGHT: Record<Confidence, number> = { high: 1, medium: 0.7 };

const signedPct = (d: number) => `${d >= 0 ? '+' : '−'}${Math.abs(Math.round(d * 100))}%`;
const sec = (s: number) => `${s.toFixed(2)} 秒`;
const signedSec = (s: number) => `${s >= 0 ? '+' : '−'}${Math.abs(s).toFixed(2)} 秒`;

/** 「〇〇の動作が遅いです。(−20%)」形式の一文 */
export function partSentence(f: FeatureResult): string {
  if (!f.part) return '';
  const pct = signedPct(f.part.percent / 100);
  if (!f.significant) return `${f.part.name}はお手本と同程度です。(${pct})`;
  return `${f.part.name}が${f.diff < 0 ? '遅い' : '速い'}です。(${pct})`;
}

interface Draft {
  id: string; label: string; phase: Phase; group: FeatureGroup; confidence: Confidence;
  userText: string; refText: string; diffText: string;
  diff: number; sigma: number; minDiff: number;
  /** 改善が必要な向きか（diff の符号から判定） */
  worse: (diff: number) => boolean;
  message: (diff: number) => string;
  part?: { name: string; percent: number };
}

function finalize(d: Draft): FeatureResult {
  const sigma = Math.max(d.sigma, 1e-6);
  const z = Math.abs(d.diff) / sigma;
  const significant = Math.abs(d.diff) >= Math.max(Z_THRESHOLD * sigma, d.minDiff);
  const needsWork = significant && d.worse(d.diff);
  const score = (Math.abs(d.diff) / Math.max(sigma, d.minDiff / 2)) * WEIGHT[d.confidence];
  return {
    id: d.id, label: d.label, phase: d.phase, group: d.group, confidence: d.confidence,
    userText: d.userText, refText: d.refText, diffText: d.diffText,
    diff: d.diff, sigma, minDiff: d.minDiff, z, significant, needsWork, score,
    message: d.message(d.diff), part: d.part,
  };
}

interface PartDef {
  key: keyof PartPeaks;
  name: string;       // 「〇〇が遅いです」の〇〇
  label: string;      // 表の項目名
  phase: Phase;
  group: FeatureGroup;
  confidence: Confidence;
  unit: 'speed' | 'angular';
  slow: (pct: string) => string;
}

const PARTS: PartDef[] = [
  {
    key: 'wrist', name: '手首の動作', label: '手首の速さ', phase: 'インパクト', group: 'speed', confidence: 'high', unit: 'speed',
    slow: (p) => `インパクト付近の手首の動作が遅いです（${p}）。ラケットを振り上げるスピードが足りず、ボールに伝わる速さが落ちています。`,
  },
  {
    key: 'upperArm', name: '上腕の振り', label: '上腕の振り（肩→肘）', phase: '加速', group: 'speed', confidence: 'high', unit: 'speed',
    slow: (p) => `上腕の振り（肩を軸に肘を振り上げる動き）が遅いです（${p}）。肘を高く、素早く振り出す意識を持ちましょう。`,
  },
  {
    key: 'forearm', name: '前腕の振り', label: '前腕の振り（肘→手首）', phase: 'インパクト', group: 'speed', confidence: 'high', unit: 'speed',
    slow: (p) => `前腕の振り（肘から先を振り出す動き）が遅いです（${p}）。インパクトに向けて、肘から先を鋭く振り抜きましょう。`,
  },
  {
    key: 'shoulder', name: '右肩の動作', label: '右肩の速さ', phase: '加速', group: 'speed', confidence: 'medium', unit: 'speed',
    slow: (p) => `右肩の動作が遅いです（${p}）。体のひねり戻し（肩の回転）が小さく、腕の振りを体の回転で後押しできていない可能性があります。`,
  },
  {
    key: 'elbowExt', name: '肘を伸ばす動作', label: '肘を伸ばす速さ', phase: 'インパクト', group: 'speed', confidence: 'medium', unit: 'angular',
    slow: (p) => `肘を伸ばす動作が遅いです（${p}）。インパクトに向けて腕を伸ばし切るスピードが不足しています。`,
  },
  {
    key: 'kneeExt', name: '膝を伸ばす動作（脚の蹴り）', label: '膝を伸ばす速さ（脚の蹴り）', phase: '加速', group: 'legs', confidence: 'medium', unit: 'angular',
    slow: (p) => `膝を伸ばす動作が遅いです（${p}）。脚で地面を押して伸び上がる力（脚の蹴り）が不足している可能性があります。`,
  },
];

function partDraft(def: PartDef, u: PeakInfo, r: PeakInfo): Draft {
  const ratio = u.value / Math.max(r.value, 1e-6);
  const d = ratio - 1;
  const fmt = (v: number) => (def.unit === 'speed' ? v.toFixed(1) : `${Math.round(v)}°/秒`);
  return {
    id: `part_${def.key}`, label: def.label, phase: def.phase, group: def.group, confidence: def.confidence,
    userText: fmt(u.value), refText: fmt(r.value), diffText: signedPct(d),
    diff: d,
    sigma: ratio * Math.hypot(u.noise / Math.max(u.value, 1e-6), r.noise / Math.max(r.value, 1e-6)),
    minDiff: PART_MIN_DIFF,
    worse: (x) => x < 0,
    message: (x) => (x < 0 ? def.slow(signedPct(x)) : `${def.name}はお手本より速いです（${signedPct(x)}）。`),
    part: { name: def.name, percent: Math.round(d * 100) },
  };
}

/** 2 つのピーク時刻の差のブレ（各ピークの時刻を ±0.5 フレーム程度の誤差とみなす） */
function lagSigma(fu: number, fr: number): number {
  return Math.hypot(Math.SQRT2 * 0.5 / fu, Math.SQRT2 * 0.5 / fr);
}

export function compareServes(userJson: MotionJson, refJson: MotionJson): CoachReport {
  const user = analyzeServe(userJson);
  const ref = analyzeServe(refJson);
  const warnings = [
    ...user.warnings.map((w) => `自分: ${w}`),
    ...ref.warnings.map((w) => `お手本: ${w}`),
  ];
  if (user.aspect && ref.aspect && Math.abs(user.aspect - ref.aspect) > 0.01) {
    warnings.push('2 本の動画の縦横比が異なります。速さの比較に偏りが出るため、同じ解像度・向きで撮影した動画を使ってください。');
  }
  // 骨格補正モデル（best.pt）を使っていた時期のバックエンドの JSON は座標の基準が異なる
  if (user.aspectCorrected !== ref.aspectCorrected || user.refined !== ref.refined) {
    warnings.push('2 本の JSON で解析時の処理（座標の基準・骨格補正の有無）が異なります。速さの比較に偏りが出るため、同じバックエンドで解析し直した JSON を使ってください。');
  }

  const minFrameDiff = 2 / Math.min(user.fps, ref.fps);
  const lagS = lagSigma(user.fps, ref.fps);
  const drafts: Draft[] = PARTS.map((def) => partDraft(def, user.parts[def.key], ref.parts[def.key]));

  // 運動連鎖：体幹に近い部位から順に最高速度に達し、速さを末端へ受け渡していく動きの流れ
  const chainDraft = (
    id: string, label: string, fromKey: 'shoulder' | 'elbow', fromName: string, reversedMsg: string,
  ): Draft => {
    const lu = user.peaks.wrist.time - user.peaks[fromKey].time;
    const lr = ref.peaks.wrist.time - ref.peaks[fromKey].time;
    return {
      id, label, phase: '加速', group: 'timing', confidence: 'high',
      userText: sec(lu), refText: sec(lr), diffText: signedSec(lu - lr),
      diff: lu - lr, sigma: lagS, minDiff: minFrameDiff,
      worse: () => true,
      message: (d) => {
        if (lu < -minFrameDiff / 2) return reversedMsg;
        return d < 0
          ? `${fromName}→手首へ速さが伝わるまでの時間がお手本より ${Math.abs(d).toFixed(2)} 秒短く、${fromName}と腕の振りがほぼ同時になっています（運動連鎖：体に近い部位から順に速くなる動きの流れ）。${fromName}を先に動かし、腕は後からついてくるイメージを持ちましょう。`
          : `${fromName}→手首へ速さが伝わるまでの時間がお手本より ${d.toFixed(2)} 秒長く、間が空きすぎて速さの受け渡しが途切れています。${fromName}の動きに続けて、腕を素早く振り出しましょう。`;
      },
    };
  };
  drafts.push(chainDraft('lag_shoulder_wrist', '肩→手首の時間差', 'shoulder', '肩',
    '手首が肩より先に最高速度に達しています（運動連鎖の順序が逆）。体の回転より先に腕だけで振る「手打ち」になっている可能性があります。'));
  drafts.push(chainDraft('lag_elbow_wrist', '肘→手首の時間差', 'elbow', '肘',
    '手首が肘より先に最高速度に達しています。手首を早く使いすぎている可能性があります。肘を先に高く振り出しましょう。'));

  const accU = user.impactTime - user.accelStartTime;
  const accR = ref.impactTime - ref.accelStartTime;
  drafts.push({
    id: 'accel_time', label: '加速の時間', phase: '加速', group: 'timing', confidence: 'high',
    userText: sec(accU), refText: sec(accR), diffText: signedSec(accU - accR),
    diff: accU - accR, sigma: lagS, minDiff: minFrameDiff,
    worse: (d) => d > 0,
    message: (d) => d > 0
      ? `加速を始めてからインパクトまでが、お手本より ${d.toFixed(2)} 秒長くかかっています。ラケットを下ろしてから打点までを、一気に加速させるイメージを持ちましょう。`
      : '加速を始めてからインパクトまでの時間はお手本より短く、鋭く加速できています。',
  });

  const folU = user.followEndTime - user.impactTime;
  const folR = ref.followEndTime - ref.impactTime;
  drafts.push({
    id: 'follow_time', label: 'フォロースルーの長さ', phase: 'フォロースルー', group: 'follow', confidence: 'medium',
    userText: sec(folU), refText: sec(folR), diffText: signedSec(folU - folR),
    diff: folU - folR, sigma: lagS, minDiff: minFrameDiff,
    worse: (d) => d < 0,
    message: (d) => d < 0
      ? `インパクト後に腕の速さが落ちるまでの時間がお手本より ${Math.abs(d).toFixed(2)} 秒短く、打った直後にブレーキをかけています。最後まで振り切ってから、自然に減速させましょう。`
      : 'インパクト後も腕を長く振り切れています。',
  });

  // 頭のブレ：手首の最高速に対する、インパクト前後の頭の速さの比（体格・スイング速度の違いを打ち消す）
  const hu = user.headMotion.value / Math.max(user.parts.wrist.value, 1e-6);
  const hr = ref.headMotion.value / Math.max(ref.parts.wrist.value, 1e-6);
  drafts.push({
    id: 'head_motion', label: 'インパクト前後の頭のブレ', phase: 'インパクト', group: 'head', confidence: 'medium',
    userText: hu.toFixed(2), refText: hr.toFixed(2), diffText: (hu - hr >= 0 ? '+' : '−') + Math.abs(hu - hr).toFixed(2),
    diff: hu - hr,
    sigma: Math.hypot(
      user.headMotion.noise / Math.max(user.parts.wrist.value, 1e-6),
      ref.headMotion.noise / Math.max(ref.parts.wrist.value, 1e-6),
    ),
    minDiff: 0.05,
    worse: (d) => d > 0,
    message: (d) => d > 0
      ? `インパクト前後で、頭がお手本より大きく動いています（手首の速さに対する頭の速さの比 ${hu.toFixed(2)}、お手本 ${hr.toFixed(2)}）。打点を見たまま、頭をその場に残す意識を持ちましょう。`
      : 'インパクト前後の頭の動きはお手本と同じかそれ以下で、安定しています。',
  });

  const features = drafts.map(finalize);

  // 手首が遅いときは、内訳（上腕・前腕・肩）で最も遅れている部位を原因として添える
  const wrist = features.find((f) => f.id === 'part_wrist');
  const cause = features
    .filter((f) => ['part_upperArm', 'part_forearm', 'part_shoulder'].includes(f.id) && f.needsWork)
    .sort((a, b) => a.diff - b.diff)[0];
  if (wrist?.needsWork && cause?.part) {
    wrist.message += `内訳では「${cause.part.name}」が ${signedPct(cause.diff)} と最も遅れており、主な原因と考えられます。`;
  }

  // 各グループで最もスコアの高いものから選び、3 件に満たなければ残りをスコア順に補う
  const ranked = features.filter((f) => f.needsWork).sort((a, b) => b.score - a.score);
  const firstOfGroup = ranked.filter((f, i) => ranked.findIndex((g) => g.group === f.group) === i);
  const top = [...firstOfGroup, ...ranked.filter((f) => !firstOfGroup.includes(f))].slice(0, TOP_N)
    .sort((a, b) => b.score - a.score);
  return { stroke: 'serve', user, ref, features, top, warnings };
}

/** グラフ用：インパクトを 0 秒に揃えた手首の速さの系列 */
export function alignedWristSeries(report: CoachReport): { t: number; user?: number; ref?: number }[] {
  const pts: { t: number; user?: number; ref?: number }[] = [];
  report.user.times.forEach((t, i) => pts.push({ t: +(t - report.user.impactTime).toFixed(3), user: +report.user.smooth.wrist[i].toFixed(2) }));
  report.ref.times.forEach((t, i) => pts.push({ t: +(t - report.ref.impactTime).toFixed(3), ref: +report.ref.smooth.wrist[i].toFixed(2) }));
  return pts.sort((a, b) => a.t - b.t);
}
