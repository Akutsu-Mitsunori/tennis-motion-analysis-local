// 画面3（試合分析）: 試合の中での変化を計算する
//
// 比べる相手は 2 つ:
//   (a) 普段の自分 … form_analysis のテンプレート（overall_similarity, speed_index）。サーブとフォアのみ
//   (b) その試合の序盤 … 同じ種目の最初の数本（下の baselineCount）の計測値の中央値
// 種目は画面で手直しできるので、ここ（フロント）で毎回計算し直す。

import { isAnalysis, type FormAnalysis, type MatchSession, type Stroke, type StrokeChoice, type Swing } from './types';

export const strokeOf = (sw: Swing, labels: Record<number, StrokeChoice>): StrokeChoice =>
  labels[sw.index] ?? sw.stroke_manual ?? sw.stroke_auto;

export function initialLabels(session: MatchSession): Record<number, StrokeChoice> {
  const out: Record<number, StrokeChoice> = {};
  for (const sw of session.swings) out[sw.index] = sw.stroke_manual ?? sw.stroke_auto;
  return out;
}

/** 序盤とみなす本数: 同じ種目の本数の 1/3（1〜3 本）。1 本しか無いときは比較しない。 */
export const baselineCount = (n: number) => (n < 2 ? 0 : Math.min(3, Math.max(1, Math.floor(n / 3))));

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

export interface MetricChange {
  key: string;
  label: string;
  unit: string;
  kind: 'speed' | 'shape';
  value: number;
  baseline: number;
  /** speed: 序盤との比（1 = 同じ） / shape: 序盤との差 */
  change: number;
}

export interface SwingRow {
  swing: Swing;
  stroke: StrokeChoice;
  /** 同じ種目の中での順番（1 始まり） */
  order: number;
  isBaseline: boolean;
  analysis: FormAnalysis | null;
  analysisError: string | null;
  /** 序盤との比較（序盤のスイング自身や、比べる相手が無いときは空） */
  vsEarly: MetricChange[];
  wristVsEarly: number | null;
}

export function buildRows(session: MatchSession, labels: Record<number, StrokeChoice>): SwingRow[] {
  const byStroke: Record<string, Swing[]> = {};
  for (const sw of session.swings) {
    const s = strokeOf(sw, labels);
    if (s === 'exclude') continue;
    (byStroke[s] ??= []).push(sw);
  }
  const rows: SwingRow[] = [];
  for (const sw of session.swings) {
    const stroke = strokeOf(sw, labels);
    const a = stroke === 'exclude' ? null : sw.analyses[stroke as Stroke];
    const row: SwingRow = {
      swing: sw, stroke, order: 0, isBaseline: false,
      analysis: isAnalysis(a) ? a : null,
      analysisError: a && !isAnalysis(a) ? a.error : null,
      vsEarly: [], wristVsEarly: null,
    };
    if (stroke !== 'exclude') {
      const group = byStroke[stroke];
      const order = group.indexOf(sw);
      const k = baselineCount(group.length);
      row.order = order + 1;
      row.isBaseline = order < k;
      if (k > 0) {
        const base = group.slice(0, k);
        for (const [key, m] of Object.entries(sw.metrics)) {
          const b = median(base.map(x => x.metrics[key]?.value).filter((v): v is number => typeof v === 'number'));
          if (!Number.isFinite(b)) continue;
          const change = m.kind === 'speed' ? (b > 1e-6 ? m.value / b : NaN) : m.value - b;
          if (!Number.isFinite(change)) continue;
          row.vsEarly.push({ key, label: m.label, unit: m.unit, kind: m.kind, value: m.value, baseline: b, change });
        }
        row.wristVsEarly = row.vsEarly.find(c => c.key === 'wrist_speed')?.change ?? null;
      }
    }
    rows.push(row);
  }
  return rows;
}

export interface StrokeSummary {
  stroke: Stroke;
  count: number;
  meanSimilarity: number | null;
  /** 序盤（最初の数本）と終盤（最後の数本）の手首速度の比 */
  lateVsEarlyWrist: number | null;
  /** 最も多く「最も崩れたフェーズ」になったフェーズ */
  commonWorstPhase: string | null;
}

export function summarizeByStroke(rows: SwingRow[]): StrokeSummary[] {
  const out: StrokeSummary[] = [];
  for (const stroke of ['serve', 'forehand', 'backhand'] as Stroke[]) {
    const rs = rows.filter(r => r.stroke === stroke);
    if (!rs.length) continue;
    const sims = rs.map(r => r.analysis?.overall_similarity).filter((v): v is number => typeof v === 'number');
    const k = baselineCount(rs.length);
    let late: number | null = null;
    if (k > 0 && rs.length > k) {
      const w = (xs: SwingRow[]) => median(xs.map(r => r.swing.metrics.wrist_speed?.value ?? NaN).filter(Number.isFinite));
      late = w(rs.slice(-k)) / w(rs.slice(0, k));
    }
    const counts: Record<string, number> = {};
    for (const r of rs) {
      const wp = r.analysis?.worst_phase;
      if (!wp) continue;
      const label = r.analysis?.phases.find(p => p.name === wp)?.label ?? wp;
      counts[label] = (counts[label] ?? 0) + 1;
    }
    const common = Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;
    out.push({
      stroke, count: rs.length,
      meanSimilarity: sims.length ? sims.reduce((a, b) => a + b, 0) / sims.length : null,
      lateVsEarlyWrist: late !== null && Number.isFinite(late) ? late : null,
      commonWorstPhase: common,
    });
  }
  return out;
}

export const fmtChange = (c: MetricChange) => {
  if (c.kind === 'speed') {
    const p = Math.round((c.change - 1) * 100);
    return `${p >= 0 ? '+' : ''}${p}%`;
  }
  const unit = c.unit === 'deg' ? '°' : '';
  const v = c.unit === 'deg' ? c.change.toFixed(1) : c.change.toFixed(2);
  return `${c.change >= 0 ? '+' : ''}${v}${unit}`;
};

/** 序盤との差として目立つか（速度 ±10%、角度 ±8°、高さ ±0.15 体幹長） */
export const isNotable = (c: MetricChange) =>
  c.kind === 'speed' ? Math.abs(c.change - 1) >= 0.1 : c.unit === 'deg' ? Math.abs(c.change) >= 8 : Math.abs(c.change) >= 0.15;
