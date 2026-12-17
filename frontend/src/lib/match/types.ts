// 画面3（試合分析）: backend の POST /form/session が返す session.json の型

export type Stroke = 'serve' | 'forehand' | 'backhand';
export type StrokeChoice = Stroke | 'exclude';

export const STROKE_OPTIONS: { id: StrokeChoice; label: string; color: string }[] = [
  { id: 'serve', label: 'サーブ', color: '#f59e0b' },
  { id: 'forehand', label: 'フォアハンド', color: '#3b82f6' },
  { id: 'backhand', label: 'バックハンド', color: '#10b981' },
  { id: 'exclude', label: '除外（スイングではない）', color: '#6b7280' },
];

export const strokeLabel = (s: StrokeChoice) => STROKE_OPTIONS.find(o => o.id === s)?.label ?? s;
export const strokeColor = (s: StrokeChoice) => STROKE_OPTIONS.find(o => o.id === s)?.color ?? '#9ca3af';

export interface Metric {
  value: number;
  label: string;
  unit: 'deg' | 'torso' | 'deg/s' | 'torso/s' | string;
  kind: 'speed' | 'shape';
}

export interface PhaseResult {
  name: string;
  label: string;
  similarity: number;
  rms_z: number;
  query_frames: [number, number];
  joints: { group: string; score: number; rms_z: number }[];
  deviations: { feature: string; label: string; unit: string; mean_diff: number; z: number }[];
  tempo: { duration_s: number; template_s: number; ratio: number; z: number };
  speeds: { feature: string; label: string; unit: string; peak: number; template_peak: number; ratio: number; z: number }[];
}

export interface FormAnalysis {
  motion: string;
  template: { variant: string; view: string; n_clips: number };
  overall_similarity: number;
  typicality_percentile: number | null;
  speed_index: number;
  worst_phase: string;
  phases: PhaseResult[];
  flags: Record<string, unknown>[];
  summary: string[];
  warnings: string[];
  keyframes: Record<string, number> | null;
}

export type AnalysisOrError = FormAnalysis | { error: string } | null | undefined;

export const isAnalysis = (a: AnalysisOrError): a is FormAnalysis =>
  !!a && typeof (a as FormAnalysis).overall_similarity === 'number';

export interface Swing {
  index: number;
  impact_time: number;
  start_time: number;
  end_time: number;
  frames: [number, number];
  stroke_auto: Stroke;
  stroke_manual?: StrokeChoice | null;
  confidence: number;
  needs_review: boolean;
  reason: string;
  evidence: { wrist_height_at_impact: number; toss_height: number; wrist_lateral: number };
  wrist_peak: number;
  metrics: Record<string, Metric>;
  analyses: Partial<Record<Stroke, AnalysisOrError>>;
  clip_url: string | null;
  json_url: string;
}

export interface MatchSession {
  version: number;
  session_id: string;
  source_video: string;
  source_url?: string;
  view: string;
  handedness: string;
  video: { fps: number; frames: number; duration: number; resolution: { width: number; height: number } };
  detection: { person_select: string; detected_ratio: number; tracking_cuts?: number[]; wrist_peak_min: number; min_swing_gap_s: number };
  refined: boolean;
  template_strokes: Stroke[];
  swings: Swing[];
  wrist_trace: { t: number; wrist_speed: number; detected: boolean }[];
  warnings: string[];
  elapsed_s: number;
}

// 切り出した 1 スイング分の JSON（比較画面でも読める形式 + 生の座標）
export interface SwingFrame {
  frame_index: number;
  timestamp: number;
  clip_time: number;
  skeletons: {
    bbox: number[];
    img_landmarks?: [number, number, number, number][];
    racket_img?: [number, number] | null;
  }[];
}

export interface SwingJson {
  metadata: { resolution: { width: number; height: number }; fps: number; [k: string]: unknown };
  frames: SwingFrame[];
}
