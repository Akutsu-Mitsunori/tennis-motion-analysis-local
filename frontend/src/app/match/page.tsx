'use client';

// 画面3: 試合分析（1 ポイント〜）
// 動画から一番手前の選手のスイングを切り出し、種目ごとに
//   (a) 普段の自分（form_analysis のテンプレート）
//   (b) その試合の序盤
// と比べて、フォームがどう変化したかを時間軸で見る。
// 後で画面2（比較画面）にまとめられるよう、計算は lib/match、表示部品は SkeletonPlayer に分けている。

import React, { ChangeEvent, useMemo, useState } from 'react';
import Link from 'next/link';
import { ArrowLeft, Upload, Loader2, TriangleAlert, Film, FileJson, Save, Activity, ListChecks } from 'lucide-react';
import {
  ComposedChart, Line, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  ReferenceArea, ReferenceLine, Legend,
} from 'recharts';
import SkeletonPlayer from './SkeletonPlayer';
import {
  STROKE_OPTIONS, strokeColor, strokeLabel, type MatchSession, type StrokeChoice, type Stroke,
} from '../../lib/match/types';
import { buildRows, fmtChange, initialLabels, isNotable, summarizeByStroke, type SwingRow } from '../../lib/match/trend';

const API_BASE = (process.env.NEXT_PUBLIC_API_URL || process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');
const VIEWS = [
  { id: 'rear', label: '後ろから' },
  { id: 'front', label: '正面から' },
  { id: 'side_right', label: '右横から' },
  { id: 'side_left', label: '左横から' },
];

const abs = (u: string | null | undefined) => (u ? `${API_BASE}${u}` : null);

async function downloadAs(url: string, filename: string) {
  const res = await fetch(url);
  const blob = await res.blob();
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

export default function MatchPage() {
  const [file, setFile] = useState<File | null>(null);
  const [view, setView] = useState('rear');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [session, setSession] = useState<MatchSession | null>(null);
  const [labels, setLabels] = useState<Record<number, StrokeChoice>>({});
  const [dirty, setDirty] = useState(false);
  const [saveMsg, setSaveMsg] = useState<string | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [sessionIdInput, setSessionIdInput] = useState('');
  const [progress, setProgress] = useState<JobProgress | null>(null);

  const openSession = (s: MatchSession) => {
    setSession(s);
    setLabels(initialLabels(s));
    setDirty(false);
    setSaveMsg(null);
    setSelected(s.swings[0]?.index ?? null);
  };

  const analyze = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setProgress({ stage: 'uploading', progress: 0, message: '動画をアップロード中（0%）' });
    try {
      // 1. アップロード（fetch では送信の進み具合が取れないので XMLHttpRequest を使う）
      const fd = new FormData();
      fd.append('video', file);
      fd.append('view', view);
      const started = await new Promise<{ session_id: string }>((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open('POST', `${API_BASE}/form/session`);
        xhr.responseType = 'json';
        xhr.upload.onprogress = e => {
          if (!e.lengthComputable) return;
          const pct = Math.round((e.loaded / e.total) * 100);
          setProgress({ stage: 'uploading', progress: 0, uploadPct: pct, message: `動画をアップロード中（${pct}%）` });
        };
        xhr.onload = () => (xhr.status < 300 ? resolve(xhr.response)
          : reject(new Error(xhr.response?.detail || `HTTP ${xhr.status}`)));
        xhr.onerror = () => reject(new Error('サーバーに接続できませんでした'));
        xhr.send(fd);
      });

      // 2. 解析の進捗を 1 秒ごとに問い合わせる
      const id = started.session_id;
      for (;;) {
        await new Promise(r => setTimeout(r, 1000));
        const res = await fetch(`${API_BASE}/form/session/${id}/progress`);
        const p = await res.json();
        if (!res.ok) throw new Error(p.detail || `HTTP ${res.status}`);
        setProgress(p);
        if (p.status === 'error') throw new Error(p.error || p.message);
        if (p.status === 'done') break;
      }

      // 3. 結果を読み込む
      const res = await fetch(`${API_BASE}/form/session/${id}`);
      const j = await res.json();
      if (!res.ok) throw new Error(j.detail || `HTTP ${res.status}`);
      openSession(j);
      setProgress(null);
    } catch (e) {
      setError(`解析に失敗しました: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setLoading(false);
    }
  };

  const loadById = async () => {
    const id = sessionIdInput.trim();
    if (!id) return;
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/form/session/${encodeURIComponent(id)}`);
      const j = await res.json();
      if (!res.ok) throw new Error(j.detail || `HTTP ${res.status}`);
      openSession(j);
    } catch (e) {
      setError(`セッションを読み込めませんでした: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const loadFromFile = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = ev => {
      try {
        const j = JSON.parse(ev.target?.result as string);
        if (!Array.isArray(j.swings)) throw new Error('session.json ではありません');
        openSession(j);
      } catch (err) {
        setError(`読み込めませんでした: ${err instanceof Error ? err.message : String(err)}`);
      }
    };
    reader.readAsText(f);
  };

  const changeLabel = (index: number, s: StrokeChoice) => {
    setLabels(prev => ({ ...prev, [index]: s }));
    setDirty(true);
    setSaveMsg(null);
  };

  const saveLabels = async () => {
    if (!session) return;
    try {
      const res = await fetch(`${API_BASE}/form/session/${session.session_id}/labels`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ labels: Object.fromEntries(Object.entries(labels).map(([k, v]) => [String(k), v])) }),
      });
      const j = await res.json();
      if (!res.ok) throw new Error(j.detail || `HTTP ${res.status}`);
      setSession(j);
      setDirty(false);
      setSaveMsg('種目の手直しを保存しました。');
    } catch (e) {
      setSaveMsg(`保存に失敗しました: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const rows = useMemo(() => (session ? buildRows(session, labels) : []), [session, labels]);
  const summaries = useMemo(() => summarizeByStroke(rows), [rows]);
  const selectedRow = rows.find(r => r.swing.index === selected) ?? null;

  return (
    <main className="min-h-screen bg-gray-950 text-gray-100 p-6">
      <header className="border-b border-gray-800 pb-4 mb-8 flex justify-between items-center gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-emerald-400">Tennis Motion Analysis - Match Mode</h1>
          <p className="text-sm text-gray-400">1 ポイント〜試合の動画から、一番手前の選手のスイングを切り出してフォームの変化を追跡</p>
        </div>
        <div className="flex gap-2">
          <Link href="/compare" className="bg-purple-600 hover:bg-purple-500 text-white font-medium py-2 px-4 rounded-lg text-sm transition-colors">
            📊 比較画面へ
          </Link>
          <Link href="/" className="bg-gray-800 hover:bg-gray-700 text-gray-200 font-medium py-2 px-4 rounded-lg text-sm transition-colors flex items-center gap-2">
            <ArrowLeft className="w-4 h-4" /> メイン画面へ
          </Link>
        </div>
      </header>

      {/* 入力 */}
      <section className="mb-8 grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-gray-900 border border-gray-800 rounded-xl p-6">
          <h2 className="text-lg font-bold text-emerald-400 mb-3">動画を解析する</h2>
          <div className="border-2 border-dashed border-gray-700 hover:border-emerald-500 rounded-lg p-6 text-center cursor-pointer relative bg-gray-950">
            <input type="file" accept="video/*" onChange={e => setFile(e.target.files?.[0] ?? null)}
              className="absolute inset-0 w-full h-full opacity-0 cursor-pointer" />
            <Upload className="w-8 h-8 mx-auto text-gray-500 mb-2" />
            <p className="text-xs text-gray-400">{file ? file.name : '1 ポイント分（20 秒程度）の動画を選択'}</p>
          </div>
          <div className="mt-4 flex flex-wrap items-center gap-3 text-sm">
            <label className="text-gray-400">撮影位置</label>
            <select value={view} onChange={e => setView(e.target.value)} className="bg-gray-800 border border-gray-700 rounded px-2 py-1">
              {VIEWS.map(v => <option key={v.id} value={v.id}>{v.label}</option>)}
            </select>
            <span className="text-xs text-gray-500">右利きとして解析します</span>
            <button onClick={analyze} disabled={!file || loading}
              className="ml-auto bg-emerald-600 hover:bg-emerald-500 disabled:bg-gray-700 disabled:text-gray-400 text-white font-medium py-2 px-5 rounded-lg flex items-center gap-2">
              {loading ? <><Loader2 className="w-4 h-4 animate-spin" /> 解析中…</> : '解析開始'}
            </button>
          </div>
          {loading && progress && <ProgressBar p={progress} />}
        </div>
        <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
          <h2 className="text-lg font-bold text-gray-300 mb-3">保存済みの結果を開く</h2>
          <div className="flex gap-2">
            <input value={sessionIdInput} onChange={e => setSessionIdInput(e.target.value)} placeholder="セッション ID"
              className="flex-1 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm" />
            <button onClick={loadById} className="bg-gray-700 hover:bg-gray-600 px-3 py-1 rounded text-sm">開く</button>
          </div>
          <p className="text-xs text-gray-500 mt-2">ID は backend/outputs/sessions/ のフォルダ名です。</p>
          <label className="mt-4 block text-xs text-gray-400 cursor-pointer">
            または session.json を選択
            <input type="file" accept=".json" onChange={loadFromFile} className="block mt-1 text-xs" />
          </label>
        </div>
      </section>

      {error && (
        <div className="mb-6 bg-red-950/40 border border-red-800 text-red-300 rounded-lg p-3 text-sm">{error}</div>
      )}

      {session && (
        <>
          <SessionHeader session={session} />

          {/* 種目ごとのまとめ */}
          <section className="mb-6 grid grid-cols-1 md:grid-cols-3 gap-4">
            {summaries.length === 0 && <p className="text-sm text-gray-500">スイングがありません。</p>}
            {summaries.map(s => (
              <div key={s.stroke} className="bg-gray-900 border border-gray-800 rounded-xl p-4">
                <div className="flex items-center gap-2 mb-2">
                  <span className="w-3 h-3 rounded-full" style={{ background: strokeColor(s.stroke) }} />
                  <span className="font-bold">{strokeLabel(s.stroke)}</span>
                  <span className="text-xs text-gray-400">{s.count} 本</span>
                </div>
                <dl className="text-sm grid grid-cols-2 gap-y-1">
                  <dt className="text-gray-400">普段の自分との類似度</dt>
                  <dd className="text-right">{s.meanSimilarity !== null ? `平均 ${s.meanSimilarity.toFixed(0)} 点` : 'テンプレートなし'}</dd>
                  <dt className="text-gray-400">手首の速さ（終盤 ÷ 序盤）</dt>
                  <dd className="text-right">{s.lateVsEarlyWrist !== null ? `${(s.lateVsEarlyWrist * 100).toFixed(0)}%` : '本数不足'}</dd>
                  <dt className="text-gray-400">崩れやすいフェーズ</dt>
                  <dd className="text-right">{s.commonWorstPhase ?? '—'}</dd>
                </dl>
              </div>
            ))}
          </section>

          <Timeline session={session} rows={rows} selected={selected} onSelect={setSelected} />

          <SwingTable rows={rows} selected={selected} onSelect={setSelected} onLabel={changeLabel}
            dirty={dirty} onSave={saveLabels} saveMsg={saveMsg} />

          {selectedRow && <SwingDetail row={selectedRow} />}
        </>
      )}
    </main>
  );
}

interface JobProgress {
  status?: string;
  stage: string;
  progress: number;
  message: string;
  uploadPct?: number;
  elapsed_s?: number;
  eta_s?: number | null;
}

const fmtSec = (s: number) => (s >= 60 ? `${Math.floor(s / 60)} 分 ${Math.round(s % 60)} 秒` : `${Math.round(s)} 秒`);

function ProgressBar({ p }: { p: JobProgress }) {
  const uploading = p.stage === 'uploading';
  const pct = uploading ? (p.uploadPct ?? 0) : Math.round(p.progress * 100);
  return (
    <div className="mt-4">
      <div className="flex justify-between text-xs mb-1">
        <span className="text-gray-300">{uploading ? 'アップロード' : '解析'}：{p.message}</span>
        <span className="text-emerald-300 font-bold">{pct}%</span>
      </div>
      <div className="h-2.5 bg-gray-800 rounded-full overflow-hidden">
        <div className={`h-full transition-all duration-500 ${uploading ? 'bg-sky-500' : 'bg-emerald-500'}`}
          style={{ width: `${pct}%` }} />
      </div>
      {!uploading && (
        <p className="text-xs text-gray-500 mt-1">
          経過 {fmtSec(p.elapsed_s ?? 0)}
          {typeof p.eta_s === 'number' ? ` ／ 残り 約 ${fmtSec(p.eta_s)}` : ' ／ 残り時間を計算中…'}
          {'　'}（骨格の抽出が全体の大半を占めます）
        </p>
      )}
    </div>
  );
}

function SessionHeader({ session }: { session: MatchSession }) {
  const view = VIEWS.find(v => v.id === session.view)?.label ?? session.view;
  return (
    <section className="mb-6 bg-gray-900 border border-gray-800 rounded-xl p-4">
      <div className="flex flex-wrap gap-x-6 gap-y-1 text-sm">
        <span><span className="text-gray-400">動画:</span> {session.source_video}（{session.video.duration.toFixed(1)} 秒）</span>
        <span><span className="text-gray-400">撮影位置:</span> {view}</span>
        <span><span className="text-gray-400">検出したスイング:</span> {session.swings.length} 本</span>
        <span><span className="text-gray-400">人物を検出できたフレーム:</span> {(session.detection.detected_ratio * 100).toFixed(0)}%</span>
        <span><span className="text-gray-400">セッション ID:</span> <code className="text-emerald-300">{session.session_id}</code></span>
        {session.source_url && (
          <a href={abs(session.source_url)!} target="_blank" rel="noreferrer" className="text-emerald-400 underline">元の動画</a>
        )}
      </div>
      {session.warnings.length > 0 && (
        <ul className="mt-3 space-y-1">
          {session.warnings.map((w, i) => (
            <li key={i} className="text-xs text-amber-300 flex gap-1"><TriangleAlert className="w-4 h-4 shrink-0" />{w}</li>
          ))}
        </ul>
      )}
    </section>
  );
}

function Timeline({ session, rows, selected, onSelect }: {
  session: MatchSession; rows: SwingRow[]; selected: number | null; onSelect: (i: number) => void;
}) {
  const strokes = Array.from(new Set(rows.map(r => r.stroke))).filter(s => s !== 'exclude') as Stroke[];
  const points = (s: Stroke, y: (r: SwingRow) => number | null) =>
    rows.filter(r => r.stroke === s).map(r => ({ t: r.swing.impact_time, y: y(r), index: r.swing.index }))
      .filter(p => p.y !== null);
  const click = (p: unknown) => {
    const idx = (p as { payload?: { index?: number } })?.payload?.index;
    if (typeof idx === 'number') onSelect(idx);
  };
  const xDomain: [number, number] = [0, Math.ceil(session.video.duration)];
  const areas = rows.map(r => (
    <ReferenceArea key={r.swing.index} x1={r.swing.start_time} x2={r.swing.end_time} yAxisId="left"
      fill={r.stroke === 'exclude' ? '#374151' : strokeColor(r.stroke)}
      fillOpacity={r.swing.index === selected ? 0.25 : 0.07} />
  ));

  return (
    <section className="mb-6 bg-gray-900 border border-gray-800 rounded-xl p-4">
      <h2 className="font-bold mb-1 flex items-center gap-2"><Activity className="w-4 h-4 text-emerald-400" /> タイムライン</h2>
      <p className="text-xs text-gray-400 mb-3">点をクリックするとそのスイングを下に表示します。色の帯は切り出した区間です。</p>

      <h3 className="text-sm text-gray-300 mb-1">(a) 普段の自分との類似度（0〜100 点）と手首の速さ</h3>
      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
            <CartesianGrid stroke="#1f2937" />
            <XAxis type="number" dataKey="t" domain={xDomain} unit="s" stroke="#6b7280" fontSize={11} allowDuplicatedCategory={false} />
            <YAxis yAxisId="left" domain={[0, 100]} stroke="#6b7280" fontSize={11} />
            <YAxis yAxisId="right" orientation="right" stroke="#4b5563" fontSize={11} />
            <Tooltip contentStyle={{ background: '#111827', border: '1px solid #374151', fontSize: 12 }} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            {areas}
            <Line yAxisId="right" data={session.wrist_trace} dataKey="wrist_speed" name="手首の速さ（体幹長/秒）"
              stroke="#4b5563" dot={false} strokeWidth={1} isAnimationActive={false} />
            {strokes.map(s => (
              <Scatter key={s} yAxisId="left" name={`${strokeLabel(s)}の類似度`} fill={strokeColor(s)}
                data={points(s, r => r.analysis?.overall_similarity ?? null)} dataKey="y" onClick={click} cursor="pointer" />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      <h3 className="text-sm text-gray-300 mt-4 mb-1">(b) 試合の序盤と比べた手首の速さ（100% = 序盤と同じ）</h3>
      <div className="h-48">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
            <CartesianGrid stroke="#1f2937" />
            <XAxis type="number" dataKey="t" domain={xDomain} unit="s" stroke="#6b7280" fontSize={11} allowDuplicatedCategory={false} />
            <YAxis yAxisId="left" unit="%" stroke="#6b7280" fontSize={11} domain={['auto', 'auto']} />
            <Tooltip contentStyle={{ background: '#111827', border: '1px solid #374151', fontSize: 12 }} />
            <ReferenceLine yAxisId="left" y={100} stroke="#9ca3af" strokeDasharray="4 4" />
            {strokes.map(s => (
              <Scatter key={s} yAxisId="left" name={strokeLabel(s)} fill={strokeColor(s)} line={{ stroke: strokeColor(s) }}
                data={points(s, r => (r.wristVsEarly !== null ? Math.round(r.wristVsEarly * 100) : null))}
                dataKey="y" onClick={click} cursor="pointer" />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}

function SwingTable({ rows, selected, onSelect, onLabel, dirty, onSave, saveMsg }: {
  rows: SwingRow[]; selected: number | null; onSelect: (i: number) => void;
  onLabel: (i: number, s: StrokeChoice) => void; dirty: boolean; onSave: () => void; saveMsg: string | null;
}) {
  return (
    <section className="mb-6 bg-gray-900 border border-gray-800 rounded-xl p-4 overflow-x-auto">
      <div className="flex items-center gap-3 mb-3">
        <h2 className="font-bold flex items-center gap-2"><ListChecks className="w-4 h-4 text-emerald-400" /> スイング一覧</h2>
        <span className="text-xs text-gray-400">種目が違うときは選び直してください（「要確認」は自動判別の確信度が低いもの）</span>
        <button onClick={onSave} disabled={!dirty}
          className="ml-auto bg-emerald-700 hover:bg-emerald-600 disabled:bg-gray-800 disabled:text-gray-500 text-white text-xs py-1.5 px-3 rounded flex items-center gap-1">
          <Save className="w-3 h-3" /> 手直しを保存
        </button>
      </div>
      {saveMsg && <p className="text-xs text-emerald-300 mb-2">{saveMsg}</p>}
      <table className="w-full text-sm">
        <thead className="text-xs text-gray-400 border-b border-gray-800">
          <tr>
            <th className="text-left py-2">#</th>
            <th className="text-left">時刻</th>
            <th className="text-left">種目</th>
            <th className="text-left">自動判別</th>
            <th className="text-right">類似度</th>
            <th className="text-right">速さ（普段比）</th>
            <th className="text-right">手首（序盤比）</th>
            <th className="text-left pl-4">最も崩れたフェーズ</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(r => {
            const sw = r.swing;
            const worst = r.analysis?.phases.find(p => p.name === r.analysis?.worst_phase)?.label;
            return (
              <tr key={sw.index} onClick={() => onSelect(sw.index)}
                className={`border-b border-gray-800/60 cursor-pointer ${sw.index === selected ? 'bg-emerald-950/40' : 'hover:bg-gray-800/40'}`}>
                <td className="py-2">{sw.index}</td>
                <td>{sw.impact_time.toFixed(1)} s</td>
                <td onClick={e => e.stopPropagation()}>
                  <select value={r.stroke} onChange={e => onLabel(sw.index, e.target.value as StrokeChoice)}
                    className="bg-gray-800 border border-gray-700 rounded px-1 py-0.5 text-xs" style={{ color: strokeColor(r.stroke) }}>
                    {STROKE_OPTIONS.map(o => <option key={o.id} value={o.id}>{o.label}</option>)}
                  </select>
                </td>
                <td className="text-xs">
                  {strokeLabel(sw.stroke_auto)} {(sw.confidence * 100).toFixed(0)}%
                  {sw.needs_review && <span className="ml-1 px-1.5 py-0.5 rounded bg-amber-900/60 text-amber-300">要確認</span>}
                </td>
                <td className="text-right">{r.analysis ? r.analysis.overall_similarity.toFixed(0) : '—'}</td>
                <td className="text-right">{r.analysis ? `${(r.analysis.speed_index * 100).toFixed(0)}%` : '—'}</td>
                <td className="text-right">
                  {r.isBaseline ? <span className="text-xs text-gray-500">序盤（基準）</span>
                    : r.wristVsEarly !== null ? `${(r.wristVsEarly * 100).toFixed(0)}%` : '—'}
                </td>
                <td className="pl-4 text-xs">{worst ?? (r.stroke === 'backhand' ? 'テンプレートなし' : '—')}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}

function SwingDetail({ row }: { row: SwingRow }) {
  const sw = row.swing;
  const a = row.analysis;
  const color = row.stroke === 'exclude' ? '#9ca3af' : strokeColor(row.stroke);
  const name = `swing_${String(sw.index).padStart(2, '0')}`;
  return (
    <section className="mb-6 bg-gray-900 border border-gray-800 rounded-xl p-4">
      <div className="flex flex-wrap items-center gap-3 mb-3">
        <h2 className="font-bold">スイング {sw.index}</h2>
        <span className="text-sm" style={{ color }}>{strokeLabel(row.stroke)}</span>
        <span className="text-xs text-gray-400">{sw.start_time.toFixed(1)}〜{sw.end_time.toFixed(1)} 秒（インパクト {sw.impact_time.toFixed(2)} 秒）</span>
        <div className="ml-auto flex gap-2">
          {sw.clip_url && (
            <button onClick={() => downloadAs(abs(sw.clip_url)!, `${name}.mp4`)}
              className="bg-gray-800 hover:bg-gray-700 text-xs py-1.5 px-3 rounded flex items-center gap-1"><Film className="w-3 h-3" /> mp4</button>
          )}
          <button onClick={() => downloadAs(abs(sw.json_url)!, `${name}.json`)}
            className="bg-gray-800 hover:bg-gray-700 text-xs py-1.5 px-3 rounded flex items-center gap-1"><FileJson className="w-3 h-3" /> JSON（比較画面で読めます）</button>
        </div>
      </div>
      <p className="text-xs text-gray-500 mb-3">自動判別の根拠: {sw.reason}</p>

      <SkeletonPlayer clipUrl={abs(sw.clip_url)} jsonUrl={abs(sw.json_url)!}
        impactClipTime={sw.impact_time - sw.start_time} accent={color} />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mt-4">
        <div>
          <h3 className="text-sm font-bold text-gray-300 mb-2">(a) 普段の自分との比較</h3>
          {row.stroke === 'exclude' ? (
            <p className="text-xs text-gray-500">除外したスイングです。</p>
          ) : !a ? (
            <p className="text-xs text-gray-500">
              {row.stroke === 'backhand' ? 'バックハンドのテンプレートがまだ無いため、比較できません（(b) の序盤との比較は使えます）。'
                : `解析できませんでした${row.analysisError ? `（${row.analysisError}）` : ''}。`}
            </p>
          ) : (
            <>
              <ul className="text-sm space-y-1 mb-3">
                {a.summary.map((m, i) => <li key={i} className={i === 0 ? 'font-bold' : 'text-gray-300'}>{m}</li>)}
              </ul>
              <table className="w-full text-xs">
                <thead className="text-gray-400 border-b border-gray-800">
                  <tr><th className="text-left py-1">フェーズ</th><th className="text-right">類似度</th><th className="text-right">時間（普段）</th></tr>
                </thead>
                <tbody>
                  {a.phases.map(p => (
                    <tr key={p.name} className={`border-b border-gray-800/60 ${p.name === a.worst_phase ? 'text-amber-300' : ''}`}>
                      <td className="py-1">{p.label}</td>
                      <td className="text-right">{p.similarity.toFixed(0)}</td>
                      <td className="text-right">{p.tempo.duration_s.toFixed(2)} s（{p.tempo.template_s.toFixed(2)} s）</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="text-xs text-gray-500 mt-2">
                テンプレート: {a.template.view} / {a.template.variant}（{a.template.n_clips} 本）。
                {a.warnings.length > 0 && ` 注意: ${a.warnings.join(' ')}`}
              </p>
            </>
          )}
        </div>
        <div>
          <h3 className="text-sm font-bold text-gray-300 mb-2">(b) 試合の序盤との比較</h3>
          {row.isBaseline ? (
            <p className="text-xs text-gray-500">このスイングは序盤（比べる基準）に含まれています。</p>
          ) : row.vsEarly.length === 0 ? (
            <p className="text-xs text-gray-500">同じ種目のスイングが 2 本以上あると比べられます。</p>
          ) : (
            <table className="w-full text-xs">
              <thead className="text-gray-400 border-b border-gray-800">
                <tr><th className="text-left py-1">項目</th><th className="text-right">このスイング</th><th className="text-right">序盤</th><th className="text-right">変化</th></tr>
              </thead>
              <tbody>
                {row.vsEarly.map(c => (
                  <tr key={c.key} className="border-b border-gray-800/60">
                    <td className="py-1">{c.label}</td>
                    <td className="text-right">{c.value.toFixed(c.unit === 'deg' || c.unit === 'deg/s' ? 0 : 2)}</td>
                    <td className="text-right text-gray-400">{c.baseline.toFixed(c.unit === 'deg' || c.unit === 'deg/s' ? 0 : 2)}</td>
                    <td className={`text-right ${isNotable(c) ? (c.kind === 'speed' && c.change < 1 ? 'text-amber-300' : 'text-sky-300') : 'text-gray-400'}`}>
                      {fmtChange(c)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </section>
  );
}
