'use client';

import React, { useState, ChangeEvent, useEffect, useRef } from 'react';
import Link from 'next/link';
import { Upload, ArrowLeft, BarChart2, Box, Zap, Activity, CheckCircle2, Play, Sparkles, TriangleAlert, Lightbulb } from 'lucide-react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
  ReferenceArea
} from 'recharts';
import { compareServes, alignedWristSeries, partSentence, type CoachReport } from '../../lib/coach';

type StrokeType = 'serve' | 'forehand' | 'backhand';
const STROKES: { id: StrokeType; label: string; supported: boolean }[] = [
  { id: 'serve', label: 'サーブ', supported: true },
  { id: 'forehand', label: 'フォアハンド', supported: false },
  { id: 'backhand', label: 'バックハンド', supported: false },
];

const POSE_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [27, 29], [28, 30], [29, 31], [30, 32]
];

function calculate3DAngle(
  p1: { x: number; y: number; z: number },
  p2: { x: number; y: number; z: number },
  p3: { x: number; y: number; z: number }
): number {
  const v1 = new THREE.Vector3(p1.x - p2.x, p1.y - p2.y, p1.z - p2.z);
  const v2 = new THREE.Vector3(p3.x - p2.x, p3.y - p2.y, p3.z - p2.z);
  const angleRad = v1.angleTo(v2);
  return Math.round(((angleRad * 180) / Math.PI) * 10) / 10;
}

export default function ComparePage() {
  // ファイル＆データ状態
  const [fileA, setFileA] = useState<File | null>(null);
  const [fileB, setFileB] = useState<File | null>(null);
  const [dataA, setDataA] = useState<any>(null);
  const [dataB, setDataB] = useState<any>(null);

  // 比較実行フラグ
  const [isComparing, setIsComparing] = useState(false);

  // タブ管理
  const [activeTab, setActiveTab] = useState<'velocity' | 'angle'>('velocity');

  // 時系列グラフデータ
  const [velocityTimeSeries, setVelocityTimeSeries] = useState<any[]>([]);
  const [angleTimeSeries, setAngleTimeSeries] = useState<any[]>([]);

  // 再生制御
  const [currentFrame, setCurrentFrame] = useState<number>(1);

  // AIコーチ（対象① = 自分、対象② = お手本）
  const [stroke, setStroke] = useState<StrokeType>('serve');
  const [coachReport, setCoachReport] = useState<CoachReport | null>(null);
  const [coachError, setCoachError] = useState<string | null>(null);

  // Three.js 参照
  const canvasRef = useRef<HTMLDivElement>(null);
  const animationRef = useRef<number | null>(null);

  // JSON読み込み処理
  const handleJsonUpload = (e: ChangeEvent<HTMLInputElement>, target: 'A' | 'B') => {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const json = JSON.parse(event.target?.result as string);
        if (target === 'A') {
          setFileA(file);
          setDataA(json);
        } else {
          setFileB(file);
          setDataB(json);
        }
      } catch (err) {
        alert('JSONファイルの読み込みに失敗しました。正しいフォーマットか確認してください。');
      }
    };
    reader.readAsText(file);
  };

  // 「比較開始」ボタン押下時のロジック
  const handleStartComparison = () => {
    if (!dataA || !dataB) return;

    // 1. グラフ用データの構築 (フレームごとにデータAとデータBのラケット速度・関節角度をマージ)
    const maxFrames = Math.max(dataA.frames?.length || 0, dataB.frames?.length || 0);
    const vSeries: any[] = [];
    const aSeries: any[] = [];

    for (let idx = 0; idx < maxFrames; idx++) {
      const frameA = dataA.frames?.[idx];
      const frameB = dataB.frames?.[idx];

      const kpMapA: any = {};
      if (frameA?.skeletons?.[0]) {
        frameA.skeletons[0].keypoints.forEach((kp: any) => {
          kpMapA[kp.id] = { ...kp.rel_coord, velocity: kp.velocity ?? 0, vis: kp.visibility ?? 0 };
        });
      }

      const kpMapB: any = {};
      if (frameB?.skeletons?.[0]) {
        frameB.skeletons[0].keypoints.forEach((kp: any) => {
          kpMapB[kp.id] = { ...kp.rel_coord, velocity: kp.velocity ?? 0, vis: kp.visibility ?? 0 };
        });
      }

      // 速度比較（ラケット ID:99）。未検出フレーム (visibility=0) は手首位置の代用値なので除外
      const racketSpeed = (m: any) =>
        m[99] && m[99].vis > 0 ? Math.round(m[99].velocity * 100) / 100 : null;
      vSeries.push({
        frame: idx + 1,
        racketSpeedA: racketSpeed(kpMapA),
        racketSpeedB: racketSpeed(kpMapB),
      });

      // 角度比較（右肘角度）
      let elbowA = null;
      if (kpMapA[12] && kpMapA[14] && kpMapA[16]) {
        elbowA = calculate3DAngle(kpMapA[12], kpMapA[14], kpMapA[16]);
      }
      let elbowB = null;
      if (kpMapB[12] && kpMapB[14] && kpMapB[16]) {
        elbowB = calculate3DAngle(kpMapB[12], kpMapB[14], kpMapB[16]);
      }

      aSeries.push({
        frame: idx + 1,
        elbowAngleA: elbowA,
        elbowAngleB: elbowB,
      });
    }

    setVelocityTimeSeries(vSeries);
    setAngleTimeSeries(aSeries);
    setIsComparing(true);
    runCoach(stroke);
  };

  // AIコーチの判定（速度の特徴量によるルールベース）
  const runCoach = (target: StrokeType) => {
    setCoachReport(null);
    setCoachError(null);
    if (!dataA || !dataB || target !== 'serve') return;
    try {
      setCoachReport(compareServes(dataA, dataB));
    } catch (err) {
      setCoachError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStrokeChange = (target: StrokeType) => {
    setStroke(target);
    runCoach(target);
  };

  // 3D 重ね合わせアニメーション (Three.js)
  useEffect(() => {
    if (!isComparing || !canvasRef.current || !dataA || !dataB) return;

    const width = canvasRef.current.clientWidth;
    const height = canvasRef.current.clientHeight;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x020617);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 50);
    camera.position.set(0, 1.5, 5.0);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    canvasRef.current.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 1.0, 0);

    scene.add(new THREE.AmbientLight(0xffffff, 0.8));
    const grid = new THREE.GridHelper(4, 20, 0x334155, 0x1e293b);
    scene.add(grid);

    // GroupA (対象① - 青系) / GroupB (対象② - 緑系)
    const groupA = new THREE.Group();
    const groupB = new THREE.Group();
    scene.add(groupA);
    scene.add(groupB);

    let currentFrameIdx = 0;
    let lastTime = performance.now();

    const animate = () => {
      animationRef.current = requestAnimationFrame(animate);

      const fps = dataA.metadata?.fps || 30;
      const now = performance.now();

      if (now - lastTime >= 1000 / fps) {
        setCurrentFrame(currentFrameIdx + 1);

        // --- Group A 描画 ---
        while (groupA.children.length > 0) groupA.remove(groupA.children[0]);
        const frameA = dataA.frames?.[currentFrameIdx];
        if (frameA?.skeletons?.[0]) {
          const kpMapA: any = {};
          frameA.skeletons[0].keypoints.forEach((kp: any) => {
            kpMapA[kp.id] = kp.rel_coord;
            // 関節点 (青)
            const mesh = new THREE.Mesh(
              new THREE.SphereGeometry(0.025, 8, 8),
              new THREE.MeshBasicMaterial({ color: 0x3b82f6 })
            );
            mesh.position.set(kp.rel_coord.x, kp.rel_coord.y, kp.rel_coord.z);
            groupA.add(mesh);
          });
          // ボーン結線
          const lineMatA = new THREE.LineBasicMaterial({ color: 0x60a5fa, linewidth: 2 });
          POSE_CONNECTIONS.forEach(([s, e]) => {
            if (kpMapA[s] && kpMapA[e]) {
              const geom = new THREE.BufferGeometry().setFromPoints([
                new THREE.Vector3(kpMapA[s].x, kpMapA[s].y, kpMapA[s].z),
                new THREE.Vector3(kpMapA[e].x, kpMapA[e].y, kpMapA[e].z)
              ]);
              groupA.add(new THREE.Line(geom, lineMatA));
            }
          });
        }

        // --- Group B 描画 ---
        while (groupB.children.length > 0) groupB.remove(groupB.children[0]);
        const frameB = dataB.frames?.[currentFrameIdx];
        if (frameB?.skeletons?.[0]) {
          const kpMapB: any = {};
          frameB.skeletons[0].keypoints.forEach((kp: any) => {
            kpMapB[kp.id] = kp.rel_coord;
            // 関節点 (緑)
            const mesh = new THREE.Mesh(
              new THREE.SphereGeometry(0.025, 8, 8),
              new THREE.MeshBasicMaterial({ color: 0x10b981 })
            );
            mesh.position.set(kp.rel_coord.x, kp.rel_coord.y, kp.rel_coord.z);
            groupB.add(mesh);
          });
          // ボーン結線
          const lineMatB = new THREE.LineBasicMaterial({ color: 0x34d399, linewidth: 2 });
          POSE_CONNECTIONS.forEach(([s, e]) => {
            if (kpMapB[s] && kpMapB[e]) {
              const geom = new THREE.BufferGeometry().setFromPoints([
                new THREE.Vector3(kpMapB[s].x, kpMapB[s].y, kpMapB[s].z),
                new THREE.Vector3(kpMapB[e].x, kpMapB[e].y, kpMapB[e].z)
              ]);
              groupB.add(new THREE.Line(geom, lineMatB));
            }
          });
        }

        const maxLen = Math.max(dataA.frames?.length || 0, dataB.frames?.length || 0);
        currentFrameIdx = (currentFrameIdx + 1) % (maxLen || 1);
        lastTime = now;
      }

      controls.update();
      renderer.render(scene, camera);
    };

    animate();

    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
      if (canvasRef.current) {
        renderer.dispose();
        canvasRef.current.innerHTML = '';
      }
    };
  }, [isComparing, dataA, dataB]);

  return (
    <main className="min-h-screen bg-gray-950 text-gray-100 p-6">
      {/* ヘッダー */}
      <header className="border-b border-gray-800 pb-4 mb-8 flex justify-between items-center">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-purple-400">Tennis Motion Analysis - Compare Mode</h1>
          <p className="text-sm text-gray-400">2つの動作解析（JSON）データを読み込み、フォームや速度伝達を比較分析</p>
        </div>
        <div className="flex gap-2">
        <Link 
          href="/match" 
          className="bg-emerald-600 hover:bg-emerald-500 text-white font-medium py-2 px-4 rounded-lg text-sm transition-colors flex items-center gap-2"
        >
          🎾 試合分析画面へ
        </Link>
        <Link 
          href="/" 
          className="bg-gray-800 hover:bg-gray-700 text-gray-200 font-medium py-2 px-4 rounded-lg text-sm transition-colors flex items-center gap-2"
        >
          <ArrowLeft className="w-4 h-4" /> メイン画面へ戻る
        </Link>
        </div>
      </header>

      {/* ファイルアップロードエリア（対象① vs 対象②） */}
      <section className="mb-8 grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* 対象① (左) */}
        <div className="bg-gray-900 border border-blue-900/50 rounded-xl p-6">
          <h2 className="text-lg font-bold text-blue-400 mb-3 flex items-center gap-2">
            <span className="w-3 h-3 rounded-full bg-blue-500 inline-block"></span> 対象①（自分）
          </h2>
          <div className="border-2 border-dashed border-gray-700 hover:border-blue-500 rounded-lg p-6 text-center cursor-pointer relative bg-gray-950">
            <input 
              type="file" 
              accept=".json" 
              onChange={(e) => handleJsonUpload(e, 'A')}
              className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
            />
            <Upload className="w-8 h-8 mx-auto text-gray-500 mb-2" />
            <p className="text-xs text-gray-400">
              {fileA ? fileA.name : "解析済み JSON ファイルを選択 (Target A)"}
            </p>
          </div>
          {dataA && (
            <div className="mt-3 text-xs text-blue-400 flex items-center gap-1">
              <CheckCircle2 className="w-4 h-4" /> 読み込み完了 ({dataA.frames?.length || 0} frames)
            </div>
          )}
        </div>

        {/* 対象② (右) */}
        <div className="bg-gray-900 border border-emerald-900/50 rounded-xl p-6">
          <h2 className="text-lg font-bold text-emerald-400 mb-3 flex items-center gap-2">
            <span className="w-3 h-3 rounded-full bg-emerald-500 inline-block"></span> 対象②（お手本 / プロなど）
          </h2>
          <div className="border-2 border-dashed border-gray-700 hover:border-emerald-500 rounded-lg p-6 text-center cursor-pointer relative bg-gray-950">
            <input 
              type="file" 
              accept=".json" 
              onChange={(e) => handleJsonUpload(e, 'B')}
              className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
            />
            <Upload className="w-8 h-8 mx-auto text-gray-500 mb-2" />
            <p className="text-xs text-gray-400">
              {fileB ? fileB.name : "解析済み JSON ファイルを選択 (Target B)"}
            </p>
          </div>
          {dataB && (
            <div className="mt-3 text-xs text-emerald-400 flex items-center gap-1">
              <CheckCircle2 className="w-4 h-4" /> 読み込み完了 ({dataB.frames?.length || 0} frames)
            </div>
          )}
        </div>
      </section>

      {/* 真ん中の比較開始ボタン */}
      <div className="text-center mb-8">
        <button
          onClick={handleStartComparison}
          disabled={!dataA || !dataB}
          className="bg-gradient-to-r from-blue-600 to-emerald-600 hover:from-blue-500 hover:to-emerald-500 disabled:from-gray-800 disabled:to-gray-800 disabled:text-gray-600 text-white font-bold py-3 px-10 rounded-xl transition-all shadow-lg flex items-center gap-2 mx-auto text-base"
        >
          <Play className="w-5 h-5 fill-current" /> 2つのスイングデータを比較開始
        </button>
      </div>

      {/* 比較結果表示エリア */}
      {isComparing && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* 左側：3D 骨格重ね合わせシミュレータ */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
            <h2 className="text-lg font-semibold flex items-center gap-2 mb-3">
              <Box className="w-5 h-5 text-purple-400" /> 3D 骨格重ね合わせ（Overlay）
            </h2>
            <div className="flex gap-4 mb-2 text-xs">
              <span className="flex items-center gap-1 text-blue-400 font-semibold">● 対象① (青)</span>
              <span className="flex items-center gap-1 text-emerald-400 font-semibold">● 対象② (緑)</span>
            </div>
            <div 
              ref={canvasRef} 
              className="h-[480px] bg-gray-950 rounded-lg border border-gray-800 overflow-hidden relative"
            />
          </div>

          {/* 右側：時系列比較グラフ */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 flex flex-col justify-between">
            <div>
              <div className="flex items-center gap-2 bg-gray-950 p-1 rounded-lg border border-gray-800 mb-4">
                <button
                  onClick={() => setActiveTab('velocity')}
                  className={`px-3 py-1.5 rounded-md text-xs font-semibold flex items-center gap-1.5 transition-all ${
                    activeTab === 'velocity' ? 'bg-orange-500 text-white' : 'text-gray-400 hover:text-gray-200'
                  }`}
                >
                  <Zap className="w-3.5 h-3.5" /> ラケット速度比較
                </button>
                <button
                  onClick={() => setActiveTab('angle')}
                  className={`px-3 py-1.5 rounded-md text-xs font-semibold flex items-center gap-1.5 transition-all ${
                    activeTab === 'angle' ? 'bg-blue-600 text-white' : 'text-gray-400 hover:text-gray-200'
                  }`}
                >
                  <Activity className="w-3.5 h-3.5" /> 肘関節角度比較
                </button>
              </div>

              {/* 速度比較グラフ */}
              {activeTab === 'velocity' && (
                <div className="space-y-2">
                  <h3 className="text-xs font-semibold text-gray-300 flex items-center gap-1">
                    <BarChart2 className="w-4 h-4 text-orange-400" /> ラケットヘッド速度比較 (m/s)
                  </h3>
                  <div className="h-[420px] bg-gray-950 rounded-lg border border-gray-800 p-3">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={velocityTimeSeries} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="frame" stroke="#64748b" fontSize={11} />
                        <YAxis stroke="#64748b" fontSize={11} />
                        <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px' }} />
                        <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                        <ReferenceLine x={currentFrame} stroke="#ef4444" strokeWidth={2} strokeDasharray="3 3" />
                        <Line type="monotone" dataKey="racketSpeedA" name="対象① (青)" stroke="#3b82f6" strokeWidth={2.5} dot={false} />
                        <Line type="monotone" dataKey="racketSpeedB" name="対象② (緑)" stroke="#10b981" strokeWidth={2.5} dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* 角度比較グラフ */}
              {activeTab === 'angle' && (
                <div className="space-y-2">
                  <h3 className="text-xs font-semibold text-gray-300 flex items-center gap-1">
                    <Activity className="w-4 h-4 text-blue-400" /> 右肘角度推移比較 (°)
                  </h3>
                  <div className="h-[420px] bg-gray-950 rounded-lg border border-gray-800 p-3">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={angleTimeSeries} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="frame" stroke="#64748b" fontSize={11} />
                        <YAxis stroke="#64748b" domain={[0, 180]} fontSize={11} />
                        <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px' }} />
                        <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                        <ReferenceLine x={currentFrame} stroke="#ef4444" strokeWidth={2} strokeDasharray="3 3" />
                        <Line type="monotone" dataKey="elbowAngleA" name="対象① 右肘 (青)" stroke="#3b82f6" strokeWidth={2.5} dot={false} />
                        <Line type="monotone" dataKey="elbowAngleB" name="対象② 右肘 (緑)" stroke="#10b981" strokeWidth={2.5} dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* AIコーチ（対象① = 自分 / 対象② = お手本） */}
      {isComparing && (
        <CoachPanel
          stroke={stroke}
          onStrokeChange={handleStrokeChange}
          report={coachReport}
          error={coachError}
        />
      )}
    </main>
  );
}

const PHASE_STYLE: Record<string, string> = {
  '加速': 'bg-orange-500/15 text-orange-300 border-orange-500/40',
  'インパクト': 'bg-red-500/15 text-red-300 border-red-500/40',
  'フォロースルー': 'bg-sky-500/15 text-sky-300 border-sky-500/40',
};

function CoachPanel({
  stroke, onStrokeChange, report, error,
}: {
  stroke: StrokeType;
  onStrokeChange: (s: StrokeType) => void;
  report: CoachReport | null;
  error: string | null;
}) {
  const supported = STROKES.find((s) => s.id === stroke)?.supported;
  const chartData = report ? alignedWristSeries(report) : [];
  const rel = (r: CoachReport['user']) => ({
    accel: +(r.accelStartTime - r.impactTime).toFixed(3),
    follow: +(r.followEndTime - r.impactTime).toFixed(3),
  });

  return (
    <section className="mt-6 bg-gray-900 border border-purple-900/50 rounded-xl p-6">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
        <div>
          <h2 className="text-lg font-bold text-purple-300 flex items-center gap-2">
            <Sparkles className="w-5 h-5" /> AIコーチ（部位ごとの速さ・タイミングの比較）
          </h2>
          <p className="text-xs text-gray-400 mt-1">
            対象①（自分）を対象②（お手本）と比べ、改善ポイントを局面ごとに上位 3 件まで表示します。
          </p>
        </div>
        <div className="flex items-center gap-1 bg-gray-950 p-1 rounded-lg border border-gray-800">
          {STROKES.map((s) => (
            <button
              key={s.id}
              onClick={() => onStrokeChange(s.id)}
              className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all ${
                stroke === s.id ? 'bg-purple-600 text-white' : 'text-gray-400 hover:text-gray-200'
              }`}
            >
              {s.label}{!s.supported && '（未対応）'}
            </button>
          ))}
        </div>
      </div>

      {!supported && (
        <p className="text-sm text-gray-400 bg-gray-950 border border-gray-800 rounded-lg p-4">
          {STROKES.find((s) => s.id === stroke)?.label}の判定は準備中です。現在はサーブのみ対応しています。
        </p>
      )}

      {supported && error && (
        <p className="text-sm text-red-300 bg-red-950/40 border border-red-900 rounded-lg p-4">
          判定できませんでした：{error}
        </p>
      )}

      {supported && report && (
        <div className="space-y-6">
          {report.warnings.length > 0 && (
            <div className="space-y-1">
              {report.warnings.map((w) => (
                <p key={w} className="text-xs text-amber-300 bg-amber-950/30 border border-amber-900/60 rounded-md px-3 py-2 flex items-start gap-2">
                  <TriangleAlert className="w-4 h-4 shrink-0 mt-px" /> {w}
                </p>
              ))}
            </div>
          )}

          {/* 改善ポイント（上位 3 件） */}
          <div>
            <h3 className="text-sm font-semibold text-gray-200 mb-3 flex items-center gap-2">
              <Lightbulb className="w-4 h-4 text-yellow-300" /> 改善ポイント
            </h3>
            {report.top.length === 0 ? (
              <p className="text-sm text-emerald-300 bg-emerald-950/30 border border-emerald-900/60 rounded-lg p-4">
                お手本との間に、測定のブレを超える大きな差は見つかりませんでした。良いスイングです。
              </p>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {report.top.map((f, i) => (
                  <div key={f.id} className="bg-gray-950 border border-gray-800 rounded-lg p-4 flex flex-col gap-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-purple-300">#{i + 1} {f.label}</span>
                      <span className={`text-[10px] px-2 py-0.5 rounded-full border ${PHASE_STYLE[f.phase]}`}>{f.phase}</span>
                    </div>
                    <p className="text-sm text-gray-200 leading-relaxed">{f.message}</p>
                    <p className="text-[11px] text-gray-500 mt-auto">
                      自分 {f.userText} ／ お手本 {f.refText}（差 {f.diffText}・ブレの {f.z.toFixed(1)} 倍）
                      {f.confidence === 'medium' && '・参考値'}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* 部位ごとの速さ（お手本比） */}
          <div>
            <h3 className="text-sm font-semibold text-gray-200 mb-3 flex items-center gap-2">
              <Zap className="w-4 h-4 text-orange-400" /> 部位ごとの速さ（お手本比）
            </h3>
            <ul className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {report.features.filter((f) => f.part).map((f) => {
                const tone = !f.significant
                  ? 'text-gray-300 border-gray-800'
                  : f.diff < 0
                    ? 'text-amber-200 border-amber-900/60 bg-amber-950/20'
                    : 'text-emerald-200 border-emerald-900/60 bg-emerald-950/20';
                return (
                  <li key={f.id} className={`text-sm border rounded-lg px-4 py-2.5 flex items-center justify-between gap-3 ${tone}`}>
                    <span>{partSentence(f)}</span>
                    {f.confidence === 'medium' && <span className="text-[10px] text-gray-500 shrink-0">参考値</span>}
                  </li>
                );
              })}
            </ul>
            <p className="text-[11px] text-gray-500 mt-2">
              各部位の最高速をお手本と比べた増減です。上腕・前腕の振りは、それぞれ肩・肘に対する相対的な速さで、
              手首の速さがどの部位で失われているかを表します。差が測定のブレ（2σ）か 10% より小さいものは「同程度」としています。
            </p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* インパクト基準で揃えた手首速度 */}
            <div>
              <h3 className="text-xs font-semibold text-gray-300 mb-2 flex items-center gap-1">
                <BarChart2 className="w-4 h-4 text-orange-400" /> 手首の速度（インパクトを 0 秒に揃えて比較）
              </h3>
              <div className="h-[320px] bg-gray-950 rounded-lg border border-gray-800 p-3">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis
                      dataKey="t" type="number" domain={[-1.2, 0.8]} allowDataOverflow
                      stroke="#64748b" fontSize={11} tickFormatter={(v: number) => `${v}s`}
                    />
                    <YAxis stroke="#64748b" fontSize={11} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px' }}
                      labelFormatter={(v) => `インパクトから ${v} 秒`}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                    <ReferenceArea x1={rel(report.user).accel} x2={0} fill="#f97316" fillOpacity={0.12} />
                    <ReferenceArea x1={0} x2={rel(report.user).follow} fill="#0ea5e9" fillOpacity={0.12} />
                    <ReferenceLine x={rel(report.ref).accel} stroke="#10b981" strokeDasharray="4 4" />
                    <ReferenceLine x={0} stroke="#ef4444" strokeWidth={2} label={{ value: 'インパクト', position: 'top', fill: '#ef4444', fontSize: 10 }} />
                    <Line type="monotone" dataKey="user" name="自分 (青)" stroke="#3b82f6" strokeWidth={2.5} dot={false} connectNulls isAnimationActive={false} />
                    <Line type="monotone" dataKey="ref" name="お手本 (緑)" stroke="#10b981" strokeWidth={2.5} dot={false} connectNulls isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <p className="text-[11px] text-gray-500 mt-2">
                橙の帯：自分の加速区間 ／ 水色の帯：自分のフォロースルー ／ 緑の点線：お手本の加速開始。
                速度の単位は「体幹の長さ / 秒」の相対値です。
              </p>
            </div>

            {/* 全特徴量の一覧 */}
            <div>
              <h3 className="text-xs font-semibold text-gray-300 mb-2 flex items-center gap-1">
                <Activity className="w-4 h-4 text-purple-400" /> 比較した項目
              </h3>
              <div className="bg-gray-950 rounded-lg border border-gray-800 overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="text-gray-400 border-b border-gray-800">
                    <tr>
                      <th className="text-left font-medium px-3 py-2">項目</th>
                      <th className="text-left font-medium px-3 py-2">局面</th>
                      <th className="text-right font-medium px-3 py-2">自分</th>
                      <th className="text-right font-medium px-3 py-2">お手本</th>
                      <th className="text-right font-medium px-3 py-2">差</th>
                      <th className="text-center font-medium px-3 py-2">判定</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.features.map((f) => (
                      <tr key={f.id} className="border-b border-gray-900 last:border-0">
                        <td className="px-3 py-2 text-gray-200">
                          {f.label}{f.confidence === 'medium' && <span className="text-gray-500">（参考）</span>}
                        </td>
                        <td className="px-3 py-2 text-gray-400">{f.phase}</td>
                        <td className="px-3 py-2 text-right text-blue-300 tabular-nums">{f.userText}</td>
                        <td className="px-3 py-2 text-right text-emerald-300 tabular-nums">{f.refText}</td>
                        <td className="px-3 py-2 text-right text-gray-300 tabular-nums">{f.diffText}</td>
                        <td className="px-3 py-2 text-center">
                          {f.needsWork ? (
                            <span className="text-amber-300">要改善</span>
                          ) : f.significant ? (
                            <span className="text-emerald-300">良好</span>
                          ) : (
                            <span className="text-gray-500">差なし</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="text-[11px] text-gray-500 mt-2">
                「差なし」は、差が測定のブレ（2σ）または動作として意味のある最小の差より小さいものです。
                速さの差は、お手本に対する増減（%）で表示しています。
              </p>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}