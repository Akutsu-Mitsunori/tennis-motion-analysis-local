'use client';

// 切り出したスイングの mp4 と、同じ区間の骨格（生の座標 img_landmarks）を横に並べて同期再生する。
// 骨格は動画と同じ画角の 2D（奥行きは使わない）なので、カラー動画と見比べやすい。

import React, { useEffect, useRef, useState } from 'react';
import type { SwingJson } from '../../lib/match/types';

const CONNECTIONS: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [27, 29], [28, 30], [29, 31], [30, 32], [27, 31], [28, 32],
];
const RIGHT = new Set([12, 14, 16, 24, 26, 28, 30, 32]);
const TRAIL = 12;
const VIS_MIN = 0.3;

interface Props {
  clipUrl: string | null;
  jsonUrl: string;
  /** インパクトの時刻（切り出した mp4 の再生位置） */
  impactClipTime: number;
  accent: string;
}

export default function SkeletonPlayer({ clipUrl, jsonUrl, impactClipTime, accent }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [data, setData] = useState<SwingJson | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setData(null);
    setError(null);
    fetch(jsonUrl)
      .then(r => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(j => alive && setData(j))
      .catch(e => alive && setError(String(e)));
    return () => { alive = false; };
  }, [jsonUrl]);

  useEffect(() => {
    if (!data) return;
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    const { width: W, height: H } = data.metadata.resolution;
    const frames = data.frames.filter(f => f.skeletons[0]?.img_landmarks);
    if (!frames.length) return;

    // 選手の動いた範囲が大きく映るように、区間全体の骨格の範囲に合わせる（誤検出の点に引っ張られないよう 1〜99%）
    const xs: number[] = [], ys: number[] = [];
    for (const f of frames) {
      const sk = f.skeletons[0];
      for (const [x, y, , v] of sk.img_landmarks!) {
        if (v < VIS_MIN) continue;
        xs.push(x * W); ys.push(y * H);
      }
      if (sk.racket_img) { xs.push(sk.racket_img[0] * W); ys.push(sk.racket_img[1] * H); }
    }
    const q = (arr: number[], p: number) => { const s = [...arr].sort((m, n) => m - n); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
    let x0 = q(xs, 0.01), x1 = q(xs, 0.99), y0 = q(ys, 0.01), y1 = q(ys, 0.99);
    const pad = 0.08 * Math.max(x1 - x0, y1 - y0);
    x0 -= pad; x1 += pad; y0 -= pad; y1 += pad;
    const scale = Math.min(canvas.width / (x1 - x0), canvas.height / (y1 - y0));
    const ox = (canvas.width - (x1 - x0) * scale) / 2;
    const oy = (canvas.height - (y1 - y0) * scale) / 2;
    const px = (x: number, y: number): [number, number] => [ox + (x * W - x0) * scale, oy + (y * H - y0) * scale];

    const times = frames.map(f => f.clip_time);
    const nearest = (t: number) => {
      let lo = 0, hi = times.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (times[mid] < t) lo = mid + 1; else hi = mid;
      }
      return lo > 0 && Math.abs(times[lo - 1] - t) < Math.abs(times[lo] - t) ? lo - 1 : lo;
    };

    let raf = 0;
    const draw = () => {
      const t = videoRef.current?.currentTime ?? 0;
      const k = nearest(t);
      const lm = frames[k].skeletons[0].img_landmarks!;
      ctx.fillStyle = '#030712';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // 地面の目安（区間で最も低い足の位置）
      ctx.strokeStyle = '#1f2937';
      ctx.beginPath();
      ctx.moveTo(0, oy + (y1 - pad - y0) * scale);
      ctx.lineTo(canvas.width, oy + (y1 - pad - y0) * scale);
      ctx.stroke();

      // 利き手首（右）の軌跡
      for (let j = Math.max(1, k - TRAIL); j <= k; j++) {
        const a = frames[j - 1].skeletons[0].img_landmarks![16];
        const b = frames[j].skeletons[0].img_landmarks![16];
        if (a[3] < VIS_MIN || b[3] < VIS_MIN) continue;
        ctx.strokeStyle = `rgba(244, 63, 94, ${(1 - (k - j) / TRAIL) * 0.9})`;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(...px(a[0], a[1]));
        ctx.lineTo(...px(b[0], b[1]));
        ctx.stroke();
      }

      ctx.lineWidth = 4;
      for (const [a, b] of CONNECTIONS) {
        if (lm[a][3] < VIS_MIN || lm[b][3] < VIS_MIN) continue;
        ctx.strokeStyle = RIGHT.has(a) && RIGHT.has(b) ? accent : '#9ca3af';
        ctx.beginPath();
        ctx.moveTo(...px(lm[a][0], lm[a][1]));
        ctx.lineTo(...px(lm[b][0], lm[b][1]));
        ctx.stroke();
      }
      // 頭（鼻と両耳の平均）
      const head = [0, 7, 8].filter(i => lm[i][3] >= VIS_MIN);
      if (head.length) {
        const hx = head.reduce((s, i) => s + lm[i][0], 0) / head.length;
        const hy = head.reduce((s, i) => s + lm[i][1], 0) / head.length;
        const [cx, cy] = px(hx, hy);
        ctx.strokeStyle = '#e5e7eb';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, 10, 0, Math.PI * 2);
        ctx.stroke();
      }
      for (let i = 11; i <= 32; i++) {
        if (lm[i][3] < VIS_MIN) continue;
        const [cx, cy] = px(lm[i][0], lm[i][1]);
        ctx.fillStyle = '#f9fafb';
        ctx.beginPath();
        ctx.arc(cx, cy, 3, 0, Math.PI * 2);
        ctx.fill();
      }
      // ラケット（YOLO で見つかったフレームだけ）
      const r = frames[k].skeletons[0].racket_img;
      if (r && lm[16][3] >= VIS_MIN) {
        ctx.strokeStyle = '#f97316';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(...px(lm[16][0], lm[16][1]));
        ctx.lineTo(...px(r[0], r[1]));
        ctx.stroke();
        const [cx, cy] = px(r[0], r[1]);
        ctx.fillStyle = '#f97316';
        ctx.beginPath();
        ctx.arc(cx, cy, 6, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = '#9ca3af';
      ctx.font = '12px sans-serif';
      const dt = frames[k].clip_time - impactClipTime;
      ctx.fillText(`${frames[k].clip_time.toFixed(2)} s（インパクト${dt >= 0 ? '+' : ''}${dt.toFixed(2)} s）`, 8, 18);
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [data, accent, impactClipTime]);

  const seekImpact = () => {
    const v = videoRef.current;
    if (v) { v.pause(); v.currentTime = impactClipTime; }
  };
  const setRate = (r: number) => { if (videoRef.current) videoRef.current.playbackRate = r; };

  return (
    <div>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div className="bg-black rounded-lg overflow-hidden flex items-center justify-center aspect-video">
          {clipUrl ? (
            <video ref={videoRef} src={clipUrl} controls playsInline muted className="w-full h-full object-contain" />
          ) : (
            <p className="text-xs text-gray-500">動画の切り出しに失敗しました</p>
          )}
        </div>
        <div className="bg-gray-950 rounded-lg overflow-hidden border border-gray-800 flex items-center justify-center aspect-video">
          {error ? (
            <p className="text-xs text-red-400">骨格データを読み込めませんでした（{error}）</p>
          ) : (
            <canvas ref={canvasRef} width={640} height={360} className="w-full h-full" />
          )}
        </div>
      </div>
      <div className="flex flex-wrap gap-2 mt-2 text-xs">
        <button onClick={seekImpact} className="bg-gray-800 hover:bg-gray-700 px-3 py-1 rounded">インパクトへ移動</button>
        {[0.25, 0.5, 1].map(r => (
          <button key={r} onClick={() => setRate(r)} className="bg-gray-800 hover:bg-gray-700 px-3 py-1 rounded">{r}x</button>
        ))}
        <span className="text-gray-500 self-center">右半身は色付き、赤い線は利き手首の軌跡、橙はラケット（検出できたフレームのみ）</span>
      </div>
    </div>
  );
}
