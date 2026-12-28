"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Volume2,
  Clock,
  Scissors,
  Sparkles,
  ScanFace,
  Eye,
  Download,
  RefreshCw,
  ArrowLeft,
  Layers,
} from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import type { ARollResponse, Project, VisualAnalysis } from "@/lib/schemas";
import { JobProgressBar } from "./JobProgressBar";

interface Stage3ARollReviewProps {
  project: Project;
  onEditScript?: () => void;
  onAdvanceToStoryboard?: () => void;
}

export function Stage3ARollReview({
  project,
  onEditScript,
  onAdvanceToStoryboard,
}: Stage3ARollReviewProps) {
  const [data, setData] = useState<ARollResponse | null>(null);
  const [vision, setVision] = useState<VisualAnalysis | null>(null);
  const [showOverlay, setShowOverlay] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [videoDims, setVideoDims] = useState<{ w: number; h: number } | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Direct Stitched A-Roll Word-Cut & Pause/Filler Editor State
  const [transcriptMode, setTranscriptMode] = useState<"seek" | "cut">("seek");
  const [struckWordIds, setStruckWordIds] = useState<Record<string, boolean>>({});
  const [maxPauseSec, setMaxPauseSec] = useState<number | null>(0.45);
  const [removeFillers, setRemoveFillers] = useState<boolean>(true);

  const videoRef = useRef<HTMLVideoElement | null>(null);

  const load = useCallback(
    async (silent = false) => {
      if (!silent) setLoading(true);
      try {
        const res = await api.getARoll(project.id);
        setData(res);
        setMaxPauseSec(res.remove_pauses_over_sec ?? 0.45);
        setRemoveFillers(res.remove_filler_words ?? true);
        setStruckWordIds({});
      } catch {
        setData(null);
      }
      try {
        const v = await api.getVisualAnalysis(project.id);
        setVision(v.visual_analysis);
      } catch {
        setVision(null);
      }
      if (!silent) setLoading(false);
    },
    [project.id, project.active_short_id, project.active_master_cut_version]
  );

  useEffect(() => {
    load(false);
  }, [load]);

  if (loading) return <p className="text-sm text-slate-400">Loading stitched A-roll...</p>;
  if (!data) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-800 bg-slate-900/40 p-12 text-center text-sm text-slate-400">
        No stitched A-roll yet. Approve your script in Stage 2 to generate the clean master cut.
      </div>
    );
  }

  const videoSrc = mediaUrl(data.a_roll_proxy_url || data.a_roll_url);
  const downloadHref = api.aRollDownloadUrl(project.id, data.version);
  const resW = videoDims?.w || data.master_cut.resolution.width || 1920;
  const resH = videoDims?.h || data.master_cut.resolution.height || 1080;
  const isPortrait = resH > resW;
  const savedSec = Math.max(0, data.raw_total_duration_sec - data.stitched_duration_sec);
  const savedPct =
    data.raw_total_duration_sec > 0 ? Math.round((savedSec / data.raw_total_duration_sec) * 100) : 0;
  const words = data.stitched_transcript?.clips?.[0]?.words || [];
  const struckCount = Object.values(struckWordIds).filter(Boolean).length;
  const selectedCount = project.selected_short_ids?.length || 0;

  const activeFrame =
    vision && vision.frames.length > 0
      ? vision.frames.reduce((best, cur) =>
          Math.abs(cur.timestamp_sec - currentTime) < Math.abs(best.timestamp_sec - currentTime) ? cur : best
        )
      : null;

  function handleWordClick(wordId: string, startSec: number) {
    if (transcriptMode === "cut") {
      setStruckWordIds((prev) => ({ ...prev, [wordId]: !prev[wordId] }));
    } else {
      const el = videoRef.current;
      if (!el) return;
      el.currentTime = startSec;
      el.play().catch(() => {});
    }
  }

  async function handleRunVision() {
    setError(null);
    try {
      const job = await api.startVisualAnalysis(project.id);
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run vision tracking");
    }
  }

  async function handleVisionSelected() {
    setError(null);
    try {
      const job = await api.startVisualAnalysisSelected(project.id);
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run batch vision tracking");
    }
  }

  async function handleApplyARollEdits() {
    setError(null);
    const excluded = Object.entries(struckWordIds)
      .filter(([, struck]) => struck)
      .map(([id]) => id);
    try {
      const job = await api.editARoll(project.id, {
        excluded_word_ids: excluded,
        remove_pauses_over_sec: maxPauseSec,
        remove_filler_words: removeFillers,
      });
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to re-stitch A-roll");
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
        <div>
          <h2 className="text-base font-semibold text-white">
            Stage 3: Stitched A-Roll v{data.version} — Download, Edit Cuts & Vision Tracking
          </h2>
          <p className="text-xs text-slate-400">
            Download your mastered MP4 directly, strike out any unnecessary words/pauses to re-stitch, or run Vision Tracking for 65+ effects.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {onEditScript && (
            <button
              type="button"
              onClick={onEditScript}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-200 hover:border-slate-500"
            >
              <ArrowLeft className="h-3.5 w-3.5" /> Edit Script / Takes
            </button>
          )}
          <a
            href={downloadHref}
            download
            className="inline-flex items-center gap-1.5 rounded-xl bg-sky-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-sky-500"
          >
            <Download className="h-4 w-4" /> Download A-Roll v{data.version} (MP4)
          </a>
          {selectedCount > 1 && (
            <button
              type="button"
              onClick={handleVisionSelected}
              className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
            >
              <Layers className="h-3.5 w-3.5" />
              Run Vision for All {selectedCount} Selected
            </button>
          )}
          <button
            type="button"
            onClick={handleRunVision}
            className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-500/50 bg-indigo-950/50 px-3 py-2 text-xs font-medium text-indigo-200 hover:bg-indigo-600 hover:text-white"
          >
            <ScanFace className="h-4 w-4" />
            {vision ? "Re-Run Vision" : "Run Vision Tracking"}
          </button>
          {onAdvanceToStoryboard && (
            <button
              type="button"
              onClick={onAdvanceToStoryboard}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
            >
              Storyboard & Effects →
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <JobProgressBar jobId={jobId} onComplete={() => load(true)} />

      {/* Stats Row */}
      <div className="grid gap-4 sm:grid-cols-4">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Clock className="h-3.5 w-3.5 text-indigo-400" /> Stitched A-Roll
          </div>
          <p className="mt-1 text-2xl font-bold text-white">{data.stitched_duration_sec.toFixed(2)}s</p>
          <p className="text-xs text-emerald-400">
            Trimmed {savedSec.toFixed(1)}s ({savedPct}% tighter)
          </p>
        </div>
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Scissors className="h-3.5 w-3.5 text-indigo-400" /> Master Cut EDL
          </div>
          <p className="mt-1 text-2xl font-bold text-white">v{data.version}</p>
          <p className="text-xs text-slate-400">
            {data.master_cut.clips.length} CFR cuts · {data.master_cut.resolution.width}×{data.master_cut.resolution.height}
          </p>
        </div>
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Volume2 className="h-3.5 w-3.5 text-emerald-400" /> Loudness Master
          </div>
          <p className="mt-1 text-2xl font-bold text-white">
            {data.measured_lufs != null
              ? `${data.measured_lufs.toFixed(1)} LUFS`
              : `${data.master_cut.audio_settings.target_lufs} LUFS`}
          </p>
          <p className="text-xs text-slate-400">
            {data.master_cut.audio_settings.denoise_enabled ? "Denoised" : "Raw audio"}
          </p>
        </div>
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Sparkles className="h-3.5 w-3.5 text-amber-400" /> Vision Telemetry
          </div>
          <p className="mt-1 text-2xl font-bold text-white">
            {vision ? `${vision.frames.length} pts` : "Pending"}
          </p>
          <p className="text-xs text-slate-400">
            {activeFrame ? `Safe zone: ${activeFrame.safe_zones[0]?.zone || "auto"}` : "Click Run Vision"}
          </p>
        </div>
      </div>

      {/* Player + Direct Word-Cut & Pause/Filler Editor */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-semibold text-white">Stitched A-Roll v{data.version}</h3>
              <span className="rounded-full bg-indigo-500/15 px-2 py-0.5 text-[11px] font-mono text-indigo-300">
                {isPortrait ? "9:16 Vertical Reels" : "16:9 Landscape"} ({resW}×{resH})
              </span>
            </div>
            {vision && (
              <button
                type="button"
                onClick={() => setShowOverlay((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-2.5 py-1 text-xs text-slate-200 hover:border-indigo-500"
              >
                <Eye className="h-3.5 w-3.5" />
                {showOverlay ? "Hide Tracking Overlay" : "Show Tracking Overlay"}
              </button>
            )}
          </div>
          <p className="text-[11px] text-slate-400">
            <strong className="text-slate-300">Why Vision Tracking?</strong> Maps your face (red) and open safe zones so AI keeps captions, text callouts, and AI B-roll cards off your face and tracks smooth zooms on your eyes.
          </p>
          {videoSrc && (
            <div className="flex w-full justify-center rounded-xl bg-black/95 p-2">
              <div
                className={
                  isPortrait
                    ? "relative aspect-[9/16] h-[500px] max-w-full overflow-hidden rounded-lg bg-black"
                    : "relative aspect-video w-full overflow-hidden rounded-lg bg-black"
                }
              >
                <video
                  ref={videoRef}
                  key={videoSrc}
                  src={videoSrc}
                  controls
                  preload="metadata"
                  onLoadedMetadata={(e) => {
                    const v = e.currentTarget;
                    if (v.videoWidth > 0 && v.videoHeight > 0) {
                      setVideoDims({ w: v.videoWidth, h: v.videoHeight });
                    }
                  }}
                  onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                  className="h-full w-full object-fill"
                />
                {showOverlay && activeFrame && (
                  <svg
                    viewBox="0 0 100 100"
                    preserveAspectRatio="none"
                    className="pointer-events-none absolute inset-0 h-full w-full"
                  >
                    {activeFrame.subject_box_norm && (
                      <rect
                        x={activeFrame.subject_box_norm[0] * 100}
                        y={activeFrame.subject_box_norm[1] * 100}
                        width={activeFrame.subject_box_norm[2] * 100}
                        height={activeFrame.subject_box_norm[3] * 100}
                        fill="none"
                        stroke="#38bdf8"
                        strokeWidth="0.6"
                        strokeDasharray="2 1"
                      />
                    )}
                    {activeFrame.face_box_norm && (
                      <rect
                        x={activeFrame.face_box_norm[0] * 100}
                        y={activeFrame.face_box_norm[1] * 100}
                        width={activeFrame.face_box_norm[2] * 100}
                        height={activeFrame.face_box_norm[3] * 100}
                        fill="none"
                        stroke="#f43f5e"
                        strokeWidth="0.8"
                      />
                    )}
                    <circle
                      cx={activeFrame.subject_center_norm[0] * 100}
                      cy={activeFrame.subject_center_norm[1] * 100}
                      r="1.5"
                      fill="#10b981"
                    />
                  </svg>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Direct Stitched Video Word-Cut & Pause Trimmer */}
        <div className="lg:col-span-5 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 flex flex-col max-h-[480px] space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-white">Edit Stitched Video by Words</h3>
            <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setTranscriptMode("seek")}
                className={`rounded-md px-2.5 py-1 ${
                  transcriptMode === "seek" ? "bg-indigo-600 text-white" : "text-slate-400"
                }`}
              >
                Click to Seek
              </button>
              <button
                type="button"
                onClick={() => setTranscriptMode("cut")}
                className={`rounded-md px-2.5 py-1 ${
                  transcriptMode === "cut" ? "bg-rose-600 text-white" : "text-slate-400"
                }`}
              >
                Click to Cut Words
              </button>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto rounded-xl bg-slate-950/70 p-3 leading-relaxed text-sm text-slate-200">
            {words.length === 0 ? (
              <span className="text-slate-500">No remapped words found.</span>
            ) : (
              words.map((w) => {
                const isStruck = !!struckWordIds[w.id];
                const isPlaying = currentTime >= w.start_sec && currentTime <= w.end_sec;
                return (
                  <button
                    key={w.id}
                    type="button"
                    onClick={() => handleWordClick(w.id, w.start_sec)}
                    title={
                      transcriptMode === "cut"
                        ? "Click to strike/restore this word from video"
                        : `${w.start_sec.toFixed(2)}s – ${w.end_sec.toFixed(2)}s`
                    }
                    className={`mr-1.5 inline-block rounded px-1 py-0.5 transition ${
                      isStruck
                        ? "bg-rose-950/70 text-rose-400 line-through"
                        : isPlaying
                        ? "bg-indigo-600 text-white"
                        : transcriptMode === "cut"
                        ? "hover:bg-rose-600/30 hover:text-rose-200"
                        : "hover:bg-indigo-600/40 hover:text-white"
                    }`}
                  >
                    {w.text}
                  </button>
                );
              })
            )}
          </div>

          {/* Tighter Pause & Filler Controls + Re-Stitch Button */}
          <div className="space-y-2 border-t border-slate-800 pt-3 text-xs">
            <div className="flex items-center justify-between text-slate-300">
              <span>Cut Pauses &gt;</span>
              <select
                value={maxPauseSec === null ? "off" : String(maxPauseSec)}
                onChange={(e) => setMaxPauseSec(e.target.value === "off" ? null : Number(e.target.value))}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
              >
                <option value="0.3">0.30s (Ultra-Tight)</option>
                <option value="0.45">0.45s (Tight)</option>
                <option value="0.7">0.70s (Natural)</option>
                <option value="off">Off</option>
              </select>
            </div>
            <label className="flex items-center justify-between text-slate-300">
              <span>Remove Filler Words (um, uh, erm)</span>
              <input
                type="checkbox"
                checked={removeFillers}
                onChange={(e) => setRemoveFillers(e.target.checked)}
                className="h-4 w-4 accent-indigo-500"
              />
            </label>
            <button
              type="button"
              onClick={handleApplyARollEdits}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Re-Stitch Edited A-Roll {struckCount > 0 ? `(Cut ${struckCount} word${struckCount > 1 ? "s" : ""})` : ""}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
