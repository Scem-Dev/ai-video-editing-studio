"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ShieldCheck,
  Sparkles,
  Wand2,
  AlertTriangle,
  CheckCircle2,
  Play,
  Download,
  FolderOutput,
  Eye,
  RefreshCw,
} from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import type { Project, QAReportsResponse } from "@/lib/schemas";
import { JobProgressBar } from "./JobProgressBar";

interface Stage5QAReviewProps {
  project: Project;
  onRefresh: () => Promise<void>;
}

export function Stage5QAReview({ project, onRefresh }: Stage5QAReviewProps) {
  const [data, setData] = useState<QAReportsResponse | null>(null);
  const [mode, setMode] = useState<"review" | "auto_refine">("review");
  const [maxIters, setMaxIters] = useState<number>(2);
  const [selectedVersion, setSelectedVersion] = useState<number | null>(null);
  const [selectedPatches, setSelectedPatches] = useState<Record<string, boolean>>({});
  const [favoriteShortIds, setFavoriteShortIds] = useState<Record<string, boolean>>({});
  const [jobId, setJobId] = useState<string | null>(null);
  const [switchingShortId, setSwitchingShortId] = useState<string | null>(null);
  const [exportingFolders, setExportingFolders] = useState<boolean>(false);
  const [exportFoldersNotice, setExportFoldersNotice] = useState<string | null>(null);
  const [qaCompleteNotice, setQaCompleteNotice] = useState<string | null>(null);
  const [hqQuality, setHqQuality] = useState<"1080p" | "4k">(
    project.studio_options?.master_quality === "4k" ? "4k" : "1080p"
  );
  const [exportingDavinci, setExportingDavinci] = useState<boolean>(false);
  const [davinciNotice, setDavinciNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isPortrait, setIsPortrait] = useState<boolean>(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await api.getQAReports(project.id);
      setData(res);
      if (res.rendered_versions.length > 0) {
        const latestV = res.rendered_versions[res.rendered_versions.length - 1].composition_version;
        setSelectedVersion((prev) =>
          prev !== null && res.rendered_versions.some((rv) => rv.composition_version === prev) ? prev : latestV
        );
      } else {
        setSelectedVersion(null);
      }
      if (res.reports.length > 0) {
        const initial: Record<string, boolean> = {};
        for (const p of res.reports[0].report.patches) {
          initial[p.patch_id] = true;
        }
        setSelectedPatches(initial);
      } else {
        setSelectedPatches({});
      }
      if (res.candidate_shorts && res.candidate_shorts.length > 0) {
        setFavoriteShortIds((prev) => {
          if (Object.keys(prev).length > 0) return prev;
          const next: Record<string, boolean> = {};
          const activeOne = res.candidate_shorts.find((c) => c.is_active) || res.candidate_shorts[0];
          for (const c of res.candidate_shorts) {
            next[c.short_id] = c.short_id === activeOne.short_id;
          }
          return next;
        });
      }
      return res;
    } catch {
      setData(null);
      return null;
    }
  }, [project.id, project.active_short_id, project.active_master_cut_version]);

  useEffect(() => {
    void load();
  }, [load]);

  const latestReportEntry = data?.reports?.[0] || null;
  const activeRender =
    data?.rendered_versions.find((v) => v.composition_version === selectedVersion) ||
    data?.rendered_versions?.[data.rendered_versions.length - 1] ||
    null;
  const rawVideoSrc = mediaUrl(activeRender?.rendered_proxy_url || activeRender?.rendered_url);
  const videoSrc = rawVideoSrc ? `${rawVideoSrc}?v=${activeRender?.composition_version || 1}` : null;

  async function handleRunQA(overrideMode?: "review" | "auto_refine") {
    const runMode = overrideMode ?? mode;
    setError(null);
    setQaCompleteNotice(null);
    try {
      const job = await api.startQAReview(
        project.id,
        runMode,
        maxIters,
        activeRender?.composition_version
      );
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start QA Critic review");
    }
  }

  const chosenFavoriteIds = Object.entries(favoriteShortIds)
    .filter(([, checked]) => checked)
    .map(([id]) => id);

  async function handleRunQASelected() {
    if (chosenFavoriteIds.length === 0) {
      setError("Check at least 1 favorite Short below to run QA review.");
      return;
    }
    setError(null);
    setQaCompleteNotice(null);
    try {
      const job = await api.startQAReviewSelected(project.id, mode, maxIters, chosenFavoriteIds);
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start batch QA review");
    }
  }

  async function handleSwitchViewedShort(shortId: string) {
    setError(null);
    setSwitchingShortId(shortId);
    try {
      await api.activatePlannedShort(project.id, shortId);
      setSelectedVersion(null);
      await onRefresh();
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to switch Short");
    } finally {
      setSwitchingShortId(null);
    }
  }

  async function handleExportAllToFolders() {
    setError(null);
    setExportFoldersNotice(null);
    setExportingFolders(true);
    try {
      const res = await api.exportAllRenderedToFolders(project.id);
      setExportFoldersNotice(
        `Exported ${res.exported_count} video(s) -> Full Masters: ${res.final_edited_folder} | <20MB AI Check: ${res.ai_check_under_20mb_folder}`
      );
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to export rendered videos to working folder");
    } finally {
      setExportingFolders(false);
    }
  }

  async function handleUpgradeSelectedHQ() {
    setError(null);
    setQaCompleteNotice(null);
    try {
      const ids =
        chosenFavoriteIds.length > 0
          ? chosenFavoriteIds
          : data?.candidate_shorts?.map((c) => c.short_id) || undefined;
      const job = await api.renderStepByStepHQ(project.id, {
        selected_short_ids: ids,
        master_quality: hqQuality,
      });
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start High-Quality Master render");
    }
  }

  async function handleApplySelected() {
    if (!latestReportEntry) return;
    const chosen = Object.entries(selectedPatches)
      .filter(([, checked]) => checked)
      .map(([id]) => id);
    if (chosen.length === 0) {
      setError("Select at least one patch to apply.");
      return;
    }
    setError(null);
    setQaCompleteNotice(null);
    try {
      const job = await api.applyQAPatches(project.id, latestReportEntry.version, chosen, true);
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to apply patches");
    }
  }

  function jumpTo(sec: number) {
    const el = videoRef.current;
    if (!el) return;
    el.currentTime = sec;
    el.play().catch(() => {});
  }

  const scoreCards = latestReportEntry
    ? [
        { label: "Visual Obstruction", val: latestReportEntry.report.scores.visual_obstruction },
        { label: "Timing & Sync", val: latestReportEntry.report.scores.timing_sync },
        { label: "Pacing & Fatigue", val: latestReportEntry.report.scores.pacing_fatigue },
        { label: "Audio Balance", val: latestReportEntry.report.scores.audio_balance },
        { label: "Overall QA Score", val: latestReportEntry.report.scores.overall },
      ]
    : [];

  return (
    <div className="space-y-6">
      {/* Header & Mode Controls */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div>
          <h2 className="text-lg font-semibold text-white">Stage 5: Multimodal AI Self-Review & Auto-Refinement</h2>
          <p className="text-sm text-slate-400">
            QA Critic watches your actual rendered video, scores visual safety/timing/pacing/audio, and generates targeted RFC 6902 JSON patches.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex rounded-xl border border-slate-700 bg-slate-950 p-1 text-xs">
            <button
              type="button"
              onClick={() => setMode("review")}
              className={`rounded-lg px-3 py-1.5 font-medium ${
                mode === "review" ? "bg-indigo-600 text-white" : "text-slate-400"
              }`}
            >
              Review Mode
            </button>
            <button
              type="button"
              onClick={() => setMode("auto_refine")}
              className={`rounded-lg px-3 py-1.5 font-medium ${
                mode === "auto_refine" ? "bg-indigo-600 text-white" : "text-slate-400"
              }`}
            >
              Auto-Refine (≤{maxIters}x)
            </button>
          </div>
          {mode === "auto_refine" && (
            <select
              value={maxIters}
              onChange={(e) => setMaxIters(Number(e.target.value))}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value={1}>Max 1 iter</option>
              <option value={2}>Max 2 iters</option>
            </select>
          )}
          {(data?.candidate_shorts?.length || 0) > 1 && (
            <button
              type="button"
              disabled={chosenFavoriteIds.length === 0}
              onClick={handleRunQASelected}
              className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
            >
              <ShieldCheck className="h-4 w-4" />
              {mode === "auto_refine"
                ? `Auto-Refine ${chosenFavoriteIds.length} Favorite Short(s)`
                : `Critique ${chosenFavoriteIds.length} Favorite Short(s)`}
            </button>
          )}
          <button
            type="button"
            onClick={() => void handleRunQA()}
            disabled={!data || data.rendered_versions.length === 0}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-40"
          >
            {mode === "auto_refine" ? <Wand2 className="h-4 w-4" /> : <Sparkles className="h-4 w-4" />}
            {mode === "auto_refine" ? "Run Auto-Refine on Current" : "Watch & Critique Current"}
          </button>
        </div>
      </div>

      {/* Working Folder Delivery Banner (Final_Edited_Videos + <20MB AI_Check_Under_20MB) */}
      {data?.export_folders && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-sky-500/30 bg-sky-950/20 px-4 py-3 text-xs">
          <div className="space-y-1">
            <p className="font-semibold text-sky-200">
              Working Folder Output Locations (Auto-Updated on Every Render &amp; QA Re-Render):
            </p>
            <p className="font-mono text-[11px] text-slate-300">
              Full Masters: <span className="text-white">{data.export_folders.final_edited_folder}</span>
            </p>
            <p className="font-mono text-[11px] text-slate-300">
              &lt;20MB AI Check:{" "}
              <span className="text-emerald-300">{data.export_folders.ai_check_under_20mb_folder}</span>
            </p>
          </div>
          <button
            type="button"
            disabled={exportingFolders || (data.rendered_versions.length === 0 && data.candidate_shorts.length === 0)}
            onClick={handleExportAllToFolders}
            className="inline-flex items-center gap-2 rounded-xl bg-sky-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-45"
            title="Copy all already-rendered videos into Final_Edited_Videos/ and compress guaranteed <20MB copies into AI_Check_Under_20MB/"
          >
            <FolderOutput className="h-4 w-4" />
            {exportingFolders
              ? "Exporting & Compressing <20MB..."
              : "Export All Rendered to Working Folder (Master + <20MB)"}
          </button>
        </div>
      )}

      {exportFoldersNotice && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/35 px-4 py-3 text-xs text-emerald-100">
          ✓ {exportFoldersNotice}
        </div>
      )}

      {/* 720p Draft -> Upgrade Approved Shorts to 1080p / 4K HQ Master (Matching Autopilot Workflow) */}
      {data &&
        (data.rendered_versions.some((rv) => rv.awaiting_hq_upgrade || rv.render_quality === "720p") ||
          data.candidate_shorts.some((cs) => cs.awaiting_hq_upgrade || cs.render_quality === "720p")) && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-amber-500/40 bg-amber-950/20 px-4 py-3 text-xs">
            <div>
              <p className="font-semibold text-amber-200">
                720p Fast Preview Ready — Approve &amp; Upgrade to Full High-Quality Master
              </p>
              <p className="text-[11px] text-slate-300">
                Check the favorite Shorts you approved below (before or after Critique), then render crisp 1080p or 4K
                Masters + &lt;20MB copies into your Working Folder.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={hqQuality}
                onChange={(e) => setHqQuality(e.target.value as "1080p" | "4k")}
                className="rounded-lg border border-amber-500/40 bg-slate-950 px-2.5 py-1.5 text-xs font-semibold text-white"
              >
                <option value="1080p">1080p Full HD</option>
                <option value="4k">4K Ultra HD</option>
              </select>
              <button
                type="button"
                onClick={handleUpgradeSelectedHQ}
                className="inline-flex items-center gap-1.5 rounded-xl bg-amber-500 px-3.5 py-2 text-xs font-bold text-slate-950 hover:bg-amber-400"
              >
                <Sparkles className="h-3.5 w-3.5" />
                Render {hqQuality.toUpperCase()} Master
                {chosenFavoriteIds.length > 0 ? ` (${chosenFavoriteIds.length} Checked)` : ""}
              </button>
            </div>
          </div>
        )}

      {/* Rendered Shorts Switcher + Cost-Saver Favorite Picker */}
      {data && data.candidate_shorts && data.candidate_shorts.length > 0 && (
        <div className="rounded-2xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-emerald-200">
              Rendered Shorts ({data.candidate_shorts.length}) — Click{" "}
              <strong className="text-white">View</strong> to inspect/download/refine any Short, or check favorites for batch QA:
            </span>
            {data.candidate_shorts.length > 1 && (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    const allMap: Record<string, boolean> = {};
                    for (const c of data.candidate_shorts) allMap[c.short_id] = true;
                    setFavoriteShortIds(allMap);
                  }}
                  className="text-slate-300 underline hover:text-white"
                >
                  Select All ({data.candidate_shorts.length})
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const topOne = data.candidate_shorts.find((c) => c.is_active) || data.candidate_shorts[0];
                    const minMap: Record<string, boolean> = {};
                    for (const c of data.candidate_shorts) minMap[c.short_id] = c.short_id === topOne.short_id;
                    setFavoriteShortIds(minMap);
                  }}
                  className="text-emerald-300 underline hover:text-white"
                >
                  Top 1 Only
                </button>
              </div>
            )}
          </div>
          <div className="flex flex-wrap gap-2">
            {data.candidate_shorts.map((cs, i) => {
              const checked = !!favoriteShortIds[cs.short_id];
              const isViewing = cs.is_active;
              return (
                <div
                  key={cs.short_id}
                  className={`inline-flex items-center gap-2 rounded-xl border px-3 py-1.5 text-xs transition ${
                    isViewing
                      ? "border-indigo-400 bg-indigo-600/25 text-white ring-1 ring-indigo-400/50"
                      : checked
                      ? "border-emerald-400/60 bg-emerald-600/15 text-slate-100"
                      : "border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-600"
                  }`}
                >
                  {data.candidate_shorts.length > 1 && (
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() =>
                        setFavoriteShortIds((prev) => ({ ...prev, [cs.short_id]: !prev[cs.short_id] }))
                      }
                      className="h-3.5 w-3.5 accent-emerald-500"
                      title="Include in Batch QA"
                    />
                  )}
                  <span className="max-w-[240px] truncate font-medium" title={cs.title}>
                    #{i + 1} {cs.title} (v{cs.composition_version})
                  </span>
                  {cs.latest_qa_score !== null && cs.latest_qa_score !== undefined && (
                    <span
                      className={`rounded-md px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                        cs.latest_qa_score >= 8.5
                          ? "bg-emerald-500/20 text-emerald-300"
                          : cs.latest_qa_score >= 7
                          ? "bg-amber-500/20 text-amber-200"
                          : "bg-rose-500/20 text-rose-200"
                      }`}
                    >
                      QA {cs.latest_qa_score.toFixed(1)}/10
                    </span>
                  )}
                  {cs.render_quality && (
                    <span
                      className={`rounded-md px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                        cs.render_quality === "720p"
                          ? "bg-amber-500/20 text-amber-200"
                          : "bg-indigo-500/25 text-indigo-200"
                      }`}
                    >
                      {cs.render_quality.toUpperCase()}
                    </span>
                  )}
                  {cs.ai_check_mb !== null && cs.ai_check_mb !== undefined && (
                    <span className="font-mono text-[10px] text-sky-300">&lt;20MB: {cs.ai_check_mb}MB</span>
                  )}
                  <button
                    type="button"
                    disabled={switchingShortId === cs.short_id || isViewing}
                    onClick={() => void handleSwitchViewedShort(cs.short_id)}
                    className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10px] font-semibold ${
                      isViewing
                        ? "bg-indigo-500 text-white"
                        : "border border-slate-700 bg-slate-900 text-indigo-300 hover:bg-indigo-600 hover:text-white"
                    }`}
                  >
                    <Eye className="h-3 w-3" />
                    {isViewing ? "Viewing" : switchingShortId === cs.short_id ? "..." : "View"}
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {qaCompleteNotice && (
        <div className="rounded-xl border border-indigo-500/40 bg-indigo-950/35 px-4 py-3 text-xs text-indigo-100">
          ✓ {qaCompleteNotice}
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <JobProgressBar
        jobId={jobId}
        onComplete={async () => {
          setSelectedVersion(null);
          const refreshed = await load();
          await onRefresh();
          if (refreshed && refreshed.reports.length > 0) {
            const top = refreshed.reports[0].report;
            setQaCompleteNotice(
              `Critique complete (Score ${top.scores.overall.toFixed(1)}/10 · ${top.issues.length} finding(s) · ${top.patches.length} auto-patch(es)). Review findings on the right, click Apply / Auto-Refine & Re-Render, or download your Master & <20MB MP4.`
            );
          } else {
            setQaCompleteNotice(
              "Job finished! Switch to any critiqued Short above using its View button to inspect its report, re-render, or download."
            );
          }
        }}
      />

      {/* Rubric Scorecards */}
      {scoreCards.length > 0 && (
        <div className="grid gap-3 sm:grid-cols-5">
          {scoreCards.map((sc) => (
            <div key={sc.label} className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
              <p className="text-[11px] text-slate-400">{sc.label}</p>
              <p
                className={`mt-1 text-2xl font-bold ${
                  sc.val >= 9 ? "text-emerald-400" : sc.val >= 7.5 ? "text-amber-300" : "text-rose-400"
                }`}
              >
                {sc.val.toFixed(1)}
                <span className="text-xs font-normal text-slate-500"> / 10</span>
              </p>
            </div>
          ))}
        </div>
      )}

      {/* Rendered Version Comparison Player + Critique & Patch Diffs */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
          {davinciNotice && (
            <div className="rounded-lg border border-violet-500/40 bg-violet-950/35 px-3 py-2 text-xs text-violet-100">
              ✓ {davinciNotice}
            </div>
          )}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-sm font-semibold text-white">
              {activeRender
                ? `${data?.viewed_short_title ? `${data.viewed_short_title} — ` : ""}Final v${activeRender.composition_version}`
                : "No Rendered Video Yet"}
            </span>
            <div className="flex flex-wrap items-center gap-2">
              {activeRender && (
                <>
                  <a
                    href={api.finalDownloadUrl(project.id, activeRender.composition_version)}
                    download
                    className="inline-flex items-center gap-1 rounded-lg bg-sky-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-sky-500"
                  >
                    <Download className="h-3.5 w-3.5" /> Download Master MP4
                    {activeRender.final_mb ? ` (${activeRender.final_mb}MB)` : ""}
                  </a>
                  <a
                    href={api.finalUnder20MbDownloadUrl(project.id, activeRender.composition_version)}
                    download
                    className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2.5 py-1 text-xs font-semibold text-white hover:bg-emerald-500"
                    title="Download guaranteed <20MB compressed MP4 (for AI inspection / WhatsApp / fast sharing)"
                  >
                    <Download className="h-3.5 w-3.5" /> &lt;20MB MP4
                    {activeRender.ai_check_mb ? ` (${activeRender.ai_check_mb}MB)` : ""}
                  </a>
                  <button
                    type="button"
                    disabled={exportingDavinci}
                    onClick={async () => {
                      setError(null);
                      setDavinciNotice(null);
                      setExportingDavinci(true);
                      try {
                        const res = await api.exportDavinciPackage(project.id, activeRender.composition_version, true);
                        setDavinciNotice(
                          `DaVinci Resolve editable package saved to: ${res.package_dir} (${res.alpha_overlay_clips_count ?? 0} alpha MOVs, ${res.broll_clips_count ?? 0} B-roll/AI videos, ${res.sfx_files_count ?? 0} SFX, ${res.luts_count ?? 0} LUTs)`
                        );
                        if (res.download_zip_url) {
                          window.open(api.davinciDownloadUrl(res.download_zip_url), "_blank");
                        }
                      } catch (err) {
                        setError(err instanceof Error ? err.message : "Failed to export DaVinci Resolve package");
                      } finally {
                        setExportingDavinci(false);
                      }
                    }}
                    className="inline-flex items-center gap-1 rounded-lg border border-violet-500/50 bg-violet-950/50 px-2.5 py-1 text-xs font-semibold text-violet-100 hover:bg-violet-600 hover:text-white disabled:opacity-50"
                    title="Export complete editable DaVinci Resolve package (FCPXML + transparent ProRes 4444 overlays + B-roll/AI images/videos + SFX/Music WAVs + .cube LUTs + SRT)"
                  >
                    {exportingDavinci ? "Building Resolve..." : "DaVinci Resolve Package"}
                  </button>
                  <a
                    href={api.fcpxmlExportUrl(project.id, activeRender.composition_version)}
                    download
                    className="inline-flex items-center gap-1 rounded-lg border border-indigo-500/50 bg-indigo-950/50 px-2.5 py-1 text-xs font-semibold text-indigo-200 hover:bg-indigo-600 hover:text-white"
                    title="Export Premiere Pro / DaVinci Resolve timeline (FCPXML 1.10, ₹0)"
                  >
                    FCPXML (Resolve/Premiere)
                  </a>
                  <a
                    href={api.srtExportUrl(project.id, activeRender.composition_version)}
                    download
                    className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/50 bg-emerald-950/50 px-2.5 py-1 text-xs font-semibold text-emerald-200 hover:bg-emerald-600 hover:text-white"
                    title="Download broadcast .srt captions (₹0)"
                  >
                    .SRT Captions
                  </a>
                </>
              )}
              {data && data.rendered_versions.length > 1 && (
                <div className="flex flex-wrap items-center gap-1.5">
                  {data.rendered_versions.map((rv, rvIdx) => (
                    <button
                      key={rv.composition_version}
                      type="button"
                      onClick={() => setSelectedVersion(rv.composition_version)}
                      className={`rounded-lg px-2.5 py-1 text-xs font-mono ${
                        activeRender?.composition_version === rv.composition_version
                          ? "bg-indigo-600 text-white"
                          : "border border-slate-700 text-slate-300 hover:border-slate-500"
                      }`}
                      title={
                        rvIdx === 0
                          ? "Switch to initial render (Pre-Critique) to preview or download"
                          : "Switch to refined render (Post-Critique) to preview or download"
                      }
                    >
                      v{rv.composition_version} ({rvIdx === 0 ? "Pre-Critique" : "Post-Critique"})
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
          {videoSrc ? (
            <div className="flex w-full justify-center rounded-xl bg-black/95 p-1">
              <video
                ref={videoRef}
                key={videoSrc}
                src={videoSrc}
                controls
                preload="metadata"
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget;
                  if (v.videoWidth > 0 && v.videoHeight > 0) {
                    setIsPortrait(v.videoHeight > v.videoWidth);
                  }
                }}
                className={
                  isPortrait
                    ? "aspect-[9/16] max-h-[520px] w-auto rounded-lg bg-black object-contain"
                    : "aspect-video w-full rounded-lg bg-black object-contain"
                }
              />
            </div>
          ) : (
            <div className="flex aspect-video items-center justify-center rounded-xl bg-slate-950 text-sm text-slate-500">
              Render your composition in Stage 5 (Timeline & 3D) before running QA review.
            </div>
          )}
        </div>

        {/* Critique Report & Selective Patch Approval */}
        <div className="lg:col-span-5 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-4">
          {!latestReportEntry ? (
            <div className="flex h-full flex-col items-center justify-center py-12 text-center text-sm text-slate-500">
              <ShieldCheck className="mb-2 h-8 w-8 text-slate-600" />
              Run QA Critic to inspect visual obstruction, sync, pacing, and audio balance.
            </div>
          ) : (
            <>
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">
                  QA Report v{latestReportEntry.version} (reviewed v{latestReportEntry.report.composition_version_reviewed})
                </h3>
                {latestReportEntry.report.approved_as_is && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs text-emerald-300">
                    <CheckCircle2 className="h-3.5 w-3.5" /> Approved
                  </span>
                )}
              </div>
              {latestReportEntry.report.summary && (
                <p className="text-xs text-slate-300">{latestReportEntry.report.summary}</p>
              )}

              {/* Timestamped Issues */}
              {latestReportEntry.report.issues.length > 0 && (
                <div className="space-y-2">
                  <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Timestamped Findings ({latestReportEntry.report.issues.length})
                  </p>
                  {latestReportEntry.report.issues.map((iss) => (
                    <button
                      key={iss.issue_id}
                      type="button"
                      onClick={() => jumpTo(iss.timestamp_sec)}
                      className="flex w-full items-start gap-2.5 rounded-xl border border-slate-800 bg-slate-950/70 p-2.5 text-left text-xs hover:border-indigo-500"
                    >
                      <AlertTriangle
                        className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${
                          iss.severity === "critical"
                            ? "text-rose-400"
                            : iss.severity === "major"
                            ? "text-amber-400"
                            : "text-sky-400"
                        }`}
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold capitalize text-slate-200">
                            {iss.category.replaceAll("_", " ")}
                          </span>
                          <span className="inline-flex items-center gap-1 font-mono text-indigo-300">
                            <Play className="h-2.5 w-2.5" /> {iss.timestamp_sec.toFixed(2)}s
                          </span>
                        </div>
                        <p className="mt-1 text-slate-400">{iss.description}</p>
                      </div>
                    </button>
                  ))}
                </div>
              )}

              {/* RFC 6902 Patch Checkboxes */}
              {latestReportEntry.report.patches.length > 0 && (
                <div className="space-y-2 border-t border-slate-800 pt-3">
                  <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Suggested JSON Patches ({latestReportEntry.report.patches.length})
                  </p>
                  {latestReportEntry.report.patches.map((pat) => (
                    <label
                      key={pat.patch_id}
                      className="flex items-start gap-2.5 rounded-xl border border-slate-800 bg-slate-950/70 p-2.5 text-xs cursor-pointer"
                    >
                      <input
                        type="checkbox"
                        checked={!!selectedPatches[pat.patch_id]}
                        onChange={(e) =>
                          setSelectedPatches((prev) => ({ ...prev, [pat.patch_id]: e.target.checked }))
                        }
                        className="mt-0.5 h-4 w-4 accent-emerald-500"
                      />
                      <div className="space-y-1">
                        <p className="font-medium text-slate-100">{pat.reason}</p>
                        {pat.operations.map((op, i) => (
                          <code key={i} className="block font-mono text-[10px] text-emerald-300">
                            {op.op.toUpperCase()} {op.path} → {JSON.stringify(op.value)}
                          </code>
                        ))}
                      </div>
                    </label>
                  ))}
                  <button
                    type="button"
                    onClick={handleApplySelected}
                    className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
                  >
                    Apply Selected Patches &amp; Re-Render
                  </button>
                </div>
              )}

              {/* Always offer a 1-click Auto-Refine & Re-Render button when Critique finished */}
              <div className="space-y-2 border-t border-slate-800 pt-3">
                {latestReportEntry.report.patches.length === 0 && (
                  <p className="text-[11px] text-slate-400">
                    {latestReportEntry.report.approved_as_is
                      ? "QA Critic approved this video as-is! You can still run an extra Auto-Refine pass or download your Master & <20MB MP4."
                      : "Critique logged findings above without manual JSON patch diffs — run Auto-Refine below to apply AI fixes and re-render automatically."}
                  </p>
                )}
                <button
                  type="button"
                  onClick={() => void handleRunQA("auto_refine")}
                  disabled={!activeRender}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-45"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Auto-Refine &amp; Re-Render Based on Critique (≤{maxIters}x)
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
