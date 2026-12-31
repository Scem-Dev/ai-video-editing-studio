"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Scissors,
  Clapperboard,
  Sliders,
  Sparkles,
  RefreshCw,
  FileCode2,
  Subtitles,
  Repeat,
  Film,
  Laugh,
  ArrowRight,
  Download,
  MapPin,
} from "lucide-react";
import { api } from "@/lib/api";
import type { CompositionEvent, CompositionResponse, PlannedShort, Project } from "@/lib/schemas";
import { Stage3ARollReview } from "./Stage3ARollReview";
import { Stage4AStoryboard } from "./Stage4AStoryboard";
import { Stage4BTimelineStudio } from "./Stage4BTimelineStudio";
import { VisualSwapperModal } from "./VisualSwapperModal";
import { SkillsAnimatedGalleryPanel } from "./SkillsAnimatedGalleryPanel";
import { JobProgressBar } from "./JobProgressBar";

interface StudioWorkspaceEditMotionProps {
  project: Project;
  onRefresh: () => Promise<void>;
  onEditScript: () => void;
  onRendered: () => void;
}

type SubView = "aroll" | "storyboard" | "timeline" | "skills_gallery";

export function StudioWorkspaceEditMotion({
  project,
  onRefresh,
  onEditScript,
  onRendered,
}: StudioWorkspaceEditMotionProps) {
  const [subView, setSubView] = useState<SubView>("timeline");
  const [compResp, setCompResp] = useState<CompositionResponse | null>(null);
  const [activeShortMeta, setActiveShortMeta] = useState<PlannedShort | null>(null);
  const [swapTarget, setSwapTarget] = useState<CompositionEvent | null>(null);

  // ₹0 Pause Trim Slider state
  const [pauseTrimSec, setPauseTrimSec] = useState<number>(project.pause_trim_sec ?? 0.45);
  const [removeFillers, setRemoveFillers] = useState<boolean>(true);
  const [restitchJobId, setRestitchJobId] = useState<string | null>(null);
  const [exportingDavinci, setExportingDavinci] = useState<boolean>(false);
  const [davinciNotice, setDavinciNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setPauseTrimSec(project.pause_trim_sec ?? 0.45);
  }, [project.pause_trim_sec]);

  const loadComposition = useCallback(async () => {
    try {
      const c = await api.getComposition(project.id);
      setCompResp(c);
    } catch {
      setCompResp(null);
    }
    try {
      const sp = await api.getShortsPlan(project.id);
      const found = sp.plan.shorts.find((s) => s.short_id === project.active_short_id) || sp.plan.shorts[0] || null;
      setActiveShortMeta(found);
    } catch {
      setActiveShortMeta(null);
    }
  }, [project.id, project.active_master_cut_version, project.active_short_id]);

  useEffect(() => {
    loadComposition();
  }, [loadComposition]);

  async function handleRestitchZeroApi() {
    setError(null);
    try {
      const job = await api.restitchLocalZeroApi(project.id, {
        pause_trim_sec: pauseTrimSec,
        remove_filler_words: removeFillers,
        audio_enhance_preset: project.audio_enhance_preset,
      });
      setRestitchJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to re-stitch A-roll locally");
    }
  }

  const swappableEvents = (compResp?.composition.events || []).filter(
    (ev) => ev.track !== "captions" && ev.effect_id !== "dynamic_captions"
  );

  return (
    <div className="space-y-4">
      {/* Unified Sub-Workspace Bar + 1-Click FCPXML/SRT Exports */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-3">
        <div className="inline-flex flex-wrap gap-1.5 rounded-xl border border-slate-800 bg-slate-950 p-1 text-xs">
          <button
            type="button"
            onClick={() => setSubView("aroll")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
              subView === "aroll" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
            }`}
          >
            <Scissors className="h-3.5 w-3.5" />
            A-Roll &amp; Pause Trim (₹0)
          </button>
          <button
            type="button"
            onClick={() => setSubView("storyboard")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
              subView === "storyboard" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
            }`}
          >
            <Clapperboard className="h-3.5 w-3.5" />
            Storyboard &amp; Co-Pilot
          </button>
          <button
            type="button"
            onClick={() => setSubView("timeline")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
              subView === "timeline" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
            }`}
          >
            <Sliders className="h-3.5 w-3.5" />
            Timeline, GIF &amp; B-Roll Swapper
          </button>
          <button
            type="button"
            onClick={() => setSubView("skills_gallery")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
              subView === "skills_gallery" ? "bg-amber-500 text-slate-950 font-bold" : "text-amber-200 hover:bg-slate-800"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            Skills GIF Library (117)
          </button>
        </div>

        {/* 1-Click Downloads (Before Final Critique) & External NLE Export */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {compResp?.rendered_url && (
            <>
              <a
                href={api.finalDownloadUrl(project.id, compResp.version)}
                download
                className="inline-flex items-center gap-1.5 rounded-xl bg-sky-600 px-3 py-1.5 font-semibold text-white hover:bg-sky-500"
                title="Download rendered Master MP4 right now (before final QA critique)"
              >
                <Download className="h-3.5 w-3.5" />
                Download MP4
              </a>
              <a
                href={api.finalUnder20MbDownloadUrl(project.id, compResp.version)}
                download
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-700 px-3 py-1.5 font-semibold text-white hover:bg-emerald-600"
                title="Download guaranteed <20MB compressed MP4 (before final QA critique)"
              >
                <Download className="h-3.5 w-3.5" />
                &lt;20MB MP4
              </a>
            </>
          )}
          <button
            type="button"
            disabled={exportingDavinci}
            onClick={async () => {
              setError(null);
              setDavinciNotice(null);
              setExportingDavinci(true);
              try {
                const res = await api.exportDavinciPackage(project.id, compResp?.version, true);
                setDavinciNotice(
                  `DaVinci Resolve editable package saved to: ${res.package_dir} (${res.alpha_overlay_clips_count ?? 0} transparent ProRes 4444 layers, ${res.broll_clips_count ?? 0} B-roll/AI videos, ${res.sfx_files_count ?? 0} SFX, ${res.luts_count ?? 0} .cube LUTs)`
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
            className="inline-flex items-center gap-1.5 rounded-xl border border-violet-500/50 bg-violet-950/45 px-3 py-1.5 font-semibold text-violet-100 hover:bg-violet-600 hover:text-white disabled:opacity-50"
            title="Export complete editable DaVinci Resolve project (FCPXML 1.10 + ProRes 4444 alpha overlays + B-roll/AI images/videos + SFX/Music WAVs + .cube LUTs + SRT, ₹0)"
          >
            <Film className="h-3.5 w-3.5" />
            {exportingDavinci ? "Building Resolve Package..." : "DaVinci Resolve Package (₹0)"}
          </button>
          <a
            href={api.fcpxmlExportUrl(project.id, compResp?.version)}
            download
            className="inline-flex items-center gap-1.5 rounded-xl border border-sky-500/40 bg-sky-950/35 px-3 py-1.5 font-semibold text-sky-200 hover:bg-sky-600 hover:text-white"
            title="Export lightweight FCPXML 1.10 timeline only (₹0)"
          >
            <FileCode2 className="h-3.5 w-3.5" />
            FCPXML
          </a>
          <a
            href={api.srtExportUrl(project.id, compResp?.version)}
            download
            className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-950/35 px-3 py-1.5 font-semibold text-emerald-200 hover:bg-emerald-600 hover:text-white"
            title="Download clean broadcast .srt subtitles (₹0)"
          >
            <Subtitles className="h-3.5 w-3.5" />
            .SRT
          </a>
          <button
            type="button"
            onClick={() => {
              if (subView === "aroll") setSubView("storyboard");
              else if (subView === "storyboard") setSubView("timeline");
              else onRendered();
            }}
            className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-1.5 font-bold text-white hover:bg-emerald-500"
          >
            {subView === "aroll"
              ? "Next: Storyboard"
              : subView === "storyboard"
                ? "Next: Timeline & Swapper"
                : "Next: 4. Export & QA"}
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Active Short Cold-Viewer Context Status Strip (when AI bridged context for cold viewers) */}
      {activeShortMeta &&
        activeShortMeta.context_strategy &&
        activeShortMeta.context_strategy !== "native_clear" && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-500/35 bg-amber-950/20 px-3.5 py-2 text-xs">
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/20 px-2 py-0.5 font-mono text-[10px] font-bold text-amber-300">
                <MapPin className="h-3 w-3" />
                {activeShortMeta.context_strategy.replace(/_/g, " ").toUpperCase()}
              </span>
              {activeShortMeta.opening_context_location && (
                <span className="font-mono text-[11px] font-semibold text-amber-200">
                  {activeShortMeta.opening_context_location}
                </span>
              )}
              {(activeShortMeta.opening_context_question || activeShortMeta.opening_context_headline) && (
                <span className="truncate text-slate-200">
                  &ldquo;{activeShortMeta.opening_context_question || activeShortMeta.opening_context_headline}&rdquo;
                </span>
              )}
              {activeShortMeta.voiceover_bridge_source && activeShortMeta.voiceover_bridge_source !== "none" && (
                <span className="rounded-full bg-fuchsia-500/20 px-2 py-0.5 text-[10px] font-semibold text-fuchsia-200">
                  3s Voiceover Bridge Active ({activeShortMeta.voiceover_bridge_source.replace(/_/g, " ")})
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={onEditScript}
              className="shrink-0 text-[11px] font-semibold text-amber-300 hover:text-amber-200 hover:underline"
            >
              Edit Context / Voiceover →
            </button>
          </div>
        )}

      {davinciNotice && (
        <div className="rounded-xl border border-violet-500/40 bg-violet-950/35 px-4 py-2.5 text-xs text-violet-100">
          ✓ {davinciNotice}
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* ₹0 Instant Pause Trim & Audio Re-Stitch Strip (in A-Roll sub-view) */}
      {subView === "aroll" && (
        <div className="space-y-4">
          <div className="rounded-2xl border border-emerald-500/30 bg-emerald-950/15 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-emerald-400" />
                  Zero-Cost Local Pause Trim &amp; Stage-Mic Re-Stitch
                </h3>
                <p className="text-xs text-slate-400">
                  Tighten silence pauses &amp; apply <code className="font-mono text-emerald-300">{project.audio_enhance_preset}</code>{" "}
                  directly on local FFmpeg — <strong className="text-emerald-300">₹0 API credits</strong>.
                </p>
              </div>
              <button
                type="button"
                onClick={handleRestitchZeroApi}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Re-Stitch A-Roll Locally (₹0)
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-5 text-xs text-slate-200">
              <label className="flex items-center gap-2.5">
                <span>Trim pauses longer than:</span>
                <input
                  type="range"
                  min={0.15}
                  max={1.5}
                  step={0.05}
                  value={pauseTrimSec}
                  onChange={(e) => setPauseTrimSec(Number(e.target.value))}
                  className="w-40 accent-emerald-500"
                />
                <span className="font-mono font-bold text-emerald-300">{pauseTrimSec.toFixed(2)}s</span>
              </label>
              <label className="inline-flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={removeFillers}
                  onChange={(e) => setRemoveFillers(e.target.checked)}
                  className="h-3.5 w-3.5 accent-emerald-500"
                />
                <span>Remove filler words (um / uh)</span>
              </label>
            </div>

            <JobProgressBar
              jobId={restitchJobId}
              onComplete={async () => {
                await onRefresh();
                await loadComposition();
              }}
            />
          </div>

          <Stage3ARollReview
            key={`${project.id}_aroll_${project.active_master_cut_version ?? 0}`}
            project={project}
            onEditScript={onEditScript}
            onAdvanceToStoryboard={() => setSubView("storyboard")}
          />
        </div>
      )}

      {/* Storyboard Sub-view */}
      {subView === "storyboard" && (
        <Stage4AStoryboard
          key={`${project.id}_sb_${project.active_master_cut_version ?? 0}`}
          project={project}
          onRefresh={onRefresh}
          onApprovedToTimeline={() => {
            setSubView("timeline");
            loadComposition();
          }}
        />
      )}

      {/* Timeline + ₹0 Visual GIF & 3-Mode B-Roll/Meme Swapper Sub-view */}
      {subView === "timeline" && (
        <div className="space-y-4">
          {swappableEvents.length > 0 && (
            <div className="rounded-2xl border border-indigo-500/30 bg-indigo-950/15 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                    <Repeat className="h-4 w-4 text-indigo-400" />
                    Quick ₹0 Visual Swapper — Motion Graphics GIFs, B-Rolls &amp; Comedy Memes
                  </h3>
                  <p className="text-xs text-slate-400">
                    Click any card below to visually swap its animated graphic (with looping GIF preview), blacklist a
                    graphic, or swap a B-roll/Comedy Meme with 3-mode audio &amp; A-roll pause control — zero API cost.
                  </p>
                </div>
                <span className="rounded-full border border-emerald-500/40 bg-emerald-950/40 px-2.5 py-1 text-[11px] font-semibold text-emerald-300">
                  {swappableEvents.length} swappable cue(s)
                </span>
              </div>

              <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {swappableEvents.map((ev) => {
                  const mode = ev.parameters?.insert_mode as string | undefined;
                  const isComedyPause = mode === "cutaway_insert_pause_aroll";
                  const isDucked = mode === "overlay_ducked_sfx";
                  const isBroll = ev.track === "b_roll" || ev.effect_id.includes("b_roll");
                  return (
                    <div
                      key={ev.event_id}
                      className="flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-xs"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          {isComedyPause ? (
                            <Laugh className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                          ) : isBroll ? (
                            <Film className="h-3.5 w-3.5 shrink-0 text-sky-400" />
                          ) : (
                            <Sparkles className="h-3.5 w-3.5 shrink-0 text-indigo-400" />
                          )}
                          <span className="truncate font-semibold text-white">{ev.effect_id}</span>
                        </div>
                        <p className="mt-0.5 text-[10px] text-slate-400 font-mono">
                          {ev.start_sec.toFixed(1)}s–{ev.end_sec.toFixed(1)}s · {ev.track}
                          {isComedyPause ? " · PAUSE A-ROLL" : isDucked ? " · DUCKED SFX" : ""}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => setSwapTarget(ev)}
                        className="shrink-0 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-indigo-500"
                      >
                        Swap (₹0)
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <Stage4BTimelineStudio
            key={`${project.id}_tl_${project.active_master_cut_version ?? 0}_${compResp?.version ?? 0}`}
            project={project}
            onRefresh={async () => {
              await onRefresh();
              await loadComposition();
            }}
            onRendered={onRendered}
          />
        </div>
      )}

      {/* Visible Animated Skills GIF Library Sub-view */}
      {subView === "skills_gallery" && (
        <SkillsAnimatedGalleryPanel brandId={project.brand_profile_id} />
      )}

      {/* Visual GIF / B-Roll / Comedy Meme Swapper Modal */}
      {swapTarget && (
        <VisualSwapperModal
          project={project}
          event={swapTarget}
          compositionVersion={compResp?.version}
          onClose={() => setSwapTarget(null)}
          onSwapped={async () => {
            await loadComposition();
            await onRefresh();
          }}
        />
      )}
    </div>
  );
}
