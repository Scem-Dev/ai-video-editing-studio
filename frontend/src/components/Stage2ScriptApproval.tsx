"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  FileText,
  Sparkles,
  Play,
  ArrowUp,
  ArrowDown,
  Scissors,
  Check,
  Eye,
  EyeOff,
  Layers,
  Clapperboard,
  ExternalLink,
  Download,
  ArrowRight,
  ChevronDown,
  ChevronUp,
} from "lucide-react";
import { API_BASE, api, mediaUrl } from "@/lib/api";
import type {
  ApprovedScript,
  Project,
  ScriptProposal,
  ScriptSegment,
  ShortsPlan,
  StitchedShortStatus,
  TakeOption,
  VoiceProfilesResponse,
} from "@/lib/schemas";
import { ClonedVoiceSetupBar, type StrategyFilter } from "./ClonedVoiceSetupBar";
import { ColdViewerContextCard } from "./ColdViewerContextCard";
import { JobProgressBar } from "./JobProgressBar";
import { StageAIPromptBox } from "./StageAIPromptBox";

interface Stage2ScriptApprovalProps {
  project: Project;
  onRefresh: () => Promise<void>;
  onStitched: () => void;
}

export function Stage2ScriptApproval({ project, onRefresh, onStitched }: Stage2ScriptApprovalProps) {
  const router = useRouter();
  const [hasTranscript, setHasTranscript] = useState(false);
  const [transcriptsDir, setTranscriptsDir] = useState<string | null>(null);
  const [fullTranscriptTxtUrl, setFullTranscriptTxtUrl] = useState<string | null>(null);
  const [txtFileCount, setTxtFileCount] = useState<number>(0);
  const [proposal, setProposal] = useState<ScriptProposal | null>(null);
  const [shortsPlan, setShortsPlan] = useState<ShortsPlan | null>(null);
  const [voiceInfo, setVoiceInfo] = useState<VoiceProfilesResponse | null>(null);
  const [stitchedShorts, setStitchedShorts] = useState<StitchedShortStatus[]>([]);
  const [selectedShortIds, setSelectedShortIds] = useState<Record<string, boolean>>({});
  const [expandedShortId, setExpandedShortId] = useState<string | null>(null);
  const [tierFilter, setTierFilter] = useState<"all" | "1_min" | "1_5_min" | "2_min" | "3_min">("all");
  const [strategyFilter, setStrategyFilter] = useState<StrategyFilter>("all");
  const [numShorts, setNumShorts] = useState<number>(0); // 0 = Auto (Max 1m + 2m + 3m stories)
  const [maxShortSec, setMaxShortSec] = useState<number>(0); // 0 = All Tiers Together (Max 1m + 2m + 3m)
  const [segments, setSegments] = useState<ScriptSegment[]>([]);
  const [cutPaddingPreset, setCutPaddingPreset] = useState<"tight" | "natural" | "custom">("tight");
  const [cutPaddingMs, setCutPaddingMs] = useState<number>(50);
  const [crossfadeMs, setCrossfadeMs] = useState<number>(20);
  const [denoiseEnabled, setDenoiseEnabled] = useState<boolean>(true);
  const [removePausesOverSec, setRemovePausesOverSec] = useState<number | null>(0.45);
  const [removeFillerWords, setRemoveFillerWords] = useState<boolean>(true);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeJobKind, setActiveJobKind] = useState<
    "transcribe" | "analyze" | "shorts" | "stitch" | "stitch_all" | null
  >(null);
  const [transcribeEngine, setTranscribeEngine] = useState<"auto" | "gemini" | "whisper">("auto");
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [previewAssetId, setPreviewAssetId] = useState<string | null>(null);
  const [previewRange, setPreviewRange] = useState<{ start: number; end: number } | null>(null);
  const [expandedTakesSegId, setExpandedTakesSegId] = useState<string | null>(null);
  const [dragIdx, setDragIdx] = useState<number | null>(null);

  const rawVideos = project.assets.filter((a) => a.role === "raw_video");

  const loadExisting = useCallback(async () => {
    try {
      const trRes = await api.getTranscript(project.id);
      setHasTranscript(true);
      setTranscriptsDir(trRes.transcripts_dir || null);
      setFullTranscriptTxtUrl(trRes.full_transcript_txt_url || null);
      setTxtFileCount(trRes.txt_files?.length || 0);
    } catch {
      setHasTranscript(false);
    }
    try {
      const res = await api.getScriptProposal(project.id);
      setProposal(res.proposal);
      setSegments(res.proposal.segments);
      setCutPaddingPreset(res.proposal.cut_padding_preset);
      setCutPaddingMs(res.proposal.cut_padding_ms);
    } catch {
      setProposal(null);
    }
    try {
      const sp = await api.getShortsPlan(project.id);
      setShortsPlan(sp.plan);
      setStitchedShorts(sp.stitched_shorts || []);
      const savedSel = project.selected_short_ids;
      const hasSaved = Array.isArray(savedSel) && savedSel.length > 0;
      const savedSet = new Set(savedSel || []);
      setSelectedShortIds((prev) => {
        // Keep live user toggles once initialized; on first mount hydrate from saved backend selection!
        if (Object.keys(prev).length > 0) {
          const next: Record<string, boolean> = {};
          for (const sh of sp.plan.shorts) {
            next[sh.short_id] = prev[sh.short_id] ?? false;
          }
          return next;
        }
        const next: Record<string, boolean> = {};
        for (const sh of sp.plan.shorts) {
          next[sh.short_id] = hasSaved ? savedSet.has(sh.short_id) : true;
        }
        return next;
      });
    } catch {
      setShortsPlan(null);
      setStitchedShorts([]);
    }
  }, [project.id]); // eslint-disable-line react-hooks/exhaustive-deps

  async function persistShortSelection(nextMap: Record<string, boolean>) {
    setSelectedShortIds(nextMap);
    if (!shortsPlan) return;
    const chosenIds = shortsPlan.shorts
      .filter((sh) => nextMap[sh.short_id] === true)
      .map((sh) => sh.short_id);
    try {
      await api.updateProject(project.id, { selected_short_ids: chosenIds });
      await onRefresh();
    } catch {
      // non-blocking
    }
  }

  const loadVoiceProfiles = useCallback(async () => {
    try {
      const vp = await api.getVoiceProfiles(project.id);
      setVoiceInfo(vp);
    } catch {
      // non-blocking
    }
  }, [project.id]);

  useEffect(() => {
    loadExisting();
    loadVoiceProfiles();
  }, [loadExisting, loadVoiceProfiles]);

  const activeAsset = rawVideos.find((v) => v.id === previewAssetId) || rawVideos[0] || null;
  const activeVideoSrc = mediaUrl(
    activeAsset?.proxy_url || activeAsset?.synced_url || activeAsset?.original_url
  );

  function previewTake(take: TakeOption) {
    setPreviewAssetId(take.asset_id);
    setPreviewRange({ start: take.start_sec, end: take.end_sec });
    const el = videoRef.current;
    if (el && activeAsset?.id === take.asset_id) {
      el.currentTime = take.start_sec;
      el.play().catch(() => {});
    }
  }

  useEffect(() => {
    const el = videoRef.current;
    if (!el || !previewRange) return;
    const onLoaded = () => {
      el.currentTime = previewRange.start;
      el.play().catch(() => {});
    };
    const onTimeUpdate = () => {
      if (el.currentTime >= previewRange.end) {
        el.pause();
      }
    };
    el.addEventListener("loadeddata", onLoaded);
    el.addEventListener("timeupdate", onTimeUpdate);
    return () => {
      el.removeEventListener("loadeddata", onLoaded);
      el.removeEventListener("timeupdate", onTimeUpdate);
    };
  }, [previewRange, activeVideoSrc]);

  async function handleTranscribe() {
    setError(null);
    setNotice(null);
    try {
      const job = await api.startTranscription(project.id, transcribeEngine);
      setActiveJobKind("transcribe");
      setActiveJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start transcription");
    }
  }

  async function handleAnalyze() {
    setError(null);
    setNotice(null);
    try {
      const job = await api.startScriptDirector(project.id);
      setActiveJobKind("analyze");
      setActiveJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run Script Director AI");
    }
  }

  async function handlePlanShorts() {
    setError(null);
    setNotice(null);
    try {
      const isMultiTier = maxShortSec === 0;
      const effMax = isMultiTier ? 120 : maxShortSec;
      const job = await api.planShorts(project.id, numShorts > 0 ? numShorts : null, effMax, isMultiTier);
      setActiveJobKind("shorts");
      setActiveJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to plan multiple Shorts");
    }
  }

  async function handleBatchStitchAll() {
    if (!shortsPlan) return;
    const chosenIds = shortsPlan.shorts
      .filter((sh) => selectedShortIds[sh.short_id] !== false && sh.segments.some((seg) => seg.included))
      .map((sh) => sh.short_id);
    if (chosenIds.length === 0) {
      setError("Select at least one Short (with at least 1 included segment) to batch stitch.");
      return;
    }
    setError(null);
    setNotice(null);
    try {
      const job = await api.batchStitchShorts(project.id, {
        selected_short_ids: chosenIds,
        shorts_override: shortsPlan.shorts,
        cut_padding_preset: cutPaddingPreset,
        cut_padding_ms: cutPaddingMs,
        crossfade_ms: crossfadeMs,
        denoise_enabled: denoiseEnabled,
        remove_pauses_over_sec: removePausesOverSec,
        remove_filler_words: removeFillerWords,
      });
      setActiveJobKind("stitch_all");
      setActiveJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to batch stitch Shorts");
    }
  }

  async function handleProceedWithShort(shortId: string) {
    setError(null);
    try {
      await api.activatePlannedShort(project.id, shortId);
      await onRefresh();
      onStitched();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to activate Short");
    }
  }

  function toggleShortSegment(shortId: string, segId: string) {
    if (!shortsPlan) return;
    setShortsPlan({
      ...shortsPlan,
      shorts: shortsPlan.shorts.map((sh) =>
        sh.short_id === shortId
          ? {
              ...sh,
              segments: sh.segments.map((sg) =>
                sg.segment_id === segId ? { ...sg, included: !sg.included } : sg
              ),
            }
          : sh
      ),
    });
  }

  async function handleLoadShort(shortId: string) {
    setError(null);
    try {
      const res = await api.loadPlannedShort(project.id, shortId);
      setNotice(`Loaded "${res.loaded_short_title}" into Script Editor below — review and click Approve & Stitch!`);
      await loadExisting();
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load planned Short");
    }
  }

  async function handleSpawnProject(shortId: string) {
    setError(null);
    try {
      const created = await api.spawnShortProject(project.id, shortId);
      router.push(`/projects/${created.project_id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create Short project");
    }
  }

  async function handleApproveAndStitch() {
    if (!proposal) return;
    const included = segments.filter((s) => s.included);
    if (included.length === 0) {
      setError("Keep at least one script segment included before stitching.");
      return;
    }
    setError(null);
    const payload: ApprovedScript = {
      schema_version: "1.0",
      project_id: project.id,
      transcript_version: proposal.transcript_version,
      detected_languages: proposal.detected_languages || [],
      key_points_covered: proposal.key_points_covered || [],
      cut_padding_preset: cutPaddingPreset,
      cut_padding_ms: cutPaddingMs,
      segments: segments.map((s, idx) => ({ ...s, order: idx })),
      approved_by_user: true,
      denoise_enabled: denoiseEnabled,
      crossfade_ms: crossfadeMs,
      target_lufs: -14.0,
      remove_pauses_over_sec: removePausesOverSec,
      remove_filler_words: removeFillerWords,
      excluded_word_ids: [],
    };
    try {
      const job = await api.approveAndStitch(project.id, payload);
      setActiveJobKind("stitch");
      setActiveJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to trigger A-roll stitching");
    }
  }

  function moveSegment(fromIdx: number, toIdx: number) {
    if (toIdx < 0 || toIdx >= segments.length || fromIdx === toIdx) return;
    const copy = [...segments];
    const [moved] = copy.splice(fromIdx, 1);
    copy.splice(toIdx, 0, moved);
    setSegments(copy.map((s, i) => ({ ...s, order: i })));
  }

  function updateSegment(segId: string, patch: Partial<ScriptSegment>) {
    setSegments((prev) => prev.map((s) => (s.segment_id === segId ? { ...s, ...patch } : s)));
  }

  function selectPaddingPreset(preset: "tight" | "natural" | "custom") {
    setCutPaddingPreset(preset);
    if (preset === "tight") setCutPaddingMs(40);
    if (preset === "natural") setCutPaddingMs(120);
  }

  return (
    <div className="space-y-6">
      {/* Header & Pipeline Controls */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div>
          <h2 className="text-lg font-semibold text-white">Stage 2: AI Script Approval & Multi-Short Planner</h2>
          <p className="text-sm text-slate-400">
            Transcribe raw clips, auto-cut pauses/fillers & repeated takes, or split the same shoot into 2–5 viral Shorts under 60s.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={transcribeEngine}
            onChange={(e) => setTranscribeEngine(e.target.value as "auto" | "gemini" | "whisper")}
            className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200"
            title="Transcription engine"
          >
            <option value="auto">Recommended: Gemini Audio (Best for Tamil/Tanglish/Names)</option>
            <option value="gemini">Force Gemini Cloud Audio (3.5 Flash-Lite)</option>
            <option value="whisper">Local Whisper (Offline — English Only)</option>
          </select>
          <button
            type="button"
            onClick={handleTranscribe}
            disabled={rawVideos.length === 0}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm font-medium text-slate-100 hover:border-indigo-500 disabled:opacity-40"
          >
            <FileText className="h-4 w-4 text-indigo-400" />
            {hasTranscript ? "Re-Transcribe" : "1. Transcribe Clips"}
          </button>
          <button
            type="button"
            onClick={handleAnalyze}
            disabled={!hasTranscript}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-3.5 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
          >
            <Sparkles className="h-4 w-4" />
            {proposal ? "Re-Run Single Cut" : "2. Single Clean Cut"}
          </button>
        </div>
      </div>

      {/* Incremental Local Disk Cache & Timestamped .txt Status */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-950/60 px-4 py-2.5 text-xs text-slate-300">
        <div>
          <span className="font-medium text-emerald-300">Low-Memory Incremental Save Active:</span> Each clip&apos;s
          audio is extracted with <code className="font-mono text-slate-200">-vn</code> (no 4K video decode) and saved
          one-by-one as timestamped <code className="font-mono text-slate-200">.txt</code> +{" "}
          <code className="font-mono text-slate-200">.json</code> files in{" "}
          <code className="font-mono text-indigo-300">
            {transcriptsDir || `storage/projects/${project.id}/transcripts/`}
          </code>
          {txtFileCount > 0 ? ` (${txtFileCount} .txt files saved — $0 API cost on resume/re-run)` : ""}.
        </div>
        {fullTranscriptTxtUrl && (
          <a
            href={mediaUrl(fullTranscriptTxtUrl) || "#"}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-950/40 px-3 py-1 font-medium text-indigo-200 hover:bg-indigo-600 hover:text-white"
          >
            <FileText className="h-3.5 w-3.5" />
            Open Timestamped .txt
          </a>
        )}
      </div>

      {/* AI Script Co-Pilot Prompt + Per-Clip Frame Intelligence */}
      {hasTranscript && (shortsPlan || proposal) && (
        <StageAIPromptBox
          projectId={project.id}
          stage="script"
          targets={(shortsPlan?.shorts || []).map((sh, i) => ({
            id: sh.short_id,
            label: `Short #${i + 1}: ${sh.title} (${sh.estimated_duration_sec.toFixed(0)}s)`,
          }))}
          onApplied={async (msg) => {
            await loadExisting();
            await onRefresh();
            if (msg) setNotice(msg);
          }}
        />
      )}

      {/* Multi-Short Story Planner + Batch Stitch All + Per-Short Download & Proceed */}
      {hasTranscript && (
        <div className="rounded-2xl border border-indigo-500/30 bg-indigo-950/20 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
                <Clapperboard className="h-4 w-4 text-indigo-400" />
                Multi-Short Story Planner (Max 1m, 2m &amp; 3m Stories + Hook/Angle Remixes)
              </h3>
              <p className="text-xs text-slate-400">
                Mines your entire shoot for the maximum number of 1-min (&le;60s), 2-min (&le;120s), and 3-min (&le;180s)
                stories—freely remixing hooks &amp; content across videos so every cut has a clear Start &rarr; Middle
                Story &rarr; Ending.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={numShorts}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setNumShorts(val);
                  if (val === 0) setMaxShortSec(0);
                }}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200"
                title="How many videos to extract"
              >
                <option value={0}>Auto (Maximum 1m + 2m + 3m Stories)</option>
                {[3, 5, 8, 12, 16, 20, 30].map((n) => (
                  <option key={n} value={n}>
                    Up to {n} Videos
                  </option>
                ))}
              </select>
              <select
                value={maxShortSec}
                onChange={(e) => setMaxShortSec(Number(e.target.value))}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200"
                title="Duration tiers to evaluate"
              >
                <option value={0}>All Tiers Together (Max 1m + 2m + 3m)</option>
                <option value={60}>Only &le; 1 Min (60s Shorts)</option>
                <option value={120}>Only &le; 2 Min (120s Videos)</option>
                <option value={180}>Only &le; 3 Min (180s Deep-Dives)</option>
                <option value={45}>Only &le; 45s Fast Reels</option>
              </select>
              <button
                type="button"
                onClick={handlePlanShorts}
                className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {shortsPlan ? "Re-Analyze Max (1m + 2m + 3m)" : "Auto-Extract Max (1m + 2m + 3m)"}
              </button>
            </div>
          </div>

          {shortsPlan && shortsPlan.shorts.length > 0 && (
            <>
              {/* Batch Approval & Stitch-All Control Bar */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/35 bg-emerald-950/25 px-4 py-3">
                <div className="space-y-0.5">
                  <p className="text-xs font-semibold text-white">
                    {shortsPlan.shorts.length} Complete-Story Short(s) Found Across Duration Tiers
                    {shortsPlan.total_raw_speech_sec > 0
                      ? ` (${Math.round(shortsPlan.total_raw_speech_sec)}s active speech analyzed)`
                      : ""}
                  </p>
                  <p className="text-[11px] text-slate-300">
                    Shared dialogue across different story cuts is kept whenever needed so each Short stands 100% on its
                    own. Uncheck any you skip, then click{" "}
                    <strong className="text-emerald-300">Approve &amp; Stitch All Selected Shorts</strong>.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      const allChecked = shortsPlan.shorts.every((s) => selectedShortIds[s.short_id] !== false);
                      const next: Record<string, boolean> = {};
                      for (const s of shortsPlan.shorts) next[s.short_id] = !allChecked;
                      void persistShortSelection(next);
                    }}
                    className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 hover:border-slate-500"
                  >
                    Toggle All
                  </button>
                  <button
                    type="button"
                    onClick={handleBatchStitchAll}
                    className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white shadow hover:bg-emerald-500"
                  >
                    <Scissors className="h-4 w-4" />
                    Approve &amp; Stitch All Selected Shorts (
                    {shortsPlan.shorts.filter((s) => selectedShortIds[s.short_id] !== false).length})
                  </button>
                </div>
              </div>

              {/* Global Cold-Viewer Clarity Summary & 1-Time Speaker Voice Cloning Bar */}
              <ClonedVoiceSetupBar
                projectId={project.id}
                shorts={shortsPlan.shorts}
                voiceInfo={voiceInfo}
                strategyFilter={strategyFilter}
                onStrategyFilterChange={setStrategyFilter}
                onVoiceProfilesUpdated={loadVoiceProfiles}
              />

              {/* Duration Tier Filter Pills (All / 1 Min / 2 Min / 3 Min) */}
              <div className="flex flex-wrap items-center gap-2 text-xs">
                {(
                  [
                    { id: "all", label: `All Tiers (${shortsPlan.shorts.length})` },
                    {
                      id: "1_min",
                      label: `1 Min ≤60s (${shortsPlan.shorts.filter((s) => s.duration_tier === "1_min").length})`,
                    },
                    ...(shortsPlan.shorts.some((s) => s.duration_tier === "1_5_min")
                      ? [
                          {
                            id: "1_5_min" as const,
                            label: `1.5 Min ≤90s (${shortsPlan.shorts.filter((s) => s.duration_tier === "1_5_min").length})`,
                          },
                        ]
                      : []),
                    {
                      id: "2_min",
                      label: `2 Min ≤120s (${shortsPlan.shorts.filter((s) => s.duration_tier === "2_min").length})`,
                    },
                    {
                      id: "3_min",
                      label: `3 Min ≤180s (${shortsPlan.shorts.filter((s) => s.duration_tier === "3_min").length})`,
                    },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setTierFilter(tab.id)}
                    className={`rounded-full px-3 py-1 font-medium transition ${
                      tierFilter === tab.id
                        ? "bg-indigo-600 text-white"
                        : "border border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-600"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {/* Planned & Stitched Shorts Cards */}
              <div className="grid gap-4 md:grid-cols-2">
                {shortsPlan.shorts
                  .filter((sh) => tierFilter === "all" || sh.duration_tier === tierFilter)
                  .filter((sh) => {
                    if (strategyFilter === "all") return true;
                    const stg = sh.context_strategy || "native_clear";
                    if (strategyFilter === "needs_bridge") return stg === "voiceover_bridge_plus_banner";
                    if (strategyFilter === "bridged") return stg !== "native_clear";
                    return stg === "native_clear";
                  })
                  .map((sh, sIdx) => {
                  const st = stitchedShorts.find((x) => x.short_id === sh.short_id);
                  const isStitched = Boolean(st?.master_cut_version);
                  const isChecked = selectedShortIds[sh.short_id] !== false;
                  const stitchedVideoUrl = mediaUrl(st?.a_roll_proxy_url || st?.a_roll_url);
                  const cutsExpanded = expandedShortId === sh.short_id;
                  const includedCuts = sh.segments.filter((sg) => sg.included).length;
                  const tierBadge =
                    sh.duration_tier === "3_min"
                      ? { label: "3 MIN · ≤180s", cls: "bg-rose-500/20 text-rose-300" }
                      : sh.duration_tier === "2_min"
                        ? { label: "2 MIN · ≤120s", cls: "bg-purple-500/20 text-purple-300" }
                        : sh.duration_tier === "1_5_min"
                          ? { label: "1.5 MIN · ≤90s", cls: "bg-sky-500/20 text-sky-300" }
                          : { label: "1 MIN · ≤60s", cls: "bg-amber-500/20 text-amber-300" };

                  return (
                    <div
                      key={sh.short_id}
                      className={`flex flex-col justify-between rounded-2xl border p-4 space-y-3 transition ${
                        st?.is_active
                          ? "border-emerald-500/60 bg-slate-950/90 ring-1 ring-emerald-500/30"
                          : isChecked
                            ? "border-slate-800 bg-slate-950/80"
                            : "border-slate-800/50 bg-slate-950/40 opacity-60"
                      }`}
                    >
                      <div className="space-y-2.5">
                        {/* Top Badges & Checkbox */}
                        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                          <label className="inline-flex cursor-pointer items-center gap-2">
                            <input
                              type="checkbox"
                              checked={isChecked}
                              onChange={(e) => {
                                const next = {
                                  ...selectedShortIds,
                                  [sh.short_id]: e.target.checked,
                                };
                                void persistShortSelection(next);
                              }}
                              className="h-4 w-4 accent-emerald-500"
                            />
                            <span className={`rounded-full px-2 py-0.5 font-mono font-semibold ${tierBadge.cls}`}>
                              {tierBadge.label}
                            </span>
                            <span className="rounded-full bg-indigo-500/15 px-2 py-0.5 font-mono text-indigo-300">
                              {st?.stitched_duration_sec
                                ? `${st.stitched_duration_sec.toFixed(1)}s stitched`
                                : `~${Math.round(sh.estimated_duration_sec)}s`}{" "}
                              · {includedCuts} cuts
                            </span>
                          </label>

                          <div className="flex items-center gap-1.5 font-mono">
                            <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                              Story {(sh.completeness_score ?? 9.0).toFixed(1)}/10
                            </span>
                            <span className="text-amber-300">Hook {sh.retention_score.toFixed(1)}/10</span>
                          </div>
                        </div>

                        {/* Title + Progress Pill */}
                        <div className="flex items-start justify-between gap-2">
                          <p className="text-sm font-semibold text-white">
                            #{sIdx + 1} · {sh.title}
                          </p>
                          {isStitched && (
                            <span className="shrink-0 rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-emerald-300">
                              {st?.stage_progress === "rendered"
                                ? "Final Rendered ✓"
                                : st?.is_active
                                  ? "Active Short ✓"
                                  : "Stitched Ready"}
                            </span>
                          )}
                        </div>

                        {/* Clear 3-Beat Complete Story Preview (Starting -> Middle Story -> Ending) */}
                        <div className="rounded-xl border border-slate-800/90 bg-slate-900/70 p-2.5 text-xs space-y-1">
                          <p className="text-slate-200">
                            <span className="font-semibold text-amber-300">Starting:</span> &ldquo;
                            {sh.opening_setup || sh.hook_line}&rdquo;
                          </p>
                          {sh.middle_story && (
                            <p className="text-slate-300">
                              <span className="font-semibold text-indigo-300">Middle Story:</span> {sh.middle_story}
                            </p>
                          )}
                          {sh.closing_payoff && (
                            <p className="text-slate-200">
                              <span className="font-semibold text-emerald-300">Ending:</span> &ldquo;
                              {sh.closing_payoff}&rdquo;
                            </p>
                          )}
                          {sh.key_points_covered && sh.key_points_covered.length > 0 && (
                            <div className="flex flex-wrap gap-1 pt-1">
                              {sh.key_points_covered.map((kp, kpIdx) => (
                                <span
                                  key={`${sh.short_id}_kp_${kpIdx}`}
                                  className="rounded-md border border-slate-700/80 bg-slate-950/80 px-1.5 py-0.5 text-[10px] text-slate-300"
                                >
                                  ✓ {kp}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>

                        {/* Cold-Viewer Clarity Audit, AI Context Strategy & 3s Speaker-Voice Intro Bridge */}
                        <ColdViewerContextCard
                          projectId={project.id}
                          short={sh}
                          voiceInfo={voiceInfo}
                          onUpdated={loadExisting}
                          onVoiceProfilesUpdated={loadVoiceProfiles}
                        />

                        {/* Inline Stitched Video Player (once batch-stitched!) */}
                        {stitchedVideoUrl && (
                          <div className="flex justify-center rounded-xl bg-black/90 p-1.5">
                            <video
                              key={`${sh.short_id}_${st?.master_cut_version}`}
                              src={stitchedVideoUrl}
                              controls
                              preload="metadata"
                              className="max-h-64 rounded-lg bg-black object-contain"
                            />
                          </div>
                        )}

                        {/* Expandable Segment Cuts Inspector */}
                        <div>
                          <button
                            type="button"
                            onClick={() => setExpandedShortId(cutsExpanded ? null : sh.short_id)}
                            className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-300 hover:text-indigo-200"
                          >
                            {cutsExpanded ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                            {cutsExpanded ? "Hide Segment Cuts" : `Inspect / Toggle ${sh.segments.length} Cuts`}
                          </button>

                          {cutsExpanded && (
                            <div className="mt-2 max-h-44 space-y-1.5 overflow-y-auto rounded-xl border border-slate-800 bg-slate-900/80 p-2">
                              {sh.segments.map((sg, sgIdx) => {
                                const tk = sg.takes.find((t) => t.take_id === sg.selected_take_id) || sg.takes[0];
                                return (
                                  <div
                                    key={sg.segment_id}
                                    className={`flex items-start justify-between gap-2 rounded-lg border px-2 py-1.5 text-[11px] ${
                                      sg.included
                                        ? "border-slate-800 bg-slate-950/70 text-slate-200"
                                        : "border-slate-800/40 bg-slate-950/30 text-slate-500 line-through"
                                    }`}
                                  >
                                    <div className="space-y-0.5">
                                      <div className="flex flex-wrap items-center gap-1.5">
                                        <span className="font-mono text-[10px] text-indigo-300">
                                          Cut #{sgIdx + 1} ({tk.start_sec.toFixed(1)}s–{tk.end_sec.toFixed(1)}s)
                                        </span>
                                        {sg.point_label && (
                                          <span className="rounded bg-emerald-500/15 px-1.5 py-0.2 text-[10px] font-medium text-emerald-300">
                                            {sg.point_label}
                                          </span>
                                        )}
                                      </div>
                                      <p>{sg.text}</p>
                                      {sg.english_translation && sg.english_translation !== sg.text && (
                                        <p className="text-[10px] italic text-sky-300/90">
                                          EN: {sg.english_translation}
                                        </p>
                                      )}
                                    </div>
                                    <div className="flex shrink-0 items-center gap-1">
                                      <button
                                        type="button"
                                        onClick={() => previewTake(tk)}
                                        className="rounded bg-slate-800 p-1 text-indigo-300 hover:bg-indigo-600 hover:text-white"
                                        title="Preview raw take"
                                      >
                                        <Play className="h-3 w-3" />
                                      </button>
                                      <button
                                        type="button"
                                        onClick={() => toggleShortSegment(sh.short_id, sg.segment_id)}
                                        className="rounded bg-slate-800 p-1 text-slate-300 hover:text-white"
                                        title="Include or exclude cut"
                                      >
                                        {sg.included ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                                      </button>
                                    </div>
                                  </div>
                                );
                              })}
                            </div>
                          )}
                        </div>
                      </div>

                      {/* Per-Short Actions: Proceed to Next Stage, Download MP4 One-by-One, Load Editor, Spawn */}
                      <div className="flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-2.5">
                        {isStitched && st?.master_cut_version ? (
                          <>
                            <button
                              type="button"
                              onClick={() => handleProceedWithShort(sh.short_id)}
                              className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
                            >
                              {st.is_active ? "Continue to Stage 3–6" : "Work on This Short Next"}
                              <ArrowRight className="h-3.5 w-3.5" />
                            </button>
                            <a
                              href={api.aRollDownloadUrl(project.id, st.master_cut_version)}
                              className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-100 hover:border-emerald-500 hover:text-emerald-300"
                              title="Download this clean stitched Short MP4 as-is"
                            >
                              <Download className="h-3.5 w-3.5" />
                              Stitched MP4
                            </a>
                            {st.final_download_url && (
                              <a
                                href={`${API_BASE}${st.final_download_url}`}
                                className="inline-flex items-center gap-1 rounded-xl border border-indigo-500/50 bg-indigo-950/60 px-3 py-2 text-xs font-medium text-indigo-200 hover:bg-indigo-600 hover:text-white"
                                title="Download final rendered Short with B-roll & captions"
                              >
                                <Download className="h-3.5 w-3.5" />
                                Final MP4
                              </a>
                            )}
                          </>
                        ) : (
                          <button
                            type="button"
                            onClick={() => handleLoadShort(sh.short_id)}
                            className="flex-1 rounded-lg bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-100 hover:bg-indigo-600"
                          >
                            Load into Single Editor
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => handleSpawnProject(sh.short_id)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-[11px] text-slate-300 hover:border-indigo-500 hover:text-white"
                          title="Optional: clone into an independent project on Dashboard"
                        >
                          <ExternalLink className="h-3 w-3" /> Separate Project
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </>
          )}
        </div>
      )}

      {notice && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/30 px-4 py-3 text-sm text-emerald-200">
          {notice}
        </div>
      )}
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <JobProgressBar
        jobId={activeJobId}
        onComplete={async () => {
          await onRefresh();
          await loadExisting();
          if (activeJobKind === "stitch_all") {
            setNotice(
              "All selected Shorts are now stitched! Watch & download them one-by-one above, or click 'Work on This Short Next →' on whichever Short you want to take into Stage 3–6 first."
            );
          } else if (activeJobKind === "stitch") {
            onStitched();
          }
        }}
      />

      {/* Side-by-side Player + Interactive Script Approval */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-5">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>{activeAsset ? `Previewing: ${activeAsset.filename}` : "No video clip"}</span>
              {previewRange && (
                <span className="font-mono text-indigo-300">
                  {previewRange.start.toFixed(2)}s – {previewRange.end.toFixed(2)}s
                </span>
              )}
            </div>
            {activeVideoSrc ? (
              <div className="flex w-full justify-center rounded-xl bg-black/90 p-1">
                <video
                  ref={videoRef}
                  key={activeVideoSrc}
                  src={activeVideoSrc}
                  controls
                  className={
                    (activeAsset?.height || 0) > (activeAsset?.width || 0)
                      ? "aspect-[9/16] max-h-[460px] w-auto rounded-lg bg-black object-contain"
                      : "aspect-video w-full rounded-lg bg-black object-contain"
                  }
                />
              </div>
            ) : (
              <div className="flex aspect-video items-center justify-center rounded-xl bg-slate-950 text-sm text-slate-500">
                Upload raw clips in Stage 1 first
              </div>
            )}
          </div>

          {/* Cut Padding, Pause/Filler Removal & Mastering Controls */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-4">
            <h3 className="text-sm font-semibold text-white">Tight Cuts, Pause & Filler Removal</h3>

            <div className="space-y-2">
              <label className="text-xs text-slate-400">Cut Padding</label>
              <div className="grid grid-cols-3 gap-2">
                {(["tight", "natural", "custom"] as const).map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => selectPaddingPreset(preset)}
                    className={`rounded-lg px-2.5 py-1.5 text-xs font-medium capitalize transition ${
                      cutPaddingPreset === preset
                        ? "bg-indigo-600 text-white"
                        : "border border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-600"
                    }`}
                  >
                    {preset === "tight" ? "Tight (40ms)" : preset === "natural" ? "Natural (120ms)" : "Custom"}
                  </button>
                ))}
              </div>
              {cutPaddingPreset === "custom" && (
                <input
                  type="number"
                  min={0}
                  max={600}
                  value={cutPaddingMs}
                  onChange={(e) => setCutPaddingMs(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white"
                />
              )}
            </div>

            <div className="flex items-center justify-between text-xs text-slate-300">
              <span>Auto-Cut Internal Pauses Longer Than</span>
              <select
                value={removePausesOverSec === null ? "off" : String(removePausesOverSec)}
                onChange={(e) =>
                  setRemovePausesOverSec(e.target.value === "off" ? null : Number(e.target.value))
                }
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-white"
              >
                <option value="0.3">0.30s (Ultra-Tight)</option>
                <option value="0.45">0.45s (Tight Shorts)</option>
                <option value="0.7">0.70s (Natural)</option>
                <option value="off">Off</option>
              </select>
            </div>

            <label className="flex items-center justify-between text-xs text-slate-300">
              <span>Auto-Remove Filler Words (um, uh, erm)</span>
              <input
                type="checkbox"
                checked={removeFillerWords}
                onChange={(e) => setRemoveFillerWords(e.target.checked)}
                className="h-4 w-4 accent-indigo-500"
              />
            </label>

            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-400">Audio Micro-Fade at Cuts: {crossfadeMs}ms</span>
              <input
                type="range"
                min={0}
                max={40}
                step={5}
                value={crossfadeMs}
                onChange={(e) => setCrossfadeMs(Number(e.target.value))}
                className="w-32 accent-indigo-500"
              />
            </div>

            <label className="flex items-center justify-between text-xs text-slate-300">
              <span>Noise Reduction + -14 LUFS Normalization</span>
              <input
                type="checkbox"
                checked={denoiseEnabled}
                onChange={(e) => setDenoiseEnabled(e.target.checked)}
                className="h-4 w-4 accent-indigo-500"
              />
            </label>

            <button
              type="button"
              onClick={handleApproveAndStitch}
              disabled={!proposal || segments.filter((s) => s.included).length === 0}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
            >
              <Scissors className="h-4 w-4" />
              Approve & Stitch Main Cut ({segments.filter((s) => s.included).length} segments)
            </button>
          </div>
        </div>

        {/* Right: Editable Cleaned Script & Alternate Takes */}
        <div className="lg:col-span-7 space-y-3">
          {!proposal ? (
            <div className="rounded-2xl border border-dashed border-slate-800 bg-slate-900/40 p-12 text-center text-sm text-slate-400">
              {hasTranscript
                ? 'Transcript ready! Click "Plan Multi-Short Series" (for 2–5 Shorts) OR "2. Single Clean Cut" above.'
                : 'Click "1. Transcribe Clips" above to extract word-level timestamps and pauses.'}
            </div>
          ) : (
            <>
              {proposal.key_points_covered && proposal.key_points_covered.length > 0 && (
                <div className="rounded-2xl border border-emerald-500/30 bg-emerald-950/20 p-3.5 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-semibold text-emerald-300">
                      Points Covered Audit ({proposal.key_points_covered.length} Points Verified — Zero Skipped)
                    </span>
                    {proposal.detected_languages && proposal.detected_languages.length > 0 && (
                      <span className="rounded-full bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                        Lang: {proposal.detected_languages.join(", ")}
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {proposal.key_points_covered.map((pt, pIdx) => (
                      <span
                        key={`prop_kp_${pIdx}`}
                        className="rounded-lg border border-slate-700/80 bg-slate-950/80 px-2 py-0.5 text-[11px] text-slate-200"
                      >
                        ✓ {pt}
                      </span>
                    ))}
                  </div>
                </div>
              )}
              {segments.map((seg, idx) => {
              const selectedTake =
                seg.takes.find((t) => t.take_id === seg.selected_take_id) || seg.takes[0];
              const hasAlternates = seg.takes.length > 1;
              const isExpanded = expandedTakesSegId === seg.segment_id;

              return (
                <div
                  key={seg.segment_id}
                  draggable
                  onDragStart={() => setDragIdx(idx)}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={() => {
                    if (dragIdx !== null) moveSegment(dragIdx, idx);
                    setDragIdx(null);
                  }}
                  className={`rounded-2xl border p-4 transition ${
                    seg.included
                      ? "border-slate-800 bg-slate-900/70"
                      : "border-slate-800/50 bg-slate-950/50 opacity-55"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                    <div className="flex items-center gap-2 text-xs">
                      <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-slate-300">
                        #{idx + 1}
                      </span>
                      {seg.point_label && (
                        <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-medium text-emerald-300">
                          {seg.point_label}
                        </span>
                      )}
                      <span className="font-mono text-slate-400">
                        {selectedTake.start_sec.toFixed(2)}s → {selectedTake.end_sec.toFixed(2)}s
                      </span>
                      <span className="rounded-full bg-indigo-500/15 px-2 py-0.5 text-indigo-300">
                        Score {Math.round(selectedTake.quality_score * 100)}%
                      </span>
                      {hasAlternates && (
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedTakesSegId(isExpanded ? null : seg.segment_id)
                          }
                          className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2.5 py-0.5 text-amber-300 hover:bg-amber-500/25"
                        >
                          <Layers className="h-3 w-3" />
                          {seg.takes.length} Takes
                        </button>
                      )}
                    </div>

                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => previewTake(selectedTake)}
                        className="rounded-lg bg-slate-800 p-1.5 text-indigo-300 hover:bg-indigo-600 hover:text-white"
                        title="Preview selected take"
                      >
                        <Play className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => moveSegment(idx, idx - 1)}
                        disabled={idx === 0}
                        className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 disabled:opacity-30"
                      >
                        <ArrowUp className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => moveSegment(idx, idx + 1)}
                        disabled={idx === segments.length - 1}
                        className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 disabled:opacity-30"
                      >
                        <ArrowDown className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => updateSegment(seg.segment_id, { included: !seg.included })}
                        className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
                      >
                        {seg.included ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                      </button>
                    </div>
                  </div>

                  <textarea
                    rows={2}
                    value={seg.text}
                    onChange={(e) => updateSegment(seg.segment_id, { text: e.target.value })}
                    className="w-full resize-none rounded-xl border border-slate-800 bg-slate-950/80 px-3 py-2 text-sm text-slate-100 focus:border-indigo-500 focus:outline-none"
                  />
                  {seg.english_translation && seg.english_translation !== seg.text && (
                    <p className="mt-1.5 rounded-lg border border-sky-500/20 bg-sky-950/20 px-2.5 py-1 text-xs text-sky-200">
                      <span className="font-semibold text-sky-300">English Meaning:</span> {seg.english_translation}
                    </p>
                  )}

                  {isExpanded && hasAlternates && (
                    <div className="mt-3 space-y-2 border-t border-slate-800 pt-3">
                      <p className="text-xs font-medium text-slate-400">
                        Alternate Takes (Preview or Use Take):
                      </p>
                      {seg.takes.map((take) => {
                        const isSelected = take.take_id === seg.selected_take_id;
                        return (
                          <div
                            key={take.take_id}
                            className={`flex flex-wrap items-center justify-between gap-2 rounded-xl border p-2.5 text-xs ${
                              isSelected
                                ? "border-emerald-500/50 bg-emerald-950/25"
                                : "border-slate-800 bg-slate-950/70"
                            }`}
                          >
                            <div>
                              <span className="font-semibold text-slate-200">
                                Rank #{take.rank} ({Math.round(take.quality_score * 100)}%)
                              </span>
                              <span className="ml-2 font-mono text-slate-400">
                                {take.start_sec.toFixed(2)}s–{take.end_sec.toFixed(2)}s
                              </span>
                              {take.reason && <p className="mt-0.5 text-slate-400">{take.reason}</p>}
                            </div>
                            <div className="flex items-center gap-2">
                              <button
                                type="button"
                                onClick={() => previewTake(take)}
                                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1 text-slate-200 hover:border-indigo-500"
                              >
                                <Play className="h-3 w-3" /> Preview
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  updateSegment(seg.segment_id, { selected_take_id: take.take_id })
                                }
                                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 font-medium ${
                                  isSelected
                                    ? "bg-emerald-600 text-white"
                                    : "bg-slate-800 text-slate-200 hover:bg-indigo-600 hover:text-white"
                                }`}
                              >
                                <Check className="h-3 w-3" />
                                {isSelected ? "Selected" : "Use Take"}
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
              })}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
