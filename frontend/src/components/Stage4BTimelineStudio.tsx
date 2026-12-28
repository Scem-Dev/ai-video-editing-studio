"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Sparkles,
  Play,
  Film,
  Plus,
  Trash2,
  Save,
  Search,
  Sliders,
  ImagePlus,
  Layers,
  Palette,
  Download,
} from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import type {
  CompositionDocument,
  CompositionEvent,
  CompositionResponse,
  EffectManifest,
  Project,
  StitchedShortStatus,
} from "@/lib/schemas";
import { JobProgressBar } from "./JobProgressBar";
import { EditingStyleControlsBar } from "./EditingStyleControlsBar";

const TRACKS = [
  "video_fx",
  "b_roll",
  "behind_subject",
  "transition",
  "motion_graphics",
  "3d_objects",
  "captions",
];

interface Stage4BTimelineStudioProps {
  project: Project;
  onRefresh: () => Promise<void>;
  onRendered?: () => void;
}

export function Stage4BTimelineStudio({ project, onRefresh, onRendered }: Stage4BTimelineStudioProps) {
  const [resp, setResp] = useState<CompositionResponse | null>(null);
  const [comp, setComp] = useState<CompositionDocument | null>(null);
  const [aRollSrc, setARollSrc] = useState<string | null>(null);
  const [latestARollVer, setLatestARollVer] = useState<number | null>(null);
  const [durationSec, setDurationSec] = useState<number>(10);
  const [isPortrait, setIsPortrait] = useState<boolean>(false);
  const [showCustomBroll, setShowCustomBroll] = useState<boolean>(false);
  const [brollPrompt, setBrollPrompt] = useState<string>("");
  const [brollLayout, setBrollLayout] = useState<"top_card" | "fullscreen">("top_card");
  const [brollArtStyle, setBrollArtStyle] = useState<string>("photorealistic");
  const [generatingBroll, setGeneratingBroll] = useState<boolean>(false);
  const [effects, setEffects] = useState<EffectManifest[]>([]);
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);
  const [paramDraft, setParamDraft] = useState<string>("{}");
  const [searchTerm, setSearchTerm] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("all");
  const [playTime, setPlayTime] = useState(0);
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobKind, setJobKind] = useState<"compose" | "render" | null>(null);
  const [stitchedShorts, setStitchedShorts] = useState<StitchedShortStatus[]>([]);
  const [selectedBatchIds, setSelectedBatchIds] = useState<string[]>(project.selected_short_ids || []);
  const [showBatchPicker, setShowBatchPicker] = useState(false);
  const [savingBatchSelection, setSavingBatchSelection] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const load = useCallback(async () => {
    try {
      const cat = await api.listEffects();
      setEffects(cat.effects);
    } catch {
      // ignore
    }
    try {
      const ar = await api.getARoll(project.id);
      setARollSrc(mediaUrl(ar.a_roll_proxy_url || ar.a_roll_url));
      setLatestARollVer(ar.version);
      setDurationSec(Math.max(1, ar.stitched_duration_sec));
      setIsPortrait(ar.master_cut.resolution.height > ar.master_cut.resolution.width);
    } catch {
      // ignore
    }
    try {
      const sp = await api.getShortsPlan(project.id);
      const ready = (sp.stitched_shorts || []).filter(
        (s) => s.master_cut_version !== null && s.master_cut_version !== undefined
      );
      setStitchedShorts(ready);
      const saved = project.selected_short_ids || [];
      const readyIdSet = new Set(ready.map((s) => s.short_id));
      setSelectedBatchIds(saved.filter((id) => readyIdSet.has(id)));
    } catch {
      setStitchedShorts([]);
    }
    try {
      const c = await api.getComposition(project.id);
      setResp(c);
      setComp(c.composition);
      if (c.composition.events.length > 0) {
        setSelectedEventId((prev) => prev || c.composition.events[0].event_id);
      }
    } catch {
      setResp(null);
      setComp(null);
    }
  }, [project.id, project.active_short_id, project.active_master_cut_version]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (project.selected_short_ids) {
      setSelectedBatchIds(project.selected_short_ids);
    }
  }, [project.selected_short_ids]);

  const selectedEvent = comp?.events.find((e) => e.event_id === selectedEventId) || null;
  const selectedManifest = selectedEvent ? effects.find((ef) => ef.id === selectedEvent.effect_id) || null : null;
  const selectedSchemaProps =
    (
      selectedManifest?.parameters_schema as {
        properties?: Record<string, { type?: string; enum?: string[]; default?: unknown }>;
      }
    )?.properties || {};

  function setSingleParam(key: string, val: unknown) {
    if (!selectedEvent) return;
    const nextParams = { ...selectedEvent.parameters, [key]: val };
    updateEvent(selectedEvent.event_id, { parameters: nextParams });
    setParamDraft(JSON.stringify(nextParams, null, 2));
  }

  function applyQuickCaptionPreset(presetStyle: string, palette?: string) {
    if (!comp) return;
    const capIds = new Set(["dynamic_captions", "glass_editorial_captions", "kinetic_dual_font_captions"]);
    const hasCap = comp.events.some((e) => capIds.has(e.effect_id));
    if (hasCap) {
      const nextEvents = comp.events.map((ev) => {
        if (!capIds.has(ev.effect_id)) return ev;
        const nextP = {
          ...ev.parameters,
          preset_style: presetStyle,
          ...(palette ? { palette } : {}),
        };
        if (ev.event_id === selectedEventId) {
          setParamDraft(JSON.stringify(nextP, null, 2));
        }
        return { ...ev, effect_id: "dynamic_captions", parameters: nextP };
      });
      setComp({ ...comp, events: nextEvents });
    } else {
      const newEv: CompositionEvent = {
        event_id: `evt_cap_${Date.now().toString().slice(-4)}`,
        effect_id: "dynamic_captions",
        track: "captions",
        start_sec: 0,
        end_sec: Number(durationSec.toFixed(2)),
        position: { anchor: "lower_third", x_norm: 0.5, y_norm: isPortrait ? 0.76 : 0.86, scale: 1, rotation_deg: 0 },
        parameters: { preset_style: presetStyle, palette: palette || "scene_adaptive", font_scale: 1.0 },
        justification: "Stationary 3-7 word English broadcast subtitles highlighting active word.",
      };
      setComp({ ...comp, events: [...comp.events, newEv] });
      setSelectedEventId(newEv.event_id);
    }
  }

  async function handleToggleEnglishSubtitles() {
    const nextEnabled = !(project.subtitles_enabled ?? true);
    try {
      await api.updateProject(project.id, { subtitles_enabled: nextEnabled });
      if (comp) {
        if (!nextEnabled) {
          setComp({ ...comp, events: comp.events.filter((e) => e.track !== "captions") });
        } else if (!comp.events.some((e) => e.track === "captions")) {
          applyQuickCaptionPreset("broadcast_karaoke", "scene_adaptive");
        }
      }
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to toggle English subtitles");
    }
  }
  useEffect(() => {
    if (selectedEvent) {
      setParamDraft(JSON.stringify(selectedEvent.parameters, null, 2));
    }
  }, [selectedEventId]); // eslint-disable-line react-hooks/exhaustive-deps

  const rawRenderedSrc = mediaUrl(resp?.rendered_proxy_url || resp?.rendered_url);
  const activePlayerSrc = rawRenderedSrc
    ? `${rawRenderedSrc}?v=${resp?.version || 1}`
    : aRollSrc
    ? `${aRollSrc}?v=${latestARollVer || 1}`
    : null;
  const autoBrollCount = comp?.events.filter((e) => e.effect_id === "b_roll_overlay").length || 0;
  const hasNewerARoll = Boolean(comp && latestARollVer && comp.master_cut_version < latestARollVer);
  const stitchedIdSet = new Set(stitchedShorts.map((s) => s.short_id));
  const selectedStitchedIds =
    stitchedShorts.length > 0
      ? selectedBatchIds.filter((id) => stitchedIdSet.has(id))
      : project.selected_short_ids || [];
  const selectedCount = selectedStitchedIds.length;

  async function persistBatchSelection(nextIds: string[]) {
    setSelectedBatchIds(nextIds);
    setSavingBatchSelection(true);
    try {
      await api.updateProject(project.id, { selected_short_ids: nextIds });
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save selected shorts");
    } finally {
      setSavingBatchSelection(false);
    }
  }

  async function handleGenerateComposition() {
    setError(null);
    try {
      // Automatically inherits ALL Tab 1 Studio Options persisted on the Project!
      const job = await api.generateComposition(project.id);
      setJobKind("compose");
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run Creative Director");
    }
  }

  async function handleComposeAndRenderSelected() {
    setError(null);
    if (selectedStitchedIds.length === 0) {
      setError("Select at least one stitched Short to compose & render.");
      return;
    }
    try {
      // Automatically inherits ALL Tab 1 Studio Options persisted on the Project!
      const job = await api.composeAndRenderSelected(project.id, true, {
        selected_short_ids: selectedStitchedIds,
      });
      setJobKind("render");
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to compose & render selected shorts");
    }
  }

  async function handleSaveComposition() {
    if (!comp) return;
    setError(null);
    try {
      await api.saveComposition(project.id, comp);
      await load();
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to validate/save composition");
    }
  }

  async function handleRender() {
    if (!comp) return;
    setError(null);
    try {
      const job = await api.renderComposition(project.id, resp?.version);
      setJobKind("render");
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start composition render");
    }
  }

  function updateEvent(eventId: string, patch: Partial<CompositionEvent>) {
    if (!comp) return;
    setComp({
      ...comp,
      events: comp.events.map((e) => (e.event_id === eventId ? { ...e, ...patch } : e)),
    });
  }

  function applyParamJson() {
    if (!selectedEvent) return;
    try {
      const parsed = JSON.parse(paramDraft);
      updateEvent(selectedEvent.event_id, { parameters: parsed });
      setError(null);
    } catch {
      setError("Invalid JSON in parameters editor.");
    }
  }

  function addPluginToTimeline(manifest: EffectManifest) {
    if (!comp) return;
    const start = Math.max(0, Math.min(durationSec - 1.2, playTime));
    const end = Math.min(durationSec, start + 2.0);
    const props = (manifest.parameters_schema as { properties?: Record<string, { default?: unknown }> })?.properties || {};
    const defaults: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(props)) {
      if (v && "default" in v) defaults[k] = v.default;
    }
    const newEv: CompositionEvent = {
      event_id: `evt_custom_${Date.now().toString().slice(-4)}`,
      effect_id: manifest.id,
      track: manifest.default_track,
      start_sec: Number(start.toFixed(2)),
      end_sec: Number(end.toFixed(2)),
      position: { anchor: "right_third", x_norm: 0.8, y_norm: 0.45, scale: 1, rotation_deg: 0 },
      parameters: defaults,
      justification: `Added manually from ${manifest.name} plugin.`,
    };
    setComp({ ...comp, events: [...comp.events, newEv] });
    setSelectedEventId(newEv.event_id);
  }

  function deleteEvent(eventId: string) {
    if (!comp) return;
    setComp({ ...comp, events: comp.events.filter((e) => e.event_id !== eventId) });
    if (selectedEventId === eventId) setSelectedEventId(null);
  }

  async function handleGenerateAIBroll() {
    if (!comp || !brollPrompt.trim()) return;
    setGeneratingBroll(true);
    setError(null);
    try {
      const start = Math.max(0, Math.min(durationSec - 1.5, playTime));
      const end = Math.min(durationSec, start + 3.0);
      const res = await api.generateBRoll(project.id, {
        prompt: brollPrompt.trim(),
        duration_sec: Math.max(2.0, end - start),
        layout: brollLayout,
        art_style: brollArtStyle,
      });
      const newEv: CompositionEvent = {
        event_id: `evt_aibroll_${Date.now().toString().slice(-4)}`,
        effect_id: "b_roll_overlay",
        track: "b_roll",
        start_sec: Number(start.toFixed(2)),
        end_sec: Number(end.toFixed(2)),
        position: { anchor: "full_frame", x_norm: 0.5, y_norm: 0.5, scale: 1, rotation_deg: 0 },
        parameters: {
          search_keywords: brollPrompt.trim().slice(0, 120),
          ai_prompt: brollPrompt.trim(),
          art_style: brollArtStyle,
          layout: brollLayout,
          resolved_path: res.resolved_path,
          fade_sec: 0.25,
          opacity: 1.0,
        },
        justification: `AI-generated ${res.orientation} B-roll (${res.source}): ${brollPrompt.trim().slice(0, 80)}`,
      };
      setComp({ ...comp, events: [...comp.events, newEv] });
      setSelectedEventId(newEv.event_id);
      setBrollPrompt("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate AI B-roll clip");
    } finally {
      setGeneratingBroll(false);
    }
  }

  const filteredCatalog = effects.filter((ef) => {
    const matchesCat = categoryFilter === "all" || ef.category === categoryFilter;
    const q = searchTerm.trim().toLowerCase();
    const matchesQ =
      !q ||
      ef.name.toLowerCase().includes(q) ||
      ef.id.toLowerCase().includes(q) ||
      ef.tags.some((t) => t.toLowerCase().includes(q));
    return matchesCat && matchesQ;
  });

  const categories = ["all", ...Array.from(new Set(effects.map((e) => e.category))).sort()];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div>
          <h2 className="text-lg font-semibold text-white">
            Stage 4B: Creative Director Timeline & 3D Studio {resp ? `(v${resp.version})` : ""}
          </h2>
          <p className="text-sm text-slate-400">
            Generate a schema-validated composition from your storyboard, fine-tune 2D/3D parameters or drop any of {effects.length} plugins, then render.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {stitchedShorts.length > 0 && (
            <button
              type="button"
              disabled={selectedCount === 0}
              onClick={handleComposeAndRenderSelected}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-indigo-600 to-emerald-600 px-4 py-2 text-sm font-semibold text-white shadow hover:from-indigo-500 hover:to-emerald-500 disabled:opacity-45"
              title="Runs Creative Director + Render ONLY on the stitched videos you checked"
            >
              <Layers className="h-4 w-4" />
              Compose &amp; Render {selectedCount} Selected {selectedCount === 1 ? "Short" : "Shorts"}
            </button>
          )}
          <button
            type="button"
            onClick={handleGenerateComposition}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500"
          >
            <Sparkles className="h-4 w-4" />
            {comp ? "Regenerate with Creative Director" : "1. Run Creative Director AI"}
          </button>
          {comp && (
            <>
              <button
                type="button"
                onClick={handleSaveComposition}
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-slate-200 hover:border-indigo-500"
              >
                <Save className="h-4 w-4" /> Save v{(resp?.version || 0) + 1}
              </button>
              <button
                type="button"
                onClick={handleRender}
                className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500"
              >
                <Film className="h-4 w-4" /> Render Full Video
              </button>
            </>
          )}
        </div>
      </div>

      {/* Stitched Shorts Selection Picker (synced live with Tab 2 so you only compose & render approved videos) */}
      {stitchedShorts.length > 1 && (
        <div className="rounded-2xl border border-indigo-500/30 bg-indigo-950/20 p-3.5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <Layers className="h-4 w-4 text-indigo-400" />
              <span className="font-semibold text-white">
                Approved Stitched Videos for Batch Edit:{" "}
                <strong className="text-emerald-300">{selectedCount}</strong> of{" "}
                <strong>{stitchedShorts.length}</strong> selected
              </span>
              {savingBatchSelection && <span className="text-[11px] text-indigo-300">Saving selection...</span>}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => void persistBatchSelection(stitchedShorts.map((s) => s.short_id))}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-200 hover:border-slate-500"
              >
                Select All ({stitchedShorts.length})
              </button>
              <button
                type="button"
                onClick={() => void persistBatchSelection([])}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-300 hover:border-rose-500/50 hover:text-rose-200"
              >
                Clear All
              </button>
              <button
                type="button"
                onClick={() => setShowBatchPicker((v) => !v)}
                className="rounded-lg border border-indigo-500/40 bg-indigo-950/60 px-2.5 py-1 text-[11px] font-semibold text-indigo-200 hover:bg-indigo-600 hover:text-white"
              >
                {showBatchPicker ? "Hide Video Picker" : "Choose / Preview Stitched Videos"}
              </button>
            </div>
          </div>

          {showBatchPicker && (
            <div className="grid max-h-64 grid-cols-1 gap-2 overflow-y-auto pr-1 sm:grid-cols-2 lg:grid-cols-3">
              {stitchedShorts.map((sh, i) => {
                const isSel = selectedStitchedIds.includes(sh.short_id);
                return (
                  <div
                    key={sh.short_id}
                    className={`flex items-center justify-between gap-2 rounded-xl border px-3 py-2 text-xs transition ${
                      isSel
                        ? "border-emerald-500/50 bg-emerald-950/25 text-white"
                        : "border-slate-800 bg-slate-950/70 text-slate-400"
                    }`}
                  >
                    <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2">
                      <input
                        type="checkbox"
                        checked={isSel}
                        onChange={(e) => {
                          const next = e.target.checked
                            ? Array.from(new Set([...selectedStitchedIds, sh.short_id]))
                            : selectedStitchedIds.filter((id) => id !== sh.short_id);
                          void persistBatchSelection(next);
                        }}
                        className="h-3.5 w-3.5 shrink-0 accent-emerald-500"
                      />
                      <span className="truncate font-medium" title={sh.title}>
                        #{i + 1} {sh.title}
                      </span>
                    </label>
                    <div className="flex shrink-0 items-center gap-1.5">
                      {sh.stitched_duration_sec ? (
                        <span className="font-mono text-[10px] text-slate-400">
                          {sh.stitched_duration_sec.toFixed(0)}s
                        </span>
                      ) : null}
                      <button
                        type="button"
                        onClick={async () => {
                          await api.activatePlannedShort(project.id, sh.short_id);
                          await onRefresh();
                        }}
                        className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] font-semibold text-indigo-300 hover:bg-indigo-600 hover:text-white"
                        title="Load this stitched A-roll in the player to preview"
                      >
                        Preview
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Editing Intensity, Fancy vs Simple Graphics, Speech-Synced Subtitles & Learned Skills */}
      <EditingStyleControlsBar project={project} onRefresh={onRefresh} />

      {/* Compact Active Tab 1 Settings Summary (Single Source of Truth — no duplicate checkboxes here) */}
      {project.studio_options && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3.5 py-2 text-[11px] text-slate-300">
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
            <span className="font-semibold text-indigo-300">Active Tab 1 Settings:</span>
            <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-white">
              {project.studio_options.master_quality.toUpperCase()}
              {project.studio_options.master_quality !== "720p" && !project.studio_options.auto_render_high_quality
                ? " (720p Draft First)"
                : ""}
            </span>
            <span>{project.studio_options.force_vertical_9_16 ? "9:16 Vertical" : "Original Aspect"}</span>
            <span>· {project.studio_options.pacing_speed.toFixed(2)}×</span>
            {project.studio_options.enable_visual_qa && <span className="text-cyan-300">· Pre-Render Visual QA</span>}
            {project.studio_options.enable_veo_broll && <span className="text-amber-300">· Moving AI B-Roll</span>}
            {project.studio_options.enable_split_screen_hook && <span className="text-sky-300">· Split Hook</span>}
            {project.studio_options.enable_story_breather_pauses && (
              <span className="text-emerald-300">· Story-Breathing Pauses</span>
            )}
            {project.studio_options.enable_follow_cta && <span className="text-pink-300">· Follow CTA</span>}
            {project.studio_options.export_davinci_package && <span className="text-violet-300">· DaVinci Resolve</span>}
            <span className="text-emerald-300">· Auto-saves Master + &lt;20MB to Working Folder</span>
          </div>
          <span className="text-[10px] text-slate-500">Edit in Tab 1: Setup &amp; Media</span>
        </div>
      )}

      {hasNewerARoll && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-950/30 px-4 py-3 text-xs text-amber-200">
          <span>
            A newer Stitched A-Roll (<strong>v{latestARollVer}</strong>) exists than this timeline (built on v
            {comp?.master_cut_version}). Click <strong>Regenerate with Creative Director</strong> to rebuild effects &amp; AI B-roll on the latest vertical video.
          </span>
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
          await load();
          await onRefresh();
          if (jobKind === "render" && onRendered) onRendered();
        }}
      />

      {/* Video Player + Event Inspector */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
            <span>{resp?.rendered_url ? `Rendered Composed Video (v${resp.version})` : "A-Roll Base Preview"}</span>
            <div className="flex flex-wrap items-center gap-2">
              {resp?.rendered_url ? (
                <>
                  <a
                    href={api.finalDownloadUrl(project.id, resp.version)}
                    download
                    className="inline-flex items-center gap-1 rounded-lg bg-sky-600 px-2 py-1 text-[11px] font-semibold text-white hover:bg-sky-500"
                    title="Download rendered Master MP4 right now (before final QA critique)"
                  >
                    <Download className="h-3 w-3" /> Download MP4
                  </a>
                  <a
                    href={api.finalUnder20MbDownloadUrl(project.id, resp.version)}
                    download
                    className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2 py-1 text-[11px] font-semibold text-white hover:bg-emerald-500"
                    title="Download <20MB compressed MP4 right now (before final QA critique)"
                  >
                    <Download className="h-3 w-3" /> &lt;20MB MP4
                  </a>
                </>
              ) : aRollSrc ? (
                <a
                  href={api.aRollDownloadUrl(project.id, latestARollVer ?? undefined)}
                  download
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] font-semibold text-slate-200 hover:border-emerald-500 hover:text-emerald-300"
                  title="Download stitched A-Roll MP4"
                >
                  <Download className="h-3 w-3" /> Download A-Roll MP4
                </a>
              ) : null}
              <span className="font-mono text-indigo-300">
                {playTime.toFixed(2)}s / {durationSec.toFixed(2)}s
              </span>
            </div>
          </div>
          {activePlayerSrc ? (
            <div className="flex w-full justify-center rounded-xl bg-black/95 p-1">
              <video
                ref={videoRef}
                key={activePlayerSrc}
                src={activePlayerSrc}
                controls
                preload="metadata"
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget;
                  if (v.videoWidth > 0 && v.videoHeight > 0) {
                    setIsPortrait(v.videoHeight > v.videoWidth);
                  }
                }}
                onTimeUpdate={(e) => setPlayTime(e.currentTarget.currentTime)}
                className={
                  isPortrait
                    ? "aspect-[9/16] max-h-[500px] w-auto rounded-lg bg-black object-contain"
                    : "aspect-video w-full rounded-lg bg-black object-contain"
                }
              />
            </div>
          ) : (
            <div className="flex aspect-video items-center justify-center rounded-xl bg-slate-950 text-sm text-slate-500">
              Stitch A-roll first
            </div>
          )}
        </div>

        {/* Event & 3D Parameter Inspector */}
        <div className="lg:col-span-5 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
              <Sliders className="h-4 w-4 text-indigo-400" /> Event & 3D Inspector
            </h3>
            {selectedEvent && (
              <button
                type="button"
                onClick={() => deleteEvent(selectedEvent.event_id)}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-rose-400"
              >
                <Trash2 className="h-4 w-4" />
              </button>
            )}
          </div>
          {!selectedEvent ? (
            <p className="text-xs text-slate-500">Click any event block on the timeline below to inspect or edit parameters.</p>
          ) : (
            <div className="space-y-3 text-xs">
              <div className="flex items-center justify-between rounded-lg bg-slate-950 px-3 py-2">
                <span className="font-semibold text-indigo-300">{selectedEvent.effect_id}</span>
                <span className="font-mono text-slate-400">{selectedEvent.track}</span>
              </div>
              {selectedEvent.justification && (
                <p className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 text-slate-300">
                  <strong>AI Rationale:</strong> {selectedEvent.justification}
                </p>
              )}
              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1">
                  <span className="text-slate-400">Start (s)</span>
                  <input
                    type="number"
                    step={0.1}
                    value={selectedEvent.start_sec}
                    onChange={(e) => updateEvent(selectedEvent.event_id, { start_sec: Number(e.target.value) })}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-400">End (s)</span>
                  <input
                    type="number"
                    step={0.1}
                    value={selectedEvent.end_sec}
                    onChange={(e) => updateEvent(selectedEvent.event_id, { end_sec: Number(e.target.value) })}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                  />
                </label>
              </div>
              {Object.keys(selectedSchemaProps).length > 0 && (
                <div className="space-y-2 rounded-xl border border-indigo-500/25 bg-slate-950/70 p-2.5">
                  <p className="text-[11px] font-semibold text-indigo-300">Quick Editable Preset Controls</p>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {Object.entries(selectedSchemaProps)
                      .filter(([k]) => k !== "resolved_path")
                      .map(([k, spec]) => {
                        const curVal = selectedEvent.parameters[k] ?? spec.default ?? "";
                        if (Array.isArray(spec.enum) && spec.enum.length > 0) {
                          return (
                            <label key={k} className="space-y-1">
                              <span className="text-[11px] text-slate-400">{k}</span>
                              <select
                                value={String(curVal)}
                                onChange={(e) => setSingleParam(k, e.target.value)}
                                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 text-[11px] text-white"
                              >
                                {spec.enum.map((opt) => (
                                  <option key={opt} value={opt}>
                                    {opt}
                                  </option>
                                ))}
                              </select>
                            </label>
                          );
                        }
                        if (spec.type === "array") {
                          const arrStr = Array.isArray(curVal) ? curVal.join(" | ") : String(curVal || "");
                          return (
                            <label key={k} className="col-span-full space-y-1">
                              <span className="text-[11px] text-slate-400">{k} (separate items with | )</span>
                              <input
                                type="text"
                                value={arrStr}
                                onChange={(e) =>
                                  setSingleParam(
                                    k,
                                    e.target.value
                                      .split("|")
                                      .map((s) => s.trim())
                                      .filter(Boolean)
                                  )
                                }
                                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] text-white"
                              />
                            </label>
                          );
                        }
                        if (spec.type === "number" || spec.type === "integer") {
                          return (
                            <label key={k} className="space-y-1">
                              <span className="text-[11px] text-slate-400">{k}</span>
                              <input
                                type="number"
                                step={spec.type === "integer" ? 1 : 0.1}
                                value={Number(curVal)}
                                onChange={(e) => setSingleParam(k, Number(e.target.value))}
                                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 text-[11px] text-white"
                              />
                            </label>
                          );
                        }
                        return (
                          <label key={k} className="space-y-1">
                            <span className="text-[11px] text-slate-400">{k}</span>
                            <input
                              type="text"
                              value={String(curVal)}
                              onChange={(e) => setSingleParam(k, e.target.value)}
                              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] text-white"
                            />
                          </label>
                        );
                      })}
                  </div>
                </div>
              )}

              <div className="space-y-1">
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Parameters JSON</span>
                  <button
                    type="button"
                    onClick={applyParamJson}
                    className="text-indigo-400 hover:underline"
                  >
                    Apply JSON
                  </button>
                </div>
                <textarea
                  rows={6}
                  value={paramDraft}
                  onChange={(e) => setParamDraft(e.target.value)}
                  className="w-full rounded-lg border border-slate-800 bg-slate-950 p-2.5 font-mono text-[11px] text-emerald-300"
                />
              </div>
            </div>
          )}
        </div>
      </div>

      {/* English Subtitles ON/OFF + Broadcast 3-7 Word Karaoke & Scene-Matched Palette Bar */}
      {comp && (
        <div className="rounded-2xl border border-amber-500/25 bg-amber-950/10 px-4 py-3 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5 text-xs text-amber-200">
              <Palette className="h-4 w-4 text-amber-400 shrink-0" />
              <button
                type="button"
                onClick={handleToggleEnglishSubtitles}
                className={`rounded-lg border px-3 py-1 text-xs font-semibold transition ${
                  project.subtitles_enabled ?? true
                    ? "border-emerald-500 bg-emerald-600 text-white hover:bg-emerald-500"
                    : "border-slate-700 bg-slate-950 text-slate-400 hover:border-slate-500"
                }`}
              >
                English Subtitles: {(project.subtitles_enabled ?? true) ? "ON" : "OFF"}
              </button>
              <span>
                {(project.subtitles_enabled ?? true)
                  ? "Stationary 3–7 word English subtitles highlighting the active spoken word. Click Save & Render after changing."
                  : "Subtitles are OFF — zero subtitles will be rendered on your video."}
              </span>
            </div>
            {(project.subtitles_enabled ?? true) && (
              <div className="flex flex-wrap items-center gap-1.5">
                {[
                  { id: "broadcast_karaoke", label: "Broadcast 3-7 Words (Recommended)" },
                  { id: "colorful_pop_pills", label: "Colorful Pop Pills" },
                  { id: "glass_editorial", label: "Editorial 3-Font" },
                ].map((st) => (
                  <button
                    key={st.id}
                    type="button"
                    onClick={() => applyQuickCaptionPreset(st.id)}
                    className="rounded-lg border border-amber-500/40 bg-slate-950 px-2.5 py-1 text-[11px] font-medium text-amber-200 hover:bg-amber-500 hover:text-slate-950"
                  >
                    {st.label}
                  </button>
                ))}
                <select
                  defaultValue="scene_adaptive"
                  onChange={(e) => applyQuickCaptionPreset("broadcast_karaoke", e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200"
                  title="Subtitle & Graphic Color Theme"
                >
                  <option value="scene_adaptive">Colors: Match Video Sequence (Auto)</option>
                  <option value="auto_rainbow">Colors: Auto Rainbow</option>
                  <option value="golden_glow">Colors: Golden Glow</option>
                  <option value="electric_cyan">Colors: Electric Cyan</option>
                  <option value="cyber_lime">Colors: Cyber Lime</option>
                  <option value="hot_magenta">Colors: Hot Magenta</option>
                  <option value="coral_editorial">Colors: Coral Editorial</option>
                </select>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Auto AI B-Roll Status + Optional Manual Custom B-Roll Drawer */}
      {comp && (
        <div className="rounded-2xl border border-emerald-500/25 bg-emerald-950/10 px-4 py-3 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs text-slate-300">
              <ImagePlus className="h-4 w-4 text-emerald-400 shrink-0" />
              <span>
                <strong className="text-white">Automatic AI B-Roll &amp; Text Plugins:</strong>{" "}
                {autoBrollCount > 0
                  ? `${autoBrollCount} bespoke AI B-roll clip(s) auto-generated from your audio & visuals.`
                  : "Creative Director automatically generates AI B-roll & text plugins from your audio and visuals."}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setShowCustomBroll((v) => !v)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:border-emerald-500"
            >
              {showCustomBroll ? "Hide Custom B-Roll" : "+ Add Extra Custom AI B-Roll (Optional)"}
            </button>
          </div>

          {showCustomBroll && (
            <div className="flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-3">
              <input
                type="text"
                value={brollPrompt}
                onChange={(e) => setBrollPrompt(e.target.value)}
                placeholder={`Optional extra B-roll at ${playTime.toFixed(1)}s (e.g., Close-up of EV battery charging)`}
                className="min-w-[260px] flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
              />
              <select
                value={brollArtStyle}
                onChange={(e) => setBrollArtStyle(e.target.value)}
                className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200"
              >
                <option value="photorealistic">Style: Photorealistic</option>
                <option value="claymation">Style: Claymation</option>
                <option value="anime">Style: Anime</option>
                <option value="pixel_art">Style: Pixel Art</option>
                <option value="flat_vector">Style: Flat Vector</option>
                <option value="comic_book">Style: Comic Book</option>
                <option value="3d_animation">Style: 3D Animation</option>
                <option value="cartoon">Style: Cartoon</option>
                <option value="retro_low_poly">Style: Retro Low-Poly</option>
                <option value="storybook">Style: Storybook</option>
                <option value="toy_bricks">Style: Toy Bricks</option>
              </select>
              <select
                value={brollLayout}
                onChange={(e) => setBrollLayout(e.target.value as "top_card" | "fullscreen")}
                className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200"
              >
                <option value="top_card">Top Card (Keep Speaker Visible)</option>
                <option value="fullscreen">Fullscreen Cutaway</option>
              </select>
              <button
                type="button"
                disabled={generatingBroll || !brollPrompt.trim()}
                onClick={handleGenerateAIBroll}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {generatingBroll ? "Generating..." : "Add to Timeline"}
              </button>
            </div>
          )}
        </div>
      )}

      {/* Multi-Track Visual Timeline */}
      {comp && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
            <span className="font-semibold text-slate-200">Multi-Track Composition Timeline ({comp.events.length} events)</span>
            <span>Music: {comp.audio_mix.music_track_id || "none"} (duck {comp.audio_mix.duck_under_speech_db}dB) · {comp.audio_mix.sfx_events.length} SFX</span>
          </div>
          <div className="space-y-1.5">
            {TRACKS.map((track) => {
              const trackEvents = comp.events.filter((e) => e.track === track);
              return (
                <div key={track} className="grid grid-cols-12 items-center gap-2">
                  <span className="col-span-2 truncate font-mono text-[11px] text-slate-400">{track}</span>
                  <div className="relative col-span-10 h-8 rounded-lg bg-slate-950 border border-slate-800/80 overflow-hidden">
                    <div
                      className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-rose-500/80 z-20"
                      style={{ left: `${Math.min(100, (playTime / Math.max(0.1, durationSec)) * 100)}%` }}
                    />
                    {trackEvents.map((ev) => {
                      const leftPct = (ev.start_sec / Math.max(0.1, durationSec)) * 100;
                      const widthPct = Math.max(3, ((ev.end_sec - ev.start_sec) / Math.max(0.1, durationSec)) * 100);
                      const isSel = ev.event_id === selectedEventId;
                      return (
                        <button
                          key={ev.event_id}
                          type="button"
                          onClick={() => {
                            setSelectedEventId(ev.event_id);
                            if (videoRef.current) videoRef.current.currentTime = ev.start_sec;
                          }}
                          style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                          className={`absolute top-1 bottom-1 truncate rounded px-1.5 text-left text-[10px] font-medium transition ${
                            isSel
                              ? "bg-indigo-500 text-white ring-2 ring-white/70 z-10"
                              : "bg-indigo-600/50 text-indigo-100 hover:bg-indigo-600/80"
                          }`}
                        >
                          {ev.effect_id}
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Searchable 65-Effect Plugin Catalog Browser */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-sm font-semibold text-white">
            Zero-Touch Effects Registry ({filteredCatalog.length} / {effects.length} plugins)
          </h3>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
              <input
                type="text"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Search 65 effects (orbit, vertigo, stamp...)"
                className="rounded-lg border border-slate-700 bg-slate-950 pl-8 pr-3 py-1.5 text-xs text-white"
              />
            </div>
            <select
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200"
            >
              {categories.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid max-h-64 gap-2 overflow-y-auto sm:grid-cols-2 lg:grid-cols-4">
          {filteredCatalog.map((ef) => (
            <div
              key={ef.id}
              className="flex items-start justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 p-2.5 text-xs"
            >
              <div className="min-w-0">
                <p className="truncate font-semibold text-slate-100">{ef.name}</p>
                <p className="text-[10px] text-slate-400">
                  {ef.category} · {ef.engine}
                </p>
              </div>
              <button
                type="button"
                disabled={!comp}
                onClick={() => addPluginToTimeline(ef)}
                title="Add to timeline at current playhead"
                className="shrink-0 rounded-lg bg-slate-800 p-1.5 text-indigo-300 hover:bg-indigo-600 hover:text-white disabled:opacity-30"
              >
                <Plus className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
