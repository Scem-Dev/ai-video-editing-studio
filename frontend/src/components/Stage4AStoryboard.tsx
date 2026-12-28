"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Clapperboard,
  Sparkles,
  Plus,
  Trash2,
  ArrowRight,
  Save,
  Play,
  Pause,
  Layers,
  Image as ImageIcon,
  Volume2,
} from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import type {
  EffectManifest,
  PlannedEffectSpec,
  Project,
  SelectedShortStoryboardItem,
  StoryboardBeat,
  StoryboardDocument,
} from "@/lib/schemas";
import { JobProgressBar } from "./JobProgressBar";
import { EditingStyleControlsBar } from "./EditingStyleControlsBar";
import { StageAIPromptBox } from "./StageAIPromptBox";

interface Stage4AStoryboardProps {
  project: Project;
  onRefresh: () => Promise<void>;
  onApprovedToTimeline: () => void;
}

const FRAME_STAGE_LABELS = ["1. Entrance (20%)", "2. Motion Peak (55%)", "3. Full Layout (88%)"];

export function Stage4AStoryboard({ project, onRefresh, onApprovedToTimeline }: Stage4AStoryboardProps) {
  const [storyboard, setStoryboard] = useState<StoryboardDocument | null>(null);
  const [version, setVersion] = useState<number>(0);
  const [selectedBatchItems, setSelectedBatchItems] = useState<SelectedShortStoryboardItem[]>([]);
  const [viewMode, setViewMode] = useState<"active" | "all_selected">("active");
  const [effects, setEffects] = useState<EffectManifest[]>([]);
  const [jobId, setJobId] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [animatePreviews, setAnimatePreviews] = useState(true);
  const [motionStep, setMotionStep] = useState<number>(0);
  const [showRawByBeat, setShowRawByBeat] = useState<Record<string, boolean>>({});
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const cat = await api.listEffects();
      setEffects(cat.effects);
    } catch {
      // ignore
    }
    try {
      const res = await api.getStoryboard(project.id);
      setStoryboard(res.storyboard);
      setVersion(res.version);
    } catch {
      setStoryboard(null);
    }
    try {
      const batch = await api.getSelectedStoryboards(project.id);
      setSelectedBatchItems(batch.items || []);
      if ((batch.items || []).length > 1) {
        setViewMode((prev) => prev);
      }
    } catch {
      setSelectedBatchItems([]);
    }
  }, [project.id]);

  useEffect(() => {
    load();
  }, [load]);

  // Smoothly cycle through Entrance -> Mid-Motion -> Full Layout frames so user sees live animation!
  useEffect(() => {
    if (!animatePreviews) return;
    const id = window.setInterval(() => {
      setMotionStep((prev) => (prev + 1) % 3);
    }, 900);
    return () => window.clearInterval(id);
  }, [animatePreviews]);

  const multiCount = selectedBatchItems.length;

  async function handleGenerateSingle() {
    setError(null);
    try {
      const job = await api.generateStoryboard(project.id);
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate storyboard");
    }
  }

  async function handleGenerateAllSelected() {
    setError(null);
    try {
      const job = await api.generateStoryboardSelected(project.id);
      setJobId(job.id);
      setViewMode("all_selected");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate storyboards for selected Shorts");
    }
  }

  function updateBeat(beatId: string, patch: Partial<StoryboardBeat>) {
    if (!storyboard) return;
    setStoryboard({
      ...storyboard,
      beats: storyboard.beats.map((b) => (b.beat_id === beatId ? { ...b, ...patch } : b)),
    });
  }

  function updatePlannedEffect(beatId: string, effectIdx: number, patch: Partial<PlannedEffectSpec>) {
    if (!storyboard) return;
    setStoryboard({
      ...storyboard,
      beats: storyboard.beats.map((b) => {
        if (b.beat_id !== beatId) return b;
        const copy = [...b.planned_effects];
        copy[effectIdx] = { ...copy[effectIdx], ...patch };
        return { ...b, planned_effects: copy };
      }),
    });
  }

  function addEffectToBeat(beatId: string) {
    if (!storyboard || effects.length === 0) return;
    const defEf = effects.find((e) => e.id === "kinetic_keyword_callout") || effects[0];
    setStoryboard({
      ...storyboard,
      beats: storyboard.beats.map((b) =>
        b.beat_id === beatId
          ? {
              ...b,
              planned_effects: [
                ...b.planned_effects,
                {
                  effect_id: defEf.id,
                  anticipation_ms: 80,
                  placement: "top_band",
                  on_screen_text: b.caption_keywords || "KEY POINT",
                  animation_description: `${defEf.name}: ${defEf.ai_summary}`,
                  ai_image_prompt: "",
                  intent_note: "Added manually",
                },
              ],
            }
          : b
      ),
    });
  }

  function removeEffectFromBeat(beatId: string, effectIdx: number) {
    if (!storyboard) return;
    setStoryboard({
      ...storyboard,
      beats: storyboard.beats.map((b) =>
        b.beat_id === beatId
          ? { ...b, planned_effects: b.planned_effects.filter((_, idx) => idx !== effectIdx) }
          : b
      ),
    });
  }

  async function handleSave(advance: boolean) {
    if (!storyboard) {
      if (advance) onApprovedToTimeline();
      return;
    }
    setSaving(true);
    setError(null);
    try {
      const saved = await api.saveStoryboard(project.id, storyboard);
      setStoryboard(saved.storyboard);
      setVersion(saved.version);
      await onRefresh();
      if (advance) onApprovedToTimeline();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save storyboard");
    } finally {
      setSaving(false);
    }
  }

  async function handleJumpToEditShort(shortId: string) {
    await api.activatePlannedShort(project.id, shortId);
    await onRefresh();
    setViewMode("active");
  }

  function renderBeatCard(beat: StoryboardBeat, idx: number, editable: boolean, verTag: number) {
    const rawKfSrc = mediaUrl(beat.keyframe_url);
    const motionUrls = (beat.motion_preview_urls || []).map((u) => mediaUrl(u)).filter(Boolean) as string[];
    const editedPrevSrc =
      motionUrls.length > 0
        ? `${motionUrls[motionStep % motionUrls.length]}?v=${verTag}`
        : beat.preview_image_url
          ? `${mediaUrl(beat.preview_image_url)}?v=${verTag}`
          : null;
    const showingRaw = !!showRawByBeat[beat.beat_id] || !editedPrevSrc;
    const displaySrc = showingRaw ? rawKfSrc : editedPrevSrc;

    return (
      <div
        key={beat.beat_id}
        className="flex flex-col overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/75"
      >
        {/* Animated Visual Frame Preview */}
        <div className="relative flex h-80 w-full items-center justify-center bg-slate-950">
          {displaySrc ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={displaySrc} alt={beat.beat_id} className="h-full w-full object-contain" />
          ) : (
            <div className="flex h-full items-center justify-center text-xs text-slate-600">No keyframe preview</div>
          )}

          <div className="absolute left-3 top-3 flex flex-wrap gap-1.5 font-mono text-[11px]">
            <span className="rounded-md bg-black/80 px-2 py-0.5 text-white">
              Beat #{idx + 1} · {beat.start_sec.toFixed(1)}s–{beat.end_sec.toFixed(1)}s
            </span>
            <span className="rounded-md bg-emerald-600/85 px-2 py-0.5 text-white">Safe: {beat.best_safe_zone}</span>
          </div>

          {editedPrevSrc && (
            <button
              type="button"
              onClick={() => setShowRawByBeat((prev) => ({ ...prev, [beat.beat_id]: !prev[beat.beat_id] }))}
              className="absolute right-3 top-3 rounded-md border border-indigo-400/50 bg-indigo-950/90 px-2 py-0.5 text-[11px] font-semibold text-indigo-100 hover:bg-indigo-600"
            >
              {showingRaw ? "Raw Frame → Show Motion Preview" : "Motion Preview (Click for Raw)"}
            </button>
          )}

          {!showingRaw && motionUrls.length >= 2 && (
            <div className="absolute bottom-2.5 left-3 right-3 flex items-center justify-between rounded-lg bg-black/75 px-2.5 py-1 text-[10px] text-slate-200 backdrop-blur">
              <span className="font-mono text-amber-300">
                {FRAME_STAGE_LABELS[motionStep % motionUrls.length] || "Animated Preview"}
              </span>
              <div className="flex items-center gap-1.5">
                {motionUrls.map((_, fIdx) => (
                  <button
                    key={fIdx}
                    type="button"
                    onClick={() => {
                      setAnimatePreviews(false);
                      setMotionStep(fIdx);
                    }}
                    className={`h-2 w-5 rounded-full transition ${
                      motionStep % motionUrls.length === fIdx ? "bg-amber-400" : "bg-slate-600"
                    }`}
                    title={FRAME_STAGE_LABELS[fIdx]}
                  />
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Spoken Dialogue, English Meaning & Subtitle Keywords */}
        <div className="flex flex-1 flex-col justify-between p-4 space-y-3">
          <div className="space-y-2">
            <p className="text-sm font-medium text-white">&ldquo;{beat.spoken_text}&rdquo;</p>
            {beat.english_summary && beat.english_summary !== beat.spoken_text && (
              <p className="rounded-lg border border-sky-500/20 bg-sky-950/20 px-2.5 py-1 text-xs text-sky-200">
                <span className="font-semibold text-sky-300">Meaning:</span> {beat.english_summary}
              </p>
            )}

            <div className="grid gap-2 sm:grid-cols-2">
              <div>
                <label className="text-[10px] font-semibold uppercase tracking-wider text-amber-300">
                  Spoken Keyword (1-3 Simple English Words)
                </label>
                <input
                  type="text"
                  disabled={!editable}
                  value={beat.caption_keywords || ""}
                  onChange={(e) => updateBeat(beat.beat_id, { caption_keywords: e.target.value })}
                  placeholder="e.g. 3 EV BATTERIES · 500 CYCLES"
                  className="mt-0.5 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs font-semibold text-amber-200"
                />
              </div>
              <div>
                <label className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  Director Intent
                </label>
                <input
                  type="text"
                  disabled={!editable}
                  value={beat.creative_intent}
                  onChange={(e) => updateBeat(beat.beat_id, { creative_intent: e.target.value })}
                  className="mt-0.5 w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1 text-xs text-slate-200"
                />
              </div>
            </div>
          </div>

          {/* Planned Motion Graphics, Exact On-Screen Text & Researched AI B-Roll */}
          <div className="space-y-2.5 border-t border-slate-800 pt-3">
            <div className="flex items-center justify-between text-xs text-slate-300">
              <span className="font-semibold">
                Motion Graphics &amp; Visuals ({beat.planned_effects.length})
              </span>
              <div className="flex items-center gap-2">
                {beat.planned_sfx.length > 0 && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-slate-800 px-2 py-0.5 text-[10px] text-slate-300">
                    <Volume2 className="h-3 w-3 text-emerald-400" /> {beat.planned_sfx.join(", ")}
                  </span>
                )}
                {editable && (
                  <button
                    type="button"
                    onClick={() => addEffectToBeat(beat.beat_id)}
                    className="inline-flex items-center gap-1 text-indigo-400 hover:text-indigo-300"
                  >
                    <Plus className="h-3.5 w-3.5" /> Add Graphic
                  </button>
                )}
              </div>
            </div>

            {beat.planned_effects.map((pe, peIdx) => {
              const efMeta = effects.find((ef) => ef.id === pe.effect_id);
              const isBroll = pe.effect_id === "b_roll_overlay" || pe.effect_id === "split_broll_header";

              return (
                <div
                  key={peIdx}
                  className="rounded-xl border border-slate-800 bg-slate-950/85 p-2.5 space-y-2 text-xs"
                >
                  <div className="flex items-center gap-2">
                    {editable ? (
                      <select
                        value={pe.effect_id}
                        onChange={(e) => {
                          const nextEf = effects.find((x) => x.id === e.target.value);
                          updatePlannedEffect(beat.beat_id, peIdx, {
                            effect_id: e.target.value,
                            animation_description: nextEf
                              ? `${nextEf.name}: ${nextEf.ai_summary}`
                              : pe.animation_description,
                          });
                        }}
                        className="flex-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-xs font-medium text-white"
                      >
                        {effects.map((ef) => (
                          <option key={ef.id} value={ef.id}>
                            [{ef.category}] {ef.name} ({ef.engine})
                          </option>
                        ))}
                      </select>
                    ) : (
                      <span className="flex-1 font-semibold text-indigo-300">
                        {efMeta ? `[${efMeta.category}] ${efMeta.name}` : pe.effect_id}
                      </span>
                    )}
                    <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 font-mono text-[10px] text-indigo-300">
                      {efMeta?.engine || "motion"}
                    </span>
                    {editable && (
                      <button
                        type="button"
                        onClick={() => removeEffectFromBeat(beat.beat_id, peIdx)}
                        className="rounded p-1 text-slate-500 hover:text-rose-400"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>

                  {/* How It Animates Visually */}
                  <p className="text-[11px] text-emerald-300/95">
                    <span className="font-semibold text-white">Animation:</span>{" "}
                    {pe.animation_description || efMeta?.ai_summary || "Smooth spring entrance into safe zone"}
                  </p>

                  {/* Exact On-Screen Text */}
                  <div>
                    <label className="text-[10px] text-slate-400">
                      On-Screen Graphic Text (EN / Thanglish — use &ldquo;|&rdquo; for list items):
                    </label>
                    <input
                      type="text"
                      disabled={!editable}
                      value={pe.on_screen_text || ""}
                      onChange={(e) => updatePlannedEffect(beat.beat_id, peIdx, { on_screen_text: e.target.value })}
                      placeholder="e.g. Lead-Acid | Lithium NMC | LFP Safe"
                      className="mt-0.5 w-full rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-xs text-white"
                    />
                  </div>

                  {/* Deeply Researched AI B-Roll Prompt */}
                  {isBroll && (
                    <div>
                      <label className="flex items-center gap-1 text-[10px] font-medium text-amber-300">
                        <ImageIcon className="h-3 w-3" /> Researched AI B-Roll Scene Prompt:
                      </label>
                      <textarea
                        rows={2}
                        disabled={!editable}
                        value={pe.ai_image_prompt || ""}
                        onChange={(e) => updatePlannedEffect(beat.beat_id, peIdx, { ai_image_prompt: e.target.value })}
                        placeholder="Describe exact domain-accurate visual scene..."
                        className="mt-0.5 w-full resize-none rounded-lg border border-amber-500/30 bg-slate-900 px-2 py-1 text-[11px] text-amber-100"
                      />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div>
          <h2 className="text-lg font-semibold text-white">
            Stage 4A: Animated Visual Storyboard &amp; Motion Preview {version > 0 ? `(v${version})` : ""}
          </h2>
          <p className="text-sm text-slate-400">
            Shows exact live motion-graphic animations (3-stage loop), crisp English/Thanglish on-screen text, and
            researched AI B-roll scenes before rendering.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={async () => {
              const nextVal = !(project.subtitles_enabled ?? true);
              await api.updateProject(project.id, { subtitles_enabled: nextVal });
              await onRefresh();
            }}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold transition ${
              project.subtitles_enabled ?? true
                ? "border-emerald-500/60 bg-emerald-950/60 text-emerald-200 hover:bg-emerald-800/60"
                : "border-slate-700 bg-slate-950 text-slate-400 hover:border-slate-500"
            }`}
            title="Include clean 3-7 word English subtitles or turn subtitles completely off"
          >
            English Subtitles: {(project.subtitles_enabled ?? true) ? "ON" : "OFF"}
          </button>

          <button
            type="button"
            onClick={() => setAnimatePreviews((p) => !p)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-amber-300 hover:border-amber-400"
          >
            {animatePreviews ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {animatePreviews ? "Pause Motion Loop" : "Play Motion Loop"}
          </button>

          {multiCount > 1 && (
            <button
              type="button"
              onClick={handleGenerateAllSelected}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow hover:bg-indigo-500"
            >
              <Layers className="h-4 w-4" />
              Generate Storyboards for All {multiCount} Selected Shorts
            </button>
          )}

          <button
            type="button"
            onClick={handleGenerateSingle}
            className="inline-flex items-center gap-2 rounded-xl border border-indigo-500/50 bg-indigo-950/50 px-3.5 py-2 text-sm font-medium text-indigo-100 hover:bg-indigo-600 hover:text-white"
          >
            <Sparkles className="h-4 w-4" />
            {storyboard ? "Regenerate Current Short" : "Generate Current Short"}
          </button>

          {(storyboard || selectedBatchItems.some((i) => i.storyboard)) && (
            <>
              {storyboard && viewMode === "active" && (
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => handleSave(false)}
                  className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-slate-200 hover:border-indigo-500"
                >
                  <Save className="h-4 w-4" /> Save Edits
                </button>
              )}
              <button
                type="button"
                disabled={saving}
                onClick={() => handleSave(true)}
                className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500"
              >
                Approve &amp; Go to Timeline / Render
                <ArrowRight className="h-4 w-4" />
              </button>
            </>
          )}
        </div>
      </div>

      {/* Editing Intensity, Fancy vs Simple Graphics, Speech-Synced Subtitles & Learned Skills */}
      <EditingStyleControlsBar project={project} onRefresh={onRefresh} />

      {/* AI Storyboard & Animation Style Co-Pilot + Reference Image/Video Upload */}
      {storyboard && (
        <StageAIPromptBox
          projectId={project.id}
          stage="storyboard"
          targets={storyboard.beats.map((b, i) => ({
            id: b.beat_id,
            label: `Beat #${i + 1} (${b.start_sec.toFixed(1)}s–${b.end_sec.toFixed(1)}s)`,
          }))}
          onApplied={async () => {
            await load();
            await onRefresh();
          }}
        />
      )}

      {/* Multi-Video View Switcher (Active Short vs All Selected Shorts Stacked) */}
      {multiCount > 1 && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-4 py-2.5 text-xs">
          <span className="text-slate-300">
            Working on <strong className="text-white">{multiCount} selected Shorts</strong> — inspect all selected
            videos together or edit one Short in detail:
          </span>
          <div className="inline-flex rounded-lg border border-slate-800 bg-slate-900 p-0.5">
            <button
              type="button"
              onClick={() => setViewMode("all_selected")}
              className={`rounded-md px-3 py-1 font-medium ${
                viewMode === "all_selected" ? "bg-indigo-600 text-white" : "text-slate-300"
              }`}
            >
              All {multiCount} Selected Videos Together
            </button>
            <button
              type="button"
              onClick={() => setViewMode("active")}
              className={`rounded-md px-3 py-1 font-medium ${
                viewMode === "active" ? "bg-indigo-600 text-white" : "text-slate-300"
              }`}
            >
              Focused Active Short Editor
            </button>
          </div>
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
          await onRefresh();
          await load();
        }}
      />

      {viewMode === "all_selected" && multiCount > 1 ? (
        <div className="space-y-8">
          {selectedBatchItems.map((item, sIdx) => (
            <div
              key={item.short_id}
              className="rounded-2xl border border-indigo-500/30 bg-slate-950/60 p-5 space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
                <div>
                  <p className="text-base font-bold text-white">
                    Video #{sIdx + 1}: {item.title}
                  </p>
                  <p className="text-xs text-slate-400">
                    Master Cut v{item.master_cut_version} ·{" "}
                    {item.storyboard ? `${item.storyboard.beats.length} visual beats planned` : "Storyboard pending"}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => handleJumpToEditShort(item.short_id)}
                  className="rounded-xl border border-indigo-500/50 bg-indigo-950/50 px-3 py-1.5 text-xs font-semibold text-indigo-200 hover:bg-indigo-600 hover:text-white"
                >
                  Customize Beats for This Video →
                </button>
              </div>
              {item.storyboard ? (
                <div className="grid gap-5 md:grid-cols-2">
                  {item.storyboard.beats.map((b, bIdx) => renderBeatCard(b, bIdx, false, item.version || 1))}
                </div>
              ) : (
                <p className="py-6 text-center text-xs text-slate-400">
                  Click <strong>Generate Storyboards for All {multiCount} Selected Shorts</strong> above to plan this
                  video.
                </p>
              )}
            </div>
          ))}
        </div>
      ) : !storyboard ? (
        <div className="rounded-2xl border border-dashed border-slate-800 bg-slate-900/40 p-12 text-center text-sm text-slate-400">
          <Clapperboard className="mx-auto mb-3 h-8 w-8 text-slate-600" />
          Click{" "}
          <strong>
            {multiCount > 1
              ? `Generate Storyboards for All ${multiCount} Selected Shorts`
              : "Generate Current Short"}
          </strong>{" "}
          above to preview live animated motion graphics, English/Thanglish keywords, and researched AI B-roll scenes.
        </div>
      ) : (
        <div className="grid gap-5 md:grid-cols-2">
          {storyboard.beats.map((beat, idx) => renderBeatCard(beat, idx, true, version))}
        </div>
      )}
    </div>
  );
}
