"use client";

import { useEffect, useState } from "react";
import { Gauge, Palette, Subtitles, Sparkles, Trash2 } from "lucide-react";
import { ColorPaletteSelector } from "@/components/ColorPaletteSelector";
import { api } from "@/lib/api";
import type {
  EditingIntensity,
  LearnedSkillsResponse,
  Project,
  SubtitleMode,
  VisualStyleMode,
} from "@/lib/schemas";

interface EditingStyleControlsBarProps {
  project: Project;
  onRefresh: () => Promise<void>;
}

export function EditingStyleControlsBar({ project, onRefresh }: EditingStyleControlsBarProps) {
  const [skillsInfo, setSkillsInfo] = useState<LearnedSkillsResponse | null>(null);
  const [updating, setUpdating] = useState(false);

  useEffect(() => {
    api
      .getLearnedSkills()
      .then(setSkillsInfo)
      .catch(() => {});
  }, [project.updated_at]);

  const intensity: EditingIntensity = project.editing_intensity || "medium";
  const visualStyle: VisualStyleMode = project.visual_style_mode || "ai_all_combined";
  const subsEnabled = project.subtitles_enabled ?? true;
  const subMode: SubtitleMode = project.subtitle_mode || "english_clause";

  async function applyPatch(patch: Parameters<typeof api.updateProject>[1]) {
    setUpdating(true);
    try {
      await api.updateProject(project.id, patch);
      await onRefresh();
    } finally {
      setUpdating(false);
    }
  }

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-950/80 p-4 space-y-3">
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
        {/* 1. Editing Intensity Selector */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <Gauge className="h-3.5 w-3.5 text-indigo-400" />
            Motion Graphics &amp; Editing Intensity
          </div>
          <div className="grid grid-cols-3 gap-1.5 text-xs">
            {(
              [
                { id: "low", label: "Low", sub: "Minimal (~8s)" },
                { id: "medium", label: "Medium", sub: "Balanced (~4s)" },
                { id: "high", label: "High", sub: "Viral (~2.5s)" },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                disabled={updating}
                onClick={() => applyPatch({ editing_intensity: opt.id })}
                className={`rounded-lg border px-2 py-1.5 text-left transition ${
                  intensity === opt.id
                    ? "border-indigo-400 bg-indigo-600/30 text-white"
                    : "border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-600"
                }`}
              >
                <div className="font-semibold">{opt.label}</div>
                <div className="text-[10px] opacity-80">{opt.sub}</div>
              </button>
            ))}
          </div>
        </div>

        {/* 2. Visual Style & Skill Pool Selector (Default: AI All-Combined + 8 Focused Pools) */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 space-y-1.5">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <Palette className="h-3.5 w-3.5 text-fuchsia-400" />
            Skill Pool &amp; Graphics Look
          </div>
          <button
            type="button"
            disabled={updating}
            onClick={() => applyPatch({ visual_style_mode: "ai_all_combined" })}
            className={`w-full rounded-lg border px-2.5 py-1.5 text-left text-xs transition ${
              visualStyle === "ai_all_combined"
                ? "border-indigo-400 bg-gradient-to-r from-indigo-600/45 via-fuchsia-600/35 to-amber-500/35 text-white shadow-sm"
                : "border-slate-800 bg-slate-950 text-slate-300 hover:border-indigo-400/60"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-bold">✨ AI All-Combined Pool (Default)</span>
              <span className="rounded bg-indigo-500/30 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-wide text-indigo-100">
                Visual + Audio + Auto-SFX
              </span>
            </div>
            <div className="text-[10px] opacity-85">
              AI picks from all 166 skills using video + audio cues, auto-matches SFX &amp; uses face/background separation often
            </div>
          </button>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 text-xs">
            <button
              type="button"
              disabled={updating}
              onClick={() => applyPatch({ visual_style_mode: "simple_clean" })}
              className={`rounded-lg border px-2 py-1.5 text-left transition ${
                visualStyle === "simple_clean"
                  ? "border-emerald-400 bg-emerald-600/25 text-white"
                  : "border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-600"
              }`}
            >
              <div className="font-semibold">Simple</div>
              <div className="text-[10px] opacity-80">Clean pills</div>
            </button>
            <button
              type="button"
              disabled={updating}
              onClick={() => applyPatch({ visual_style_mode: "fancy_colorful" })}
              className={`rounded-lg border px-2 py-1.5 text-left transition ${
                visualStyle === "fancy_colorful"
                  ? "border-fuchsia-400 bg-gradient-to-r from-fuchsia-600/30 to-amber-500/25 text-white"
                  : "border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-600"
              }`}
            >
              <div className="font-semibold">Fancy</div>
              <div className="text-[10px] opacity-80">Glass &amp; neon</div>
            </button>
            <button
              type="button"
              disabled={updating}
              onClick={() => applyPatch({ visual_style_mode: "eclipse_poster" })}
              className={`rounded-lg border px-2 py-1.5 text-left transition ${
                visualStyle === "eclipse_poster"
                  ? "border-red-500 bg-gradient-to-r from-red-700/45 to-neutral-950 text-white"
                  : "border-slate-800 bg-slate-950 text-slate-400 hover:border-red-500/50"
              }`}
            >
              <div className="font-semibold">Eclipse</div>
              <div className="text-[10px] opacity-80">B&amp;W + Red</div>
            </button>
            <button
              type="button"
              disabled={updating}
              onClick={() => applyPatch({ visual_style_mode: "agency_pro" })}
              className={`rounded-lg border px-2 py-1.5 text-left transition ${
                visualStyle === "agency_pro"
                  ? "border-amber-400 bg-gradient-to-r from-red-600/45 to-amber-500/35 text-white"
                  : "border-slate-800 bg-slate-950 text-slate-400 hover:border-amber-400/50"
              }`}
            >
              <div className="font-semibold">Agency Pro</div>
              <div className="text-[10px] opacity-80">Commercial FX</div>
            </button>
            <button
              type="button"
              disabled={updating}
              onClick={() => applyPatch({ visual_style_mode: "lightbox_editorial" })}
              className={`rounded-lg border px-2 py-1.5 text-left transition ${
                visualStyle === "lightbox_editorial"
                  ? "border-rose-400 bg-gradient-to-r from-slate-200/25 to-rose-600/35 text-white"
                  : "border-slate-800 bg-slate-950 text-slate-400 hover:border-rose-400/50"
              }`}
            >
              <div className="font-semibold">Lightbox</div>
              <div className="text-[10px] opacity-80">Editorial + Glass</div>
            </button>
            <button
              type="button"
              disabled={updating}
              onClick={() => applyPatch({ visual_style_mode: "vlog_cinematic" })}
              className={`rounded-lg border px-2 py-1.5 text-left transition ${
                visualStyle === "vlog_cinematic"
                  ? "border-yellow-400 bg-gradient-to-r from-violet-700/45 to-amber-500/35 text-white"
                  : "border-slate-800 bg-slate-950 text-slate-400 hover:border-yellow-400/50"
              }`}
            >
              <div className="font-semibold">Vlog Edits</div>
              <div className="text-[10px] opacity-80">Beat + Gold LUT</div>
            </button>
            <button
              type="button"
              disabled={updating}
              onClick={() => applyPatch({ visual_style_mode: "amethyst_glass" })}
              className={`rounded-lg border px-2 py-1.5 text-left transition ${
                visualStyle === "amethyst_glass"
                  ? "border-purple-400 bg-gradient-to-r from-purple-600/45 to-fuchsia-400/35 text-white"
                  : "border-slate-800 bg-slate-950 text-slate-400 hover:border-purple-400/50"
              }`}
            >
              <div className="font-semibold">Amethyst</div>
              <div className="text-[10px] opacity-80">Lavender 3D Glass</div>
            </button>
            <button
              type="button"
              disabled={updating}
              onClick={() => applyPatch({ visual_style_mode: "gym_hype" })}
              className={`rounded-lg border px-2 py-1.5 text-left transition ${
                visualStyle === "gym_hype"
                  ? "border-teal-400 bg-gradient-to-r from-teal-700/45 to-red-700/40 text-white"
                  : "border-slate-800 bg-slate-950 text-slate-400 hover:border-teal-400/50"
              }`}
            >
              <div className="font-semibold">Gym Edits</div>
              <div className="text-[10px] opacity-80">Teal + B&amp;W Hype</div>
            </button>
          </div>
        </div>

        {/* 3. Subtitle Speech-Sync Mode Selector */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
          <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <Subtitles className="h-3.5 w-3.5 text-amber-400" />
            Subtitles (Synced to Non-English Speech)
          </div>
          <div className="grid grid-cols-3 gap-1.5 text-xs">
            <button
              type="button"
              disabled={updating}
              onClick={() => applyPatch({ subtitles_enabled: true, subtitle_mode: "english_clause" })}
              className={`rounded-lg border px-2 py-1.5 text-left transition ${
                subsEnabled && subMode === "english_clause"
                  ? "border-amber-400 bg-amber-500/25 text-white"
                  : "border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-600"
              }`}
            >
              <div className="font-semibold">English</div>
              <div className="text-[10px] opacity-80">Clause-synced</div>
            </button>
            <button
              type="button"
              disabled={updating}
              onClick={() => applyPatch({ subtitles_enabled: true, subtitle_mode: "spoken_phonetic" })}
              className={`rounded-lg border px-2 py-1.5 text-left transition ${
                subsEnabled && subMode === "spoken_phonetic"
                  ? "border-amber-400 bg-amber-500/25 text-white"
                  : "border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-600"
              }`}
            >
              <div className="font-semibold">Thanglish</div>
              <div className="text-[10px] opacity-80">Exact spoken words</div>
            </button>
            <button
              type="button"
              disabled={updating}
              onClick={() => applyPatch({ subtitles_enabled: false })}
              className={`rounded-lg border px-2 py-1.5 text-left transition ${
                !subsEnabled
                  ? "border-rose-400 bg-rose-600/25 text-white"
                  : "border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-600"
              }`}
            >
              <div className="font-semibold">Off</div>
              <div className="text-[10px] opacity-80">No subtitles</div>
            </button>
          </div>
        </div>
      </div>

      {/* 4. Unified Video Color Palette Picker (Top 40 ColorHunt · Auto Max 2/Round) */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
        <ColorPaletteSelector
          value={project.color_palette_id || "auto"}
          disabled={updating}
          onChange={(paletteId) => applyPatch({ color_palette_id: paletteId })}
        />
      </div>

      {/* Active Self-Learned Skills & 60-Day Auto-Cleanup Strip */}
      {skillsInfo && (skillsInfo.skills.length > 0 || skillsInfo.preference_rules.length > 0) && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-indigo-500/25 bg-indigo-950/20 px-3 py-2 text-[11px] text-slate-300">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1 font-semibold text-indigo-300">
              <Sparkles className="h-3.5 w-3.5" />
              Learned Memory Active:
            </span>
            <span>
              {skillsInfo.skills.length} custom graphic skill(s) &amp; {skillsInfo.preference_rules.length} learned edit
              rule(s) · Unused skills auto-remove after {skillsInfo.auto_cleanup_idle_days} days.
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {skillsInfo.skills.slice(0, 4).map((sk) => (
              <span
                key={sk.effect_id}
                className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-200"
                title={`Auto-removes if unused for ${sk.days_until_auto_remove} more days`}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: sk.accent_hex || "#facc15" }}
                />
                {sk.name} ({sk.days_until_auto_remove}d TTL)
                <button
                  type="button"
                  onClick={async () => {
                    await api.deleteLearnedSkill(sk.effect_id);
                    const fresh = await api.getLearnedSkills();
                    setSkillsInfo(fresh);
                  }}
                  className="ml-0.5 text-slate-400 hover:text-rose-400"
                  title="Delete learned skill now"
                >
                  <Trash2 className="h-2.5 w-2.5" />
                </button>
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
