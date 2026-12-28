"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Sparkles, Paperclip, X, ScanEye, Send } from "lucide-react";
import { api } from "@/lib/api";
import type { ClipIntelligenceSummary, ReferenceUploadResponse } from "@/lib/schemas";
import { JobProgressBar } from "./JobProgressBar";

interface TargetOption {
  id: string;
  label: string;
}

interface StageAIPromptBoxProps {
  projectId: string;
  stage: "script" | "storyboard";
  targets?: TargetOption[];
  onApplied: (summaryMessage?: string) => Promise<void>;
}

const SCRIPT_EXAMPLES = [
  "Add the missing point where he talks about networking into Short 1 and bring it under 1 min",
  "When the speaker asks for Yuvaraj, include the clip that covers him at that point",
  "Remove the space where the speaker repeats 'yaare kekanum yaare kekanum' in Tamil, one time is enough",
];

const STORYBOARD_EXAMPLES = [
  "Make animations much more colorful with glowing neon glass cards and remember this style",
  "Change this beat to a bold side-by-side comparison card matching my uploaded reference image",
  "Use handwritten sketch highlight notes on key takeaways",
];

export function StageAIPromptBox({ projectId, stage, targets = [], onApplied }: StageAIPromptBoxProps) {
  const [prompt, setPrompt] = useState("");
  const [targetId, setTargetId] = useState<string>("auto");
  const [refs, setRefs] = useState<ReferenceUploadResponse[]>([]);
  const [uploadingRef, setUploadingRef] = useState(false);
  const [rememberRule, setRememberRule] = useState(true);
  const [jobId, setJobId] = useState<string | null>(null);
  const [intelJobId, setIntelJobId] = useState<string | null>(null);
  const [intelSummary, setIntelSummary] = useState<ClipIntelligenceSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadIntel = useCallback(async () => {
    try {
      const res = await api.getClipIntelligence(projectId);
      setIntelSummary(res);
    } catch {
      // ignore until clips are indexed
    }
  }, [projectId]);

  useEffect(() => {
    loadIntel();
  }, [loadIntel]);

  async function handleFileSelect(e: React.ChangeEvent<HTMLInputElement>) {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    setUploadingRef(true);
    setError(null);
    try {
      const uploaded: ReferenceUploadResponse[] = [];
      for (const f of files.slice(0, 2)) {
        const up = await api.uploadReferenceMedia(projectId, f);
        uploaded.push(up);
      }
      setRefs((prev) => [...prev, ...uploaded]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to upload reference image/video");
    } finally {
      setUploadingRef(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleRunPrompt() {
    if (!prompt.trim()) return;
    setError(null);
    try {
      if (stage === "script") {
        const job = await api.aiEditScript(projectId, {
          prompt: prompt.trim(),
          target_short_id: targetId === "auto" ? null : targetId,
          reference_paths: refs.map((r) => r.file_path),
          remember_preference: rememberRule,
        });
        setJobId(job.id);
      } else {
        const job = await api.aiEditStoryboard(projectId, {
          prompt: prompt.trim(),
          target_beat_id: targetId === "auto" ? null : targetId,
          reference_paths: refs.map((r) => r.file_path),
          create_reusable_skill: rememberRule,
        });
        setJobId(job.id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start AI stage edit");
    }
  }

  async function handleScanClips() {
    setError(null);
    try {
      const job = await api.scanClipIntelligence(projectId, false);
      setIntelJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to scan per-clip intelligence");
    }
  }

  const examples = stage === "script" ? SCRIPT_EXAMPLES : STORYBOARD_EXAMPLES;
  const indexedCount = intelSummary?.clips.length || 0;
  const learnedFactsCount =
    intelSummary?.clips.reduce((acc, c) => acc + (c.learned_facts?.length || 0), 0) || 0;

  return (
    <div className="rounded-2xl border border-indigo-500/35 bg-gradient-to-br from-slate-900/90 via-indigo-950/25 to-slate-900/90 p-4 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <Sparkles className="h-4 w-4 text-amber-400" />
            {stage === "script"
              ? "AI Script & Clip Co-Pilot (Add Missing Moments, Include Reactions, Cut Repeats)"
              : "AI Storyboard & Style Co-Pilot (Prompt + Reference Image/Video -> Reusable Skill)"}
          </h3>
          <p className="text-xs text-slate-400">
            {stage === "script"
              ? "Uses frame-by-frame clip intelligence (.txt + .json) & bilingual transcripts—and updates clip memory whenever you ask something new."
              : "Change animation styles by prompt or upload a reference image/video. New styles are saved as reusable skills and auto-removed if unused for 60 days."}
          </p>
        </div>

        <button
          type="button"
          onClick={handleScanClips}
          className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-950/40 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-700/50"
          title={intelSummary?.intel_folder || "Scan speaker/eye coords, lighting, colors, subjects & emotions once per clip"}
        >
          <ScanEye className="h-3.5 w-3.5" />
          {indexedCount > 0
            ? `Clip Intel Saved: ${indexedCount} clip(s)${learnedFactsCount > 0 ? ` · +${learnedFactsCount} learned` : ""}`
            : "Index Clip Frames (.txt + .json)"}
        </button>
      </div>

      {/* Quick 1-Click Prompt Suggestions */}
      <div className="flex flex-wrap gap-1.5">
        {examples.map((ex) => (
          <button
            key={ex}
            type="button"
            onClick={() => setPrompt(ex)}
            className="rounded-lg border border-slate-800 bg-slate-950/80 px-2.5 py-1 text-[11px] text-slate-300 hover:border-indigo-500/60 hover:text-white"
          >
            &ldquo;{ex.length > 74 ? `${ex.slice(0, 74)}...` : ex}&rdquo;
          </button>
        ))}
      </div>

      <div className="flex flex-col gap-2 sm:flex-row">
        {targets.length > 0 && (
          <select
            value={targetId}
            onChange={(e) => setTargetId(e.target.value)}
            className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200 sm:w-52"
          >
            <option value="auto">
              {stage === "script" ? "Auto-Detect Short from Prompt" : "Apply to All / Best Beats"}
            </option>
            {targets.map((t) => (
              <option key={t.id} value={t.id}>
                {t.label}
              </option>
            ))}
          </select>
        )}

        <input
          type="text"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              handleRunPrompt();
            }
          }}
          placeholder={
            stage === "script"
              ? "Tell AI what to add, cut, or tighten (e.g., add networking clip & keep under 1 min)..."
              : "Describe the animation/card change or upload a reference image/video..."
          }
          className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
        />

        <input
          ref={fileInputRef}
          type="file"
          accept="image/*,video/*"
          multiple
          onChange={handleFileSelect}
          className="hidden"
        />
        <button
          type="button"
          disabled={uploadingRef}
          onClick={() => fileInputRef.current?.click()}
          className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-200 hover:border-amber-400"
          title="Attach a reference image or reference video clip"
        >
          <Paperclip className="h-3.5 w-3.5 text-amber-400" />
          {uploadingRef ? "Attaching..." : "Ref Image/Video"}
        </button>

        <button
          type="button"
          disabled={!prompt.trim()}
          onClick={handleRunPrompt}
          className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-40"
        >
          <Send className="h-3.5 w-3.5" />
          Apply with AI
        </button>
      </div>

      {/* Attached Reference Files + Self-Learning Toggle */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <label className="inline-flex cursor-pointer items-center gap-2">
          <input
            type="checkbox"
            checked={rememberRule}
            onChange={(e) => setRememberRule(e.target.checked)}
            className="rounded border-slate-700 bg-slate-950 text-indigo-500"
          />
          <span>
            {stage === "script"
              ? "Remember general editing rule for future projects (auto-pruned after 60 idle days)"
              : "Save style as a reusable graphic skill for future edits (auto-removed if unused for 60 days)"}
          </span>
        </label>

        {refs.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5">
            {refs.map((r) => (
              <span
                key={r.reference_id}
                className="inline-flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-950/30 px-2.5 py-0.5 text-[11px] text-amber-200"
              >
                Ref: {r.filename}
                <button
                  type="button"
                  onClick={() => setRefs((prev) => prev.filter((x) => x.reference_id !== r.reference_id))}
                  className="text-amber-300 hover:text-white"
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      <JobProgressBar
        jobId={intelJobId}
        onComplete={async () => {
          setIntelJobId(null);
          await loadIntel();
        }}
      />

      <JobProgressBar
        jobId={jobId}
        onComplete={async () => {
          setJobId(null);
          setPrompt("");
          await loadIntel();
          await onApplied("Applied AI edit and updated project intelligence!");
        }}
      />
    </div>
  );
}
