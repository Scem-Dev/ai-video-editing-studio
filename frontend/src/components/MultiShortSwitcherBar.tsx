"use client";

import { useCallback, useEffect, useState } from "react";
import { Clapperboard, CheckCircle2, Download, Sparkles, ArrowLeftRight, Wand2 } from "lucide-react";
import { API_BASE, api } from "@/lib/api";
import type { Project, StitchedShortStatus } from "@/lib/schemas";
import { JobProgressBar } from "./JobProgressBar";

interface MultiShortSwitcherBarProps {
  project: Project;
  refreshTrigger?: number;
  onSwitched: () => Promise<void>;
  onOpenStage2: () => void;
}

const PROGRESS_BADGE: Record<string, { label: string; cls: string }> = {
  planned: { label: "Planned", cls: "bg-slate-800 text-slate-400" },
  stitched: { label: "Stitched", cls: "bg-indigo-500/20 text-indigo-300" },
  storyboarded: { label: "Storyboard ✓", cls: "bg-amber-500/20 text-amber-300" },
  composed: { label: "Timeline ✓", cls: "bg-purple-500/20 text-purple-300" },
  rendered: { label: "Final MP4 ✓", cls: "bg-emerald-500/20 text-emerald-300" },
};

export function MultiShortSwitcherBar({
  project,
  refreshTrigger = 0,
  onSwitched,
  onOpenStage2,
}: MultiShortSwitcherBarProps) {
  const [stitchedList, setStitchedList] = useState<StitchedShortStatus[]>([]);
  const [switchingId, setSwitchingId] = useState<string | null>(null);
  const [batchJobId, setBatchJobId] = useState<string | null>(null);

  const loadShorts = useCallback(async () => {
    try {
      const res = await api.getShortsPlan(project.id);
      const ready = (res.stitched_shorts || []).filter(
        (s) => s.master_cut_version !== null && s.master_cut_version !== undefined
      );
      setStitchedList(ready);
    } catch {
      setStitchedList([]);
    }
  }, [project.id]);

  useEffect(() => {
    loadShorts();
  }, [loadShorts, refreshTrigger, project.active_master_cut_version, project.active_short_id]);

  if (stitchedList.length === 0) {
    return null;
  }

  const selectedSet = new Set(
    project.selected_short_ids && project.selected_short_ids.length > 0
      ? project.selected_short_ids
      : stitchedList.map((s) => s.short_id)
  );
  const selectedCount = stitchedList.filter((s) => selectedSet.has(s.short_id)).length;

  async function handleSelect(shortId: string) {
    setSwitchingId(shortId);
    try {
      await api.activatePlannedShort(project.id, shortId);
      await onSwitched();
      await loadShorts();
    } finally {
      setSwitchingId(null);
    }
  }

  async function toggleBatchSelected(shortId: string) {
    const next = new Set(selectedSet);
    if (next.has(shortId)) {
      if (next.size <= 1) return; // Keep at least 1 selected
      next.delete(shortId);
    } else {
      next.add(shortId);
    }
    await api.updateProject(project.id, { selected_short_ids: Array.from(next) });
    await onSwitched();
  }

  async function handleAutoBuildAllSelected() {
    const job = await api.composeAndRenderSelected(project.id, true);
    setBatchJobId(job.id);
  }

  return (
    <div className="rounded-2xl border border-indigo-500/30 bg-indigo-950/20 px-4 py-3 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-2 text-indigo-200">
          <Clapperboard className="h-4 w-4 text-indigo-400" />
          <span className="font-semibold text-white">
            Selected Videos Batch ({selectedCount}/{stitchedList.length} Checked for Editing)
          </span>
          <span className="hidden text-slate-400 lg:inline">
            · Checked Shorts run together across Storyboard, B-Roll &amp; Final Render
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleAutoBuildAllSelected}
            className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white shadow hover:bg-emerald-500"
            title="Automatically generate Storyboards, researched AI B-roll, and Final HD MP4s for ALL checked Shorts!"
          >
            <Wand2 className="h-3.5 w-3.5" />
            Auto-Build &amp; Render All {selectedCount} Selected
          </button>
          <button
            type="button"
            onClick={onOpenStage2}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] text-slate-200 hover:border-indigo-400 hover:text-white"
          >
            <ArrowLeftRight className="h-3 w-3" />
            All Shorts Gallery
          </button>
        </div>
      </div>

      {batchJobId && (
        <JobProgressBar
          jobId={batchJobId}
          onComplete={async () => {
            await onSwitched();
            await loadShorts();
          }}
        />
      )}

      <div className="flex gap-2 overflow-x-auto pb-1">
        {stitchedList.map((sh, idx) => {
          const badge = PROGRESS_BADGE[sh.stage_progress] || PROGRESS_BADGE.stitched;
          const isChecked = selectedSet.has(sh.short_id);
          const dlHref = sh.final_download_url
            ? `${API_BASE}${sh.final_download_url}`
            : sh.a_roll_download_url
              ? `${API_BASE}${sh.a_roll_download_url}`
              : null;

          return (
            <div
              key={sh.short_id}
              className={`flex shrink-0 items-center gap-2 rounded-xl border px-3 py-2 text-xs transition ${
                sh.is_active
                  ? "border-emerald-500/70 bg-emerald-950/40 text-white shadow-sm"
                  : isChecked
                    ? "border-indigo-500/40 bg-slate-950/85 text-slate-200 hover:border-indigo-400"
                    : "border-slate-800/60 bg-slate-950/45 text-slate-500"
              }`}
            >
              <input
                type="checkbox"
                checked={isChecked}
                onChange={() => toggleBatchSelected(sh.short_id)}
                className="h-3.5 w-3.5 accent-emerald-500"
                title="Keep checked to include in multi-video batch Storyboard / Render / QA"
              />
              <button
                type="button"
                disabled={switchingId === sh.short_id}
                onClick={() => handleSelect(sh.short_id)}
                className="flex items-center gap-2 text-left"
              >
                {sh.is_active ? (
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                ) : (
                  <Sparkles className="h-3.5 w-3.5 shrink-0 text-indigo-400/70" />
                )}
                <div className="max-w-[195px]">
                  <p className="truncate font-semibold">{sh.title || `Short #${idx + 1}`}</p>
                  <div className="mt-0.5 flex items-center gap-1.5 text-[10px]">
                    {sh.stitched_duration_sec && (
                      <span className="font-mono text-slate-400">{Math.round(sh.stitched_duration_sec)}s</span>
                    )}
                    <span className={`rounded-full px-1.5 py-0.2 ${badge.cls}`}>{badge.label}</span>
                  </div>
                </div>
              </button>

              {dlHref && (
                <a
                  href={dlHref}
                  className="ml-1 rounded-lg border border-slate-700/80 bg-slate-900 p-1.5 text-slate-300 hover:border-emerald-500 hover:text-emerald-300"
                  title={sh.final_download_url ? "Download Final Edited MP4" : "Download Clean Stitched MP4"}
                >
                  <Download className="h-3.5 w-3.5" />
                </a>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
