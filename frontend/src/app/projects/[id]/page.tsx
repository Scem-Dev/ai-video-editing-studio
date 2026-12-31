"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import {
  ArrowLeft,
  ArrowRight,
  FolderCog,
  FileText,
  Sliders,
  ShieldCheck,
  HardDrive,
  AlertTriangle,
  Clapperboard,
  Film,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";
import { api } from "@/lib/api";
import type { Project, StitchedShortStatus } from "@/lib/schemas";
import { ApiCostBadge } from "@/components/ApiCostBadge";
import { ApiKeyHeaderButton } from "@/components/ApiKeyManager";
import { MultiShortSwitcherBar } from "@/components/MultiShortSwitcherBar";
import { StorageLocationBanner } from "@/components/StorageLocationBanner";
import { StudioSetupFoldersPanel } from "@/components/StudioSetupFoldersPanel";
import { FacesDirectoryPanel } from "@/components/FacesDirectoryPanel";
import { BRollLibraryManagerPanel } from "@/components/BRollLibraryManagerPanel";
import { SkillsAnimatedGalleryPanel } from "@/components/SkillsAnimatedGalleryPanel";
import { SkillIssueLogPanel } from "@/components/SkillIssueLogPanel";
import { Stage1UploadSync } from "@/components/Stage1UploadSync";
import { Stage2ScriptApproval } from "@/components/Stage2ScriptApproval";
import { StudioWorkspaceEditMotion } from "@/components/StudioWorkspaceEditMotion";
import { Stage5QAReview } from "@/components/Stage5QAReview";

const WORKSPACES = [
  { num: 1, label: "1. Setup & Media", sub: "3-Folders, Audio, Flex & Ingest", icon: FolderCog },
  { num: 2, label: "2. Script & Shorts", sub: "Transcript, Multi-Short & Cut", icon: FileText },
  { num: 3, label: "3. Edit & Motion Studio", sub: "A-Roll, Storyboard, GIF & B-Roll Swapper", icon: Sliders },
  { num: 4, label: "4. Export & QA", sub: "MP4, FCPXML/SRT & AI Review", icon: ShieldCheck },
] as const;

export default function ProjectStudioPage() {
  const params = useParams<{ id: string }>();
  const projectId = params?.id;
  const [project, setProject] = useState<Project | null>(null);
  const [workspace, setWorkspace] = useState<number>(1);
  const [stitchedShorts, setStitchedShorts] = useState<StitchedShortStatus[]>([]);
  const [showStorageBar, setShowStorageBar] = useState<boolean>(false);
  const [showShortsDrawer, setShowShortsDrawer] = useState<boolean>(false);
  const [showSkillsDrawer, setShowSkillsDrawer] = useState<boolean>(false);
  const [showBRollDrawer, setShowBRollDrawer] = useState<boolean>(false);
  const [brollCounts, setBRollCounts] = useState<{ total: number; missing: number }>({ total: 0, missing: 0 });
  const [showSkillIssuesDrawer, setShowSkillIssuesDrawer] = useState<boolean>(false);
  const [unresolvedSkillIssues, setUnresolvedSkillIssues] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [costTick, setCostTick] = useState<number>(0);

  const refresh = useCallback(async () => {
    if (!projectId) return;
    try {
      const data = await api.getProject(projectId);
      setProject(data);
      setCostTick((t) => t + 1);
      setError(null);
      try {
        const sp = await api.getShortsPlan(projectId);
        const ready = (sp.stitched_shorts || []).filter(
          (s) => s.master_cut_version !== null && s.master_cut_version !== undefined
        );
        setStitchedShorts(ready);
      } catch {
        setStitchedShorts([]);
      }
      try {
        const diag = await api.getSkillIssues(false, 1);
        setUnresolvedSkillIssues(diag.unresolved_total || 0);
      } catch {
        // non-blocking
      }
      try {
        const bl = await api.getBRollLibrary(projectId);
        setBRollCounts({ total: bl.counts.total, missing: bl.counts.missing_metadata });
      } catch {
        // non-blocking
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load project");
    }
  }, [projectId]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  async function handleQuickSwitchShort(shortId: string) {
    if (!project) return;
    await api.activatePlannedShort(project.id, shortId);
    await refresh();
  }

  if (error) {
    return (
      <main className="mx-auto max-w-4xl px-6 py-12">
        <Link href="/" className="inline-flex items-center gap-1.5 text-sm text-indigo-400 hover:underline">
          <ArrowLeft className="h-4 w-4" /> Back to Dashboard
        </Link>
        <div className="mt-6 rounded-xl border border-rose-500/40 bg-rose-950/30 p-5 text-rose-200">{error}</div>
      </main>
    );
  }

  if (!project) {
    return (
      <main className="mx-auto max-w-6xl px-6 py-12 text-sm text-slate-400">Loading studio workspace...</main>
    );
  }

  const freeGb = project.storage_free_gb ?? 999;
  const isCriticalCDrive = Boolean(project.on_system_drive || freeGb < 3.0);

  return (
    <main className="mx-auto max-w-7xl px-5 py-5 space-y-4">
      {/* Slim Single-Row Studio Header */}
      <header className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-slate-900/70 px-4 py-3">
        <div className="flex items-center gap-3 min-w-0">
          <Link
            href="/"
            className="rounded-xl border border-slate-800 bg-slate-950 p-2 text-slate-300 hover:border-slate-700 hover:text-white"
            title="Back to Studio Projects"
          >
            <ArrowLeft className="h-4 w-4" />
          </Link>
          <div className="min-w-0">
            <h1 className="truncate text-lg font-bold text-white">{project.name}</h1>
            <p className="truncate text-[11px] text-slate-400">
              {project.assets.length} media · {project.audio_enhance_preset.replace(/_/g, " ")}
              {project.brand_profile_id ? ` · Brand: ${project.brand_profile_id}` : ""}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          {/* Compact Active Short Switcher Dropdown */}
          {stitchedShorts.length > 0 && (
            <div className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/35 bg-indigo-950/35 px-2.5 py-1">
              <Clapperboard className="h-3.5 w-3.5 text-indigo-400 shrink-0" />
              <select
                value={project.active_short_id || stitchedShorts[0].short_id}
                onChange={(e) => handleQuickSwitchShort(e.target.value)}
                className="max-w-[170px] bg-transparent text-xs font-medium text-indigo-100 focus:outline-none"
                title="Switch active stitched Short"
              >
                {stitchedShorts.map((sh, i) => (
                  <option key={sh.short_id} value={sh.short_id} className="bg-slate-900 text-white">
                    #{i + 1} {sh.title}
                  </option>
                ))}
              </select>
              {stitchedShorts.length > 1 && (
                <button
                  type="button"
                  onClick={() => setShowShortsDrawer((v) => !v)}
                  className="rounded-full bg-indigo-600/80 px-2 py-0.5 text-[10px] font-bold text-white hover:bg-indigo-500"
                >
                  Batch ({stitchedShorts.length})
                </button>
              )}
            </div>
          )}

          {/* Compact Drive Status Pill */}
          <button
            type="button"
            onClick={() => setShowStorageBar((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition ${
              isCriticalCDrive
                ? "border-amber-500/60 bg-amber-950/40 text-amber-200 hover:bg-amber-900/50"
                : "border-slate-700 bg-slate-950 text-slate-300 hover:border-emerald-500/50"
            }`}
            title={project.workspace_dir || "Storage drive status"}
          >
            {isCriticalCDrive ? (
              <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
            ) : (
              <HardDrive className="h-3.5 w-3.5 text-emerald-400" />
            )}
            <span>{isCriticalCDrive ? `C: Low (${freeGb.toFixed(1)} GB)` : `${freeGb.toFixed(0)} GB Free`}</span>
          </button>

          {/* Quick 1-Click B-Roll, AI Images & AI Videos Library Manager */}
          <button
            type="button"
            onClick={() => setShowBRollDrawer((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/45 bg-cyan-950/35 px-3 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500 hover:text-slate-950"
            title="Preview & delete generated AI images, AI videos, and B-roll clips (+ create reusable data for existing B-rolls)"
          >
            <Film className="h-3.5 w-3.5" />
            <span>B-Roll Library</span>
            {brollCounts.total > 0 && (
              <span className="rounded-full bg-cyan-500/25 px-1.5 py-0.5 text-[10px] font-bold text-cyan-100">
                {brollCounts.total}
              </span>
            )}
            {brollCounts.missing > 0 && (
              <span
                className="rounded-full bg-amber-500 px-1.5 py-0.5 text-[10px] font-bold text-slate-950"
                title={`${brollCounts.missing} existing B-roll(s) need reusable metadata`}
              >
                +{brollCounts.missing}
              </span>
            )}
          </button>

          {/* Quick 1-Click Animated Skills GIF Gallery Button */}
          <button
            type="button"
            onClick={() => setShowSkillsDrawer((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-950/35 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-500 hover:text-slate-950"
            title="Preview all 117 animated motion graphic skill GIFs (including 19 Ghost-Editor & Learned Skills)"
          >
            <Sparkles className="h-3.5 w-3.5" />
            Skills GIFs
          </button>

          {/* 1-Click Persistent Skill QA Issue Log Drawer Button */}
          <button
            type="button"
            onClick={() => setShowSkillIssuesDrawer((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-semibold transition ${
              unresolvedSkillIssues > 0
                ? "border-rose-500/50 bg-rose-950/40 text-rose-200 hover:bg-rose-600 hover:text-white"
                : "border-slate-700 bg-slate-950 text-slate-300 hover:border-indigo-500/50 hover:text-white"
            }`}
            title="View recorded Skill QA failures, 4-attempt replacements, and skill_issues_log.txt"
          >
            <Wrench className="h-3.5 w-3.5" />
            <span>Skill Log</span>
            {unresolvedSkillIssues > 0 && (
              <span className="rounded-full bg-rose-500 px-1.5 py-0.5 text-[10px] font-bold text-white">
                {unresolvedSkillIssues}
              </span>
            )}
          </button>

          {/* API Key Setup / Live Error Indicator */}
          <ApiKeyHeaderButton />

          {/* Live Flex + GST API Cost Pill */}
          <ApiCostBadge projectId={project.id} refreshTrigger={costTick} />
        </div>
      </header>

      {/* Only expand Storage Relocation Banner if critical C: drive OR toggled open */}
      {(isCriticalCDrive || showStorageBar) && (
        <StorageLocationBanner project={project} onRelocated={refresh} />
      )}

      {/* Collapsible Multi-Short Batch Switcher Drawer */}
      {showShortsDrawer && (
        <MultiShortSwitcherBar
          project={project}
          refreshTrigger={costTick}
          onSwitched={refresh}
          onOpenStage2={() => {
            setShowShortsDrawer(false);
            setWorkspace(2);
          }}
        />
      )}

      {/* Clean 4-Workspace Navigation */}
      <nav className="grid grid-cols-2 gap-2 rounded-2xl border border-slate-800 bg-slate-900/50 p-1.5 lg:grid-cols-4">
        {WORKSPACES.map((ws) => {
          const isActive = workspace === ws.num;
          const Icon = ws.icon;
          return (
            <button
              key={ws.num}
              type="button"
              onClick={() => setWorkspace(ws.num)}
              className={`flex items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-left transition ${
                isActive
                  ? "bg-indigo-600 text-white shadow-lg shadow-indigo-950/50"
                  : "text-slate-300 hover:bg-slate-800/80 hover:text-white"
              }`}
            >
              <Icon className={`h-4 w-4 shrink-0 ${isActive ? "text-white" : "text-indigo-400"}`} />
              <div className="min-w-0">
                <div className="truncate text-xs font-bold">{ws.label}</div>
                <div className={`truncate text-[10px] ${isActive ? "text-indigo-100" : "text-slate-400"}`}>
                  {ws.sub}
                </div>
              </div>
            </button>
          );
        })}
      </nav>

      {/* Active Workspace View */}
      {workspace === 1 && (
        <div className="space-y-5">
          <StudioSetupFoldersPanel
            project={project}
            onRefresh={refresh}
            onContinueNext={() => {
              setWorkspace(2);
              window.scrollTo({ top: 0, behavior: "smooth" });
            }}
          />
          <BRollLibraryManagerPanel projectId={project.id} onCountsChange={setBRollCounts} />
          <FacesDirectoryPanel project={project} onRefresh={refresh} />
          <Stage1UploadSync project={project} onRefresh={refresh} />
        </div>
      )}

      {workspace === 2 && (
        <Stage2ScriptApproval
          project={project}
          onRefresh={refresh}
          onStitched={() => {
            setWorkspace(3);
            window.scrollTo({ top: 0, behavior: "smooth" });
          }}
        />
      )}

      {workspace === 3 && (
        <StudioWorkspaceEditMotion
          key={`${project.id}_ws3_${project.active_master_cut_version ?? 0}`}
          project={project}
          onRefresh={refresh}
          onEditScript={() => {
            setWorkspace(2);
            window.scrollTo({ top: 0, behavior: "smooth" });
          }}
          onRendered={() => {
            setWorkspace(4);
            window.scrollTo({ top: 0, behavior: "smooth" });
          }}
        />
      )}

      {workspace === 4 && (
        <Stage5QAReview
          key={`${project.id}_ws4_${project.active_master_cut_version ?? 0}`}
          project={project}
          onRefresh={refresh}
        />
      )}

      {/* Persistent Bottom Stage Navigation Bar across ALL 4 Workspaces */}
      <footer className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-slate-900/80 px-5 py-3.5">
        {workspace > 1 ? (
          <button
            type="button"
            onClick={() => {
              setWorkspace((w) => Math.max(1, w - 1));
              window.scrollTo({ top: 0, behavior: "smooth" });
            }}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-950 px-4 py-2 text-xs font-semibold text-slate-200 hover:border-slate-500 hover:text-white"
          >
            <ArrowLeft className="h-4 w-4" />
            Back: {WORKSPACES[workspace - 2].label}
          </button>
        ) : (
          <Link
            href="/"
            className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-950 px-4 py-2 text-xs font-semibold text-slate-300 hover:border-slate-500 hover:text-white"
          >
            <ArrowLeft className="h-4 w-4" />
            Back to Studio Projects
          </Link>
        )}

        <div className="text-xs text-slate-400">
          Step <strong className="text-white">{workspace}</strong> of <strong>{WORKSPACES.length}</strong> ·{" "}
          <span className="text-slate-300">{WORKSPACES[workspace - 1].label}</span>
        </div>

        {workspace < WORKSPACES.length ? (
          <button
            type="button"
            onClick={() => {
              setWorkspace((w) => Math.min(WORKSPACES.length, w + 1));
              window.scrollTo({ top: 0, behavior: "smooth" });
            }}
            className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-5 py-2.5 text-xs font-bold text-white shadow-lg shadow-emerald-950/50 transition hover:bg-emerald-500"
          >
            Next: {WORKSPACES[workspace].label}
            <ArrowRight className="h-4 w-4" />
          </button>
        ) : (
          <Link
            href="/"
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-xs font-bold text-white hover:bg-indigo-500"
          >
            Finish &amp; Return to Projects
            <ArrowRight className="h-4 w-4" />
          </Link>
        )}
      </footer>
      {/* 1-Click B-Roll, AI Images & AI Videos Library Manager Drawer (Accessible from ALL 4 Workspaces) */}
      {showBRollDrawer && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm">
          <div className="flex max-h-[90vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-slate-950 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3">
              <span className="flex items-center gap-2 text-sm font-bold text-white">
                <Film className="h-4 w-4 text-cyan-400" />
                B-Roll, AI Images &amp; AI Videos Library Manager
              </span>
              <button
                type="button"
                onClick={() => setShowBRollDrawer(false)}
                className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-4">
              <BRollLibraryManagerPanel
                projectId={project.id}
                compactHeader
                onCountsChange={setBRollCounts}
              />
            </div>
          </div>
        </div>
      )}

      {/* 1-Click Full Animated Skills GIF Gallery Drawer (Accessible from ALL 4 Workspaces) */}
      {showSkillsDrawer && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm">
          <div className="flex max-h-[90vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-slate-950 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3">
              <span className="text-sm font-bold text-white flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-amber-400" />
                Animated Skills &amp; Motion Graphics GIF Library
              </span>
              <button
                type="button"
                onClick={() => setShowSkillsDrawer(false)}
                className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-4">
              <SkillsAnimatedGalleryPanel brandId={project.brand_profile_id} compactHeader />
            </div>
          </div>
        </div>
      )}

      {/* 1-Click Persistent Skill QA Issue Log & Health Monitor Drawer */}
      {showSkillIssuesDrawer && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm">
          <div className="flex max-h-[90vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-slate-950 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3">
              <span className="text-sm font-bold text-white flex items-center gap-2">
                <Wrench className="h-4 w-4 text-amber-400" />
                Skill QA Issue Log &amp; Health Monitor
              </span>
              <div className="flex items-center gap-2">
                <Link
                  href="/skill-issues"
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-300 hover:text-white"
                >
                  Open Full Page
                </Link>
                <button
                  type="button"
                  onClick={() => setShowSkillIssuesDrawer(false)}
                  className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-400 hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>
            <div className="flex-1 overflow-y-auto p-4">
              <SkillIssueLogPanel onCountChange={setUnresolvedSkillIssues} />
            </div>
          </div>
        </div>
      )}
    </main>
  );
}
