"use client";

import { useState } from "react";
import { FolderOpen, HardDrive, AlertTriangle, CheckCircle2, RefreshCw } from "lucide-react";
import { api } from "@/lib/api";
import type { Project } from "@/lib/schemas";
import { JobProgressBar } from "./JobProgressBar";

interface StorageLocationBannerProps {
  project: Project;
  onRelocated: () => Promise<void>;
}

export function StorageLocationBanner({ project, onRelocated }: StorageLocationBannerProps) {
  const [targetFolder, setTargetFolder] = useState<string>(project.original_footage_folder || "");
  const [expanded, setExpanded] = useState<boolean>(false);
  const [picking, setPicking] = useState<boolean>(false);
  const [reconnecting, setReconnecting] = useState<boolean>(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const isOffline = project.storage_available === false;
  const freeGb = project.storage_free_gb ?? 999;
  const isCriticalCDrive = !isOffline && Boolean(project.on_system_drive || freeGb < 3.0);
  const showForm = isCriticalCDrive || expanded;

  async function handleReconnectDrive() {
    setReconnecting(true);
    setError(null);
    try {
      await api.reconnectExternalDrives(true);
      await onRelocated();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not scan external drives");
    } finally {
      setReconnecting(false);
    }
  }

  async function handleBrowse() {
    setPicking(true);
    setError(null);
    try {
      const res = await api.pickLocalFolder();
      if (res.folder_path) {
        setTargetFolder(res.folder_path);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not open folder picker");
    } finally {
      setPicking(false);
    }
  }

  async function handleMoveStorage() {
    if (!targetFolder.trim()) return;
    setError(null);
    try {
      const job = await api.relocateProjectStorage(project.id, targetFolder.trim());
      setJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to move project storage");
    }
  }

  return (
    <div
      className={`rounded-2xl border px-4 py-3 space-y-2.5 text-xs ${
        isOffline
          ? "border-rose-500/50 bg-rose-950/25 text-rose-100"
          : isCriticalCDrive
            ? "border-amber-500/50 bg-amber-950/25 text-amber-100"
            : "border-emerald-500/30 bg-emerald-950/15 text-emerald-100"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          {isOffline ? (
            <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          ) : isCriticalCDrive ? (
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          ) : (
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          )}
          <span className="truncate">
            {isOffline ? (
              <>
                <strong className="text-rose-300">External Drive Disconnected:</strong>{" "}
                Plug in your external hard disk
                {project.workspace_volume_label ? ` (${project.workspace_volume_label})` : ""} and click{" "}
                <strong>Reconnect Drive</strong> — even if Windows assigned a different drive letter.{" "}
                <code className="font-mono text-rose-200/80">{project.workspace_dir}</code>
              </>
            ) : isCriticalCDrive ? (
              <>
                <strong className="text-amber-300">
                  C: Drive Space Protection ({freeGb.toFixed(2)} GB free):
                </strong>{" "}
                Select your Original Raw Footage Folder so all proxies, temp files &amp; rendered videos save inside{" "}
                <code className="font-mono text-white">_ai_studio_data\</code> on that drive (frees duplicate C: copies!).
              </>
            ) : (
              <>
                <strong className="text-emerald-300">
                  Saving Inside Original Footage Drive ({freeGb.toFixed(1)} GB free
                  {project.workspace_volume_label ? ` · ${project.workspace_volume_label}` : ""}):
                </strong>{" "}
                <code className="font-mono text-slate-200">{project.workspace_dir}</code>
              </>
            )}
          </span>
        </div>

        <div className="flex items-center gap-2">
          {isOffline && (
            <button
              type="button"
              disabled={reconnecting}
              onClick={handleReconnectDrive}
              className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/50 bg-sky-950/60 px-2.5 py-1 text-[11px] font-semibold text-sky-200 hover:bg-sky-600 hover:text-white disabled:opacity-50"
            >
              <RefreshCw className={`h-3 w-3 ${reconnecting ? "animate-spin" : ""}`} />
              {reconnecting ? "Scanning Drives..." : "Reconnect Drive"}
            </button>
          )}
          {!isCriticalCDrive && (
            <button
              type="button"
              onClick={() => setExpanded((v) => !v)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] text-slate-200 hover:border-emerald-400"
            >
              {expanded ? "Hide" : "Change Folder"}
            </button>
          )}
        </div>
      </div>

      {showForm && (
        <div className="flex flex-wrap items-center gap-2 pt-1">
          <button
            type="button"
            disabled={picking}
            onClick={handleBrowse}
            className="inline-flex items-center gap-1.5 rounded-xl border border-sky-500/50 bg-sky-950/60 px-3 py-1.5 font-semibold text-sky-200 hover:bg-sky-600 hover:text-white"
          >
            <FolderOpen className="h-3.5 w-3.5" />
            {picking ? "Opening Explorer..." : "Browse Original Footage Folder"}
          </button>
          <input
            type="text"
            value={targetFolder}
            onChange={(e) => setTargetFolder(e.target.value)}
            placeholder='Paste Original Raw Footage Folder (e.g. D:\Shoots\BNI_Event)'
            className="min-w-[260px] flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white placeholder:text-slate-500"
          />
          <button
            type="button"
            disabled={!targetFolder.trim()}
            onClick={handleMoveStorage}
            className="inline-flex items-center gap-1.5 rounded-xl bg-amber-500 px-3.5 py-1.5 font-semibold text-slate-950 hover:bg-amber-400 disabled:opacity-40"
          >
            <HardDrive className="h-3.5 w-3.5" />
            Move Data &amp; Save Inside Original Folder
          </button>
        </div>
      )}

      {error && <p className="text-rose-300">{error}</p>}

      <JobProgressBar
        jobId={jobId}
        onComplete={async () => {
          setExpanded(false);
          await onRelocated();
        }}
      />
    </div>
  );
}
