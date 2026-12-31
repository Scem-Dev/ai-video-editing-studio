"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { Clapperboard, Plus, Trash2, Activity, ArrowRight, FolderOpen, Film, Laugh, Building2, HardDrive } from "lucide-react";
import { api } from "@/lib/api";
import type { AudioEnhancePreset, BrandProfile, HealthStatus, Project } from "@/lib/schemas";
import { ApiCostBadge } from "@/components/ApiCostBadge";
import { ApiKeyHeaderButton } from "@/components/ApiKeyManager";
import { HardwareCreativeEnginePanel } from "@/components/HardwareCreativeEnginePanel";

export default function HomePage() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [brands, setBrands] = useState<BrandProfile[]>([]);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [name, setName] = useState("");
  const [audioMode, setAudioMode] = useState<"embedded" | "external">("embedded");
  const [footageFolder, setFootageFolder] = useState("");
  const [brollFolder, setBrollFolder] = useState("");
  const [comedyFolder, setComedyFolder] = useState("");
  const [brandId, setBrandId] = useState("");
  const [audioPreset, setAudioPreset] = useState<AudioEnhancePreset>("stage_mic_hall");
  const [cleanupNotice, setCleanupNotice] = useState<string | null>(null);
  const [scanningDrives, setScanningDrives] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);

  const load = useCallback(async () => {
    try {
      const [h, list, brandList] = await Promise.all([
        api.getHealth(),
        api.listProjects(),
        api.listBrands().catch(() => []),
      ]);
      setHealth(h);
      setProjects(list);
      setBrands(brandList);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not connect to FastAPI backend");
    }
  }, []);

  useEffect(() => {
    load();
    const onKeysChanged = () => {
      load();
    };
    window.addEventListener("agy:api-keys-changed", onKeysChanged);
    return () => window.removeEventListener("agy:api-keys-changed", onKeysChanged);
  }, [load]);

  function handleSelectBrand(nextId: string) {
    setBrandId(nextId);
    const chosen = brands.find((b) => b.brand_id === nextId);
    if (chosen) {
      if (chosen.default_broll_folder && !brollFolder) setBrollFolder(chosen.default_broll_folder);
      if (chosen.default_comedy_memes_folder && !comedyFolder) setComedyFolder(chosen.default_comedy_memes_folder);
      if (chosen.default_audio_preset) setAudioPreset(chosen.default_audio_preset as AudioEnhancePreset);
    }
  }

  async function handleCreate(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) return;
    setCreating(true);
    try {
      await api.createProject(name.trim(), audioMode, footageFolder, {
        broll_folder_path: brollFolder,
        comedy_memes_folder_path: comedyFolder,
        brand_profile_id: brandId || undefined,
        audio_enhance_preset: audioPreset,
      });
      setName("");
      setFootageFolder("");
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create project");
    } finally {
      setCreating(false);
    }
  }

  async function handleScanExternalDrives() {
    setScanningDrives(true);
    setError(null);
    try {
      const res = await api.reconnectExternalDrives(true);
      await load();
      const remappedCount = res.remapped_projects.length + res.reconnected_projects.length;
      const discoveredCount = res.discovered_projects.length;
      const offlineCount = res.offline_projects.length;
      const driveList = res.scanned_drives.map((d) => `${d.drive_letter}${d.volume_label ? ` (${d.volume_label})` : ""}`).join(", ");
      const parts: string[] = [];
      if (remappedCount > 0) parts.push(`reconnected ${remappedCount} project(s) with updated drive letter`);
      if (discoveredCount > 0) parts.push(`imported ${discoveredCount} existing project(s) from external drive`);
      if (res.brands_remapped > 0) parts.push(`updated ${res.brands_remapped} brand profile path(s)`);
      if (parts.length === 0) {
        parts.push(
          offlineCount > 0
            ? `${offlineCount} project drive(s) still disconnected`
            : "All connected project drives are up to date"
        );
      }
      setCleanupNotice(`${parts.join(" · ")}${driveList ? ` · Scanned: ${driveList}` : ""}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to scan external drives");
    } finally {
      setScanningDrives(false);
    }
  }

  async function handleDelete(projectId: string) {
    await api.deleteProject(projectId);
    await load();
  }

  return (
    <main className="mx-auto max-w-6xl px-6 py-8 space-y-7">
      {/* Header */}
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-5">
        <div className="flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-indigo-600/20 text-indigo-400 ring-1 ring-indigo-500/40">
            <Clapperboard className="h-6 w-6" />
          </div>
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-white">AI Video Editing Studio</h1>
            <p className="text-xs text-slate-400">
              Gemini 3.8+ Free→Paid Failover · Cold-Viewer Clarity &amp; Cloned Tamil TTS · Hybrid Local GPU · Broadcast Audio
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <Link
            href="/vector-vault"
            className="rounded-full border border-indigo-500/40 bg-indigo-950/40 px-3 py-1.5 text-xs font-medium text-indigo-200 hover:bg-indigo-700/40"
            title="Browse, preview, create or delete reusable AI vector icons used by the Skill Morph Engine"
          >
            Vector Vault (48+ SVGs)
          </Link>
          <Link
            href="/skill-issues"
            className="rounded-full border border-amber-500/40 bg-amber-950/30 px-3 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-700/40"
            title="View logged skill QA issues"
          >
            Skill QA Log
          </Link>
          <button
            type="button"
            disabled={scanningDrives}
            onClick={handleScanExternalDrives}
            className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/40 bg-sky-950/35 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-700/40 disabled:opacity-50"
            title="Detect existing projects on external hard disks whose Windows drive letter changed"
          >
            <HardDrive className="h-3.5 w-3.5" />
            {scanningDrives ? "Scanning Drives..." : "Scan External Drives"}
          </button>
          <button
            type="button"
            onClick={async () => {
              const res = await api.cleanupOrphanedStorage();
              setCleanupNotice(
                res.removed_project_dirs.length > 0
                  ? `Cleaned ${res.removed_project_dirs.length} leftover folder(s) — freed ${res.freed_mb} MB on C: (${res.c_drive_free_gb ?? "?"} GB free)`
                  : `C: studio cache is clean (${res.c_drive_free_gb ?? "?"} GB free on C:)`
              );
            }}
            className="rounded-full border border-emerald-500/40 bg-emerald-950/30 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-700/40"
            title="Delete any leftover folders from previously deleted projects"
          >
            Clean Leftover C: Cache
          </button>
          <ApiKeyHeaderButton />
          <ApiCostBadge />
          <div
            className="flex items-center gap-2 rounded-full border border-slate-800 bg-slate-900/80 px-3.5 py-1.5 text-xs"
            title={
              health?.hardware
                ? `Encoder: ${health.hardware.video_encoder} | CPU: ${health.hardware.cpu_count} cores | RAM: ${health.hardware.total_ram_gb} GB | Remotion concurrency: ${health.hardware.remotion_concurrency} | Whisper: ${health.hardware.whisper_device}`
                : undefined
            }
          >
            <Activity
              className={`h-3.5 w-3.5 ${
                health?.status === "ok" ? "text-emerald-400" : "text-amber-400"
              }`}
            />
            <span className="text-slate-300">
              {health
                ? `FFmpeg ${health.ffmpeg.ffmpeg_ok ? "Ready" : "Missing"}${
                    health.hardware
                      ? health.hardware.nvenc_available
                        ? ` · NVENC (${health.hardware.gpu_name?.replace(/^NVIDIA\s+(GeForce\s+)?/i, "") || "NVIDIA GPU"})`
                        : ` · CPU (${health.hardware.cpu_count}c)`
                      : ""
                  } · AI: ${health.ai_provider}`
                : "Connecting to API..."}
            </span>
          </div>
        </div>
      </header>

      {cleanupNotice && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/30 px-4 py-3 text-xs text-emerald-200">
          {cleanupNotice}
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-950/30 p-4 text-sm text-amber-200">
          {error} — Ensure the FastAPI backend is running on <code className="font-mono">http://127.0.0.1:8000</code>.
        </div>
      )}

      {/* Adaptive GPU Creative Engine, Auto-Setup & Instagram Trend Skill Forge */}
      <HardwareCreativeEnginePanel health={health} onHardwareUpdated={load} />

      {/* New Project Form with 3-Folder Setup & Brand Profile */}
      <form
        onSubmit={handleCreate}
        className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-5"
      >
        <div className="grid gap-3 sm:grid-cols-12">
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="New project name (e.g., BNI Hyundai Launch Reel)"
            className="sm:col-span-5 rounded-xl border border-slate-700 bg-slate-950 px-4 py-2.5 text-sm text-white placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
          />
          <select
            value={audioMode}
            onChange={(e) => setAudioMode(e.target.value as "embedded" | "external")}
            className="sm:col-span-2 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-xs text-slate-200"
          >
            <option value="embedded">Embedded Audio</option>
            <option value="external">External Audio</option>
          </select>
          <select
            value={brandId}
            onChange={(e) => handleSelectBrand(e.target.value)}
            className="sm:col-span-3 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-xs text-slate-200"
          >
            <option value="">Brand: Default (15-vid rotation)</option>
            {brands.map((b) => (
              <option key={b.brand_id} value={b.brand_id}>
                Brand: {b.name}
              </option>
            ))}
          </select>
          <button
            type="submit"
            disabled={creating || !name.trim()}
            className="sm:col-span-2 inline-flex items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
          >
            <Plus className="h-4 w-4" />
            Create
          </button>
        </div>

        {/* 3 Self-Contained Folders */}
        <div className="grid gap-2.5 md:grid-cols-3 text-xs pt-1">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={async () => {
                const res = await api.pickLocalFolder("working").catch(() => ({ folder_path: "" }));
                if (res.folder_path) setFootageFolder(res.folder_path);
              }}
              className="inline-flex shrink-0 items-center gap-1 rounded-xl border border-sky-500/40 bg-sky-950/40 px-2.5 py-2 font-semibold text-sky-200 hover:bg-sky-600 hover:text-white"
            >
              <FolderOpen className="h-3.5 w-3.5" />
              Working
            </button>
            <input
              type="text"
              value={footageFolder}
              onChange={(e) => setFootageFolder(e.target.value)}
              placeholder="Working shoot folder (off C:)"
              className="min-w-0 flex-1 rounded-xl border border-slate-800 bg-slate-950 px-2.5 py-2 font-mono text-[11px] text-slate-200 placeholder:text-slate-500"
            />
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={async () => {
                const res = await api.pickLocalFolder("broll").catch(() => ({ folder_path: "" }));
                if (res.folder_path) setBrollFolder(res.folder_path);
              }}
              className="inline-flex shrink-0 items-center gap-1 rounded-xl border border-emerald-500/40 bg-emerald-950/40 px-2.5 py-2 font-semibold text-emerald-200 hover:bg-emerald-600 hover:text-white"
            >
              <Film className="h-3.5 w-3.5" />
              B-Rolls
            </button>
            <input
              type="text"
              value={brollFolder}
              onChange={(e) => setBrollFolder(e.target.value)}
              placeholder="Shared B-Roll folder"
              className="min-w-0 flex-1 rounded-xl border border-slate-800 bg-slate-950 px-2.5 py-2 font-mono text-[11px] text-slate-200 placeholder:text-slate-500"
            />
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={async () => {
                const res = await api.pickLocalFolder("comedy_memes").catch(() => ({ folder_path: "" }));
                if (res.folder_path) setComedyFolder(res.folder_path);
              }}
              className="inline-flex shrink-0 items-center gap-1 rounded-xl border border-amber-500/40 bg-amber-950/40 px-2.5 py-2 font-semibold text-amber-200 hover:bg-amber-600 hover:text-white"
            >
              <Laugh className="h-3.5 w-3.5" />
              Memes
            </button>
            <input
              type="text"
              value={comedyFolder}
              onChange={(e) => setComedyFolder(e.target.value)}
              placeholder="Comedy Memes folder"
              className="min-w-0 flex-1 rounded-xl border border-slate-800 bg-slate-950 px-2.5 py-2 font-mono text-[11px] text-slate-200 placeholder:text-slate-500"
            />
          </div>
        </div>
      </form>

      {/* Project List */}
      <section className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
          Studio Projects ({projects.length})
        </h2>
        {projects.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-slate-800 p-12 text-center text-sm text-slate-500">
            Create your first talking-head video project above to begin Setup &amp; Media ingest.
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            {projects.map((p) => (
              <div
                key={p.id}
                className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/50 p-5 transition hover:border-slate-700"
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <h3 className="text-lg font-semibold text-white">{p.name}</h3>
                    <button
                      type="button"
                      onClick={() => handleDelete(p.id)}
                      className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-800 hover:text-rose-400"
                      title="Delete project"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                  <p className="mt-1 text-xs text-slate-400">
                    {p.assets.length} asset(s) · {p.audio_enhance_preset.replace(/_/g, " ")}
                    {p.brand_profile_id ? (
                      <span className="ml-1.5 inline-flex items-center gap-1 rounded bg-indigo-950/60 px-1.5 py-0.5 text-[10px] text-indigo-300">
                        <Building2 className="h-2.5 w-2.5" />
                        {p.brand_profile_id}
                      </span>
                    ) : null}
                  </p>
                  {p.workspace_dir ? (
                    <p className="mt-1.5 flex items-center gap-1.5 text-[11px] font-mono text-slate-500 truncate">
                      <HardDrive className="h-3 w-3 shrink-0" />
                      <span className="truncate" title={p.workspace_dir}>
                        {p.workspace_volume_label ? `[${p.workspace_volume_label}] ` : ""}
                        {p.original_footage_folder || p.workspace_dir}
                      </span>
                      {p.storage_available === false ? (
                        <span className="shrink-0 rounded bg-rose-950/70 px-1.5 py-0.5 font-sans text-[10px] font-semibold text-rose-300">
                          Drive Offline
                        </span>
                      ) : null}
                    </p>
                  ) : null}
                </div>

                <div className="mt-5 flex items-center justify-between">
                  <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-xs text-slate-300">
                    {p.status}
                  </span>
                  <Link
                    href={`/projects/${p.id}`}
                    className="inline-flex items-center gap-1.5 text-sm font-medium text-indigo-400 hover:text-indigo-300"
                  >
                    Open Studio
                    <ArrowRight className="h-4 w-4" />
                  </Link>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </main>
  );
}
